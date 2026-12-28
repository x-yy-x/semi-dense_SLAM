#include "sdslam/frontend/tracker.h"

#include "sdslam/core/geometry.h"
#include "sdslam/frontend/detail/epipolar_residual.h"
#include <bitset>
#include <Eigen/Cholesky>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <cmath>
#include <stdexcept>

namespace sdslam {
namespace {
using Vec8 = Eigen::Matrix<double, 8, 1>;
using Mat8 = Eigen::Matrix<double, 8, 8>;
struct Sample {
    Eigen::Vector3d xyz;
    double gray;
    // 逆深度相对标准差 sigma_rho/rho；0 表示使用固定深度先验（无需深度加权）。
    double relative_sigma = 0.0;
};
struct Alignment {
    SE3 cr;
    double gain = 1, bias = 0;
};
struct System {
    Mat8 H = Mat8::Zero();
    Vec8 g = Vec8::Zero();
    double cost = 0, error = 0;
    int count = 0, inliers = 0;
};

using frontend_detail::RayPair;

// 在全图独立提取角点，避免只用同一片半稠密深度反复验证自身。
std::vector<RayPair> trackRays(const cv::Mat& ref, const cv::Mat& cur, const cv::Mat& K) {
    std::vector<cv::Point2f> a, b, back;
    cv::goodFeaturesToTrack(ref, a, 320, 0.004, 9);
    if (a.size() < 40) return {};
    std::vector<uchar> forward, reverse;
    std::vector<float> error;
    cv::calcOpticalFlowPyrLK(ref, cur, a, b, forward, error);
    cv::calcOpticalFlowPyrLK(cur, ref, b, back, reverse, cv::noArray());
    const auto ray = [&](cv::Point2f p) {
        return Eigen::Vector3d((p.x-K.at<double>(0,2))/K.at<double>(0,0),
                               (p.y-K.at<double>(1,2))/K.at<double>(1,1), 1);
    };
    std::vector<RayPair> tracks;
    std::bitset<12> cells;
    for (size_t i=0; i<a.size(); ++i) {
        if (!forward[i] || !reverse[i] || !(error[i]<16) || !(cv::norm(back[i]-a[i])<0.9) ||
            !(b[i].x>=2 && b[i].x<cur.cols-2 && b[i].y>=2 && b[i].y<cur.rows-2)) continue;
        cells.set(4 * (3 * int(a[i].y) / ref.rows) + 4 * int(a[i].x) / ref.cols);
        tracks.push_back({ray(a[i]), ray(b[i])});
    }
    if (tracks.size() < 40 || cells.count() < 3) return {};
    return tracks;
}

// 按有效光度点数归一化两类观测，用 Cauchy 损失限制错误匹配的影响。
void addEpipolar(const SE3& cr, const std::vector<RayPair>& tracks,
                 const cv::Mat& K, double weight, System& sys) {
    const double fx = K.at<double>(0,0), fy = K.at<double>(1,1);
    const double gain = weight * weight * sys.count / tracks.size();
    constexpr double sigma2 = 1.5 * 1.5;
    for (const auto& pair : tracks) {
        double r;
        Eigen::Matrix<double,6,1> J;
        if (!frontend_detail::epipolarResidual(cr, pair, fx, fy, r, J)) continue;
        const double w = gain / (1 + r*r/sigma2);
        sys.H.topLeftCorner<6,6>().noalias() += (w * J) * J.transpose();
        sys.g.head<6>() += (w*r) * J;
        sys.cost += 0.5 * gain * sigma2 * std::log1p(r*r/sigma2);
    }
}

// 调用方确保坐标及相邻像素在图内。
double sample(const cv::Mat& image, double u, double v) {
    const int x = int(u), y = int(v);
    const double a = u - x, b = v - y;
    const auto* top = image.ptr<uchar>(y) + x;
    const auto* bottom = image.ptr<uchar>(y + 1) + x;
    return (1-b)*((1-a)*top[0]+a*top[1]) + b*((1-a)*bottom[0]+a*bottom[1]);
}

// 投影到当前帧，累积加权光度误差。位姿采用左扰动，最后两维补偿曝光。
// 默认使用逆深度相对不确定度加权；开启 motion_weight 后叠加 LSD-SLAM 的
// 运动自适应项 1 / (sigma_pixel^2 + sigma_depth^2 * (dI/ddepth)^2)，
// 其中 dI/ddepth 由当前图像梯度和该点深度变化引起的光流计算。
System evaluate(const Alignment& state, const std::vector<Sample>& points,
                const cv::Mat& image, const cv::Mat& K, double delta,
                double pixel_noise, bool motion_weight) {
    System sys;
    const double fx = K.at<double>(0,0), fy = K.at<double>(1,1);
    const double noise2 = pixel_noise * pixel_noise;
    for (const auto& p : points) {
        const Eigen::Vector3d q = state.cr * p.xyz;
        if (q.z() <= 0) continue;
        const double x = q.x()/q.z(), y = q.y()/q.z();
        const double u = fx*x + K.at<double>(0,2), v = fy*y + K.at<double>(1,2);
        if (!(u >= 1 && v >= 1 && u < image.cols-2 && v < image.rows-2)) continue;
        const double r = sample(image,u,v) - state.gain*p.gray - state.bias;
        const double e = std::abs(r);
        const double gx = 0.5*(sample(image,u+1,v)-sample(image,u-1,v));
        const double gy = 0.5*(sample(image,u,v+1)-sample(image,u,v-1));
        double uncertainty_weight = 1.0;
        if (p.relative_sigma > 0.0) {
            // 相对不确定度先验：远处/未充分收敛点整体降权。
            const double ratio = p.relative_sigma / 0.15;
            const double prior_weight = std::max(0.05, 1.0 / (1.0 + ratio * ratio));
            uncertainty_weight = prior_weight;
            if (motion_weight) {
                // 参考帧深度 depth = xyz.z()；纯旋转时 dq/ddepth 不改变投影，权重不变。
                const double depth = p.xyz.z();
                const Eigen::Vector3d a_vec = state.cr.linear() * (p.xyz / depth);
                const double qz2 = q.z() * q.z();
                const double du_dd = fx * (a_vec.x()*q.z() - q.x()*a_vec.z()) / qz2;
                const double dv_dd = fy * (a_vec.y()*q.z() - q.y()*a_vec.z()) / qz2;
                const double dr_dd = gx * du_dd + gy * dv_dd;
                const double sigma_depth = depth * p.relative_sigma;
                const double motion =
                    noise2 / (noise2 + sigma_depth * sigma_depth * dr_dd * dr_dd);
                uncertainty_weight = std::max(prior_weight * std::max(motion, 0.02), 0.002);
            }
        }
        const double huber_weight = e <= delta ? 1.0 : delta / e;
        const double weight = uncertainty_weight * huber_weight;
        sys.cost += uncertainty_weight * (e <= delta ? 0.5*r*r : delta*(e-0.5*delta));
        sys.error += uncertainty_weight * e;
        ++sys.count;
        if (e <= delta) ++sys.inliers;
        const double a = fx*gx, b = fy*gy;
        const double c = -a*x-b*y;
        Vec8 J;
        J << a/q.z(), b/q.z(), c/q.z(), y*c-b, a-x*c, x*b-y*a, -p.gray, -1;
        sys.H.noalias() += (weight*J)*J.transpose();
        sys.g.noalias() += (weight*r)*J;
    }
    return sys;
}

// 在相机坐标系更新刚体变换，平移增量与旋转增量均在当前线性化点定义。
Alignment step(const Alignment& state, const Vec8& d) {
    Alignment next = state;
    next.cr = expSE3(d.head<6>()) * state.cr;
    next.gain += d[6];
    next.bias += d[7];
    return next;
}
}  // namespace

DirectTracker::DirectTracker(const cv::Mat& K, const std::string& path)
    : processor_(loadPreprocessConfig(path)) {
    K.convertTo(K_, CV_64F);
    cv::FileStorage fs(path, cv::FileStorage::READ);
    fs["huber_delta"] >> huber_;
    fs["lm_lambda_init"] >> lambda_;
    fs["max_iterations"] >> iterations_;
    fs["min_points"] >> min_points_;
    fs["min_visible_ratio"] >> min_visible_;
    fs["min_inlier_ratio"] >> min_inliers_;
    fs["max_mean_residual"] >> max_error_;
    pixel_noise_ = 4.0;
    if (!fs["pixel_noise"].empty()) fs["pixel_noise"] >> pixel_noise_;
    int motion = 0;
    if (!fs["motion_weight"].empty()) fs["motion_weight"] >> motion;
    motion_weight_ = motion != 0;
    if (!fs["epipolar_weight"].empty()) fs["epipolar_weight"] >> epipolar_weight_;
    if (!(huber_ > 0 && lambda_ > 0 && iterations_ > 0 && min_points_ >= 8 &&
          std::isfinite(epipolar_weight_) && epipolar_weight_ >= 0 &&
          pixel_noise_ > 0 && (motion == 0 || motion == 1) &&
          min_visible_ > 0 && min_visible_ <= 1 && min_inliers_ > 0 &&
          min_inliers_ <= 1 && max_error_ > 0))
        throw std::invalid_argument("跟踪配置无效");
}

bool DirectTracker::track(const Frame& frame, const Keyframe& ref, const SE3& prior,
                          SE3* pose, TrackStats* stats) {
    return align(frame,ref,prior,pose,stats,false);
}

bool DirectTracker::trackMapped(const Frame& frame, const Keyframe& ref, const SE3& prior,
                                SE3* pose, TrackStats* stats) {
    return align(frame,ref,prior,pose,stats,true);
}

bool DirectTracker::align(const Frame& frame, const Keyframe& ref, const SE3& prior,
                          SE3* pose, TrackStats* stats, bool mapped) {
    if (stats) *stats = {};
    const auto& depth = ref.depth;
    const auto size = frame.gray.size();
    if (!pose || frame.gray.empty() || ref.pyramid.empty() || ref.pyramid[0].size() != size ||
        depth.rho.size() != size || depth.valid.size() != size ||
        depth.rho.type() != CV_32F || depth.valid.type() != CV_8U) return false;
    auto reference = processor_.process(ref.pyramid[0], K_, mapped ? 0 : 1);
    if (mapped) {
        cv::findNonZero(depth.valid == 1, reference.pixels[0]);
    }
    std::vector<cv::Mat> current;
    cv::Mat blurred;
    cv::GaussianBlur(frame.gray, blurred, cv::Size(5,5), 1.0);
    cv::buildPyramid(blurred, current, int(reference.pyramid.size())-1);
    Alignment state{prior.inverse()*ref.T_wc};
    std::vector<RayPair> tracks;
    // 与宿主间已有足够预测基线才启用几何项。初始化、纯旋转和光流不足时保留直接法。
    if (mapped && epipolar_weight_ > 0 && ref.scale > 0 &&
        state.cr.translation().norm() > 0.018 * ref.scale)
        tracks = trackRays(ref.pyramid.front(), frame.gray, K_);
    const SE3 rc_prior = state.cr.inverse();
    for (int l = int(current.size())-1; l >= 0; --l) {
        const auto& K = reference.intrinsics[l];
        std::vector<Sample> points;
        // 保留原图有效深度点，避免粗层选点与深度位置错开。
        for (const auto& full : reference.pixels[0]) {
            const cv::Point2d p(double(full.x)/(1 << l),double(full.y)/(1 << l));
            if (p.x >= current[l].cols-1 || p.y >= current[l].rows-1) continue;
            const double rho = depth.rho.at<float>(full);
            if (depth.valid.at<uchar>(full) != 1 || !std::isfinite(rho) || rho <= 0) continue;
            double relative_sigma = 0.0;
            // 真实地图深度携带 sigma_rho；相对不确定度直接进入光度权重。
            if (!depth.sigma.empty() && depth.sigma.type() == CV_32F &&
                depth.sigma.size() == depth.rho.size()) {
                const double sigma = depth.sigma.at<float>(full);
                if (!std::isfinite(sigma) || sigma <= 0) {
                    // 真实地图出现非法 sigma 时跳过；单位平面先验 sigma=0 视为无不确定性。
                    if (mapped) continue;
                } else {
                    relative_sigma = sigma / rho;
                    if (mapped && relative_sigma > 0.25) continue;
                }
            }
            const double x = (p.x-K.at<double>(0,2))/K.at<double>(0,0);
            const double y = (p.y-K.at<double>(1,2))/K.at<double>(1,1);
            points.push_back({Eigen::Vector3d(x,y,1)*(ref.scale/rho),
                              sample(reference.pyramid[l],p.x,p.y),
                              relative_sigma});
        }
        const int required = std::max(min_points_, int(std::ceil(min_visible_*points.size())));
        const auto objective = [&](const Alignment& a) {
            System s = evaluate(a, points, current[l], K, huber_, pixel_noise_, motion_weight_);
            if (!tracks.empty()) {
                const double weight = epipolar_weight_ / (1 << l);
                if (l < 2) addEpipolar(a.cr, tracks, K_, weight, s);
                // 小基线时极线只约束方向。用运动预测限制突然切换到远处的局部极小值。
                const SE3 delta = a.cr * rc_prior;
                const Eigen::Vector3d rotation = logSO3(delta.linear());
                // 近零扰动下采用单位雅可比，0.1 rad 或 0.1 个局部单位相当于 1 px。
                const double wr = s.count * weight * weight * 100;
                const double wt = wr / (ref.scale * ref.scale);
                s.cost += 0.5 * (wr * rotation.squaredNorm() + wt * delta.translation().squaredNorm());
                s.H.diagonal().head<3>().array() += wt;
                s.H.diagonal().segment<3>(3).array() += wr;
                s.g.head<3>() += wt * delta.translation();
                s.g.segment<3>(3) += wr * rotation;
            }
            return s;
        };
        System sys = objective(state);
        if (sys.count < required) {
            if (l == 0) return false;
            continue;
        }
        double lambda = lambda_;
        for (int i = 0; i < iterations_; ++i) {
            Mat8 H = sys.H;
            H.diagonal() *= 1+lambda;
            const Vec8 d = H.ldlt().solve(-sys.g);
            if (!d.allFinite() || d.norm() < 1e-7) break;
            const auto trial = step(state,d);
            const auto candidate = objective(trial);
            if (trial.gain > 0.25 && trial.gain < 4 && candidate.count >= required &&
                candidate.cost/candidate.count < sys.cost/sys.count) {
                state = trial;
                sys = candidate;
                lambda *= 0.5;
            } else {
                lambda *= 10;
            }
        }
        if (l == 0) {
            TrackStats result{sys.count,sys.error/sys.count,double(sys.inliers)/sys.count};
            if (stats) *stats = result;
            // 只用光度观测检查退化，防止运动先验让无纹理区域的 Hessian 假满秩。
            if (!tracks.empty())
                sys.H = evaluate(state, points, current[l], K, huber_, pixel_noise_, motion_weight_).H;
            if (result.mean_residual > max_error_ || result.inlier_ratio < min_inliers_ ||
                sys.H.diagonal().minCoeff() <= 0) return false;
            const auto scale = sys.H.diagonal().cwiseSqrt().cwiseInverse().asDiagonal();
            const Mat8 normalized = scale*sys.H*scale;
            if (normalized.ldlt().vectorD().minCoeff() < 1e-8) return false;
        }
    }
    *pose = ref.T_wc*state.cr.inverse();
    // 连续预测与转置求逆会放大正交性误差，每次输出时恢复单位旋转。
    pose->linear() = Eigen::Quaterniond(pose->linear()).normalized().toRotationMatrix();
    return true;
}
}  // namespace sdslam
