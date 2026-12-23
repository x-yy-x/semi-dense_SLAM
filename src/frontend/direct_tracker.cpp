#include "sdslam/frontend/tracker.h"

#include "sdslam/core/geometry.h"
#include <Eigen/Cholesky>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>

namespace sdslam {
namespace {
using Vec8 = Eigen::Matrix<double, 8, 1>;
using Mat8 = Eigen::Matrix<double, 8, 8>;
struct Sample {
    Eigen::Vector3d xyz;
    double gray;
    double weight = 1.0;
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

// 调用方确保坐标及相邻像素在图内。
double sample(const cv::Mat& image, double u, double v) {
    const int x = int(u), y = int(v);
    const double a = u - x, b = v - y;
    const auto* top = image.ptr<uchar>(y) + x;
    const auto* bottom = image.ptr<uchar>(y + 1) + x;
    return (1-b)*((1-a)*top[0]+a*top[1]) + b*((1-a)*bottom[0]+a*bottom[1]);
}

// 投影到当前帧，累积加权光度误差。位姿采用左扰动，最后两维补偿曝光。
System evaluate(const Alignment& state, const std::vector<Sample>& points,
                const cv::Mat& image, const cv::Mat& K, double delta) {
    System sys;
    const double fx = K.at<double>(0,0), fy = K.at<double>(1,1);
    for (const auto& p : points) {
        const Eigen::Vector3d q = state.cr * p.xyz;
        if (q.z() <= 0) continue;
        const double x = q.x()/q.z(), y = q.y()/q.z();
        const double u = fx*x + K.at<double>(0,2), v = fy*y + K.at<double>(1,2);
        if (!(u >= 1 && v >= 1 && u < image.cols-2 && v < image.rows-2)) continue;
        const double r = sample(image,u,v) - state.gain*p.gray - state.bias;
        const double e = std::abs(r);
        const double base_weight = p.weight;
        const double weight = base_weight * (e <= delta ? 1.0 : delta / e);
        sys.cost += base_weight * (e <= delta ? 0.5*r*r : delta*(e-0.5*delta));
        sys.error += base_weight * e;
        ++sys.count;
        if (e <= delta) ++sys.inliers;
        const double a = fx*0.5*(sample(image,u+1,v)-sample(image,u-1,v));
        const double b = fy*0.5*(sample(image,u,v+1)-sample(image,u,v-1));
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
    if (!(huber_ > 0 && lambda_ > 0 && iterations_ > 0 && min_points_ >= 8 &&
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
    auto reference = processor_.process(ref.pyramid[0], K_);
    if (mapped) {
        cv::findNonZero(depth.valid == 1, reference.pixels[0]);
    }
    std::vector<cv::Mat> current;
    cv::Mat blurred;
    cv::GaussianBlur(frame.gray, blurred, cv::Size(5,5), 1.0);
    cv::buildPyramid(blurred, current, int(reference.pyramid.size())-1);
    Alignment state{prior.inverse()*ref.T_wc};
    for (int l = int(current.size())-1; l >= 0; --l) {
        const auto& K = reference.intrinsics[l];
        std::vector<Sample> points;
        // 保留原图有效深度点，避免粗层选点与深度位置错开。
        for (const auto& full : reference.pixels[0]) {
            const cv::Point2d p(double(full.x)/(1 << l),double(full.y)/(1 << l));
            if (p.x >= current[l].cols-1 || p.y >= current[l].rows-1) continue;
            const double rho = depth.rho.at<float>(full);
            if (depth.valid.at<uchar>(full) != 1 || !std::isfinite(rho) || rho <= 0) continue;
            double depth_weight = 1.0;
            // 使用逆深度不确定性加权：相对不确定度越大，对光度跟踪的贡献越小。
            if (!depth.sigma.empty() && depth.sigma.type() == CV_32F &&
                depth.sigma.size() == depth.rho.size()) {
                const double sigma = depth.sigma.at<float>(full);
                if (!std::isfinite(sigma) || sigma <= 0) continue;
                const double relative_sigma = sigma / rho;
                if (mapped && relative_sigma > 0.25) continue;
                const double ratio = relative_sigma / 0.15;
                depth_weight = 1.0 / (1.0 + ratio * ratio);
                depth_weight = std::max(0.05, depth_weight);
            }
            const double x = (p.x-K.at<double>(0,2))/K.at<double>(0,0);
            const double y = (p.y-K.at<double>(1,2))/K.at<double>(1,1);
            points.push_back({Eigen::Vector3d(x,y,1)*(ref.scale/rho),
                              sample(reference.pyramid[l],p.x,p.y),
                              depth_weight});
        }
        const int required = std::max(min_points_, int(std::ceil(min_visible_*points.size())));
        System sys = evaluate(state, points, current[l], K, huber_);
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
            const auto candidate = evaluate(trial,points,current[l],K,huber_);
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
            // 无纹理或单向边缘不能约束全部运动分量，阻尼不能替代真实观测。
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
