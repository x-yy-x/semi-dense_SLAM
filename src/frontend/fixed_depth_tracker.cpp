#include "sdslam/frontend/fixed_depth_tracker.h"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <bitset>
#include <random>
#include <Eigen/SVD>
#include <opencv2/video/tracking.hpp>

namespace sdslam {

// 用前一帧到当前帧的光流独立检查大步长。参考关键帧可能早于上一帧，
// 因此同一批地图点要分别投影到上帧和候选位姿，不能直接把宿主像素当作上帧像素。
bool FixedDepthTracker::consistentMotion(const Frame& frame, const Keyframe& ref,
                                          const SE3& candidate) const {
    const SE3 step = candidate.inverse() * last_.T_wc;
    if (step.translation().norm() < 0.01 * ref.scale &&
        Eigen::AngleAxisd(step.linear()).angle() < 0.01) return true;

    const double fx = K_.at<double>(0,0), fy = K_.at<double>(1,1);
    const double cx = K_.at<double>(0,2), cy = K_.at<double>(1,2);
    const auto project = [&](const Eigen::Vector3d& p) {
        return cv::Point2f(float(fx*p.x()/p.z()+cx), float(fy*p.y()/p.z()+cy));
    };
    const SE3 previous = last_.T_wc.inverse() * ref.T_wc;
    std::vector<cv::Point> valid;
    cv::findNonZero(ref.depth.valid == 1, valid);
    std::vector<cv::Point2f> from, predicted, rotated, measured, back;
    // 固定步长可能恰好是图像行宽的整数倍，打乱后取可复现的子集。
    std::shuffle(valid.begin(), valid.end(), std::mt19937(391));
    if (valid.size() > 240) valid.resize(240);
    for (const auto& px : valid) {
        const double rho = ref.depth.rho.at<float>(px);
        if (!(rho > 0)) continue;
        const Eigen::Vector3d ray((px.x-cx)/fx, (px.y-cy)/fy, 1);
        const Eigen::Vector3d a = previous * (ray * (ref.scale/rho));
        const Eigen::Vector3d b = step * a;
        const Eigen::Vector3d r = step.linear()*a;
        if (a.z() <= 0 || b.z() <= 0 || r.z() <= 0) continue;
        const auto p = project(a);
        if (p.x < 4 || p.y < 4 || p.x >= frame.gray.cols-4 || p.y >= frame.gray.rows-4) continue;
        from.push_back(p);
        predicted.push_back(project(b));
        rotated.push_back(project(r));
    }
    if (from.size() < 24) return false;
    const auto& prev = last_.pyramid.front();
    std::vector<uchar> ok, reverse;
    std::vector<float> error;
    cv::calcOpticalFlowPyrLK(prev,frame.gray,from,measured,ok,error);
    cv::calcOpticalFlowPyrLK(frame.gray,prev,measured,back,reverse,cv::noArray());
    int reliable = 0, agree = 0;
    for (size_t i=0; i<from.size(); ++i) {
        if (!ok[i] || !reverse[i] || error[i] > 20 || cv::norm(back[i]-from[i]) > 1) continue;
        ++reliable;
        // 近似平面上过大的转动和平移可能互相抵消。此时小重投影误差并不可靠。
        const double motion = cv::norm(measured[i]-from[i]);
        if (cv::norm(measured[i]-predicted[i]) < 2.0 &&
            cv::norm(rotated[i]-from[i]) < 4*motion + 2.0) ++agree;
    }
    return reliable >= 24 && agree*2 > reliable;
}

bool FixedDepthTracker::trackRotation(const std::vector<cv::Point2f>& source_pixels,
                                      const std::vector<cv::Point2f>& pixels,
                                      cv::Size size, const Keyframe& target,
                                      SE3* pose, TrackStats* stats) const {
    if (source_pixels.size() < 30) return false;
    const double fx = K_.at<double>(0,0), fy = K_.at<double>(1,1);
    const double cx = K_.at<double>(0,2), cy = K_.at<double>(1,2);
    const auto ray = [&](const cv::Point2f& p) -> Eigen::Vector3d {
        return Eigen::Vector3d((p.x-cx)/fx, (p.y-cy)/fy, 1.0).normalized();
    };
    std::vector<Eigen::Vector3d> from, to;
    for (size_t i = 0; i < source_pixels.size(); ++i) {
        from.push_back(ray(source_pixels[i]));
        to.push_back(ray(pixels[i]));
    }

    // 纯旋转时像素方向满足 b ≈ R*a，与深度无关。用双向 LK 加 RANSAC，
    // 防止少数角点或错误光流把平移伪装成旋转。
    const auto fit = [&](const Eigen::Matrix3d& covariance) -> Eigen::Matrix3d {
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
        d(2,2) = (svd.matrixU()*svd.matrixV().transpose()).determinant() < 0 ? -1.0 : 1.0;
        return svd.matrixU()*d*svd.matrixV().transpose();
    };
    const auto error_px = [&](const Eigen::Matrix3d& R, size_t i) {
        const Eigen::Vector3d q = R*from[i];
        if (q.z() <= 1e-8) return 1e9;
        return std::hypot(fx*q.x()/q.z()+cx-pixels[i].x, fy*q.y()/q.z()+cy-pixels[i].y);
    };
    std::mt19937 rng(391);
    std::uniform_int_distribution<size_t> index(0, from.size()-1);
    size_t best_count = 0;
    Eigen::Matrix3d best = Eigen::Matrix3d::Identity();
    constexpr double threshold_px = 1.3;
    for (int run = 0; run < 30; ++run) {
        const size_t a = index(rng), b = index(rng);
        if (a == b || from[a].cross(from[b]).norm() < 0.08) continue;
        const Eigen::Matrix3d R = fit(to[a]*from[a].transpose() + to[b]*from[b].transpose());
        size_t n = 0;
        for (size_t i = 0; i < from.size(); ++i) if (error_px(R,i) <= threshold_px) ++n;
        if (n > best_count) { best = R; best_count = n; }
    }
    if (best_count < 25 || best_count < 0.8*from.size()) return false;
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < from.size(); ++i)
        if (error_px(best,i) <= threshold_px) covariance += to[i]*from[i].transpose();
    best = fit(covariance);
    const double angle = Eigen::AngleAxisd(best).angle();
    if (!(angle > 0.015 && angle < 0.55)) return false;

    std::bitset<12> cells;
    std::vector<double> errors;
    double min_x = size.width, max_x = 0, min_y = size.height, max_y = 0;
    for (size_t i = 0; i < from.size(); ++i) {
        const double err = error_px(best, i);
        if (!(err <= threshold_px)) continue;
        errors.push_back(err);
        const double x = source_pixels[i].x, y = source_pixels[i].y;
        cells.set(std::min(3,int(x*4/size.width)) + 4*std::min(2,int(y*3/size.height)));
        min_x = std::min(min_x,x); max_x = std::max(max_x,x);
        min_y = std::min(min_y,y); max_y = std::max(max_y,y);
    }
    if (errors.size() < 25 || errors.size() < 0.8*from.size() || cells.count() < 5 ||
        max_x-min_x < 0.3*size.width || max_y-min_y < 0.25*size.height) return false;
    auto mid = errors.begin()+errors.size()/2;
    std::nth_element(errors.begin(),mid,errors.end());
    if (*mid > 0.65) return false;

    *pose = target.T_wc;
    pose->linear() = target.T_wc.linear()*best.transpose();
    *stats = {int(from.size()), 0.0, double(errors.size())/from.size(), true};
    return true;
}

bool FixedDepthTracker::trackFlow(const Frame& frame, const Keyframe& target,
               SE3* pose, TrackStats* stats, bool try_rotation, bool rotation_only) const {
    const auto& prev = target.pyramid.front();
    std::vector<cv::Point2f> a, b, back;
    cv::goodFeaturesToTrack(prev, a, 400, 0.01, 10);
    if (a.size() < 30) return false;
    std::vector<uchar> ok, reverse;
    std::vector<float> err, back_err;
    cv::calcOpticalFlowPyrLK(prev, frame.gray, a, b, ok, err);
    cv::calcOpticalFlowPyrLK(frame.gray, prev, b, back, reverse, back_err);
    if (try_rotation) {
        std::vector<cv::Point2f> observed_source, observed_current;
        for (size_t i=0; i<a.size(); ++i) {
            if (!ok[i] || !reverse[i] || !(err[i] < 22.0) ||
                !(cv::norm(a[i]-back[i]) <= 0.9) ||
                !(b[i].x >= 2 && b[i].x < prev.cols-2 && b[i].y >= 2 && b[i].y < prev.rows-2)) continue;
            observed_source.push_back(a[i]);
            observed_current.push_back(b[i]);
        }
        if (trackRotation(observed_source, observed_current, prev.size(), target, pose, stats)) return true;
    }
    if (rotation_only) return false;
    std::vector<cv::Point3f> xyz;
    std::vector<cv::Point2f> uv;
    for (size_t i=0; i<a.size(); ++i) {
        if (!ok[i] || !reverse[i] || !(err[i] <= 25) || !(cv::norm(a[i]-back[i])<=1)) continue;
        const cv::Point pixel(a[i]);
        const double rho = target.depth.rho.at<float>(pixel);
        if (target.depth.valid.at<uchar>(pixel) != 1 || !(rho > 0)) continue;
        const double z = target.scale / rho;
        xyz.emplace_back(float(z*(a[i].x-K_.at<double>(0,2))/K_.at<double>(0,0)),
                         float(z*(a[i].y-K_.at<double>(1,2))/K_.at<double>(1,1)), float(z));
        uv.push_back(b[i]);
    }
    if (uv.size()<30 || uv.size()<a.size()*0.3) return false;
    cv::Mat r, t, inliers;
    if (!cv::solvePnPRansac(xyz,uv,K_,cv::noArray(),r,t,false,100,3.0,0.99,
                            inliers,cv::SOLVEPNP_ITERATIVE) ||
        inliers.rows < 25 || inliers.rows < uv.size()*0.5) return false;
    cv::Mat R;
    cv::Rodrigues(r,R);
    SE3 cr = SE3::Identity();
    for (int i=0; i<3; ++i) {
        cr.translation()[i] = t.at<double>(i);
        for (int j=0; j<3; ++j) cr.linear()(i,j) = R.at<double>(i,j);
    }
    if (!cr.matrix().allFinite() || cr.translation().norm() > target.scale ||
        Eigen::AngleAxisd(cr.rotation()).angle() > 0.6) return false;
    if (stats) {
        stats->n_pixels = static_cast<int>(uv.size());
        stats->inlier_ratio = double(inliers.rows) / uv.size();
        stats->mean_residual = 0;  // FLOW 无光度残差，导出时留空。
    }
    *pose = target.T_wc * cr.inverse();
    return true;
}

}  // namespace sdslam
