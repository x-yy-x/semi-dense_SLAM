#include "sdslam/frontend/fixed_depth_tracker.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/video/tracking.hpp>

namespace sdslam {

bool FixedDepthTracker::trackFlow(const Frame& frame, const Keyframe& target,
               SE3* pose, TrackStats* stats) const {
    const auto& prev = target.pyramid.front();
    std::vector<cv::Point2f> a, b, back;
    cv::goodFeaturesToTrack(prev, a, 400, 0.01, 10);
    if (a.size() < 30) return false;
    std::vector<uchar> ok, reverse;
    std::vector<float> err, back_err;
    cv::calcOpticalFlowPyrLK(prev, frame.gray, a, b, ok, err);
    cv::calcOpticalFlowPyrLK(frame.gray, prev, b, back, reverse, back_err);
    std::vector<cv::Point3f> xyz;
    std::vector<cv::Point2f> uv;
    for (size_t i=0; i<a.size(); ++i) {
        if (!ok[i] || !reverse[i] || err[i]>25 || cv::norm(a[i]-back[i])>1) continue;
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
