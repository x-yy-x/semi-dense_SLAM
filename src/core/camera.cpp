#include "sdslam/core/camera.h"

#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace sdslam {

cv::Mat CameraIntrinsics::K() const {
    return (cv::Mat_<double>(3, 3) << fx, 0.0, cx,
                                      0.0, fy, cy,
                                      0.0, 0.0, 1.0);
}

cv::Mat CameraIntrinsics::D() const {
    return (cv::Mat_<double>(1, 5) << k1, k2, p1, p2, k3);
}

CameraIntrinsics Camera::rectifiedIntrinsics() const {
    CameraIntrinsics result;
    result.fx = rectifiedK_.at<double>(0, 0);
    result.fy = rectifiedK_.at<double>(1, 1);
    result.cx = rectifiedK_.at<double>(0, 2);
    result.cy = rectifiedK_.at<double>(1, 2);
    result.k1 = result.k2 = result.p1 = result.p2 = result.k3 = 0.0;
    result.width = intrinsics_.width;
    result.height = intrinsics_.height;
    return result;
}

Camera::Camera(const CameraIntrinsics& intrinsics) : intrinsics_(intrinsics) {
    if (intrinsics_.width <= 0 || intrinsics_.height <= 0) {
        throw std::invalid_argument("相机图像尺寸必须为正");
    }
    size_ = cv::Size(intrinsics_.width, intrinsics_.height);
    K_ = intrinsics_.K();
    D_ = intrinsics_.D();

    // alpha=0 只保留有效像素，去畸变后画面不会出现黑边。
    rectifiedK_ = cv::getOptimalNewCameraMatrix(K_, D_, size_, 0.0, size_);
    cv::initUndistortRectifyMap(K_, D_, cv::Mat(), rectifiedK_, size_,
                                CV_16SC2, map1_, map2_);
}

Eigen::Vector2d Camera::project(const Eigen::Vector3d& p_c) const {
    const double fx = rectifiedK_.at<double>(0, 0);
    const double fy = rectifiedK_.at<double>(1, 1);
    const double cx = rectifiedK_.at<double>(0, 2);
    const double cy = rectifiedK_.at<double>(1, 2);
    const double inv_z = 1.0 / p_c.z();
    return Eigen::Vector2d(fx * p_c.x() * inv_z + cx,
                           fy * p_c.y() * inv_z + cy);
}

Eigen::Vector3d Camera::unproject(const Eigen::Vector2d& uv, double depth) const {
    const double fx = rectifiedK_.at<double>(0, 0);
    const double fy = rectifiedK_.at<double>(1, 1);
    const double cx = rectifiedK_.at<double>(0, 2);
    const double cy = rectifiedK_.at<double>(1, 2);
    return Eigen::Vector3d((uv.x() - cx) / fx * depth,
                           (uv.y() - cy) / fy * depth,
                           depth);
}

cv::Mat Camera::undistort(const cv::Mat& raw) const {
    if (raw.empty()) {
        return cv::Mat();
    }
    cv::Mat result;
    cv::remap(raw, result, map1_, map2_, cv::INTER_LINEAR);
    return result;
}

}  // namespace sdslam
