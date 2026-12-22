#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace sdslam {

// 针孔相机内参与径向切向畸变系数。
struct CameraIntrinsics {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
    double k3 = 0.0;
    int width = 0;
    int height = 0;

    cv::Mat K() const;
    cv::Mat D() const;
};

// 相机模型：负责去畸变与像素/归一化坐标互转。
// 构造时一次性生成去畸变查找表，后续每帧 remap 即可。
class Camera {
public:
    explicit Camera(const CameraIntrinsics& intrinsics);

    const CameraIntrinsics& intrinsics() const { return intrinsics_; }
    const cv::Mat& rectifiedK() const { return rectifiedK_; }

    // 去畸变后的有效针孔内参：K 与 rectifiedK() 一致，畸变系数清零。
    CameraIntrinsics rectifiedIntrinsics() const;

    // 相机系 3D 点投影到像素坐标；z 必须为正。
    Eigen::Vector2d project(const Eigen::Vector3d& p_c) const;

    // 像素坐标加深度反投影到相机系。
    Eigen::Vector3d unproject(const Eigen::Vector2d& uv, double depth) const;

    // 去畸变；输入输出均为单通道或三通道图像。
    cv::Mat undistort(const cv::Mat& raw) const;

private:
    CameraIntrinsics intrinsics_;
    cv::Mat K_;
    cv::Mat D_;
    cv::Mat rectifiedK_;
    cv::Mat map1_;
    cv::Mat map2_;
    cv::Size size_;
};

}  // namespace sdslam
