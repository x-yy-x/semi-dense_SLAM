#pragma once
#include <opencv2/imgproc.hpp>
#include "sdslam/core/camera.h"

// 确定性平面渲染，仅供数值测试。深度真值不会传入建图器。
struct MappingSyntheticScene {
    sdslam::CameraIntrinsics camera;
    cv::Mat texture;
    double depth = 4.0;
    MappingSyntheticScene() {
        camera.width = 240; camera.height = 160;
        camera.fx = camera.fy = 220; camera.cx = 120; camera.cy = 80;
        texture.create(160, 240, CV_8U);
        cv::RNG rng(123456);
        rng.fill(texture, cv::RNG::UNIFORM, 40, 210);
        cv::GaussianBlur(texture, texture, cv::Size(3, 3), 0.7);
    }
    cv::Mat render(double x) const {
        cv::Mat image;
        const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, -camera.fx * x / depth, 0, 1, 0);
        cv::warpAffine(texture, image, warp, texture.size(), cv::INTER_LINEAR);
        return image;
    }
};
