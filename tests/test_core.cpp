#include <cmath>
#include <iostream>
#include <memory>

#include <opencv2/core.hpp>

#include "sdslam/core/camera.h"
#include "sdslam/core/map.h"

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << "FAIL: " #condition " @ line " << __LINE__ << "\n"; \
            return 1;                                                        \
        }                                                                    \
    } while (false)

int main() {
    // 1. 投影与反投影应能往返。
    sdslam::CameraIntrinsics intrinsics;
    intrinsics.fx = 500.0;
    intrinsics.fy = 500.0;
    intrinsics.cx = 320.0;
    intrinsics.cy = 240.0;
    intrinsics.width = 640;
    intrinsics.height = 480;

    sdslam::Camera camera(intrinsics);
    const Eigen::Vector3d point(0.3, -0.2, 2.0);
    const Eigen::Vector2d pixel = camera.project(point);
    const Eigen::Vector3d recovered = camera.unproject(pixel, point.z());
    CHECK((recovered - point).norm() < 1e-9);

    // 2. 无畸变时去畸变后的尺寸不变。
    cv::Mat blank(480, 640, CV_8UC1, cv::Scalar(128));
    const cv::Mat undistorted = camera.undistort(blank);
    CHECK(!undistorted.empty());
    CHECK(undistorted.size() == blank.size());

    // 3. 地图能分配编号并保存参考关键帧。
    sdslam::Map map;
    auto keyframe = std::make_shared<sdslam::Keyframe>();
    keyframe->T_wc = sdslam::SE3::Identity();
    const int id = map.addKeyframe(keyframe);
    CHECK(id == 0);
    map.setReference(keyframe);
    CHECK(map.reference() == keyframe);
    CHECK(map.size() == 1);

    map.updatePose(id, sdslam::SE3::Identity());
    CHECK(map.keyframes().front()->T_wc.isApprox(sdslam::SE3::Identity()));

    std::cout << "test_core passed\n";
    return 0;
}
