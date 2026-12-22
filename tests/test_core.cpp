#include <cmath>
#include <iostream>
#include <memory>

#include <opencv2/core.hpp>

#include "sdslam/core/camera.h"
#include "sdslam/core/geometry.h"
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

    // 去畸变后的有效内参应清零畸变系数，并与 rectifiedK() 一致。
    const sdslam::CameraIntrinsics rectified = camera.rectifiedIntrinsics();
    CHECK(rectified.k1 == 0.0 && rectified.k2 == 0.0 && rectified.p1 == 0.0 &&
          rectified.p2 == 0.0 && rectified.k3 == 0.0);
    CHECK(rectified.width == 640 && rectified.height == 480);
    CHECK(std::abs(rectified.fx - camera.rectifiedK().at<double>(0, 0)) < 1e-9);
    CHECK(std::abs(rectified.cx - camera.rectifiedK().at<double>(0, 2)) < 1e-9);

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

    // 4. SO(3)/SE(3)/Sim(3) 指数对数往返。
    const Eigen::Vector3d omega(0.1, -0.2, 0.3);
    CHECK((sdslam::logSO3(sdslam::expSO3(omega)) - omega).norm() < 1e-9);

    Eigen::Matrix<double, 6, 1> se3;
    se3 << 0.1, -0.2, 0.3, 0.05, 0.1, -0.15;
    const sdslam::SE3 pose = sdslam::expSE3(se3);
    CHECK((sdslam::logSE3(pose) - se3).norm() < 1e-8);

    Eigen::Matrix<double, 7, 1> sim3;
    sim3 << 0.1, -0.2, 0.3, 0.05, 0.1, -0.15, 0.02;
    const sdslam::Sim3 similarity = sdslam::Sim3::exp(sim3);
    CHECK((similarity.log() - sim3).norm() < 1e-8);

    const Eigen::Vector3d sample(0.2, -0.1, 1.0);
    const Eigen::Vector3d roundtrip =
        similarity.inverse().transform(similarity.transform(sample));
    CHECK((roundtrip - sample).norm() < 1e-9);

    const sdslam::Sim3 identity = similarity * similarity.inverse();
    CHECK(identity.log().norm() < 1e-8);

    // 5. 相对 Sim(3) 能把 from 相机系点变换到 to 相机系。
    const sdslam::Sim3 from_wc = sdslam::sim3FromSE3(pose, 1.0);
    const sdslam::Sim3 to_wc = sdslam::Sim3::Identity();
    const sdslam::Sim3 from_to = sdslam::relativeSim3(from_wc, to_wc);
    const Eigen::Vector3d point_in_to = from_to.transform(sample);
    const Eigen::Vector3d point_in_world = from_wc.transform(sample);
    CHECK((point_in_to - point_in_world).norm() < 1e-9);

    std::cout << "test_core passed\n";
    return 0;
}
