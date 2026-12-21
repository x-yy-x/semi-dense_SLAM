#include <cmath>
#include <iostream>
#include <limits>
#include <random>

#include "sdslam/mapping/triangulation.h"

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << "FAIL: " #condition " @ line " << __LINE__ << "\n"; \
            return 1;                                                        \
        }                                                                    \
    } while (false)

namespace {

// 合成图像的有效内参；不调用 Camera，避免再次改变已定义的针孔 K。
sdslam::CameraIntrinsics makeCamera() {
    sdslam::CameraIntrinsics camera;
    camera.fx = 500.0;
    camera.fy = 510.0;
    camera.cx = 320.0;
    camera.cy = 240.0;
    camera.width = 640;
    camera.height = 480;
    return camera;
}

// 测试观测由已知三维点独立投影生成，不依赖待测三角化输出。
Eigen::Vector2d project(const sdslam::CameraIntrinsics& camera,
                        const Eigen::Vector3d& point) {
    return Eigen::Vector2d(camera.fx * point.x() / point.z() + camera.cx,
                           camera.fy * point.y() / point.z() + camera.cy);
}

}  // namespace

int main() {
    using sdslam::TriangulationStatus;
    const auto camera = makeCamera();
    sdslam::Keyframe reference;
    sdslam::Keyframe current;
    current.T_wc.translation().x() = 0.2;
    sdslam::Sim3 relative = sdslam::relativeSim3(
        sdslam::sim3FromSE3(reference.T_wc, reference.scale),
        sdslam::sim3FromSE3(current.T_wc, current.scale));

    // 当前相机沿世界 +x 移动，对应点必须向左；rho 是 1/Z 而非 1/range。
    CHECK((relative.translation - Eigen::Vector3d(-0.2, 0.0, 0.0)).norm() < 1e-12);
    const Eigen::Vector3d point(0.6, -0.3, 3.0);
    const Eigen::Vector2d uv_reference = project(camera, point);
    const Eigen::Vector2d uv_current = project(camera, relative.transform(point));
    CHECK(uv_current.x() < uv_reference.x());
    auto result = sdslam::triangulate(uv_reference, uv_current, camera, camera, relative);
    CHECK(result.status == TriangulationStatus::kSuccess);
    CHECK((result.point_reference - point).norm() < 1e-9);
    CHECK(std::abs(result.rho_reference - 1.0 / 3.0) < 1e-10);
    CHECK(std::abs(result.rho_reference - 1.0 / point.norm()) > 1e-3);
    CHECK(result.reprojection_error_pixels < 1e-9);

    // 相反的相机运动也应恢复相同参考深度。
    auto reverse_motion = relative;
    reverse_motion.translation.x() = 0.2;
    result = sdslam::triangulate(uv_reference,
        project(camera, reverse_motion.transform(point)), camera, camera, reverse_motion);
    CHECK(result.status == TriangulationStatus::kSuccess);
    CHECK((result.point_reference - point).norm() < 1e-9);

    // 非单位世界姿态、不同局部尺度、不同内参：通过世界系独立生成观测。
    reference.T_wc.linear() = Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitY()).toRotationMatrix();
    reference.T_wc.translation() = Eigen::Vector3d(1.0, -0.2, 0.3);
    reference.scale = 1.7;
    current.T_wc.linear() = Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitX()).toRotationMatrix();
    current.T_wc.translation() = Eigen::Vector3d(1.4, -0.1, 0.4);
    current.scale = 0.8;
    auto other_camera = camera;
    other_camera.fx = 470.0;
    other_camera.fy = 490.0;
    other_camera.cx = 310.0;
    relative = sdslam::relativeSim3(
        sdslam::sim3FromSE3(reference.T_wc, reference.scale),
        sdslam::sim3FromSE3(current.T_wc, current.scale));
    for (int i = 0; i < 100; ++i) {
        const Eigen::Vector3d sample(-0.4 + 0.08 * (i % 10),
                                     -0.25 + 0.05 * (i / 10), 2.0 + 0.03 * i);
        const Eigen::Vector3d world = reference.transformToWorld(sample);
        const Eigen::Vector3d target = current.T_wc.linear().transpose() *
            (world - current.T_wc.translation()) / current.scale;
        CHECK((relative.transform(sample) - target).norm() < 1e-12);
        const auto a = project(camera, sample);
        const auto b = project(other_camera, target);
        const auto recovered = sdslam::triangulate(a, b, camera, other_camera, relative);
        CHECK(recovered.status == TriangulationStatus::kSuccess);
        CHECK((recovered.point_reference - sample).norm() < 1e-8);
        CHECK((recovered.point_current - target).norm() < 1e-8);
        CHECK((reference.transformToWorld(recovered.point_reference) -
               current.transformToWorld(recovered.point_current)).norm() < 1e-8);
        const auto swapped = sdslam::triangulate(b, a, other_camera, camera, relative.inverse());
        CHECK(swapped.status == TriangulationStatus::kSuccess);
        CHECK((swapped.point_reference - target).norm() < 1e-8);
    }

    relative = sdslam::Sim3::Identity();
    CHECK(sdslam::triangulate(uv_reference, uv_reference, camera, camera, relative).status ==
          TriangulationStatus::kInsufficientBaseline);
    relative.rotation = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitY()).toRotationMatrix();
    CHECK(sdslam::triangulate(uv_reference, project(camera, relative.transform(point)),
          camera, camera, relative).status == TriangulationStatus::kInsufficientBaseline);
    relative = sdslam::Sim3::Identity();
    relative.translation.x() = -0.2;
    CHECK(sdslam::triangulate(uv_reference, uv_reference, camera, camera, relative).status ==
          TriangulationStatus::kInsufficientParallax);
    const Eigen::Vector3d distant(0.6, -0.3, 1e6);
    CHECK(sdslam::triangulate(project(camera, distant),
          project(camera, relative.transform(distant)), camera, camera, relative).status ==
          TriangulationStatus::kInsufficientParallax);
    auto tiny_baseline = relative;
    tiny_baseline.translation.x() = -1e-9;
    CHECK(sdslam::triangulate(uv_reference, uv_current, camera, camera, tiny_baseline).status ==
          TriangulationStatus::kInsufficientBaseline);

    // 反向视差对应负深度；大垂直错配应被双向重投影门限拒绝。
    auto wrong_pixel = uv_reference;
    wrong_pixel.x() += 20.0;
    result = sdslam::triangulate(uv_reference, wrong_pixel, camera, camera, relative);
    CHECK(result.status == TriangulationStatus::kBehindCamera);
    CHECK(result.rho_reference == 0.0 && result.point_reference.isZero());
    wrong_pixel = uv_current;
    wrong_pixel.y() += 15.0;
    CHECK(sdslam::triangulate(uv_reference, wrong_pixel, camera, camera, relative).status ==
          TriangulationStatus::kReprojectionError);
    // 参考帧前方、当前帧后方同样不能接受。
    auto forward_motion = sdslam::Sim3::Identity();
    forward_motion.translation = Eigen::Vector3d(-0.2, 0.0, -5.0);
    CHECK(sdslam::triangulate(uv_reference, project(camera, forward_motion.transform(point)),
          camera, camera, forward_motion).status == TriangulationStatus::kBehindCamera);

    CHECK(sdslam::triangulate(Eigen::Vector2d(-0.1, 20.0), uv_current,
          camera, camera, relative).status == TriangulationStatus::kOutOfBounds);
    CHECK(sdslam::triangulate(uv_reference, Eigen::Vector2d(640.0, 20.0),
          camera, camera, relative).status == TriangulationStatus::kOutOfBounds);
    auto bad_camera = camera;
    bad_camera.fx = 0.0;
    CHECK(sdslam::triangulate(uv_reference, uv_current, bad_camera, camera, relative).status ==
          TriangulationStatus::kInvalidInput);
    bad_camera = camera;
    bad_camera.k1 = 0.1;
    CHECK(sdslam::triangulate(uv_reference, uv_current, camera, bad_camera, relative).status ==
          TriangulationStatus::kInvalidInput);
    auto bad_transform = relative;
    bad_transform.scale = -1.0;
    CHECK(sdslam::triangulate(uv_reference, uv_current, camera, camera, bad_transform).status ==
          TriangulationStatus::kInvalidInput);
    bad_transform = relative;
    bad_transform.rotation(0, 0) = -1.0;
    CHECK(sdslam::triangulate(uv_reference, uv_current, camera, camera, bad_transform).status ==
          TriangulationStatus::kInvalidInput);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(sdslam::triangulate(Eigen::Vector2d(nan, 20.0), uv_current,
          camera, camera, relative).status == TriangulationStatus::kInvalidInput);
    sdslam::TriangulationOptions bad_options;
    bad_options.min_parallax_radians = 0.0;
    CHECK(sdslam::triangulate(uv_reference, uv_current, camera, camera, relative,
          bad_options).status == TriangulationStatus::kInvalidInput);

    // 固定种子、已知基线与 0.2 px 噪声；分母包含全部 500 个候选。
    std::mt19937 generator(42);
    std::uniform_real_distribution<double> coordinate(-0.5, 0.5);
    std::uniform_real_distribution<double> depth(2.0, 6.0);
    std::normal_distribution<double> noise(0.0, 0.2);
    relative.translation.x() = -0.3;
    int accepted = 0;
    int accurate = 0;
    for (int i = 0; i < 500; ++i) {
        // 分步采样，避免不同编译器的函数参数求值顺序影响数据集。
        const double x = coordinate(generator);
        const double y = coordinate(generator);
        const double z = depth(generator);
        const Eigen::Vector3d sample(x, y, z);
        auto a = project(camera, sample);
        auto b = project(camera, relative.transform(sample));
        a.x() += noise(generator);
        a.y() += noise(generator);
        b.x() += noise(generator);
        b.y() += noise(generator);
        result = sdslam::triangulate(a, b, camera, camera, relative);
        if (result.status == TriangulationStatus::kSuccess) {
            ++accepted;
            CHECK(std::isfinite(result.rho_reference));
            if (std::abs(result.depth_reference - z) / z < 0.05) {
                ++accurate;
            }
        }
    }
    CHECK(accepted >= 475);
    CHECK(accurate >= 400);
    std::cout << "synthetic geometry: accepted=" << accepted
              << "/500, relative depth error < 5%=" << accurate << "/500\n";
    std::cout << "test_mapping passed\n";
    return 0;
}
