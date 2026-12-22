#include <cmath>
#include <iostream>
#include <limits>

#include "sdslam/mapping/keyframe_manager.h"

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << "FAIL: " #condition " @ line " << __LINE__ << "\n"; \
            return 1;                                                        \
        }                                                                    \
    } while (false)

namespace {

// 小尺寸有效针孔相机，整数视差用于验证离散传播的精确世界坐标。
sdslam::CameraIntrinsics makeCamera() {
    sdslam::CameraIntrinsics camera;
    camera.fx = 40.0;
    camera.fy = 40.0;
    camera.cx = 32.0;
    camera.cy = 24.0;
    camera.width = 64;
    camera.height = 48;
    return camera;
}

// 空洞必须显式初始化为 valid=0，不能使用 Mock 的全图收敛深度。
sdslam::DepthMap blankDepth() {
    sdslam::DepthMap depth;
    depth.width = 64;
    depth.height = 48;
    depth.rho = cv::Mat::zeros(48, 64, CV_32F);
    depth.sigma = cv::Mat::zeros(48, 64, CV_32F);
    depth.valid = cv::Mat::zeros(48, 64, CV_8U);
    return depth;
}

// 为特定像素设置已知深度分布，状态由用例明确指定。
void setDepth(sdslam::DepthMap* depth, int x, int y, float rho, float sigma, unsigned char valid) {
    depth->rho.at<float>(y, x) = rho;
    depth->sigma.at<float>(y, x) = sigma;
    depth->valid.at<unsigned char>(y, x) = valid;
}

// 独立反投影，用来检查传播前后世界点；不调用待测模块。
Eigen::Vector3d unproject(const sdslam::CameraIntrinsics& camera, const Eigen::Vector2d& pixel, double rho) {
    return Eigen::Vector3d((pixel.x() - camera.cx) / camera.fx,
                           (pixel.y() - camera.cy) / camera.fy, 1.0) / rho;
}

}  // namespace

int main() {
    using sdslam::DepthPropagationStatus;
    using sdslam::KeyframeDecisionStatus;
    using sdslam::KeyframeCreationStatus;
    const auto camera = makeCamera();
    const auto identity = sdslam::Sim3::Identity();
    const Eigen::Vector2d pixel(25.0, 21.0);
    auto projected = sdslam::projectDepth(pixel, 0.5, 0.004, 1, camera, camera, identity);
    CHECK(projected.status == DepthPropagationStatus::kSuccess);
    CHECK((projected.pixel - pixel).norm() < 1e-12);
    CHECK(std::abs(projected.rho - 0.5) < 1e-12);
    CHECK(std::abs(projected.sigma - 0.004) < 1e-12 && projected.valid == 1);
    auto scaled = identity;
    scaled.scale = 2.0;
    projected = sdslam::projectDepth(pixel, 0.5, 0.004, 2, camera, camera, scaled);
    CHECK(projected.status == DepthPropagationStatus::kSuccess);
    CHECK(std::abs(projected.rho - 0.25) < 1e-12);
    CHECK(std::abs(projected.sigma - 0.002) < 1e-12 && projected.valid == 2);

    // 额外方差按平方相加，收敛点在不确定度增大后应降级。
    sdslam::DepthPropagationOptions propagation_options;
    propagation_options.process_sigma = 0.02;
    projected = sdslam::projectDepth(pixel, 0.5, 0.004, 1, camera, camera, identity, propagation_options);
    CHECK(projected.status == DepthPropagationStatus::kSuccess);
    CHECK(std::abs(projected.sigma - std::hypot(0.004, 0.02)) < 1e-12);
    CHECK(projected.valid == 2);

    // 不同世界姿态与局部尺度；连续投影保持同一个世界点。
    sdslam::Keyframe reference;
    reference.T_wc.linear() = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitY()).toRotationMatrix();
    reference.T_wc.translation() = Eigen::Vector3d(0.3, -0.2, 0.1);
    reference.scale = 1.7;
    sdslam::Keyframe target;
    target.T_wc.linear() = Eigen::AngleAxisd(-0.05, Eigen::Vector3d::UnitX()).toRotationMatrix();
    target.T_wc.translation() = Eigen::Vector3d(0.5, -0.1, 0.2);
    target.scale = 0.8;
    const auto relative = sdslam::relativeSim3(sdslam::sim3FromSE3(reference.T_wc, reference.scale),
                                               sdslam::sim3FromSE3(target.T_wc, target.scale));
    double largest_world_error = 0.0;
    for (int i = 0; i < 100; ++i) {
        const Eigen::Vector2d p(20.0 + i % 10, 18.0 + i / 10);
        const double rho = 0.2 + 0.003 * i;
        projected = sdslam::projectDepth(p, rho, 0.001, 1, camera, camera, relative);
        CHECK(projected.status == DepthPropagationStatus::kSuccess);
        const Eigen::Vector3d before = reference.transformToWorld(unproject(camera, p, rho));
        const Eigen::Vector3d after = target.transformToWorld(unproject(camera, projected.pixel, projected.rho));
        largest_world_error = std::max(largest_world_error, (before - after).norm());
        CHECK((before - after).norm() < 1e-10);
        // 数值差分仅使用独立三维变换，检查方差传播雅可比。
        const double epsilon = 1e-6;
        const double plus = 1.0 / relative.transform(unproject(camera, p, rho + epsilon)).z();
        const double minus = 1.0 / relative.transform(unproject(camera, p, rho - epsilon)).z();
        const double expected_sigma = std::abs((plus - minus) / (2.0 * epsilon)) * 0.001;
        CHECK(std::abs(projected.sigma - expected_sigma) < 1e-10);
    }
    std::cout << "Sim3 propagation: 100/100, max world error=" << largest_world_error << "\n";

    CHECK(sdslam::projectDepth(pixel, 0.5, 0.2, 2, camera, camera, identity).status == DepthPropagationStatus::kUncertain);
    CHECK(sdslam::projectDepth(pixel, 0.5, 0.004, 0, camera, camera, identity).status == DepthPropagationStatus::kInvalidInput);
    auto behind = identity;
    behind.translation.z() = -5.0;
    CHECK(sdslam::projectDepth(pixel, 0.5, 0.004, 1, camera, camera, behind).status == DepthPropagationStatus::kBehindCamera);
    auto pole = identity;
    pole.translation.z() = -1.98;
    CHECK(sdslam::projectDepth(pixel, 0.5, 0.004, 1, camera, camera, pole).status == DepthPropagationStatus::kUncertain);
    auto outside = identity;
    outside.translation.x() = 100.0;
    CHECK(sdslam::projectDepth(pixel, 0.5, 0.004, 1, camera, camera, outside).status == DepthPropagationStatus::kOutOfBounds);
    auto invalid = identity;
    invalid.scale = -1.0;
    CHECK(sdslam::projectDepth(pixel, 0.5, 0.004, 1, camera, camera, invalid).status == DepthPropagationStatus::kInvalidInput);

    auto depth = blankDepth();
    setDepth(&depth, 25, 21, 0.5f, 0.004f, 1);
    setDepth(&depth, 26, 21, 0.4f, 0.003f, 2);
    auto propagated = sdslam::propagateDepth(depth, camera, camera, identity);
    CHECK(propagated.status == DepthPropagationStatus::kSuccess);
    CHECK(propagated.stats.output_pixels == 2 && propagated.stats.input_candidates == 2);
    CHECK(propagated.depth.valid.at<unsigned char>(21, 25) == 1);
    CHECK(propagated.depth.valid.at<unsigned char>(21, 26) == 2);
    CHECK(propagated.depth.rho.at<float>(0, 0) == 0.0f && propagated.depth.sigma.at<float>(0, 0) == 0.0f);
    CHECK(propagated.source_pixels.at<cv::Vec2i>(0, 0) == cv::Vec2i(-1, -1));
    CHECK(propagated.source_pixels.at<cv::Vec2i>(21, 25) == cv::Vec2i(25, 21));
    CHECK(propagated.depth.rho.data != depth.rho.data);
    propagated.depth.rho.at<float>(21, 25) = 9.0f;
    CHECK(depth.rho.at<float>(21, 25) == 0.5f);

    // 压缩横向视场，把三个源像素落到同一目标格子：近表面选最小 sigma，
    // 远表面即使 sigma 更小也不能穿过遮挡；两个兼容点不做独立高斯融合。
    auto collision_depth = blankDepth();
    setDepth(&collision_depth, 25, 24, 0.5f, 0.002f, 1);
    setDepth(&collision_depth, 26, 24, 0.499f, 0.001f, 1);
    setDepth(&collision_depth, 30, 24, 0.2f, 0.0001f, 1);
    auto narrow = camera;
    narrow.fx = 0.1;
    propagated = sdslam::propagateDepth(collision_depth, camera, narrow, identity);
    CHECK(propagated.status == DepthPropagationStatus::kSuccess);
    CHECK(propagated.stats.output_pixels == 1 && propagated.stats.compatible_collisions == 1 && propagated.stats.occluded == 1);
    CHECK(propagated.depth.rho.at<float>(24, 32) == 0.499f);
    CHECK(propagated.depth.sigma.at<float>(24, 32) == 0.001f);
    CHECK(propagated.source_pixels.at<cv::Vec2i>(24, 32) == cv::Vec2i(26, 24));

    auto malformed = depth;
    malformed.sigma = cv::Mat(48, 64, CV_64F);
    CHECK(sdslam::propagateDepth(malformed, camera, camera, identity).status == DepthPropagationStatus::kInvalidInput);
    CHECK(sdslam::propagateDepth(sdslam::DepthMap{}, camera, camera, identity).status == DepthPropagationStatus::kInvalidInput);
    auto sparse = blankDepth();
    setDepth(&sparse, 25, 21, std::numeric_limits<float>::quiet_NaN(), 0.001f, 1);
    setDepth(&sparse, 26, 21, 0.5f, -0.001f, 1);
    setDepth(&sparse, 27, 21, 0.5f, 0.001f, 3);
    propagated = sdslam::propagateDepth(sparse, camera, camera, identity);
    CHECK(propagated.status == DepthPropagationStatus::kSuccess);
    CHECK(propagated.stats.rejected == 3 && propagated.stats.output_pixels == 0);
    CHECK(cv::countNonZero(propagated.depth.valid) == 0);

    // 关键帧策略：仅可信收敛点参与深度中值，所有平移/深度使用统一尺度。
    reference = sdslam::Keyframe{};
    reference.timestamp = 1.0;
    reference.depth = blankDepth();
    for (int y = 20; y < 25; ++y) {
        for (int x = 24; x < 32; ++x) setDepth(&reference.depth, x, y, 0.5f, 0.004f, 1);
    }
    auto current = identity;
    current.translation.x() = 0.19;
    auto decision = sdslam::decideKeyframe(reference, current, 3);
    CHECK(decision.status == KeyframeDecisionStatus::kKeepReference);
    CHECK(decision.usable_depths == 40 && std::abs(decision.median_local_depth - 2.0) < 1e-12);
    current.translation.x() = 0.21;
    decision = sdslam::decideKeyframe(reference, current, 3);
    CHECK(decision.status == KeyframeDecisionStatus::kCreate && decision.translation_trigger);
    CHECK(std::abs(decision.translation_ratio - 0.105) < 1e-12);
    CHECK(sdslam::decideKeyframe(reference, current, 2).status == KeyframeDecisionStatus::kTooSoon);
    reference.scale = 3.0;
    current.scale = 3.0;
    current.translation.x() *= 3.0;
    decision = sdslam::decideKeyframe(reference, current, 3);
    CHECK(decision.status == KeyframeDecisionStatus::kCreate);
    CHECK(std::abs(decision.translation_ratio - 0.105) < 1e-12);
    // 修改参考位姿模拟回环写回，决策必须读取新位姿而非旧缓存。
    reference.T_wc.translation() = current.translation;
    CHECK(sdslam::decideKeyframe(reference, current, 3).status == KeyframeDecisionStatus::kKeepReference);
    reference.T_wc = sdslam::SE3::Identity();
    reference.scale = 1.0;
    current = identity;
    current.rotation = Eigen::AngleAxisd(10.0 * 3.14159265358979323846 / 180.0,
                                        Eigen::Vector3d::UnitY()).toRotationMatrix();
    decision = sdslam::decideKeyframe(reference, current, 3);
    CHECK(decision.status == KeyframeDecisionStatus::kCreate && decision.rotation_trigger && !decision.translation_trigger);
    decision = sdslam::decideKeyframe(reference, identity, 3, 0.4);
    CHECK(decision.status == KeyframeDecisionStatus::kCreate && decision.coverage_trigger);
    CHECK(sdslam::decideKeyframe(reference, identity, 3).status == KeyframeDecisionStatus::kKeepReference);
    CHECK(sdslam::decideKeyframe(reference, identity, 3, 1.1).status == KeyframeDecisionStatus::kInvalidInput);
    reference.depth.valid.setTo(2);
    CHECK(sdslam::decideKeyframe(reference, identity, 3, 0.1).status == KeyframeDecisionStatus::kInsufficientDepth);
    reference.depth.valid.setTo(0);
    for (int y = 20; y < 25; ++y) {
        for (int x = 24; x < 32; ++x) reference.depth.valid.at<unsigned char>(y, x) = 1;
    }

    // 创建关键帧只返回新对象，保留旧参考，图像与深度不共享可写内存。
    sdslam::Frame frame;
    frame.timestamp = 2.0;
    frame.gray = cv::Mat(48, 64, CV_8UC1, cv::Scalar(128));
    frame.T_wc.translation().x() = 99.0; // 显式参数应优先于 Frame 内占位 pose。
    current = identity;
    current.translation.x() = 0.2;
    current.scale = 1.3;
    auto created = sdslam::createPropagatedKeyframe(frame, current, reference, camera, camera);
    CHECK(created.status == KeyframeCreationStatus::kSuccess && created.keyframe);
    CHECK(created.keyframe->id == -1 && created.keyframe->timestamp == frame.timestamp);
    CHECK(created.keyframe->scale == 1.3 && created.keyframe->T_wc.translation().x() == 0.2);
    CHECK(created.keyframe->pyramid.size() == 4);
    CHECK(created.keyframe->pyramid.back().size() == cv::Size(8, 6));
    CHECK(created.keyframe->orb_desc.empty() && created.keyframe->orb_kps.empty());
    CHECK(created.propagation_stats.output_pixels == 40);
    CHECK(std::abs(created.keyframe->depth.rho.at<float>(20, 20) - 0.65) < 1e-7);
    CHECK(std::abs(created.keyframe->depth.sigma.at<float>(20, 20) - 0.0052) < 1e-7);
    CHECK(created.source_pixels.at<cv::Vec2i>(20, 20) == cv::Vec2i(24, 20));
    CHECK((reference.transformToWorld(unproject(camera, Eigen::Vector2d(24, 20), 0.5)) -
           created.keyframe->transformToWorld(unproject(camera, Eigen::Vector2d(20, 20),
               created.keyframe->depth.rho.at<float>(20, 20)))).norm() < 1e-6);
    frame.gray.setTo(0);
    CHECK(created.keyframe->pyramid.front().at<unsigned char>(20, 20) == 128);
    created.keyframe->depth.rho.setTo(0);
    CHECK(reference.depth.rho.at<float>(20, 24) == 0.5f);
    frame.timestamp = 1.0;
    CHECK(sdslam::createPropagatedKeyframe(frame, current, reference, camera, camera).status == KeyframeCreationStatus::kInvalidInput);
    frame.timestamp = 2.0;
    reference.depth.valid.setTo(0);
    const auto empty_creation = sdslam::createPropagatedKeyframe(frame, current, reference, camera, camera);
    CHECK(empty_creation.status == KeyframeCreationStatus::kInsufficientDepth && !empty_creation.keyframe);
    std::cout << "keyframe creation: 40 propagated depths, 4 pyramid levels, no shared writable buffers\n";
    std::cout << "test_keyframe_mapping passed\n";
    return 0;
}
