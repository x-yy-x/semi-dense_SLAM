#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "sdslam/mapping/depth_filter.h"
#include "sdslam/mapping/epipolar_search.h"

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << "FAIL: " #condition " @ line " << __LINE__ << "\n"; \
            return 1;                                                        \
        }                                                                    \
    } while (false)

namespace {

// 独立合成相机使用无畸变的有效 K。
sdslam::CameraIntrinsics makeCamera() {
    sdslam::CameraIntrinsics camera;
    camera.fx = 250.0;
    camera.fy = 255.0;
    camera.cx = 160.0;
    camera.cy = 120.0;
    camera.width = 320;
    camera.height = 240;
    return camera;
}

// 从真值三维点生成像素，与不确定度传播实现无关。
Eigen::Vector2d project(const sdslam::CameraIntrinsics& camera, const Eigen::Vector3d& point) {
    return Eigen::Vector2d(camera.fx * point.x() / point.z() + camera.cx,
                           camera.fy * point.y() / point.z() + camera.cy);
}

// 测试滤波器时直接构造指定噪声的标量观测，明确 sigma 是标准差。
sdslam::DepthObservation observation(double rho, double sigma) {
    sdslam::DepthObservation result;
    result.status = sdslam::DepthObservationStatus::kSuccess;
    result.geometry_status = sdslam::TriangulationStatus::kSuccess;
    result.rho = rho;
    result.sigma = sigma;
    return result;
}

// 拒绝的更新必须完全不改变状态，而不只是保持深度均值。
bool identical(const sdslam::DepthFilterState& a, const sdslam::DepthFilterState& b) {
    return a.rho == b.rho && a.sigma == b.sigma && a.alpha == b.alpha && a.beta == b.beta &&
           a.inlier_probability == b.inlier_probability && a.observations == b.observations &&
           a.inlier_observations == b.inlier_observations && a.valid == b.valid;
}

// 对联合概率密度数值积分，独立验证一次 Gaussian/Beta 矩匹配。
int checkPosteriorMoments() {
    sdslam::DepthFilterOptions options;
    options.rho_max = 2.0;
    sdslam::DepthFilter filter(options);
    CHECK(filter.initialize(0.6, 0.1));
    CHECK(filter.update(observation(0.68, 0.08), 0).status == sdslam::DepthFilterUpdateStatus::kUpdated);
    double mass = 0.0;
    double rho_first = 0.0;
    double rho_second = 0.0;
    double pi_first = 0.0;
    double pi_second = 0.0;
    constexpr double two_pi = 6.283185307179586;
    for (int i = 0; i <= 800; ++i) {
        const double rho = -0.2 + 1.6 * i / 800.0;
        const double prior = std::exp(-0.5 * std::pow((rho - 0.6) / 0.1, 2)) / std::sqrt(two_pi * 0.01);
        const double likelihood = std::exp(-0.5 * std::pow((0.68 - rho) / 0.08, 2)) /
                                  std::sqrt(two_pi * 0.08 * 0.08);
        for (int j = 1; j < 400; ++j) {
            const double pi = j / 400.0;
            const double density = prior * 6.0 * pi * (1.0 - pi) *
                (pi * likelihood + (1.0 - pi) / (options.rho_max - options.rho_min));
            mass += density;
            rho_first += density * rho;
            rho_second += density * rho * rho;
            pi_first += density * pi;
            pi_second += density * pi * pi;
        }
    }
    const auto state = filter.state();
    const double expected_mean = rho_first / mass;
    const double expected_variance = rho_second / mass - expected_mean * expected_mean;
    const double expected_probability = pi_first / mass;
    const double expected_pi_variance = pi_second / mass - expected_probability * expected_probability;
    const double actual_pi_variance = state.alpha * state.beta /
        (std::pow(state.alpha + state.beta, 2) * (state.alpha + state.beta + 1.0));
    CHECK(std::abs(state.rho - expected_mean) < 2e-5);
    CHECK(std::abs(state.sigma * state.sigma - expected_variance) < 2e-5);
    CHECK(std::abs(state.inlier_probability - expected_probability) < 2e-5);
    CHECK(std::abs(actual_pi_variance - expected_pi_variance) < 2e-5);
    return 0;
}

}  // namespace

int main() {
    using sdslam::DepthObservationStatus;
    using sdslam::DepthFilterUpdateStatus;
    const auto camera = makeCamera();
    const Eigen::Vector3d point(0.2, -0.1, 4.0);
    const Eigen::Vector2d uv = project(camera, point);
    sdslam::Sim3 transform;
    transform.translation.x() = -0.2;
    auto measured = sdslam::estimateDepthObservation(uv, project(camera, transform.transform(point)),
                                                     camera, camera, transform);
    CHECK(measured.status == DepthObservationStatus::kSuccess);
    CHECK(std::abs(measured.rho - 0.25) < 1e-10);
    // 横向校正双目 rho=disparity/(f*b)，因此 sigma_rho=sigma_pixel/(f*b)。
    CHECK(std::abs(measured.sigma - 1.0 / (250.0 * 0.2)) < 1e-10);
    transform.translation.x() = -0.4;
    auto stronger = sdslam::estimateDepthObservation(uv, project(camera, transform.transform(point)),
                                                     camera, camera, transform);
    CHECK(stronger.status == DepthObservationStatus::kSuccess);
    CHECK(std::abs(stronger.sigma - measured.sigma / 2.0) < 1e-10);
    transform.scale = 1.7;
    measured = sdslam::estimateDepthObservation(uv, project(camera, transform.transform(point)),
                                                camera, camera, transform);
    CHECK(measured.status == DepthObservationStatus::kSuccess);
    CHECK(std::abs(measured.sigma - 1.7 / (250.0 * 0.4)) < 1e-10);

    // 一般运动：用蒙特卡洛三角化分布核对解析一阶传播。
    transform.rotation = Eigen::AngleAxisd(0.04, Eigen::Vector3d::UnitY()).toRotationMatrix();
    transform.translation = Eigen::Vector3d(-0.4, 0.1, 0.15);
    const Eigen::Vector2d target = project(camera, transform.transform(point));
    sdslam::DepthObservationOptions observation_options;
    observation_options.sigma_pixel = 0.2;
    measured = sdslam::estimateDepthObservation(uv, target, camera, camera, transform, observation_options);
    CHECK(measured.status == DepthObservationStatus::kSuccess);
    // 从两种真值深度的投影差求极线方向，不复用实现中的解析雅可比。
    const Eigen::Vector2d direction =
        (project(camera, transform.transform(point * 1.01)) - target).normalized();
    std::mt19937 generator(42);
    std::normal_distribution<double> pixel_noise(0.0, 0.2);
    double sum = 0.0;
    double squared_sum = 0.0;
    for (int i = 0; i < 1000; ++i) {
        const auto sample = sdslam::triangulate(uv, target + pixel_noise(generator) * direction,
                                                camera, camera, transform);
        CHECK(sample.status == sdslam::TriangulationStatus::kSuccess);
        sum += sample.rho_reference;
        squared_sum += sample.rho_reference * sample.rho_reference;
    }
    const double empirical_sigma = std::sqrt(squared_sum / 1000.0 - std::pow(sum / 1000.0, 2));
    CHECK(empirical_sigma / measured.sigma > 0.85 && empirical_sigma / measured.sigma < 1.15);
    std::cout << "uncertainty: predicted sigma=" << measured.sigma
              << ", Monte Carlo sigma=" << empirical_sigma << "\n";

    CHECK(sdslam::estimateDepthObservation(uv, uv, camera, camera, sdslam::Sim3::Identity()).status ==
          DepthObservationStatus::kGeometryRejected);
    observation_options.sigma_pixel = 0.0;
    CHECK(sdslam::estimateDepthObservation(uv, target, camera, camera, transform, observation_options).status ==
          DepthObservationStatus::kInvalidInput);
    transform = sdslam::Sim3::Identity();
    transform.translation.x() = -0.2;
    const Eigen::Vector3d distant(0.0, 0.0, 100.0);
    CHECK(sdslam::estimateDepthObservation(project(camera, distant), project(camera, transform.transform(distant)),
          camera, camera, transform).status == DepthObservationStatus::kNonlinearUncertainty);
    const Eigen::Vector3d edge(-159.5 / camera.fx * 4.0 + 0.2, 0.0, 4.0);
    CHECK(sdslam::estimateDepthObservation(project(camera, edge), project(camera, transform.transform(edge)),
          camera, camera, transform).status == DepthObservationStatus::kGeometryRejected);
    auto nonlinear_motion = transform;
    nonlinear_motion.translation.z() = 0.8;
    observation_options = {};
    observation_options.max_linearization_error = 0.001;
    CHECK(sdslam::estimateDepthObservation(uv, project(camera, nonlinear_motion.transform(point)),
          camera, camera, nonlinear_motion, observation_options).status ==
          DepthObservationStatus::kNonlinearUncertainty);

    CHECK(checkPosteriorMoments() == 0);
    sdslam::DepthFilterOptions options;
    options.rho_max = 2.0;
    sdslam::DepthFilter filter(options);
    CHECK(filter.state().valid == 0);
    CHECK(filter.update(observation(0.4, 0.01), 0).status == DepthFilterUpdateStatus::kNotInitialized);
    CHECK(filter.initialize(0.5, 0.2));
    CHECK(filter.state().valid == 2);
    std::normal_distribution<double> depth_noise(0.0, 0.015);
    int outliers = 0;
    for (std::uint64_t i = 0; i < 200; ++i) {
        const bool outlier = i % 5 == 4;
        const double z = outlier ? 1.5 : 0.4 + depth_noise(generator);
        const auto update = filter.update(observation(z, 0.015), i);
        CHECK(update.status == DepthFilterUpdateStatus::kUpdated);
        if (outlier) {
            ++outliers;
            CHECK(update.inlier_weight < 0.01);
        }
        CHECK(std::isfinite(filter.state().sigma));
    }
    auto state = filter.state();
    CHECK(outliers == 40);
    CHECK(state.valid == 1);
    CHECK(std::abs(state.rho - 0.4) < 0.01);
    CHECK(state.sigma < 0.01);
    CHECK(state.observations == 200 && state.inlier_observations == 160);
    std::cout << "filter with 20% outliers: rho=" << state.rho << ", sigma=" << state.sigma
              << ", inlier probability=" << state.inlier_probability << ", valid=" << int(state.valid) << "\n";

    CHECK(filter.update(observation(0.4, 0.01), 199).status == DepthFilterUpdateStatus::kDuplicateOrOutOfOrder);
    CHECK(filter.update(observation(0.4, 0.01), 10).status == DepthFilterUpdateStatus::kDuplicateOrOutOfOrder);
    CHECK(identical(state, filter.state()));
    CHECK(filter.update(observation(0.4, 0.0), 200).status == DepthFilterUpdateStatus::kInvalidObservation);
    CHECK(filter.update(observation(3.0, 0.01), 200).status == DepthFilterUpdateStatus::kInvalidObservation);
    CHECK(filter.update(sdslam::DepthObservation{}, 200).status == DepthFilterUpdateStatus::kInvalidObservation);
    CHECK(filter.update(observation(std::numeric_limits<double>::quiet_NaN(), 0.01), 200).status ==
          DepthFilterUpdateStatus::kInvalidObservation);
    CHECK(!filter.initialize(0.0, 0.1));
    CHECK(identical(state, filter.state()));
    CHECK(filter.update(observation(0.4, 0.01), 200).status == DepthFilterUpdateStatus::kUpdated);

    // 收敛不是永久标签：持续外点即使不改变均值，也必须降低可信度。
    for (std::uint64_t i = 201; i < 401; ++i) {
        CHECK(filter.update(observation(1.8, 0.01), i).status == DepthFilterUpdateStatus::kUpdated);
    }
    CHECK(filter.state().valid == 2);
    CHECK(filter.state().inlier_probability < options.convergence_inlier_probability);

    // 小 sigma 先验也不能自动标记收敛；持续矛盾观测最终使种子失效。
    CHECK(filter.initialize(0.4, 0.001));
    CHECK(filter.state().valid == 2 && filter.state().observations == 0);
    for (std::uint64_t i = 0; i < 100 && filter.state().valid != 0; ++i) {
        const auto update = filter.update(observation(1.8, 0.01), i);
        CHECK(update.status == DepthFilterUpdateStatus::kUpdated);
        CHECK(update.inlier_weight < 1e-10);
        CHECK(filter.state().valid != 1);
    }
    CHECK(filter.state().valid == 0);
    CHECK(filter.state().observations >= options.min_observations_before_invalidation);
    state = filter.state();
    CHECK(filter.update(observation(0.4, 0.01), 100).status == DepthFilterUpdateStatus::kInactive);
    CHECK(identical(state, filter.state()));

    // 长序列中方差不降到零，概率参数保持有限；重新初始化清除去重状态。
    options.min_sigma = 0.002;
    sdslam::DepthFilter bounded(options);
    CHECK(bounded.initialize(0.4, 0.01));
    for (std::uint64_t i = 0; i < 2000; ++i) {
        CHECK(bounded.update(observation(0.4, 0.0001), i).status == DepthFilterUpdateStatus::kUpdated);
    }
    state = bounded.state();
    CHECK(state.valid == 1 && state.sigma >= options.min_sigma);
    CHECK(std::isfinite(state.alpha) && std::isfinite(state.beta));
    CHECK(bounded.initialize(0.4, 0.01));
    CHECK(bounded.update(observation(0.4, 0.01), 0).status == DepthFilterUpdateStatus::kUpdated);

    // 两个方差各自有限，但求和溢出；整次更新失败且原子地保留旧状态。
    sdslam::DepthFilter overflow;
    CHECK(overflow.initialize(0.4, 1e154));
    state = overflow.state();
    CHECK(overflow.update(observation(0.4, 1e154), 0).status == DepthFilterUpdateStatus::kNumericalFailure);
    CHECK(identical(state, overflow.state()));
    CHECK(overflow.update(observation(0.4, std::numeric_limits<double>::infinity()), 0).status ==
          DepthFilterUpdateStatus::kInvalidObservation);
    CHECK(identical(state, overflow.state()));
    options.rho_min = options.rho_max;
    bool threw = false;
    try { sdslam::DepthFilter invalid(options); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // 图像 -> 极线匹配 -> 不确定度 -> 滤波；使用不同基线的独立合成观测。
    cv::Mat reference(240, 320, CV_8UC1);
    cv::RNG rng(20261213);
    rng.fill(reference, cv::RNG::UNIFORM, 40, 180);
    cv::GaussianBlur(reference, reference, cv::Size(3, 3), 0.7);
    sdslam::DepthFilter pipeline;
    CHECK(pipeline.initialize(0.28, 0.15));
    int fused = 0;
    for (std::uint64_t i = 0; i < 20; ++i) {
        transform.translation.x() = -(0.15 + 0.025 * i);
        const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1.0, 0.0,
            camera.fx * transform.translation.x() / 5.0, 0.0, 1.0, 0.0);
        cv::Mat current;
        cv::warpAffine(reference, current, warp, reference.size(), cv::INTER_LINEAR);
        cv::Mat noise(current.size(), CV_16S);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, 1.0);
        cv::Mat noisy;
        current.convertTo(noisy, CV_16S);
        noisy += noise;
        noisy.convertTo(current, CV_8U);
        const Eigen::Vector2d pixel(160.0, 120.0);
        const auto match = sdslam::searchEpipolar(reference, current, pixel,
            camera, camera, transform, 0.1, 0.4);
        if (match.status != sdslam::EpipolarSearchStatus::kSuccess) continue;
        const auto sample = sdslam::estimateDepthObservation(pixel, match.pixel_current,
            camera, camera, transform);
        if (sample.status != DepthObservationStatus::kSuccess) continue;
        CHECK(pipeline.update(sample, i).status == DepthFilterUpdateStatus::kUpdated);
        ++fused;
    }
    state = pipeline.state();
    CHECK(fused >= 16);
    CHECK(state.valid == 1);
    CHECK(std::abs(1.0 / state.rho - 5.0) / 5.0 < 0.05);
    std::cout << "image pipeline: fused=" << fused << "/20, depth=" << 1.0 / state.rho
              << ", sigma_rho=" << state.sigma << ", valid=" << int(state.valid) << "\n";
    std::cout << "test_depth_filter passed\n";
    return 0;
}
