#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include "mapping_synthetic_scene.h"
#include "sdslam/mapping/semi_dense_mapper.h"

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (false)

int main() {
    using namespace sdslam;
    // 所有字段使用非默认值，防止 YAML 存在但加载/构造过程仍静默采用默认参数。
    const auto path = std::filesystem::temp_directory_path() / "sdslam_mapping_config_regression.yaml";
    {
        std::ofstream out(path);
        out << "%YAML:1.0\n---\nrho_min: 0.12\nrho_max: 0.42\nzncc_window: 7\n"
            << "sigma_pixel: 0.6\nconvergence_sigma: 0.008\n"
            << "keyframe_translation_ratio: 0.14\nkeyframe_rotation_deg: 12.0\n";
    }
    const auto p = loadMappingParams(path.u8string());
    std::filesystem::remove(path);
    CHECK(p.rho_min == 0.12 && p.rho_max == 0.42 && p.zncc_window == 7);
    CHECK(p.sigma_pixel == 0.6 && p.convergence_sigma == 0.008);
    CHECK(p.keyframe_translation_ratio == 0.14 && p.keyframe_rotation_deg == 12.0);
    const auto loaded = mapperOptionsFromParams(p);
    CHECK(loaded.search.zncc_window == 7);
    CHECK(loaded.filter.rho_min == 0.12 && loaded.filter.rho_max == 0.42);
    CHECK(loaded.observation.sigma_pixel == 0.6 && loaded.filter.convergence_sigma == 0.008);
    CHECK(loaded.creation.propagation.convergence_sigma == 0.008);
    CHECK(loaded.policy.translation_ratio == 0.14 && loaded.policy.rotation_degrees == 12.0);

    MappingSyntheticScene scene;
    SemiDenseMapper configured(scene.camera, p);
    // 手工设置独立期望值，对照整个建图过程，不只检查映射函数的结构字段。
    SemiDenseMapperOptions expected;
    expected.search.zncc_window = 7; expected.search.max_search_length_pixels = 256;
    expected.filter.rho_min = 0.12; expected.filter.rho_max = 0.42;
    expected.observation.sigma_pixel = 0.6; expected.filter.convergence_sigma = 0.008;
    expected.creation.propagation.convergence_sigma = 0.008;
    expected.policy.translation_ratio = 0.14; expected.policy.rotation_degrees = 12;
    SemiDenseMapper manual(scene.camera, expected);
    Frame frame; frame.gray = scene.render(0); frame.timestamp = 1;
    SE3 pose = SE3::Identity();
    Mapper& api = configured;
    const auto first = api.initialize(frame, pose);
    manual.initialize(frame, pose);
    CHECK(first == configured.reference());
    CHECK(cv::countNonZero(first->depth.valid == 1) == 0);
    CHECK(configured.stats().seeds > 0);
    const auto& initial = configured.seedRecords().front();
    CHECK(std::abs(initial.rho - 0.27) < 1e-12);
    CHECK(std::abs(initial.sigma - 0.30 / std::sqrt(12.0)) < 1e-12 && initial.valid == 2);
    int created_count = 0;
    for (int i = 1; i <= 30; ++i) {
        pose.translation().x() = 0.04 * i;
        frame.gray = scene.render(pose.translation().x()); frame.timestamp = i + 1;
        auto before = configured.reference();
        api.update(frame, pose);
        auto a = api.process(frame, pose, *before);
        auto b = manual.integrate(frame, sim3FromSE3(pose));
        CHECK(bool(a) == bool(b));
        if (a) ++created_count;
        CHECK(cv::norm(configured.reference()->depth.rho, manual.reference()->depth.rho, cv::NORM_INF) == 0);
        CHECK(cv::norm(configured.reference()->depth.sigma, manual.reference()->depth.sigma, cv::NORM_INF) == 0);
        CHECK(cv::norm(configured.reference()->depth.valid, manual.reference()->depth.valid, cv::NORM_INF) == 0);
        CHECK(configured.seedStatistics().fusion_events == manual.seedStatistics().fusion_events);
    }
    CHECK(created_count > 0 && configured.stats().converged > 0);
    // 各项非法值须到达算法校验，不允许构造函数忽略参数。
    for (int field = 0; field < 7; ++field) {
        auto bad = p;
        if (field == 0) bad.rho_min = -1;
        if (field == 1) bad.rho_max = bad.rho_min;
        if (field == 2) bad.zncc_window = 4;
        if (field == 3) bad.sigma_pixel = 0;
        if (field == 4) bad.convergence_sigma = -1;
        if (field == 5) bad.keyframe_translation_ratio = 0;
        if (field == 6) bad.keyframe_rotation_deg = 181;
        bool threw = false;
        try { SemiDenseMapper rejected(scene.camera, bad); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
    std::cout << "mapping_config passed: all 7 YAML parameters, SE3 virtual initialize, numerical pipeline equivalence\n";
    return 0;
}
