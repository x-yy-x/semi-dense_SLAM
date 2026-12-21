#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>
#include "mapping_synthetic_scene.h"
#include "sdslam/app/slam_system.h"
#include "sdslam/mapping/semi_dense_mapper.h"
#include "sdslam/viz/visualization.h"

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (false)

namespace {
using namespace sdslam;
// 仅用于测试调用链的已知运动，不估计位姿，不冒充 DirectTracker 或冷启动。
class KnownMotionTracker final : public Tracker {
public:
    const Keyframe* last_reference = nullptr;
    bool fail_next = false;
    bool track(const Frame& frame, const Keyframe& reference, const SE3&,
               SE3* pose, TrackStats* stats) override {
        last_reference = &reference;
        if (fail_next) { fail_next = false; return false; }
        *pose = SE3::Identity();
        pose->translation().x() = 0.04 * (frame.timestamp - 1);
        if (stats) *stats = {}; // 没有真实跟踪像素，不伪造覆盖率。
        return true;
    }
};

// 测试替身只模拟后端写回契约；不声称执行了真实回环检索或优化。
class CorrectionBackend final : public MockBackend {
public:
    explicit CorrectionBackend(const CameraIntrinsics& k) : camera(k) {
        correction.scale = 1.7;
        correction.rotation = Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitY()).toRotationMatrix();
        correction.translation = Eigen::Vector3d(1.0, -0.2, 0.3);
    }
    std::vector<KeyframePtr> keyframes;
    std::vector<CloudPoint> before;
    std::vector<cv::Mat> rho_before, sigma_before;
    CameraIntrinsics camera;
    Sim3 correction;
    bool corrected = false;
    void addKeyframe(const KeyframePtr& kf) override { keyframes.push_back(kf); }
    std::optional<LoopEdge> detectLoop(const Keyframe& kf) override {
        if (!corrected && keyframes.size() >= 3) return LoopEdge{kf.id, 0, Sim3{}, 0};
        return std::nullopt;
    }
    void optimize() override {
        before = extractPointCloud(keyframes, camera);
        for (const auto& kf : keyframes) {
            rho_before.push_back(kf->depth.rho.clone());
            sigma_before.push_back(kf->depth.sigma.clone());
            kf->T_wc.translation() = correction.scale * correction.rotation * kf->T_wc.translation() + correction.translation;
            kf->T_wc.linear() = correction.rotation * kf->T_wc.linear();
            kf->scale *= correction.scale;
        }
        corrected = true;
    }
};

void report(const std::string& label, const SlamSystem& system, const SemiDenseMapper& mapper, std::ostream& out) {
    const auto s = mapper.seedStatistics();
    const auto k = system.map().reference();
    const double area = double(k->depth.width) * k->depth.height;
    out << label << ": keyframes=" << system.map().size() << ", candidate_records=" << s.candidate_records
        << ", unique_seeds=" << s.unique_seeds << ", propagated_records=" << s.propagated_records
        << ", converged=" << s.converged_records
        << ", valid1/candidates=" << double(s.converged_records) / s.candidate_records
        << ", converged/(keyframes*image_pixels)=" << s.converged_records / (system.map().size() * area)
        << ", matched_records=" << s.matched_records << ", matched_unique_seeds=" << s.matched_unique_seeds
        << ", match_events=" << s.match_events << ", search_attempts=" << s.search_attempts
        << ", match_events/search_attempts=" << (s.search_attempts ? std::to_string(double(s.match_events) / s.search_attempts) : "NA")
        << ", matched_records/candidates=" << double(s.matched_records) / s.candidate_records
        << ", fusion_events=" << s.fusion_events << '\n';
}
} // namespace

int main(int argc, char** argv) {
    using namespace sdslam;
    CHECK(argc == 2);
    const auto output = std::filesystem::u8path(argv[1]);
    std::filesystem::create_directories(output);
    std::ofstream metrics(output / "metrics.txt");
    metrics << "Synthetic known-motion interface validation; NOT estimated monocular SLAM.\n";
    MappingSyntheticScene scene;
    auto options = mapperOptionsFromParams(MappingParams{});
    options.max_seeds = 240; options.filter.rho_min = 0.1; options.filter.rho_max = 0.5;
    Frame frame; SE3 pose;

    auto smoke_mapper = std::make_unique<SemiDenseMapper>(scene.camera, options);
    auto* smoke = smoke_mapper.get();
    SlamSystem stationary(std::make_unique<MockTracker>(), std::move(smoke_mapper), std::make_unique<MockBackend>());
    for (int i = 0; i < 12; ++i) {
        frame.timestamp = i + 1; frame.gray = scene.render(0.04 * i);
        CHECK(stationary.processFrame(frame, &pose));
        CHECK(smoke->reference() == stationary.map().reference());
        CHECK(pose.matrix().isApprox(SE3::Identity().matrix()));
        CHECK(smoke->stats().converged == 0 && smoke->seedStatistics().fusion_events == 0);
    }
    CHECK(stationary.map().size() == 1 && cv::countNonZero(smoke->reference()->depth.valid == 2) == 240);
    CHECK(extractPointCloud(stationary.map().keyframes(), scene.camera).empty());
    report("mock_tracker_zero_baseline", stationary, *smoke, std::cout);
    report("mock_tracker_zero_baseline", stationary, *smoke, metrics);

    auto actual_mapper = std::make_unique<SemiDenseMapper>(scene.camera, options);
    auto* mapper = actual_mapper.get();
    auto tracker = std::make_unique<KnownMotionTracker>();
    auto* motion = tracker.get();
    SlamSystem system(std::move(tracker), std::move(actual_mapper), std::make_unique<MockBackend>());
    // 独立直接调用路径作为对照，验证 SlamSystem 的 update+process 没有重复融合。
    SemiDenseMapper direct(scene.camera, options);
    bool ordinary_update = false, switched = false, inherited_convergence = false;
    for (int i = 0; i <= 45; ++i) {
        frame.timestamp = i + 1; frame.gray = scene.render(0.04 * i);
        Sim3 known; known.translation.x() = 0.04 * i;
        if (i == 0) direct.initialize(frame, known); else direct.integrate(frame, known);
        const auto old = system.map().reference();
        CHECK(system.processFrame(frame, &pose));
        CHECK(mapper->reference() == system.map().reference());
        CHECK(system.map().keyframe(mapper->reference()->id) == mapper->reference());
        CHECK((pose.translation() - known.translation).norm() < 1e-12);
        CHECK(mapper->seedStatistics().fusion_events == direct.seedStatistics().fusion_events);
        CHECK(mapper->seedStatistics().match_events == direct.seedStatistics().match_events);
        CHECK(cv::norm(mapper->reference()->depth.rho, direct.reference()->depth.rho, cv::NORM_INF) == 0);
        CHECK(cv::norm(mapper->reference()->depth.sigma, direct.reference()->depth.sigma, cv::NORM_INF) == 0);
        const auto ref = mapper->reference();
        CHECK(ref->pyramid.size() == 4 && ref->scale == 1 && ref->depth.rho.type() == CV_32F);
        CHECK(ref->depth.sigma.type() == CV_32F && ref->depth.valid.type() == CV_8U);
        if (i == 0) {
            CHECK(ref->timestamp == frame.timestamp && ref->id == 0);
            CHECK(cv::countNonZero(ref->depth.valid == 1) == 0);
            CHECK(ref->pyramid.front().data != frame.gray.data);
        } else {
            CHECK(motion->last_reference == old.get());
            if (ref == old && mapper->stats().fused > 0) ordinary_update = true;
            if (ref != old) {
                switched = true;
                CHECK(ref->timestamp == frame.timestamp && ref->T_wc.matrix().isApprox(pose.matrix()));
                CHECK(ref->pyramid.front().data != old->pyramid.front().data);
                CHECK(ref->depth.rho.data != old->depth.rho.data);
                for (const auto& r : mapper->seedRecords()) if (r.keyframe_index == static_cast<std::uint64_t>(ref->id)) {
                    CHECK(r.search_attempts == 0 && r.successful_matches == 0 && r.fused_observations == 0);
                    if (r.parent_record_id && r.valid == 1) inherited_convergence = true;
                }
            }
        }
    }
    CHECK(ordinary_update && switched && inherited_convergence);
    std::size_t accurate = 0;
    for (const auto& r : mapper->seedRecords())
        if (r.valid == 1 && std::abs(1.0 / r.rho - scene.depth) / scene.depth < 0.05) ++accurate;
    const auto audit = mapper->seedStatistics();
    CHECK(audit.candidate_records == 1200 && accurate >= 0.80 * audit.candidate_records);
    CHECK(audit.converged_records >= 150 && accurate >= 0.95 * audit.converged_records);
    report("known_motion_slam_system", system, *mapper, std::cout);
    report("known_motion_slam_system", system, *mapper, metrics);
    metrics << "correct_converged=" << accurate << ", correct/all_candidates=" << double(accurate) / audit.candidate_records << '\n';

    // LOST 帧不得积分；后续恢复依赖测试位姿，不能据此宣称实现真实重定位。
    const auto saved = mapper->reference();
    const auto sigma = saved->depth.sigma.clone();
    motion->fail_next = true; frame.timestamp = 47; frame.gray = scene.render(1.84);
    CHECK(!system.processFrame(frame, &pose));
    CHECK(system.stats().lost == 1 && system.state() == TrackingState::kLost);
    CHECK(mapper->seedStatistics().fusion_events == audit.fusion_events);
    CHECK(mapper->reference() == saved && cv::norm(saved->depth.sigma, sigma, cv::NORM_INF) == 0);

    const auto keyframes = system.map().keyframes();
    const CloudColorOptions depth_color{CloudColorMode::kDepth, 2.0, 6.0};
    const auto cloud = extractPointCloud(keyframes, scene.camera, 0.25, depth_color);
    CHECK(cloud.size() == audit.converged_records);
    writePly(output / "synthetic_depth.ply", cloud);
    writePly(output / "synthetic_gray.ply", extractPointCloud(keyframes, scene.camera));
    CHECK(cv::imwrite((output / "cloud.png").u8string(), renderPointCloud(cloud, scene.camera, Sim3{})));
    CHECK(cv::imwrite((output / "depth.png").u8string(), colorizeDepth(saved->depth, 2, 6)));
    CHECK(cv::imwrite((output / "trajectory.png").u8string(), renderTrajectory(keyframes)));
    system.saveTrajectory((output / "known_motion_trajectory.txt").u8string());

    auto loop_mapper = std::make_unique<SemiDenseMapper>(scene.camera, options);
    auto* loop_mapping = loop_mapper.get();
    auto backend = std::make_unique<CorrectionBackend>(scene.camera);
    auto* correction = backend.get();
    SlamSystem loop_system(std::make_unique<KnownMotionTracker>(), std::move(loop_mapper), std::move(backend));
    int last = 0;
    for (; last < 46 && !correction->corrected; ++last) {
        frame.timestamp = last + 1; frame.gray = scene.render(0.04 * last);
        CHECK(loop_system.processFrame(frame, &pose));
    }
    CHECK(correction->corrected && loop_system.stats().loops == 1);
    CHECK(loop_mapping->reference() == loop_system.map().reference());
    const auto after = extractPointCloud(loop_system.map().keyframes(), scene.camera);
    CHECK(after.size() == correction->before.size() && after.size() >= 150);
    double maximum_error = 0;
    for (std::size_t i = 0; i < after.size(); ++i) {
        const auto expected = correction->correction.scale * correction->correction.rotation * correction->before[i].world + correction->correction.translation;
        maximum_error = std::max(maximum_error, (after[i].world - expected).norm());
    }
    CHECK(maximum_error < 1e-10);
    const auto repeated = extractPointCloud(loop_system.map().keyframes(), scene.camera);
    for (std::size_t i = 0; i < after.size(); ++i) CHECK((repeated[i].world - after[i].world).norm() == 0);
    for (std::size_t i = 0; i < correction->keyframes.size(); ++i) {
        CHECK(cv::norm(correction->keyframes[i]->depth.rho, correction->rho_before[i], cv::NORM_INF) == 0);
        CHECK(cv::norm(correction->keyframes[i]->depth.sigma, correction->sigma_before[i], cv::NORM_INF) == 0);
    }
    writePly(output / "loop_before.ply", correction->before);
    writePly(output / "loop_after.ply", after);
    const auto before_rejected = loop_mapping->seedStatistics().fusion_events;
    frame.timestamp = last + 1; frame.gray = scene.render(0.04 * last);
    bool rejected = false;
    try { loop_system.processFrame(frame, &pose); } catch (const std::logic_error&) { rejected = true; }
    CHECK(rejected && loop_mapping->seedStatistics().fusion_events == before_rejected);
    metrics << "scripted_loop_points=" << after.size() << ", max_world_error=" << maximum_error
        << ", next_SE3_frame_rejected_without_scale_feedback=1\n";
    std::cout << "scripted loop: points=" << after.size() << ", max_world_error=" << maximum_error << '\n';
    metrics.close(); CHECK(bool(metrics));
    std::cout << "mapping_system passed; artifacts=" << output.u8string() << '\n';
    return 0;
}
