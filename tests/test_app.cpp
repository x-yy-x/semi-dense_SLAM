#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>

#include <opencv2/core.hpp>

#include "sdslam/app/frame_queue.h"
#include "sdslam/app/slam_system.h"
#include "sdslam/backend/backend.h"
#include "sdslam/backend/orb_backend.h"
#include "sdslam/core/camera.h"
#include "sdslam/frontend/tracker.h"
#include "sdslam/mapping/mapper.h"

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << "FAIL: " #condition " @ line " << __LINE__ << "\n"; \
            return 1;                                                        \
        }                                                                    \
    } while (false)

namespace {

sdslam::Frame makeFrame(double timestamp, int width = 320, int height = 240) {
    sdslam::Frame frame;
    frame.timestamp = timestamp;
    frame.gray = cv::Mat(height, width, CV_8UC1, cv::Scalar(127));
    return frame;
}

// 验证首帧初始化钩子：真实 Mapper 可以覆盖 initialize() 接管首帧。
class RecordingMapper : public sdslam::Mapper {
public:
    sdslam::KeyframePtr initialize(const sdslam::Frame& frame,
                                   const sdslam::SE3& pose) override {
        ++initialize_calls;
        return sdslam::Mapper::initialize(frame, pose);
    }

    sdslam::KeyframePtr process(const sdslam::Frame& frame,
                                const sdslam::SE3& pose,
                                const sdslam::Keyframe& reference) override {
        (void)frame;
        (void)pose;
        (void)reference;
        return nullptr;
    }

    void update(const sdslam::Frame& frame, const sdslam::SE3& pose) override {
        (void)frame;
        (void)pose;
    }

    int initialize_calls = 0;
};

// 用两个预构造的关键帧驱动真实 OrbBackend，验证系统门面到回环位姿图的链路。
class ScriptedLoopMapper : public sdslam::Mapper {
public:
    ScriptedLoopMapper(sdslam::KeyframePtr candidate,
                       sdslam::KeyframePtr query)
        : candidate_(std::move(candidate)), query_(std::move(query)) {}

    sdslam::KeyframePtr initialize(const sdslam::Frame& frame,
                                   const sdslam::SE3& pose) override {
        (void)frame;
        (void)pose;
        return candidate_;
    }

    sdslam::KeyframePtr process(const sdslam::Frame& frame,
                                const sdslam::SE3& pose,
                                const sdslam::Keyframe& reference) override {
        (void)frame;
        (void)pose;
        (void)reference;
        if (query_taken_ || !query_) {
            return nullptr;
        }
        query_taken_ = true;
        return query_;
    }

    void update(const sdslam::Frame& frame, const sdslam::SE3& pose) override {
        (void)frame;
        (void)pose;
    }

private:
    sdslam::KeyframePtr candidate_;
    sdslam::KeyframePtr query_;
    bool query_taken_ = false;
};

// 构造一对具有已知投影对应关系的合成关键帧，供真实 OrbBackend 回环测试使用。
bool buildLoopKeyframes(const sdslam::CameraIntrinsics& intrinsics,
                        sdslam::KeyframePtr* candidate,
                        sdslam::KeyframePtr* query) {
    const int width = 640;
    const int height = 480;
    *candidate = std::make_shared<sdslam::Keyframe>();
    *query = std::make_shared<sdslam::Keyframe>();
    (*candidate)->id = 0;
    (*query)->id = 1;
    (*candidate)->timestamp = 0.0;
    (*query)->timestamp = 0.1;
    (*candidate)->scale = 1.0;
    (*query)->scale = 1.0;

    Eigen::Isometry3d candidate_pose = Eigen::Isometry3d::Identity();
    candidate_pose.linear() =
        Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitY()).toRotationMatrix();
    candidate_pose.translation() = Eigen::Vector3d(0.5, 0.1, 0.2);
    (*candidate)->T_wc = candidate_pose;
    (*query)->T_wc = Eigen::Isometry3d::Identity();

    for (auto* keyframe : {candidate->get(), query->get()}) {
        keyframe->depth.width = width;
        keyframe->depth.height = height;
        keyframe->depth.rho = cv::Mat::zeros(height, width, CV_32F);
        keyframe->depth.sigma = cv::Mat::zeros(height, width, CV_32F);
        keyframe->depth.valid = cv::Mat::zeros(height, width, CV_8U);
    }

    const auto project = [&](const Eigen::Vector3d& point) {
        return Eigen::Vector2d(
            intrinsics.fx * point.x() / point.z() + intrinsics.cx,
            intrinsics.fy * point.y() / point.z() + intrinsics.cy);
    };
    std::mt19937 generator(11);
    std::uniform_real_distribution<double> x_distribution(-1.5, 1.5);
    std::uniform_real_distribution<double> y_distribution(-1.0, 1.0);
    std::uniform_real_distribution<double> z_distribution(3.0, 6.0);
    cv::Mat descriptors;
    int point_count = 0;
    for (int i = 0; i < 200 && point_count < 80; ++i) {
        const Eigen::Vector3d world(x_distribution(generator),
                                    y_distribution(generator),
                                    z_distribution(generator));
        const Eigen::Vector3d candidate_camera =
            candidate_pose.inverse() * world;
        if (candidate_camera.z() <= 0.0) {
            continue;
        }
        const Eigen::Vector2d query_pixel = project(world);
        const Eigen::Vector2d candidate_pixel = project(candidate_camera);
        if (query_pixel.x() < 2.0 || query_pixel.x() > width - 3.0 ||
            query_pixel.y() < 2.0 || query_pixel.y() > height - 3.0 ||
            candidate_pixel.x() < 2.0 ||
            candidate_pixel.x() > width - 3.0 ||
            candidate_pixel.y() < 2.0 || candidate_pixel.y() > height - 3.0) {
            continue;
        }
        cv::Mat descriptor(1, 32, CV_8U);
        cv::randu(descriptor, 0, 255);
        descriptors.push_back(descriptor);
        (*query)->orb_kps.emplace_back(
            cv::Point2f(static_cast<float>(query_pixel.x()),
                        static_cast<float>(query_pixel.y())),
            31.0f);
        (*candidate)->orb_kps.emplace_back(
            cv::Point2f(static_cast<float>(candidate_pixel.x()),
                        static_cast<float>(candidate_pixel.y())),
            31.0f);
        const int qx = cvRound(query_pixel.x());
        const int qy = cvRound(query_pixel.y());
        const int cx = cvRound(candidate_pixel.x());
        const int cy = cvRound(candidate_pixel.y());
        (*query)->depth.rho.at<float>(qy, qx) =
            1.0f / static_cast<float>(world.z());
        (*query)->depth.valid.at<unsigned char>(qy, qx) = 1;
        (*candidate)->depth.rho.at<float>(cy, cx) =
            1.0f / static_cast<float>(candidate_camera.z());
        (*candidate)->depth.valid.at<unsigned char>(cy, cx) = 1;
        ++point_count;
    }
    if (point_count < 50) {
        return false;
    }
    (*query)->orb_desc = descriptors.clone();
    (*candidate)->orb_desc = descriptors.clone();
    return true;
}

// 每次关键帧都报告一次回环和一次 BA，用来验证系统门面的计数与调用顺序。
class FakeBackend : public sdslam::Backend {
public:
    void addKeyframe(const sdslam::KeyframePtr& keyframe) override {
        last_id = keyframe ? keyframe->id : -1;
    }

    std::optional<sdslam::LoopEdge> detectLoop(
        const sdslam::Keyframe& keyframe) override {
        sdslam::LoopEdge edge;
        edge.from = keyframe.id;
        edge.to = last_id;
        return edge;
    }

    void optimize() override { ++optimize_calls; }

    std::optional<sdslam::BAStats> globalBundleAdjustment() override {
        sdslam::BAStats stats;
        stats.keyframes = 4;
        stats.points = 100;
        stats.observations = 400;
        stats.initial_cost = 10.0;
        stats.final_cost = 1.0;
        return stats;
    }

    int last_id = -1;
    int optimize_calls = 0;
};

class MovingTracker : public sdslam::MockTracker {
public:
    bool track(const sdslam::Frame& frame, const sdslam::Keyframe&,
               const sdslam::SE3&, sdslam::SE3* pose, sdslam::TrackStats*) override {
        *pose = sdslam::SE3::Identity();
        pose->translation().x() = frame.timestamp;
        return true;
    }
};

class RotationTracker : public sdslam::MockTracker {
public:
    bool track(const sdslam::Frame&, const sdslam::Keyframe&, const sdslam::SE3&,
               sdslam::SE3* pose, sdslam::TrackStats* stats) override {
        *pose = sdslam::SE3::Identity();
        pose->linear() = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitY()).toRotationMatrix();
        stats->rotation_only = true;
        return true;
    }
};

class ScaledLoop : public FakeBackend {
public:
    sdslam::KeyframePtr first;
    void addKeyframe(const sdslam::KeyframePtr& key) override {
        if (!first) first = key;
    }
    void optimize() override {
        first->scale = 2;
        first->T_wc.linear() = Eigen::AngleAxisd(0.5 * CV_PI, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        first->T_wc.translation().x() = 3;
    }
    std::optional<sdslam::BAStats> globalBundleAdjustment() override {
        sdslam::BAStats result;
        result.applied = false;
        return result;
    }
};

}  // namespace

int main() {
    // 系统门面：固定速度模型 + 占位跟踪/建图，验证逐帧数据流。
    sdslam::SlamSystem system(
        std::make_unique<sdslam::MockTracker>(),
        std::make_unique<sdslam::MockMapper>(3),
        std::make_unique<sdslam::MockBackend>());

    sdslam::SE3 pose;
    sdslam::TrackStats track_stats;
    for (int i = 0; i < 12; ++i) {
        const sdslam::Frame frame = makeFrame(0.1 * i);
        CHECK(system.processFrame(frame, &pose, &track_stats));
        CHECK(pose.matrix().allFinite());
    }

    const sdslam::SlamStats stats = system.stats();
    CHECK(stats.frames == 12);
    // 首帧初始化 1 个关键帧，之后 11 次 process 中每 3 次产生 1 个。
    CHECK(stats.keyframes == 4);
    CHECK(stats.loops == 0);
    CHECK(stats.ba_runs == 0);
    CHECK(stats.lost == 0);
    CHECK(stats.state == sdslam::TrackingState::kTracking);
    CHECK(system.trajectory().size() == 12);

    const std::string trajectory_path = "test_traj.txt";
    system.saveTrajectory(trajectory_path);
    std::ifstream stream(trajectory_path);
    CHECK(static_cast<bool>(stream));
    int lines = 0;
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty()) {
            ++lines;
        }
    }
    CHECK(lines == 12);
    std::remove(trajectory_path.c_str());

    // 有界队列：容量 1 时保留最新帧，关闭后 pop 返回 false。
    sdslam::FrameQueue queue(1);
    sdslam::Frame first = makeFrame(1.0);
    sdslam::Frame second = makeFrame(2.0);
    queue.push(std::move(first));
    queue.push(std::move(second));
    sdslam::Frame popped;
    CHECK(queue.pop(&popped));
    CHECK(std::abs(popped.timestamp - 2.0) < 1e-9);
    queue.close();
    CHECK(!queue.pop(&popped));

    // 回环与全局 BA 的门面集成：每产生一个关键帧就报告一次回环。
    auto fake_backend = std::make_unique<FakeBackend>();
    FakeBackend* fake_backend_ptr = fake_backend.get();
    sdslam::SlamSystem loop_system(
        std::make_unique<sdslam::MockTracker>(),
        std::make_unique<sdslam::MockMapper>(3), std::move(fake_backend));
    for (int i = 0; i < 12; ++i) {
        CHECK(loop_system.processFrame(makeFrame(0.1 * i), &pose));
    }
    const sdslam::SlamStats loop_stats = loop_system.stats();
    CHECK(loop_stats.loops == 3);
    CHECK(loop_stats.ba_runs == 3);
    CHECK(fake_backend_ptr->optimize_calls == 3);
    CHECK(std::abs(loop_stats.last_ba.final_cost - 1.0) < 1e-9);

    // 普通帧相对参考关键帧走 1，回环后应先放大为 2，再转向 Y 并平移。
    sdslam::SlamSystem scaled(std::make_unique<MovingTracker>(),
        std::make_unique<sdslam::MockMapper>(2), std::make_unique<ScaledLoop>());
    for (int i = 0; i < 3; ++i) CHECK(scaled.processFrame(makeFrame(i)));
    CHECK(scaled.stats().loops == 1 && scaled.stats().ba_runs == 0);
    CHECK(scaled.trajectory()[1].second.translation().isApprox(Eigen::Vector3d(3,2,0)));
    CHECK(scaled.trajectory()[1].second.linear().col(0).isApprox(Eigen::Vector3d::UnitY()));
    CHECK(scaled.trajectory()[2].second.translation().isApprox(Eigen::Vector3d(2,0,0)));

    // 首帧初始化钩子：Mapper::initialize 只调用一次。
    auto recording_mapper = std::make_unique<RecordingMapper>();
    RecordingMapper* recording_ptr = recording_mapper.get();
    sdslam::SlamSystem init_system(
        std::make_unique<sdslam::MockTracker>(),
        std::move(recording_mapper),
        std::make_unique<sdslam::MockBackend>());
    CHECK(init_system.processFrame(makeFrame(0.0), &pose));
    CHECK(init_system.processFrame(makeFrame(0.1), &pose));
    CHECK(recording_ptr->initialize_calls == 1);
    CHECK(init_system.stats().keyframes == 1);

    sdslam::SlamSystem turning(std::make_unique<RotationTracker>(),
        std::make_unique<sdslam::MockMapper>(1), std::make_unique<sdslam::MockBackend>());
    CHECK(turning.processFrame(makeFrame(0.0)));
    CHECK(turning.processFrame(makeFrame(0.1), &pose, &track_stats));
    CHECK(track_stats.rotation_only && turning.stats().keyframes == 1);
    CHECK(turning.trajectory().size() == 2 && pose.translation().isZero());
    CHECK(std::abs(Eigen::AngleAxisd(pose.linear()).angle() - 0.1) < 1e-8);

    // 真实回环后端通过系统门面触发 detectLoop -> optimize 的链路。
    sdslam::CameraIntrinsics loop_intrinsics;
    loop_intrinsics.fx = 500.0;
    loop_intrinsics.fy = 500.0;
    loop_intrinsics.cx = 320.0;
    loop_intrinsics.cy = 240.0;
    loop_intrinsics.width = 640;
    loop_intrinsics.height = 480;
    sdslam::KeyframePtr candidate;
    sdslam::KeyframePtr query;
    CHECK(buildLoopKeyframes(loop_intrinsics, &candidate, &query));
    sdslam::BackendParams loop_params;
    loop_params.min_gap = 0;
    loop_params.enable_global_ba = false;
    // SlamSystem 以首帧为坐标原点。保留原人造对应的相对位姿，注入很小的 VO 漂移。
    query->T_wc = candidate->T_wc.inverse() * query->T_wc;
    const auto true_query = query->T_wc;
    query->T_wc.translation().x() += 0.01;
    const auto initial_query = query->T_wc;
    auto orb_backend = std::make_unique<sdslam::OrbBackend>(
        loop_intrinsics, loop_params);
    sdslam::SlamSystem loop_system_with_orb(
        std::make_unique<sdslam::MockTracker>(),
        std::make_unique<ScriptedLoopMapper>(candidate, query),
        std::move(orb_backend));
    CHECK(loop_system_with_orb.processFrame(makeFrame(0.0, 640, 480), &pose));
    CHECK(loop_system_with_orb.processFrame(makeFrame(0.1, 640, 480), &pose));
    const sdslam::SlamStats orb_loop_stats = loop_system_with_orb.stats();
    CHECK(orb_loop_stats.keyframes == 2);
    CHECK(orb_loop_stats.loops == 1);
    CHECK(loop_system_with_orb.trajectory().size() == 2);
    CHECK((pose.translation()-true_query.translation()).norm() <
          (initial_query.translation()-true_query.translation()).norm());

    // 同一有效回环测量与极端错误的 VO 不相容，拒绝时不得写回或累计 BA。
    CHECK(buildLoopKeyframes(loop_intrinsics, &candidate, &query));
    const auto bad_query = query->T_wc;
    auto rejecting = std::make_unique<sdslam::OrbBackend>(loop_intrinsics, loop_params);
    auto* backend_ptr = rejecting.get();
    sdslam::SlamSystem rejected(std::make_unique<sdslam::MockTracker>(),
        std::make_unique<ScriptedLoopMapper>(candidate, query), std::move(rejecting));
    CHECK(rejected.processFrame(makeFrame(0.0)));
    CHECK(rejected.processFrame(makeFrame(0.1)));
    CHECK(rejected.stats().loops == 0 && rejected.stats().rejected_loops == 1);
    CHECK(rejected.stats().ba_runs == 0 && backend_ptr->loopEdges().empty());
    CHECK(query->T_wc.isApprox(bad_query) && query->scale == 1.0);

    std::cout << "test_app passed\n";
    return 0;
}
