#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>

#include <opencv2/core.hpp>

#include "sdslam/app/frame_queue.h"
#include "sdslam/app/slam_system.h"
#include "sdslam/backend/backend.h"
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

    std::cout << "test_app passed\n";
    return 0;
}
