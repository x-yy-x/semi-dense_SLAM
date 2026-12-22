#include "sdslam/app/frame_queue.h"
#include "sdslam/app/slam_system.h"
#include "sdslam/backend/orb_backend.h"
#include "sdslam/camera/video_source.h"
#include "sdslam/core/config.h"
#include "sdslam/frontend/fixed_depth_tracker.h"
#include "sdslam/mapping/semi_dense_mapper.h"
#include "sdslam/viz/visualization.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>

namespace sdslam {
namespace fs = std::filesystem;

namespace {

// 把一块 640x480/320x240 的图像安全缩放到画布面板，避免输入尺寸变化导致越界。
cv::Mat fitPanel(const cv::Mat& image, int width, int height) {
    if (image.empty()) {
        return cv::Mat(height, width, CV_8UC3, cv::Scalar(25, 25, 25));
    }
    cv::Mat resized;
    if (image.cols == width && image.rows == height) {
        resized = image.clone();
    } else {
        cv::resize(image, resized, cv::Size(width, height), 0, 0, cv::INTER_AREA);
    }
    return resized;
}

// 在线模式轨迹面板：绘制所有帧轨迹（不仅是关键帧），按主运动平面自适应投影。
cv::Mat renderOnlineTrajectory(const SlamSystem& system, int width, int height) {
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(20, 20, 20));
    const auto& trajectory = system.trajectory();
    if (trajectory.empty()) {
        cv::putText(image, "no trajectory", cv::Point(10, height / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200),
                    1, cv::LINE_AA);
        return image;
    }
    double min_y = trajectory.front().second.translation().y();
    double max_y = min_y;
    double min_z = trajectory.front().second.translation().z();
    double max_z = min_z;
    for (const auto& item : trajectory) {
        const Eigen::Vector3d& t = item.second.translation();
        min_y = std::min(min_y, t.y());
        max_y = std::max(max_y, t.y());
        min_z = std::min(min_z, t.z());
        max_z = std::max(max_z, t.z());
    }
    const bool use_y = (max_y - min_y) > (max_z - min_z);
    std::vector<Eigen::Vector2d> positions;
    positions.reserve(trajectory.size());
    for (const auto& item : trajectory) {
        const Eigen::Vector3d& t = item.second.translation();
        positions.emplace_back(t.x(), use_y ? t.y() : t.z());
    }
    Eigen::Vector2d low = positions.front(), high = low;
    for (const auto& p : positions) {
        low = low.cwiseMin(p);
        high = high.cwiseMax(p);
    }
    const Eigen::Vector2d span = high - low;
    const double factor = std::min(
        (width - 40.0) / std::max(1e-6, span.x()),
        (height - 40.0) / std::max(1e-6, span.y()));
    const Eigen::Vector2d center = 0.5 * low + 0.5 * high;
    cv::Point previous;
    for (size_t i = 0; i < positions.size(); ++i) {
        const Eigen::Vector2d p = (positions[i] - center) * factor;
        const cv::Point pixel(cvRound(width / 2.0 + p.x()),
                              cvRound(height / 2.0 - p.y()));
        if (i) {
            cv::line(image, previous, pixel, cv::Scalar(80, 200, 80), 1,
                     cv::LINE_AA);
        }
        previous = pixel;
    }
    if (!positions.empty()) {
        const Eigen::Vector2d first = (positions.front() - center) * factor;
        const Eigen::Vector2d last = (positions.back() - center) * factor;
        cv::circle(image,
                   cv::Point(cvRound(width / 2.0 + first.x()),
                             cvRound(height / 2.0 - first.y())),
                   3, cv::Scalar(0, 255, 255), -1);
        cv::circle(image,
                   cv::Point(cvRound(width / 2.0 + last.x()),
                             cvRound(height / 2.0 - last.y())),
                   4, cv::Scalar(0, 180, 255), -1);
    }
    cv::putText(image, use_y ? "frames X-Y" : "frames X-Z", cv::Point(8, 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(230, 230, 230), 1,
                cv::LINE_AA);
    return image;
}

// 在线模式实时窗口：当前帧、深度、点云、轨迹与系统状态。
cv::Mat renderOnlineCanvas(const Frame& frame, const SlamSystem& system,
                           const FixedDepthTracker& tracker,
                           const TrackStats& stats, const char* state,
                           int frame_index, double fps,
                           const cv::Mat& depth_panel,
                           const cv::Mat& cloud_panel,
                           const cv::Mat& trajectory_panel,
                           int cloud_points, int available_points) {
    cv::Mat current;
    if (frame.gray.empty()) {
        current = cv::Mat(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    } else {
        cv::cvtColor(frame.gray, current, cv::COLOR_GRAY2BGR);
        current = fitPanel(current, 640, 480);
    }
    const SlamStats slam_stats = system.stats();
    std::ostringstream hud;
    hud << state << "  frame " << frame_index << "  fps " << std::fixed
        << std::setprecision(1) << fps << "  kf " << slam_stats.keyframes
        << "  loops " << slam_stats.loops << "  ba " << slam_stats.ba_runs
        << "  pts " << stats.n_pixels;
    cv::putText(current, hud.str(), cv::Point(10, 26),
                cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(0, 255, 0), 1,
                cv::LINE_AA);
    std::ostringstream detail;
    detail << (tracker.usedMap() ? "MAP" : tracker.usedFlow() ? "FLOW" : "TRACK")
           << "  res " << std::fixed << std::setprecision(2)
           << stats.mean_residual << "  inlier " << std::setprecision(3)
           << stats.inlier_ratio << "  depth " << available_points;
    cv::putText(current, detail.str(), cv::Point(10, 52),
                cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(0, 230, 255), 1,
                cv::LINE_AA);

    cv::Mat canvas(480, 1280, CV_8UC3, cv::Scalar(18, 18, 18));
    current.copyTo(canvas(cv::Rect(0, 0, 640, 480)));

    cv::Mat depth = fitPanel(depth_panel, 320, 240);
    cv::putText(depth, "depth", cv::Point(8, 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(230, 230, 230), 1,
                cv::LINE_AA);
    depth.copyTo(canvas(cv::Rect(640, 0, 320, 240)));

    cv::Mat cloud = fitPanel(cloud_panel, 320, 240);
    if (cloud_points == 0) {
        cv::putText(cloud, "waiting for converged points", cv::Point(12, 128),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(200, 200, 200),
                    1, cv::LINE_AA);
    }
    std::ostringstream cloud_label;
    cloud_label << "cloud " << cloud_points;
    cv::putText(cloud, cloud_label.str(), cv::Point(8, 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(230, 230, 230), 1,
                cv::LINE_AA);
    cloud.copyTo(canvas(cv::Rect(960, 0, 320, 240)));

    cv::Mat trajectory = fitPanel(trajectory_panel, 320, 240);
    trajectory.copyTo(canvas(cv::Rect(640, 240, 320, 240)));

    cv::Mat info(240, 320, CV_8UC3, cv::Scalar(25, 32, 42));
    const std::vector<std::string> lines = {
        "state: " + std::string(state),
        "frames: " + std::to_string(slam_stats.frames),
        "keyframes: " + std::to_string(slam_stats.keyframes),
        "loops / BA: " + std::to_string(slam_stats.loops) + " / " +
            std::to_string(slam_stats.ba_runs),
        "map points: " + std::to_string(cloud_points),
        "available depth: " + std::to_string(available_points),
        "residual: " + std::to_string(stats.mean_residual),
        "inlier: " + std::to_string(stats.inlier_ratio),
        "ESC / q: quit",
    };
    int y = 26;
    for (const auto& line : lines) {
        cv::putText(info, line, cv::Point(12, y), cv::FONT_HERSHEY_SIMPLEX,
                    0.48, cv::Scalar(210, 225, 240), 1, cv::LINE_AA);
        y += 24;
    }
    info.copyTo(canvas(cv::Rect(960, 240, 320, 240)));
    return canvas;
}

}  // namespace

static void exportSegment(const SlamSystem& system, const CameraIntrinsics& k,
                          const fs::path& dir, std::ostream& trajectory) {
    fs::create_directories(dir);
    system.saveTrajectory((dir / "traj.txt").string());
    trajectory << std::ifstream(dir / "traj.txt").rdbuf();
    const auto keys = system.map().keyframes();
    CloudColorOptions color{CloudColorMode::kDepth, 0.3, 3.0};
    const auto cloud = extractPointCloud(keys, k, 0.25, color);
    writePly(dir / "map.ply", cloud);
    for (const auto& key : keys) {
        const auto file = dir / ("keyframe_" + std::to_string(key->id) + ".yml.gz");
        cv::FileStorage out(file.string(), cv::FileStorage::WRITE);
        out << "timestamp" << key->timestamp << "gray" << key->pyramid.front()
            << "rho" << key->depth.rho << "valid" << key->depth.valid;
    }
    std::cout << dir << " keys=" << keys.size() << " points=" << cloud.size()
              << std::endl;
}

// 在线模式：异步采集最新帧，顺序跟踪/建图，可选实时窗口与回环后端。
int runOnline(VideoSource video, const Camera& camera, Frame first_frame,
              const cv::CommandLineParser& parser,
              const std::string& mapping_config) {
    const auto& K = camera.rectifiedK();
    CameraIntrinsics k = camera.rectifiedIntrinsics();
    k.width = first_frame.gray.cols;
    k.height = first_frame.gray.rows;
    const auto params = loadMappingParams(mapping_config);
    const bool loop_enabled = parser.get<int>("loop") != 0;
    const bool display = parser.get<int>("display") != 0;
    const int viz_interval = std::max(1, parser.get<int>("viz_interval"));
    const fs::path root(parser.get<std::string>("output"));
    if (!fs::create_directories(root / "segments")) {
        std::cerr << "请选择新的输出目录，避免混入旧地图。\n";
        return 1;
    }
    const int limit = parser.get<int>("max_frames");
    std::ofstream log(root / "tracking.csv"), trajectory(root / "traj.txt");
    log << "timestamp,state,pixels,mean_abs_error,inlier_ratio,segment,available,correction\n"
        << std::setprecision(17);

    // 手机/摄像头只保留最新帧；离线 TUM/视频不丢帧。
    const std::string source_type = parser.get<std::string>("source");
    const size_t queue_capacity =
        (source_type == "tum" || source_type == "video") ? 0 : 1;
    auto queue = std::make_shared<FrameQueue>(queue_capacity);
    CaptureWorker capture(std::move(video), queue);
    capture.start();

    int i = 0, lost = 0, accepted = 0, failures = 0, start = 0;
    bool expired = false;
    FixedDepthTracker* tracker = nullptr;
    std::unique_ptr<SlamSystem> system;
    auto save = [&] {
        if (system) {
            exportSegment(*system, k, root / "segments" / std::to_string(start) / "map",
                          trajectory);
        }
    };

    // 可视化缓存：点云/深度/轨迹按 viz_interval 或关键帧变化刷新。
    cv::Mat depth_panel, cloud_panel, trajectory_panel;
    int cloud_points = 0;
    int last_keyframe_count = -1;
    int last_loop_count = -1;
    int last_ba_runs = -1;
    CameraIntrinsics view_k = k;
    view_k.width = 320;
    view_k.height = 240;
    view_k.fx *= 0.5;
    view_k.fy *= 0.5;
    view_k.cx *= 0.5;
    view_k.cy *= 0.5;

    Frame frame = std::move(first_frame);
    const auto start_time = std::chrono::steady_clock::now();
    bool quit = false;
    cv::Mat last_canvas;
    while (!quit && (limit <= 0 || i < limit)) {
        if (i > 0) {
            if (!queue->pop(&frame)) {
                break;
            }
            frame.gray = camera.undistort(frame.gray);
        }
        // 连续丢帧才另起局部段，避免手抖/瞬态模糊触发过度分段。
        if (!system || failures >= 5 || expired) {
            if (system) {
                save();
            }
            start = i;
            auto frontend = std::make_unique<FixedDepthTracker>(
                K, parser.get<std::string>("frontend"), true);
            tracker = frontend.get();
            std::unique_ptr<Backend> backend;
            if (loop_enabled) {
                backend = std::make_unique<OrbBackend>(
                    k, loadBackendParams(parser.get<std::string>("backend_config")));
            } else {
                backend = std::make_unique<MockBackend>();
            }
            system = std::make_unique<SlamSystem>(
                std::move(frontend), std::make_unique<SemiDenseMapper>(k, params),
                std::move(backend));
            depth_panel.release();
            cloud_panel.release();
            trajectory_panel.release();
            last_keyframe_count = -1;
            last_loop_count = -1;
            last_ba_runs = -1;
        }
        const auto ref = system->map().reference();
        const int available = ref ? cv::countNonZero(ref->depth.valid == 1) : 0;
        SE3 pose;
        TrackStats stats;
        const bool ok = system->processFrame(frame, &pose, &stats);
        // 冷启动期间若已转出原视场且仍无深度，重新选择参考帧。
        expired = ok && ref && !available &&
                  cv::countNonZero(ref->depth.valid == 1) == 0 &&
                  Eigen::AngleAxisd(ref->T_wc.linear().transpose() * pose.linear())
                          .angle() > 0.35;
        failures = ok ? 0 : failures + 1;
        lost += !ok;
        accepted += tracker->usedMap();
        const char* state = !ref ? "INIT"
                                 : !ok ? "LOST"
                                       : tracker->usedMap()
                                             ? "MAP"
                                             : tracker->usedFlow() ? "FLOW" : "TRACK";
        log << frame.timestamp << ',' << state << ',' << stats.n_pixels << ',';
        if (ref && ok && !tracker->usedFlow()) {
            log << stats.mean_residual;
        }
        log << ',' << stats.inlier_ratio << ',' << start << ',' << available << ','
            << tracker->correction() << '\n';

        if (display) {
            const SlamStats slam_stats = system->stats();
            const bool refresh_viz =
                depth_panel.empty() || cloud_panel.empty() || trajectory_panel.empty() ||
                (i % viz_interval == 0) ||
                slam_stats.keyframes != last_keyframe_count ||
                slam_stats.loops != last_loop_count ||
                slam_stats.ba_runs != last_ba_runs;
            if (refresh_viz) {
                last_keyframe_count = slam_stats.keyframes;
                last_loop_count = slam_stats.loops;
                last_ba_runs = slam_stats.ba_runs;
                const auto keys = system->map().keyframes();
                if (ref && !ref->depth.empty()) {
                    try {
                        cv::Mat depth = colorizeDepth(ref->depth, 0.2, 5.0);
                        depth_panel = fitPanel(depth, 320, 240);
                    } catch (const std::exception&) {
                        depth_panel.release();
                    }
                }
                try {
                    CloudColorOptions color{CloudColorMode::kDepth, 0.2, 5.0};
                    const auto cloud = extractPointCloud(keys, k, 0.25, color);
                    cloud_points = static_cast<int>(cloud.size());
                    if (!cloud.empty()) {
                        cv::Mat rendered =
                            renderPointCloud(cloud, view_k, sim3FromSE3(pose, 1.0));
                        cloud_panel = fitPanel(rendered, 320, 240);
                    } else {
                        cloud_panel = cv::Mat(240, 320, CV_8UC3, cv::Scalar(25, 25, 25));
                    }
                    trajectory_panel =
                        fitPanel(renderOnlineTrajectory(*system, 320, 240), 320, 240);
                } catch (const std::exception&) {
                    cloud_panel = cv::Mat(240, 320, CV_8UC3, cv::Scalar(25, 25, 25));
                }
            }
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start_time)
                    .count();
            const double fps = elapsed > 0.0 ? i / elapsed : 0.0;
            const cv::Mat canvas = renderOnlineCanvas(
                frame, *system, *tracker, stats, state, i, fps, depth_panel,
                cloud_panel, trajectory_panel, cloud_points, available);
            last_canvas = canvas;
            cv::imshow("semi-dense SLAM online", canvas);
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q') {
                quit = true;
            }
        }

        ++i;
        if (i % 100 == 0) {
            std::cout << i << " MAP=" << accepted << " LOST=" << lost << std::endl;
        }
    }
    capture.stop();
    save();
    if (!last_canvas.empty()) {
        cv::imwrite((root / "online_preview.png").string(), last_canvas);
    }
    const auto final_stats = system ? system->stats() : SlamStats{};
    std::cout << i << " frames, MAP=" << accepted << " LOST=" << lost
              << " loops=" << final_stats.loops
              << " ba=" << final_stats.ba_runs << std::endl;
    return accepted ? 0 : 2;
}
}  // namespace sdslam
