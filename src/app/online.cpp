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

// 在线模式 3D 轨迹面板：透视投影、显示平滑（不改写 traj.txt）、可旋转视角。
cv::Mat renderOnlineTrajectory(const SlamSystem& system, int width, int height,
                               double yaw, double pitch) {
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(20, 20, 20));
    const auto& trajectory = system.trajectory();
    if (trajectory.empty()) {
        cv::putText(image, "no trajectory", cv::Point(10, height / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200),
                    1, cv::LINE_AA);
        return image;
    }
    std::vector<Eigen::Vector3d> raw;
    raw.reserve(trajectory.size());
    for (const auto& item : trajectory) {
        raw.push_back(item.second.translation());
    }
    // 仅用于显示的指数平滑，保留原始轨迹文件不变，避免细小抖动把显示拉得很剧烈。
    std::vector<Eigen::Vector3d> smooth(raw.size());
    smooth.front() = raw.front();
    const double alpha = 0.22;
    for (size_t i = 1; i < raw.size(); ++i) {
        smooth[i] = smooth[i - 1] + alpha * (raw[i] - smooth[i - 1]);
    }
    Eigen::Vector3d low = smooth.front(), high = smooth.front();
    for (const auto& p : smooth) {
        low = low.cwiseMin(p);
        high = high.cwiseMax(p);
    }
    const Eigen::Vector3d span = high - low;
    // 给显示范围设一个下限，轨迹只在小范围内抖动时不要把它放大铺满整个面板。
    const double max_span = std::max({span.x(), span.y(), span.z(), 0.05});
    const Eigen::Vector3d center = 0.5 * low + 0.5 * high;
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double radius = std::min(width, height) * 0.34;
    const auto project = [&](const Eigen::Vector3d& p) {
        const Eigen::Vector3d q = (p - center) / max_span;
        const double x1 = q.x() * cy - q.y() * sy;
        const double y1 = q.x() * sy + q.y() * cy;
        const double z1 = q.z();
        const double y2 = y1 * cp - z1 * sp;
        const double z2 = y1 * sp + z1 * cp;
        return cv::Point(cvRound(width * 0.5 + x1 * radius),
                         cvRound(height * 0.5 - z2 * radius));
    };
    // 在 z=low.z() 平面画 4x4 网格，帮助建立三维空间感。
    const int grid_count = 4;
    for (int i = 0; i <= grid_count; ++i) {
        const double fx = low.x() + span.x() * i / grid_count;
        const double fy = low.y() + span.y() * i / grid_count;
        cv::line(image, project(Eigen::Vector3d(fx, low.y(), low.z())),
                 project(Eigen::Vector3d(fx, high.y(), low.z())),
                 cv::Scalar(55, 65, 75), 1, cv::LINE_AA);
        cv::line(image, project(Eigen::Vector3d(low.x(), fy, low.z())),
                 project(Eigen::Vector3d(high.x(), fy, low.z())),
                 cv::Scalar(55, 65, 75), 1, cv::LINE_AA);
    }
    // 轨迹起点的世界坐标轴。
    const Eigen::Vector3d origin = smooth.front();
    const double axis_len = max_span * 0.22;
    const auto drawAxis = [&](const Eigen::Vector3d& axis, cv::Scalar color,
                              const char* label) {
        const cv::Point end = project(origin + axis * axis_len);
        cv::line(image, project(origin), end, color, 1, cv::LINE_AA);
        cv::putText(image, label, end + cv::Point(2, -2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv::LINE_AA);
    };
    drawAxis(Eigen::Vector3d::UnitX(), cv::Scalar(80, 80, 240), "X");
    drawAxis(Eigen::Vector3d::UnitY(), cv::Scalar(80, 220, 80), "Y");
    drawAxis(Eigen::Vector3d::UnitZ(), cv::Scalar(240, 140, 60), "Z");
    // 平滑轨迹。
    cv::Point previous = project(smooth.front());
    for (size_t i = 1; i < smooth.size(); ++i) {
        const cv::Point pixel = project(smooth[i]);
        cv::line(image, previous, pixel, cv::Scalar(80, 210, 90), 2,
                 cv::LINE_AA);
        previous = pixel;
    }
    cv::circle(image, project(smooth.front()), 4, cv::Scalar(0, 255, 255), -1);
    cv::circle(image, project(smooth.back()), 4, cv::Scalar(0, 140, 255), -1);
    cv::putText(image, "3D trajectory (display smoothed)", cv::Point(8, 18),
                cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(230, 230, 230), 1,
                cv::LINE_AA);
    cv::putText(image, "A/D/W/S rotate", cv::Point(8, height - 8),
                cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(180, 190, 200), 1,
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
        "A/D/W/S rotate 3D, q quit",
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

    // 可视化缓存：点云/深度按 viz_interval 或关键帧变化刷新；3D 轨迹每帧平滑刷新。
    cv::Mat depth_panel, cloud_panel, trajectory_panel;
    double view_yaw = 0.65;
    double view_pitch = 0.35;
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
                depth_panel.empty() || cloud_panel.empty() ||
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
                } catch (const std::exception&) {
                    cloud_panel = cv::Mat(240, 320, CV_8UC3, cv::Scalar(25, 25, 25));
                }
            }
            trajectory_panel = fitPanel(
                renderOnlineTrajectory(*system, 320, 240, view_yaw, view_pitch),
                320, 240);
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
            } else if (key == 'a' || key == 'A') {
                view_yaw -= 0.12;
            } else if (key == 'd' || key == 'D') {
                view_yaw += 0.12;
            } else if (key == 'w' || key == 'W') {
                view_pitch = std::min(1.2, view_pitch + 0.08);
            } else if (key == 's' || key == 'S') {
                view_pitch = std::max(-1.2, view_pitch - 0.08);
            } else if (key == 'r' || key == 'R') {
                view_yaw = 0.65;
                view_pitch = 0.35;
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
