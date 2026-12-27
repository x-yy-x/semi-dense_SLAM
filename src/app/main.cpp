#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "sdslam/app/frame_queue.h"
#include "sdslam/app/slam_system.h"
#include "sdslam/backend/backend.h"
#include "sdslam/backend/orb_backend.h"
#include "sdslam/camera/calibration.h"
#include "sdslam/core/camera.h"
#include "sdslam/core/config.h"
#include "sdslam/frontend/fixed_depth_tracker.h"
#include "sdslam/mapping/mapper.h"
#include "sdslam/mapping/semi_dense_mapper.h"

namespace sdslam {
int runOnline(VideoSource, const Camera&, Frame, const cv::CommandLineParser&,
              const std::string& mapping_config);
}

namespace {

const char* stateName(sdslam::TrackingState state) {
    switch (state) {
        case sdslam::TrackingState::kInitializing:
            return "INIT";
        case sdslam::TrackingState::kTracking:
            return "TRACK";
        case sdslam::TrackingState::kLost:
            return "LOST";
    }
    return "?";
}

// 俯视图：世界系 x 向右、z 向上，画轨迹与当前位姿。
cv::Mat drawTrajectory(const std::vector<std::pair<double, sdslam::SE3>>& poses,
                       int size = 480) {
    cv::Mat canvas(size, size, CV_8UC3, cv::Scalar(30, 30, 30));
    if (poses.empty()) {
        return canvas;
    }
    double min_x = poses.front().second.translation().x();
    double max_x = min_x;
    double min_z = poses.front().second.translation().z();
    double max_z = min_z;
    for (const auto& item : poses) {
        min_x = std::min(min_x, item.second.translation().x());
        max_x = std::max(max_x, item.second.translation().x());
        min_z = std::min(min_z, item.second.translation().z());
        max_z = std::max(max_z, item.second.translation().z());
    }
    const double span = std::max({max_x - min_x, max_z - min_z, 1e-3});
    const int margin = 24;
    const double scale = (size - 2 * margin) / span;
    auto project = [&](const Eigen::Vector3d& position) {
        const int x = margin + static_cast<int>((position.x() - min_x) * scale);
        const int y = size - margin -
                      static_cast<int>((position.z() - min_z) * scale);
        return cv::Point(x, y);
    };

    for (size_t i = 1; i < poses.size(); ++i) {
        cv::line(canvas, project(poses[i - 1].second.translation()),
                 project(poses[i].second.translation()),
                 cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
    }
    cv::circle(canvas, project(poses.back().second.translation()), 5,
               cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
    cv::putText(canvas, "trajectory", cv::Point(12, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 200), 1,
                cv::LINE_AA);
    return canvas;
}

}  // namespace

int main(int argc, char** argv) {
    cv::CommandLineParser parser(
        argc, argv,
        "{help h usage ? | | 显示帮助 }"
        "{source s | tum | 帧源类型: tum/video/usb/phone }"
        "{path p | | TUM 目录、视频文件或推流地址 }"
        "{usb | 0 | USB 摄像头索引 }"
        "{camera c | config/camera_phone.yaml | 相机参数文件 }"
        "{online | 0 | 顺序建图和深度反馈 }"
        "{mapping_config | | 建图参数文件；空时在线模式用 config/mapping_online.yaml，普通模式用 config/mapping.yaml }"
        "{frontend | config/frontend.yaml | 前端参数文件 }"
        "{app_config | config/app.yaml | 运行参数文件 }"
        "{mapper | mock | 建图器: semi_dense/mock }"
        "{backend_config | config/backend.yaml | 回环参数文件 }"
        "{output o | results | 输出目录 }"
        "{max_frames m | 0 | 最大帧数，0 表示不限 }"
        "{display d | 1 | 是否显示窗口 }"
        "{viz_interval | 2 | 在线模式点云/深度渲染刷新间隔（帧） }"
        "{viz_reference | 0 | 三维视图只显示当前参考关键帧点云 }"
        "{width w | 640 | 处理宽度，0 表示保持原尺寸 }"
        "{loop l | 0 | 是否启用 ORB 回环后端 }"
        "{start_frame | 0 | 文件源跳过的帧数，随后冷启动 }"
        "{seeds | 0 | 在线种子上限，0 沿用默认值或 dense }"
        "{balanced | 0 | 按 32 像素网格均衡种子 }"
        "{rotation_fallback | 1 | 明显转弯且地图跟踪失败时尝试仅估计旋转 }"
        "{reverse | 0 | 未收敛种子双向极线检查 }"
        "{pace | 0 | 依照 TUM 采集时间戳限制播放进度 }"
        "{record | 0 | 保存渲染帧和墙钟时间戳 }"
        "{dense | 0 | 是否提高种子密度（4000 个、间距 2 像素） }");

    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }

    sdslam::AppParams app_params =
        sdslam::loadAppParams(parser.get<std::string>("app_config"));
    sdslam::SourceConfig source;
    source.type = parser.get<std::string>("source");
    source.path = parser.get<std::string>("path");
    source.usb_index = parser.get<int>("usb");
    source.max_width = parser.get<int>("width");
    if (source.path.empty()) {
        source.path = app_params.path;
    }

    sdslam::VideoSource video;
    std::string error;
    if (!video.open(source, &error)) {
        std::cerr << "打开帧源失败: " << error << "\n";
        return 1;
    }

    sdslam::Frame first_frame;
    const int skip = parser.get<int>("start_frame");
    if (skip < 0 || (skip && source.type != "tum" && source.type != "video")) {
        std::cerr << "start_frame 仅适用于文件源且不能为负数\n";
        return 1;
    }
    for (int i = 0; i < skip; ++i) {
        if (!video.read(&first_frame)) {
            std::cerr << "跳过帧数超过文件长度\n";
            return 1;
        }
    }
    if (!video.read(&first_frame)) {
        std::cerr << "读取首帧失败\n";
        return 1;
    }

    const std::string camera_path = parser.get<std::string>("camera");
    sdslam::CameraIntrinsics intrinsics;
    try {
        // 统一使用带尺寸/宽高比检查的标定读取，按实际帧尺寸缩放内参。
        intrinsics = sdslam::loadCalibration(camera_path, first_frame.gray.size());
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    sdslam::Camera camera(intrinsics);
    first_frame.gray = camera.undistort(first_frame.gray);
    const sdslam::CameraIntrinsics rectified_intrinsics =
        camera.rectifiedIntrinsics();

    const bool online_mode = parser.get<int>("online") != 0;
    std::string mapping_config = parser.get<std::string>("mapping_config");
    if (mapping_config.empty()) {
        mapping_config = online_mode ? "config/mapping_online.yaml"
                                     : "config/mapping.yaml";
    }
    if (online_mode) {
        return sdslam::runOnline(std::move(video), camera, std::move(first_frame),
                                 parser, mapping_config);
    }

    const std::string mapper_name = parser.get<std::string>("mapper");
    if (mapper_name != "mock" && mapper_name != "semi_dense") {
        std::cerr << "未知建图器: " << mapper_name << "\n";
        return 1;
    }
    const bool use_real_mapper = mapper_name == "semi_dense";
    auto tracker = std::make_unique<sdslam::FixedDepthTracker>(
        camera.rectifiedK(), parser.get<std::string>("frontend"),
        use_real_mapper);
    if (!use_real_mapper) {
        std::cout << "固定深度仅供跟踪调试，轨迹没有真实距离尺度。\n";
    }
    std::unique_ptr<sdslam::Mapper> mapper;
    if (use_real_mapper) {
        mapper = std::make_unique<sdslam::SemiDenseMapper>(
            rectified_intrinsics, sdslam::loadMappingParams(mapping_config));
    } else {
        mapper = std::make_unique<sdslam::MockMapper>(10);
    }

    const bool loop_enabled = parser.get<int>("loop") != 0;
    std::unique_ptr<sdslam::Backend> backend;
    if (loop_enabled) {
        const sdslam::BackendParams backend_params =
            sdslam::loadBackendParams(
                parser.get<std::string>("backend_config"));
        backend = std::make_unique<sdslam::OrbBackend>(rectified_intrinsics,
                                                       backend_params);
    } else {
        backend = std::make_unique<sdslam::MockBackend>();
    }

    const auto* frontend = tracker.get();
    sdslam::SlamSystem system(std::move(tracker), std::move(mapper),
                              std::move(backend));

    sdslam::SE3 pose;
    sdslam::TrackStats track_stats;
    system.processFrame(first_frame, &pose, &track_stats);

    // 离线数据集不丢帧；实时摄像头只保留最新帧。
    const size_t queue_capacity =
        (source.type == "tum" || source.type == "video") ? 0 : 1;
    auto queue = std::make_shared<sdslam::FrameQueue>(queue_capacity);
    sdslam::CaptureWorker capture(std::move(video), queue);
    capture.start();

    const std::string output_dir = parser.get<std::string>("output");
    std::filesystem::create_directories(output_dir);
    const bool display = parser.get<int>("display") != 0;
    const int max_frames = parser.get<int>("max_frames");

    std::ofstream diagnostics(output_dir + "/tracking.csv");
    diagnostics << "timestamp,state,pixels,mean_abs_error,inlier_ratio\n"
                << std::setprecision(17) << first_frame.timestamp << ",INIT,0,0,0\n";
    int processed = 1;
    const auto start_time = std::chrono::steady_clock::now();
    sdslam::Frame frame;
    bool quit = false;
    while (!quit && (max_frames <= 0 || processed < max_frames)) {
        if (!queue->pop(&frame)) {
            break;
        }
        // 采集线程拿到的是原始图像；跟踪和建图统一使用去畸变后的灰度图。
        frame.gray = camera.undistort(frame.gray);
        const bool ok = system.processFrame(frame, &pose, &track_stats);
        diagnostics << frame.timestamp << (!ok ? ",LOST," : frontend->usedFlow() ? ",FLOW," : ",TRACK,")
                    << track_stats.n_pixels << ',';
        if (!frontend->usedFlow()) diagnostics << track_stats.mean_residual;
        diagnostics << ',' << track_stats.inlier_ratio << '\n';
        ++processed;

        if (display) {
            const sdslam::SlamStats stats = system.stats();
            const double elapsed =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start_time)
                    .count();
            const double fps = elapsed > 0.0 ? processed / elapsed : 0.0;

            cv::Mat canvas;
            cv::cvtColor(frame.gray, canvas, cv::COLOR_GRAY2BGR);
            std::ostringstream hud;
            hud << "frame " << stats.frames << "  fps " << std::fixed
                << std::setprecision(1) << fps << "  kf " << stats.keyframes
                << "  loops " << stats.loops << "  ba " << stats.ba_runs
                << "  tracked " << track_stats.n_pixels << "  "
                << stateName(stats.state);
            cv::putText(canvas, hud.str(), cv::Point(10, 28),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1,
                        cv::LINE_AA);

            cv::imshow("semi-dense SLAM", canvas);
            cv::imshow("trajectory", drawTrajectory(system.trajectory()));
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q') {
                quit = true;
            }
        }
    }

    capture.stop();
    system.saveTrajectory(output_dir + "/traj.txt");

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      start_time)
            .count();
    const sdslam::SlamStats stats = system.stats();
    std::cout << "处理帧数: " << stats.frames << "\n"
              << "关键帧数: " << stats.keyframes << "\n"
              << "回环次数: " << stats.loops << "\n"
              << "全局 BA 次数: " << stats.ba_runs << "\n"
              << "跟踪失败: " << stats.lost << "\n";
    if (stats.ba_runs > 0) {
        std::cout << "最近一次 BA: 点 " << stats.last_ba.points << "，观测 "
                  << stats.last_ba.observations << "，代价 "
                  << stats.last_ba.initial_cost << " -> "
                  << stats.last_ba.final_cost << "\n";
    }
    std::cout << "平均帧率: "
              << (elapsed > 0.0 ? stats.frames / elapsed : 0.0) << " FPS\n"
              << "轨迹文件: " << output_dir << "/traj.txt\n";
    return 0;
}
