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

// 返回显示用平滑轨迹；原始 SlamSystem::trajectory() 和 traj.txt 不受影响。
std::vector<Eigen::Vector3d> smoothTrajectory(const SlamSystem& system,
                                               double alpha = 0.22) {
    const auto& trajectory = system.trajectory();
    std::vector<Eigen::Vector3d> smooth;
    smooth.reserve(trajectory.size());
    for (const auto& item : trajectory) {
        const Eigen::Vector3d p = item.second.translation();
        if (smooth.empty()) {
            smooth.push_back(p);
        } else {
            smooth.push_back(smooth.back() + alpha * (p - smooth.back()));
        }
    }
    return smooth;
}

CloudColorOptions colorOptionsForMode(int mode, const MappingParams& params) {
    CloudColorOptions options;
    if (mode == 0) {
        options.mode = CloudColorMode::kInverseDepth;
        options.min_inverse_depth = params.rho_min;
        options.max_inverse_depth = params.rho_max;
    } else if (mode == 1) {
        options.mode = CloudColorMode::kDepth;
        options.min_depth = 1.0 / params.rho_max;
        options.max_depth = 1.0 / params.rho_min;
    } else {
        options.mode = CloudColorMode::kGray;
    }
    return options;
}

// 左侧面板：当前帧灰度图 + 半稠密点云投影叠加（按当前颜色模式着色）。
cv::Mat renderDepthOverlay(const Frame& frame,
                           const std::vector<CloudPoint>& cloud,
                           const CameraIntrinsics& k, const SE3& pose,
                           double view_scale, bool overlay_enabled,
                           int width, int height) {
    cv::Mat base;
    if (frame.gray.empty()) {
        base = cv::Mat(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
    } else {
        cv::cvtColor(frame.gray, base, cv::COLOR_GRAY2BGR);
        base = fitPanel(base, width, height);
    }
    if (!overlay_enabled || cloud.empty()) {
        return base;
    }
    try {
        cv::Mat colored =
            renderPointCloud(cloud, k, sim3FromSE3(pose, view_scale));
        colored = fitPanel(colored, width, height);
        // 半稠密点本身只有单像素，轻微膨胀让叠加后的彩色点更清晰。
        const cv::Mat kernel =
            cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::dilate(colored, colored, kernel);
        cv::Mat gray;
        cv::cvtColor(colored, gray, cv::COLOR_BGR2GRAY);
        cv::Mat mask;
        cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY);
        cv::Mat blended;
        cv::addWeighted(base, 0.25, colored, 0.75, 0.0, blended);
        blended.copyTo(base, mask);
    } catch (const std::exception&) {
        // 点云尚未收敛/无效时保留灰度底图。
    }
    return base;
}

// 右侧面板：3D 重建视图，包含半稠密点云、相机视锥与轨迹。
cv::Mat renderScene3D(const std::vector<CloudPoint>& cloud,
                      const SlamSystem& system,
                      const CameraIntrinsics& frame_k,
                      const SE3& current_pose, double yaw, double pitch,
                      double zoom, bool show_frustums, int width,
                      int height) {
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(22, 22, 22));
    Eigen::Vector3d low = Eigen::Vector3d::Constant(1e12);
    Eigen::Vector3d high = -low;
    bool has_scene = false;
    const auto addPoint = [&](const Eigen::Vector3d& point) {
        if (!point.allFinite()) return;
        low = low.cwiseMin(point);
        high = high.cwiseMax(point);
        has_scene = true;
    };
    // 点云里可能有少量远距离离群点；用中位数 + 95% 分位距离确定主体包围盒，
    // 否则少数飞点会把视角拉远，导致真正的主体结构缩成几个像素。
    std::vector<Eigen::Vector3d> cloud_world;
    cloud_world.reserve(cloud.size());
    for (const auto& point : cloud) {
        if (point.world.allFinite()) cloud_world.push_back(point.world);
    }
    if (cloud_world.size() >= 50) {
        auto median_of = [&](int axis) {
            std::vector<double> values;
            values.reserve(cloud_world.size());
            for (const auto& point : cloud_world) values.push_back(point[axis]);
            const size_t mid = values.size() / 2;
            std::nth_element(values.begin(), values.begin() + mid, values.end());
            return values[mid];
        };
        const Eigen::Vector3d median(median_of(0), median_of(1), median_of(2));
        std::vector<double> distances;
        distances.reserve(cloud_world.size());
        for (const auto& point : cloud_world) {
            distances.push_back((point - median).norm());
        }
        const size_t mid = distances.size() / 2;
        std::nth_element(distances.begin(), distances.begin() + mid, distances.end());
        const double threshold = distances[mid] * 2.0;
        for (const auto& point : cloud_world) {
            if ((point - median).norm() <= threshold) addPoint(point);
        }
    } else {
        for (const auto& point : cloud_world) addPoint(point);
    }
    const auto keys = system.map().keyframes();
    for (const auto& key : keys) {
        if (key) addPoint(key->T_wc.translation());
    }
    const auto smooth = smoothTrajectory(system);
    for (const auto& point : smooth) addPoint(point);
    if (!has_scene) {
        cv::putText(image, "waiting for map...", cv::Point(16, height / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 200),
                    1, cv::LINE_AA);
        return image;
    }
    const Eigen::Vector3d span = high - low;
    const double max_span = std::max({span.x(), span.y(), span.z(), 0.05});
    const Eigen::Vector3d center = 0.5 * low + 0.5 * high;
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    // 相机坐标系 x 右、y 下、z 前；展示时以 -Y 为世界“上”方向，
    // 这样首帧朝 +Z 看时场景位于相机前方，而不是悬在头顶。
    const Eigen::Vector3d world_up(0.0, -1.0, 0.0);
    const Eigen::Vector3d horizontal1(1.0, 0.0, 0.0);
    const Eigen::Vector3d horizontal2 = world_up.cross(horizontal1);
    Eigen::Vector3d dir =
        (cp * cy) * horizontal1 + (cp * sy) * horizontal2 + sp * world_up;
    dir.normalize();
    const double distance =
        std::max(max_span * 1.8 / std::max(0.2, zoom), 0.05);
    const Eigen::Vector3d cam_pos = center + dir * distance;
    const Eigen::Vector3d forward = (center - cam_pos).normalized();
    Eigen::Vector3d right = forward.cross(world_up);
    if (right.norm() < 1e-6) {
        right = horizontal1;
    } else {
        right.normalize();
    }
    const Eigen::Vector3d up = right.cross(forward).normalized();
    Eigen::Matrix3d R_wc;
    R_wc.col(0) = right;
    R_wc.col(1) = -up;
    R_wc.col(2) = forward;
    Sim3 view_to_world;
    view_to_world.rotation = R_wc;
    view_to_world.translation = cam_pos;
    view_to_world.scale = 1.0;

    CameraIntrinsics scene_k;
    scene_k.width = width;
    scene_k.height = height;
    scene_k.fx = scene_k.fy = height * 1.05;
    scene_k.cx = width * 0.5;
    scene_k.cy = height * 0.5;
    scene_k.k1 = scene_k.k2 = scene_k.p1 = scene_k.p2 = scene_k.k3 = 0.0;

    const auto project = [&](const Eigen::Vector3d& point, cv::Point* out) {
        const Eigen::Vector3d pc = R_wc.transpose() * (point - cam_pos);
        if (pc.z() <= 1e-6 || !pc.allFinite()) return false;
        const double u = scene_k.fx * pc.x() / pc.z() + scene_k.cx;
        const double v = scene_k.fy * pc.y() / pc.z() + scene_k.cy;
        if (!std::isfinite(u) || !std::isfinite(v)) return false;
        *out = cv::Point(cvRound(u), cvRound(v));
        return true;
    };

    // 3D 网格放在场景底部（Y 最大处，Y 轴向下），并绘制世界坐标轴。
    const int grid_count = 4;
    const double grid_y = high.y();
    for (int i = 0; i <= grid_count; ++i) {
        const double fx = low.x() + span.x() * i / grid_count;
        const double fz = low.z() + span.z() * i / grid_count;
        cv::Point a, b;
        if (project(Eigen::Vector3d(fx, grid_y, low.z()), &a) &&
            project(Eigen::Vector3d(fx, grid_y, high.z()), &b)) {
            cv::line(image, a, b, cv::Scalar(55, 65, 75), 1, cv::LINE_AA);
        }
        if (project(Eigen::Vector3d(low.x(), grid_y, fz), &a) &&
            project(Eigen::Vector3d(high.x(), grid_y, fz), &b)) {
            cv::line(image, a, b, cv::Scalar(55, 65, 75), 1, cv::LINE_AA);
        }
    }
    Eigen::Vector3d axes_origin = Eigen::Vector3d::Zero();
    if (!smooth.empty()) axes_origin = smooth.front();
    else if (!keys.empty()) axes_origin = keys.front()->T_wc.translation();
    const double axis_len = max_span * 0.18;
    const auto drawAxis = [&](const Eigen::Vector3d& axis, cv::Scalar color,
                              const char* label) {
        cv::Point origin_px, end_px;
        if (project(axes_origin, &origin_px) &&
            project(axes_origin + axis * axis_len, &end_px)) {
            cv::line(image, origin_px, end_px, color, 1, cv::LINE_AA);
            cv::putText(image, label, end_px + cv::Point(2, -2),
                        cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv::LINE_AA);
        }
    };
    drawAxis(Eigen::Vector3d::UnitX(), cv::Scalar(80, 80, 240), "X");
    drawAxis(Eigen::Vector3d::UnitY(), cv::Scalar(80, 220, 80), "Y");
    drawAxis(Eigen::Vector3d::UnitZ(), cv::Scalar(240, 140, 60), "Z");

    // 先渲染点云（z-buffer），再叠加轨迹和相机视锥。
    if (!cloud.empty()) {
        try {
            cv::Mat cloud_image = renderPointCloud(cloud, scene_k, view_to_world);
            // 半稠密点稀疏时单像素几乎不可见，轻微膨胀增强可读性。
            cv::dilate(cloud_image, cloud_image,
                       cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2)));
            cv::Mat gray, mask;
            cv::cvtColor(cloud_image, gray, cv::COLOR_BGR2GRAY);
            cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY);
            cloud_image.copyTo(image, mask);
        } catch (const std::exception&) {
        }
    }
    if (smooth.size() > 1) {
        cv::Point previous;
        bool have_previous = false;
        for (const auto& point : smooth) {
            cv::Point pixel;
            if (!project(point, &pixel)) {
                have_previous = false;
                continue;
            }
            if (have_previous) {
                cv::line(image, previous, pixel, cv::Scalar(80, 210, 90), 2,
                         cv::LINE_AA);
            }
            previous = pixel;
            have_previous = true;
        }
    }
    if (!smooth.empty()) {
        cv::Point start_px, current_px;
        if (project(smooth.front(), &start_px)) {
            cv::circle(image, start_px, 4, cv::Scalar(0, 255, 255), -1);
        }
        if (project(smooth.back(), &current_px)) {
            cv::circle(image, current_px, 4, cv::Scalar(0, 140, 255), -1);
        }
    }

    const auto drawFrustum = [&](const SE3& pose, cv::Scalar color,
                                 int thickness) {
        const double depth = max_span * 0.12;
        const double fx = frame_k.fx, fy = frame_k.fy;
        const double cx = frame_k.cx, cy = frame_k.cy;
        const double us[4] = {0.0, static_cast<double>(frame_k.width - 1),
                              static_cast<double>(frame_k.width - 1), 0.0};
        const double vs[4] = {0.0, 0.0,
                              static_cast<double>(frame_k.height - 1),
                              static_cast<double>(frame_k.height - 1)};
        cv::Point corners[4];
        bool valid[4];
        for (int i = 0; i < 4; ++i) {
            const Eigen::Vector3d pc(
                (us[i] - cx) / fx * depth, (vs[i] - cy) / fy * depth, depth);
            const Eigen::Vector3d pw =
                pose.linear() * pc + pose.translation();
            valid[i] = project(pw, &corners[i]);
        }
        cv::Point center_px;
        const bool center_valid = project(pose.translation(), &center_px);
        for (int i = 0; i < 4; ++i) {
            if (!valid[i]) continue;
            if (center_valid) {
                cv::line(image, center_px, corners[i], color, thickness,
                         cv::LINE_AA);
            }
            const int next = (i + 1) % 4;
            if (valid[next]) {
                cv::line(image, corners[i], corners[next], color, thickness,
                         cv::LINE_AA);
            }
        }
    };
    if (show_frustums) {
        for (const auto& key : keys) {
            if (key) drawFrustum(key->T_wc, cv::Scalar(130, 160, 160), 1);
        }
        drawFrustum(current_pose, cv::Scalar(0, 255, 255), 2);
    }
    cv::putText(image, "3D reconstruction", cv::Point(10, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(230, 230, 230), 1,
                cv::LINE_AA);
    return image;
}

// 方案 B 主窗口：左侧原图 + 逆深度叠加，右侧 3D 重建，底部颜色条与统计。
cv::Mat renderPlanBCanvas(const cv::Mat& overlay_panel,
                          const cv::Mat& scene_panel,
                          const SlamSystem& system,
                          const FixedDepthTracker& tracker,
                          const TrackStats& stats, const char* state,
                          int frame_index, double fps, int cloud_points,
                          int available_points, int color_mode,
                          const CloudColorOptions& color_options,
                          bool overlay_use_reference,
                          bool overlay_base_reference,
                          int scene_color_mode) {
    const int panel_w = overlay_panel.cols;
    const int panel_h = overlay_panel.rows;
    const int bar_h = 160;
    cv::Mat canvas(panel_h + bar_h, panel_w * 2, CV_8UC3,
                   cv::Scalar(18, 18, 18));
    overlay_panel.copyTo(canvas(cv::Rect(0, 0, panel_w, panel_h)));
    scene_panel.copyTo(canvas(cv::Rect(panel_w, 0, panel_w, panel_h)));
    const SlamStats slam_stats = system.stats();

    // 左上 HUD。
    std::ostringstream hud;
    hud << state << "  frame " << frame_index << "  fps " << std::fixed
        << std::setprecision(1) << fps << "  kf " << slam_stats.keyframes
        << "  loops " << slam_stats.loops << "  ba " << slam_stats.ba_runs
        << "  pts " << stats.n_pixels;
    cv::putText(canvas, hud.str(), cv::Point(10, 24),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 1,
                cv::LINE_AA);
    std::ostringstream detail;
    detail << (tracker.usedMap() ? "MAP" : tracker.usedFlow() ? "FLOW" : "TRACK")
           << "  res " << std::fixed << std::setprecision(2)
           << stats.mean_residual << "  inlier " << std::setprecision(3)
           << stats.inlier_ratio << "  depth " << available_points;
    cv::putText(canvas, detail.str(), cv::Point(10, 48),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 230, 255), 1,
                cv::LINE_AA);

    cv::Mat bar(bar_h, panel_w * 2, CV_8UC3, cv::Scalar(24, 30, 40));

    // 左侧颜色条。
    const int bx = 22, by = 38, bw = 250, bh = 16;
    const char* color_title = color_mode == 0
                                  ? "inverse depth (rho)"
                                  : color_mode == 1 ? "depth" : "grayscale";
    cv::putText(bar, color_title, cv::Point(bx, 24),
                cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(220, 230, 240), 1,
                cv::LINE_AA);
    cv::Mat ramp(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i) {
        ramp.at<unsigned char>(0, i) = static_cast<unsigned char>(i);
    }
    cv::Mat color_bar;
    if (color_mode == 2) {
        cv::cvtColor(ramp, color_bar, cv::COLOR_GRAY2BGR);
    } else {
        cv::applyColorMap(ramp, color_bar, cv::COLORMAP_TURBO);
    }
    cv::resize(color_bar, color_bar, cv::Size(bw, bh));
    color_bar.copyTo(bar(cv::Rect(bx, by, bw, bh)));
    std::ostringstream range_text;
    if (color_mode == 0) {
        range_text << std::fixed << std::setprecision(2)
                   << color_options.min_inverse_depth << "  ->  "
                   << color_options.max_inverse_depth;
    } else if (color_mode == 1) {
        range_text << std::fixed << std::setprecision(2)
                   << color_options.min_depth << "  ->  "
                   << color_options.max_depth;
    } else {
        range_text << "gray level";
    }
    cv::putText(bar, range_text.str(), cv::Point(bx, by + bh + 18),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(180, 195, 210), 1,
                cv::LINE_AA);
    const char* scene_color_name = scene_color_mode == 0
                                       ? "inverse-depth"
                                       : scene_color_mode == 1 ? "depth" : "gray";
    cv::putText(bar,
                "cloud " + std::to_string(cloud_points) +
                    "  " + (overlay_use_reference ? "REF" : "MAP") +
                    "/" + (overlay_base_reference ? "keyframe" : "current") +
                    "/" + scene_color_name,
                cv::Point(bx, by + bh + 44), cv::FONT_HERSHEY_SIMPLEX, 0.36,
                cv::Scalar(180, 195, 210), 1, cv::LINE_AA);

    const std::vector<std::string> col1 = {
        "state: " + std::string(state),
        "frames: " + std::to_string(slam_stats.frames),
        "keyframes: " + std::to_string(slam_stats.keyframes),
        "loops / BA: " + std::to_string(slam_stats.loops) + " / " +
            std::to_string(slam_stats.ba_runs),
    };
    const std::vector<std::string> col2 = {
        "cloud points: " + std::to_string(cloud_points),
        "available depth: " + std::to_string(available_points),
        "residual: " + std::to_string(stats.mean_residual),
        "inlier: " + std::to_string(stats.inlier_ratio),
    };
    const int stats_x = 305;
    for (size_t k = 0; k < col1.size(); ++k) {
        cv::putText(bar, col1[k], cv::Point(stats_x, 28 + 22 * static_cast<int>(k)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(210, 225, 240),
                    1, cv::LINE_AA);
        cv::putText(bar, col2[k], cv::Point(stats_x + 250, 28 + 22 * static_cast<int>(k)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(210, 225, 240),
                    1, cv::LINE_AA);
    }
    cv::putText(bar,
                "A/D/W/S rotate  Z/X zoom  R reset  C overlay-color  V 3D-color  O overlay  M source  B base  G frustum  P snap  q quit",
                cv::Point(stats_x, 126), cv::FONT_HERSHEY_SIMPLEX, 0.38,
                cv::Scalar(180, 195, 210), 1, cv::LINE_AA);
    bar.copyTo(canvas(cv::Rect(0, panel_h, panel_w * 2, bar_h)));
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

    // 方案 B 可视化状态：左侧逆深度叠加、右侧 3D 重建、底部统计。
    std::vector<CloudPoint> cloud;
    std::vector<CloudPoint> overlay_cloud;
    double view_yaw = 0.65;
    double view_pitch = 0.35;
    double view_zoom = 1.0;
    int cloud_points = 0;
    int color_mode_index = 0;  // overlay: 0=inverse depth, 1=depth, 2=gray
    int scene_color_mode_index = 2;  // 3D reconstruction: default grayscale
    bool overlay_enabled = true;
    bool overlay_use_reference = true;
    bool overlay_base_reference = false;
    bool show_frustums = true;
    bool force_cloud_refresh = true;
    int last_keyframe_count = -1;
    int last_loop_count = -1;
    int last_ba_runs = -1;

    Frame frame = std::move(first_frame);
    const auto start_time = std::chrono::steady_clock::now();
    bool quit = false;
    cv::Mat last_canvas, last_overlay, last_scene;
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
            SemiDenseMapperOptions mapper_options = mapperOptionsFromParams(params);
            if (parser.get<int>("dense") != 0) {
                mapper_options.max_seeds =
                    std::max<std::size_t>(mapper_options.max_seeds, 4000);
                mapper_options.seed_spacing =
                    std::min(mapper_options.seed_spacing, 2);
            }
            system = std::make_unique<SlamSystem>(
                std::move(frontend),
                std::make_unique<SemiDenseMapper>(k, mapper_options),
                std::move(backend));
            cloud.clear();
            overlay_cloud.clear();
            cloud_points = 0;
            force_cloud_refresh = true;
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
                force_cloud_refresh || (i % viz_interval == 0) ||
                slam_stats.keyframes != last_keyframe_count ||
                slam_stats.loops != last_loop_count ||
                slam_stats.ba_runs != last_ba_runs;
            if (refresh_viz) {
                force_cloud_refresh = false;
                last_keyframe_count = slam_stats.keyframes;
                last_loop_count = slam_stats.loops;
                last_ba_runs = slam_stats.ba_runs;
                try {
                    const auto keys = system->map().keyframes();
                    const CloudColorOptions scene_opts =
                        colorOptionsForMode(scene_color_mode_index, params);
                    const CloudColorOptions overlay_opts =
                        colorOptionsForMode(color_mode_index, params);
                    cloud = extractPointCloud(keys, k, 0.25, scene_opts);
                    cloud_points = static_cast<int>(cloud.size());
                    if (overlay_use_reference) {
                        const auto active_ref = system->map().reference();
                        if (active_ref) {
                            overlay_cloud = extractPointCloud(
                                {active_ref}, k, 0.15, overlay_opts);
                        } else {
                            overlay_cloud = extractPointCloud(
                                keys, k, 0.15, overlay_opts);
                        }
                    } else {
                        overlay_cloud = extractPointCloud(
                            keys, k, 0.15, overlay_opts);
                    }
                } catch (const std::exception&) {
                    cloud.clear();
                    overlay_cloud.clear();
                    cloud_points = 0;
                }
            }
            const CloudColorOptions color_opts =
                colorOptionsForMode(color_mode_index, params);
            const int panel_w = 640;
            const int panel_h =
                frame.gray.cols > 0
                    ? std::max(1, frame.gray.rows * panel_w / frame.gray.cols)
                    : 480;
            const auto active_ref = system->map().reference();
            cv::Mat overlay_panel;
            const bool use_ref_base =
                overlay_base_reference && active_ref &&
                !active_ref->pyramid.empty() &&
                !active_ref->pyramid.front().empty();
            if (use_ref_base) {
                Frame reference_frame;
                reference_frame.gray = active_ref->pyramid.front();
                overlay_panel = renderDepthOverlay(
                    reference_frame, overlay_cloud, k, active_ref->T_wc,
                    active_ref->scale, overlay_enabled, panel_w, panel_h);
            } else {
                overlay_panel = renderDepthOverlay(
                    frame, overlay_cloud, k, pose, 1.0, overlay_enabled,
                    panel_w, panel_h);
            }
            const cv::Mat scene_panel = renderScene3D(
                cloud, *system, k, pose, view_yaw, view_pitch, view_zoom,
                show_frustums, panel_w, panel_h);
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start_time)
                    .count();
            const double fps = elapsed > 0.0 ? i / elapsed : 0.0;
            const cv::Mat canvas = renderPlanBCanvas(
                overlay_panel, scene_panel, *system, *tracker, stats, state, i,
                fps, cloud_points, available, color_mode_index, color_opts,
                overlay_use_reference, overlay_base_reference,
                scene_color_mode_index);
            last_canvas = canvas;
            last_overlay = overlay_panel;
            last_scene = scene_panel;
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
            } else if (key == 'z' || key == 'Z') {
                view_zoom = std::min(5.0, view_zoom * 1.1);
            } else if (key == 'x' || key == 'X') {
                view_zoom = std::max(0.3, view_zoom / 1.1);
            } else if (key == 'r' || key == 'R') {
                view_yaw = 0.65;
                view_pitch = 0.35;
                view_zoom = 1.0;
            } else if (key == 'c' || key == 'C') {
                color_mode_index = (color_mode_index + 1) % 3;
                force_cloud_refresh = true;
            } else if (key == 'v' || key == 'V') {
                scene_color_mode_index = (scene_color_mode_index + 1) % 3;
                force_cloud_refresh = true;
            } else if (key == 'o' || key == 'O') {
                overlay_enabled = !overlay_enabled;
            } else if (key == 'm' || key == 'M') {
                overlay_use_reference = !overlay_use_reference;
                force_cloud_refresh = true;
            } else if (key == 'b' || key == 'B') {
                overlay_base_reference = !overlay_base_reference;
            } else if (key == 'g' || key == 'G') {
                show_frustums = !show_frustums;
            } else if (key == 'p' || key == 'P') {
                cv::imwrite((root / ("snapshot_" + std::to_string(i) + ".png")).string(),
                            canvas);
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
    if (!last_overlay.empty()) {
        cv::imwrite((root / "online_overlay.png").string(), last_overlay);
    }
    if (!last_scene.empty()) {
        cv::imwrite((root / "online_reconstruction.png").string(), last_scene);
    }
    const auto final_stats = system ? system->stats() : SlamStats{};
    std::cout << i << " frames, MAP=" << accepted << " LOST=" << lost
              << " loops=" << final_stats.loops
              << " ba=" << final_stats.ba_runs << std::endl;
    return accepted ? 0 : 2;
}
}  // namespace sdslam
