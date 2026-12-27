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
#include <thread>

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

CloudColorOptions colorOptionsForMode(int mode) {
    CloudColorOptions options;
    if (mode == 0) {
        options.mode = CloudColorMode::kInverseDepth;
        options.min_inverse_depth = 0.35;
        options.max_inverse_depth = 1.65;
    } else if (mode == 1) {
        options.mode = CloudColorMode::kDepth;
        options.min_depth = 0.45;
        options.max_depth = 2.00;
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
        // 先在 z-buffer 中按最近表面绘制小点，再缩放到面板；普通膨胀会
        // 把前后景颜色拖过遮挡边界，视觉上形成平行重影。
        cv::Mat colored = renderPointCloud(
            cloud, k, sim3FromSE3(pose, view_scale), 1);
        colored = fitPanel(colored, width, height);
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
                      double zoom, double pan_x, double pan_y, bool show_frustums, int width,
                      int height) {
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(29, 22, 16));
    // 单位平面初始化给出局部长度规范，观察相机固定在该规范；建图不能移动观察相机。
    const Eigen::Vector3d low(-0.95, -0.65, -0.25), high(0.95, 0.65, 1.65);
    const Eigen::Vector3d span = high - low;
    const double max_span = 1.9;
    const Eigen::Vector3d center(-0.05, 0.08, 0.76);
    const auto keys = system.map().keyframes();
    std::vector<Eigen::Vector3d> path;
    for (const auto& item : system.trajectory()) path.push_back(item.second.translation());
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
        std::max(max_span * 1.05 / std::max(0.2, zoom), 0.05);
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
    scene_k.cx = width * (0.5 + pan_x);
    scene_k.cy = height * (0.5 + pan_y);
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
    const int grid_count = 10;
    const double grid_y = high.y();
    for (int i = 0; i <= grid_count; ++i) {
        const double fx = low.x() + span.x() * i / grid_count;
        const double fz = low.z() + span.z() * i / grid_count;
        cv::Point a, b;
        if (project(Eigen::Vector3d(fx, grid_y, low.z()), &a) &&
            project(Eigen::Vector3d(fx, grid_y, high.z()), &b)) {
            cv::line(image, a, b, cv::Scalar(55, 43, 31), 1, cv::LINE_AA);
        }
        if (project(Eigen::Vector3d(low.x(), grid_y, fz), &a) &&
            project(Eigen::Vector3d(high.x(), grid_y, fz), &b)) {
            cv::line(image, a, b, cv::Scalar(55, 43, 31), 1, cv::LINE_AA);
        }
    }
    Eigen::Vector3d axes_origin = Eigen::Vector3d::Zero();
    if (!path.empty()) axes_origin = path.front();
    else if (!keys.empty()) axes_origin = keys.front()->T_wc.translation();
    const double axis_len = max_span * 0.07;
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
            // 深度感知 splat 避免形态学膨胀把前景颜色拖到背景。
            cv::Mat cloud_image = renderPointCloud(cloud, scene_k, view_to_world, 1);
            cv::Mat gray, mask;
            cv::cvtColor(cloud_image, gray, cv::COLOR_BGR2GRAY);
            cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY);
            cloud_image.copyTo(image, mask);
        } catch (const std::exception&) {
        }
    }
    if (path.size() > 1) {
        cv::Point previous;
        bool have_previous = false;
        for (const auto& point : path) {
            cv::Point pixel;
            if (!project(point, &pixel)) {
                have_previous = false;
                continue;
            }
            if (have_previous) {
                cv::line(image, previous, pixel, cv::Scalar(191, 237, 67), 2,
                         cv::LINE_AA);
            }
            previous = pixel;
            have_previous = true;
        }
    }
    if (!path.empty()) {
        cv::Point start_px, current_px;
        if (project(path.front(), &start_px)) {
            cv::circle(image, start_px, 4, cv::Scalar(0, 255, 255), -1);
        }
        if (project(path.back(), &current_px)) {
            cv::circle(image, current_px, 4, cv::Scalar(0, 140, 255), -1);
        }
    }

    const auto drawFrustum = [&](const SE3& pose, cv::Scalar color,
                                 int thickness) {
        const double depth = max_span * 0.065;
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
        for (size_t i = 0; i < keys.size(); i += std::max<size_t>(1,(keys.size()+7)/8))
            drawFrustum(keys[i]->T_wc, cv::Scalar(132,115,93), 1);
    }
    drawFrustum(current_pose, cv::Scalar(67,192,255), 2);
    if (cloud.empty()) {
        cv::putText(image, "Waiting for depth convergence", {235,115},
                    cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(200,200,200), 1, cv::LINE_AA);
    }
    return image;
}

// 当前灰度帧与深度投影分开显示，统计只使用本次运行的值。
cv::Mat dashboard(const Frame& frame, const cv::Mat& overlay, const cv::Mat& scene,
                  const SlamStats& stats, const char* state, int index, double fps,
                  size_t points, size_t converged, bool reference, bool base_ref,
                  int color, int scene_color, bool filtered, bool current_only) {
    cv::Mat canvas(720,1280,CV_8UC3,cv::Scalar(20,15,11));
    const cv::Scalar white(245,242,233), muted(176,157,135), mint(191,237,67), gold(67,192,255);
    auto label = [&](int x,int y,const std::string& text,double size,cv::Scalar ink,int weight=1) {
        cv::putText(canvas,text,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,ink,weight,cv::LINE_AA);
    };
    cv::Mat gray;
    cv::cvtColor(frame.gray,gray,cv::COLOR_GRAY2BGR);
    auto place = [&](const cv::Mat& view,int y) {
        const double scale = std::min(368.0/view.cols,276.0/view.rows);
        const int w = cvRound(view.cols*scale), h = cvRound(view.rows*scale);
        fitPanel(view,w,h).copyTo(canvas(cv::Rect(18+(368-w)/2,y+(276-h)/2,w,h)));
    };
    place(gray,96);
    place(overlay,408);
    scene.copyTo(canvas(cv::Rect(402,96,860,588)));
    label(18,38,"SEMI-DENSE",0.82,white,2);
    label(191,38,"SLAM",0.82,mint,2);
    const auto metric = [&](int x,const std::string& title,const std::string& value,cv::Scalar ink) {
        label(x,20,title,0.39,muted);
        label(x,48,value,0.71,ink,2);
    };
    metric(318,"TRACKING",state,std::string(state)=="LOST"?cv::Scalar(60,65,255):mint);
    metric(466,"FRAME",std::to_string(index+1),white);
    metric(583,"AVG FPS",index ? cv::format("%.1f",fps) : "--",white);
    metric(701,"KEYFRAMES",std::to_string(stats.keyframes),white);
    metric(849,"REF DEPTH",std::to_string(converged),white);
    metric(1009,filtered?"FILTERED 3D":"3D POINTS",std::to_string(points),mint);
    metric(1165,"LOOP / BA",cv::format("%d / %d",stats.loops,stats.ba_runs),white);
    cv::line(canvas,{18,60},{1262,60},{55,46,37});
    label(18,85,"01   CAMERA",0.49,white);
    const char* modes[] = {"INV DEPTH","DEPTH","GRAY","WORLD Z"};
    label(18,396,std::string("02   ")+modes[color]+(reference?"   REF":"   MAP")+
          (base_ref?" / KEYFRAME":" / CURRENT"),0.46,white);
    label(402,85,std::string("03   RECONSTRUCTION   /   ")+modes[scene_color]+
          (current_only?"   REF":"   MAP"),0.49,white);
    label(938,85,"CAMERA",0.45,gold);
    label(1036,85,"TRAJECTORY",0.45,mint);
    label(1168,85,"ORIGIN",0.45,white);
    cv::circle(canvas,{1154,80},4,cv::Scalar(0,255,255),-1);
    label(18,708,"WASD rotate  IJKL pan  Z/X zoom  R reset  C/V color  H map/ref  M/B depth/base  F filter  G views  P save  Q exit",0.44,muted);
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
            << "rho" << key->depth.rho << "valid" << key->depth.valid
            << "sigma" << key->depth.sigma << "scale" << key->scale << "K" << k.K();
        cv::Mat pose(4,4,CV_64F);
        for (int r=0;r<4;++r) for (int c=0;c<4;++c) pose.at<double>(r,c)=key->T_wc.matrix()(r,c);
        out << "T_wc" << pose;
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
    const bool record = parser.get<int>("record") != 0;
    if (record) fs::create_directories(root / "frames");
    std::ofstream timing(root / "timing.csv");
    timing << "frame,timestamp,wall_s,track_ms,mapping_ms,search_ms,filter_ms,propagation_ms,backend_ms,render_ms,present_ms,record_ms,kf,converged,shown,fused,loops,ba,loop_rejected\n"
           << std::setprecision(17);
    const int budget = parser.get<int>("seeds");
    if (budget < 0 || budget > 1000000) {
        std::cerr << "种子预算必须在 0 到 1000000 之间。\n";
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

    SemiDenseMapper* mapper = nullptr;
    size_t frozen_keys = 0, frozen_points = 0;
    double pan_x = 0, pan_y = 0;
    bool filtered = true;
    bool current_cloud_only = parser.get<int>("viz_reference") != 0;
    std::vector<CloudPoint> cloud;
    std::vector<CloudPoint> reference_cloud;
    std::vector<CloudPoint> overlay_cloud;
    double view_yaw = -1.13;
    double view_pitch = 0.30;
    double view_zoom = 1.0;
    int cloud_points = 0;
    int color_mode_index = 0;  // overlay: 0=inverse depth, 1=depth, 2=gray
    int scene_color_mode_index = 3;
    bool overlay_enabled = true;
    bool overlay_use_reference = true;
    bool overlay_base_reference = false;
    bool show_frustums = false;
    bool force_cloud_refresh = true;
    int last_keyframe_count = -1;
    int last_loop_count = -1;
    int last_ba_runs = -1;

    Frame frame = std::move(first_frame);
    const bool pace = parser.get<int>("pace") != 0 && source_type == "tum";
    const double first_stamp = frame.timestamp;
    const auto start_time = std::chrono::steady_clock::now();
    bool quit = false;
    cv::Mat last_canvas, last_overlay, last_scene;
    auto seconds = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now()-start_time).count();
    };
    while (!quit && (limit <= 0 || i < limit)) {
        if (i > 0) {
            if (!queue->pop(&frame)) {
                break;
            }
            frame.gray = camera.undistort(frame.gray);
        }
        // 录制 TUM 时可限制读取节奏到数据集时间线，若跟不上就保留实际延迟。
        if (pace && i > 0) {
            const auto offset = std::chrono::duration<double>(frame.timestamp-first_stamp);
            std::this_thread::sleep_until(start_time +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(offset));
        }
        // 连续丢帧才另起局部段，避免手抖/瞬态模糊触发过度分段。
        if (!system || failures >= 5 || expired) {
            if (system) {
                save();
            }
            failures = 0;
            start = i;
            auto frontend = std::make_unique<FixedDepthTracker>(
                K, parser.get<std::string>("frontend"), true,
                parser.get<int>("rotation_fallback") != 0);
            tracker = frontend.get();
            std::unique_ptr<Backend> backend;
            if (loop_enabled) {
                backend = std::make_unique<OrbBackend>(
                    k, loadBackendParams(parser.get<std::string>("backend_config")));
            } else {
                backend = std::make_unique<MockBackend>();
            }
            SemiDenseMapperOptions mapper_options = mapperOptionsFromParams(params);
            mapper_options.balance_tiles = parser.get<int>("balanced") != 0;
            mapper_options.reverse_check = parser.get<int>("reverse") != 0;
            if (parser.get<int>("dense") != 0) {
                mapper_options.max_seeds =
                    std::max<std::size_t>(mapper_options.max_seeds, 4000);
                mapper_options.seed_spacing =
                    std::min(mapper_options.seed_spacing, 2);
            }
            if (budget > 0) mapper_options.max_seeds = static_cast<size_t>(budget);
            auto mapping = std::make_unique<SemiDenseMapper>(k, mapper_options);
            mapper = mapping.get();
            system = std::make_unique<SlamSystem>(
                std::move(frontend),
                std::move(mapping),
                std::move(backend));
            cloud.clear();
            reference_cloud.clear();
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
                                       : stats.rotation_only ? "ROT"
                                       : tracker->usedMap()
                                             ? "MAP"
                                             : tracker->usedFlow() ? "FLOW" : "TRACK";
        log << frame.timestamp << ',' << state << ',' << stats.n_pixels << ',';
        if (ref && ok && !tracker->usedFlow() && !stats.rotation_only) {
            log << stats.mean_residual;
        }
        log << ',' << stats.inlier_ratio << ',' << start << ',' << available << ','
            << tracker->correction() << '\n';

        const auto slam_stats = system->stats();
        const auto& ms = mapper->stats();
        const auto active_ref = system->map().reference();
        const auto converged = ms.converged;
        const bool observed_translation = ok && !stats.rotation_only;
        const double render_start = seconds();
        double rendered = render_start, presented = rendered;
        if (display || record) {
            const bool refresh_viz =
                force_cloud_refresh || (i % viz_interval == 0) ||
                slam_stats.keyframes != last_keyframe_count ||
                slam_stats.loops != last_loop_count ||
                slam_stats.ba_runs != last_ba_runs;
            if (refresh_viz) {
                // 已冻结关键帧只提取一次。切换时先重读旧参考帧的最后一次融合；
                // 回环、BA、切段和换色都会作废所有世界点。
                if (force_cloud_refresh || slam_stats.loops != last_loop_count ||
                    slam_stats.ba_runs != last_ba_runs) {
                    frozen_keys = frozen_points = 0;
                }
                cloud.resize(frozen_points);
                const auto keys = system->map().keyframes();
                auto scene_opts = colorOptionsForMode(scene_color_mode_index);
                scene_opts.require_neighbor = filtered;
                const auto color_scene_points = [&](std::vector<CloudPoint>* batch) {
                    if (scene_color_mode_index != 3) return;
                    // 同一世界 Z 用相同色相；明度来自该点的真实灰度。
                    static const cv::Mat palette = [] {
                        cv::Mat ramp(1,256,CV_8U), lut;
                        for (int j=0; j<256; ++j) ramp.at<uchar>(0,j)=uchar(j);
                        cv::applyColorMap(ramp,lut,cv::COLORMAP_TURBO);
                        return lut;
                    }();
                    for (auto& pt : *batch) {
                        const auto bgr = palette.at<cv::Vec3b>(0,cv::saturate_cast<uchar>(
                            std::clamp(171.0 - 190.0*(pt.world.z()-0.65), 42.0, 190.0)));
                        const double intensity = 0.47 + 0.61*pt.rgb[0]/255.0;
                        pt.rgb = cv::Vec3b(bgr[2],bgr[1],bgr[0]) * intensity;
                    }
                };
                reference_cloud = active_ref
                    ? extractPointCloud({active_ref}, k, 0.25, scene_opts)
                    : std::vector<CloudPoint>{};
                color_scene_points(&reference_cloud);
                for (size_t j = frozen_keys; j < keys.size(); ++j) {
                    auto batch = extractPointCloud({keys[j]}, k, 0.25, scene_opts);
                    color_scene_points(&batch);
                    cloud.insert(cloud.end(),batch.begin(),batch.end());
                    if (j + 1 < keys.size()) {
                        frozen_keys = j+1;
                        frozen_points = cloud.size();
                    }
                }
                cloud_points = static_cast<int>(cloud.size());
                const auto overlay_opts = colorOptionsForMode(color_mode_index);
                overlay_cloud = overlay_use_reference
                    ? extractPointCloud({active_ref}, k, 0.15, overlay_opts)
                    : extractPointCloud(keys, k, 0.15, overlay_opts);
                force_cloud_refresh = false;
                last_keyframe_count = slam_stats.keyframes;
                last_loop_count = slam_stats.loops;
                last_ba_runs = slam_stats.ba_runs;
            }
            const int panel_w = frame.gray.cols, panel_h = frame.gray.rows;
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
                    frame, overlay_cloud, k, pose, active_ref->scale, overlay_enabled,
                    panel_w, panel_h);
            }
            const auto& scene_cloud = current_cloud_only ? reference_cloud : cloud;
            const cv::Mat scene_panel = renderScene3D(
                scene_cloud, *system, k, pose, view_yaw, view_pitch, view_zoom,
                pan_x, pan_y, show_frustums, 860,588);
            const double elapsed = seconds();
            const cv::Mat canvas = dashboard(frame,overlay_panel,scene_panel,
                slam_stats,state,i,elapsed>0 ? (i+1)/elapsed : 0.0,scene_cloud.size(),
                converged,overlay_use_reference,use_ref_base,color_mode_index,
                scene_color_mode_index,filtered,current_cloud_only);
            last_canvas = canvas;
            last_overlay = overlay_panel;
            last_scene = scene_panel;
            rendered = seconds();
            if (display) cv::imshow("semi-dense SLAM online", canvas);
            const int key = display ? cv::waitKey(1) : -1;
            presented = seconds();
            if (record && !cv::imwrite((root / "frames" / cv::format("%06d.jpg",i)).string(),
                                       canvas,{cv::IMWRITE_JPEG_QUALITY,95})) {
                throw std::runtime_error("录制画面写入失败");
            }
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
                view_yaw = -1.13;
                view_pitch = 0.30;
                view_zoom = 1.0;
                pan_x = pan_y = 0;
            } else if (key == 'i' || key == 'I') {
                pan_y -= 0.05;
            } else if (key == 'k' || key == 'K') {
                pan_y += 0.05;
            } else if (key == 'j' || key == 'J') {
                pan_x -= 0.05;
            } else if (key == 'l' || key == 'L') {
                pan_x += 0.05;
            } else if (key == 'f' || key == 'F') {
                filtered = !filtered;
                force_cloud_refresh = true;
            } else if (key == 'h' || key == 'H') {
                current_cloud_only = !current_cloud_only;
                force_cloud_refresh = true;
            } else if (key == 'c' || key == 'C') {
                color_mode_index = (color_mode_index + 1) % 3;
                force_cloud_refresh = true;
            } else if (key == 'v' || key == 'V') {
                scene_color_mode_index = (scene_color_mode_index + 1) % 4;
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

        const auto& t = slam_stats.timing;
        const double end = seconds();
        timing << i << ',' << frame.timestamp << ',' << end << ',' << t.track_ms << ','
               << t.mapping_ms << ',' << (observed_translation ? ms.search_ms : 0) << ','
               << (observed_translation ? ms.filter_ms : 0) << ',' << (observed_translation ? ms.propagation_ms : 0) << ','
               << t.backend_ms << ',' << (rendered-render_start)*1000 << ','
               << (display ? (presented-rendered)*1000 : 0) << ',' << (record ? (end-presented)*1000 : 0) << ','
               << slam_stats.keyframes << ',' << converged << ',' << cloud_points << ','
               << (observed_translation ? ms.fused : 0) << ',' << slam_stats.loops << ','
               << slam_stats.ba_runs << ',' << slam_stats.rejected_loops << '\n';
        ++i;
        if (i % 100 == 0) {
            std::cout << i << " MAP=" << accepted << " LOST=" << lost << std::endl;
        }
    }
    const double processed_s = seconds();
    std::cout << "processing_s=" << processed_s << " avg_fps=" << i/processed_s << std::endl;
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
              << " rejected_loops=" << final_stats.rejected_loops
              << " ba=" << final_stats.ba_runs << std::endl;
    return accepted ? 0 : 2;
}
}  // namespace sdslam
