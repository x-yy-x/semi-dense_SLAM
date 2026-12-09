#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

#include <Eigen/Geometry>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "sdslam/camera/video_source.h"
#include "sdslam/core/camera.h"
#include "sdslam/core/map.h"
#include "sdslam/frontend/tracker.h"
#include "sdslam/mapping/mapper.h"

namespace {

// 读取 YAML 中的相机内参与畸变系数；文件缺失或字段不全时按图像尺寸给默认值。
sdslam::CameraIntrinsics loadCameraIntrinsics(const std::string& path,
                                              int width, int height) {
    sdslam::CameraIntrinsics intrinsics;
    intrinsics.width = width;
    intrinsics.height = height;
    intrinsics.fx = 0.8 * width;
    intrinsics.fy = 0.8 * width;
    intrinsics.cx = 0.5 * width;
    intrinsics.cy = 0.5 * height;

    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        std::cout << "未找到相机参数文件，使用默认内参: " << path << "\n";
        return intrinsics;
    }

    cv::Mat K;
    cv::Mat D;
    storage["camera_matrix"] >> K;
    storage["distortion_coefficients"] >> D;
    if (!K.empty() && K.rows == 3 && K.cols == 3) {
        intrinsics.fx = K.at<double>(0, 0);
        intrinsics.fy = K.at<double>(1, 1);
        intrinsics.cx = K.at<double>(0, 2);
        intrinsics.cy = K.at<double>(1, 2);
    }
    if (!D.empty()) {
        const double* distortion = D.ptr<double>(0);
        const int count = static_cast<int>(D.total());
        if (count > 0) intrinsics.k1 = distortion[0];
        if (count > 1) intrinsics.k2 = distortion[1];
        if (count > 2) intrinsics.p1 = distortion[2];
        if (count > 3) intrinsics.p2 = distortion[3];
        if (count > 4) intrinsics.k3 = distortion[4];
    }
    return intrinsics;
}

std::shared_ptr<sdslam::Keyframe> makeInitialKeyframe(const sdslam::Frame& frame) {
    auto keyframe = std::make_shared<sdslam::Keyframe>();
    keyframe->T_wc = sdslam::SE3::Identity();
    keyframe->pyramid.push_back(frame.gray.clone());
    keyframe->depth = sdslam::makeConstantDepth(frame.gray.cols, frame.gray.rows,
                                                1.0f, 0.1f);
    return keyframe;
}

void writePose(std::ofstream& stream, double timestamp, const sdslam::SE3& pose) {
    const Eigen::Quaterniond quaternion(pose.rotation());
    stream << std::fixed << std::setprecision(6) << timestamp << ' '
           << pose.translation().x() << ' ' << pose.translation().y() << ' '
           << pose.translation().z() << ' ' << quaternion.x() << ' '
           << quaternion.y() << ' ' << quaternion.z() << ' ' << quaternion.w()
           << '\n';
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
        "{output o | results | 输出目录 }"
        "{max_frames m | 0 | 最大帧数，0 表示不限 }"
        "{display d | 1 | 是否显示窗口 }"
        "{width w | 640 | 处理宽度，0 表示保持原尺寸 }");

    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }

    sdslam::SourceConfig source;
    source.type = parser.get<std::string>("source");
    source.path = parser.get<std::string>("path");
    source.usb_index = parser.get<int>("usb");
    source.max_width = parser.get<int>("width");

    sdslam::VideoSource video;
    std::string error;
    if (!video.open(source, &error)) {
        std::cerr << "打开帧源失败: " << error << "\n";
        return 1;
    }

    sdslam::Frame frame;
    if (!video.read(&frame)) {
        std::cerr << "读取首帧失败\n";
        return 1;
    }

    const sdslam::CameraIntrinsics intrinsics = loadCameraIntrinsics(
        parser.get<std::string>("camera"), frame.gray.cols, frame.gray.rows);
    sdslam::Camera camera(intrinsics);
    frame.gray = camera.undistort(frame.gray);

    sdslam::Map map;
    map.setReference(makeInitialKeyframe(frame));
    map.addKeyframe(map.reference());

    sdslam::MockTracker tracker;
    sdslam::MockMapper mapper(10);

    const std::string output_dir = parser.get<std::string>("output");
    std::filesystem::create_directories(output_dir);
    std::ofstream trajectory(output_dir + "/traj.txt");
    if (!trajectory) {
        std::cerr << "无法写入轨迹文件\n";
        return 1;
    }

    const bool display = parser.get<int>("display") != 0;
    const int max_frames = parser.get<int>("max_frames");

    sdslam::SE3 last_pose = sdslam::SE3::Identity();
    int frame_count = 0;
    int lost_count = 0;
    const auto start_time = std::chrono::steady_clock::now();

    do {
        auto reference = map.reference();
        if (!reference) {
            break;
        }

        sdslam::SE3 pose = last_pose;
        sdslam::TrackStats stats;
        if (tracker.track(frame, *reference, last_pose, &pose, &stats)) {
            last_pose = pose;
        } else {
            ++lost_count;
        }

        mapper.update(frame, pose);
        if (auto keyframe = mapper.process(frame, pose, *reference)) {
            map.addKeyframe(keyframe);
            map.setReference(keyframe);
        }

        writePose(trajectory, frame.timestamp, pose);
        ++frame_count;

        if (display) {
            cv::Mat canvas;
            cv::cvtColor(frame.gray, canvas, cv::COLOR_GRAY2BGR);
            const double elapsed =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start_time)
                    .count();
            const double fps = elapsed > 0.0 ? frame_count / elapsed : 0.0;
            std::ostringstream hud;
            hud << "frame " << frame_count << "  fps " << std::fixed
                << std::setprecision(1) << fps << "  keyframes " << map.size()
                << "  tracked " << stats.n_pixels;
            cv::putText(canvas, hud.str(), cv::Point(10, 28),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1,
                        cv::LINE_AA);
            cv::imshow("semi-dense SLAM", canvas);
            if (cv::waitKey(1) == 27) {
                break;
            }
        }

        if (max_frames > 0 && frame_count >= max_frames) {
            break;
        }
    } while (video.read(&frame));

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      start_time)
            .count();
    std::cout << "处理帧数: " << frame_count << "\n"
              << "关键帧数: " << map.size() << "\n"
              << "跟踪失败: " << lost_count << "\n"
              << "平均帧率: "
              << (elapsed > 0.0 ? frame_count / elapsed : 0.0) << " FPS\n"
              << "轨迹文件: " << output_dir << "/traj.txt\n";
    return 0;
}
