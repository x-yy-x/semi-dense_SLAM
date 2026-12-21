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
#include "sdslam/camera/calibration.h"
#include "sdslam/core/camera.h"
#include "sdslam/core/map.h"
#include "sdslam/frontend/tracker.h"
#include "sdslam/mapping/mapper.h"

namespace {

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

int main(int argc, char** argv) try {
    cv::CommandLineParser parser(
        argc, argv,
        "{help h usage ? | | 显示帮助 }"
        "{source s | tum | 帧源类型: tum/video/usb/phone }"
        "{path p | | TUM 目录、视频文件或推流地址 }"
        "{usb | 0 | USB 摄像头索引 }"
        "{camera c | config/camera_phone.yaml | 相机参数文件 }"
        "{frontend | config/frontend.yaml | 前端参数 }"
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

    const sdslam::CameraIntrinsics intrinsics = sdslam::loadCalibration(
        parser.get<std::string>("camera"), frame.gray.size());
    sdslam::Camera camera(intrinsics);

    sdslam::Map map;
    sdslam::Frame initial = frame;
    initial.gray = camera.undistort(frame.gray);
    map.setReference(makeInitialKeyframe(initial));
    map.addKeyframe(map.reference());

    sdslam::DirectTracker tracker(camera.rectifiedK(), parser.get<std::string>("frontend"));
    std::cout << "当前使用固定深度，轨迹仅用于前端调试，不能解释为真实距离。\n";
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
    sdslam::SE3 velocity = sdslam::SE3::Identity();
    int frame_count = 0;
    int lost_count = 0;
    const auto start_time = std::chrono::steady_clock::now();

    do {
        if (frame.gray.cols != intrinsics.width || frame.gray.rows != intrinsics.height) {
            throw std::runtime_error("输入尺寸发生变化，请重新初始化相机");
        }
        frame.gray = camera.undistort(frame.gray);
        auto reference = map.reference();
        if (!reference) {
            break;
        }

        sdslam::SE3 pose = last_pose;
        sdslam::TrackStats stats;
        // 首帧定义世界坐标系。跟丢后保留最后可靠参考帧，清空速度预测。
        const sdslam::SE3 prior = last_pose * velocity;
        const bool tracked = frame_count == 0 ||
            tracker.track(frame, *reference, prior, &pose, &stats);
        if (tracked) {
            velocity = last_pose.inverse() * pose;
            last_pose = pose;
            mapper.update(frame, pose);
            if (auto keyframe = mapper.process(frame, pose, *reference)) {
                map.addKeyframe(keyframe);
                map.setReference(keyframe);
            }
            writePose(trajectory, frame.timestamp, pose);
        } else {
            velocity.setIdentity();
            ++lost_count;
        }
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
                << (tracked ? "  pixels " : "  LOST ") << stats.n_pixels;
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

catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
