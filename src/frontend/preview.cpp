#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "sdslam/camera/calibration.h"
#include "sdslam/camera/video_source.h"
#include "sdslam/frontend/preprocessor.h"

namespace {
// 用文件流处理 Windows 中文图片路径；图像始终忽略 EXIF 朝向。
cv::Mat readImage(const std::string& path) {
    std::ifstream stream(std::filesystem::u8path(path), std::ios::binary);
    const std::vector<uchar> bytes((std::istreambuf_iterator<char>(stream)), {});
    return bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_GRAYSCALE | cv::IMREAD_IGNORE_ORIENTATION);
}

void saveImage(const std::filesystem::path& path, const cv::Mat& image) {
    std::vector<uchar> bytes;
    cv::imencode(".png", image, bytes);
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (!stream) throw std::runtime_error("无法保存预览图");
}
}  // namespace

// 独立预处理验证入口，不运行 MockTracker，也不输出具有误导性的占位轨迹。
int runPreview(int argc, char** argv) {
    try {
        cv::CommandLineParser parser(argc, argv,
            "{help h||帮助}{image||单张照片路径，优先于 source}"
            "{source|video|tum/video/usb/phone}{path||视频、数据集或流地址}{usb|0|USB 编号}"
            "{camera|config/camera_phone_photo.yaml|相机参数}"
            "{frontend|config/frontend.yaml|前端参数}{width|640|处理宽度}"
            "{display|1|显示窗口}{max_frames|0|帧数上限}{output|results/frontend|首帧输出目录}");
        if (parser.has("help")) { parser.printMessage(); return 0; }
        const int width = parser.get<int>("width");
        const int max_frames = parser.get<int>("max_frames");
        const bool display = parser.get<int>("display") != 0;
        const std::string image_path = parser.get<std::string>("image");
        if (!parser.check() || width < 16 || max_frames < 0) {
            parser.printErrors(); throw std::runtime_error("命令行参数无效");
        }
        sdslam::VideoSource source;
        sdslam::Frame frame;
        if (!image_path.empty()) {
            frame.gray = readImage(image_path);
            if (frame.gray.empty()) throw std::runtime_error("无法解码图片");
            cv::resize(frame.gray, frame.gray,
                       cv::Size(width, cvRound(frame.gray.rows * static_cast<double>(width) / frame.gray.cols)),
                       0, 0, cv::INTER_AREA);
        } else {
            sdslam::SourceConfig config;
            config.type = parser.get<std::string>("source");
            config.path = parser.get<std::string>("path");
            config.usb_index = parser.get<int>("usb");
            config.max_width = width;
            std::string error;
            if (!source.open(config, &error)) throw std::runtime_error(error);
            if (!source.read(&frame)) throw std::runtime_error("读取首帧失败");
        }
        sdslam::Camera camera(sdslam::loadCalibration(
            parser.get<std::string>("camera"), frame.gray.size()));
        sdslam::Preprocessor preprocessor(sdslam::loadPreprocessConfig(
            parser.get<std::string>("frontend")));
        const auto output = std::filesystem::u8path(parser.get<std::string>("output"));
        std::filesystem::create_directories(output);
        int count = 0;
        do {
            if (frame.gray.size() != cv::Size(camera.intrinsics().width, camera.intrinsics().height))
                throw std::runtime_error("输入尺寸发生变化，请重新初始化相机");
            const cv::Mat raw = frame.gray;
            const cv::Mat rectified = camera.undistort(raw);
            const auto processed = preprocessor.process(rectified, camera.rectifiedK());
            cv::Mat overlay;
            cv::cvtColor(rectified, overlay, cv::COLOR_GRAY2BGR);
            for (const auto& point : processed.pixels[0]) overlay.at<cv::Vec3b>(point) = cv::Vec3b(0, 255, 0);
            std::vector<cv::Mat> panels(3);
            cv::cvtColor(raw, panels[0], cv::COLOR_GRAY2BGR);
            cv::cvtColor(rectified, panels[1], cv::COLOR_GRAY2BGR);
            panels[2] = overlay;
            const std::vector<std::string> labels = {"Original", "Undistorted", "Points: " + std::to_string(processed.pixels[0].size())};
            for (size_t i = 0; i < panels.size(); ++i)
                cv::putText(panels[i], labels[i], cv::Point(8, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 180, 255), 1);
            cv::Mat canvas;
            cv::hconcat(panels, canvas);
            if (count == 0) {
                saveImage(output / "preview.png", canvas);
                cv::FileStorage data((output / "frontend.yaml").u8string(), cv::FileStorage::WRITE);
                if (!data.isOpened()) throw std::runtime_error("无法保存首帧前端数据");
                for (size_t level = 0; level < processed.pyramid.size(); ++level) {
                    const std::string suffix = std::to_string(level);
                    saveImage(output / ("gray_L" + suffix + ".png"), processed.pyramid[level]);
                    data << "K_L" + suffix << processed.intrinsics[level];
                    data << "points_L" + suffix << processed.pixels[level];
                }
            }
            ++count;
            if (display) {
                cv::imshow("frontend preview", canvas);
                const int key = cv::waitKey(image_path.empty() ? 1 : 0);
                if (key == 27 || key == 'q') break;
            }
            if (!image_path.empty() || (max_frames > 0 && count >= max_frames)) break;
        } while (source.read(&frame));
        if (!source.lastError().empty()) throw std::runtime_error(source.lastError());
        std::cout << "预处理完成，帧数: " << count << "，输出: " << output.u8string() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}

#ifdef _WIN32
// Windows 窄字符 argv 会丢失中文路径；在入口统一转为 UTF-8。
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> utf8;
    for (int i = 0; i < argc; ++i) utf8.push_back(std::filesystem::path(argv[i]).u8string());
    std::vector<char*> arguments;
    for (auto& argument : utf8) arguments.push_back(argument.data());
    arguments.push_back(nullptr);
    return runPreview(argc, arguments.data());
}
#else
int main(int argc, char** argv) { return runPreview(argc, argv); }
#endif
