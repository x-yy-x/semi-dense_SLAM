#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/videoio.hpp>

#include "sdslam/core/types.h"

namespace sdslam {

class MjpegClient;

// 帧源配置。type 取 tum / video / usb / phone：
//   tum   -> path 指向 rgbd_dataset_freiburg1_xyz 目录
//   video -> path 指向本地视频文件
//   usb   -> usb_index 指定摄像头编号
//   phone -> path 为手机推流地址，例如 http://192.168.42.129:8080/video
struct SourceConfig {
    std::string type = "tum";
    std::string path;
    int usb_index = 0;
    double fps = 30.0;
    int max_width = 0;  // >0 时按比例缩放到该宽度
};

// 统一的帧读取接口：TUM 数据集、视频文件、USB 摄像头、手机推流共用。
class VideoSource {
public:
    bool open(const SourceConfig& config, std::string* error);

    // 读取下一帧并填入灰度图与时间戳；结束或失败返回 false。
    bool read(Frame* frame);

    bool isOpen() const { return opened_; }
    bool isDataset() const { return !tum_entries_.empty(); }
    const std::string& lastError() const { return last_error_; }

private:
    struct TumEntry {
        double timestamp = 0.0;
        std::string filename;
    };

    bool openTum(const SourceConfig& config, std::string* error);
    bool openCapture(const SourceConfig& config, std::string* error);
    bool readTum(Frame* frame);
    bool readCapture(Frame* frame);

    SourceConfig config_;
    bool opened_ = false;
    std::string last_error_;
    size_t tum_index_ = 0;
    std::vector<TumEntry> tum_entries_;
    cv::VideoCapture capture_;
    std::shared_ptr<MjpegClient> mjpeg_;
    cv::Mat raw_;
    double last_capture_timestamp_ = -1.0;
};

}  // namespace sdslam
