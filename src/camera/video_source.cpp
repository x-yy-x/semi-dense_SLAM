#include "sdslam/camera/video_source.h"

#include <algorithm>
#include <fstream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace sdslam {

bool VideoSource::open(const SourceConfig& config, std::string* error) {
    config_ = config;
    opened_ = false;
    last_error_.clear();
    tum_entries_.clear();
    tum_index_ = 0;
    capture_.release();
    raw_.release();

    bool ok = false;
    if (config.type == "tum") {
        ok = openTum(config, error);
    } else if (config.type == "video" || config.type == "usb" ||
               config.type == "phone") {
        ok = openCapture(config, error);
    } else {
        if (error) {
            *error = "不支持的帧源类型: " + config.type;
        }
    }
    opened_ = ok;
    return ok;
}

bool VideoSource::openTum(const SourceConfig& config, std::string* error) {
    const std::string list_path = config.path + "/rgb.txt";
    std::ifstream stream(list_path);
    if (!stream) {
        if (error) {
            *error = "无法打开 " + list_path;
        }
        return false;
    }

    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream parser(line);
        TumEntry entry;
        if (parser >> entry.timestamp >> entry.filename) {
            tum_entries_.push_back(entry);
        }
    }
    std::sort(tum_entries_.begin(), tum_entries_.end(),
              [](const TumEntry& a, const TumEntry& b) {
                  return a.timestamp < b.timestamp;
              });
    if (tum_entries_.empty()) {
        if (error) {
            *error = "rgb.txt 中没有有效帧记录";
        }
        return false;
    }
    return true;
}

bool VideoSource::openCapture(const SourceConfig& config, std::string* error) {
    if (config.type == "usb") {
        capture_.open(config.usb_index, cv::CAP_DSHOW);
        if (!capture_.isOpened()) {
            capture_.open(config.usb_index);
        }
    } else {
        capture_.open(config.path);
    }
    if (!capture_.isOpened()) {
        if (error) {
            *error = "无法打开视频源: " + config.path;
        }
        return false;
    }
    if (config.max_width > 0) {
        const double width = capture_.get(cv::CAP_PROP_FRAME_WIDTH);
        if (width > 0) {
            const double scale = static_cast<double>(config.max_width) / width;
            capture_.set(cv::CAP_PROP_FRAME_WIDTH, config.max_width);
            capture_.set(cv::CAP_PROP_FRAME_HEIGHT,
                         capture_.get(cv::CAP_PROP_FRAME_HEIGHT) * scale);
        }
    }
    return true;
}

bool VideoSource::read(Frame* frame) {
    if (!frame) {
        return false;
    }
    if (!tum_entries_.empty()) {
        return readTum(frame);
    }
    return readCapture(frame);
}

bool VideoSource::readTum(Frame* frame) {
    if (tum_index_ >= tum_entries_.size()) {
        return false;
    }
    const TumEntry& entry = tum_entries_[tum_index_++];
    const std::string image_path = config_.path + "/" + entry.filename;
    cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        last_error_ = "无法读取图像: " + image_path;
        return false;
    }
    if (config_.max_width > 0 && image.cols != config_.max_width) {
        const double scale = static_cast<double>(config_.max_width) / image.cols;
        cv::resize(image, image, cv::Size(), scale, scale, cv::INTER_AREA);
    }
    frame->timestamp = entry.timestamp;
    frame->gray = image;
    return true;
}

bool VideoSource::readCapture(Frame* frame) {
    if (!capture_.read(raw_) || raw_.empty()) {
        return false;
    }
    cv::Mat gray;
    if (raw_.channels() == 3) {
        cv::cvtColor(raw_, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = raw_;
    }
    if (config_.max_width > 0 && gray.cols != config_.max_width) {
        const double scale = static_cast<double>(config_.max_width) / gray.cols;
        cv::resize(gray, gray, cv::Size(), scale, scale, cv::INTER_AREA);
    }
    const double msec = capture_.get(cv::CAP_PROP_POS_MSEC);
    frame->timestamp = msec > 0.0 ? msec / 1000.0
                                  : static_cast<double>(tum_index_++) / config_.fps;
    frame->gray = gray;
    return true;
}

}  // namespace sdslam
