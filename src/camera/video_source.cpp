#include "sdslam/camera/video_source.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace sdslam {

// 手机 IP Webcam 等 MJPEG HTTP 流的轻量客户端。
// 不依赖 OpenCV 的 FFMPEG 后端：按 JPEG SOI/EOI 从 HTTP 响应中提取每一帧。
class MjpegClient {
public:
    ~MjpegClient() { close(); }

    bool open(const std::string& url, std::string* error);
    bool read(cv::Mat* image, std::string* error);
    void close();

private:
#ifdef _WIN32
    SOCKET socket_ = INVALID_SOCKET;
#endif
    std::string buffer_;
};

#ifdef _WIN32
namespace {

bool parseHttpUrl(const std::string& url, std::string* host, std::string* port,
                  std::string* path) {
    const std::string scheme = "http://";
    if (url.compare(0, scheme.size(), scheme) != 0) {
        return false;
    }
    const size_t start = scheme.size();
    const size_t slash = url.find('/', start);
    const std::string host_port =
        slash == std::string::npos ? url.substr(start) : url.substr(start, slash - start);
    *path = slash == std::string::npos ? "/" : url.substr(slash);
    const size_t colon = host_port.rfind(':');
    if (colon == std::string::npos) {
        *host = host_port;
        *port = "80";
    } else {
        *host = host_port.substr(0, colon);
        *port = host_port.substr(colon + 1);
    }
    return !host->empty() && !port->empty();
}

bool findJpegFrame(const std::string& buffer, size_t* start, size_t* end) {
    for (size_t i = 0; i + 1 < buffer.size(); ++i) {
        if (static_cast<unsigned char>(buffer[i]) == 0xFF &&
            static_cast<unsigned char>(buffer[i + 1]) == 0xD8) {
            for (size_t j = i + 2; j + 1 < buffer.size(); ++j) {
                if (static_cast<unsigned char>(buffer[j]) == 0xFF &&
                    static_cast<unsigned char>(buffer[j + 1]) == 0xD9) {
                    *start = i;
                    *end = j + 1;
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}

}  // namespace

bool MjpegClient::open(const std::string& url, std::string* error) {
    close();
    buffer_.clear();
    std::string host, port, path;
    if (!parseHttpUrl(url, &host, &port, &path)) {
        if (error) {
            *error = "仅支持 http:// 形式的 MJPEG 推流地址: " + url;
        }
        return false;
    }
    WSADATA wsa_data;
    if (WSAStartup(MAKEWORD(2, 2), &wsa_data) != 0) {
        if (error) {
            *error = "WSAStartup 失败";
        }
        return false;
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* result = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &result) != 0) {
        WSACleanup();
        if (error) {
            *error = "无法解析主机: " + host;
        }
        return false;
    }
    for (addrinfo* item = result; item != nullptr; item = item->ai_next) {
        SOCKET candidate = socket(item->ai_family, item->ai_socktype, item->ai_protocol);
        if (candidate == INVALID_SOCKET) {
            continue;
        }
        DWORD timeout = 3000;
        setsockopt(candidate, SOL_SOCKET, SO_RCVTIMEO,
                   reinterpret_cast<const char*>(&timeout), sizeof(timeout));
        if (connect(candidate, item->ai_addr, static_cast<int>(item->ai_addrlen)) == 0) {
            socket_ = candidate;
            break;
        }
        closesocket(candidate);
    }
    freeaddrinfo(result);
    if (socket_ == INVALID_SOCKET) {
        WSACleanup();
        if (error) {
            *error = "无法连接手机推流: " + url;
        }
        return false;
    }
    const std::string request = "GET " + path + " HTTP/1.1\r\nHost: " + host +
                                "\r\nConnection: close\r\nAccept: */*\r\n\r\n";
    if (send(socket_, request.data(), static_cast<int>(request.size()), 0) <= 0) {
        close();
        if (error) {
            *error = "发送 HTTP 请求失败";
        }
        return false;
    }
    return true;
}

bool MjpegClient::read(cv::Mat* image, std::string* error) {
    if (!image) {
        return false;
    }
    // 单帧超过 4MB 仍未找到 JPEG 边界时丢弃旧数据，避免缓冲无限增长。
    const size_t max_buffer = 4 * 1024 * 1024;
    while (true) {
        size_t start = 0, end = 0;
        if (findJpegFrame(buffer_, &start, &end)) {
            const cv::Mat bytes(1, static_cast<int>(end + 1 - start), CV_8UC1,
                                const_cast<char*>(buffer_.data() + start));
            cv::Mat decoded = cv::imdecode(bytes, cv::IMREAD_COLOR);
            buffer_.erase(0, end + 1);
            if (!decoded.empty()) {
                *image = decoded;
                return true;
            }
            continue;
        }
        if (buffer_.size() > max_buffer) {
            buffer_.erase(0, buffer_.size() - max_buffer / 2);
        }
        char chunk[16384];
        const int received = recv(socket_, chunk, sizeof(chunk), 0);
        if (received <= 0) {
            if (error) {
                *error = "手机推流连接已断开或超时";
            }
            return false;
        }
        buffer_.append(chunk, received);
    }
}

void MjpegClient::close() {
    if (socket_ != INVALID_SOCKET) {
        closesocket(socket_);
        socket_ = INVALID_SOCKET;
        WSACleanup();
    }
}
#else
bool MjpegClient::open(const std::string&, std::string* error) {
    if (error) *error = "当前平台请使用带 FFMPEG 的 OpenCV 打开手机推流";
    return false;
}
bool MjpegClient::read(cv::Mat*, std::string* error) {
    if (error) *error = "MJPEG 客户端不可用";
    return false;
}
void MjpegClient::close() {}
#endif

bool VideoSource::open(const SourceConfig& config, std::string* error) {
    config_ = config;
    opened_ = false;
    last_error_.clear();
    tum_entries_.clear();
    tum_index_ = 0;
    capture_.release();
    mjpeg_.reset();
    raw_.release();
    last_capture_timestamp_ = -1.0;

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
    if (config.type == "phone" && config.path.rfind("http://", 0) == 0) {
        // IP Webcam 使用 HTTP MJPEG；优先走内置客户端，避免没有 FFMPEG 的 OpenCV 卡住。
        std::string mjpeg_error;
        auto client = std::make_shared<MjpegClient>();
        if (client->open(config.path, &mjpeg_error)) {
            mjpeg_ = std::move(client);
            return true;
        }
        if (error && !mjpeg_error.empty()) {
            *error = mjpeg_error;
            return false;
        }
    }
    if (config.type == "usb") {
        // 优先使用系统默认后端（Windows 上通常是 MSMF），虚拟摄像头可能不支持 DSHOW。
        capture_.open(config.usb_index);
        if (!capture_.isOpened()) {
            capture_.open(config.usb_index, cv::CAP_DSHOW);
        }
    } else {
        capture_.open(config.path);
        if (!capture_.isOpened() && config.type == "phone") {
            // 本地 OpenCV 没带 FFMPEG 时，用内置 MJPEG HTTP 客户端读取手机流。
            std::string mjpeg_error;
            auto client = std::make_shared<MjpegClient>();
            if (client->open(config.path, &mjpeg_error)) {
                mjpeg_ = std::move(client);
                return true;
            }
            if (error && !mjpeg_error.empty()) {
                *error = mjpeg_error;
                return false;
            }
        }
    }
    if (!capture_.isOpened()) {
        if (error) {
            *error = "无法打开视频源: " + config.path;
        }
        return false;
    }
    // 保留传感器/文件原始朝向与视场，统一在读帧后软件缩放。
    capture_.set(cv::CAP_PROP_ORIENTATION_AUTO, 0);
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
    cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE | cv::IMREAD_IGNORE_ORIENTATION);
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
    if (mjpeg_) {
        if (!mjpeg_->read(&raw_, &last_error_) || raw_.empty()) {
            return false;
        }
    } else if (!capture_.read(raw_) || raw_.empty()) {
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
    const double msec = mjpeg_ ? 0.0 : capture_.get(cv::CAP_PROP_POS_MSEC);
    double timestamp = msec > 0.0 ? msec / 1000.0
                                  : static_cast<double>(tum_index_++) / config_.fps;
    // 摄像头卡顿/重复帧可能给出重复或回退时间戳；保证严格递增，避免建图器拒收或崩溃。
    if (timestamp <= last_capture_timestamp_) {
        const double fps = config_.fps > 1.0 ? config_.fps : 1.0;
        timestamp = last_capture_timestamp_ + 1.0 / fps;
    }
    last_capture_timestamp_ = timestamp;
    frame->timestamp = timestamp;
    frame->gray = gray;
    return true;
}

}  // namespace sdslam
