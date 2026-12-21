#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

#include "sdslam/camera/video_source.h"
#include "sdslam/core/types.h"

namespace sdslam {

// 帧队列：容量为 1 时跟踪慢就丢旧帧，保证实时性；
// 容量为 0 表示不限容量，用于离线数据集，保证每帧都被处理。
class FrameQueue {
public:
    explicit FrameQueue(size_t capacity = 1);

    void push(Frame frame);
    bool pop(Frame* frame);  // 阻塞等待；队列关闭且为空时返回 false
    void close();
    bool empty() const;

private:
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<Frame> queue_;
    size_t capacity_ = 1;
    bool closed_ = false;
};

// 采集线程：把 VideoSource 的帧放到队列，主线程只处理最新帧。
class CaptureWorker {
public:
    CaptureWorker(VideoSource source, std::shared_ptr<FrameQueue> queue);
    ~CaptureWorker();

    CaptureWorker(const CaptureWorker&) = delete;
    CaptureWorker& operator=(const CaptureWorker&) = delete;

    void start();
    void stop();

private:
    VideoSource source_;
    std::shared_ptr<FrameQueue> queue_;
    std::thread thread_;
    std::atomic<bool> running_{false};
};

}  // namespace sdslam
