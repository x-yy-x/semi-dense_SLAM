#include "sdslam/app/frame_queue.h"

#include <utility>

namespace sdslam {

FrameQueue::FrameQueue(size_t capacity) : capacity_(capacity) {}

void FrameQueue::push(Frame frame) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) {
            return;
        }
        while (capacity_ > 0 && queue_.size() >= capacity_) {
            queue_.pop_front();
        }
        queue_.push_back(std::move(frame));
    }
    condition_.notify_one();
}

bool FrameQueue::pop(Frame* frame) {
    if (!frame) {
        return false;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [this] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) {
        return false;
    }
    *frame = std::move(queue_.front());
    queue_.pop_front();
    return true;
}

void FrameQueue::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    condition_.notify_all();
}

bool FrameQueue::empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.empty();
}

CaptureWorker::CaptureWorker(VideoSource source,
                             std::shared_ptr<FrameQueue> queue)
    : source_(std::move(source)), queue_(std::move(queue)) {}

CaptureWorker::~CaptureWorker() { stop(); }

void CaptureWorker::start() {
    if (running_ || !queue_) {
        return;
    }
    running_ = true;
    thread_ = std::thread([this] {
        Frame frame;
        while (running_ && source_.read(&frame)) {
            queue_->push(std::move(frame));
        }
        queue_->close();
        running_ = false;
    });
}

void CaptureWorker::stop() {
    running_ = false;
    if (thread_.joinable()) {
        thread_.join();
    }
}

}  // namespace sdslam
