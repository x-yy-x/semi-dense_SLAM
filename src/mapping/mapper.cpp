#include "sdslam/mapping/mapper.h"

#include <opencv2/core.hpp>

namespace sdslam {

DepthMap makeConstantDepth(int width, int height, float rho, float sigma) {
    DepthMap depth;
    depth.width = width;
    depth.height = height;
    depth.rho = cv::Mat(height, width, CV_32F, cv::Scalar(rho));
    depth.sigma = cv::Mat(height, width, CV_32F, cv::Scalar(sigma));
    depth.valid = cv::Mat(height, width, CV_8U, cv::Scalar(1));
    return depth;
}

KeyframePtr Mapper::initialize(const Frame& frame, const SE3& pose) {
    auto keyframe = std::make_shared<Keyframe>();
    keyframe->timestamp = frame.timestamp;
    keyframe->T_wc = pose;
    keyframe->scale = 1.0;
    keyframe->pyramid.push_back(frame.gray.clone());
    keyframe->depth = makeConstantDepth(frame.gray.cols, frame.gray.rows,
                                        1.0f, 0.1f);
    return keyframe;
}

KeyframePtr MockMapper::process(const Frame& frame,
                                const SE3& pose,
                                const Keyframe& reference) {
    (void)reference;  // 占位实现不做深度传播
    ++frame_count_;
    if (every_n_ <= 0 || frame_count_ % every_n_ != 0) {
        return nullptr;
    }
    auto keyframe = std::make_shared<Keyframe>();
    keyframe->timestamp = frame.timestamp;
    keyframe->T_wc = pose;
    keyframe->pyramid.push_back(frame.gray.clone());
    keyframe->depth = makeConstantDepth(frame.gray.cols, frame.gray.rows,
                                        1.0f, 0.1f);
    return keyframe;
}

void MockMapper::update(const Frame& frame, const SE3& pose) {
    (void)frame;
    (void)pose;
}

}  // namespace sdslam
