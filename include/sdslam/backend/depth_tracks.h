#pragma once
#include "sdslam/backend/backend.h"
#include "sdslam/backend/pose_graph.h"
#include "sdslam/core/config.h"

namespace sdslam {
// 以宿主像素和对数深度参数化地标。只返回试算结果，不直接改动正在使用的地图。
std::optional<BAStats> refineDepthTracks(
    const std::vector<KeyframePtr>& keys, const std::vector<Sim3PoseGraph::Edge>& odometry,
    const std::vector<LoopEdge>& loops, const CameraIntrinsics& k, const BackendParams& params,
    std::vector<Sim3>& solution, Sim3PoseGraph::Result& report);
}  // namespace sdslam
