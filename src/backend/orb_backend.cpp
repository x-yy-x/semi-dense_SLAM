#include "sdslam/backend/orb_backend.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include <opencv2/features2d.hpp>

#include "sdslam/backend/global_ba.h"

namespace sdslam {
namespace {

// 取关键点附近第一个有效深度，与回环检测中的做法保持一致。
double depthAt(const DepthMap& depth, const cv::KeyPoint& keypoint) {
    if (depth.empty()) {
        return 0.0;
    }
    const int center_x = cvRound(keypoint.pt.x);
    const int center_y = cvRound(keypoint.pt.y);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int x = center_x + dx;
            const int y = center_y + dy;
            if (x < 0 || y < 0 || x >= depth.width || y >= depth.height) {
                continue;
            }
            // 只接受已收敛深度；valid=2 是宽先验，不能用于 Sim3/BA。
            if (depth.valid.at<unsigned char>(y, x) != 1) {
                continue;
            }
            const float rho = depth.rho.at<float>(y, x);
            if (std::isfinite(rho) && rho > 1e-6f) {
                return 1.0 / static_cast<double>(rho);
            }
        }
    }
    return 0.0;
}

Eigen::Vector3d backProject(const cv::Point2f& pixel, double depth,
                            const CameraIntrinsics& intrinsics) {
    return Eigen::Vector3d(
        (pixel.x - intrinsics.cx) / intrinsics.fx * depth,
        (pixel.y - intrinsics.cy) / intrinsics.fy * depth, depth);
}

// 把带尺度的关键帧位姿转成 BA 使用的刚体世界->相机位姿。
// p_w = s * R_wc * p_c + t_wc，令 q = p_w / s，则 p_c = R_wc^T * (q - t_wc / s)。
SE3 toBAPose(const Keyframe& keyframe) {
    SE3 pose = SE3::Identity();
    const Eigen::Matrix3d rotation = keyframe.T_wc.rotation();
    const double scale = keyframe.scale > 1e-9 ? keyframe.scale : 1.0;
    pose.linear() = rotation.transpose();
    pose.translation() = -pose.linear() * keyframe.T_wc.translation() / scale;
    return pose;
}

// BA 只优化刚体位姿，尺度沿用位姿图的结果。
void fromBAPose(const SE3& ba_pose, Keyframe* keyframe) {
    const double scale = keyframe->scale > 1e-9 ? keyframe->scale : 1.0;
    keyframe->T_wc.linear() = ba_pose.rotation().transpose();
    keyframe->T_wc.translation() =
        -scale * keyframe->T_wc.linear() * ba_pose.translation();
}

}  // namespace

OrbBackend::OrbBackend(const CameraIntrinsics& intrinsics,
                       const BackendParams& params)
    : intrinsics_(intrinsics), params_(params), detector_(intrinsics, params) {}

Sim3 OrbBackend::sim3Of(const Keyframe& keyframe) {
    return sim3FromSE3(keyframe.T_wc, keyframe.scale);
}

void OrbBackend::applyPose(const Sim3& pose, Keyframe* keyframe) {
    keyframe->T_wc = se3FromSim3(pose);
    keyframe->scale = pose.scale;
}

void OrbBackend::addKeyframe(const KeyframePtr& keyframe) {
    if (!keyframe) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    detector_.extract(*keyframe);

    if (!keyframes_.empty()) {
        const KeyframePtr& previous = keyframes_.back();
        // VO 相对位姿：把上一帧相机系点变换到当前相机系。
        const Sim3 current = sim3Of(*keyframe);
        const Sim3 previous_pose = sim3Of(*previous);
        vo_edges_.push_back(Sim3PoseGraph::Edge{
            previous->id, keyframe->id, current.inverse() * previous_pose,
            1.0});
    }
    keyframes_.push_back(keyframe);
}

std::optional<LoopEdge> OrbBackend::detectLoop(const Keyframe& keyframe) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto loop = detector_.detect(keyframe, keyframes_);
    if (!loop) {
        return std::nullopt;
    }
    const auto duplicate = std::find_if(
        loop_edges_.begin(), loop_edges_.end(), [&](const LoopEdge& edge) {
            return edge.from == loop->from && edge.to == loop->to;
        });
    if (duplicate != loop_edges_.end()) {
        return std::nullopt;
    }
    loop_edges_.push_back(*loop);
    return loop;
}

void OrbBackend::optimize() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (keyframes_.size() < 2) {
        return;
    }

    Sim3PoseGraph graph;
    for (const auto& keyframe : keyframes_) {
        graph.addNode(keyframe->id, sim3Of(*keyframe));
    }
    for (const auto& edge : vo_edges_) {
        graph.addEdge(edge.from, edge.to, edge.measurement, edge.weight);
    }
    for (const auto& loop : loop_edges_) {
        graph.addEdge(loop.from, loop.to, loop.T_from_to, 1.0);
    }

    last_result_ = graph.optimize(params_.max_iterations, params_.huber_delta);
    for (const auto& keyframe : keyframes_) {
        applyPose(graph.pose(keyframe->id), keyframe.get());
    }
}

std::optional<BAStats> OrbBackend::globalBundleAdjustment() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!params_.enable_global_ba || keyframes_.size() < 3) {
        return std::nullopt;
    }

    BAProblem problem;
    problem.poses.reserve(keyframes_.size());
    for (const auto& keyframe : keyframes_) {
        problem.poses.push_back(toBAPose(*keyframe));
    }

    // 每个关键帧贡献一组带深度的 ORB 地标；point_ids[i][k] 为 -1 表示该
    // 关键点没有可用深度或超出单帧上限。
    std::vector<std::vector<int>> point_ids(keyframes_.size());
    for (size_t i = 0; i < keyframes_.size(); ++i) {
        const Keyframe& keyframe = *keyframes_[i];
        point_ids[i].assign(keyframe.orb_kps.size(), -1);
        if (keyframe.orb_kps.empty() || keyframe.depth.empty()) {
            continue;
        }
        int added = 0;
        for (size_t k = 0; k < keyframe.orb_kps.size(); ++k) {
            if (added >= params_.max_ba_points_per_keyframe) {
                break;
            }
            const double depth = depthAt(keyframe.depth, keyframe.orb_kps[k]);
            if (depth <= 0.0) {
                continue;
            }
            const Eigen::Vector3d point_camera =
                backProject(keyframe.orb_kps[k].pt, depth, intrinsics_);
            // 归一化到 BA 使用的无尺度世界坐标。
            const double host_scale =
                keyframe.scale > 1e-9 ? keyframe.scale : 1.0;
            const Eigen::Vector3d point_world =
                keyframe.transformToWorld(point_camera) / host_scale;
            const int point_id = static_cast<int>(problem.points.size());
            problem.points.push_back(point_world);
            problem.observations.push_back(
                BAObservation{static_cast<int>(i), point_id,
                              Eigen::Vector2d(keyframe.orb_kps[k].pt.x,
                                              keyframe.orb_kps[k].pt.y),
                              1.0});
            point_ids[i][k] = point_id;
            ++added;
        }
    }

    // 相邻关键帧之间做描述子匹配，为地标提供第二组以上观测；
    // 同时把回环约束两端的帧也配对，让 BA 真正看到闭环。
    std::map<int, size_t> index_of_id;
    for (size_t i = 0; i < keyframes_.size(); ++i) {
        index_of_id[keyframes_[i]->id] = i;
    }
    std::set<std::pair<size_t, size_t>> match_pairs;
    const size_t neighbor_span = 2;
    for (size_t i = 0; i < keyframes_.size(); ++i) {
        const size_t last =
            std::min(keyframes_.size(), i + 1 + neighbor_span);
        for (size_t j = i + 1; j < last; ++j) {
            match_pairs.emplace(i, j);
        }
    }
    for (const auto& loop : loop_edges_) {
        const auto from = index_of_id.find(loop.from);
        const auto to = index_of_id.find(loop.to);
        if (from == index_of_id.end() || to == index_of_id.end() ||
            from->second == to->second) {
            continue;
        }
        match_pairs.emplace(std::min(from->second, to->second),
                            std::max(from->second, to->second));
    }

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    for (const auto& pair : match_pairs) {
        const size_t i = pair.first;
        const size_t j = pair.second;
        const Keyframe& source = *keyframes_[i];
        const Keyframe& target = *keyframes_[j];
        if (source.orb_desc.empty() || target.orb_desc.empty()) {
            continue;
        }
        std::vector<std::vector<cv::DMatch>> matches;
        matcher.knnMatch(source.orb_desc, target.orb_desc, matches, 2);
        for (const auto& match : matches) {
            if (match.size() < 2) {
                continue;
            }
            if (match[0].distance >= params_.ratio * match[1].distance) {
                continue;
            }
            const int query_index = match[0].queryIdx;
            if (query_index < 0 ||
                query_index >= static_cast<int>(point_ids[i].size())) {
                continue;
            }
            const int point_id = point_ids[i][query_index];
            if (point_id < 0) {
                continue;
            }
            const cv::KeyPoint& keypoint = target.orb_kps[match[0].trainIdx];
            const double source_scale =
                keyframes_[i]->scale > 1e-9 ? keyframes_[i]->scale : 1.0;
            const double target_scale =
                keyframes_[j]->scale > 1e-9 ? keyframes_[j]->scale : 1.0;
            problem.observations.push_back(
                BAObservation{static_cast<int>(j), point_id,
                              Eigen::Vector2d(keypoint.pt.x, keypoint.pt.y),
                              source_scale / target_scale});
        }
    }

    // 丢弃只有一组观测的地标：它们在 BA 中没有约束，单独保留只会让
    // 法方程奇异。
    std::vector<int> observation_counts(problem.points.size(), 0);
    for (const auto& observation : problem.observations) {
        ++observation_counts[observation.point];
    }
    std::vector<int> remap(problem.points.size(), -1);
    std::vector<Eigen::Vector3d> kept_points;
    for (size_t i = 0; i < problem.points.size(); ++i) {
        if (observation_counts[i] >= 2) {
            remap[i] = static_cast<int>(kept_points.size());
            kept_points.push_back(problem.points[i]);
        }
    }
    std::vector<BAObservation> kept_observations;
    kept_observations.reserve(problem.observations.size());
    for (const auto& observation : problem.observations) {
        const int point_id = remap[observation.point];
        if (point_id < 0) {
            continue;
        }
        BAObservation kept = observation;
        kept.point = point_id;
        kept_observations.push_back(kept);
    }
    problem.points = std::move(kept_points);
    problem.observations = std::move(kept_observations);
    if (problem.observations.size() < 12 || problem.points.size() < 6) {
        return std::nullopt;
    }

    const auto graph_poses = problem.poses;
    auto stats = runGlobalBA(&problem, params_, intrinsics_);
    if (!stats) {
        return std::nullopt;
    }

    // BA 只重建 ORB 地标，宿主的半稠密深度不随之改变。用原深度在图优化前后
    // 的像素位移检查两套几何是否相容，拒绝整次异常更新，避免只写回一部分帧。
    constexpr double max_median_shift_px = 2.0;
    stats->applied = std::isfinite(stats->final_cost) &&
                     stats->final_cost <= stats->initial_cost;
    for (size_t i = 0; i < keyframes_.size() && stats->applied; ++i) {
        const auto& depth = keyframes_[i]->depth;
        const SE3 delta = problem.poses[i] * graph_poses[i].inverse();
        if (!delta.matrix().allFinite()) {
            stats->applied = false;
            break;
        }
        std::vector<double> shifts;
        for (int y = 0; y < depth.height; ++y) {
            for (int x = 0; x < depth.width; ++x) {
                if (depth.valid.at<uchar>(y,x) != 1) continue;
                const double rho = depth.rho.at<float>(y,x);
                if (!(rho > 0) || !std::isfinite(rho)) continue;
                const Eigen::Vector3d p = delta * backProject(
                    cv::Point2f(float(x),float(y)), 1.0 / rho, intrinsics_);
                shifts.push_back(p.allFinite() && p.z() > 1e-8
                    ? std::hypot(intrinsics_.fx*p.x()/p.z()+intrinsics_.cx-x,
                                 intrinsics_.fy*p.y()/p.z()+intrinsics_.cy-y)
                    : 1e9);
            }
        }
        if (!shifts.empty()) {
            auto mid = shifts.begin() + shifts.size()/2;
            std::nth_element(shifts.begin(), mid, shifts.end());
            stats->applied = *mid <= max_median_shift_px;
        } else if (!delta.matrix().isApprox(SE3::Identity().matrix(), 1e-8)) {
            stats->applied = false;
        }
    }
    if (!stats->applied) return stats;
    for (size_t i = 0; i < keyframes_.size(); ++i) {
        fromBAPose(problem.poses[i], keyframes_[i].get());
    }
    return stats;
}

std::vector<LoopEdge> OrbBackend::loopEdges() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loop_edges_;
}

Sim3PoseGraph::Result OrbBackend::lastOptimization() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_result_;
}

size_t OrbBackend::keyframeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return keyframes_.size();
}

}  // namespace sdslam
