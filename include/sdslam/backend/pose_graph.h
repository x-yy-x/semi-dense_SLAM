#pragma once

#include <unordered_map>
#include <vector>

#include "sdslam/core/geometry.h"

namespace sdslam {

// Sim(3) 位姿图：节点是关键帧位姿，边是相对 Sim(3) 观测。
// 第 0 个加入的节点固定，用来消除规范自由度。
class Sim3PoseGraph {
public:
    struct Edge {
        int from = -1;
        int to = -1;
        Sim3 measurement;  // 把 from 相机系点变换到 to 相机系
        double weight = 1.0;
    };

    struct Result {
        double initial_cost = 0.0;
        double final_cost = 0.0;
        int iterations = 0;
        bool converged = false;
    };

    void addNode(int id, const Sim3& pose);
    void addEdge(int from, int to, const Sim3& measurement,
                 double weight = 1.0);

    // Huber 核 + Levenberg-Marquardt；数值雅可比，规模在百余节点时足够快。
    Result optimize(int max_iterations = 30, double huber_delta = 1.0);

    Sim3 pose(int id) const;
    bool hasNode(int id) const;
    size_t nodeCount() const { return ids_.size(); }
    size_t edgeCount() const { return edges_.size(); }

private:
    Eigen::Matrix<double, 7, 1> residual(const Sim3& from, const Sim3& to,
                                         const Sim3& measurement) const;
    double totalCost(double huber_delta) const;

    std::vector<int> ids_;
    std::unordered_map<int, size_t> index_;
    std::vector<Sim3> poses_;
    std::vector<Edge> edges_;
};

}  // namespace sdslam
