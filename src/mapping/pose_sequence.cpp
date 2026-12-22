#include "sdslam/mapping/pose_sequence.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace sdslam {
namespace {
struct Pose { double timestamp; Eigen::Vector3d translation; Eigen::Quaterniond rotation; };
std::string content(const std::string& line) { return line.substr(0, line.find('#')); }
void endOfLine(std::istringstream& stream) {
    std::string extra;
    if (stream >> extra) throw std::invalid_argument("输入行有多余字段");
}
}  // namespace

PoseSequence loadPoseSequence(const std::filesystem::path& image_index,
                              const std::filesystem::path& pose_file, double tolerance) {
    if (!std::isfinite(tolerance) || tolerance <= 0) throw std::invalid_argument("时间关联容差必须为正");
    std::ifstream poses_in(pose_file), images_in(image_index);
    if (!poses_in || !images_in) throw std::runtime_error("无法打开图像索引或位姿文件");
    std::vector<Pose> poses;
    std::string line;
    while (std::getline(poses_in, line)) {
        std::istringstream in(content(line)); in.imbue(std::locale::classic());
        in >> std::ws; if (in.eof()) continue;
        Pose p; double qx, qy, qz, qw;
        if (!(in >> p.timestamp >> p.translation.x() >> p.translation.y() >> p.translation.z() >> qx >> qy >> qz >> qw))
            throw std::invalid_argument("非法 TUM 位姿行");
        endOfLine(in);
        p.rotation = Eigen::Quaterniond(qw, qx, qy, qz);
        if (!std::isfinite(p.timestamp) || !p.translation.allFinite() || !p.rotation.coeffs().allFinite() ||
            std::abs(p.rotation.norm() - 1.0) > 1e-3 ||
            (!poses.empty() && p.timestamp <= poses.back().timestamp)) throw std::invalid_argument("位姿非有限、四元数非单位或时间戳非递增");
        p.rotation.normalize(); poses.push_back(p);
    }
    if (poses.empty()) throw std::invalid_argument("位姿文件为空");
    PoseSequence result;
    double last_time = 0.0;
    while (std::getline(images_in, line)) {
        std::istringstream in(content(line)); in.imbue(std::locale::classic());
        in >> std::ws; if (in.eof()) continue;
        double timestamp; std::string filename;
        if (!(in >> timestamp >> filename)) throw std::invalid_argument("非法图像索引行（路径不能含空格）");
        endOfLine(in);
        if (!std::isfinite(timestamp) || (result.image_count && timestamp <= last_time))
            throw std::invalid_argument("图像时间戳必须有限且严格递增");
        last_time = timestamp; ++result.image_count;
        const auto upper = std::lower_bound(poses.begin(), poses.end(), timestamp,
            [](const Pose& p, double t) { return p.timestamp < t; });
        Sim3 pose;
        if (upper != poses.end() && upper->timestamp == timestamp) {
            pose.rotation = upper->rotation.toRotationMatrix(); pose.translation = upper->translation;
        } else {
            if (upper == poses.begin() || upper == poses.end() || upper->timestamp - timestamp > tolerance ||
                timestamp - (upper - 1)->timestamp > tolerance) { ++result.unmatched_images; continue; }
            const auto& lower = *(upper - 1);
            const double alpha = (timestamp - lower.timestamp) / (upper->timestamp - lower.timestamp);
            pose.translation = (1.0 - alpha) * lower.translation + alpha * upper->translation;
            pose.rotation = lower.rotation.slerp(alpha, upper->rotation).toRotationMatrix();
        }
        result.frames.push_back({timestamp, image_index.parent_path() / std::filesystem::u8path(filename), pose});
    }
    if (result.frames.empty()) throw std::invalid_argument("没有可关联图像，检查时间范围与容差");
    return result;
}
}  // namespace sdslam
