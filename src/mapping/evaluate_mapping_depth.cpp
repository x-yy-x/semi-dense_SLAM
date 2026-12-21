// 离线评测进程只读取已导出的深度。传感器深度绝不进入 Mapper 或滤波器。
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "evaluate_mapping_depth MAP_DIR DEPTH_INDEX CAMERA_YAML DEPTH_UNITS_PER_METER OUTPUT_CSV\n"
                  << "Offline sensor-depth comparison only. Input poses must use metric translations.\n";
        return 1;
    }
    try {
        namespace fs = std::filesystem;
        std::size_t end;
        const double units = std::stod(argv[4], &end);
        if (end != std::string(argv[4]).size() || !std::isfinite(units) || units <= 0)
            throw std::invalid_argument("非法深度单位");
        cv::FileStorage calibration(argv[3], cv::FileStorage::READ);
        cv::Mat rawK, D;
        int width = 0, height = 0;
        calibration["camera_matrix"] >> rawK; calibration["distortion_coefficients"] >> D;
        calibration["image_width"] >> width; calibration["image_height"] >> height;
        if (width <= 0 || height <= 0 || rawK.size() != cv::Size(3, 3) || rawK.type() != CV_64F ||
            D.total() != 5 || D.type() != CV_64F || !cv::checkRange(rawK) || !cv::checkRange(D))
            throw std::invalid_argument("非法传感器标定");
        const fs::path index = fs::u8path(argv[2]);
        std::ifstream input(index);
        if (!input) throw std::runtime_error("无法打开传感器深度索引");
        struct Entry { double timestamp; fs::path path; };
        std::vector<Entry> entries;
        std::string line;
        while (std::getline(input, line)) {
            line = line.substr(0, line.find('#'));
            std::istringstream in(line); in.imbue(std::locale::classic());
            in >> std::ws; if (in.eof()) continue;
            double timestamp; std::string path, extra;
            if (!(in >> timestamp >> path) || (in >> extra) || !std::isfinite(timestamp) ||
                (!entries.empty() && timestamp <= entries.back().timestamp)) throw std::invalid_argument("非法深度索引");
            entries.push_back({timestamp, index.parent_path() / fs::u8path(path)});
        }
        if (entries.empty()) throw std::invalid_argument("空深度索引");
        const fs::path output = fs::u8path(argv[5]);
        if (fs::exists(output)) throw std::runtime_error("评测输出文件已存在");
        std::ofstream csv(output);
        if (!csv) throw std::runtime_error("无法创建评测输出");
        csv << "keyframe,timestamp,converged,sensor_supported,mean_absolute_relative_error,within_5_percent,within_10_percent\n";
        std::vector<double> errors;
        std::size_t frames = 0, unmatched = 0, total_converged = 0, good5 = 0, good10 = 0;
        double sum = 0;
        for (const auto& file : fs::directory_iterator(fs::u8path(argv[1]))) {
            const auto name = file.path().filename().u8string();
            if (name.rfind("keyframe_", 0) != 0 || name.size() < 7 || name.substr(name.size() - 7) != ".yml.gz") continue;
            cv::FileStorage storage(file.path().u8string(), cv::FileStorage::READ);
            double timestamp = 0, scale = 0; cv::Mat rho, valid, sigma, K;
            storage["timestamp"] >> timestamp; storage["scale"] >> scale; storage["K"] >> K;
            storage["rho"] >> rho; storage["sigma"] >> sigma; storage["valid"] >> valid;
            if (!std::isfinite(timestamp) || !std::isfinite(scale) || scale <= 0 ||
                rho.type() != CV_32F || sigma.type() != CV_32F || valid.type() != CV_8U ||
                rho.size() != cv::Size(width, height) || valid.size() != rho.size() || sigma.size() != rho.size() ||
                K.type() != CV_64F || K.size() != cv::Size(3, 3) || !cv::checkRange(K))
                throw std::invalid_argument("导出的关键帧深度布局非法");
            ++frames;
            // 无时间匹配的关键帧也计入覆盖率分母，不能悄悄从报告消失。
            std::size_t converged = 0;
            for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
                const double r = rho.at<float>(y, x), s = sigma.at<float>(y, x);
                if (valid.at<unsigned char>(y, x) == 1 && std::isfinite(r) && r > 0 &&
                    std::isfinite(s) && s > 0) ++converged;
            }
            total_converged += converged;
            auto closest = std::lower_bound(entries.begin(), entries.end(), timestamp,
                [](const Entry& item, double t) { return item.timestamp < t; });
            if (closest == entries.end()) --closest;
            else if (closest != entries.begin() && timestamp - (closest - 1)->timestamp < closest->timestamp - timestamp) --closest;
            if (std::abs(closest->timestamp - timestamp) > 0.02) {
                ++unmatched;
                csv << std::setprecision(17) << name << ',' << timestamp << ',' << converged << ",0,,0,0\n";
                continue;
            }
            const cv::Mat raw = cv::imread(closest->path.u8string(), cv::IMREAD_UNCHANGED);
            if (raw.type() != CV_16UC1 || raw.size() != rho.size()) throw std::invalid_argument("传感器深度必须为标定尺寸的 uint16 图");
            cv::Mat mx, my, sensor;
            cv::initUndistortRectifyMap(rawK, D, cv::Mat(), K, rho.size(), CV_32FC1, mx, my);
            // 深度不用双线性插值，避免跨前后景混合；无效传感器值 0 不参与指标。
            cv::remap(raw, sensor, mx, my, cv::INTER_NEAREST);
            std::size_t supported = 0, local5 = 0, local10 = 0; double local_sum = 0;
            for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
                const double r = rho.at<float>(y, x), s = sigma.at<float>(y, x);
                if (valid.at<unsigned char>(y, x) != 1 || !std::isfinite(r) || r <= 0 ||
                    !std::isfinite(s) || s <= 0) continue;
                const auto reference = sensor.at<unsigned short>(y, x);
                if (!reference) continue;
                const double truth = reference / units;
                const double error = std::abs(scale / r - truth) / truth;
                errors.push_back(error); local_sum += error; ++supported;
                if (error < 0.05) ++local5;
                if (error < 0.10) ++local10;
            }
            sum += local_sum; good5 += local5; good10 += local10;
            csv << std::setprecision(17) << name << ',' << timestamp << ',' << converged << ',' << supported << ',';
            if (supported) csv << local_sum / supported;
            csv << ',' << local5 << ',' << local10 << '\n';
        }
        csv.close(); if (!csv) throw std::runtime_error("评测 CSV 写入失败");
        if (errors.empty()) { std::cout << "No comparable sensor depths.\n"; return 2; }
        std::sort(errors.begin(), errors.end());
        const double median = errors.size() % 2 ? errors[errors.size() / 2]
            : 0.5 * (errors[errors.size() / 2 - 1] + errors[errors.size() / 2]);
        std::cout << std::setprecision(8) << "frames=" << frames << " unmatched=" << unmatched
            << " converged=" << total_converged << " sensor_supported=" << errors.size()
            << " mean_abs_rel=" << sum / errors.size() << " median_abs_rel=" << median
            << " within_5_percent=" << good5 << " within_10_percent=" << good10 << '\n';
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
