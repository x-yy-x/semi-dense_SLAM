#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include "sdslam/mapping/pose_sequence.h"
#include "sdslam/mapping/semi_dense_mapper.h"
#include "sdslam/viz/visualization.h"

namespace {
using namespace sdslam;
std::map<std::string, std::string> arguments(int argc, char** argv) {
    const std::set<std::string> allowed{"images", "poses", "camera", "mapping", "output", "max-frames", "max-seeds", "max-dt", "display",
        "cloud-color", "color-min-depth", "color-max-depth"};
    std::map<std::string, std::string> values;
    for (int i = 1; i < argc; ++i) {
        const std::string item(argv[i]); const auto split = item.find('=');
        if (item.rfind("--", 0) != 0 || split == std::string::npos || split == item.size() - 1)
            throw std::invalid_argument("参数格式应为 --key=value");
        const std::string key = item.substr(2, split - 2);
        if (!allowed.count(key) || !values.emplace(key, item.substr(split + 1)).second)
            throw std::invalid_argument("未知或重复参数: " + key);
    }
    for (const auto* key : {"images", "poses", "camera", "output"})
        if (!values.count(key)) throw std::invalid_argument(std::string("缺少 --") + key);
    return values;
}
int integer(const std::string& value, int minimum, int maximum) {
    std::size_t end; const int number = std::stoi(value, &end);
    if (end != value.size() || number < minimum || number > maximum) throw std::invalid_argument("整数参数越界");
    return number;
}
double real(const std::string& value) {
    std::size_t end; const double number = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(number) || number <= 0) throw std::invalid_argument("实数参数非法");
    return number;
}
// CLI 要求明确标定，不使用 core 配置加载器的“缺失时默认内参”回退。
CameraIntrinsics strictCamera(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) throw std::runtime_error("相机标定文件不存在");
    cv::Mat K, D; int width = 0, height = 0;
    fs["camera_matrix"] >> K; fs["distortion_coefficients"] >> D;
    fs["image_width"] >> width; fs["image_height"] >> height;
    if (K.rows != 3 || K.cols != 3 || K.type() != CV_64F || D.total() != 5 || D.type() != CV_64F ||
        width <= 0 || height <= 0 || !cv::checkRange(K) || !cv::checkRange(D) ||
        K.at<double>(0, 0) <= 0 || K.at<double>(1, 1) <= 0 ||
        K.at<double>(0, 1) != 0 || K.at<double>(1, 0) != 0 || K.at<double>(2, 0) != 0 ||
        K.at<double>(2, 1) != 0 || K.at<double>(2, 2) != 1) throw std::invalid_argument("标定尺寸、K 或五参数畸变非法");
    return loadCameraIntrinsics(path, width, height);
}
void saveImage(const std::filesystem::path& path, const cv::Mat& image) {
    if (!cv::imwrite(path.u8string(), image)) throw std::runtime_error("图像保存失败");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
        std::cout << "Known-pose mapping evaluation; NOT monocular pose estimation.\n"
            << "map_from_poses --images=rgb.txt --poses=poses.txt --camera=camera.yaml --output=results/run\n"
            << "[--mapping=config/mapping.yaml] [--max-frames=300] [--max-seeds=2000] [--max-dt=0.02] [--display=0]\n"
            << "[--cloud-color=depth|gray] [--color-min-depth=0.2] [--color-max-depth=20]\n"
            << "Input poses: timestamp tx ty tz qx qy qz qw, camera-to-world, scale=1.\n"
            << "The output directory must be new. GUI: ESC stops, A/D orbit, W/S zoom, R resets.\n";
        return 0;
    }
    try {
        const auto args = arguments(argc, argv);
        auto value = [&](const std::string& key, const std::string& fallback) {
            const auto it = args.find(key); return it == args.end() ? fallback : it->second;
        };
        const int maximum = integer(value("max-frames", "0"), 0, 10000000);
        const bool display = integer(value("display", "0"), 0, 1) != 0;
        const auto sequence = loadPoseSequence(std::filesystem::u8path(args.at("images")),
            std::filesystem::u8path(args.at("poses")), real(value("max-dt", "0.02")));
        const auto raw_camera = strictCamera(args.at("camera"));
        Camera camera(raw_camera);
        CameraIntrinsics k;
        k.width = raw_camera.width; k.height = raw_camera.height;
        k.fx = camera.rectifiedK().at<double>(0, 0); k.fy = camera.rectifiedK().at<double>(1, 1);
        k.cx = camera.rectifiedK().at<double>(0, 2); k.cy = camera.rectifiedK().at<double>(1, 2);
        const std::string mapping_path = value("mapping", "config/mapping.yaml");
        cv::FileStorage mapping_file(mapping_path, cv::FileStorage::READ);
        if (!mapping_file.isOpened()) throw std::runtime_error("建图配置文件不存在");
        for (const auto* name : {"rho_min", "rho_max", "zncc_window", "sigma_pixel", "convergence_sigma",
                                 "keyframe_translation_ratio", "keyframe_rotation_deg"})
            if (mapping_file[name].empty()) throw std::invalid_argument(std::string("建图配置缺少 ") + name);
        const auto params = loadMappingParams(mapping_path);
        auto options = mapperOptionsFromParams(params);
        options.max_seeds = integer(value("max-seeds", "2000"), 1, 1000000);
        CloudColorOptions color;
        const std::string color_mode = value("cloud-color", "depth");
        if (color_mode != "depth" && color_mode != "gray") throw std::invalid_argument("cloud-color 必须为 depth 或 gray");
        color.mode = color_mode == "depth" ? CloudColorMode::kDepth : CloudColorMode::kGray;
        color.min_depth = args.count("color-min-depth") ? real(args.at("color-min-depth")) : 1 / params.rho_max;
        color.max_depth = args.count("color-max-depth") ? real(args.at("color-max-depth")) : 1 / params.rho_min;
        if (color.max_depth <= color.min_depth) throw std::invalid_argument("颜色深度区间必须递增");
        SemiDenseMapper mapper(k, options);
        const auto output = std::filesystem::u8path(args.at("output"));
        // 防止用户误指定已有目录，覆盖历史实验结果。
        if (std::filesystem::exists(output) || !std::filesystem::create_directories(output))
            throw std::runtime_error("输出目录已存在或无法创建，请换一个新目录");
        std::ofstream csv(output / "frames.csv");
        csv << "timestamp,keyframes,seeds,matched,fused,converged,active_fraction,converged_fraction,mapping_ms\n";
        std::vector<KeyframePtr> keyframes;
        int processed = 0; double total_ms = 0, orbit = 0, zoom = 1;
        std::vector<double> mapping_times;
        const auto run_start = std::chrono::steady_clock::now();
        std::cout << "KNOWN-POSE MAPPING EVALUATION (input poses are external; no estimated trajectory)\n";
        for (const auto& item : sequence.frames) {
            if (maximum && processed >= maximum) break;
            const cv::Mat raw = cv::imread(item.image.u8string(), cv::IMREAD_GRAYSCALE);
            if (raw.empty() || raw.size() != cv::Size(raw_camera.width, raw_camera.height))
                throw std::runtime_error("无法读取图像或图像尺寸与标定不符: " + item.image.u8string());
            Frame frame; frame.timestamp = item.timestamp; frame.gray = camera.undistort(raw);
            const auto start = std::chrono::steady_clock::now();
            auto created = processed == 0 ? mapper.initialize(frame, item.camera_to_world)
                                          : mapper.integrate(frame, item.camera_to_world);
            if (created) { created->id = static_cast<int>(keyframes.size()); keyframes.push_back(created); }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            total_ms += ms; ++processed;
            mapping_times.push_back(ms);
            const auto stats = mapper.stats();
            const double area = double(k.width) * k.height;
            const double active = cv::countNonZero(mapper.reference()->depth.valid);
            csv << std::setprecision(17) << item.timestamp << ',' << keyframes.size() << ',' << stats.seeds << ','
                << stats.matched << ',' << stats.fused << ',' << stats.converged << ',' << active / area << ','
                << stats.converged / area << ',' << ms << '\n';
            if (processed % 10 == 0) std::cout << "frames=" << processed << " keyframes=" << keyframes.size()
                << " converged=" << stats.converged << " fused=" << stats.fused << " ms=" << ms << '\n';
            if (display) {
                cv::imshow("Input (external poses)", frame.gray);
                cv::imshow("Depth: gray=unconverged", colorizeDepth(mapper.reference()->depth, 1 / params.rho_max, 1 / params.rho_min));
                const auto cloud = extractPointCloud(keyframes, k, 0.25, color);
                Sim3 view = item.camera_to_world;
                view.rotation = view.rotation * Eigen::AngleAxisd(orbit, Eigen::Vector3d::UnitY()).toRotationMatrix();
                view.translation -= view.rotation.col(2) * (zoom - 1.0) * 2.0;
                cv::imshow("Point cloud (A/D W/S R)", renderPointCloud(cloud, k, view));
                cv::imshow("Keyframe trajectory (external poses)", renderTrajectory(keyframes));
                const int key = cv::waitKey(1);
                if (key == 27) break;
                if (key == 'a') orbit -= 0.05; if (key == 'd') orbit += 0.05;
                if (key == 'w') zoom = std::max(0.2, zoom - 0.1); if (key == 's') zoom += 0.1;
                if (key == 'r') { orbit = 0; zoom = 1; }
            }
        }
        csv.close(); if (!csv) throw std::runtime_error("统计文件写入失败");
        const double processing_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - run_start).count();
        const auto cloud = extractPointCloud(keyframes, k, 0.25, color);
        writePly(output / "map.ply", cloud);
        saveImage(output / "trajectory.png", renderTrajectory(keyframes));
        saveImage(output / "cloud.png", renderPointCloud(cloud, k, sim3FromSE3(keyframes.front()->T_wc, keyframes.front()->scale)));
        for (const auto& keyframe : keyframes) {
            const auto prefix = output / ("keyframe_" + std::to_string(keyframe->id));
            saveImage(prefix.u8string() + "_depth.png", colorizeDepth(keyframe->depth, 1 / params.rho_max, 1 / params.rho_min));
            cv::FileStorage fs(prefix.u8string() + ".yml.gz", cv::FileStorage::WRITE);
            if (!fs.isOpened()) throw std::runtime_error("深度文件写入失败");
            fs << "timestamp" << keyframe->timestamp << "scale" << keyframe->scale << "K" << k.K()
               << "rho" << keyframe->depth.rho << "sigma" << keyframe->depth.sigma << "valid" << keyframe->depth.valid;
            cv::Mat pose(4, 4, CV_64F);
            for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) pose.at<double>(r, c) = keyframe->T_wc.matrix()(r, c);
            fs << "T_wc" << pose;
        }
        // 每条记录保留局部计数和传播来源；不能把传播拷贝或多帧重复匹配算作新候选。
        std::ofstream seeds(output / "seed_records.csv");
        seeds << "record_id,seed_id,parent_record_id,keyframe_index,x,y,search_attempts,successful_matches,fused_observations,rho,sigma,valid\n";
        seeds << std::setprecision(17);
        for (const auto& r : mapper.seedRecords())
            seeds << r.record_id << ',' << r.seed_id << ',' << r.parent_record_id << ',' << r.keyframe_index
                << ',' << r.x << ',' << r.y << ',' << r.search_attempts << ',' << r.successful_matches
                << ',' << r.fused_observations << ',' << r.rho << ',' << r.sigma << ',' << int(r.valid) << '\n';
        seeds.close(); if (!seeds) throw std::runtime_error("种子记录写入失败");
        const auto audit = mapper.seedStatistics();
        std::sort(mapping_times.begin(), mapping_times.end());
        // nearest-rank P95，不采用插值；包括初始化帧。
        const double p95 = mapping_times.at(static_cast<std::size_t>(std::ceil(0.95 * mapping_times.size())) - 1);
        const double run_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - run_start).count();
        std::ofstream report(output / "summary.txt");
        report << std::setprecision(17) << "mode=known_pose_mapping_evaluation\nposes=" << args.at("poses")
            << "\nimages=" << args.at("images") << "\ncamera=" << args.at("camera")
            << "\nmapping=" << mapping_path << "\nmax_seeds=" << options.max_seeds
            << "\nrho_min=" << params.rho_min << "\nrho_max=" << params.rho_max
            << "\nsigma_pixel=" << params.sigma_pixel << "\nconvergence_sigma=" << params.convergence_sigma
            << "\nassociated=" << sequence.frames.size()
            << "\nunmatched=" << sequence.unmatched_images << "\nprocessed=" << processed
            << "\nkeyframes=" << keyframes.size() << "\nconverged_points=" << cloud.size()
            << "\ncloud_color=" << color_mode << "\ncolor_min_depth=" << color.min_depth << "\ncolor_max_depth=" << color.max_depth
            << "\ncandidate_records=" << audit.candidate_records << "\nunique_seeds=" << audit.unique_seeds
            << "\npropagated_records=" << audit.propagated_records << "\nsearched_records=" << audit.searched_records
            << "\nmatched_records=" << audit.matched_records << "\nmatched_unique_seeds=" << audit.matched_unique_seeds
            << "\nsearch_attempts=" << audit.search_attempts << "\nmatch_events=" << audit.match_events
            << "\nrepeat_match_events=" << audit.repeat_match_events << "\nfusion_events=" << audit.fusion_events
            << "\nconverged_records=" << audit.converged_records
            << "\ntotal_mapping_ms=" << total_ms << "\np95_mapping_ms=" << p95
            << "\nmean_mapping_ms=" << total_ms / processed
            << "\nprocessing_wall_ms=" << processing_ms << "\nrun_wall_ms=" << run_ms
            << "\nUnits follow input pose translations; this is not estimated monocular SLAM.\n"
            << "PLY includes overlapping keyframe observations; points are not independent landmarks.\n";
        report.close(); if (!report) throw std::runtime_error("摘要文件写入失败");
        if (display) cv::destroyAllWindows();
        std::cout << "saved " << cloud.size() << " converged points, " << keyframes.size() << " keyframes to " << output.u8string() << '\n';
        return cloud.empty() ? 2 : 0;
    } catch (const std::exception& e) {
        std::cerr << "map_from_poses: " << e.what() << '\n';
        return 1;
    }
}
