#include "sdslam/app/slam_system.h"
#include "sdslam/backend/orb_backend.h"
#include "sdslam/camera/video_source.h"
#include "sdslam/core/config.h"
#include "sdslam/frontend/fixed_depth_tracker.h"
#include "sdslam/mapping/semi_dense_mapper.h"
#include "sdslam/viz/visualization.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

namespace sdslam {
namespace fs = std::filesystem;

static void exportSegment(const SlamSystem& system, const CameraIntrinsics& k,
                          const fs::path& dir, std::ostream& trajectory) {
    fs::create_directories(dir);
    system.saveTrajectory((dir/"traj.txt").string());
    trajectory << std::ifstream(dir/"traj.txt").rdbuf();
    const auto keys = system.map().keyframes();
    CloudColorOptions color{CloudColorMode::kDepth,0.3,3.0};
    const auto cloud = extractPointCloud(keys,k,0.25,color);
    writePly(dir/"map.ply",cloud);
    for (const auto& key : keys) {
        const auto file = dir/("keyframe_"+std::to_string(key->id)+".yml.gz");
        cv::FileStorage out(file.string(),cv::FileStorage::WRITE);
        out << "timestamp" << key->timestamp << "gray" << key->pyramid.front()
            << "rho" << key->depth.rho << "valid" << key->depth.valid;
    }
    std::cout << dir << " keys=" << keys.size() << " points=" << cloud.size() << std::endl;
}

// 顺序读帧，处理完当前帧才读下一帧。各段使用独立局部坐标系。
int runOnline(VideoSource& video, const Camera& camera, Frame frame,
              const cv::CommandLineParser& parser,
              const std::string& mapping_config) {
    const auto& K = camera.rectifiedK();
    CameraIntrinsics k = camera.rectifiedIntrinsics();
    k.width = frame.gray.cols; k.height = frame.gray.rows;
    const auto params = loadMappingParams(mapping_config);
    const bool loop_enabled = parser.get<int>("loop") != 0;
    const fs::path root(parser.get<std::string>("output"));
    if (!fs::create_directories(root/"segments")) {
        std::cerr << "请选择新的输出目录，避免混入旧地图。\n";
        return 1;
    }
    const int limit = parser.get<int>("max_frames");
    std::ofstream log(root/"tracking.csv"), trajectory(root/"traj.txt");
    log << "timestamp,state,pixels,mean_abs_error,inlier_ratio,segment,available,correction\n"
        << std::setprecision(17);
    int i=0, lost=0, accepted=0, failures=0, start=0;
    bool expired = false;
    FixedDepthTracker* tracker = nullptr;
    std::unique_ptr<SlamSystem> system;
    auto save = [&] { exportSegment(*system,k,root/"segments"/std::to_string(start)/"map",trajectory); };
    do {
        if (i) frame.gray = camera.undistort(frame.gray);
        if (!system || failures>=2 || expired) {
            if (system) save();
            start=i;
            auto frontend = std::make_unique<FixedDepthTracker>(K,parser.get<std::string>("frontend"),true);
            tracker = frontend.get();
            std::unique_ptr<Backend> backend;
            if (loop_enabled) {
                backend = std::make_unique<OrbBackend>(k,
                    loadBackendParams(parser.get<std::string>("backend_config")));
            } else {
                backend = std::make_unique<MockBackend>();
            }
            system = std::make_unique<SlamSystem>(std::move(frontend),
                std::make_unique<SemiDenseMapper>(k,params),std::move(backend));
        }
        const auto ref = system->map().reference();
        const int available = ref ? cv::countNonZero(ref->depth.valid==1) : 0;
        SE3 pose;
        TrackStats stats;
        const bool ok = system->processFrame(frame,&pose,&stats);
        // 冷启动期间若已转出原视场且仍无深度，重新选择参考帧。
        expired = ok && ref && !available &&
            cv::countNonZero(ref->depth.valid==1)==0 &&
            Eigen::AngleAxisd(ref->T_wc.linear().transpose()*pose.linear()).angle()>0.35;
        failures = ok ? 0 : failures+1;
        lost += !ok;
        accepted += tracker->usedMap();
        const char* state = !ref ? "INIT" : !ok ? "LOST" : tracker->usedMap() ? "MAP" :
                            tracker->usedFlow() ? "FLOW" : "TRACK";
        log << frame.timestamp << ',' << state << ',' << stats.n_pixels << ',';
        if (ref && ok && !tracker->usedFlow()) log << stats.mean_residual;
        log << ',' << stats.inlier_ratio << ',' << start << ',' << available << ','
            << tracker->correction() << '\n';
        if (++i%100==0) std::cout << i << " MAP=" << accepted << " LOST=" << lost << std::endl;
    } while ((limit<=0 || i<limit) && video.read(&frame));
    save();
    const auto final_stats = system ? system->stats() : SlamStats{};
    std::cout << i << " frames, MAP=" << accepted << " LOST=" << lost
              << " loops=" << final_stats.loops
              << " ba=" << final_stats.ba_runs << std::endl;
    return accepted ? 0 : 2;
}
} // namespace sdslam
