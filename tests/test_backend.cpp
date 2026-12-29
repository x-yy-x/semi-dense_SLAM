#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "sdslam/backend/global_ba.h"
#include "sdslam/backend/depth_tracks.h"
#include "sdslam/backend/orb_backend.h"
#include "sdslam/backend/orb_loop_detector.h"
#include "sdslam/backend/pose_graph.h"
#include "sdslam/core/geometry.h"
#include "sdslam/mapping/mapper.h"

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << "FAIL: " #condition " @ line " << __LINE__ << "\n"; \
            return 1;                                                        \
        }                                                                    \
    } while (false)

namespace {

sdslam::Sim3 makePose(double angle, double radius, double scale) {
    sdslam::Sim3 pose;
    pose.rotation = Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitY())
                        .toRotationMatrix();
    pose.translation =
        Eigen::Vector3d(radius * std::cos(angle), 0.0, radius * std::sin(angle));
    pose.scale = scale;
    return pose;
}

double positionRmse(const std::vector<sdslam::Sim3>& estimated,
                    const std::vector<sdslam::Sim3>& ground_truth) {
    double sum = 0.0;
    for (size_t i = 0; i < estimated.size(); ++i) {
        sum += (estimated[i].translation - ground_truth[i].translation)
                   .squaredNorm();
    }
    return std::sqrt(sum / estimated.size());
}

}  // namespace

int main() {
    const int node_count = 40;
    std::vector<sdslam::Sim3> ground_truth;
    for (int i = 0; i < node_count; ++i) {
        ground_truth.push_back(
            makePose(0.12 * i, 6.0, 1.0 + 0.001 * i));
    }

    std::mt19937 generator(42);
    std::normal_distribution<double> normal(0.0, 1.0);
    auto noise = [&]() {
        Eigen::Matrix<double, 7, 1> xi;
        xi << 0.01 * normal(generator), 0.01 * normal(generator),
            0.01 * normal(generator), 0.003 * normal(generator),
            0.003 * normal(generator), 0.003 * normal(generator),
            0.0005 * normal(generator);
        return sdslam::Sim3::exp(xi);
    };

    std::vector<sdslam::Sim3> measurements;
    for (int i = 0; i + 1 < node_count; ++i) {
        measurements.push_back(noise() *
                               (ground_truth[i + 1].inverse() *
                                ground_truth[i]));
    }

    // 从第 0 帧开始积分带噪声的相对位姿，得到带漂移的初值。
    std::vector<sdslam::Sim3> initial;
    initial.push_back(ground_truth.front());
    for (const auto& measurement : measurements) {
        initial.push_back(initial.back() * measurement.inverse());
    }

    sdslam::Sim3PoseGraph graph;
    for (int i = 0; i < node_count; ++i) {
        graph.addNode(i, initial[i]);
    }
    for (int i = 0; i + 1 < node_count; ++i) {
        graph.addEdge(i, i + 1, measurements[i]);
    }
    // 回到起点的闭环边，用真实相对位姿，不加噪声。
    graph.addEdge(node_count - 1, 0,
                  ground_truth[0].inverse() * ground_truth[node_count - 1]);

    const double before = positionRmse(initial, ground_truth);
    const auto result = graph.optimize(40, 1.0);

    std::vector<sdslam::Sim3> optimized;
    for (int i = 0; i < node_count; ++i) {
        optimized.push_back(graph.pose(i));
    }
    const double after = positionRmse(optimized, ground_truth);

    // 闭环误差：最后一帧到第一帧的相对位姿与真值的偏差。
    const auto loopError = [&](const std::vector<sdslam::Sim3>& poses) {
        const sdslam::Sim3 predicted =
            poses.front().inverse() * poses.back();
        const sdslam::Sim3 expected =
            ground_truth.front().inverse() * ground_truth.back();
        return (expected.inverse() * predicted).log().norm();
    };
    const double loop_before = loopError(initial);
    const double loop_after = loopError(optimized);

    std::cout << "pose graph: before=" << before << " after=" << after
              << " loop_before=" << loop_before
              << " loop_after=" << loop_after
              << " iterations=" << result.iterations
              << " initial_cost=" << result.initial_cost
              << " final_cost=" << result.final_cost << "\n";

    CHECK(before > 0.05);
    CHECK(after <= before);
    CHECK(loop_after < 0.2 * loop_before);
    CHECK(result.final_cost < 0.2 * result.initial_cost);

    // ORB 提取：随机纹理上应能检测到足够特征。
    sdslam::CameraIntrinsics intrinsics;
    intrinsics.fx = 500.0;
    intrinsics.fy = 500.0;
    intrinsics.cx = 320.0;
    intrinsics.cy = 240.0;
    intrinsics.width = 640;
    intrinsics.height = 480;

    sdslam::BackendParams params;
    params.min_gap = 0;
    sdslam::OrbLoopDetector detector(intrinsics, params);

    sdslam::Keyframe keyframe;
    keyframe.id = 0;
    cv::Mat texture(480, 640, CV_8UC1);
    cv::randu(texture, 0, 255);
    cv::GaussianBlur(texture, texture, cv::Size(3, 3), 1.0);
    keyframe.pyramid.push_back(texture);
    keyframe.depth.width = 640;
    keyframe.depth.height = 480;
    keyframe.depth.rho = cv::Mat(480, 640, CV_32F, cv::Scalar(1.0f));
    keyframe.depth.sigma = cv::Mat(480, 640, CV_32F, cv::Scalar(0.1f));
    keyframe.depth.valid = cv::Mat(480, 640, CV_8U, cv::Scalar(1));
    detector.extract(keyframe);
    CHECK(keyframe.orb_kps.size() > 50);

    // 对同一平面绕行后再次观测，沿途估计累计漂移了约 5 px。
    // 首帧锁定，闭环对齐应改善，试算不得修改共享地图。
    {
        std::vector<sdslam::KeyframePtr> keys;
        std::vector<sdslam::Sim3PoseGraph::Edge> odometry;
        for (int j=0; j<8; ++j) {
            auto key=std::make_shared<sdslam::Keyframe>(keyframe);
            key->id=j;
            key->T_wc.translation().x()=0.0015*j;
            if (j) {
                sdslam::Sim3 step;
                step.translation.x()=-0.0015;
                odometry.push_back({j-1,j,step,1});
            }
            keys.push_back(key);
        }
        std::vector<sdslam::LoopEdge> edges{{7,0,sdslam::Sim3{},100}};
        sdslam::BackendParams settings;
        settings.max_ba_points_per_keyframe=100;
        settings.paired_planes=true;
        std::vector<sdslam::Sim3> output;
        sdslam::Sim3PoseGraph::Result report;
        const auto joint=sdslam::refineDepthTracks(keys,odometry,edges,intrinsics,
                                                  settings,output,report);
        CHECK(joint && joint->applied && joint->final_cost<joint->initial_cost);
        CHECK(output.front().translation.isZero());
        CHECK(output.back().translation.norm()<keys.back()->T_wc.translation().norm());
        CHECK(std::abs(keys.back()->T_wc.translation().x()-0.0105)<1e-10);
        // 各宿主保存不同的局部单位。两套深度的原始世界 Z 应一致，
        // 且优化只能修正 Sim(3)，不能把任务交给不会写回的稀疏地标。
        auto scaled_keys = keys;
        for (size_t j = 0; j < scaled_keys.size(); ++j) {
            scaled_keys[j] = std::make_shared<sdslam::Keyframe>(*keys[j]);
            auto& depth = scaled_keys[j]->depth;
            depth.rho = cv::Mat(texture.size(), CV_32F, cv::Scalar(1.0 + 0.007 * j));
            depth.sigma = cv::Mat(texture.size(), CV_32F, cv::Scalar(0.005));
        }
        const auto band_error = [&](const std::vector<sdslam::Sim3>& poses) {
            double cost = 0;
            for (size_t j = 0; j < poses.size(); ++j) {
                const auto point = poses[j].transform(
                    Eigen::Vector3d::UnitZ() / (1.0 + 0.007 * j));
                cost += std::abs(point.z() - 1.0);
            }
            return cost;
        };
        settings.paired_planes = false;
        const auto no_depth = sdslam::refineDepthTracks(scaled_keys, odometry, edges,
                                                      intrinsics, settings, output, report);
        CHECK(no_depth && no_depth->applied);
        const double error_without_depth = band_error(output);
        settings.surface_depth_weight = 100.0;
        const auto with_depth = sdslam::refineDepthTracks(scaled_keys, odometry, edges,
                                                        intrinsics, settings, output, report);
        CHECK(with_depth && with_depth->applied);
        CHECK(band_error(output) < 0.85 * error_without_depth);
        CHECK(std::abs(scaled_keys.back()->depth.rho.at<float>(0, 0) - 1.049f) < 1e-6);
        CHECK(scaled_keys.back()->scale == 1);
        settings.surface_depth_weight = 0.0;

        // 中间三帧观察另一面，位姿估计带有偏转。与关闭平面约束时比较，
        // 确认两面法向更接近平行，且依然保留正背面之间的厚度。
        for (int j=2; j<=4; ++j) {
            keys[j]->T_wc.linear()=Eigen::AngleAxisd(std::acos(-1.)+0.10,
                Eigen::Vector3d::UnitY()).toRotationMatrix();
            keys[j]->T_wc.translation().z()=2.15;
        }
        for (size_t j=1; j<keys.size(); ++j)
            odometry[j-1].measurement=sdslam::relativeSim3(
                sdslam::sim3FromSE3(keys[j-1]->T_wc,1),sdslam::sim3FromSE3(keys[j]->T_wc,1));
        settings.paired_planes=false;
        auto plain=sdslam::refineDepthTracks(keys,odometry,edges,intrinsics,settings,output,report);
        CHECK(plain && plain->applied);
        const double original=output[3].rotation(2,2);
        settings.paired_planes=true;
        auto paired=sdslam::refineDepthTracks(keys,odometry,edges,intrinsics,settings,output,report);
        CHECK(paired && paired->applied);
        CHECK(output[3].rotation(2,2)<original-1e-5);
        CHECK(output[3].transform(Eigen::Vector3d::UnitZ()).z()>1.05);

        // 没有双向光流支持时不能仅靠几何先验报告闭环成功。
        keys.back()->pyramid[0]=cv::Mat(texture.size(),CV_8U,cv::Scalar(100));
        CHECK(!sdslam::refineDepthTracks(keys,odometry,edges,intrinsics,settings,output,report));
    }

    // 回环检测：用两组已知相机位姿投影同一批 3D 点，构造描述子与深度图，
    // 检测器应找回闭环并估计出接近真值的 Sim(3)。
    const auto project = [&](const Eigen::Vector3d& point) {
        return Eigen::Vector2d(
            intrinsics.fx * point.x() / point.z() + intrinsics.cx,
            intrinsics.fy * point.y() / point.z() + intrinsics.cy);
    };

    Eigen::Isometry3d candidate_pose = Eigen::Isometry3d::Identity();
    candidate_pose.linear() =
        Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitY()).toRotationMatrix();
    candidate_pose.translation() = Eigen::Vector3d(0.5, 0.1, 0.2);

    auto candidate = std::make_shared<sdslam::Keyframe>();
    candidate->id = 0;
    candidate->T_wc = candidate_pose;
    candidate->depth.width = 640;
    candidate->depth.height = 480;
    candidate->depth.rho = cv::Mat::zeros(480, 640, CV_32F);
    candidate->depth.sigma = cv::Mat::zeros(480, 640, CV_32F);
    candidate->depth.valid = cv::Mat::zeros(480, 640, CV_8U);

    sdslam::Keyframe query;
    query.id = 1;
    query.T_wc = Eigen::Isometry3d::Identity();
    query.depth.width = 640;
    query.depth.height = 480;
    query.depth.rho = cv::Mat::zeros(480, 640, CV_32F);
    query.depth.sigma = cv::Mat::zeros(480, 640, CV_32F);
    query.depth.valid = cv::Mat::zeros(480, 640, CV_8U);

    std::mt19937 point_generator(11);
    std::uniform_real_distribution<double> x_distribution(-1.5, 1.5);
    std::uniform_real_distribution<double> y_distribution(-1.0, 1.0);
    std::uniform_real_distribution<double> z_distribution(3.0, 6.0);
    cv::Mat descriptors;
    int point_count = 0;
    for (int i = 0; i < 200 && point_count < 100; ++i) {
        const Eigen::Vector3d world(x_distribution(point_generator),
                                    y_distribution(point_generator),
                                    z_distribution(point_generator));
        const Eigen::Vector3d query_camera = world;
        const Eigen::Vector3d candidate_camera =
            candidate_pose.inverse() * world;
        if (candidate_camera.z() <= 0.0) {
            continue;
        }
        const Eigen::Vector2d query_pixel = project(query_camera);
        const Eigen::Vector2d candidate_pixel = project(candidate_camera);
        if (query_pixel.x() < 2.0 || query_pixel.x() > 638.0 ||
            query_pixel.y() < 2.0 || query_pixel.y() > 478.0 ||
            candidate_pixel.x() < 2.0 || candidate_pixel.x() > 638.0 ||
            candidate_pixel.y() < 2.0 || candidate_pixel.y() > 478.0) {
            continue;
        }
        if (descriptors.empty()) {
            descriptors = cv::Mat(0, 32, CV_8U);
        }
        cv::Mat descriptor(1, 32, CV_8U);
        cv::randu(descriptor, 0, 255);
        descriptors.push_back(descriptor);

        query.orb_kps.emplace_back(
            cv::Point2f(static_cast<float>(query_pixel.x()),
                        static_cast<float>(query_pixel.y())),
            31.0f);
        candidate->orb_kps.emplace_back(
            cv::Point2f(static_cast<float>(candidate_pixel.x()),
                        static_cast<float>(candidate_pixel.y())),
            31.0f);
        const int query_x = cvRound(query_pixel.x());
        const int query_y = cvRound(query_pixel.y());
        const int candidate_x = cvRound(candidate_pixel.x());
        const int candidate_y = cvRound(candidate_pixel.y());
        query.depth.rho.at<float>(query_y, query_x) =
            1.0f / static_cast<float>(query_camera.z());
        query.depth.valid.at<unsigned char>(query_y, query_x) = 1;
        candidate->depth.rho.at<float>(candidate_y, candidate_x) =
            1.0f / static_cast<float>(candidate_camera.z());
        candidate->depth.valid.at<unsigned char>(candidate_y, candidate_x) = 1;
        ++point_count;
    }
    query.orb_desc = descriptors.clone();
    candidate->orb_desc = descriptors.clone();
    CHECK(point_count >= 60);

    sdslam::BackendParams loop_params;
    loop_params.min_gap = 0;
    sdslam::OrbLoopDetector loop_detector(intrinsics, loop_params);
    std::vector<sdslam::KeyframePtr> history{candidate};
    const auto loop = loop_detector.detect(query, history);
    CHECK(static_cast<bool>(loop));
    CHECK(loop->from == query.id);
    CHECK(loop->to == candidate->id);
    CHECK(std::abs(loop->T_from_to.scale - 1.0) < 0.05);
    const Eigen::Matrix3d expected_rotation =
        candidate_pose.rotation().transpose();
    const Eigen::Vector3d expected_translation =
        -expected_rotation * candidate_pose.translation();
    CHECK((loop->T_from_to.rotation - expected_rotation).norm() < 0.05);
    CHECK((loop->T_from_to.translation - expected_translation).norm() < 0.05);

    // 把同一组数据接入后端，验证回环约束能进入位姿图并触发优化。
    sdslam::OrbBackend loop_backend(intrinsics, loop_params);
    loop_backend.addKeyframe(candidate);
    auto query_keyframe = std::make_shared<sdslam::Keyframe>(query);
    loop_backend.addKeyframe(query_keyframe);
    const auto backend_loop = loop_backend.detectLoop(*query_keyframe);
    CHECK(static_cast<bool>(backend_loop));
    loop_backend.optimize();
    CHECK(loop_backend.loopEdges().size() == 1);
    CHECK(loop_backend.lastOptimization().iterations > 0);

    // Sim(3) 估计：已知变换 + 小噪声，RANSAC 应恢复尺度和平移。
    std::mt19937 sim_generator(7);
    std::uniform_real_distribution<double> coordinate(-1.0, 1.0);
    std::vector<Eigen::Vector3d> source;
    std::vector<Eigen::Vector3d> target;
    sdslam::Sim3 truth;
    truth.rotation =
        Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()).toRotationMatrix();
    truth.translation = Eigen::Vector3d(0.1, -0.2, 0.3);
    truth.scale = 1.1;
    for (int i = 0; i < 80; ++i) {
        const Eigen::Vector3d point(coordinate(sim_generator),
                                    coordinate(sim_generator),
                                    1.0 + 0.5 * coordinate(sim_generator));
        source.push_back(point);
        const Eigen::Vector3d noise(0.002 * normal(sim_generator),
                                    0.002 * normal(sim_generator),
                                    0.002 * normal(sim_generator));
        target.push_back(truth.transform(point) + noise);
    }
    const auto estimated =
        sdslam::OrbLoopDetector::estimateSim3(source, target, 0.02, 60);
    CHECK(static_cast<bool>(estimated));
    CHECK(std::abs(estimated->scale - truth.scale) < 0.02);
    CHECK((estimated->translation - truth.translation).norm() < 0.02);

    // 3D 点即使数量充足，近共线时也不能约束绕直线的旋转。
    source.clear();
    target.clear();
    for (int i = 0; i < 80; ++i) {
        source.emplace_back(i*0.01, 0.0, 2.0);
        target.push_back(truth.transform(source.back()));
    }
    CHECK(!sdslam::OrbLoopDetector::estimateSim3(source, target, 0.02, 20));

    // 回环后端：同一纹理的 4 个关键帧应能完成特征提取、位姿图优化，
    // 并构建全局 BA 问题（未启用 Ceres 时不执行求解）。
    sdslam::BackendParams backend_params;
    backend_params.min_gap = 0;
    backend_params.enable_global_ba = true;
    backend_params.max_ba_points_per_keyframe = 80;
    sdslam::OrbBackend backend(intrinsics, backend_params);
    for (int i = 0; i < 4; ++i) {
        auto keyframe = std::make_shared<sdslam::Keyframe>();
        keyframe->id = i;
        keyframe->T_wc.translation() = Eigen::Vector3d(0.1 * i, 0.0, 0.0);
        keyframe->scale = 1.0;
        keyframe->pyramid.push_back(texture.clone());
        keyframe->depth =
            sdslam::makeConstantDepth(640, 480, 1.0f, 0.1f);
        backend.addKeyframe(keyframe);
        if (i > 0) {
            backend.detectLoop(*keyframe);
        }
    }
    CHECK(backend.keyframeCount() == 4);
    backend.optimize();
    CHECK(backend.lastOptimization().iterations > 0);
    const auto ba_stats = backend.globalBundleAdjustment();
    CHECK(static_cast<bool>(ba_stats));
    CHECK(ba_stats->observations > 0);
    CHECK(ba_stats->final_cost <= ba_stats->initial_cost + 1e-9);
    std::cout << "global BA: points=" << ba_stats->points
              << " observations=" << ba_stats->observations
              << " initial_cost=" << ba_stats->initial_cost
              << " final_cost=" << ba_stats->final_cost << "\n";

    // 直接构造一个可观测的 BA 问题：真值投影 + 位姿/点初值加噪，
    // 优化后重投影代价应明显下降。Ceres 与 Eigen 兜底共用该用例。
    sdslam::BAProblem synthetic;
    const int pose_number = 5;
    const int point_number = 40;
    std::mt19937 ba_generator(123);
    std::uniform_real_distribution<double> ba_coordinate(-1.0, 1.0);
    std::normal_distribution<double> ba_noise(0.0, 1.0);
    for (int i = 0; i < pose_number; ++i) {
        sdslam::SE3 pose = sdslam::SE3::Identity();
        pose.linear() = Eigen::AngleAxisd(0.03 * i, Eigen::Vector3d::UnitY())
                            .toRotationMatrix();
        pose.translation() = Eigen::Vector3d(0.2 * i, 0.0, 0.0);
        synthetic.poses.push_back(pose);
    }
    for (int i = 0; i < point_number; ++i) {
        synthetic.points.push_back(
            Eigen::Vector3d(ba_coordinate(ba_generator),
                            ba_coordinate(ba_generator),
                            3.0 + ba_coordinate(ba_generator)));
    }
    for (int i = 0; i < pose_number; ++i) {
        for (int j = 0; j < point_number; ++j) {
            const Eigen::Vector3d camera_point =
                synthetic.poses[i] * synthetic.points[j];
            if (camera_point.z() <= 0.1) {
                continue;
            }
            const Eigen::Vector2d uv(
                intrinsics.fx * camera_point.x() / camera_point.z() +
                    intrinsics.cx,
                intrinsics.fy * camera_point.y() / camera_point.z() +
                    intrinsics.cy);
            synthetic.observations.push_back(sdslam::BAObservation{
                i, j, uv, 1.0});
        }
    }
    for (int i = 0; i < pose_number; ++i) {
        Eigen::Matrix<double, 6, 1> perturbation;
        perturbation << 0.01 * ba_noise(ba_generator),
            0.01 * ba_noise(ba_generator),
            0.01 * ba_noise(ba_generator),
            0.005 * ba_noise(ba_generator),
            0.005 * ba_noise(ba_generator),
            0.005 * ba_noise(ba_generator);
        synthetic.poses[i] =
            sdslam::expSE3(perturbation) * synthetic.poses[i];
    }
    for (auto& point : synthetic.points) {
        point += Eigen::Vector3d(0.01 * ba_noise(ba_generator),
                                 0.01 * ba_noise(ba_generator),
                                 0.01 * ba_noise(ba_generator));
    }
    sdslam::BackendParams ba_params;
    ba_params.max_iterations = 30;
    ba_params.huber_delta = 1.0;
    // 同一世界场景，各地标按宿主 h 归一化，各相机平移按自身 g 归一化。
    // 观测 h/g * (X/h) 与 t/g 的投影应与原始问题一致。
    auto scaled = synthetic;
    for (int i = 0; i < pose_number; ++i)
        scaled.poses[i].translation() /= (1.0 + 0.2*i);
    for (int j = 0; j < point_number; ++j)
        scaled.points[j] /= (1.0 + 0.3*(j%4));
    for (auto& obs : scaled.observations)
        obs.point_scale = (1.0 + 0.3*(obs.point%4)) / (1.0 + 0.2*obs.keyframe);
    const auto scaled_stats = sdslam::runGlobalBA(&scaled, ba_params, intrinsics);
    const auto synthetic_stats =
        sdslam::runGlobalBA(&synthetic, ba_params, intrinsics);
    CHECK(static_cast<bool>(synthetic_stats));
    CHECK(synthetic_stats->final_cost <
          0.5 * synthetic_stats->initial_cost);
    CHECK(scaled_stats && std::abs(scaled_stats->initial_cost-synthetic_stats->initial_cost) < 1e-6);
    CHECK(scaled_stats->final_cost < 0.5 * scaled_stats->initial_cost);
    CHECK(std::abs(scaled_stats->final_cost-synthetic_stats->final_cost) < 1e-3);
    std::cout << "synthetic BA: initial_cost="
              << synthetic_stats->initial_cost
              << " final_cost=" << synthetic_stats->final_cost << "\n";

    std::cout << "test_backend passed\n";
    return 0;
}
