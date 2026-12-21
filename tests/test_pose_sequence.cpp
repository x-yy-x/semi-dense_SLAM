#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <set>
#include <opencv2/imgcodecs.hpp>
#include "mapping_synthetic_scene.h"
#include "sdslam/mapping/pose_sequence.h"

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (false)

int main(int argc, char** argv) {
    using namespace sdslam;
    if (argc == 3 && std::string(argv[1]) == "--generate") {
        const auto root = std::filesystem::u8path(argv[2]);
        std::filesystem::create_directories(root);
        MappingSyntheticScene scene;
        cv::FileStorage camera((root / "camera.yaml").u8string(), cv::FileStorage::WRITE);
        camera << "image_width" << scene.camera.width << "image_height" << scene.camera.height
               << "camera_matrix" << scene.camera.K() << "distortion_coefficients" << scene.camera.D();
        std::ofstream images(root / "rgb.txt"), poses(root / "poses.txt"), stationary(root / "stationary.txt"), depths(root / "depth.txt");
        CHECK(cv::imwrite((root / "depth.png").u8string(), cv::Mat(160, 240, CV_16U, cv::Scalar(20000))));
        images << std::setprecision(17); poses << std::setprecision(17); stationary << std::setprecision(17);
        depths << std::setprecision(17);
        for (int i = 0; i <= 45; ++i) {
            const std::string name = "image_" + std::to_string(i) + ".png";
            CHECK(cv::imwrite((root / name).u8string(), scene.render(0.04 * i)));
            images << 1.0 + i * 0.03 << ' ' << name << '\n';
            poses << 1.0 + i * 0.03 << ' ' << 0.04 * i << " 0 0 0 0 0 1\n";
            stationary << 1.0 + i * 0.03 << " 0 0 0 0 0 0 1\n";
            depths << 1.0 + i * 0.03 << " depth.png\n";
        }
        std::ofstream mapping(root / "mapping.yaml");
        mapping << "%YAML:1.0\n---\nrho_min: 0.1\nrho_max: 0.5\nzncc_window: 5\nsigma_pixel: 1.0\n"
                << "convergence_sigma: 0.01\nkeyframe_translation_ratio: 0.1\nkeyframe_rotation_deg: 8.0\n";
        return 0;
    }
    if (argc == 3 && (std::string(argv[1]) == "--verify" || std::string(argv[1]) == "--verify-gray")) {
        const bool gray = std::string(argv[1]) == "--verify-gray";
        const auto root = std::filesystem::u8path(argv[2]);
        std::ifstream in(root / "map.ply");
        CHECK(in.good());
        std::string line; std::size_t expected = 0;
        while (std::getline(in, line)) {
            if (line.rfind("element vertex ", 0) == 0) expected = std::stoull(line.substr(15));
            if (line == "end_header") break;
        }
        std::size_t count = 0, accurate = 0;
        double x, y, z; int r, g, b;
        while (in >> x >> y >> z >> r >> g >> b) {
            ++count;
            if (std::abs(z - 4.0) / 4.0 < 0.05) ++accurate;
            CHECK(std::isfinite(x) && std::isfinite(y) && std::isfinite(z));
            CHECK(gray ? (r == g && g == b) : (r != g || g != b));
        }
        CHECK(count == expected && count >= 150 && accurate >= count * 0.95);
        CHECK(!cv::imread((root / "cloud.png").u8string()).empty());
        CHECK(!cv::imread((root / "trajectory.png").u8string()).empty());
        cv::FileStorage depth((root / "keyframe_0.yml.gz").u8string(), cv::FileStorage::READ);
        CHECK(depth.isOpened());
        cv::Mat rho, sigma, valid;
        depth["rho"] >> rho; depth["sigma"] >> sigma; depth["valid"] >> valid;
        CHECK(rho.type() == CV_32F && sigma.type() == CV_32F && valid.type() == CV_8U);
        std::ifstream seeds(root / "seed_records.csv");
        CHECK(seeds.good() && bool(std::getline(seeds, line)));
        std::size_t candidates = 0, correct = 0, propagated = 0, new_seeds = 0, matches = 0;
        std::set<std::size_t> matched_roots;
        while (std::getline(seeds, line)) {
            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream row(line);
            std::size_t id, seed, parent, kf, attempts, matched, fused; int u, v, state;
            double mean, sd;
            CHECK(bool(row >> id >> seed >> parent >> kf >> u >> v >> attempts >> matched >> fused >> mean >> sd >> state));
            ++candidates;
            CHECK(id == candidates && fused <= matched && matched <= attempts);
            if (parent) { ++propagated; CHECK(parent < id); }
            else { ++new_seeds; CHECK(seed == id); }
            if (matched) matched_roots.insert(seed);
            matches += matched;
            if (state == 1 && std::abs(1.0 / mean - 4.0) / 4.0 < 0.05) ++correct;
        }
        CHECK(candidates == 1200 && candidates == new_seeds + propagated);
        CHECK(correct == accurate && correct >= 0.80 * candidates);
        std::cout << "CLI audit: candidates=" << candidates << ", unique=" << new_seeds
            << ", propagated=" << propagated << ", matched_unique=" << matched_roots.size()
            << ", matches=" << matches << ", repeat_matches=" << matches - matched_roots.size()
            << ", correct/all=" << double(correct) / candidates << '\n';
        std::cout << "CLI exported " << count << " converged points, " << accurate << " within 5% plane depth\n";
        return 0;
    }
    const auto root = std::filesystem::temp_directory_path() / "sdslam_pose_sequence_test";
    std::filesystem::create_directories(root);
    {
        std::ofstream images(root / "rgb.txt"), poses(root / "poses.txt");
        images << "# comment\n0 a.png\n0.5 b.png\n1 c.png\n2 d.png\n";
        poses << "0 0 0 0 0 0 0 1\n1 2 0 0 0 0 0.7071067811865475 0.7071067811865475\n";
    }
    const auto sequence = loadPoseSequence(root / "rgb.txt", root / "poses.txt", 0.6);
    CHECK(sequence.image_count == 4 && sequence.unmatched_images == 1 && sequence.frames.size() == 3);
    CHECK((sequence.frames[1].camera_to_world.translation - Eigen::Vector3d(1, 0, 0)).norm() < 1e-12);
    const auto rotated = sequence.frames[1].camera_to_world.rotation * Eigen::Vector3d::UnitX();
    CHECK((rotated - Eigen::Vector3d(std::sqrt(0.5), std::sqrt(0.5), 0)).norm() < 1e-12);
    CHECK(loadPoseSequence(root / "rgb.txt", root / "poses.txt", 0.1).frames.size() == 2);
    { std::ofstream poses(root / "poses.txt"); poses << "0 0 0 0 0 0 0 0\n"; }
    bool threw = false;
    try { loadPoseSequence(root / "rgb.txt", root / "poses.txt"); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    { std::ofstream poses(root / "poses.txt"); poses << "1 0 0 0 0 0 0 1\n0 0 0 0 0 0 0 1\n"; }
    threw = false;
    try { loadPoseSequence(root / "rgb.txt", root / "poses.txt"); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    std::filesystem::remove_all(root);
    std::cout << "test_pose_sequence passed\n";
    return 0;
}
