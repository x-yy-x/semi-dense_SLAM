#include <iostream>
#include <opencv2/imgproc.hpp>
#include "sdslam/frontend/tracker.h"

#define CHECK(c) do { if (!(c)) { std::cerr << "FAIL " #c << '\n'; return 1; } } while(false)

int main() {
    // 已知 Z=2 的纹理平面，用独立的平面单应矩阵生成相机运动后的图像。
    cv::Mat K = cv::Mat::eye(3,3,CV_64F);
    K.at<double>(0,0)=K.at<double>(1,1)=450;
    K.at<double>(0,2)=320;
    K.at<double>(1,2)=240;
    sdslam::DirectTracker tracker(K,"config/frontend.yaml");
    sdslam::Keyframe ref;
    cv::Mat texture(480,640,CV_8U);
    cv::RNG rng(42);
    rng.fill(texture,cv::RNG::UNIFORM,10,230);
    cv::GaussianBlur(texture,texture,{5,5},0.9);
    ref.pyramid.push_back(texture);
    ref.depth.rho = cv::Mat(texture.size(),CV_32F,cv::Scalar(0.5));
    ref.depth.valid = cv::Mat(texture.size(),CV_8U,cv::Scalar(1));
    ref.T_wc.translate(Eigen::Vector3d(1,2,3));
    ref.T_wc.rotate(Eigen::AngleAxisd(0.3,Eigen::Vector3d::UnitY()));
    sdslam::SE3 cr = sdslam::SE3::Identity();
    cr.translate(Eigen::Vector3d(0.048,-0.032,0.02));
    cr.rotate(Eigen::AngleAxisd(0.012,Eigen::Vector3d(1,2,-1).normalized()));
    cv::Mat H(3,3,CV_64F);
    for (int i=0;i<3;++i) for (int j=0;j<3;++j)
        H.at<double>(i,j)=cr.linear()(i,j)+(j==2 ? cr.translation()[i]/2 : 0);
    sdslam::Frame frame;
    cv::warpPerspective(texture,frame.gray,K*H*K.inv(),texture.size(),cv::INTER_LINEAR,cv::BORDER_REFLECT);
    frame.gray.convertTo(frame.gray,CV_8U,1.1,8);
    sdslam::SE3 pose = ref.T_wc;
    sdslam::TrackStats stats;
    const bool ok = tracker.track(frame,ref,ref.T_wc,&pose,&stats);
    const sdslam::SE3 error = (ref.T_wc*cr.inverse()).inverse()*pose;
    const double relative = error.translation().norm()/cr.translation().norm();
    const double degrees = Eigen::AngleAxisd(error.rotation()).angle()*180/CV_PI;
    std::cout << "pixels " << stats.n_pixels << " inliers " << stats.inlier_ratio
              << " residual " << stats.mean_residual << " translation " << relative*100
              << "% rotation " << degrees << " deg\n";
    CHECK(ok && relative<0.01 && degrees<0.5);
    // 连续预测时，微小非正交误差不能随转置求逆不断累积。
    sdslam::SE3 perturbed = pose;
    perturbed.linear() *= 1.000001;
    CHECK(tracker.track(frame,ref,perturbed,&pose,&stats));
    CHECK((pose.linear().transpose()*pose.linear()-Eigen::Matrix3d::Identity()).norm()<1e-12);
    const auto saved = pose;
    ref.depth.valid.setTo(2);
    CHECK(!tracker.track(frame,ref,ref.T_wc,&pose,&stats));
    ref.depth.valid.setTo(1);
    frame.gray.setTo(128);
    CHECK(!tracker.track(frame,ref,ref.T_wc,&pose,&stats));
    CHECK(pose.isApprox(saved));
    return 0;
}
