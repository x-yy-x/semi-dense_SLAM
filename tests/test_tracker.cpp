#include <iostream>
#include <opencv2/imgproc.hpp>
#include "sdslam/frontend/tracker.h"
#include "sdslam/core/geometry.h"
#include "sdslam/frontend/detail/epipolar_residual.h"
#include "sdslam/frontend/fixed_depth_tracker.h"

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
    // 非等焦距、非零残差下，用中心差分验证完整的左扰动雅可比。
    using sdslam::frontend_detail::epipolarResidual;
    sdslam::frontend_detail::RayPair rays;
    rays.reference = {0.2, -0.1, 1};
    rays.current = (cr * (1.8 * rays.reference)).hnormalized().homogeneous();
    Eigen::Matrix<double,6,1> jac, scratch;
    double residual;
    CHECK(epipolarResidual(cr, rays, 450, 470, residual, jac));
    CHECK(std::abs(residual) < 1e-9);
    rays.current.y() += 0.004;
    CHECK(epipolarResidual(cr, rays, 450, 470, residual, jac));
    CHECK(std::abs(residual) > 0.5);
    for (int col = 0; col < 6; ++col) {
        Eigen::Matrix<double,6,1> d = Eigen::Matrix<double,6,1>::Zero();
        d[col] = 1e-7;
        double plus, minus;
        CHECK(epipolarResidual(sdslam::expSE3(d)*cr, rays, 450, 470, plus, scratch));
        CHECK(epipolarResidual(sdslam::expSE3(-d)*cr, rays, 450, 470, minus, scratch));
        CHECK(std::abs((plus-minus)/2e-7 - jac[col]) < 1e-5);
    }
    sdslam::SE3 scaled_cr = cr;
    scaled_cr.translation() *= 1.6;
    double scaled_residual;
    CHECK(epipolarResidual(scaled_cr, rays, 450, 470, scaled_residual, scratch));
    CHECK(std::abs(residual-scaled_residual) < 1e-9);
    scaled_cr.translation().setZero();
    CHECK(!epipolarResidual(scaled_cr, rays, 450, 470, scaled_residual, scratch));
    scaled_cr.translation() = cr.linear() * rays.reference;
    CHECK(!epipolarResidual(scaled_cr, rays, 450, 470, scaled_residual, scratch));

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
    // 未收敛的先验不能参与跟踪；稀疏的真实深度应修正单位平面估计。
    CHECK(!tracker.trackMapped(frame,ref,saved,&pose,&stats));
    for (int y=15;y<470;y+=20) for (int x=15;x<630;x+=20)
        ref.depth.valid.at<uchar>(y,x)=1;
    CHECK(tracker.trackMapped(frame,ref,saved,&pose,&stats));
    CHECK(stats.n_pixels>=40 && stats.n_pixels<=31*23);
    CHECK((pose.translation()-saved.translation()).norm()<0.002);
    // 联合对齐使用真实运动附近的先验。错误的平移方向必须能被图像纠正。
    sdslam::DirectTracker multi(K,"config/frontend_multiview.yaml");
    sdslam::SE3 prior = ref.T_wc * cr.inverse();
    const sdslam::SE3 real_pose = prior;
    prior.translation() += Eigen::Vector3d(0.002, 0.006, -0.002);
    sdslam::SE3 joint;
    CHECK(multi.trackMapped(frame, ref, prior, &joint, &stats));
    CHECK((joint.translation()-real_pose.translation()).norm() <
          (prior.translation()-real_pose.translation()).norm());
    CHECK(Eigen::AngleAxisd(joint.linear().transpose()*real_pose.linear()).angle() < 0.005);
    sdslam::Frame blank = frame;
    blank.gray = cv::Mat(frame.gray.size(), CV_8U, cv::Scalar(128));
    CHECK(!multi.trackMapped(blank, ref, prior, &joint, &stats));

    // 同一对图像，只有第二次允许读取稀疏收敛点。校正应该改善位移。
    sdslam::FixedDepthTracker cold(K,"config/frontend.yaml",true);
    sdslam::FixedDepthTracker feedback(K,"config/frontend.yaml",true);
    sdslam::SE3 initial, corrected;
    ref.depth.rho.setTo(0.5);
    cv::Mat sparse = ref.depth.valid.clone();
    ref.depth.valid.setTo(2);
    // 用短基线，确保地图修正在帧间一致性门限内。
    cv::Mat shift = cv::Mat::eye(3,3,CV_64F);
    shift.at<double>(0,2) = 4;
    cv::warpPerspective(texture,frame.gray,shift,texture.size(),cv::INTER_LINEAR,cv::BORDER_REFLECT);
    CHECK(cold.track(frame,ref,ref.T_wc,&initial,&stats) && !cold.usedMap());
    ref.depth.valid = sparse;
    CHECK(feedback.track(frame,ref,ref.T_wc,&corrected,&stats) && feedback.usedMap());
    const auto truth = ref.T_wc * Eigen::Vector3d(-8.0/450,0,0);
    CHECK(feedback.correction()>0.005);
    CHECK((corrected.translation()-truth).norm() < (initial.translation()-truth).norm());
    // 参考深度为 2，Sim3 尺度 1.5 时，4px 平移对应世界系位移 -12/f。
    sdslam::FixedDepthTracker scaled(K,"config/frontend.yaml",true);
    ref.scale = 1.5;
    CHECK(scaled.track(frame,ref,ref.T_wc,&corrected,&stats) && scaled.usedMap());
    const auto expected = ref.T_wc * Eigen::Vector3d(-12.0/450,0,0);
    CHECK((corrected.translation()-expected).norm() < 0.001);
    ref.scale = 1.0;

    // 重复纹理上偏移一整个周期仍能通过关键帧光度对齐，但相邻帧没有移动。
    // 地图估计应被否决，从上一可信位姿重新对齐，不能把这个假速度传给下一帧。
    sdslam::Keyframe repeated = ref;
    repeated.pyramid = {cv::repeat(texture(cv::Rect(0,0,32,480)), 1, 20)};
    repeated.depth.valid = cv::Mat(texture.size(),CV_8U,cv::Scalar(1));
    sdslam::Frame stationary;
    stationary.gray = repeated.pyramid.front().clone();
    sdslam::SE3 wrong = repeated.T_wc;
    wrong.translate(Eigen::Vector3d(32.0*2/450,0,0));
    CHECK(multi.trackMapped(stationary,repeated,wrong,&pose,&stats));
    CHECK((pose.translation()-repeated.T_wc.translation()).norm() > 0.1);
    sdslam::FixedDepthTracker guarded(K,"config/frontend_multiview.yaml",true);
    CHECK(guarded.track(stationary,repeated,repeated.T_wc,&pose,&stats));
    CHECK(guarded.track(stationary,repeated,wrong,&pose,&stats));
    CHECK(!guarded.usedMap());
    CHECK((pose.translation()-repeated.T_wc.translation()).norm() < 0.001);

    // 真实快速平移有光流支持，不能按绝对步长截断。
    sdslam::FixedDepthTracker moving(K,"config/frontend_multiview.yaml",true);
    shift.at<double>(0,2) = 12;
    cv::warpPerspective(texture,frame.gray,shift,texture.size(),cv::INTER_LINEAR,cv::BORDER_REFLECT);
    sdslam::SE3 moving_prior = ref.T_wc;
    moving_prior.translate(Eigen::Vector3d(-24.0/450,0,0));
    CHECK(moving.track(frame,ref,moving_prior,&pose,&stats) && moving.usedMap());
    CHECK((pose.translation()-moving_prior.translation()).norm() < 0.001);

    // 无地图深度、恒定相机中心，低对比度纹理下仅恢复旋转。
    sdslam::FixedDepthTracker turning(K,"config/frontend.yaml",true);
    ref.depth.valid.setTo(2);
    cv::Mat low_contrast = texture.clone();
    for (int x=20; x<620; x+=60)
        for (int y=25; y<455; y+=55)
            cv::rectangle(low_contrast, {x,y}, {x+10,y+10}, cv::Scalar((x+y)%200+25), -1);
    low_contrast.convertTo(ref.pyramid.front(), CV_8U, 0.25, 100);
    const auto turn = Eigen::AngleAxisd(0.045, Eigen::Vector3d::UnitY()).toRotationMatrix();
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) H.at<double>(i,j)=turn(i,j);
    cv::warpPerspective(ref.pyramid.front(),frame.gray,K*H*K.inv(),texture.size());
    sdslam::SE3 bad_prior = ref.T_wc;
    bad_prior.translation() += Eigen::Vector3d(0.025,0,0);
    CHECK(turning.track(frame, ref, bad_prior, &pose, &stats));
    CHECK(stats.rotation_only);
    CHECK(pose.translation().isApprox(ref.T_wc.translation()));
    CHECK(Eigen::AngleAxisd(pose.linear().transpose()*ref.T_wc.linear()*turn.transpose()).angle() < 0.002);

    ref.pyramid.front() = texture;
    pose=saved;
    ref.depth.valid.setTo(1);
    frame.gray.setTo(128);
    CHECK(!tracker.track(frame,ref,ref.T_wc,&pose,&stats));
    CHECK(pose.isApprox(saved));
    return 0;
}
