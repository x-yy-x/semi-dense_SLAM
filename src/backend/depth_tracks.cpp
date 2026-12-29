#include "sdslam/backend/depth_tracks.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <opencv2/video/tracking.hpp>

namespace sdslam {
namespace {
using V7 = Eigen::Matrix<double,7,1>;
using M7 = Eigen::Matrix<double,7,7>;
using Vec3 = Eigen::Vector3d;
struct Observation {
    int camera;
    Eigen::Vector2d pixel;
    bool loop;
    bool prior=false;
    double target_depth=0;
};
struct Landmark {
    int host;
    Vec3 local;
    std::vector<Observation> views;
    double log_depth = 0;
    double h = 0, gradient = 0;
    std::vector<std::pair<int,V7>> cross;
};

Eigen::Vector2d project(const CameraIntrinsics& k, const Vec3& p) {
    return {k.fx*p.x()/p.z()+k.cx, k.fy*p.y()/p.z()+k.cy};
}

// 只在光流落点附近有至少两个低不确定度的样本，且未跨越明显深度边缘时取值。
double reliableDepth(const DepthMap& depth, const cv::Point2f& p) {
    constexpr double radius = 2.0;
    const int x0 = int(std::ceil(p.x - radius)), x1 = int(std::floor(p.x + radius));
    const int y0 = int(std::ceil(p.y - radius)), y1 = int(std::floor(p.y + radius));
    double sum = 0, weight = 0, lo = INFINITY, hi = 0;
    int count = 0;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const double r2 = (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y);
            if (r2 > radius * radius || depth.valid.at<uchar>(y, x) != 1) continue;
            const double rho = depth.rho.at<float>(y, x), sigma = depth.sigma.at<float>(y, x);
            if (!(rho > 0 && sigma > 0 && sigma <= .035 * rho) || !std::isfinite(rho)) continue;
            const double w = 1.0 / (0.25 + r2);
            sum += w / rho;
            weight += w;
            lo = std::min(lo, rho);
            hi = std::max(hi, rho);
            ++count;
        }
    }
    return count >= 2 && hi <= 1.04 * lo ? sum / weight : 0;
}

// 几何初值仅用作光流搜索中心，残差的目标来自另一张图的实际观测。
int connect(const std::vector<KeyframePtr>& keys, const CameraIntrinsics& k, int a, int b,
            const Sim3& seed, bool loop, bool use_depth, std::vector<Landmark>& points) {
    const auto& source = keys[a]->pyramid.front();
    const auto& dest = keys[b]->pyramid.front();
    const auto inside = [&](const cv::Point2f& p) {
        return p.x >= 4 && p.x < dest.cols-4 && p.y >= 4 && p.y < dest.rows-4;
    };
    std::vector<cv::Point2f> from, to;
    std::vector<size_t> index;
    for (size_t i=0; i<points.size(); ++i) {
        const auto& p = points[i].local;
        const Vec3 q = seed.transform(p);
        if (!(q.z()>0)) continue;
        const auto u = project(k,p), v = project(k,q);
        const cv::Point2f predicted(float(v.x()),float(v.y()));
        if (!inside(predicted)) continue;
        from.emplace_back(float(u.x()),float(u.y()));
        to.push_back(predicted);
        index.push_back(i);
    }
    if (from.size()<20) return 0;
    auto back = from;
    const auto predicted = to;
    std::vector<uchar> ok, reverse;
    std::vector<float> error;
    const cv::TermCriteria stop(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.01);
    cv::calcOpticalFlowPyrLK(source,dest,from,to,ok,error,{15,15},1,stop,cv::OPTFLOW_USE_INITIAL_FLOW);
    cv::calcOpticalFlowPyrLK(dest,source,to,back,reverse,cv::noArray(),{15,15},1,stop,cv::OPTFLOW_USE_INITIAL_FLOW);
    std::vector<size_t> good;
    for (size_t i=0; i<from.size(); ++i) {
        if (ok[i] && reverse[i] && error[i]<15 && inside(to[i]) &&
            cv::norm(back[i]-from[i])<0.75 && cv::norm(to[i]-predicted[i])<9)
            good.push_back(i);
    }
    if (good.size()<20) return 0;
    for (auto i : good)
        points[index[i]].views.push_back({b,{to[i].x,to[i].y},loop,false,
                                          use_depth ? reliableDepth(keys[b]->depth, to[i]) : 0});
    return int(good.size());
}

// 可选的板状物体先验。只配对相向观察、中心邻近、确有厚度的主平面。
// 不指定世界坐标轴、厚度或关键帧范围，也不移动单个点去贴合平面。
struct Plane {
    Vec3 center, normal;
    double depth;
};
struct Pair {
    int a,b;
    Vec3 na,nb;
};
std::optional<Plane> dominantPlane(const std::vector<Landmark>& batch) {
    if (batch.size()<60) return std::nullopt;
    std::mt19937 rng(87);
    std::uniform_int_distribution<size_t> pick(0,batch.size()-1);
    std::vector<Vec3> best;
    for (int repeat=0;repeat<80;++repeat) {
        const auto& a=batch[pick(rng)].local;
        const auto& b=batch[pick(rng)].local;
        const auto& c=batch[pick(rng)].local;
        const Vec3 normal=(b-a).cross(c-a).normalized();
        if (std::abs(normal.z())<0.65) continue;
        std::vector<Vec3> inliers;
        for (const auto& p : batch)
            if (std::abs(normal.dot(p.local-a))<0.018*p.local.z()) inliers.push_back(p.local);
        if (inliers.size()>best.size()) best.swap(inliers);
    }
    if (best.size()<0.45*batch.size()) return std::nullopt;
    Vec3 center=Vec3::Zero();
    for (const auto& p:best) center+=p;
    center/=double(best.size());
    Eigen::Matrix3d cov=Eigen::Matrix3d::Zero();
    for (const auto& p:best) cov.noalias()+=(p-center)*(p-center).transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> fit(cov);
    if (fit.info()!=Eigen::Success || fit.eigenvalues()[1]<best.size()*std::pow(.045*center.z(),2))
        return std::nullopt;
    Vec3 n=fit.eigenvectors().col(0);
    if (n.dot(center)>0) n=-n;
    return Plane{center,n,center.z()};
}

std::vector<Pair> opposing(const std::vector<std::optional<Plane>>& patches,
                           const std::vector<Sim3>& poses) {
    std::vector<Pair> result;
    for (int a=0;a<int(patches.size());++a) {
        if (!patches[a]) continue;
        for (int b=a+1;b<int(patches.size());++b) {
            if (!patches[b]) continue;
            const auto& pa=*patches[a]; const auto& pb=*patches[b];
            const Vec3 na=poses[a].rotation*pa.normal, nb=poses[b].rotation*pb.normal;
            if (na.dot(nb)>-0.94) continue;
            const double depth=0.5*(pa.depth*poses[a].scale+pb.depth*poses[b].scale);
            const Vec3 offset=(poses[b].transform(pb.center)-poses[a].transform(pa.center))/depth;
            if (offset.norm()>0.45 || offset.dot(na)>-0.03 || offset.dot(nb)<0.03) continue;
            result.push_back({a,b,pa.normal,pb.normal});
        }
    }
    return result;
}

struct Cost {
    double total = 0, loops = 0;
};

// 每个点只有一个深度未知量。先消元，线性系统中仅保留相机块。
Cost evaluate(const std::vector<Sim3>& poses, const std::vector<Sim3>& base,
              const CameraIntrinsics& k, std::vector<Landmark>& points,
              const std::vector<Pair>& pairs, double huber, double surface_weight,
              Eigen::MatrixXd* H=nullptr, Eigen::VectorXd* g=nullptr) {
    Cost cost;
    for (auto& p : points) {
        const Vec3 raw = poses[p.host].transform(p.local);
        const Vec3 adjusted = poses[p.host].transform(p.local*std::exp(p.log_depth));
        constexpr double depth_weight = 100;  // 对数深度先验标准差 0.1
        cost.total += depth_weight*p.log_depth*p.log_depth;
        if (H) {
            p.h=depth_weight;
            p.gradient=depth_weight*p.log_depth;
            p.cross.clear();
            p.cross.emplace_back(7*p.host,V7::Zero());
        }
        for (auto& obs : p.views) {
            const Vec3& world = obs.prior ? raw : adjusted;
            const auto& cam = poses[obs.camera];
            const Vec3 q = cam.rotation.transpose()*(world-cam.translation);
            if (!(q.z()>1e-8)) return {INFINITY,INFINITY};
            const Eigen::Vector2d r = project(k,q)-obs.pixel;
            const double delta = obs.loop ? 2*huber : huber;
            const double e = r.norm();
            constexpr double trust = 0.45;
            const double penalty = obs.prior ? trust*e*e : (e<=delta ? e*e : delta*(2*e-delta));
            cost.total+=penalty;
            if (obs.loop) cost.loops+=penalty;
            if (obs.target_depth > 0) {
                // 使用实际会导出的两帧原始深度。稀疏地标的深度变量不能吸收这项误差。
                // qz / scale_b 与目标局部深度比较，整个地图的 Sim(3) 变换不会改变残差。
                const double z = cam.rotation.col(2).dot(raw - cam.translation);
                if (!(z > 1e-8)) return {INFINITY, INFINITY};
                const double dz = surface_weight * std::log(z / (cam.scale * obs.target_depth));
                const double delta_z = surface_weight * 0.025;
                const double e_z = std::abs(dz);
                const double wz = e_z <= delta_z ? 1.0 : delta_z / e_z;
                const double loss = e_z <= delta_z ? dz * dz : delta_z * (2 * e_z - delta_z);
                cost.total += loss;
                if (H) {
                    const Eigen::RowVector3d Jz = (surface_weight / z) * cam.rotation.col(2).transpose();
                    V7 a_z;
                    a_z.head<3>() = Jz.transpose();
                    a_z.segment<3>(3) = (-Jz * skew(raw)).transpose();
                    a_z[6] = Jz.dot(raw);
                    // 两个相机同用世界系左扰动，目标相机雅可比取反。
                    const int a = 7 * p.host, b = 7 * obs.camera;
                    const M7 Bz = wz * a_z * a_z.transpose();
                    const V7 vz = wz * dz * a_z;
                    H->block<7,7>(a,a) += Bz; H->block<7,7>(b,b) += Bz;
                    H->block<7,7>(a,b) -= Bz; H->block<7,7>(b,a) -= Bz;
                    g->segment<7>(a) += vz; g->segment<7>(b) -= vz;
                }
            }
            if (!H) continue;
            const double w = obs.prior ? trust : (e<=delta ? 1.0 : delta/e);
            Eigen::Matrix<double,2,3> D;
            D << k.fx,0,-k.fx*q.x()/q.z(),0,k.fy,-k.fy*q.y()/q.z();
            const Eigen::Matrix<double,2,3> J = D*cam.rotation.transpose()/q.z();
            // 对两个世界位姿均施加左扰动，两个雅可比互为相反数。
            Eigen::Matrix<double,2,7> A;
            A.leftCols<3>()=J;
            A.middleCols<3>(3)=-J*skew(world);
            A.col(6)=J*world;
            Eigen::Vector2d d = J*(world-poses[p.host].translation);
            if (obs.prior) d.setZero();
            const M7 B = w*A.transpose()*A;
            const V7 v = w*A.transpose()*r;
            const int a=7*p.host,b=7*obs.camera;
            H->block<7,7>(a,a)+=B; H->block<7,7>(b,b)+=B;
            H->block<7,7>(a,b)-=B; H->block<7,7>(b,a)-=B;
            g->segment<7>(a)+=v; g->segment<7>(b)-=v;
            p.h+=w*d.squaredNorm();
            if (obs.prior) continue;
            p.gradient+=w*d.dot(r);
            const V7 cross = w*A.transpose()*d;
            p.cross.front().second+=cross;
            p.cross.emplace_back(b,-cross);
        }
        if (H && p.cross.size()>1) for (auto& [a,u] : p.cross) {
            g->segment<7>(a)-=u*(p.gradient/p.h);
            for (auto& [b,v] : p.cross)
                H->block<7,7>(a,b).noalias()-=(u/p.h)*v.transpose();
        }
    }
    for (const auto& pair : pairs) {
        const Vec3 a=poses[pair.a].rotation*pair.na, b=poses[pair.b].rotation*pair.nb;
        const Vec3 r=a+b;
        // 将法向观测按约 1° 的角噪声加权，限制长序列重复计入同一面。
        const double weight=std::min(3000.0, 1500000.0/double(pairs.size()));
        cost.total+=weight*r.squaredNorm();
        if (!H) continue;
        const int u=7*pair.a+3,v=7*pair.b+3;
        const Eigen::Matrix3d A=-skew(a),B=-skew(b);
        H->block<3,3>(u,u)+=weight*A.transpose()*A;
        H->block<3,3>(v,v)+=weight*B.transpose()*B;
        H->block<3,3>(u,v)+=weight*A.transpose()*B;
        H->block<3,3>(v,u)+=weight*B.transpose()*A;
        g->segment<3>(u)+=weight*A.transpose()*r;
        g->segment<3>(v)+=weight*B.transpose()*r;
    }
    // 约束相邻关键帧的修正差，防止仅凭平面匹配在视线方向大幅拉伸。
    V7 weights=V7::Constant(60000);
    weights[6]*=4;
    for (int j=1; j<int(poses.size()); ++j) {
        const V7 change = (poses[j]*base[j].inverse()*base[j-1]*poses[j-1].inverse()).log();
        const V7 v = weights.cwiseProduct(change);
        cost.total+=v.dot(change);
        if (!H) continue;
        const int a=7*(j-1),b=7*j;
        H->block<7,7>(a,a).diagonal()+=weights; H->block<7,7>(b,b).diagonal()+=weights;
        H->block<7,7>(a,b).diagonal()-=weights; H->block<7,7>(b,a).diagonal()-=weights;
        g->segment<7>(a)-=v; g->segment<7>(b)+=v;
    }
    return cost;
}
} // namespace

std::optional<BAStats> refineDepthTracks(
    const std::vector<KeyframePtr>& keys, const std::vector<Sim3PoseGraph::Edge>& odometry,
    const std::vector<LoopEdge>& loops, const CameraIntrinsics& k, const BackendParams& params,
    std::vector<Sim3>& solution, Sim3PoseGraph::Result& report) {
    report={};
    const int n=int(keys.size());
    if (n<3 || n>250 || loops.empty() || odometry.size()+1!=keys.size() ||
        params.max_ba_points_per_keyframe<20 || !(params.huber_delta>0)) return std::nullopt;
    const double surface_weight = params.surface_depth_weight;
    if (!std::isfinite(surface_weight) || surface_weight < 0) return std::nullopt;
    const bool use_depth = surface_weight > 0;
    std::vector<Sim3> base;
    std::map<int,int> index;
    solution.clear();
    for (int a=0; a<n; ++a) {
        const auto& key=*keys[a];
        if (key.pyramid.empty() || key.pyramid.front().empty() || key.depth.empty()) return std::nullopt;
        if (use_depth && (key.depth.rho.type() != CV_32FC1 || key.depth.sigma.type() != CV_32FC1 ||
            key.depth.valid.type() != CV_8UC1 || key.depth.rho.size() != key.pyramid.front().size() ||
            key.depth.sigma.size() != key.depth.rho.size() || key.depth.valid.size() != key.depth.rho.size()))
            return std::nullopt;
        index[key.id]=a;
        solution.push_back(sim3FromSE3(key.T_wc,key.scale));
        base.push_back(a ? base.back()*odometry[a-1].measurement.inverse() : solution[0]);
    }
    std::vector<Landmark> points;
    BAStats stats;
    stats.keyframes=n;
    std::vector<std::optional<Plane>> planes(n);
    int latest=0;
    for (int a=0; a<n; ++a) {
        const auto& depth=keys[a]->depth;
        std::vector<cv::Point> valid;
        cv::findNonZero(depth.valid==1,valid);
        std::shuffle(valid.begin(),valid.end(),std::mt19937(71));
        std::vector<Landmark> batch;
        for (auto px : valid) {
            const double rho=depth.rho.at<float>(px);
            if (!std::isfinite(rho) || rho<=0) continue;
            const Vec3 ray((px.x-k.cx)/k.fx,(px.y-k.cy)/k.fy,1.0);
            batch.push_back({a,ray/rho,{}});
            if (int(batch.size())>=params.max_ba_points_per_keyframe) break;
        }
        if (params.paired_planes) planes[a]=dominantPlane(batch);
        // 将邻帧已有的投影视为弱先验，保护重叠区域，尤其是跟踪点稀少的转角。
        for (int b : {a-1,a+1}) {
            if (b<0 || b>=n) continue;
            const Sim3 seed=relativeSim3(base[a],base[b]);
            for (auto& p : batch) {
                const Vec3 q=seed.transform(p.local);
                if (q.z()<=0) continue;
                const auto uv=project(k,q);
                if (uv.x()>=0 && uv.y()>=0 && uv.x()<k.width && uv.y()<k.height)
                    p.views.push_back({b,uv,false,true});
            }
        }
        for (int d : {-4,-2,-1,1,2,4}) {
            const int b=a+d;
            if (b<0 || b>=n) continue;
            connect(keys,k,a,b,relativeSim3(base[a],base[b]),false,use_depth,batch);
        }
        for (const auto& edge : loops) {
            const int f=index.at(edge.from), t=index.at(edge.to);
            if (a!=f && a!=t) continue;
            const int b=a==f?t:f;
            if (std::abs(b-a)<=4) continue;
            const int count=connect(keys,k,a,b,a==f?edge.T_from_to:edge.T_from_to.inverse(),true,use_depth,batch);
            if (&edge==&loops.back()) latest+=count;
        }
        for (auto& p : batch) if (!p.views.empty()) {
            stats.observations+=int(std::count_if(p.views.begin(),p.views.end(),
                [](const Observation& obs){return !obs.prior;}));
            points.push_back(std::move(p));
        }
    }
    if (latest<30 || points.empty()) return std::nullopt;
    const auto pairs=opposing(planes,base);
    stats.points=int(std::count_if(points.begin(),points.end(),[](const Landmark& p) {
        return std::any_of(p.views.begin(),p.views.end(),[](const Observation& v){return !v.prior;});
    }));
    const auto initial=evaluate(solution,base,k,points,pairs,params.huber_delta,surface_weight);
    report.initial_cost=stats.initial_cost=initial.total;
    auto best=initial;
    double lambda=2e-5;
    const int dim=7*n;
    for (int iter=0;iter<params.max_iterations;++iter) {
        Eigen::MatrixXd H=Eigen::MatrixXd::Zero(dim,dim);
        Eigen::VectorXd g=Eigen::VectorXd::Zero(dim);
        evaluate(solution,base,k,points,pairs,params.huber_delta,surface_weight,&H,&g);
        H.diagonal()*=1+lambda;
        Eigen::VectorXd step=Eigen::VectorXd::Zero(dim);
        step.tail(dim-7)=H.bottomRightCorner(dim-7,dim-7).ldlt().solve(-g.tail(dim-7));
        if (!step.allFinite()) return std::nullopt;
        auto trial=solution;
        for (int a=1;a<n;++a) trial[a]=Sim3::exp(step.segment<7>(7*a))*solution[a];
        std::vector<double> previous;
        previous.reserve(points.size());
        for (auto& p : points) {
            previous.push_back(p.log_depth);
            double v=p.gradient;
            for (const auto& [offset,cross] : p.cross) v+=cross.dot(step.segment<7>(offset));
            p.log_depth-=std::clamp(v/p.h,-0.2,0.2);
        }
        const auto next=evaluate(trial,base,k,points,pairs,params.huber_delta,surface_weight);
        ++report.iterations;
        if (next.total<best.total) {
            solution.swap(trial);
            best=next;
            lambda*=0.4;
            if (step.norm()<1e-6) break;
        } else {
            for (size_t i=0;i<points.size();++i) points[i].log_depth=previous[i];
            lambda*=10;
        }
    }
    report.final_cost=stats.final_cost=best.total;
    report.converged=stats.applied=std::isfinite(best.total) &&
        best.total<initial.total && best.loops<initial.loops;
    return stats;
}
} // namespace sdslam
