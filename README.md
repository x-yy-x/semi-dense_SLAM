# semi-dense_SLAM

单目半稠密视觉 SLAM 系统：直接法位姿跟踪 + 半稠密深度建图，支持回环检测与 ORB 地标全局 BA（Ceres 可选）。

## 文档

- [技术方案](docs/技术方案.md)
- [协作规范](docs/协作规范.md)
- [交接说明](docs/交接说明.md)
- [启动说明](启动说明.md)

## 快速开始

```powershell
# 1. 设置 OpenCV 路径（示例，按本机实际位置修改）
$env:OpenCV_DIR = "<OpenCV目录>/build"

# 2. 配置与编译
cmake --preset windows-msvc
cmake --build --preset release

# 3. 在 TUM 序列上运行
./build/src/app/Release/slam_app.exe --source=tum --path=data/rgbd_dataset_freiburg1_xyz --camera=config/camera_tum_fr1.yaml --output=results
```

当前仓库是可编译、可运行的骨架：跟踪与稠密建图暂用 Mock 实现，回环检测、Sim(3) 位姿图与 ORB 地标全局 BA 已实现（全局 BA 默认用 Eigen 兜底，可选启用 Ceres）；前端直接法与逆深度滤波由对应模块继续填充。

## 目录

```text
include/sdslam/   公开头文件（core / camera / frontend / mapping / backend / app）
src/              各模块实现与 app
tests/            单元测试（core / backend / app）
scripts/          标定、评测、数据下载
config/           相机与算法参数
docs/             技术方案与协作规范
data/             数据集（不提交）
results/          轨迹、点云、日志（不提交）
```
