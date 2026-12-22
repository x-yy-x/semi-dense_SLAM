# semi-dense_SLAM

单目半稠密视觉 SLAM 系统：直接法位姿跟踪 + 半稠密深度建图，支持回环检测与 ORB 地标全局 BA（Ceres 可选）。

## 文档

- [技术方案](docs/技术方案.md)
- [协作规范](docs/协作规范.md)
- [交接说明](docs/交接说明.md)
- [手机连接说明](docs/手机连接说明.md)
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

当前已接入直接法跟踪、半稠密建图、回环与位姿图框架。

- 默认模式：`FixedDepthTracker` + `MockMapper`（固定深度调试）；可加 `--mapper=semi_dense` 使用真实建图器。
- 完整在线模式：`--online=1` 使用 `FixedDepthTracker`（光流/PnP 回退与深度反馈）+ `SemiDenseMapper`，异步采集最新帧，支持 `--display=1` 实时显示当前帧/深度/点云/轨迹，并输出逐帧轨迹、关键帧、点云和跟踪统计。
- 回环与全局 BA：在在线模式或普通模式下加 `--loop=1` 启用 ORB 回环、Sim(3) 位姿图与全局 BA（`config/backend.yaml` 中 `enable_global_ba` 默认开启）。

完整演示示例：

```powershell
./build/src/app/Release/slam_app.exe --online=1 --loop=1 `
  --source=tum --path=data/rgbd_dataset_freiburg1_xyz `
  --camera=config/camera_tum_fr1.yaml --output=results/tum_run
```

没有数据集时，可先生成合成闭环序列再运行：

```powershell
py scripts/gen_synthetic_demo.py --out data/synthetic_demo --frames 80
./build/src/app/Release/slam_app.exe --online=1 --loop=1 `
  --backend_config=config/backend_demo.yaml `
  --source=tum --path=data/synthetic_demo `
  --camera=config/camera_phone.yaml --display=0 `
  --output=results/synth_demo_loop
```

把演示结果渲染成可直接打开的图片和 GIF（无需 FFmpeg）：

```powershell
py scripts/render_demo.py --result results/synth_demo_loop --dataset data/synthetic_demo --out results/demo_preview
```

会生成 `trajectory.png`、`pointcloud.png`、`keyframe_depth.png`、`demo.gif` 和 `metrics.json`。

详见[前端说明](docs/前端预处理.md)和[启动说明](启动说明.md)。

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
