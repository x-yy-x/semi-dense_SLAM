#!/usr/bin/env python3
"""把一次在线演示结果渲染成可直接打开的 PNG/GIF。

示例：
    py scripts/render_demo.py \
      --result results/synth_demo_loop \
      --dataset data/synthetic_demo \
      --out results/demo_preview
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_tum(path):
    """读取 TUM 轨迹，返回 [(timestamp, translation, rotation)]。"""
    items = []
    if not Path(path).exists():
        return items
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 8 or line.startswith("#"):
                continue
            ts = float(fields[0])
            t = np.array([float(v) for v in fields[1:4]], dtype=np.float64)
            q = np.array([float(v) for v in fields[4:8]], dtype=np.float64)
            # qx qy qz qw -> rotation matrix
            x, y, z, w = q
            n = x * x + y * y + z * z + w * w
            if n < 1e-12:
                R = np.eye(3)
            else:
                s = 2.0 / n
                R = np.array([
                    [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                    [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                    [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
                ])
            items.append((ts, t, R))
    return items


def umeyama(source, target):
    count = source.shape[0]
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / count
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    variance = (source_centered ** 2).sum() / count
    scale = np.trace(np.diag(singular) @ sign) / variance
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def align_trajectory(estimated, groundtruth):
    if not estimated or not groundtruth:
        return np.array([]), np.array([]), None
    gt_times = np.array([item[0] for item in groundtruth])
    est_pos = []
    gt_pos = []
    for ts, t, _ in estimated:
        idx = int(np.argmin(np.abs(gt_times - ts)))
        if abs(gt_times[idx] - ts) <= 0.02:
            est_pos.append(t)
            gt_pos.append(groundtruth[idx][1])
    if len(est_pos) < 3:
        return np.array([]), np.array([]), None
    est_pos = np.array(est_pos)
    gt_pos = np.array(gt_pos)
    scale, rotation, translation = umeyama(est_pos, gt_pos)
    aligned = (scale * (rotation @ est_pos.T)).T + translation
    errors = np.linalg.norm(aligned - gt_pos, axis=1)
    metrics = {
        "matched": int(len(est_pos)),
        "scale": float(scale),
        "ate_rmse": float(np.sqrt(np.mean(errors ** 2))),
    }
    return aligned, gt_pos, metrics


def plot_trajectory(aligned, gt, metrics, out_path):
    fig, ax = plt.subplots(figsize=(8, 6), dpi=140)
    if len(aligned) and len(gt):
        # 选择方差更大的平面作为俯视投影。
        axis_a = 0
        axis_b = 2 if np.ptp(gt[:, 2]) >= np.ptp(gt[:, 1]) else 1
        ax.plot(gt[:, axis_a], gt[:, axis_b], label="ground truth",
                color="#2ca02c", linewidth=2.0)
        ax.plot(aligned[:, axis_a], aligned[:, axis_b],
                label="estimated (Sim3 aligned)", color="#1f77b4", linewidth=1.5)
        ax.scatter([gt[0, axis_a]], [gt[0, axis_b]], color="#2ca02c", s=40, zorder=3)
        ax.scatter([aligned[-1, axis_a]], [aligned[-1, axis_b]],
                   color="#d62728", s=40, zorder=3, label="estimated end")
        text = (f"matched: {metrics['matched']}\n"
                f"Sim3 scale: {metrics['scale']:.4f}\n"
                f"ATE RMSE: {metrics['ate_rmse']:.4f}")
        ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top",
                fontsize=10, family="monospace")
    else:
        ax.text(0.5, 0.5, "no trajectory data", ha="center", va="center")
    ax.set_title("Synthetic SLAM demo trajectory")
    ax.set_xlabel("X")
    ax.set_ylabel("Z" if len(gt) and np.ptp(gt[:, 2]) >= np.ptp(gt[:, 1]) else "Y")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    if len(aligned):
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def load_ply(path):
    points = []
    colors = []
    if not Path(path).exists():
        return np.zeros((0, 3)), np.zeros((0, 3))
    in_header = True
    with open(path, "r", encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            if in_header:
                if line.strip() == "end_header":
                    in_header = False
                continue
            fields = line.split()
            if len(fields) < 6:
                continue
            points.append([float(fields[0]), float(fields[1]), float(fields[2])])
            colors.append([int(fields[3]), int(fields[4]), int(fields[5])])
    return np.array(points), np.array(colors) / 255.0


def plot_pointcloud(points, colors, out_path):
    fig = plt.figure(figsize=(8, 6), dpi=140)
    ax = fig.add_subplot(111, projection="3d")
    total = len(points)
    if total:
        # 下采样，避免渲染太慢；过滤极少数远距离离群点以便看清主体结构。
        step = max(1, total // 8000)
        p = points[::step]
        c = colors[::step]
        center = np.median(p, axis=0)
        distances = np.linalg.norm(p - center, axis=1)
        keep = distances <= np.percentile(distances, 98)
        p = p[keep]
        c = c[keep]
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=c, s=2.0, depthshade=False)
        ax.set_title(f"Semi-dense point cloud (shown {len(p)} / {total} points)")
        # 以主体点云包围盒缩放，避免离群点把结构压成一个点。
        spans = np.ptp(p, axis=0)
        longest = float(spans.max()) if spans.size else 1.0
        mid = (p.min(axis=0) + p.max(axis=0)) / 2.0
        ax.set_xlim(mid[0] - longest / 2, mid[0] + longest / 2)
        ax.set_ylim(mid[1] - longest / 2, mid[1] + longest / 2)
        ax.set_zlim(mid[2] - longest / 2, mid[2] + longest / 2)
    else:
        ax.text2D(0.5, 0.5, "no point cloud", transform=ax.transAxes, ha="center")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def load_states(result_dir):
    states = {}
    path = Path(result_dir) / "tracking.csv"
    if not path.exists():
        return states
    with open(path, "r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                states[float(row["timestamp"])] = row.get("state", "")
            except (KeyError, ValueError):
                pass
    return states


def render_gif(result_dir, dataset_dir, out_path, fps=10, max_frames=0):
    data_root = Path(dataset_dir)
    rgb_txt = data_root / "rgb.txt"
    frames = []
    if rgb_txt.exists():
        with open(rgb_txt, "r", encoding="utf-8") as stream:
            for line in stream:
                fields = line.split()
                if len(fields) >= 2:
                    frames.append((float(fields[0]), data_root / fields[1]))
    if not frames:
        frames = [(0.0, p) for p in sorted((data_root / "rgb").glob("*.png"))]
    if max_frames > 0:
        frames = frames[:max_frames]
    if not frames:
        return 0
    tracking = load_trajectory_positions(result_dir)
    states = load_states(result_dir)
    w, h = 480, 360
    font = None
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    except Exception:
        font = ImageFont.load_default()
    images = []
    # 轨迹框
    map_x = max([p[0] for p in tracking] + [0.0]) - min([p[0] for p in tracking] + [0.0])
    map_y = max([p[1] for p in tracking] + [0.0]) - min([p[1] for p in tracking] + [0.0])
    span = max(map_x, map_y, 1e-3)
    last_pos = None
    for idx, (ts, image_path) in enumerate(frames):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas)
        state = states.get(ts, "")
        draw.rectangle([8, 8, 220, 34], fill=(15, 25, 40))
        draw.text((14, 12), f"frame {idx + 1:03d}  {state}", fill=(255, 230, 120), font=font)
        # 右上角缩略轨迹
        box = [w - 155, 10, w - 10, 145]
        draw.rectangle(box, fill=(15, 25, 40))
        draw.text((box[0] + 6, box[1] + 4), "trajectory", fill=(200, 220, 240), font=font)
        path = []
        for px, py, _ in tracking[:idx + 1]:
            x = box[0] + 10 + (px - min([0.0] + [q[0] for q in tracking])) / span * (box[2] - box[0] - 20)
            y = box[3] - 10 - (py - min([0.0] + [q[1] for q in tracking])) / span * (box[3] - box[1] - 28)
            path.append((int(x), int(y)))
        if len(path) > 1:
            draw.line(path, fill=(0, 220, 170), width=2)
        if path:
            draw.ellipse([path[-1][0] - 3, path[-1][1] - 3, path[-1][0] + 3, path[-1][1] + 3],
                         fill=(255, 100, 80))
        images.append(canvas)
    if not images:
        return 0
    images[0].save(out_path, save_all=True, append_images=images[1:],
                   duration=int(1000 / max(1, fps)), loop=0, optimize=True)
    return len(images)


def load_trajectory_positions(result_dir):
    traction = read_tum(Path(result_dir) / "traj.txt")
    return [(item[0], float(item[1][0]), float(item[1][1])) for item in traction]


def main():
    parser = argparse.ArgumentParser(description="把 SLAM 演示结果渲染为 PNG/GIF")
    parser.add_argument("--result", default="results/synth_demo_loop")
    parser.add_argument("--dataset", default="data/synthetic_demo")
    parser.add_argument("--out", default="results/demo_preview")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--max_frames", type=int, default=0)
    args = parser.parse_args()

    result_dir = Path(args.result)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    estimated = read_tum(result_dir / "traj.txt")
    groundtruth = read_tum(Path(args.dataset) / "groundtruth.txt")
    aligned, gt, metrics = align_trajectory(estimated, groundtruth)
    if metrics:
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_trajectory(aligned, gt, metrics or {"matched": 0, "scale": 0, "ate_rmse": 0},
                    out_dir / "trajectory.png")

    # 合并所有段的点云。
    all_points = []
    all_colors = []
    for ply in sorted(result_dir.glob("segments/*/map/map.ply")):
        pts, cols = load_ply(ply)
        if len(pts):
            all_points.append(pts)
            all_colors.append(cols)
    if all_points:
        points = np.vstack(all_points)
        colors = np.vstack(all_colors)
    else:
        points = np.zeros((0, 3))
        colors = np.zeros((0, 3))
    plot_pointcloud(points, colors, out_dir / "pointcloud.png")

    # 关键帧深度图（如果存在）。
    keyframes = sorted(result_dir.glob("segments/*/map/keyframe_*.yml.gz"))
    if keyframes:
        try:
            fs = cv2.FileStorage(str(keyframes[0]), cv2.FILE_STORAGE_READ)
            rho = fs.getNode("rho").mat()
            valid = fs.getNode("valid").mat()
            fs.release()
            if rho is not None and valid is not None:
                depth = np.zeros_like(rho, dtype=np.float32)
                good = (valid == 1) & (rho > 1e-6)
                depth[good] = 1.0 / rho[good]
                vis = np.zeros((*depth.shape, 3), dtype=np.uint8)
                vis[valid == 2] = (80, 80, 80)
                if np.any(good):
                    lo, hi = np.percentile(depth[good], [5, 95])
                    norm = np.clip((depth - lo) / max(1e-6, hi - lo), 0, 1)
                    cmap = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                    vis[good] = cmap[good]
                    vis[~((valid == 1) | (valid == 2))] = (0, 0, 0)
                cv2.imwrite(str(out_dir / "keyframe_depth.png"), vis)
        except Exception as error:
            print("skip keyframe depth:", error)

    count = render_gif(result_dir, args.dataset, out_dir / "demo.gif",
                       fps=args.fps, max_frames=args.max_frames)
    summary = [
        f"result_dir: {result_dir}",
        f"dataset: {args.dataset}",
        f"trajectory points: {len(estimated)}",
        f"matched: {metrics['matched'] if metrics else 0}",
        f"Sim3 scale: {metrics['scale']:.4f}" if metrics else "",
        f"ATE RMSE: {metrics['ate_rmse']:.4f} m" if metrics else "",
        f"point cloud: {len(points)} points",
        f"gif frames: {count}",
    ]
    (out_dir / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"已生成演示预览: {out_dir}")
    for name in ("trajectory.png", "pointcloud.png", "keyframe_depth.png",
                 "demo.gif", "metrics.json", "summary.txt"):
        path = out_dir / name
        if path.exists():
            print(f"  {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
