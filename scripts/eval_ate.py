#!/usr/bin/env python3
"""轨迹评测：读取 TUM 格式的估计轨迹与真值，Sim(3) 对齐后计算 ATE/RPE。"""

import argparse
import json
import sys

import numpy as np


def read_tum(path: str) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """读取 TUM 轨迹：timestamp tx ty tz qx qy qz qw。"""
    poses = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 8:
                continue
            timestamp = float(fields[0])
            translation = np.array([float(v) for v in fields[1:4]],
                                   dtype=np.float64)
            quaternion = np.array([float(v) for v in fields[4:8]],
                                  dtype=np.float64)
            poses.append((timestamp, translation, quaternion_to_rotation(quaternion)))
    return poses


def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    """四元数 qx qy qz qw 转旋转矩阵。"""
    x, y, z, w = quaternion
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        return np.eye(3)
    scale = 2.0 / norm
    return np.array([
        [1.0 - scale * (y * y + z * z), scale * (x * y - z * w),
         scale * (x * z + y * w)],
        [scale * (x * y + z * w), 1.0 - scale * (x * x + z * z),
         scale * (y * z - x * w)],
        [scale * (x * z - y * w), scale * (y * z + x * w),
         1.0 - scale * (x * x + y * y)],
    ])


def associate(estimated, ground_truth, max_diff: float):
    """按时间戳最近邻关联，返回 (估计位姿, 真值位姿) 列表。"""
    matched = []
    times = np.array([item[0] for item in ground_truth])
    for timestamp, translation, rotation in estimated:
        index = int(np.argmin(np.abs(times - timestamp)))
        if abs(times[index] - timestamp) <= max_diff:
            _, gt_translation, gt_rotation = ground_truth[index]
            matched.append(((translation, rotation),
                            (gt_translation, gt_rotation)))
    return matched


def umeyama(source: np.ndarray, target: np.ndarray):
    """求 Sim(3) 对齐：target ≈ s * R * source + t。"""
    count = source.shape[0]
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / count
    u, singular_values, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    variance = (source_centered ** 2).sum() / count
    scale = np.trace(np.diag(singular_values) @ sign) / variance
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def align(matched):
    """对估计轨迹做 Sim(3) 对齐，返回对齐后的位置与尺度。"""
    estimated_positions = np.array([item[0][0] for item in matched])
    ground_truth_positions = np.array([item[1][0] for item in matched])
    scale, rotation, translation = umeyama(estimated_positions,
                                           ground_truth_positions)
    aligned = (scale * (rotation @ estimated_positions.T)).T + translation
    return aligned, ground_truth_positions, scale, rotation


def ate(aligned: np.ndarray, ground_truth: np.ndarray) -> dict:
    errors = np.linalg.norm(aligned - ground_truth, axis=1)
    return {
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std": float(np.std(errors)),
        "max": float(np.max(errors)),
    }


def rpe(matched, scale: float, rotation: np.ndarray, delta: int) -> dict:
    """计算相邻 delta 帧之间的相对位姿误差。"""
    translation_errors = []
    rotation_errors = []
    for index in range(len(matched) - delta):
        est0, gt0 = matched[index]
        est1, gt1 = matched[index + delta]

        est0_t = scale * rotation @ est0[0]
        est1_t = scale * rotation @ est1[0]
        est0_r = rotation @ est0[1]
        est1_r = rotation @ est1[1]

        relative_est_t = est0_r.T @ (est1_t - est0_t)
        relative_est_r = est0_r.T @ est1_r
        relative_gt_t = gt0[1].T @ (gt1[0] - gt0[0])
        relative_gt_r = gt0[1].T @ gt1[1]

        translation_errors.append(
            np.linalg.norm(relative_est_t - relative_gt_t))
        cosine = (np.trace(relative_est_r.T @ relative_gt_r) - 1.0) / 2.0
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        rotation_errors.append(angle)

    return {
        "translation_rmse": float(
            np.sqrt(np.mean(np.square(translation_errors)))),
        "rotation_rmse_deg": float(
            np.degrees(np.sqrt(np.mean(np.square(rotation_errors))))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TUM 轨迹评测")
    parser.add_argument("--est", required=True, help="估计轨迹文件")
    parser.add_argument("--gt", required=True, help="真值轨迹文件")
    parser.add_argument("--max_diff", type=float, default=0.02,
                        help="时间戳关联阈值，单位秒")
    parser.add_argument("--delta", type=int, default=1,
                        help="RPE 的帧间隔")
    parser.add_argument("--output", default="", help="可选 JSON 输出路径")
    args = parser.parse_args()

    estimated = read_tum(args.est)
    ground_truth = read_tum(args.gt)
    if not estimated or not ground_truth:
        print("轨迹为空", file=sys.stderr)
        return 1

    matched = associate(estimated, ground_truth, args.max_diff)
    if len(matched) < 3:
        print("关联到的位姿太少，检查时间戳或文件格式", file=sys.stderr)
        return 1

    aligned, gt_positions, scale, rotation = align(matched)
    metrics = {
        "matched": len(matched),
        "scale": float(scale),
        "ate": ate(aligned, gt_positions),
        "rpe": rpe(matched, scale, rotation, args.delta),
    }

    print(f"关联位姿: {metrics['matched']}")
    print(f"尺度: {metrics['scale']:.4f}")
    print(f"ATE RMSE: {metrics['ate']['rmse']:.4f} m")
    print(f"ATE 均值: {metrics['ate']['mean']:.4f} m")
    print(f"RPE 平移 RMSE: {metrics['rpe']['translation_rmse']:.4f} m")
    print(f"RPE 旋转 RMSE: {metrics['rpe']['rotation_rmse_deg']:.4f} deg")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            json.dump(metrics, stream, ensure_ascii=False, indent=2)
        print(f"已写入: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
