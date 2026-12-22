#!/usr/bin/env python3
"""生成带闭环的合成 TUM 风格序列，用于端到端演示。

在仓库根目录运行：
    python scripts/gen_synthetic_demo.py --out data/synthetic_demo --frames 80
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 480
FX, FY, CX, CY = 520.0, 520.0, 320.0, 240.0
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)


def quat_from_rot(R):
    """OpenCV 旋转矩阵转四元数 qx, qy, qz, qw。"""
    rotvec = cv2.Rodrigues(R)[0].flatten()
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = rotvec / angle
    return np.r_[axis * math.sin(angle / 2.0), math.cos(angle / 2.0)]


def make_texture(seed=7, width=1024, height=768):
    rng = np.random.default_rng(seed)
    texture = rng.integers(20, 235, size=(height, width), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), 1.2)
    for _ in range(12):
        x0 = int(rng.integers(30, width - 130))
        y0 = int(rng.integers(30, height - 130))
        cv2.rectangle(texture, (x0, y0), (x0 + 100, y0 + 100),
                      int(rng.integers(30, 225)), -1)
    return cv2.GaussianBlur(texture, (3, 3), 0.8)


def render(texture, T_wc):
    """把世界平面 Z=2 渲染到当前相机视角；T_wc 为相机到世界。"""
    tw, th = texture.shape[1], texture.shape[0]
    sx = 4.0 / tw
    sy = 3.0 / th
    R_wc = T_wc[:3, :3]
    t_wc = T_wc[:3, 3]
    R_cw = R_wc.T
    ax = R_cw[:, 0] * sx
    ay = R_cw[:, 1] * sy
    world_center = np.array([0.0, 0.0, 2.0])
    c0 = R_cw @ (world_center - t_wc)
    base = c0 - ax * (tw / 2.0) - ay * (th / 2.0)
    Hm = K @ np.column_stack([ax, ay, base])
    return cv2.warpPerspective(texture, Hm, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)


def generate(out_dir, frames=80, seed=7):
    root = Path(out_dir)
    rgb = root / "rgb"
    rgb.mkdir(parents=True, exist_ok=True)
    texture = make_texture(seed)
    rng = np.random.default_rng(seed + 1)
    base_t = 1305031102.0
    with (root / "rgb.txt").open("w", encoding="utf-8") as f_rgb, \
         (root / "groundtruth.txt").open("w", encoding="utf-8") as f_gt:
        for i in range(frames):
            phase = 2.0 * math.pi * i / max(1, frames - 1)
            x = 0.22 * (1.0 - math.cos(phase))
            y = 0.08 * math.sin(phase)
            angle = 0.06 * math.sin(phase)
            if i == frames - 1:
                x += 0.03
                y += 0.01
                angle += 0.006
            c, s = math.cos(angle), math.sin(angle)
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]],
                         dtype=np.float64)
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = [x, y, 0.0]
            image = render(texture, T)
            noise = rng.normal(0.0, 2.5, image.shape)
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            timestamp = base_t + i * 0.033
            name = f"{i:04d}.png"
            cv2.imwrite(str(rgb / name), image)
            f_rgb.write(f"{timestamp:.6f} rgb/{name}\n")
            q = quat_from_rot(R)
            f_gt.write(
                f"{timestamp:.6f} {x:.6f} {y:.6f} 0.000000 "
                f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    return root


def main():
    parser = argparse.ArgumentParser(description="生成合成 TUM 闭环演示序列")
    parser.add_argument("--out", default="data/synthetic_demo",
                        help="输出目录，需为相对仓库根目录的路径")
    parser.add_argument("--frames", type=int, default=80,
                        help="帧数，默认 80")
    parser.add_argument("--seed", type=int, default=7,
                        help="随机种子")
    args = parser.parse_args()
    root = generate(args.out, args.frames, args.seed)
    print(f"已生成 {args.frames} 帧合成序列: {root}")


if __name__ == "__main__":
    main()
