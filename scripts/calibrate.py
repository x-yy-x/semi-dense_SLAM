#!/usr/bin/env python3
"""棋盘格相机标定：读取图像目录，输出 OpenCV YAML 参数文件。"""

import argparse
import glob
import os

import cv2
import numpy as np


def parse_pattern(text: str) -> tuple[int, int]:
    """解析形如 9x6 的棋盘格内角点数量。"""
    width, height = text.lower().split("x")
    return int(width), int(height)


def main() -> int:
    parser = argparse.ArgumentParser(description="棋盘格标定")
    parser.add_argument("--images", required=True, help="标定图像目录")
    parser.add_argument("--pattern", default="9x6", help="内角点数，格式 宽x高")
    parser.add_argument("--square", type=float, default=0.025,
                        help="方格边长，单位米")
    parser.add_argument("--output", default="config/camera_phone.yaml",
                        help="输出 YAML 路径")
    parser.add_argument("--ext", default="jpg,png,jpeg", help="图像扩展名")
    args = parser.parse_args()

    columns, rows = parse_pattern(args.pattern)
    pattern_size = (columns, rows)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

    object_points = []
    image_points = []
    image_size = None

    files = []
    for extension in args.ext.split(","):
        files.extend(glob.glob(os.path.join(args.images,
                                            f"*.{extension.strip()}")))
    files.sort()
    if not files:
        print("没有找到标定图像")
        return 1

    for path in files:
        image = cv2.imread(path)
        if image is None:
            print(f"跳过无法读取的图像: {path}")
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]
        if gray.shape[::-1] != image_size:
            print(f"跳过尺寸不一致的图像: {path}")
            continue

        if hasattr(cv2, "findChessboardCornersSB"):
            found, corners = cv2.findChessboardCornersSB(gray, pattern_size)
        else:
            found, corners = cv2.findChessboardCorners(gray, pattern_size)
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                           criteria)
        if not found:
            print(f"跳过未检测到棋盘格的图像: {path}")
            continue

        grid = np.zeros((columns * rows, 3), np.float32)
        grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * args.square
        object_points.append(grid)
        image_points.append(corners)

    if len(object_points) < 5:
        print(f"有效图像只有 {len(object_points)} 张，至少需要 5 张")
        return 1

    rms, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    storage = cv2.FileStorage(args.output, cv2.FILE_STORAGE_WRITE)
    storage.write("image_width", image_size[0])
    storage.write("image_height", image_size[1])
    storage.write("camera_matrix", camera_matrix)
    storage.write("distortion_coefficients", distortion)
    storage.release()

    print(f"有效图像: {len(object_points)} 张")
    print(f"重投影误差 RMS: {rms:.4f} px")
    print(f"内参:\n{camera_matrix}")
    print(f"畸变系数:\n{distortion.ravel()}")
    print(f"已写入: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
