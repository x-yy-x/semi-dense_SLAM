"""离线核验环拍的末帧重访一致性。用初始地图估计末帧位姿，不改动 SLAM 结果。"""

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from eval_ate import read_tum


def evaluate(result, video):
    if len(list((result / 'segments').iterdir())) != 1:
        raise ValueError('仅支持单段、从第 0 帧开始的连续视频')
    poses = read_tum(result / 'traj.txt')
    directory = result / 'segments/0/map'
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        if len(poses) < 2 or abs(poses[0][0]) > 1e-4:
            raise ValueError('需要从视频首帧开始的轨迹')
        capture.set(cv2.CAP_PROP_POS_FRAMES, len(poses) - 1)
        ok, frame = capture.read()
        if not ok or abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - len(poses)) > 0.5:
            raise ValueError('末帧读取失败')
    finally:
        capture.release()
    last = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, center, basis = poses[-1]
    sift = cv2.SIFT_create(1800, contrastThreshold=0.015)
    matches = []
    for index in range(5):
        path = directory / f'keyframe_{index}.yml.gz'
        if not path.exists():
            break
        host = cv2.FileStorage(gzip.decompress(path.read_bytes()).decode(),
                               cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_READ)
        if host.getNode('timestamp').real() >= poses[-1][0] * 0.5:
            break
        image = host.getNode('gray').mat()
        if index == 0:
            target = cv2.resize(last, image.shape[::-1], interpolation=cv2.INTER_AREA)
            keys, desc = sift.detectAndCompute(target, None)
            if desc is None or len(desc) < 2:
                raise ValueError('末帧特征不足')
        ref_keys, ref_desc = sift.detectAndCompute(image, None)
        if ref_desc is None:
            continue
        pairs = cv2.BFMatcher().knnMatch(ref_desc, desc, k=2)
        pairs = [a for a, b in pairs if a.distance < 0.73 * b.distance]
        valid = host.getNode('valid').mat()
        rho = host.getNode('rho').mat()
        k = host.getNode('K').mat()
        pose = host.getNode('T_wc').mat()
        scale = host.getNode('scale').real()
        host.release()
        # 特征点附近 3 px 内的最近收敛深度；光线仍取子像素特征位置。
        samples = []
        for match in pairs:
            x, y = ref_keys[match.queryIdx].pt
            x0, y0 = max(0, int(x)-3), max(0, int(y)-3)
            v, u = np.where(valid[y0:int(y)+4, x0:int(x)+4] == 1)
            if not len(u):
                continue
            u += x0
            v += y0
            distances = (u-x)**2 + (v-y)**2
            i = np.argmin(distances)
            if distances[i] < 9 and rho[v[i], u[i]] > 0:
                samples.append((x, y, scale / float(rho[v[i], u[i]]), *keys[match.trainIdx].pt))
        if len(samples) < 12:
            continue
        x, y, z, u, v = np.asarray(samples).T
        rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(k).T
        world = (rays * z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        cv2.setRNGSeed(8)
        ok, r, t, inliers = cv2.solvePnPRansac(
            world, np.c_[u, v], k, None, iterationsCount=500,
            reprojectionError=3.0, confidence=0.999)
        if not ok or len(inliers) < max(10, 0.4 * len(samples)):
            continue
        rotation = cv2.Rodrigues(r)[0].T
        reference_center = -rotation @ t.ravel()
        angle = np.arccos(np.clip((np.trace(rotation.T @ basis)-1) / 2, -1, 1))
        matches.append(dict(host=index, inliers=len(inliers), angle_deg=np.degrees(angle),
                            relative_position=np.linalg.norm(center-reference_center) / np.median(z)))
    if len(matches) < 3:
        raise ValueError('重访对应不足，不能据此判断闭合程度')
    rotations = np.array([p[2] for p in poses])
    tilt = np.arccos(np.clip(rotations[:, 1, 1], -1, 1))
    heading = np.unwrap(np.arctan2(rotations[:, 0, 2], rotations[:, 2, 2]))
    return dict(frames=len(poses), heading_deg=np.degrees(heading[-1]-heading[0]),
                max_tilt_deg=np.degrees(tilt.max()), hosts=matches,
                median_angle_deg=np.median([m['angle_deg'] for m in matches]),
                median_relative_position=np.median([m['relative_position'] for m in matches]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('video', type=Path, help='无畸变或零畸变模型使用的原始视频文件')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    print(json.dumps(evaluate(args.result, args.video), indent=2))
