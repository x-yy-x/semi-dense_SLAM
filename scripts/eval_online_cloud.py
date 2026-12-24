"""仅离线核验单段 TUM 结果。用轨迹的 Sim(3) 同时对齐点云，不用传感器深度再拟合尺度。"""
import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from eval_ate import associate, ate, read_tum, rpe, umeyama


def evaluate(root, dataset, camera, legacy_unit_scale):
    if len(list((root / 'segments').iterdir())) != 1:
        raise ValueError('多段地图不能共用一个对齐变换')
    directory = root / 'segments/0/map'
    estimated = read_tum(directory / 'traj.txt')
    truth = read_tum(dataset / 'groundtruth.txt')
    matched = associate(estimated, truth, 0.02)
    est, gt = [np.array([row[j][0] for row in matched]) for j in (0, 1)]
    scale, rotation, offset = umeyama(est, gt)
    aligned = scale * est @ rotation.T + offset
    calib = cv2.FileStorage(str(camera), cv2.FILE_STORAGE_READ)
    raw_k = calib.getNode('camera_matrix').mat()
    dist = calib.getNode('distortion_coefficients').mat()
    depth_index = np.array([line.split() for line in (dataset / 'depth.txt').read_text().splitlines()
                            if line.strip() and not line.lstrip().startswith('#')])
    depth_times = depth_index[:, 0].astype(float)
    est_times, gt_times = [np.array([item[0] for item in seq]) for seq in (estimated, truth)]
    errors, world_errors, tiles = [], [], []
    total = 0
    for path in sorted(directory.glob('keyframe_*.yml.gz')):
        storage = cv2.FileStorage(gzip.decompress(path.read_bytes()).decode(),
                                 cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_READ)
        stamp = storage.getNode('timestamp').real()
        valid = storage.getNode('valid').mat()
        y, x = np.where(valid == 1)
        total += len(y)
        tiles.append(len(set(zip(y // 32, x // 32))))
        j = np.argmin(abs(depth_times - stamp))
        g = np.argmin(abs(gt_times - stamp))
        if max(abs(depth_times[j]-stamp), abs(gt_times[g]-stamp)) > 0.02:
            continue
        k = storage.getNode('K').mat()
        size = valid.shape[::-1]
        local_scale = storage.getNode('scale').real()
        pose = storage.getNode('T_wc').mat()
        if k is None or pose is None:
            if not legacy_unit_scale:
                raise ValueError('缺失关键帧尺度和内参，旧格式仅能评估确认无回环的结果')
            k = cv2.getOptimalNewCameraMatrix(raw_k, dist, size, 0, size)[0]
            local_scale = 1
            t, center, basis = estimated[np.argmin(abs(est_times-stamp))]
            if abs(t - stamp) > 1e-5:
                raise ValueError('关键帧时间戳无对应轨迹行')
        else:
            center, basis = pose[:3, 3], pose[:3, :3]
        sensor = cv2.imread(str(dataset / depth_index[j, 1]), cv2.IMREAD_UNCHANGED)
        if sensor is None or sensor.shape != valid.shape or sensor.dtype != np.uint16:
            raise ValueError('仅支持与标定同分辨率的 TUM uint16 深度')
        # 深度图只做最近邻重采样，避免遮挡边缘把前后景深度混合。
        mx, my = cv2.initUndistortRectifyMap(raw_k, dist, None, k, size, cv2.CV_32FC1)
        z = cv2.remap(sensor, mx, my, cv2.INTER_NEAREST)[y, x] / 5000.
        pred = local_scale / storage.getNode('rho').mat()[y, x].astype(float)
        keep = z > 0
        rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(k).T
        world = (rays * pred[:, None]) @ basis.T + center
        _, true_center, true_basis = truth[g]
        target = (rays * z[:, None]) @ true_basis.T + true_center
        errors.extend(abs(scale * pred[keep] / z[keep] - 1))
        delta = scale * world[keep] @ rotation.T + offset - target[keep]
        world_errors.extend(np.linalg.norm(delta, axis=1))
    if not errors:
        raise ValueError('没有与传感器关联的收敛点')
    return dict(matched=len(matched), trajectory_scale=scale, ate=ate(aligned, gt),
                rpe=rpe(matched, scale, rotation, 1), keyframes=len(tiles), converged=total,
                mean_tiles_32px=np.mean(tiles), supported=len(errors),
                depth_median_abs_rel=np.median(errors), depth_mean_abs_rel=np.mean(errors),
                depth_within_5_pct=np.mean(np.array(errors) < .05),
                world_error_median_m=np.median(world_errors),
                world_error_p90_m=np.percentile(world_errors, 90))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--camera', default='config/camera_tum_fr1.yaml')
    parser.add_argument('--legacy-unit-scale', action='store_true',
                        help='旧版导出无尺度，仅在确认所有关键帧 scale=1 时使用')
    args = parser.parse_args()
    report = evaluate(args.result, args.dataset, args.camera, args.legacy_unit_scale)
    output = json.dumps(report, indent=2)
    (args.result / 'cloud_metrics.json').write_text(output, encoding='utf8')
    print(output)
