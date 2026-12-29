"""用固定的原片图像对应比较多个 SLAM 输出的多视角表面一致性。"""
import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


class Keyframe:
    def __init__(self, path):
        fs = cv2.FileStorage(gzip.decompress(path.read_bytes()).decode(),
                             cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_READ)
        self.time = fs.getNode('timestamp').real()
        self.gray = fs.getNode('gray').mat()
        self.k = fs.getNode('K').mat()
        self.ki = np.linalg.inv(self.k)
        self.t = fs.getNode('T_wc').mat()
        self.scale = fs.getNode('scale').real()
        rho = fs.getNode('rho').mat()
        sigma = fs.getNode('sigma').mat()
        good = ((fs.getNode('valid').mat() == 1) & (rho > 0) & (sigma > 0) &
                (sigma <= .25 * rho))
        fs.release()
        y, x = np.where(good)
        self.z = self.scale / rho[good]
        self.tree = cKDTree(np.c_[x, y])

    def sample(self, base, pixels):
        if np.array_equal(base, self.gray):
            dst, ok = pixels.copy(), np.ones(len(pixels), bool)
        else:
            p = pixels.astype(np.float32).reshape(-1, 1, 2)
            q, forward, err = cv2.calcOpticalFlowPyrLK(base, self.gray, p, None,
                winSize=(23, 23), maxLevel=3)
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(self.gray, base, q, p.copy(),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                winSize=(23, 23), maxLevel=3)
            dst = q[:, 0]
            ok = ((forward.ravel() > 0) & (reverse.ravel() > 0) & (err.ravel() < 15) &
                  (np.linalg.norm(back[:, 0] - pixels, axis=1) < 0.8))
        ok &= np.isfinite(dst).all(axis=1)
        dst[~ok] = 0
        rho_dist, nearest = self.tree.query(dst, distance_upper_bound=3.0)
        z = np.full(len(pixels), np.nan)
        ok &= np.isfinite(rho_dist)
        z[ok] = self.z[nearest[ok]]
        xyz_c = (np.c_[dst, np.ones(len(dst))] @ self.ki.T) * z[:, None]
        return dst, z, xyz_c @ self.t[:3, :3].T + self.t[:3, 3]

    def project(self, world):
        q = (world - self.t[:3, 3]) @ self.t[:3, :3] @ self.k.T
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(q[:, 2, None] > 0, q[:, :2] / q[:, 2, None], np.nan)


def fixed_matches(anchors, video, size):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'Cannot open {video}')
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps = cap.get(cv2.CAP_PROP_FPS)
    sift = cv2.SIFT_create(1600, contrastThreshold=.008)
    mask_w, mask_h = anchors["roi_image_size"]
    images, features = {}, {}
    try:
        for time, (x0, y0, x1, y1) in anchors['rois'].items():
            time = int(time)
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(time * fps))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Cannot read {time}s')
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size,
                              interpolation=cv2.INTER_AREA)
            mask = np.zeros_like(gray)
            x0, x1, y0, y1 = map(round, (x0*size[0]/mask_w, x1*size[0]/mask_w,
                                         y0*size[1]/mask_h, y1*size[1]/mask_h))
            mask[y0:y1, x0:x1] = 255
            images[time] = gray
            kp, desc = sift.detectAndCompute(gray, mask)
            features[time] = np.asarray([k.pt for k in kp]), desc
    finally:
        cap.release()

    bf = cv2.BFMatcher()
    batches = {}
    for group, pairs in anchors['groups'].items():
        batches[group] = []
        for a, b in pairs:
            pa, da = features[a]
            pb, db = features[b]
            if da is None or db is None or min(len(da), len(db)) < 2:
                continue
            def ratio(src, dst):
                return {u.queryIdx: u.trainIdx for u, v in bf.knnMatch(src, dst, k=2)
                        if u.distance < .78 * v.distance}
            forward, backward = ratio(da, db), ratio(db, da)
            ij = [(i, j) for i, j in forward.items() if backward.get(j) == i]
            if len(ij) < 12:
                continue
            i, j = np.asarray(ij).T
            pa, pb = pa[i], pb[j]
            cv2.setRNGSeed(123)
            _, inliers = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 1.5, .999, 3000)
            if inliers is None or np.sum(inliers) < 12:
                continue
            inside = inliers.ravel() > 0
            batches[group].append((a, b, pa[inside], pb[inside]))
    return images, batches


def summarize(geom, px, possible):
    valid = np.isfinite(geom)
    pix = px[valid & np.isfinite(px)]
    return dict(possible=possible, samples=int(valid.sum()),
                world_rel_p50=float(np.nanmedian(geom)) if valid.any() else None,
                world_rel_p90=float(np.nanpercentile(geom, 90)) if valid.any() else None,
                symmetric_px_p50=float(np.median(pix)) if len(pix) else None,
                symmetric_px_p90=float(np.percentile(pix, 90)) if len(pix) else None)


def evaluate(keys, images, batches):
    out = {}
    for group, pairs in batches.items():
        errors = []
        details = []
        for a, b, pa, pb in pairs:
            aa, bb = [min(keys, key=lambda k: abs(k.time - t)) for t in (a, b)]
            if max(abs(aa.time - a), abs(bb.time - b)) > 2.0:
                geom, px = [np.full(len(pa), np.nan) for _ in range(2)]
            else:
                xa, za, wa = aa.sample(images[a], pa)
                xb, zb, wb = bb.sample(images[b], pb)
                geom = np.linalg.norm(wa - wb, axis=1) / ((za + zb) * .5)
                px = .5 * (np.linalg.norm(bb.project(wa) - xb, axis=1) +
                           np.linalg.norm(aa.project(wb) - xa, axis=1))
            checks = dict(t=[a, b], used_t=[aa.time, bb.time], **summarize(geom, px, len(pa)))
            details.append(checks)
            errors.append((geom, px))
        out[group] = errors, details
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('anchors', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    anchors = json.loads(args.anchors.read_text(encoding="utf-8"))
    reports = {}
    evaluations = {}
    for directory in args.runs:
        segment = directory / 'segments'
        if len(list(segment.iterdir())) != 1:
            raise ValueError(f'{directory} has more than one map coordinate system')
        keys = [Keyframe(p) for p in (segment / '0/map').glob('keyframe_*.yml.gz')]
        if len(keys) < 2:
            raise ValueError(f'Not enough keyframes in {directory}')
        h, w = keys[0].gray.shape
        if not evaluations:
            images, batches = fixed_matches(anchors, args.video, (w, h))
        if not all(im.shape == (h, w) for im in images.values()):
            raise ValueError(f"{directory} has a different processing resolution")
        if directory.name in evaluations:
            raise ValueError(f"Duplicate result name {directory.name}")
        evaluations[directory.name] = evaluate(keys, images, batches)
    for run, groups in evaluations.items():
        reports[run] = {}
        for group, (errors, detail) in groups.items():
            geom, px = map(np.concatenate, zip(*errors)) if errors else (np.array([]),) * 2
            common = np.isfinite(geom)
            for other in evaluations.values():
                if errors:
                    common &= np.isfinite(np.concatenate([g for g, _ in other[group][0]]))
            reports[run][group] = dict(all=summarize(geom, px, len(geom)),
                                       common=summarize(geom[common], px[common], len(geom)),
                                       pairs=detail)
    print(json.dumps(reports, indent=2))
