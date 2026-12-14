"""Interior orientation (camera intrinsics) calibration with OpenCV.

Uses cv2.calibrateCameraExtended, which also returns the standard deviations
of the estimated intrinsics. Those sigmas feed straight into the geolocation
error model (fx, fy, cx, cy terms) -- calibration quality is propagated, not
just reported.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..camera import PinholeCamera


@dataclass
class CalibrationResult:
    camera: PinholeCamera
    rms_px: float
    per_view_rms_px: np.ndarray
    std_intrinsics: np.ndarray   # fx fy cx cy k1 k2 p1 p2 k3 (1-sigma)
    rvecs: list
    tvecs: list
    n_views: int

    def report(self):
        names = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
        vals = [self.camera.fx, self.camera.fy, self.camera.cx, self.camera.cy, *self.camera.dist]
        lines = [f"views={self.n_views}  RMS reprojection={self.rms_px:.3f} px"]
        for n, v, s in zip(names, vals, self.std_intrinsics):
            lines.append(f"  {n:>3} = {v: .6g}  +/- {s:.3g}")
        return "\n".join(lines)


def board_object_points(pattern=(9, 6), square=0.025):
    """3D corner coordinates of a planar chessboard (z = 0), metres."""
    cols, rows = pattern
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return obj


def detect_corners(image_paths, pattern=(9, 6)):
    """Chessboard corner detection with sub-pixel refinement."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    found, size = [], None
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        size = img.shape[::-1]
        ok, corners = cv2.findChessboardCornersSB(img, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE)
        if not ok:
            ok, corners = cv2.findChessboardCorners(img, pattern)
            if not ok:
                continue
            corners = cv2.cornerSubPix(img, corners, (11, 11), (-1, -1), criteria)
        found.append((Path(p).name, corners.reshape(-1, 2).astype(np.float32)))
    return found, size


def calibrate(object_points, image_points, image_size, flags=0) -> CalibrationResult:
    """object_points / image_points: lists (one entry per view)."""
    w, h = image_size
    K0 = np.array([[max(w, h), 0, w / 2], [0, max(w, h), h / 2], [0, 0, 1]], float)
    rms, K, dist, rvecs, tvecs, std_in, _std_ex, per_view = cv2.calibrateCameraExtended(
        [np.asarray(o, np.float32) for o in object_points],
        [np.asarray(i, np.float32) for i in image_points],
        (w, h), K0, None, flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS,
    )
    std = std_in.ravel()
    cam = PinholeCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], w, h, dist.ravel()[:5], std[:4])
    return CalibrationResult(cam, float(rms), per_view.ravel(), std[:9], list(rvecs), list(tvecs), len(object_points))


def calibrate_from_images(image_paths, pattern=(9, 6), square=0.025, flags=0):
    found, size = detect_corners(image_paths, pattern)
    if len(found) < 5:
        raise RuntimeError(f"only {len(found)} usable views; need >= 5 (ideally 15-30)")
    obj = board_object_points(pattern, square)
    return calibrate([obj] * len(found), [c for _, c in found], size, flags)


def synthetic_views(camera: PinholeCamera, n_views=20, pattern=(9, 6), square=0.04,
                    pixel_noise=0.15, seed=0):
    """Project a chessboard from random, well-spread poses through a known
    camera (with distortion). Used for tests and to study calibration
    accuracy vs. number of views / noise without hardware."""
    rng = np.random.default_rng(seed)
    obj = board_object_points(pattern, square)
    centre = obj.mean(axis=0)
    objs, imgs = [], []
    tries = 0
    while len(imgs) < n_views and tries < 50 * n_views:
        tries += 1
        rvec = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.4, 0.4)])
        R, _ = cv2.Rodrigues(rvec)
        z = rng.uniform(0.6, 1.4)
        # place the board so it lands somewhere across the image (covers corners -> distortion)
        xy = rng.uniform(-0.35, 0.35, 2) * z
        t = np.array([xy[0], xy[1], z]) - R @ centre
        pc = obj @ R.T + t
        if np.any(pc[:, 2] <= 0.1):
            continue
        uv = camera.project_camera_points(pc)
        uv += rng.normal(0, pixel_noise, uv.shape)
        if np.any(uv < 0) or np.any(uv[:, 0] > camera.width - 1) or np.any(uv[:, 1] > camera.height - 1):
            continue
        objs.append(obj)
        imgs.append(uv.astype(np.float32))
    return objs, imgs
