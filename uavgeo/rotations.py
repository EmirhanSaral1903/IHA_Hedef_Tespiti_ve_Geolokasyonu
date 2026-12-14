"""Elementary rotations, their analytic derivatives and the frame chain.

Frame conventions
-----------------
n : local NED (North, East, Down)
b : UAV body (x forward, y right, z down); R_nb = Rz(yaw) Ry(pitch) Rx(roll)
g : gimbal (x = optical axis, y right, z down); R_bg = Rz(pan) Ry(tilt) Rx(roll)
    tilt = -90 deg -> camera looks straight down (nadir)
c : camera / image (x right, y down, z optical axis), OpenCV convention
    R_gc is a fixed axis permutation; a small boresight rotation R_cc' models
    the residual mounting misalignment between gimbal and sensor.

Chain: R_nc = R_nb @ R_bg @ R_gc @ R_bs
"""
from __future__ import annotations

import numpy as np


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def drot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[0.0, 0.0, 0.0], [0.0, -s, -c], [0.0, c, -s]])


def drot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[-s, 0.0, c], [0.0, 0.0, 0.0], [-c, 0.0, -s]])


def drot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[-s, -c, 0.0], [c, -s, 0.0], [0.0, 0.0, 0.0]])


_ROT = {"x": rot_x, "y": rot_y, "z": rot_z}
_DROT = {"x": drot_x, "y": drot_y, "z": drot_z}

# v_g = R_GC @ v_c : camera x(right)->gimbal y, camera y(down)->gimbal z,
# camera z(optical)->gimbal x
R_GC = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def euler_zyx(yaw, pitch, roll):
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def matrix_to_euler_zyx(R):
    """Inverse of euler_zyx -> (yaw, pitch, roll)."""
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return yaw, pitch, roll


def chain_with_derivatives(factors):
    """Product of a chain of rotations and its partial derivatives.

    factors: list of (axis | None, angle_or_matrix, param_name | None).
      axis=None means a fixed matrix (angle_or_matrix is the matrix).
    Returns (R, {param_name: dR/dparam}).
    """
    mats = []
    for axis, val, _ in factors:
        mats.append(val if axis is None else _ROT[axis](val))
    n = len(mats)
    # prefix / suffix products for O(n) derivative evaluation
    pre = [np.eye(3)]
    for m in mats:
        pre.append(pre[-1] @ m)
    suf = [np.eye(3)] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf[i] = mats[i] @ suf[i + 1]
    derivs = {}
    for i, (axis, val, name) in enumerate(factors):
        if axis is None or name is None:
            continue
        derivs[name] = pre[i] @ _DROT[axis](val) @ suf[i + 1]
    return pre[-1], derivs
