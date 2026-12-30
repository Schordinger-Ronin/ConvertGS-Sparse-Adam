"""Coefficient-only degree-three angular transport. Independent CPU tests do not import the renderer."""

from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss


def sh(u):
    x, y, z = np.moveaxis(u, -1, 0)
    return np.stack(
        (
            np.full_like(x, 0.28209479177387814),
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * z * z - x * x - y * y),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
            -0.5900435899266435 * y * (3 * x * x - y * y),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * z * z - x * x - y * y),
            0.3731763325901154 * z * (2 * z * z - 3 * x * x - 3 * y * y),
            -0.4570457994644658 * x * (4 * z * z - x * x - y * y),
            1.445305721320277 * z * (x * x - y * y),
            -0.5900435899266435 * x * (x * x - 3 * y * y),
        ),
        axis=-1,
    )


@lru_cache(None)
def nodes():
    k = np.arange(24)
    z = (k + 0.5) / 12.0 - 1.0
    ang = k * (3.0 - np.sqrt(5.0)) * np.pi
    v = np.sqrt(1.0 - z * z)
    u = np.stack((v * np.cos(ang), v * np.sin(ang), z), 1)
    y = sh(u)
    assert np.linalg.cond(y) < 2.5
    return u, np.linalg.pinv(y).T


def quadrature():
    z, w = leggauss(6)
    z = np.repeat(z, 12)
    phi = np.arange(len(z)) * (np.pi / 6)
    v = np.sqrt(1.0 - z * z)
    u = np.stack([v * np.cos(phi), v * np.sin(phi), z], -1)
    return u, np.repeat(w * np.pi / 6, 12)


@lru_cache(None)
def generator(mode):
    assert mode in ("boost", "product", "tangent", "null")
    u, wt = quadrature()
    B = sh(u)
    assert np.max(np.abs(B.T @ (B * wt[:, None]) - np.eye(16))) < 2e-13
    deg = np.repeat(np.arange(4), [1, 3, 5, 7])
    mats = []
    for i in range(3):
        target = u[:, i : i + 1] * B
        if mode != "product":
            grad = sh(u + 1.0e-18j * np.eye(3)[i]).imag * 1.0e18
            target = target * (1.0 - deg / 3) + grad / 3
        m = B.T @ (target * wt[:, None])
        if mode != "product":
            assert np.max(np.abs(B @ m - target)) < 2.0e-13
        m[np.abs(m) < 1e-13] = 0.0
        mats.append(m)
    # w is (N,16). Output is (N,48) with all x coefficients, then y and z.
    a = np.concatenate(mats, axis=0).T.copy()
    return np.zeros_like(a) if mode == "null" else a
