"""Fit directional weights from ordered masses and re-balance after deletion."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from .ordered import render_alpha
from .stats import Sweep
from .dynamic_refine import C0


def select_6d_fps_cameras(train_cameras: list[dict], max_views: int = 36) -> list[int]:
    """Deterministically select `max_views` training cameras maximizing 6D pose + viewing-ray coverage."""
    n = len(train_cameras)
    if n <= max_views:
        return list(range(n))

    c2ws = np.stack(
        [np.asarray(c["c2w"], dtype=np.float64) for c in train_cameras], axis=0
    )
    pos = c2ws[:, :3, 3]
    fwd = c2ws[:, :3, 2]
    fwd_norm = np.linalg.norm(fwd, axis=-1, keepdims=True)
    fwd = fwd / np.clip(fwd_norm, 1e-8, None)

    med_pos = np.median(pos, axis=0, keepdims=True)
    scale = float(np.percentile(np.linalg.norm(pos - med_pos, axis=-1), 90))
    scale = max(scale, 1e-4)

    feat6 = np.concatenate([(pos - med_pos) / scale, 0.75 * fwd], axis=-1)  # [N, 6]
    # Start closest to the six-dimensional feature mean.
    mean_feat = np.mean(feat6, axis=0, keepdims=True)
    first = int(np.argmin(np.sum((feat6 - mean_feat) ** 2, axis=-1)))

    picked = [first]
    min_d2 = np.sum((feat6 - feat6[first : first + 1]) ** 2, axis=-1)
    min_d2[first] = -1.0

    for _ in range(1, max_views):
        nxt = int(np.argmax(min_d2))
        picked.append(nxt)
        d2 = np.sum((feat6 - feat6[nxt : nxt + 1]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[nxt] = -1.0

    return sorted(picked)


def _weight_sh_terms(directions):
    """Real SH3 terms in the CUDA renderer's coefficient order."""
    x, y, z = directions.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    return (
        0.28209479177387814,
        -0.4886025119029199 * y,
        0.4886025119029199 * z,
        -0.4886025119029199 * x,
        1.0925484305920792 * x * y,
        -1.0925484305920792 * y * z,
        0.31539156525252005 * (2 * zz - xx - yy),
        -1.0925484305920792 * x * z,
        0.5462742152960396 * (xx - yy),
        -0.5900435899266435 * y * (3 * xx - yy),
        2.890611442640554 * x * y * z,
        -0.4570457994644658 * y * (4 * zz - xx - yy),
        0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
        -0.4570457994644658 * x * (4 * zz - xx - yy),
        1.445305721320277 * z * (xx - yy),
        -0.5900435899266435 * x * (xx - 3 * yy),
    )


def background_errors(foreground_sum, transmittance, candidates):
    """Native WSR p_bg = b/(b+sum q); q itself is independent of b."""
    s = foreground_sum.flatten().clamp_min(0)
    t = transmittance.flatten().clamp(0, 1)
    if s.shape != t.shape or not s.numel():
        raise ValueError(
            "Foreground sum and teacher T_end must share a nonempty pixel grid"
        )
    b = s.new_tensor(candidates)[:, None]
    return ((b / (s[None] + b) - t[None]).square()).mean(1)


def _stats(value, shape, device, label, nonnegative=False):
    value = torch.as_tensor(value, dtype=torch.float32, device=device)
    if value.shape != shape or not torch.isfinite(value).all():
        raise ValueError(f"{label} must be finite and shaped {shape}")
    if nonnegative and (value < 0).any():
        raise ValueError(f"{label} must be nonnegative")
    return value


def update_opacity(scene, teacher_mass, student_mass, *, damping=0.5, prior=0.25):
    """One damped normalized-mass update on the original opacity channel."""
    if not (0 < damping <= 1 and math.isfinite(prior) and prior > 0):
        raise ValueError("Expected damping in (0,1] and positive finite prior")
    logits = scene["opacities"]
    if logits.ndim != 2 or logits.shape[1] != 1:
        raise ValueError("Expected N x 1 opacity logits")
    device = logits.device
    teacher = _stats(teacher_mass, (len(logits),), device, "teacher_mass", True)
    student = _stats(student_mass, (len(logits),), device, "student_mass", True)
    # A point invisible to both representations has no support for an update.
    # The prior shrinks sparse observations and a trust region limits any one pass.
    ratio = ((teacher + prior) / (student + prior)).clamp(0.25, 4.0)
    target = logits[:, 0].sigmoid() * ratio.pow(damping)
    target = target.clamp(1e-6, 1.0 - 1e-6)
    updated = torch.logit(target)
    # Preserve the original value bit-for-bit for unobserved and matched points,
    # including vanilla logits already outside our trust-region limits.
    move_up = (teacher > student) & (updated > logits[:, 0])
    move_down = (teacher < student) & (updated < logits[:, 0])
    change = (teacher + student >= prior) & (move_up | move_down)
    new_logits = torch.where(change, updated, logits[:, 0])
    return {**scene, "opacities": new_logits[:, None].contiguous()}


def crop(g, ids):
    return {
        k: v if k in ("sigma", "weight_background") else v.index_select(0, ids)
        for k, v in g.items()
    }


def global_fit(x, vs, tr):
    # The LC depth falloff uses the outer envelope of points and cameras
    # around the training cameras' mean. A 35% margin protects the far end.
    xyz = x["means"]

    def radius(cams):
        centers = torch.stack(
            [
                torch.as_tensor(c["c2w"], device=xyz.device, dtype=torch.float32)[:3, 3]
                for c in cams
            ]
        )
        center = centers.mean(0)
        r = (centers - center).norm(dim=1).amax()
        d = (xyz - center).norm(dim=1)
        return 1.35 * torch.maximum(r, d.amax())

    sigma = radius(tr).clamp_min(1e-8).view(1)
    g = dict(x, sigma=sigma, weight_background=xyz.new_tensor([0.015]))
    black = dict(
        x,
        features_dc=torch.full_like(x["features_dc"], -2 / C0),
        features_rest=torch.zeros_like(x["features_rest"]),
    )
    cands = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08]
    scores = xyz.new_zeros(len(cands))
    k = min(6, len(vs))
    for j in range(k):
        ind = (2 * j + 1) * len(vs) // (2 * k)
        c = vs[ind]
        # The three teacher channels equal residual transmittance. Compare one.
        white_rgb, _ = render_alpha(black, c, background=(1.0, 1.0, 1.0))
        tb = white_rgb[0]
        # Unit weight here and in the reference contribution pass.
        if "weight_sh" not in g:
            g["weight_sh"] = xyz.new_zeros((len(xyz), 16, 1))
            g["weight_sh"][:, 0, 0] = 1 / C0
        if j == 0:
            sweep = Sweep(g, vs)
        den = sweep.run(ind, 0)[:, :, 3] + 0.015
        scores += background_errors(
            (den - 0.015).clamp_min(0.0)[::4, ::4], tb[::4, ::4], cands
        )
    sweep.check()
    g["weight_background"] = xyz.new_tensor([cands[int(scores.argmin())]])
    del g["weight_sh"]
    return g


def fit(g, vs, t, u):
    """Fit directional SH corrections toward ordered/unit WSR mass ratios."""
    x = g["means"]
    n = len(x)
    centers = torch.stack(
        [torch.as_tensor(c["c2w"], device=x.device, dtype=x.dtype)[:3, 3] for c in vs]
    )
    out = x.new_zeros((n, 16, 1))
    out[:, 0] = 1 / C0
    ridge = torch.diag(x.new_tensor([0.05] + [0.12] * 3 + [0.50] * 5 + [1.30] * 7))
    mx = x.new_zeros(1)
    # Bounded memory: solve 16x16 systems per point, never form N x N matrices.
    chunk = 32768
    for j in range(0, n, chunk):
        sl = slice(j, j + chunk)
        a = t[:, sl].to(x.device).T.contiguous()
        b = u[:, sl].to(x.device).T.contiguous()
        delta = x[sl, None] - centers[None]
        rel = (b / (b + 0.06)) * (delta.square().sum(2) > 1.0e-16)
        obs = (rel > 0.12).sum(1)
        active = torch.where(obs > 0)[0]
        if active.numel() == 0:
            continue
        d = F.normalize(delta[active], dim=-1, eps=1.0e-8)
        w = rel[active]
        m = obs[active]
        terms = _weight_sh_terms(d)
        X = torch.stack([torch.full_like(terms[1], C0), *terms[1:]], dim=-1)
        # Gate higher degrees on the number of supported observations.
        for begin, end, q in ((1, 4, 4), (4, 9, 8), (9, 16, 13)):
            enabled = m >= q
            X[:, :, begin:end] *= enabled[:, None, None]
        a = a[active]
        b = b[active]
        # Small u can produce a large y. Compute the product w*(y-1) before summing.
        ratio = (a / torch.where(b > 0, b, 1.0)).pow(0.82)
        y = torch.where((a < 0.025 * b) & (b > 0.20), -0.35, ratio)
        wt = X.transpose(1, 2) * w[:, None, :]
        A = wt @ X + ridge
        rhs = wt @ (y - 1)[:, :, None]
        L, info = torch.linalg.cholesky_ex(A)
        db = torch.cholesky_solve(rhs, L).squeeze(-1)
        db = torch.where((info == 0)[:, None], db, torch.zeros_like(db))
        out[j + active, :, 0] += db
        mx = torch.maximum(mx, db.abs().amax())
    assert torch.isfinite(out).all()
    return dict(g, weight_sh=out), float(mx)


def sum_mass(g, vs, normalize=True):
    w = Sweep(g, vs)
    x = w.x
    z = x.new_zeros(len(x))
    if normalize and len({(c.w, c.h) for c in w.v}) > 1:
        buf = torch.empty_like(z)
        for j, c in enumerate(w.v):
            w.run(j, 1, buf.zero_())
            z.add_(buf, alpha=1.0 / (len(w.v) * c.w * c.h))
    else:
        for j, c in enumerate(w.v):
            w.run(j, 1, z)
        if normalize:
            z.div_(len(w.v) * w.v[0].w * w.v[0].h)
    w.check()
    return z


def scale_cal(g, vs, ts):
    """Two damped SH gain passes followed by one opacity-logit correction."""
    a = ts.mean(0).to(g["means"].device) * 1.0e-6
    for power in [0.60, 0.48]:
        u = sum_mass(g, vs)
        gain = ((a + 5.0e-8) / (u + 5.0e-8)).pow(power).clamp(0.35, 2.8)
        g = dict(
            g,
            weight_sh=g["weight_sh"]
            * torch.where(u > 1.0e-8, gain, 1.0)[:, None, None],
        )
    pix = sum(c["width"] * c["height"] for c in vs)
    m = sum_mass(g, vs, False)
    return update_opacity(g, a * pix, m, damping=0.30, prior=0.35)
