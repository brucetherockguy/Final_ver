"""RTX4090. A only. Pack contains no query photographs."""

from __future__ import annotations

import hashlib

from types import SimpleNamespace as NS

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat import DefaultStrategy, rasterization_2dgs
from gsplat.cuda._wrapper import spherical_harmonics
from scipy.ndimage import gaussian_filter



SH_C0 = 0.28209479177387814

def estimate_initial_scales(points: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=min(2, len(points)), workers=-1)
    if distances.ndim == 1:
        nearest = np.full(len(points), max(float(np.median(distances)), 1e-5))
    else:
        nearest = distances[:, 1]
    positive = nearest[nearest > 1e-9]
    fallback = float(np.median(positive)) if positive.size else 1e-3
    nearest = np.where(nearest > 1e-9, nearest, fallback)
    low = max(float(np.percentile(nearest, 10)) * 0.5, 1e-5)
    high = float(np.percentile(nearest, 90)) * 2.0
    return np.clip(nearest, low, high)

def rgb_to_sh_dc(colors: np.ndarray) -> np.ndarray:
    rgb = np.asarray(colors, dtype=np.float32) / 255.0
    return ((rgb - 0.5) / SH_C0).astype(np.float32)

def initialize_parameters(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    sh_degree: int,
    initial_opacity: float = 0.1,
) -> dict[str, Any]:
    import torch

    scales = estimate_initial_scales(points)
    sh_coefficients = (sh_degree + 1) ** 2
    params = {
        "means": torch.nn.Parameter(torch.from_numpy(points.astype(np.float32))),
        "quats": torch.nn.Parameter(
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            .repeat(len(points), 1)
        ),
        # gsplat expects one scale per local axis: (N, 3). The dense point
        # cloud does not provide anisotropy, so initialize isotropic splats.
        "scales": torch.nn.Parameter(
            torch.from_numpy(np.log(scales).astype(np.float32))
            .unsqueeze(1)
            .repeat(1, 3)
        ),
        "opacities": torch.nn.Parameter(
            torch.full((len(points),), float(np.log(initial_opacity / (1.0 - initial_opacity))))
        ),
        "sh0": torch.nn.Parameter(
            torch.from_numpy(rgb_to_sh_dc(colors)).unsqueeze(1)
        ),
        "shN": torch.nn.Parameter(
            torch.zeros((len(points), max(sh_coefficients - 1, 0), 3), dtype=torch.float32)
        ),
    }
    return params

def torch_ssim(prediction: Any, target: Any) -> Any:
    """Return the exact metric configured by the assignment when available."""
    try:
        from pytorch_msssim import ssim as pytorch_ssim
    except ImportError as exc:
        raise RuntimeError(
            "pytorch_msssim is required for the exact assignment SSIM. "
            "Install requirements-3dgs.txt."
        ) from exc
    return pytorch_ssim(
        prediction,
        target,
        data_range=1.0,
        size_average=True,
        win_size=11,
        win_sigma=1.5,
    )

def float_to_uint8(rgb: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(rgb, dtype=np.float32) * 255.0), 0, 255).astype(
        np.uint8
    )

class SkyEnvMLP(nn.Module):
    """Smooth directional environment map at infinity (zero parallax, eliminates sky floaters)."""

    def __init__(self) -> None:
        super().__init__()
        # Input: [dx, dy, dz, dx^2, dy^2, dz^2, dx*dy, dy*dz, dz*dx, 1] = 10 dims
        self.net = nn.Sequential(
            nn.Linear(10, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        # Initialize output bias to logit(0.96) ~ +3.18 (bright overcast sky)
        nn.init.constant_(self.net[-1].bias, 3.18)

    def forward(self, dirs: torch.Tensor) -> torch.Tensor:
        # dirs: (..., 3) normalized world ray directions
        dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        feat = torch.stack(
            [dx, dy, dz, dx * dx, dy * dy, dz * dz, dx * dy, dy * dz, dz * dx, torch.ones_like(dx)],
            dim=-1,
        )
        return torch.sigmoid(self.net(feat))

def precompute_world_rays(cam: ViewCamera) -> np.ndarray:
    H, W = cam.height, cam.width
    ys, xs = np.meshgrid(
        np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij"
    )
    K_inv = np.linalg.inv(cam.K).astype(np.float32)
    rc = np.stack(
        [
            K_inv[0, 0] * xs + K_inv[0, 1] * ys + K_inv[0, 2],
            K_inv[1, 0] * xs + K_inv[1, 1] * ys + K_inv[1, 2],
            np.ones_like(xs),
        ],
        axis=-1,
    )
    rw = rc @ cam.c2w[:3, :3].astype(np.float32).T
    rw /= np.maximum(np.linalg.norm(rw, axis=-1, keepdims=True), 1e-8)
    return rw.astype(np.float32)

def compute_scene_scale(cameras: list[ViewCamera]) -> float:
    centers = np.stack([c.c2w[:3, 3] for c in cameras], axis=0)
    mean_c = centers.mean(axis=0, keepdims=True)
    radius = float(np.linalg.norm(centers - mean_c, axis=1).max())
    return max(radius * 1.1, 1.0)

def compute_drop_rate_v5(step: int, total_steps: int, drop_max: float, drop_stop_frac: float) -> float:
    """Trapezoid + cosine cooldown reaching EXACT 0.0 at `drop_stop_frac * total_steps`."""
    if drop_max <= 0.0:
        return 0.0
    frac = step / float(max(total_steps, 1))
    stop_f = float(np.clip(drop_stop_frac, 0.30, 1.0))
    if frac < 0.05 or frac >= stop_f:
        return 0.0
    ramp_end = 0.05 + 0.45 * (stop_f - 0.05)
    hold_end = 0.05 + 0.72 * (stop_f - 0.05)
    if frac < ramp_end:
        return drop_max * ((frac - 0.05) / max(ramp_end - 0.05, 1e-6))
    elif frac < hold_end:
        return drop_max
    else:
        t = (frac - hold_end) / max(stop_f - hold_end, 1e-6)
        return drop_max * 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))

def align_warped_source_gpu(
    src_img_t: torch.Tensor,  # (1, 3, H, W)
    base_u: torch.Tensor,     # (1, H, W) pixel coords [0, W-1]
    base_v: torch.Tensor,     # (1, H, W) pixel coords [0, H-1]
    geom_mask_t: torch.Tensor,# (1, 1, H, W) float [0, 1]
    base_rgb_t: torch.Tensor, # (1, 3, H, W)
    *,
    grid_h: int = 27,
    grid_w: int = 48,
    max_shift_px: float = 3.5,
    steps: int = 70,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize smooth sub-pixel residual flow + coarse affine exposure to lock source onto base_rgb."""
    _, _, H, W = base_rgb_t.shape
    device = base_rgb_t.device

    flow_ctrl = torch.zeros((1, 2, grid_h, grid_w), device=device, requires_grad=True)
    gain_ctrl = torch.zeros((1, 3, 3, 4), device=device, requires_grad=True)
    bias_ctrl = torch.zeros((1, 3, 3, 4), device=device, requires_grad=True)

    opt = torch.optim.Adam(
        [
            {"params": [flow_ctrl], "lr": 0.06},
            {"params": [gain_ctrl, bias_ctrl], "lr": 0.02},
        ]
    )

    def forward_warp():
        flow = max_shift_px * torch.tanh(
            F.interpolate(flow_ctrl, size=(H, W), mode="bilinear", align_corners=True)
        )
        u = base_u + flow[:, 0]
        v = base_v + flow[:, 1]
        gx = (u / (W - 1.0)) * 2.0 - 1.0
        gy = (v / (H - 1.0)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)
        warped = F.grid_sample(
            src_img_t, grid, mode="bicubic", padding_mode="border", align_corners=True
        ).clamp(0.0, 1.0)
        gain = 1.0 + 0.12 * torch.tanh(
            F.interpolate(gain_ctrl, size=(H, W), mode="bilinear", align_corners=True)
        )
        bias = 0.05 * torch.tanh(
            F.interpolate(bias_ctrl, size=(H, W), mode="bilinear", align_corners=True)
        )
        aligned = (warped * gain + bias).clamp(0.0, 1.0)
        return aligned, flow, gain, bias

    mask_sum = geom_mask_t.sum().clamp_min(1.0)
    for _ in range(steps):
        aligned, flow, gain, bias = forward_warp()
        l1 = ((aligned - base_rgb_t).abs().mean(dim=1, keepdim=True) * geom_mask_t).sum() / mask_sum
        # Composite masked image onto base_rgb so SSIM only sees valid region differences
        comp = geom_mask_t * aligned + (1.0 - geom_mask_t) * base_rgb_t
        s_loss = 1.0 - torch_ssim(comp, base_rgb_t)
        tv_flow = (
            (flow_ctrl[:, :, 1:, :] - flow_ctrl[:, :, :-1, :]).abs().mean()
            + (flow_ctrl[:, :, :, 1:] - flow_ctrl[:, :, :, :-1]).abs().mean()
        )
        reg_col = (gain_ctrl ** 2).mean() + (bias_ctrl ** 2).mean()
        loss = l1 + 0.25 * s_loss + 0.004 * tv_flow + 0.005 * reg_col
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        aligned, _, _, _ = forward_warp()
        err = (aligned - base_rgb_t).abs().mean(dim=1, keepdim=True)
    return aligned, err

def run_parallax_ibr_view(
    tgt: ViewCamera,
    base_rgb: np.ndarray,
    d_tgt: np.ndarray,
    train_views: list[ViewCamera],
    train_rgbs_t: dict[str, torch.Tensor],
    train_depths: dict[str, np.ndarray],
    device: torch.device,
    *,
    k_neighbors: int = 8,
    rel_z_sigma: float = 0.025,
    ang_sigma_rad: float = 0.22,
    photo_sigma: float = 0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (ibr_rgb (H,W,3), total_weight (H,W,1)) on CPU float32."""
    H, W = tgt.height, tgt.width
    tc = tgt.c2w[:3, 3]
    tf = tgt.c2w[:3, 2]
    train_centers = np.stack([c.c2w[:3, 3] for c in train_views], axis=0)
    train_fwds = np.stack([c.c2w[:3, 2] for c in train_views], axis=0)
    dists = np.linalg.norm(train_centers - tc[None, :], axis=1)
    angs = np.arccos(np.clip(train_fwds @ tf, -1.0, 1.0))
    nbr_idx = np.argsort(dists + 0.30 * angs)[:k_neighbors]

    ys, xs = np.meshgrid(
        np.arange(H, dtype=np.float64)+PIXEL_OFFSET, np.arange(W, dtype=np.float64)+PIXEL_OFFSET, indexing="ij"
    )
    K_inv = np.linalg.inv(tgt.K)
    Xc = np.stack(
        [
            K_inv[0, 0] * xs + K_inv[0, 1] * ys + K_inv[0, 2],
            K_inv[1, 0] * xs + K_inv[1, 1] * ys + K_inv[1, 2],
            np.ones_like(xs),
        ],
        axis=-1,
    ) * d_tgt[..., None]
    Xw = Xc @ tgt.c2w[:3, :3].T + tc[None, None, :]
    ray_tgt = Xw - tc[None, None, :]
    ray_tgt /= np.maximum(np.linalg.norm(ray_tgt, axis=-1, keepdims=True), 1e-8)

    base_t = torch.from_numpy(base_rgb.transpose(2, 0, 1)[None]).to(device)
    accum_rgb = torch.zeros((1, 3, H, W), device=device)
    accum_w = torch.zeros((1, 1, H, W), device=device)

    valid_tgt = np.isfinite(d_tgt) & (d_tgt > 0.05)

    for idx in nbr_idx:
        src = train_views[int(idx)]
        d_src = train_depths[src.name]
        Xs = Xw @ src.w2c[:3, :3].T + src.w2c[:3, 3][None, None, :]
        zs = Xs[..., 2]
        in_front = valid_tgt & (zs > 0.05)
        uv = Xs @ src.K.T
        us = uv[..., 0] / np.where(in_front, zs, 1.0) - PIXEL_OFFSET
        vs = uv[..., 1] / np.where(in_front, zs, 1.0) - PIXEL_OFFSET
        in_bounds = in_front & (us >= 2.0) & (us <= W - 3.0) & (vs >= 2.0) & (vs <= H - 3.0)
        if in_bounds.sum() < 2500:
            continue

        # Forward-backward 2DGS surface depth consistency
        gx = torch.from_numpy(((us / (W - 1.0)) * 2.0 - 1.0)[None, ..., None].astype(np.float32))
        gy = torch.from_numpy(((vs / (H - 1.0)) * 2.0 - 1.0)[None, ..., None].astype(np.float32))
        grid_cpu = torch.cat([gx, gy], dim=-1)
        d_src_sampled = (
            F.grid_sample(
                torch.from_numpy(d_src[None, None]), grid_cpu, mode="bilinear", align_corners=True
            )[0, 0]
            .numpy()
        )
        rel_z = np.abs(zs - d_src_sampled) / np.maximum(zs, 0.1)
        geom_ok = in_bounds & (d_src_sampled > 0.05) & (rel_z < 3.0 * rel_z_sigma)
        if geom_ok.sum() < 2500:
            continue

        # Per-pixel ray angle between target ray and source ray
        ray_src = Xw - src.c2w[:3, 3][None, None, :]
        ray_src /= np.maximum(np.linalg.norm(ray_src, axis=-1, keepdims=True), 1e-8)
        pix_ang = np.arccos(np.clip(np.sum(ray_tgt * ray_src, axis=-1), -1.0, 1.0))

        w_occ = np.where(geom_ok, np.exp(-0.5 * (rel_z / rel_z_sigma) ** 2), 0.0)
        w_ang = np.exp(-0.5 * (pix_ang / ang_sigma_rad) ** 2)
        geom_w_t = torch.from_numpy((w_occ * w_ang)[None, None].astype(np.float32)).to(device)
        geom_mask_t = (geom_w_t > 0.05).float()

        us_t = torch.from_numpy(us[None].astype(np.float32)).to(device)
        vs_t = torch.from_numpy(vs[None].astype(np.float32)).to(device)

        aligned_t, err_t = align_warped_source_gpu(
            train_rgbs_t[src.name],
            us_t,
            vs_t,
            geom_mask_t,
            base_t,
        )
        with torch.no_grad():
            w_photo = torch.exp(-0.5 * (err_t / photo_sigma) ** 2)
            w_total = geom_w_t * w_photo * geom_mask_t
            accum_rgb += w_total * aligned_t
            accum_w += w_total

    with torch.no_grad():
        ibr = (accum_rgb / accum_w.clamp_min(1e-6))[0].permute(1, 2, 0).cpu().numpy()
        tot_w = accum_w[0, 0, ..., None].cpu().numpy()
    return ibr.astype(np.float32), tot_w.astype(np.float32)

def _detect_sh_offset(device: torch.device) -> float:
    d = torch.tensor([[[0.0, 0.0, 1.0]]], device=device)
    c = torch.zeros((1, 1, 1, 3), device=device)
    v = float(spherical_harmonics(0, d, c).mean().item())
    return 0.0 if abs(v - 0.5) < 0.05 else 0.5

class WildMaterialAppearance(nn.Module):
    """Factorized 3D Material-Basis x Camera-HDR Modulation Network."""

    def __init__(self, num_cams: int, feat_dim: int = 8, num_modes: int = 6, cam_dim: int = 8):
        super().__init__()
        self.num_cams = num_cams
        self.feat_dim = feat_dim
        self.num_modes = num_modes
        self.cam_dim = cam_dim

        self.cam_embeds = nn.Parameter(torch.zeros((num_cams, cam_dim), dtype=torch.float32))
        self.mat_mlp = nn.Sequential(
            nn.Linear(feat_dim + 3 + 3, 24),
            nn.SiLU(),
            nn.Linear(24, num_modes),
        )
        out_dim = 3 + 3 + num_modes * 3 + num_modes * 3
        self.cam_mlp = nn.Sequential(
            nn.Linear(cam_dim, 32),
            nn.SiLU(),
            nn.Linear(32, out_dim),
        )
        # Zero-init final camera modulation layer so e=0 starts at exact physical identity
        nn.init.zeros_(self.cam_mlp[-1].weight)
        nn.init.zeros_(self.cam_mlp[-1].bias)

    def centered_cam_embeds(self) -> torch.Tensor:
        return self.cam_embeds - self.cam_embeds.mean(dim=0, keepdim=True)

    def compute_material_modes(self, means: torch.Tensor, sh0: torch.Tensor, feat: torch.Tensor, scene_center: torch.Tensor, scene_scale: float) -> torch.Tensor:
        norm_xyz = ((means.detach() - scene_center[None]) / max(scene_scale, 1e-3)).clamp(-3.0, 3.0)
        sh0_flat = sh0[:, 0, :].detach().clamp(-2.0, 2.0)
        inp = torch.cat([torch.tanh(feat), sh0_flat, norm_xyz], dim=-1)
        return torch.tanh(self.mat_mlp(inp))  # (N, K)

    def decode_cam_vec(self, e_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """e_vec: (B, cam_dim) -> g0(B,3), b0(B,3), Wg(B,K,3), Wb(B,K,3)."""
        B = e_vec.shape[0]
        K = self.num_modes
        raw = self.cam_mlp(e_vec)
        g0 = raw[:, 0:3]
        b0 = raw[:, 3:6]
        Wg = raw[:, 6 : 6 + 3 * K].view(B, K, 3)
        Wb = raw[:, 6 + 3 * K : 6 + 6 * K].view(B, K, 3)
        return g0, b0, Wg, Wb

    def modulate_colors(self, c_base: torch.Tensor, M_mat: torch.Tensor, e_vec: torch.Tensor) -> torch.Tensor:
        """c_base: (B, N, 3), M_mat: (N, K), e_vec: (B, cam_dim) -> (B, N, 3)."""
        g0, b0, Wg, Wb = self.decode_cam_vec(e_vec)
        # Batched low-rank 3D material modulation: (N, K) x (B, K, 3) -> (B, N, 3)
        mat_g = torch.einsum("nk,bkc->bnc", M_mat, Wg)
        mat_b = torch.einsum("nk,bkc->bnc", M_mat, Wb)
        log_gain = 0.28 * torch.tanh(g0[:, None, :] + mat_g)
        bias = 0.10 * torch.tanh(b0[:, None, :] + mat_b)
        return (c_base * torch.exp(log_gain) + bias).clamp_min(0.0)

@torch.no_grad()
def compute_mip_3d_filter(means: torch.Tensor, w2cs: torch.Tensor, Ks: torch.Tensor, W: int, H: int, mip_coef: float = 0.18) -> torch.Tensor:
    """Compute per-Gaussian 3D Mip-Splatting Nyquist smoothing scale across training cameras."""
    N = means.shape[0]
    min_s = torch.full((N,), 1e6, device=means.device, dtype=torch.float32)
    pts_h = torch.cat([means, torch.ones((N, 1), device=means.device)], dim=-1)  # (N, 4)
    for ci in range(w2cs.shape[0]):
        cam_p = pts_h @ w2cs[ci].T  # (N, 4)
        z = cam_p[:, 2]
        in_z = z > 0.1
        fx, fy, cx, cy = Ks[ci, 0, 0], Ks[ci, 1, 1], Ks[ci, 0, 2], Ks[ci, 1, 2]
        u = fx * (cam_p[:, 0] / z.clamp_min(0.05)) + cx
        v = fy * (cam_p[:, 1] / z.clamp_min(0.05)) + cy
        inside = in_z & (u >= -0.15 * W) & (u <= 1.15 * W) & (v >= -0.15 * H) & (v <= 1.15 * H)
        s_cam = z / torch.sqrt(fx * fy)
        min_s = torch.where(inside, torch.minimum(min_s, s_cam), min_s)
    fallback = torch.median(min_s[min_s < 1e5]) if (min_s < 1e5).any() else torch.tensor(0.002, device=means.device)
    min_s = torch.where(min_s < 1e5, min_s, fallback)
    return (mip_coef * min_s).clamp(1e-5, 0.05)

def render_wild_2dgs(
    params: dict[str, torch.nn.Parameter],
    wild_net: WildMaterialAppearance,
    e_vec: torch.Tensor,  # (B, cam_dim)
    viewmats: torch.Tensor,  # (B, 4, 4)
    c2ws: torch.Tensor,  # (B, 4, 4)
    Ks: torch.Tensor,  # (B, 3, 3)
    width: int,
    height: int,
    *,
    sh_degree: int,
    sh_offset: float,
    mip_filter_3d: torch.Tensor | None,
    scene_center: torch.Tensor,
    scene_scale: float,
    bg_rgb_map: torch.Tensor,
    training: bool,
    ss2x: bool = False,
    drop_rate: float = 0.0,
) -> dict[str, Any]:
    B = viewmats.shape[0]
    N = params["means"].shape[0]
    means = params["means"]
    quats = params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-8)
    raw_scales = torch.exp(params["scales"])
    raw_opac = torch.sigmoid(params["opacities"])

    if mip_filter_3d is not None and mip_filter_3d.shape[0] == N:
        s2 = mip_filter_3d[:, None].pow(2)
        # 2DGS surfing disks use tangent axes (0, 1); preserve 2D disk energy!
        eff_xy = torch.sqrt(raw_scales[:, :2].pow(2) + s2)
        area_ratio = torch.sqrt((raw_scales[:, 0] * raw_scales[:, 1]) / (eff_xy[:, 0] * eff_xy[:, 1]).clamp_min(1e-12))
        scales = torch.cat([eff_xy, raw_scales[:, 2:3]], dim=-1)
        opacities = (raw_opac * area_ratio).clamp(0.0, 0.999)
    else:
        scales = raw_scales
        opacities = raw_opac

    if training and drop_rate > 0.0:
        keep_mask = (torch.rand_like(opacities) > drop_rate).to(opacities.dtype)
        opacities = opacities * keep_mask

    # Evaluate view-dependent SH per camera in fused CUDA, then apply 3D material modulation
    cam_centers = c2ws[:, :3, 3]  # (B, 3)
    dirs = means[None, :, :] - cam_centers[:, None, :]  # (B, N, 3)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sh_all = torch.cat([params["sh0"], params["shN"]], dim=1)  # (N, K_sh, 3)
    n_sh_use = (sh_degree + 1) ** 2
    sh_exp = sh_all[None, :, :n_sh_use, :].expand(B, N, n_sh_use, 3).contiguous()
    c_sh = spherical_harmonics(sh_degree, dirs.contiguous(), sh_exp) + sh_offset
    c_base = c_sh.clamp_min(0.0)

    M_mat = wild_net.compute_material_modes(means, params["sh0"], params["feat"], scene_center, scene_scale)
    colors = wild_net.modulate_colors(c_base, M_mat, e_vec)  # (B, N, 3)

    if ss2x:
        rW, rH = width * 2, height * 2
        rKs = Ks.clone()
        rKs[:, 0, :] *= 2.0
        rKs[:, 1, :] *= 2.0
        if bg_rgb_map.shape[1] == height and bg_rgb_map.shape[2] == width:
            bg_hi = F.interpolate(bg_rgb_map.permute(0, 3, 1, 2), size=(rH, rW), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        else:
            bg_hi = bg_rgb_map
    else:
        rW, rH = width, height
        rKs = Ks
        bg_hi = bg_rgb_map

    (
        render_colors,
        render_alphas,
        render_normals,
        render_normals_from_depth,
        render_distort,
        render_median,
        info,
    ) = rasterization_2dgs(
        means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
        viewmats=viewmats, Ks=rKs, width=rW, height=rH, sh_degree=None,
        near_plane=0.01, far_plane=100000.0, packed=False, absgrad=False,
        render_mode="RGB+ED", distloss=training, depth_mode="expected",
    )
    rgb = render_colors[..., :3] + (1.0 - render_alphas) * bg_hi
    depth = render_colors[..., 3:4]
    normals = render_normals
    normals_d = render_normals_from_depth.reshape_as(render_normals)
    med = render_median
    if ss2x:
        rgb = F.avg_pool2d(rgb.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
        depth = F.avg_pool2d(depth.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
        render_alphas = F.avg_pool2d(render_alphas.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
        med = F.avg_pool2d(med.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
        normals = F.avg_pool2d(normals.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
        normals_d = F.avg_pool2d(normals_d.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return {
        "rgb": rgb, "depth": depth, "median_depth": med, "alpha": render_alphas,
        "normals": normals, "normals_from_depth": normals_d, "distort": render_distort, "info": info,
    }

def build_covisible_photo_target(
    tgt: ViewCamera,
    d_tgt: np.ndarray,
    tr_views: list[ViewCamera],
    tr_rgbs: dict[str, np.ndarray],
    tr_depths: dict[str, np.ndarray],
    k_nbrs: int = 4,
    collect306=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact +0.5px pixel-center multi-view geometric warp (ZERO optical flow, ZERO target GT)
    for solving unseen camera 3D material illumination embedding e_t."""
    H, W = tgt.height, tgt.width
    tc = tgt.c2w[:3, 3]
    tf = tgt.c2w[:3, 2]
    tr_c = np.stack([c.c2w[:3, 3] for c in tr_views])
    tr_f = np.stack([c.c2w[:3, 2] for c in tr_views])
    cost = np.linalg.norm(tr_c - tc[None], axis=1) + 0.30 * np.arccos(np.clip(tr_f @ tf, -1.0, 1.0))
    nbr_idx = np.argsort(cost)[:k_nbrs]

    ys, xs = np.meshgrid(np.arange(H, dtype=np.float64) + 0.5, np.arange(W, dtype=np.float64) + 0.5, indexing="ij")
    Ki = np.linalg.inv(tgt.K)
    Xc = np.stack([Ki[0, 0] * xs + Ki[0, 1] * ys + Ki[0, 2], Ki[1, 0] * xs + Ki[1, 1] * ys + Ki[1, 2], np.ones_like(xs)], axis=-1) * d_tgt[..., None]
    Xw = Xc @ tgt.c2w[:3, :3].T + tc[None, None, :]

    acc_rgb = np.zeros((H, W, 3), dtype=np.float32)
    acc_w = np.zeros((H, W, 1), dtype=np.float32)
    valid_t = np.isfinite(d_tgt) & (d_tgt > 0.08)

    for idx in nbr_idx:
        src = tr_views[int(idx)]
        d_src = tr_depths[src.name]
        Xs = Xw @ src.w2c[:3, :3].T + src.w2c[:3, 3][None, None, :]
        zs = Xs[..., 2]
        ok = valid_t & (zs > 0.08)
        uv = Xs @ src.K.T
        us = uv[..., 0] / np.where(ok, zs, 1.0)
        vs = uv[..., 1] / np.where(ok, zs, 1.0)
        in_b = ok & (us >= 2.0) & (us <= W - 2.0) & (vs >= 2.0) & (vs <= H - 2.0)
        if in_b.sum() < 1500:
            continue
        gx = ((us / W) * 2.0 - 1.0).astype(np.float32)
        gy = ((vs / H) * 2.0 - 1.0).astype(np.float32)
        grid = torch.from_numpy(np.stack([gx, gy], axis=-1)[None])
        ds_samp = F.grid_sample(torch.from_numpy(d_src[None, None]), grid, mode="bilinear", align_corners=False)[0, 0].numpy()
        rel_z = np.abs(zs - ds_samp) / np.maximum(zs, 0.1)
        g_ok = in_b & (ds_samp > 0.08) & (rel_z < 0.045)
        if g_ok.sum() < 1500:
            continue
        src_t = torch.from_numpy(tr_rgbs[src.name].transpose(2, 0, 1)[None])
        warped = F.grid_sample(src_t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).numpy()
        w_px = np.where(g_ok, np.exp(-0.5 * (rel_z / 0.02) ** 2), 0.0).astype(np.float32)[..., None] * float(np.exp(-cost[int(idx)] / 0.5))
        if collect306 is not None:
            # Keep only a sparse grid of projected evidence, not the entire warp.
            collect306[src.name] = (warped[::4, ::4].copy(), w_px[::4, ::4].copy())
        acc_rgb += w_px * warped
        acc_w += w_px

    covis_rgb = acc_rgb / np.maximum(acc_w, 1e-6)
    return covis_rgb.astype(np.float32), acc_w.astype(np.float32)

def blur2d_torch(img_bhwc: torch.Tensor, ksize: int = 9, sigma: float = 2.5) -> torch.Tensor:
    coords = torch.arange(ksize, device=img_bhwc.device, dtype=torch.float32) - (ksize - 1) / 2.0
    g1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1 = g1 / g1.sum()
    g2 = (g1[:, None] * g1[None, :])[None, None].expand(3, 1, ksize, ksize).contiguous()
    pad = ksize // 2
    x = F.pad(img_bhwc.permute(0, 3, 1, 2), (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(x, g2, groups=3).permute(0, 2, 3, 1)

def nearest306(cam, cameras, omit=()):
    origin = np.stack([s.c2w[:3, 3] for s in cameras])
    look = np.stack([s.c2w[:3, 2] for s in cameras])
    d = np.linalg.norm(origin - cam.c2w[:3, 3][None], axis=1)
    angle = np.arccos(np.clip(look @ cam.c2w[:3, 2], -1., 1.))
    cost = d + .30 * angle
    keep = np.array([i for i in range(len(cameras)) if i not in omit])
    idx = keep[np.argsort(cost[keep])[:6]]
    assert len(idx) == 6 and not set(idx).intersection(omit)
    w = np.exp(-((cost[idx] / max(float(cost[idx[0]]), .08)) ** 2))
    return idx, w / w.sum(), angle[idx]


def feature306(c, cameras, ids, w6, angles, codes, neutral, evidence, down):
    # Canonical rendering is obtained with the zero material code. No RGB
    # from camera c is used as an input. Missing neighbors leave zero mass.
    reference = neutral[::4, ::4]
    s = np.zeros_like(reference)
    w = np.zeros_like(reference[..., :1])
    for j in ids[:4]:
        item = evidence.get(cameras[j].name)
        if item is not None:
            rgb, weight = item
            s += weight * rgb
            w += weight
    # A bounded, signed color difference on matched surfaces. Avoid turning
    # holes into black samples; suppress unreliable estimates at low coverage.
    conf = np.minimum(w / .5, 1.)
    delta = (s / np.maximum(w, 1e-6) - reference).clip(-.15, .15)
    shift = (conf * delta).sum((0, 1), dtype=np.float64) / max(float(conf.sum()), .08 * w.size)
    luma = reference @ np.array([.2126, .7152, .0722], np.float32)
    rgb_mean = reference.mean((0, 1), dtype=np.float64)
    light = [luma.mean(), (luma > .82).mean(), (luma < .18).mean(),
             rgb_mean[0] - rgb_mean[1], rgb_mean[2] - rgb_mean[1]]
    pose = [float(c.c2w[:3, 2] @ down), float(w6 @ angles)]
    return np.r_[w6 @ codes[ids], shift.mean(), shift[0]-shift[1], shift[2]-shift[1], light, pose]


def ridge306(x, y):
    # Supervise 8 code residuals with just two principal coordinates of
    # neighboring codes, three covisible colors, five light and two angle terms.
    mu = x[:, :8].mean(0)
    basis = np.linalg.svd(x[:, :8] - mu, full_matrices=False)[2][:2].T
    f = np.c_[(x[:, :8] - mu) @ basis, x[:, 8:]]
    center = f.mean(0)
    scale = np.maximum(f.std(0), 1e-4)
    z = np.c_[np.ones(len(f)), ((f-center)/scale).clip(-3, 3)]
    residual = y - x[:, :8]
    penalty = .5 * len(x)
    beta = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ residual)
    radius = 1.5 * np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))
    return dict(mu=mu, basis=basis, center=center, scale=scale, beta=beta, radius=float(radius))


def correction306(model, row):
    z = np.r_[(row[:8] - model['mu']) @ model['basis'], row[8:]]
    z = ((z - model['center']) / model['scale']).clip(-3., 3.)
    delta = np.r_[1., z] @ model['beta']
    return delta * min(1., model['radius'] / max(1e-9, float(np.linalg.norm(delta))))


def fit306(cameras, photos, depths, neutral, codes):
    # Leave one camera out of appearance neighbors, never re-fit the scene.
    # The scene, calibration and centered codes remain shared across all rows.
    n = len(cameras)
    assert n == 42 and codes.shape == (n, 8)
    down = np.stack([s.c2w[:3, 1] for s in cameras]).mean(0)
    down /= max(np.linalg.norm(down), 1e-6)
    rows, trace = [], []
    for i, source in enumerate(cameras):
        c = NS(**{k: getattr(source, k) for k in ('name','K','height','width','c2w','w2c')})
        others = [v for v in cameras if v.name != c.name]
        assert len(others) == n - 1
        evidence = {}
        build_covisible_photo_target(c, neutral[c.name]['depth'], others, photos, depths, k_nbrs=5, collect306=evidence)
        assert c.name not in evidence
        def row(omit):
            ids, w, angles = nearest306(c, cameras, omit)
            return feature306(c, cameras, ids, w, angles, codes, neutral[c.name]['rgb'], evidence, down)
        ids, _, _ = nearest306(c, cameras, (i,))
        trace.append([int(j) for j in ids])
        # Row n is the normal training example. Row j also removes camera j
        # for scoring on j; only six omissions can change the neighborhood.
        a = np.tile(row((i,)), (n+1, 1))
        for j in ids:
            a[j] = row((i, int(j)))
        rows.append(a)
        if (i+1) % 7 == 0:
            print('exposure306 sources', i+1, '/', n, flush=True)
    rows = np.stack(rows)
    assert rows.shape == (42, 43, 18) and np.isfinite(rows).all()
    x = rows[:, n]
    # Diagnostic only: camera j is removed from ridge fitting and the
    # neighbor sets of all its training rows. No query data or score tuning.
    pred = np.empty_like(codes)
    for j in range(n):
        train = np.arange(n) != j
        model = ridge306(rows[train, j], codes[train])
        pred[j] = x[j,:8] + correction306(model, x[j])
    old = ((x[:,:8]-codes)**2).mean(1)
    new = ((pred-codes)**2).mean(1)
    model = ridge306(x, codes)
    audit = dict(source_count=n, frozen_scene_shared=True, source_neighbors=trace,
                 label='centered 8D source material code', ridge_per_camera=.5,
                 neighbor_code_pcs=2, covisible_neighbors=4, stride=4,
                 knn_rmse=float(np.sqrt(old.mean())), calibration_rmse=float(np.sqrt(new.mean())),
                 calibration_wins=int((new<old).sum()), feature_hash=dig(x), code_hash=dig(codes))
    print('source material RMSE', audit['knn_rmse'], '->', audit['calibration_rmse'],
          'wins', audit['calibration_wins'], flush=True)
    return model, down, audit


def apply_e6_exposure(tr_views, tr_renders, ho_views, ho_renders):
    """Exact E6 KNN per-channel affine exposure transfer using ONLY fold train views."""
    tr_gt = {c.name: c.train_rgb for c in tr_views}
    # Fit per-train-view affine (gain, bias) from canonical render -> real GT photo
    aff = {}
    for c in tr_views:
        x = tr_renders[c.name]["rgb"].astype(np.float32)
        y = tr_gt[c.name]
        g = np.zeros(3, dtype=np.float32)
        b = np.zeros(3, dtype=np.float32)
        for ch in range(3):
            xc = x[..., ch].reshape(-1); yc = y[..., ch].reshape(-1)
            xm, ym = float(xc.mean()), float(yc.mean())
            gain = float(np.clip(((xc - xm) * (yc - ym)).sum() / max(((xc - xm) ** 2).sum(), 1e-6), 0.78, 1.28))
            bias = float(np.clip(ym - gain * xm, -0.10, 0.10))
            g[ch], b[ch] = gain, bias
        aff[c.name] = (g, b)

    tc_tr = np.stack([c.c2w[:3, 3] for c in tr_views])
    tf_tr = np.stack([c.c2w[:3, 2] for c in tr_views])
    out = {}
    for c in ho_views:
        d = np.linalg.norm(tc_tr - c.c2w[:3, 3][None], axis=1)
        a = np.arccos(np.clip(tf_tr @ c.c2w[:3, 2], -1.0, 1.0))
        cost = d + 0.30 * a
        idx = np.argsort(cost)[:6]
        w = np.exp(-((cost[idx] / max(float(cost[idx[0]]), 0.08)) ** 2))
        w /= w.sum()
        g_pred = sum(w[i] * aff[tr_views[int(idx[i])].name][0] for i in range(len(idx)))
        b_pred = sum(w[i] * aff[tr_views[int(idx[i])].name][1] for i in range(len(idx)))
        x = ho_renders[c.name]["rgb"].astype(np.float32)
        out[c.name] = np.clip(x * g_pred[None, None, :] + b_pred[None, None, :], 0.0, 1.0).astype(np.float16)
    return out

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for buf in iter(lambda:f.read(4*1024*1024),b''):h.update(buf)
    return h.hexdigest()
def dig(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def run(tag):
    assert __debug__
    global PIXEL_OFFSET
    arm,kind=tag.split('_')
    assert arm=='base' and kind=='exposure306'
    PIXEL_OFFSET=.5 if kind=='center' else 0.
    f='A';steps=5000
    parent=Path('jobs')/arm
    rec=json.loads((parent/'sealed.json').read_text())
    assert rec['tag']==arm and rec['fold']=='A' and not rec['old_rgb'] and not rec['outer_gt']
    assert rec['code']==sha('run290b.py') and rec['weights']==sha(parent/'weights.npz')
    folder=Path('jobs')/tag;folder.mkdir()
    start=time.monotonic();torch.set_num_threads(2)
    print('begin',tag,flush=True)
    torch.cuda.set_per_process_memory_fraction(.26)
    ck=parent/'weights.npz';aux=folder/'depth.npz';path=folder/'pred.npz'
    meta=json.loads(Path('input.json').read_text())
    tr=meta['train'];ns=meta['names']
    assert ns==[f'{i:06d}.png' for i in (20,30,35,36,37,38,46,47)]
    assert tr==[f'{i:06d}.png' for i in range(1,51) if f'{i:06d}.png' not in ns]
    assert sorted(meta['query'])==ns and all(sorted(v)==['K','c2w','w2c'] for v in meta['query'].values())
    assert sha('A.npz')==meta['sha']=='85d9790a75273253ecdcb7d148e8205a51f5b1e92ad0486e431705f42690ca69'
    with np.load('A.npz',allow_pickle=False) as z:
        d=NS(**{k:z[k] for k in z.files if k!='field'})
    assert all(dig(v)==meta['hashes'][k] for k,v in vars(d).items()) and d.rgb.shape==(42,432,768,3)
    field=np.load('lens.npy',allow_pickle=False)
    assert dig(field)==meta['lens'] and field.shape==(432,768,2)
    device=torch.device('cuda')
    args=NS(mode=f,iterations=7500,run_to=steps,batch_size=4,sh_degree=2,feat_dim=8,num_modes=6,cam_dim=8,mip_coef=.16,seed=9601)
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    sh_offset=_detect_sh_offset(device)
    H,W=432,768
    pts=d.pts;cols=d.colors.copy()
    idx0=np.sort(np.random.default_rng(9601).choice(650917+86688,size=680000,replace=False))
    mono_seed=idx0>=650917
    assert len(cols)==len(idx0) and cols[mono_seed].max()<=1. and cols[~mono_seed].max()>2
    if arm in ('fix','omega','detail'):cols[mono_seed]*=255.
    if arm=='omega':
        assert mono_seed[d.update].all()
        pts[d.update]=d.xyz
        ok=d.replacement>0
        d.mono[ok]=d.replacement[ok]
    print('mono sampled',int(mono_seed.sum()),'color quantile 50%',np.median(cols[mono_seed]),flush=True)
    train_rgbs_np=d.rgb.astype('f')/255.
    train_views=[NS(name=k,width=W,height=H,K=d.K[i],c2w=d.cm[i],w2c=d.vm[i],train_rgb=train_rgbs_np[i]) for i,k in enumerate(tr)]
    ho_views=[NS(name=k,width=W,height=H,**{s:np.asarray(v,dtype='f') for s,v in meta['query'][k].items()}) for k in ns]
    def ten(x):return torch.from_numpy(x.astype('f',copy=False)).to(device)
    train_rgbs=ten(train_rgbs_np);base_w2cs=ten(d.vm);base_c2ws=ten(d.cm);train_Ks=ten(d.K)
    train_depth_masks=ten(d.mask);train_sky_masks=ten(d.sky);mono_depths=ten(d.mono);mono_normals=ten(d.normal)
    bg_color=torch.tensor([.96,.97,.98],device=device)



    sky_mlp=SkyEnvMLP().to(device)
    wild_net=WildMaterialAppearance(len(train_views),args.feat_dim,args.num_modes,args.cam_dim).to(device)
    with np.load(ck,allow_pickle=False) as z:
        def group(prefix):
            return {k.split('.',1)[1]:torch.from_numpy(z[k]).to(device) for k in z.files if k.startswith(prefix+'.')}
        params=group('params')
        wild_net.load_state_dict(group('wild'),strict=True)
        sky_mlp.load_state_dict(group('sky'),strict=True)
        scene_scale=float(z['scale']);scene_center=ten(z['center']);sh_offset=float(z['sh_offset'])
    assert dig(pts)==rec['geometry'] and dig(cols)==rec['seed_colors']
    for v in params.values():v.requires_grad_(False)
    wild_net.requires_grad_(False);sky_mlp.requires_grad_(False)

    # Freeze and reuse the exact geometry and SH from this run's A-only
    # base_shape301. No RGB predictions are opened. The other weights are
    # unchanged from base/weights.npz, including the learned material model.
    refit_parent = parent.parent / 'base_shape301'
    manifest = refit_parent / 'sealed.json'
    newck = refit_parent / 'refit.npz'
    manifest_sha = sha(manifest)
    assert manifest_sha == "ba41121eea527ecc95ae4fc11a68aa77aac3df2bec57306ec8af80cc39423a4e"
    refit = json.loads(manifest.read_text())
    assert refit['tag']=='base_shape301' and refit['fold']==f and refit['seed']==args.seed
    assert refit['code']=='f56d32c8fd46ebf6dd0fdae650cf33f33a4f118afb4808dc693ef72da866edb3' and refit['treatment']=='shape301'
    assert refit['parent']==sha(parent/'sealed.json') and refit['weights']==sha(ck)
    assert refit['train']==tr==refit['source_rgb_read'] and refit['names']==ns
    assert refit['inputs']==meta['sha'] and refit['lens']==dig(field)
    assert not any(refit[k] for k in ('old_rgb','old_weights','outer_gt','test_gt','submission'))
    rates={'sh0':.00125,'shN':.0000625,'means':scene_scale*2.e-6,'scales':.001,'quats':.0002,'opacities':.006}
    rng=np.random.default_rng(args.seed)
    batches=np.stack([rng.permutation(len(tr)) for i in range(8)]).reshape(-1,2)
    assert refit['order']==dig(batches) and refit['extra_steps']==len(batches)==168
    assert refit['extra_batch']==2 and refit['epochs']==8 and refit['criterion']=='MSE'
    assert refit['refit_lr']==rates and refit['refit']==sha(newck)
    with np.load(newck,allow_pickle=False) as z:
        assert set(z.files)==set(rates)
        for k in rates:
            value=z[k]
            assert value.shape==params[k].shape and value.dtype==np.float32 and np.isfinite(value).all()
            params[k].copy_(torch.from_numpy(value))
    assert len(params['means'])==refit['points']
    mip_filter_3d=compute_mip_3d_filter(params['means'],base_w2cs,train_Ks,W,H,args.mip_coef)
    torch.cuda.empty_cache()
    print('frozen shape301',refit['refit'],flush=True)
    wild_net.eval()
    sky_mlp.eval()
    e_tr_all = wild_net.centered_cam_embeds().detach()  # (M, cam_dim)
    e_zero = torch.zeros((1, args.cam_dim), device=device)

    @torch.no_grad()
    def render_single(cam: ViewCamera, e_1: torch.Tensor):
        vm = torch.from_numpy(cam.w2c.astype(np.float32)).to(device)[None]
        c2w_t = torch.from_numpy(cam.c2w.astype(np.float32)).to(device)[None]
        K_t = torch.from_numpy(cam.K.astype(np.float32)).to(device)[None]
        rays = torch.from_numpy(precompute_world_rays(cam)).to(device)[None]
        bg_m = sky_mlp(rays)
        res = render_wild_2dgs(
            params, wild_net, e_1, vm, c2w_t, K_t, cam.width, cam.height,
            sh_degree=args.sh_degree, sh_offset=sh_offset, mip_filter_3d=mip_filter_3d,
            scene_center=scene_center, scene_scale=scene_scale, bg_rgb_map=bg_m,
            training=False, ss2x=True, drop_rate=0.0,
        )
        rgb = res["rgb"][0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        med = res["median_depth"][0, ..., 0]
        exp_d = res["depth"][0, ..., 0]
        d = torch.where(med > 0.05, med, exp_d).cpu().numpy().astype(np.float32)
        return rgb, d

    print("[Eval] Rendering training views (for E6 & Parallax IBR source depths)...", flush=True)
    tr_renders_can = {}
    tr_depths = {}
    import cv2
    cv2.setNumThreads(1)
    raw_tr=train_rgbs_np
    if kind in ('pinhole','center'):
        xy=np.stack(np.meshgrid(np.arange(768),np.arange(432)),axis=-1).astype('f')
        grid=xy-field
        # Invert the measurement mapping in the same units as the renderer.
        for _ in range(3):
            grid=xy-cv2.remap(field,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        raw_tr=np.stack([cv2.remap(r,grid,None,cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE).clip(0.,1.) for r in train_rgbs_np])
    tr_rgbs_map={c.name:r for c,r in zip(train_views,raw_tr)}
    for vi, c in enumerate(train_views):
        rgb_c, neutral_depth = render_single(c, e_zero)
        _, d_c = render_single(c, e_tr_all[vi : vi + 1])
        tr_renders_can[c.name] = {"rgb": rgb_c, "depth": neutral_depth}
        tr_depths[c.name] = d_c

    tc_tr = np.stack([c.c2w[:3, 3] for c in train_views])
    tf_tr = np.stack([c.c2w[:3, 2] for c in train_views])

    source_codes = e_tr_all.cpu().numpy().astype(np.float64)
    prior_model, down, audit306 = fit306(
        train_views, tr_rgbs_map, tr_depths, tr_renders_can, source_codes)
    learned = folder / 'prior306.npz'
    with learned.open('xb') as fp:
        np.savez(fp, **prior_model, down=down)
    assumed = {}
    ho_can_renders = {}
    pred_knn, pred_covis, ho_depths = {}, {}, {}
    for c in ho_views:
        d = np.linalg.norm(tc_tr - c.c2w[:3, 3][None], axis=1)
        a = np.arccos(np.clip(tf_tr @ c.c2w[:3, 2], -1.0, 1.0))
        cost = d + 0.30 * a
        idx6 = np.argsort(cost)[:6]
        w6 = np.exp(-((cost[idx6] / max(float(cost[idx6[0]]), 0.08)) ** 2))
        w6 /= w6.sum()
        w6_t = torch.from_numpy(w6.astype(np.float32)).to(device)[:, None]
        e_knn = (w6_t * e_tr_all[idx6]).sum(dim=0, keepdim=True)

        rgb_0, _ = render_single(c, e_zero)
        ho_can_renders[c.name] = {"rgb": rgb_0}
        rgb_k, d_k = render_single(c, e_knn)
        pred_knn[c.name] = rgb_k
        ho_depths[c.name] = d_k

        # Leak-free Co-Visible 3D Illumination Lock (40 steps on 8-dim e_t, zero target GT!)
        evidence = {}
        covis_rgb, covis_w = build_covisible_photo_target(
            c, d_k, train_views, tr_rgbs_map, tr_depths, k_nbrs=4, collect306=evidence)
        ids, weights6, angles6 = nearest306(c, train_views)
        assert np.array_equal(ids,idx6) and np.allclose(weights6,w6)
        row = feature306(c, train_views, ids, weights6, angles6, source_codes, rgb_0, evidence, down)
        correction = correction306(prior_model, row)
        assert np.isfinite(correction).all()
        e_prior = e_knn + ten(correction[None])
        assumed[c.name] = dict(code_shift_rms=float(np.sqrt((correction**2).mean())),
                               neighbors=ids.tolist(), has_coverage=bool((covis_w > .05).mean() > .08))
        if float((covis_w > 0.05).mean()) > 0.08:
            e_opt = torch.nn.Parameter(e_prior.clone())
            opt_e = torch.optim.Adam([e_opt], lr=0.025)
            vm = torch.from_numpy(c.w2c.astype(np.float32)).to(device)[None]
            c2w_t = torch.from_numpy(c.c2w.astype(np.float32)).to(device)[None]
            K_t = torch.from_numpy(c.K.astype(np.float32)).to(device)[None]
            rays = torch.from_numpy(precompute_world_rays(c)).to(device)[None]
            with torch.no_grad():
                bg_m = sky_mlp(rays)
                cov_t = blur2d_torch(torch.from_numpy(covis_rgb[None]).to(device))
                w_t = torch.from_numpy(np.minimum(covis_w / 0.5, 1.0)[None]).to(device)
                w_sum = w_t.sum().clamp_min(1.0)
            for _ in range(2 if arm=="probe" else 40):
                res_e = render_wild_2dgs(
                    params, wild_net, e_opt, vm, c2w_t, K_t, c.width, c.height,
                    sh_degree=args.sh_degree, sh_offset=sh_offset, mip_filter_3d=mip_filter_3d,
                    scene_center=scene_center, scene_scale=scene_scale, bg_rgb_map=bg_m,
                    training=False, ss2x=False, drop_rate=0.0,
                )
                ren_blur = blur2d_torch(res_e["rgb"].clamp(0.0, 1.0))
                l_photo = ((ren_blur - cov_t).abs().mean(dim=-1, keepdim=True) * w_t).sum() / w_sum
                l_reg = 0.08 * (e_opt - e_prior).pow(2).mean()
                loss_e = l_photo + l_reg
                opt_e.zero_grad(set_to_none=True)
                loss_e.backward()
                opt_e.step()
            rgb_cv, _ = render_single(c, e_opt.detach())
            pred_covis[c.name] = rgb_cv
        else:
            pred_covis[c.name], _ = render_single(c, e_prior)

    pred_e6 = {k: v.astype(np.float32) for k, v in apply_e6_exposure(train_views, tr_renders_can, ho_views, ho_can_renders).items()}

    # Apply standard 3-neighbor Parallax IBR (lf=0.25, hf=0.65, s=1.5) onto Wild-CoVis-Lock
    tr_rgbs_t = {c.name: torch.from_numpy(tr_rgbs_map[c.name].transpose(2, 0, 1)[None]).to(device) for c in train_views}
    pred_covis_ibr = {}
    for c in ho_views:
        ibr_img, w_map = run_parallax_ibr_view(c, pred_covis[c.name], ho_depths[c.name], train_views, tr_rgbs_t, tr_depths, device, k_neighbors=3)
        conf = 1.0 - np.exp(-w_map / 0.5)
        b = pred_covis[c.name]
        b_lo = gaussian_filter(b, sigma=(1.5, 1.5, 0.0))
        ib_lo = gaussian_filter(ibr_img, sigma=(1.5, 1.5, 0.0))
        lo = (1.0 - 0.25 * conf) * b_lo + (0.25 * conf) * ib_lo
        hi = (1.0 - 0.65 * conf) * (b - b_lo) + (0.65 * conf) * (ibr_img - ib_lo)
        pred_covis_ibr[c.name] = np.clip(lo + hi, 0.0, 1.0).astype(np.float32)
    import cv2 as cv
    cv.setNumThreads(1)
    coords=np.stack(np.meshgrid(np.arange(768),np.arange(432)),-1).astype('f')+field
    values={}
    for k,imgs in [('raw',pred_knn),('e6',pred_e6),('covis',pred_covis),('ibr',pred_covis_ibr)]:
        a=np.stack([imgs[n] for n in ns])
        assert np.isfinite(a).all()
        values[k]=float_to_uint8(a)
        aligned=np.stack([cv.remap(x,coords,None,cv.INTER_LANCZOS4,borderMode=cv.BORDER_REPLICATE) for x in a])
        values[k+'lens']=float_to_uint8(aligned)
    with path.open('xb') as h:np.savez_compressed(h,**values)
    with aux.open('xb') as h:np.savez(h,depth=np.stack([ho_depths[n] for n in ns]))


    pred=values['ibrlens']
    assert pred.shape==(8,432,768,3) and pred.dtype==np.uint8
    summary=dict(refit=sha(newck),refit_lr=rates,extra_steps=len(batches),extra_batch=2,epochs=8,criterion='MSE',order=dig(batches),parent=sha(parent/'sealed.json'),treatment=kind,tag=tag,fold='A',train=tr,names=ns,seed=args.seed,arm=arm,steps=steps,
        raw_rgb=dig((train_rgbs_np*255.).round().astype(np.uint8)),inputs=sha('A.npz'),params=vars(args),lens=dig(field),geometry=dig(pts),seed_colors=dig(cols),
        old_rgb=False,old_weights=False,outer_gt=False,test_gt=False,submission=0,source_rgb_read=tr,
        code=sha(__file__),weights=sha(ck),depth=sha(aux),predictions=sha(path),outputs={k:dig(v) for k,v in values.items()},
        seconds=time.monotonic()-start,peak_mib=round(torch.cuda.max_memory_allocated()/1048576,1),points=len(params['means']))
    with (folder/'score_input.npz').open('xb') as fp:np.savez_compressed(fp,raw=values['raw'],covis=values['covis'],ibr=values['ibr'],ibrlens=pred)
    assert summary['refit']==refit['refit']
    summary.update(embedding_steps=40, covis_render_scale=1, control_render_scale=1,
                   exposure306=audit306, prior306=sha(learned), inferred_priors=assumed,
                   refit_parent=manifest_sha, refit_path=str(newck), refit_reused=True,
                   new_refit_steps=0, raw_matches_shape301=summary['outputs']['raw']==refit['outputs']['raw'],
                   material_loss='shape301 L1, original zero-filled blur, ridge-calibrated prior 0.08')
    summary['compact']=sha(folder/'score_input.npz')
    tmp=folder/'sealed.tmp'
    tmp.write_text(json.dumps(summary,indent=2))
    tmp.rename(folder/'sealed.json')
    print('sealed',tag,summary['seconds'],summary['peak_mib'],flush=True)

if __name__=='__main__':run(sys.argv[1])
