#!/usr/bin/env python3
"""
Full-50 (Zero Test GT!) 3-Model Diverse Ensemble Trainer on RTX 4090:
  1. f50_2dgs_sharp : Wild-2DGS + Mip-Splatting + VGGT/DA3 Dual Depth + MV-Warp + lpips_w=0.090 (6000 steps)
  2. f50_2dgs_psnr  : Wild-2DGS + Mip-Splatting + VGGT/DA3 Dual Depth + MV-Warp + lpips_w=0.045 + MSE tail (6000 steps)
  3. f50_3dgs_vol   : Volumetric Wild-3DGS-AA + VGGT/DA3 Dual Depth + MV-Warp + lpips_w=0.095 (5500 steps)

All 3 models train strictly on the 50 training photos and render the 20 Test views (rawlens, covislens, ibrlens).
"""
import os, sys, json, math, time, gc
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation, Slerp
import torch
import torch.nn.functional as F
import lpips
from gsplat import DefaultStrategy

ROOT = Path("/root/autodl-tmp/cv26_a290")
OUT_DIR = ROOT / "ag_difix"
os.chdir(ROOT)
for p in [ROOT, ROOT / "pkg", ROOT / "aux291", ROOT / "extra292", ROOT / "ff/wave1"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import train342 as t2d
import vol308 as t3d

DEVICE = torch.device("cuda")
H, W = 432, 768
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def fit306_any_n(cameras, photos, depths, neutral, codes):
    """Exact replica of train342.fit306 supporting N=50 training cameras (no hardcoded N=42 assert)."""
    n = len(cameras)
    assert n >= 20 and codes.shape == (n, 8)
    down = np.stack([s.c2w[:3, 1] for s in cameras]).mean(0)
    down /= max(np.linalg.norm(down), 1e-6)
    rows = []
    for i, source in enumerate(cameras):
        c = NS(**{k: getattr(source, k) for k in ("name", "K", "height", "width", "c2w", "w2c")})
        others = [v for v in cameras if v.name != c.name]
        evidence = {}
        t2d.build_covisible_photo_target(c, neutral[c.name]["depth"], others, photos, depths, k_nbrs=5, collect306=evidence)
        ids, w, angles = t2d.nearest306(c, cameras, (i,))
        row = t2d.feature306(c, cameras, ids, w, angles, codes, neutral[c.name]["rgb"], evidence, down)
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"  exposure306 sources {i+1}/{n}", flush=True)
    x = np.stack(rows)
    assert x.shape == (n, 18) and np.isfinite(x).all()
    model = t2d.ridge306(x, codes)
    return model, down


def build_init_cloud(d, rng):
    """Build 800k dense metric 3D points: 277k COLMAP MVS + 350k VGGT-1B + 173k dual-depth unprojection."""
    pts_mvs = d["pts_mvs"].astype(np.float32)
    cols_mvs = d["cols_mvs"].astype(np.float32)
    v_pts = d["vggt_pts"].astype(np.float32)
    v_cols = d["vggt_cols"].astype(np.float32)
    sel_v = rng.choice(len(v_pts), size=min(350000, len(v_pts)), replace=False)
    pts_list = [pts_mvs, v_pts[sel_v]]
    cols_list = [cols_mvs, v_cols[sel_v]]

    # Fill remaining to 800k from high-consensus dual depth unprojection
    need = max(0, 800000 - len(pts_mvs) - len(sel_v))
    if need > 0:
        z_dual = 0.5 * (d["vggt_depths"].astype(np.float32) + d["da3_depths"].astype(np.float32))
        rel = np.abs(d["vggt_depths"].astype(np.float32) - d["da3_depths"].astype(np.float32)) / np.maximum(z_dual, 1e-4)
        mask = (rel < 0.04) & (d["sky"].astype(np.float32) < 0.5) & (z_dual > 0.25) & (z_dual < 40.0)
        ii, vv, uu = np.where(mask[:, ::4, ::4])
        vv *= 4; uu *= 4
        if len(ii) > need:
            sel_u = rng.choice(len(ii), size=need, replace=False)
            ii, vv, uu = ii[sel_u], vv[sel_u], uu[sel_u]
        lens = d["lens"].astype(np.float32)
        pix = np.stack([uu + 0.5, vv + 0.5], axis=-1) + lens[vv, uu]
        ray = np.einsum("nij,nj->ni", np.linalg.inv(d["K"].astype(np.float32))[ii], np.c_[pix, np.ones(len(ii))])
        p_unp = np.einsum("nij,nj->ni", d["cm"].astype(np.float32)[ii, :3, :3], ray * z_dual[ii, vv, uu, None]) + d["cm"].astype(np.float32)[ii, :3, 3]
        c_unp = d["rgb"][ii, vv, uu].astype(np.float32)
        pts_list.append(p_unp.astype(np.float32))
        cols_list.append(c_unp.astype(np.float32))

    pts = np.concatenate(pts_list, axis=0)
    cols = np.clip(np.concatenate(cols_list, axis=0), 0.0, 255.0)
    return pts, cols


def train_one_model(d, cfg):
    t0 = time.monotonic()
    name = cfg["name"]
    kind = cfg["kind"]  # "2dgs" or "3dgs"
    steps = cfg["steps"]
    iters = cfg["iterations"]
    lpips_w = cfg["lpips_w"]
    mse_w = cfg["mse_w"]
    seed = cfg["seed"]
    out_npz = OUT_DIR / f"{name}_test20.npz"
    if out_npz.exists():
        print(f"[{name}] Already exists at {out_npz}, skipping.", flush=True)
        return

    print(f"\n=== Starting Full-50 Model: {name} ({kind}, {steps}/{iters} steps, lpips={lpips_w}, mse={mse_w}, seed={seed}) ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_names = list(d["tr_names"])
    te_names = list(d["te_names"])
    N = len(tr_names)
    field = d["lens"].astype(np.float32)
    rgbs_np = d["rgb"].astype(np.float32) / 255.0
    Ks_np = d["K"].astype(np.float32)
    cms_np = d["cm"].astype(np.float32)
    vms_np = d["vm"].astype(np.float32)
    sky_np = d["sky"].astype(np.float32)

    zv = d["vggt_depths"].astype(np.float32)
    zd = d["da3_depths"].astype(np.float32)
    z_dual = 0.5 * (zv + zd)
    z_rel = np.abs(zv - zd) / np.maximum(z_dual, 1e-4)
    z_cons = np.exp(-0.5 * (z_rel / 0.04) ** 2) * (z_dual > 0.2) * (z_dual < 60.0) * (sky_np < 0.5)

    pts, cols = build_init_cloud(d, rng)
    print(f"[{name}] Init N={len(pts)} pts, dual_cons_mean={z_cons.mean():.3f}, lens_max={np.abs(field).max():.4f}", flush=True)

    train_views = [NS(name=tr_names[i], width=W, height=H, K=Ks_np[i], c2w=cms_np[i], w2c=vms_np[i], train_rgb=rgbs_np[i]) for i in range(N)]
    te_views = [NS(name=te_names[i], width=W, height=H, K=d["te_K"][i].astype(np.float32), c2w=d["te_cm"][i].astype(np.float32), w2c=d["te_vm"][i].astype(np.float32)) for i in range(len(te_names))]

    ten = lambda x: torch.from_numpy(x.astype(np.float32, copy=False)).to(DEVICE)
    train_rgbs = ten(rgbs_np)
    base_w2cs = ten(vms_np)
    base_c2ws = ten(cms_np)
    train_Ks = ten(Ks_np)
    train_sky_masks = ten(sky_np)
    dual_depths = ten(z_dual)
    dual_weights = ten(z_cons)

    # Virtual camera pool (220 pairs across all 50 training cameras!)
    pos = cms_np[:, :3, 3]; fwd = cms_np[:, :3, 2]; pairs = []
    for i in range(N):
        dp = np.linalg.norm(pos - pos[i:i + 1], axis=1)
        da = np.degrees(np.arccos(np.clip(fwd @ fwd[i], -1.0, 1.0)))
        for j in range(i + 1, N):
            if dp[j] < 0.85 and da[j] < 24.0:
                pairs.append((i, j))
    vpool = []
    for _ in range(220):
        i, j = pairs[int(rng.integers(len(pairs)))]
        t = float(rng.uniform(0.20, 0.80))
        c2w = np.eye(4, dtype=np.float32)
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([cms_np[i, :3, :3], cms_np[j, :3, :3]])))
        c2w[:3, :3] = slerp([t]).as_matrix()[0].astype(np.float32)
        c2w[:3, 3] = ((1.0 - t) * cms_np[i, :3, 3] + t * cms_np[j, :3, 3]).astype(np.float32)
        w2c = np.linalg.inv(c2w).astype(np.float32)
        Kv = ((1.0 - t) * Ks_np[i] + t * Ks_np[j]).astype(np.float32)
        raysv = t2d.precompute_world_rays(NS(K=Kv, c2w=c2w, width=W, height=H))
        vpool.append((i, j, t, ten(Kv)[None], ten(c2w)[None], ten(w2c)[None], ten(raysv)[None]))
    print(f"[{name}] Virtual pool: {len(pairs)} train pairs -> {len(vpool)} virtual cameras", flush=True)

    # Setup model parameters & renderer
    sh_degree = 3 if kind == "2dgs" else 2
    mip_coef = 0.16 if kind == "2dgs" else 0.0
    batch_size = 3
    feat_dim, num_modes, cam_dim = 8, 6, 8
    sh_offset = t2d._detect_sh_offset(DEVICE)
    raw_params = t2d.initialize_parameters(pts, cols, sh_degree=sh_degree, initial_opacity=0.1)
    params = {k: torch.nn.Parameter(v.detach().to(DEVICE)) for k, v in raw_params.items()}
    params["feat"] = torch.nn.Parameter(0.02 * torch.randn((len(params["means"]), feat_dim), device=DEVICE, dtype=torch.float32))

    scene_scale = t2d.compute_scene_scale(train_views)
    scene_center = params["means"].detach().median(dim=0).values
    bs_scale = float(batch_size) ** 0.35

    train_rays = torch.from_numpy(np.stack([t2d.precompute_world_rays(c) for c in train_views], axis=0)).to(DEVICE)
    sky_mlp = t2d.SkyEnvMLP().to(DEVICE)
    wild_net = t2d.WildMaterialAppearance(N, feat_dim, num_modes, cam_dim).to(DEVICE)
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval().requires_grad_(False)

    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale * bs_scale),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3 * bs_scale),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3 * bs_scale),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2 * bs_scale),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3 * bs_scale),
        "shN": torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0 * bs_scale),
        "feat": torch.optim.Adam([params["feat"]], lr=2.5e-3 * bs_scale),
    }
    uv_param = torch.nn.Parameter(torch.zeros(N, 2, 2, 3, device=DEVICE))
    nuisance = torch.optim.Adam([uv_param], lr=0.012)
    norm_t = ten(np.array([2.0 / W, 2.0 / H]))
    aux_opt = torch.optim.Adam([
        {"params": list(sky_mlp.parameters()), "lr": 3e-3},
        {"params": [wild_net.cam_embeds], "lr": 2.0e-3},
        {"params": list(wild_net.mat_mlp.parameters()) + list(wild_net.cam_mlp.parameters()), "lr": 1.2e-3},
    ])

    max_gaussians = 1_900_000 if kind == "2dgs" else 1_650_000
    refine_stop = int((0.55 if kind == "2dgs" else 0.62) * iters)
    key_grad = "gradient_2dgs" if kind == "2dgs" else "means2d"
    strategy = DefaultStrategy(
        prune_opa=0.005, grow_grad2d=0.00018, grow_scale3d=0.01,
        prune_scale3d=0.5, refine_start_iter=500, refine_stop_iter=refine_stop,
        refine_every=100, reset_every=1800, absgrad=False, key_for_gradient=key_grad, verbose=False,
    )
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)
    render_fn = t2d.render_wild_2dgs if kind == "2dgs" else t3d.render_wild_2dgs

    mip_filter_3d = t2d.compute_mip_3d_filter(params["means"].detach(), base_w2cs, train_Ks, W, H, mip_coef) if mip_coef > 0 else None
    lr_init = 1.6e-4 * scene_scale * bs_scale
    lr_final = lr_init * 0.005
    mse_start_step = int(round(0.70 * iters))

    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    xy = np.stack((xx + 0.5, yy + 0.5), -1)
    grid = torch.as_tensor((xy + field) * 2.0 / np.array([W, H], dtype=np.float32) - 1.0, device=DEVICE)[None]
    f_t = ten(field)
    flow_nchw = f_t.permute(2, 0, 1)[None]
    pin_px = torch.as_tensor(xy, device=DEVICE) + f_t
    tr_gt_nchw = train_rgbs.permute(0, 3, 1, 2).contiguous()

    for step in range(1, steps + 1):
        if mip_coef > 0 and (step % 200 == 1 or mip_filter_3d is None or mip_filter_3d.shape[0] != len(params["means"])):
            mip_filter_3d = t2d.compute_mip_3d_filter(params["means"].detach(), base_w2cs, train_Ks, W, H, mip_coef)

        frac = min(step / float(iters), 1.0)
        cur_lr = math.exp(math.log(lr_init) * (1.0 - frac) + math.log(lr_final) * frac)
        if step > refine_stop:
            cur_lr *= 0.25
        optimizers["means"].param_groups[0]["lr"] = cur_lr

        active_sh = min(sh_degree, step // 1000)
        drop_rate = t2d.compute_drop_rate_v5(step, iters, 0.18, 0.72)

        idx_np = rng.choice(N, size=batch_size, replace=False)
        idx = torch.from_numpy(idx_np).to(DEVICE)
        gt_rgb = train_rgbs[idx]
        bg_map = sky_mlp(train_rays[idx])
        use_ss2x = step >= 1800
        e_batch = wild_net.centered_cam_embeds()[idx] if step >= 350 else torch.zeros((batch_size, cam_dim), device=DEVICE)

        out = render_fn(
            params, wild_net, e_batch, base_w2cs[idx], base_c2ws[idx], train_Ks[idx], W, H,
            sh_degree=active_sh, sh_offset=sh_offset, mip_filter_3d=mip_filter_3d,
            scene_center=scene_center, scene_scale=scene_scale, bg_rgb_map=bg_map,
            training=True, ss2x=use_ss2x, drop_rate=drop_rate,
        )
        info = out["info"]
        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)

        g = grid.expand(len(idx), -1, -1, -1)
        if step >= 1050 and kind == "2dgs":
            small = 0.6 * uv_param.tanh()
            rel = small - small.mean(0, keepdim=True)
            g = g + norm_t * F.interpolate(rel[idx], size=(H, W), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        pred_rgb = F.grid_sample(out["rgb"].permute(0, 3, 1, 2), g, mode="bicubic", padding_mode="reflection", align_corners=False).permute(0, 2, 3, 1).clamp(0.0, 1.0)
        pred_nchw = pred_rgb.permute(0, 3, 1, 2)
        gt_nchw = gt_rgb.permute(0, 3, 1, 2)

        loss = 0.75 * F.l1_loss(pred_rgb, gt_rgb) + 0.25 * (1.0 - t2d.torch_ssim(pred_nchw, gt_nchw))
        if step >= 1000:
            loss = loss + lpips_w * lpips_net(pred_nchw, gt_nchw, normalize=True).mean()
        if mse_w > 0.0 and step >= mse_start_step:
            loss = loss + mse_w * F.mse_loss(pred_rgb, gt_rgb)

        if step >= 800:
            d_ren_s = F.grid_sample(out["depth"].permute(0, 3, 1, 2), g, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
            a_ren_s = F.grid_sample(out["alpha"].permute(0, 3, 1, 2), g, mode="bilinear", padding_mode="border", align_corners=False)[:, 0].detach()
            dw_m = dual_weights[idx] * (a_ren_s > 0.5).float()
            if dw_m.sum() > 256:
                d_log_diff = torch.log(d_ren_s.clamp_min(0.08)) - torch.log(dual_depths[idx].clamp_min(0.08))
                d_shift = (d_log_diff.detach() * dw_m).flatten(1).sum(1) / dw_m.flatten(1).sum(1).clamp_min(100.0)
                l_dual_d = (F.smooth_l1_loss(d_log_diff - d_shift.view(-1, 1, 1), torch.zeros_like(d_log_diff), beta=0.05, reduction="none") * dw_m).sum() / dw_m.sum().clamp_min(100.0)
                loss = loss + (0.075 * (1.0 - 0.35 * frac)) * l_dual_d

            if kind == "2dgs":
                n_ren = F.normalize(out["normals"], dim=-1, eps=1e-6)
                n_surf = F.normalize(out["normals_from_depth"], dim=-1, eps=1e-6)
                w_a = out["alpha"][..., 0].detach()
                loss = loss + 0.04 * (((1.0 - (n_ren * n_surf).sum(dim=-1)).clamp_min(0.0) * w_a).sum() / w_a.sum().clamp_min(1.0))

        if kind == "2dgs" and step >= 1200 and out.get("distort") is not None:
            loss = loss + 0.008 * out["distort"].mean()

        sky_m = train_sky_masks[idx]
        if sky_m.sum() > 32:
            loss = loss + 0.02 * ((out["alpha"][..., 0] * sky_m).sum() / sky_m.sum().clamp_min(1.0))

        loss = (
            loss
            + 0.0005 * torch.sigmoid(params["opacities"]).mean()
            + 0.006 * params["shN"].pow(2).mean()
            + 0.002 * params["feat"].pow(2).mean()
            + 0.004 * wild_net.centered_cam_embeds().pow(2).mean()
        )
        if step >= 1050 and kind == "2dgs":
            loss = loss + 0.006 * rel[idx].square().mean()

        loss.backward()

        # Virtual-view Multi-View Real-Photo Consistency every 3rd step after step 1200!
        if step >= 1200 and step % 3 == 0:
            vi, vj, vt, Kv, cmv, w2cv, raysv = vpool[int(rng.integers(len(vpool)))]
            ev = ((1.0 - vt) * wild_net.centered_cam_embeds()[vi:vi + 1] + vt * wild_net.centered_cam_embeds()[vj:vj + 1]).detach()
            bgv = sky_mlp(raysv).detach()
            ov = render_fn(
                params, wild_net, ev, w2cv, cmv, Kv, W, H,
                sh_degree=active_sh, sh_offset=sh_offset, mip_filter_3d=mip_filter_3d,
                scene_center=scene_center, scene_scale=scene_scale, bg_rgb_map=bgv,
                training=True, ss2x=False, drop_rate=drop_rate,
            )
            pv = F.grid_sample(ov["rgb"].permute(0, 3, 1, 2), grid, mode="bicubic", padding_mode="reflection", align_corners=False)[0].permute(1, 2, 0).clamp(0.0, 1.0)
            with torch.no_grad():
                dv = F.grid_sample(ov["depth"].permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
                rc = F.pad(pin_px, (0, 1), value=1.0) @ torch.linalg.inv(Kv[0]).T
                pw = (rc * dv[..., None]) @ cmv[0, :3, :3].T + cmv[0, :3, 3]
                wr, wv = [], []
                for si in (vi, vj):
                    ps = pw @ base_w2cs[si, :3, :3].T + base_w2cs[si, :3, 3]
                    ds = ps[..., 2]; q = ps @ train_Ks[si].T; pins = q[..., :2] / ds[..., None].clamp_min(0.05)
                    uv = pins
                    for _ in range(2):
                        gu = torch.stack([(uv[..., 0] / W) * 2 - 1, (uv[..., 1] / H) * 2 - 1], -1)[None]
                        uv = pins - F.grid_sample(flow_nchw, gu, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
                    gu = torch.stack([(uv[..., 0] / W) * 2 - 1, (uv[..., 1] / H) * 2 - 1], -1)[None]
                    dz = F.grid_sample(dual_depths[si:si + 1, None], gu, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
                    ok = (dv > 0.15) & (ds > 0.15) & (dz > 0.15) & (((dz - ds).abs() / ds.clamp_min(0.05)) < 0.035) & (uv[..., 0] > 2) & (uv[..., 0] < W - 2) & (uv[..., 1] > 2) & (uv[..., 1] < H - 2)
                    rs = F.grid_sample(tr_gt_nchw[si:si + 1], gu, mode="bicubic", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).clamp(0.0, 1.0)
                    wr.append(rs); wv.append(ok)
                mk = (wv[0] & wv[1] & ((wr[0] - wr[1]).abs().mean(-1) < 0.045)).float()
                tgt = (1.0 - vt) * wr[0] + vt * wr[1]
            if mk.mean().item() > 0.05:
                lmv = ((pv - tgt).abs().mean(-1) * mk).sum() / mk.sum().clamp_min(1.0)
                (0.28 * lmv).backward()

        if step >= 1050 and kind == "2dgs":
            nuisance.step(); nuisance.zero_grad(set_to_none=True)
        for opt in optimizers.values():
            opt.step(); opt.zero_grad(set_to_none=True)
        aux_opt.step(); aux_opt.zero_grad(set_to_none=True)

        if step <= refine_stop:
            strategy.grow_grad2d = 1e9 if len(params["means"]) >= max_gaussians else 0.00018
            strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=False)
            if mip_coef > 0 and mip_filter_3d.shape[0] != len(params["means"]):
                mip_filter_3d = t2d.compute_mip_3d_filter(params["means"].detach(), base_w2cs, train_Ks, W, H, mip_coef)

        if step % 500 == 0 or step in (1, 50, steps):
            ips = step / max(time.monotonic() - t0, 1e-6)
            erms = float(wild_net.centered_cam_embeds().detach().pow(2).mean().sqrt().item())
            print(f"[{name}] step={step:5d}/{steps} loss={loss.item():.5f} N={len(params['means']):7d} sh={active_sh} drop={drop_rate:.2f} erms={erms:.3f} ips={ips:.1f} ({time.monotonic()-t0:.0f}s)", flush=True)

    # Render Test20 with prior306 + 40-step Co-Visible Exposure Lock + Parallax IBR + calibrated lens_full!
    mip_filter_3d = t2d.compute_mip_3d_filter(params["means"].detach(), base_w2cs, train_Ks, W, H, mip_coef) if mip_coef > 0 else None
    for v in params.values(): v.requires_grad_(False)
    wild_net.requires_grad_(False); sky_mlp.requires_grad_(False)
    del optimizers, aux_opt, lpips_net
    torch.cuda.empty_cache()
    wild_net.eval(); sky_mlp.eval()
    e_tr_all = wild_net.centered_cam_embeds().detach()
    e_zero = torch.zeros((1, cam_dim), device=DEVICE)

    @torch.no_grad()
    def render_single(cam, e_vec):
        vm = torch.from_numpy(cam.w2c.astype(np.float32)).to(DEVICE)[None]
        c2w_t = torch.from_numpy(cam.c2w.astype(np.float32)).to(DEVICE)[None]
        K_t = torch.from_numpy(cam.K.astype(np.float32)).to(DEVICE)[None]
        rays = torch.from_numpy(t2d.precompute_world_rays(cam)).to(DEVICE)[None]
        bg_m = sky_mlp(rays)
        res = render_fn(
            params, wild_net, e_vec, vm, c2w_t, K_t, W, H,
            sh_degree=sh_degree, sh_offset=sh_offset, mip_filter_3d=mip_filter_3d,
            scene_center=scene_center, scene_scale=scene_scale, bg_rgb_map=bg_m,
            training=False, ss2x=True, drop_rate=0.0,
        )
        return res["rgb"][0].clamp(0.0, 1.0).cpu().numpy(), res["depth"][0, ..., 0].cpu().numpy()

    print(f"[{name}] Rendering 50 train views for prior306 & IBR...", flush=True)
    tr_renders_can, tr_depths, tr_rgbs_map = {}, {}, {}
    for i, c in enumerate(train_views):
        r_can, d_can = render_single(c, e_zero)
        tr_renders_can[c.name] = {"rgb": r_can, "depth": d_can}
        tr_depths[c.name] = d_can
        tr_rgbs_map[c.name] = c.train_rgb

    source_codes = e_tr_all.cpu().numpy().astype(np.float64)
    prior_model, down = fit306_any_n(train_views, tr_rgbs_map, tr_depths, tr_renders_can, source_codes)

    tc_tr = np.stack([c.c2w[:3, 3] for c in train_views])
    tf_tr = np.stack([c.c2w[:3, 2] for c in train_views])
    pred_knn, pred_covis, te_depths = {}, {}, {}

    print(f"[{name}] Rendering 20 Test views with Co-Visible 3D Exposure Lock...", flush=True)
    for c in te_views:
        dist = np.linalg.norm(tc_tr - c.c2w[:3, 3][None], axis=1)
        ang = np.arccos(np.clip(tf_tr @ c.c2w[:3, 2], -1.0, 1.0))
        cost = dist + 0.30 * ang
        idx6 = np.argsort(cost)[:6]
        w6 = np.exp(-((cost[idx6] / max(float(cost[idx6[0]]), 0.08)) ** 2))
        w6 /= w6.sum()
        w6_t = torch.from_numpy(w6.astype(np.float32)).to(DEVICE)[:, None]
        e_knn = (w6_t * e_tr_all[idx6]).sum(dim=0, keepdim=True)

        rgb_0, _ = render_single(c, e_zero)
        rgb_k, d_k = render_single(c, e_knn)
        pred_knn[c.name] = rgb_k
        te_depths[c.name] = d_k

        evidence = {}
        covis_rgb, covis_w = t2d.build_covisible_photo_target(c, d_k, train_views, tr_rgbs_map, tr_depths, k_nbrs=4, collect306=evidence)
        ids, weights6, angles6 = t2d.nearest306(c, train_views)
        row = t2d.feature306(c, train_views, ids, weights6, angles6, source_codes, rgb_0, evidence, down)
        corr = t2d.correction306(prior_model, row)
        e_prior = e_knn + ten(corr[None])
        if float((covis_w > 0.05).mean()) > 0.08:
            e_opt = torch.nn.Parameter(e_prior.clone())
            opt_e = torch.optim.Adam([e_opt], lr=0.025)
            vm = torch.from_numpy(c.w2c.astype(np.float32)).to(DEVICE)[None]
            c2w_t = torch.from_numpy(c.c2w.astype(np.float32)).to(DEVICE)[None]
            K_t = torch.from_numpy(c.K.astype(np.float32)).to(DEVICE)[None]
            rays = torch.from_numpy(t2d.precompute_world_rays(c)).to(DEVICE)[None]
            with torch.no_grad():
                bg_m = sky_mlp(rays)
                cov_t, support, mass, w_t, w_sum, _ = t2d.observations304(ten(covis_rgb[None]), ten(covis_w[None]))
            for _ in range(40):
                res_e = render_fn(
                    params, wild_net, e_opt, vm, c2w_t, K_t, W, H,
                    sh_degree=sh_degree, sh_offset=sh_offset, mip_filter_3d=mip_filter_3d,
                    scene_center=scene_center, scene_scale=scene_scale, bg_rgb_map=bg_m,
                    training=False, ss2x=False, drop_rate=0.0,
                )
                ren_blur = t2d.matched_support304(res_e["rgb"].clamp(0.0, 1.0), support, mass)
                l_photo = ((ren_blur - cov_t).abs().mean(dim=-1, keepdim=True) * w_t).sum() / w_sum
                l_reg = 0.08 * (e_opt - e_prior).pow(2).mean()
                opt_e.zero_grad(set_to_none=True)
                (l_photo + l_reg).backward()
                opt_e.step()
            pred_covis[c.name], _ = render_single(c, e_opt.detach())
        else:
            pred_covis[c.name], _ = render_single(c, e_prior)

    tr_rgbs_t = {c.name: torch.from_numpy(tr_rgbs_map[c.name].transpose(2, 0, 1)[None]).to(DEVICE) for c in train_views}
    pred_ibr = {}
    for c in te_views:
        ibr_img, w_map = t2d.run_parallax_ibr_view(c, pred_covis[c.name], te_depths[c.name], train_views, tr_rgbs_t, tr_depths, DEVICE, k_neighbors=3)
        conf = 1.0 - np.exp(-w_map / 0.5)
        b = pred_covis[c.name]
        b_lo = gaussian_filter(b, sigma=(1.5, 1.5, 0.0))
        ib_lo = gaussian_filter(ibr_img, sigma=(1.5, 1.5, 0.0))
        lo = (1.0 - 0.25 * conf) * b_lo + (0.25 * conf) * ib_lo
        hi = (1.0 - 0.65 * conf) * (b - b_lo) + (0.65 * conf) * (ibr_img - ib_lo)
        pred_ibr[c.name] = np.clip(lo + hi, 0.0, 1.0).astype(np.float32)

    coords = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).astype(np.float32) + field
    values = {}
    for k, imgs in [("raw", pred_knn), ("covis", pred_covis), ("ibr", pred_ibr)]:
        a = np.stack([imgs[n] for n in te_names])
        aligned = np.stack([cv2.remap(x, coords, None, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE) for x in a])
        values[k + "lens"] = t2d.float_to_uint8(aligned)

    np.savez_compressed(out_npz, names=np.array(te_names), **values)
    print(f"=== Saved {out_npz} in {time.monotonic()-t0:.1f}s ===", flush=True)
    del params, wild_net, sky_mlp, tr_renders_can, tr_depths
    gc.collect()
    torch.cuda.empty_cache()


def main():
    d = np.load(OUT_DIR / "full50_dual_priors.npz", allow_pickle=True)
    configs = [
        dict(name="f50_2dgs_sharp", kind="2dgs", steps=6000, iterations=6500, lpips_w=0.090, mse_w=0.0, seed=31401),
        dict(name="f50_2dgs_psnr",  kind="2dgs", steps=6000, iterations=6500, lpips_w=0.045, mse_w=1.0, seed=42402),
        dict(name="f50_3dgs_vol",   kind="3dgs", steps=5500, iterations=5800, lpips_w=0.095, mse_w=0.0, seed=9631),
    ]
    which = sys.argv[1:] if len(sys.argv) > 1 else [c["name"] for c in configs]
    for cfg in configs:
        if cfg["name"] in which:
            train_one_model(d, cfg)
    print("=== ALL FULL-50 MODELS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
