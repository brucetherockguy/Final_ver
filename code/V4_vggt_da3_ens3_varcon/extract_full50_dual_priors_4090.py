#!/usr/bin/env python3
"""
Full-50 (Zero Test GT!) VGGT-1B + DA3-GIANT-1.1 Dual Metric Depth & Dense Point Cloud Extractor on RTX 4090.
Input: /root/autodl-tmp/cv26_a290/ag_difix/Full50_compact.npz
Outputs:
  - /root/autodl-tmp/cv26_a290/ag_difix/full50_dual_priors.npz
    (rgb, K, cm, vm, lens, pts_mvs, cols_mvs, vggt_depths, da3_depths, vggt_pts, vggt_cols, sky_mask,
     te_names, te_K, te_cm, te_vm)
"""
import os, sys, io, time, gc
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/cv26_a290")
VGGT_LAB = Path("/root/autodl-tmp/vggt_lab")
OUT_DIR = ROOT / "ag_difix"
for p in [
    VGGT_LAB, ROOT, ROOT / "pkg", ROOT / "aux291",
    ROOT / "extra292", ROOT / "ff/wave1",
    ROOT / "ff/repos/Depth-Anything-3/src",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from safetensors.torch import load_file
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from depth_anything_3.cfg import create_object, load_config
from accelerate import init_empty_weights

DEVICE = torch.device("cuda")
H, W = 432, 768
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def fit_sim3(src_c2w, tgt_c2w):
    R_acc = np.mean(tgt_c2w[:, :3, :3] @ np.transpose(src_c2w[:, :3, :3], (0, 2, 1)), axis=0)
    U, _, Vt = np.linalg.svd(R_acc)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    x = src_c2w[:, :3, 3] @ R.T
    y = tgt_c2w[:, :3, 3]
    a, b = x - x.mean(0), y - y.mean(0)
    s = float(np.sum(a * b) / max(float(np.sum(a * a)), 1e-8))
    t = y.mean(0) - s * x.mean(0)
    return s, R.astype(np.float32), t.astype(np.float32)


def align_depth_to_pts(d_up, K, c2w, ref_pts, fallback_scale):
    w2c = np.linalg.inv(c2w)
    pc = ref_pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    ok = z > 0.2
    pc, z = pc[ok], z[ok]
    uv = pc @ K.T
    u = np.round(uv[:, 0] / z).astype(np.int32)
    v = np.round(uv[:, 1] / z).astype(np.int32)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    da = d_up[v[inb], u[inb]]
    zs = z[inb]
    good = (da > 1e-3) & (zs < 120.0)
    if good.sum() > 50:
        ratio = zs[good] / da[good]
        med = float(np.median(ratio))
        inl = np.abs(ratio - med) < 0.25 * med
        if inl.sum() > 30:
            med = float(np.median(ratio[inl]))
        return d_up * med
    return d_up * fallback_scale


@torch.inference_mode()
def main():
    t0 = time.time()
    print("=== Full-50 Dual Prior Extraction (VGGT-1B + DA3-GIANT-1.1) on RTX 4090 ===", flush=True)
    pack = np.load(OUT_DIR / "Full50_compact.npz", allow_pickle=True)
    tr_names = list(pack["tr_names"])
    N = len(tr_names)
    assert N == 50
    rgbs = np.stack([np.asarray(Image.open(io.BytesIO(b)), dtype=np.uint8) for b in pack["png_bytes"]])
    Ks = pack["K"].astype(np.float32)
    cms = pack["cm"].astype(np.float32)
    vms = pack["vm"].astype(np.float32)
    lens = pack["lens"].astype(np.float32)
    ref_pts = pack["pts"].astype(np.float32)
    ref_cols = pack["cols"].astype(np.uint8)

    xy = np.stack(np.meshgrid(np.arange(W), np.arange(H)), axis=-1).astype(np.float32)
    pin_np = np.stack([
        cv2.remap(x.astype(np.float32) / 255.0, xy - lens, None, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE).clip(0.0, 1.0)
        for x in rgbs
    ], axis=0)
    pin_t = torch.from_numpy(pin_np).permute(0, 3, 1, 2).to(DEVICE)

    # 1. VGGT-1B on 50 views (2 overlapping 28-view global passes)
    wf_v = VGGT_LAB / "weights/model.safetensors"
    print(f"[VGGT-1B] Loading {wf_v}...", flush=True)
    model = VGGT()
    sd = load_file(str(wf_v))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to(DEVICE).eval()

    bridge = [0, 1, 10, 20, 30, 40]
    rest = [i for i in range(N) if i not in bridge]
    grp1 = bridge + rest[:22]  # 28 views
    grp2 = bridge + rest[22:]  # 28 views
    hv, wv = 294, 518

    vggt_depths = np.zeros((N, H, W), dtype=np.float32)
    pts_list, cols_list = [], []
    rng = np.random.default_rng(202650)

    for gi, ids in enumerate([grp1, grp2], 1):
        imgs_v = F.interpolate(pin_t[ids], (hv, wv), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds = model(imgs_v[None])
        ext_v, _ = pose_encoding_to_extri_intri(preds["pose_enc"], (hv, wv))
        ext_np = ext_v[0].float().cpu().numpy()
        pred_c2w = np.repeat(np.eye(4, dtype=np.float32)[None], len(ids), axis=0)
        for k in range(len(ids)):
            Rk, tk = ext_np[k, :3, :3], ext_np[k, :3, 3]
            pred_c2w[k, :3, :3] = Rk.T
            pred_c2w[k, :3, 3] = -Rk.T @ tk
        s_g, R_g, t_g = fit_sim3(pred_c2w, cms[ids])
        d_raw = preds["depth"][0, ..., 0].float()
        wp_raw = preds["world_points"][0].float().cpu().numpy()
        wc_raw = preds["world_points_conf"][0].float().cpu().numpy()
        d_up = F.interpolate(d_raw[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        img_up = imgs_v.permute(0, 2, 3, 1).cpu().numpy()
        print(f"  [VGGT-1B] Group {gi}/2 ({len(ids)} views, scale={s_g:.4f}, {time.time()-t0:.1f}s)", flush=True)

        for k, vi in enumerate(ids):
            if gi == 2 and vi in bridge:
                continue
            vggt_depths[vi] = align_depth_to_pts(d_up[k], Ks[vi], cms[vi], ref_pts, s_g)
            # Sample 10k high-conf aligned world points per view -> 500k dense world points!
            wp_al = s_g * (wp_raw[k] @ R_g.T) + t_g[None, None, :]
            wc = wc_raw[k]
            thr = np.percentile(wc, 40)
            valid = (wc >= thr) & np.isfinite(wp_al).all(-1)
            ys, xs = np.where(valid)
            if len(ys) > 10000:
                sel = rng.choice(len(ys), size=10000, replace=False)
                ys, xs = ys[sel], xs[sel]
            pts_list.append(wp_al[ys, xs].astype(np.float32))
            cols_list.append((img_up[k, ys, xs] * 255.0).clip(0, 255).astype(np.uint8))

    vggt_pts = np.concatenate(pts_list, axis=0)
    vggt_cols = np.concatenate(cols_list, axis=0)
    del model, preds
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[VGGT-1B] Done in {time.time()-t0:.1f}s: pts={vggt_pts.shape}", flush=True)

    # 2. DA3-GIANT-1.1 on 50 views (chunks of 7-8 views)
    print("[DA3-GIANT-1.1] Loading...", flush=True)
    wf_d = ROOT / "weights/model.safetensors"
    with init_empty_weights():
        net = create_object(load_config(str(ROOT / "ff/repos/Depth-Anything-3/src/depth_anything_3/configs/da3-giant.yaml")))
    sd = {k.removeprefix("model."): v for k, v in load_file(wf_d).items()}
    parts = net.head.scratch.output_conv2_aux
    for suffix in ("weight", "bias"):
        keys = [f"head.scratch.output_conv2_aux.{i}.2.{suffix}" for i in range(len(parts))]
        ref = next(sd[k] for k in keys if k in sd)
        for k in keys:
            sd.setdefault(k, ref)
    net.load_state_dict(sd, strict=True, assign=True)
    del sd
    net.eval().requires_grad_(False).to(DEVICE)

    mean_rgb = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std_rgb = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    Ks_t = torch.from_numpy(Ks).to(DEVICE)
    Cs_t = torch.from_numpy(cms).to(DEVICE)
    Vs_t = torch.from_numpy(vms).to(DEVICE)

    da3_depths = np.zeros((N, H, W), dtype=np.float32)
    da3_sky = np.zeros((N, H, W), dtype=np.float32)
    for c0 in range(0, N, 7):
        ids = list(range(c0, min(c0 + 7, N)))
        x = F.interpolate(pin_t[ids], (hv, wv), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        x = (x - mean_rgb) / std_rgb
        ext = Vs_t[ids] @ Cs_t[ids[0]]
        scale_ext = torch.linalg.inv(ext)[:, :3, 3].norm(dim=1).median().clamp_min(0.1)
        ext[:, :3, 3] /= scale_ext
        K_sc = Ks_t[ids].clone()
        K_sc[:, 0] *= wv / float(W)
        K_sc[:, 1] *= hv / float(H)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x[None], extrinsics=ext[None], intrinsics=K_sc[None], infer_gs=False)
        d_up = F.interpolate(out.depth[0].float()[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        s_cand = out.get("sky", None)
        s_raw = s_cand[0].float() if isinstance(s_cand, torch.Tensor) else None
        if s_raw is not None:
            s_up = F.interpolate(s_raw[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        for loc_i, vi in enumerate(ids):
            da3_depths[vi] = align_depth_to_pts(d_up[loc_i], Ks[vi], cms[vi], ref_pts, float(scale_ext.item()))
            if s_raw is not None:
                da3_sky[vi] = (s_up[loc_i] > 0.5).astype(np.float32)
            else:
                # Robust sky fallback: upper 55% + far depth > 25m + bright blue/white
                rgb_f = rgbs[vi].astype(np.float32) / 255.0
                ym = (np.arange(H)[:, None] < int(H * 0.58))
                da3_sky[vi] = (ym & (da3_depths[vi] > 20.0) & (rgb_f[..., 2] > 0.65)).astype(np.float32)

    rel = np.abs(vggt_depths - da3_depths) / np.maximum(0.5 * (vggt_depths + da3_depths), 1e-4)
    print(f"[Full-50 Audit] VGGT vs DA3 median rel diff (non-sky): {np.median(rel[da3_sky < 0.5])*100:.2f}%, sky frac={da3_sky.mean()*100:.1f}%", flush=True)

    out_path = OUT_DIR / "full50_dual_priors.npz"
    np.savez_compressed(
        out_path,
        tr_names=pack["tr_names"], rgb=rgbs, K=Ks, cm=cms, vm=vms, lens=lens,
        pts_mvs=ref_pts, cols_mvs=ref_cols,
        vggt_depths=vggt_depths.astype(np.float16), da3_depths=da3_depths.astype(np.float16),
        vggt_pts=vggt_pts, vggt_cols=vggt_cols,
        sky=da3_sky.astype(np.float16),
        te_names=pack["te_names"], te_K=pack["te_K"], te_cm=pack["te_cm"], te_vm=pack["te_vm"],
    )
    print(f"Saved {out_path} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
