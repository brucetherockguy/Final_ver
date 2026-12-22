"""V4 Final Fusion: Error-Gated Variance-Conserving Fusion (r121_f50_ens3_varcon).

Combines the V3 anchor (R121/R229) with the Full-50 VGGT-1B + DA3-GIANT-1.1
three-model ensemble (ens3 = 0.40 * vggt_deep_sharp + 0.30 * vggt_dual342 +
0.30 * vol308_vggt_dual) using pixel-wise error-gated weighting and local
variance conservation (VarCon) to preserve high-frequency texture sharpness.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

try:
    from scipy.ndimage import gaussian_filter as _scipy_gaussian_filter
except ImportError:
    _scipy_gaussian_filter = None


def _gaussian_blur_hwc(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur on (H, W, C) float32 array (scipy if installed, else pure numpy)."""
    if sigma <= 0.0:
        return img.copy()
    if _scipy_gaussian_filter is not None:
        return _scipy_gaussian_filter(img, sigma=(sigma, sigma, 0.0)).astype(np.float32)
    radius = max(1, int(round(4.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    # Horizontal pass
    pad_w = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    tmp = sum(k[i] * pad_w[:, i : i + img.shape[1], :] for i in range(len(k)))
    # Vertical pass
    pad_h = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
    out = sum(k[i] * pad_h[i : i + img.shape[0], :, :] for i in range(len(k)))
    return out.astype(np.float32)


def fuse_varcon(
    base: np.ndarray,
    ens: np.ndarray,
    w: float = 0.16,
    s: float = 0.05,
    sigma: float = 1.0,
    strength: float = 0.85,
    cap_ratio: float = 1.35,
) -> tuple[np.ndarray, float]:
    """Fuse `base` and `ens` with error-gated blending and local variance conservation.

    Args:
        base: Float32 RGB image in [0, 1], shape (H, W, 3).
        ens: Float32 RGB image in [0, 1], shape (H, W, 3).
        w: Maximum fusion weight assigned to `ens` in high-disagreement regions.
        s: Soft saturation scale on per-pixel L1 RGB disagreement.
        sigma: Gaussian radius for local low-pass / high-pass decomposition.
        strength: Blend factor [0, 1] for variance-conserving HF restoration.
        cap_ratio: Upper clamp on per-pixel local std restoration gain.

    Returns:
        Tuple of (fused float32 RGB image in [0, 1], mean gate weight).
    """
    base = np.asarray(base, dtype=np.float32)
    ens = np.asarray(ens, dtype=np.float32)
    diff = np.mean(np.abs(ens - base), axis=-1, keepdims=True)
    gate = w * (diff / (diff + s + 1e-8))
    mix = (1.0 - gate) * base + gate * ens

    # Local variance conservation on high-frequency band
    lp_base = _gaussian_blur_hwc(base, sigma)
    lp_ens = _gaussian_blur_hwc(ens, sigma)
    lp_mix = _gaussian_blur_hwc(mix, sigma)

    hp_base = base - lp_base
    hp_ens = ens - lp_ens
    hp_mix = mix - lp_mix

    eps = 1e-6
    var_base = _gaussian_blur_hwc(hp_base * hp_base, sigma)
    var_ens = _gaussian_blur_hwc(hp_ens * hp_ens, sigma)
    var_mix = _gaussian_blur_hwc(hp_mix * hp_mix, sigma)

    target_var = (1.0 - gate) * var_base + gate * var_ens
    ratio = np.sqrt((target_var + eps) / (var_mix + eps))
    ratio = np.clip(ratio, 1.0, cap_ratio)
    gain = 1.0 + strength * (ratio - 1.0)

    out = np.clip(lp_mix + hp_mix * gain, 0.0, 1.0).astype(np.float32)
    return out, float(gate.mean())


def main() -> int:
    parser = argparse.ArgumentParser(description="Run V4 VarCon fusion over a directory of views.")
    parser.add_argument("--base-dir", type=Path, required=True, help="Directory of V3 anchor PNGs.")
    parser.add_argument("--ens-dir", type=Path, required=True, help="Directory of Full-50 ens3 PNGs.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for V4 PNGs.")
    parser.add_argument("--w", type=float, default=0.16)
    parser.add_argument("--s", type=float, default=0.05)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--strength", type=float, default=0.85)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pngs = sorted(args.base_dir.glob("*.png"))
    assert pngs, f"No PNG files found in {args.base_dir}"

    gates = []
    for p in pngs:
        b = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        e = np.asarray(Image.open(args.ens_dir / p.name).convert("RGB"), dtype=np.float32) / 255.0
        y, gm = fuse_varcon(b, e, w=args.w, s=args.s, sigma=args.sigma, strength=args.strength)
        gates.append(gm)
        Image.fromarray(np.round(y * 255.0).astype(np.uint8)).save(args.out_dir / p.name)
    print(f"Fused {len(pngs)} views -> {args.out_dir} | mean_gate={np.mean(gates):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
