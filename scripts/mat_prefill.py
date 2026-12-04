#!/usr/bin/env python3
"""MAT (Mask-Aware Transformer) pre-fill for the Z-Image outpaint pipeline.

Why this exists: MAT is trained at 512x512.  Scaling a 1376-wide canvas down to
512 and back up enlarges every texture (tiles become 3x too big).  This script
runs MAT on **native-resolution 512 windows** that overlap the band, so the fill
keeps the source's texture scale, then blends the windows with a cosine weight.

It needs the MAT architecture code, which is GPL-3.0 and therefore *not* vendored
here.  Point --mat-pkg at any directory that contains a `mat` package exporting
`load(state_dict)` (ComfyUI-Inpaint-Nodes ships one; Acly/comfyui-inpaint-nodes).

    python mat_prefill.py --canvas canvas.png --mask mask.png --out prefill.png \
        --mat-pkg /path/to/ComfyUI-Inpaint-Nodes --weights MAT_Places_512_fp16.safetensors \
        --mode crop

Mask convention: white (255) = fill, black = keep.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 512


def load_model(mat_pkg: Path, weights: Path):
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(mat_pkg))
    try:
        from mat import load as load_mat          # noqa: PLC0415
    except Exception as exc:                      # pragma: no cover
        raise SystemExit(
            f"无法导入 MAT 架构（{mat_pkg}）：{exc}\n"
            "装一个提供 mat 包的节点（例如 ComfyUI-Inpaint-Nodes），再用 --mat-pkg 指向它。"
        )
    torch.set_grad_enabled(False)
    return load_mat(load_file(str(weights))).eval()


def run_mat(model, image: Image.Image, mask: Image.Image) -> Image.Image:
    """One 512x512 MAT pass (inputs must already be 512)."""
    import torch

    x = torch.from_numpy(np.asarray(image.convert("RGB"), np.float32) / 255.0)
    x = x.permute(2, 0, 1)[None]
    m = torch.from_numpy(np.asarray(mask.convert("L"), np.float32) / 255.0)[None, None]
    out = model(x, m)
    arr = out[0].clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def blend_weight(h: int, w: int, kind: str = "hanning", sharpness: float = 1.0) -> np.ndarray:
    """Per-window weight used when overlapping tiles are averaged together.

    hanning  — smooth bell, no visible seams (default)
    linear   — triangular ramp, slightly flatter centre
    gaussian — bell whose width is set by --blend-sharpness (>1 = tighter)
    average  — flat 1.0, i.e. plain averaging; seams show up where windows disagree
    """
    if kind == "average":
        return np.ones((h, w), np.float32)
    if kind == "linear":
        wy = np.bartlett(max(h, 2))[:, None]
        wx = np.bartlett(max(w, 2))[None, :]
        return np.maximum(wy * wx, 1e-3)
    if kind == "gaussian":
        yy = np.linspace(-1, 1, max(h, 2))[:, None]
        xx = np.linspace(-1, 1, max(w, 2))[None, :]
        sigma = max(0.05, 0.5 / max(sharpness, 1e-3))
        return np.maximum(np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2)), 1e-3)
    wy = np.hanning(max(h, 2))[:, None]
    wx = np.hanning(max(w, 2))[None, :]
    return np.maximum(wy * wx, 1e-3)


def prefill_crop(model, canvas: Image.Image, mask: Image.Image, stride: int = 256,
                 blend: str = "hanning", sharpness: float = 1.0) -> Image.Image:
    """Tile 512 windows over the masked band at native resolution and blend."""
    W, H = canvas.size
    src = np.asarray(canvas, np.float32)
    msk = np.asarray(mask.convert("L"), np.float32) / 255.0
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)

    stride = max(32, min(int(stride), SIZE))
    ys = list(range(0, max(1, H - SIZE + 1), stride)) or [0]
    if H > SIZE and ys[-1] != H - SIZE:
        ys.append(H - SIZE)
    xs = list(range(0, max(1, W - SIZE + 1), stride)) or [0]
    if W > SIZE and xs[-1] != W - SIZE:
        xs.append(W - SIZE)

    for y in ys:
        for x in xs:
            win_img = canvas.crop((x, y, x + SIZE, y + SIZE))
            win_mask = mask.crop((x, y, x + SIZE, y + SIZE))
            if win_mask.getextrema()[1] == 0:          # nothing to fill here
                continue
            filled = np.asarray(run_mat(model, win_img, win_mask), np.float32)
            w = blend_weight(SIZE, SIZE, blend, sharpness)[:, :, None]
            acc[y:y + SIZE, x:x + SIZE] += filled * w
            wsum[y:y + SIZE, x:x + SIZE] += w

    ok = wsum > 0
    blended = np.where(ok, acc / np.maximum(wsum, 1e-6), src)
    # only replace the masked area; everything else stays byte-identical
    a = msk[:, :, None]
    out = src * (1 - a) + blended * a
    print(f"[mat] crop prefill: {len(ys)}x{len(xs)} windows of {SIZE}px, "
          f"stride={stride}, blend={blend}"
          + (f"(sharpness={sharpness:.2f})" if blend == "gaussian" else ""), flush=True)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def prefill_full(model, canvas: Image.Image, mask: Image.Image) -> Image.Image:
    """Old behaviour: scale the whole canvas to 512 (texture scale suffers)."""
    W, H = canvas.size
    small = run_mat(model, canvas.resize((SIZE, SIZE), Image.LANCZOS),
                    mask.resize((SIZE, SIZE), Image.BILINEAR))
    big = small.resize((W, H), Image.LANCZOS)
    a = np.asarray(mask.convert("L"), np.float32)[:, :, None] / 255.0
    out = np.asarray(canvas, np.float32) * (1 - a) + np.asarray(big, np.float32) * a
    print("[mat] full prefill (512 -> canvas)", flush=True)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--canvas", required=True)
    ap.add_argument("--mask", required=True, help="white = fill")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mat-pkg", default="", help="directory containing the `mat` package")
    ap.add_argument("--mode", choices=["crop", "full"], default="crop")
    ap.add_argument("--stride", type=int, default=256,
                    help="window stride for crop mode (32..512, smaller = more overlap, slower)")
    ap.add_argument("--blend", choices=["hanning", "linear", "gaussian", "average"],
                    default="hanning", help="overlap blend kernel")
    ap.add_argument("--blend-sharpness", type=float, default=1.0,
                    help="gaussian only: >1 narrows the bell (less blending at window edges)")
    args = ap.parse_args()

    canvas = Image.open(args.canvas).convert("RGB")
    mask = Image.open(args.mask).convert("L")
    if mask.size != canvas.size:                       # 上游尺寸没对齐时兜底
        print(f"[mat] mask {mask.size} -> canvas {canvas.size}", flush=True)
        mask = mask.resize(canvas.size, Image.BILINEAR)
    weights = Path(args.weights).expanduser()
    if not weights.is_file():
        print(f"[mat] missing weights: {weights}", file=sys.stderr)
        return 2

    env_pkg = __import__("os").environ.get("ZIMAGE_MLX_MAT_PKG", "").strip()
    pkg = Path(args.mat_pkg).expanduser() if args.mat_pkg else (Path(env_pkg) if env_pkg else None)
    if pkg is None:
        for cand in (
            Path.home() / "ComfyUI-Installs/ComfyUI/ComfyUI/custom_nodes/ComfyUI-Inpaint-Nodes",
            Path.home() / "ComfyUI-Installs/ComfyUI/ComfyUI/custom_nodes/comfyui-inpaint-nodes",
        ):
            if cand.is_dir():
                pkg = cand
                break
    if pkg is None or not pkg.is_dir():
        print("[mat] 找不到 MAT 架构包，请用 --mat-pkg 指定", file=sys.stderr)
        return 2

    model = load_model(pkg, weights)
    out = (prefill_crop(model, canvas, mask, args.stride, args.blend, args.blend_sharpness)
           if args.mode == "crop" else prefill_full(model, canvas, mask))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"[mat] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
