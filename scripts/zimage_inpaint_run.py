#!/usr/bin/env python3
"""True latent inpainting for Z-Image-Turbo on MLX.

mflux's Z-Image pipeline has no mask argument, so the node used to repaint the
whole canvas and composite afterwards -- which leaves the original's hard edge
baked into both layers and therefore visible at the seam.

This driver runs the denoise loop itself and pins the unmasked region to the
*original latents, noised to the current sigma*, at every step. That is the same
algorithm ComfyUI's VAEEncodeForInpaint + KSampler(denoise=1) uses, so only the
masked area is actually generated and the seam disappears.

    python zimage_inpaint_run.py --model DIR --image canvas.png --mask mask.png \\
        --prompt "..." --width 1376 --height 768 --steps 8 --seed 1 --output out.png

Mask convention: white (255) = generate, black (0) = keep, matching ComfyUI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True, help="canvas to inpaint")
    ap.add_argument("--mask", required=True, help="white = generate, black = keep")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default=None)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scheduler", default="linear")
    ap.add_argument("--quantize", type=int, default=None, choices=[3, 4, 5, 6, 8])
    ap.add_argument("--mask-blur", type=int, default=0,
                    help="latent-space feather for the mask (in latent cells)")
    ap.add_argument("--prefill", choices=["opencv", "mirror", "none"], default="opencv",
                    help="how to fill the padded band before denoising: opencv=Telea/NS "
                         "inpaint (like the MAT pre-fill in commercial workflows), "
                         "mirror=reflect edges, none=leave the grey pad")
    ap.add_argument("--denoise", type=float, default=0.6,
                    help="share of the schedule to run (0.6 = refine the pre-fill, "
                         "1.0 = regenerate from noise like before)")
    ap.add_argument("--mirror-fill", action="store_true",
                    help="replace the padded band with mirrored content before encoding, "
                         "so the model continues the subject instead of inventing water")
    ap.add_argument("--mask-grow", type=int, default=0,
                    help="dilate the fill region by N pixels before blurring, so the "
                         "feather lands on real photo instead of the padded grey")
    ap.add_argument("--start-step", type=int, default=0,
                    help="partial inpainting: start at this step (0 = full schedule)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import mlx.core as mx
    import numpy as np
    from PIL import Image

    from mflux.models.common.config.config import Config
    from mflux.models.z_image.latent_creator import ZImageLatentCreator
    from mflux.models.z_image.variants.z_image import ZImage

    model_dir = Path(args.model).expanduser()
    for p in (model_dir, Path(args.image).expanduser(), Path(args.mask).expanduser()):
        if not p.exists():
            print(f"[inpaint] missing: {p}", file=sys.stderr)
            return 2

    W, H = args.width, args.height
    if W % 32 or H % 32:
        print(f"[inpaint] width/height must be multiples of 32, got {W}x{H}", file=sys.stderr)
        return 2

    from mflux.models.common.config.model_config import ModelConfig

    mc = ModelConfig.z_image_turbo()
    try:
        mc.model_name = str(model_dir)
    except Exception:
        import copy
        mc = copy.deepcopy(mc)
        mc.model_name = str(model_dir)

    print(f"[inpaint] model={model_dir.name} {W}x{H} steps={args.steps} seed={args.seed}", flush=True)
    model = ZImage(model_config=mc, model_path=str(model_dir), quantize=args.quantize)

    config = Config(
        width=W,
        height=H,
        guidance=0.0,
        scheduler=args.scheduler,
        model_config=mc,
        num_inference_steps=args.steps,
    )
    sched = config.scheduler
    sigmas = sched.sigmas
    print(f"[inpaint] sigmas={len(sigmas)} first={float(sigmas[0]):.3f} last={float(sigmas[-1]):.3f}", flush=True)

    # --- encode the canvas and build the latent-space mask -------------------
    from mflux.models.common.vae.vae_util import VAEUtil
    from mflux.utils.image_util import ImageUtil

    canvas = Image.open(args.image).convert("RGB").resize((W, H), Image.LANCZOS)

    prefill = "mirror" if args.mirror_fill else args.prefill
    if prefill != "none":
        m_full = np.asarray(Image.open(args.mask).convert("L").resize((W, H), Image.BILINEAR))
        src_px = np.asarray(canvas).copy()

        if prefill == "opencv":
            # Telea inpaint propagates the surrounding structure into the band, the same
            # role the MAT/LaMa pre-fill plays in the commercial outpaint workflows.
            import cv2

            m3 = (m_full > 127).astype(np.uint8) * 255
            bgr = cv2.cvtColor(src_px, cv2.COLOR_RGB2BGR)
            filled = cv2.inpaint(bgr, m3, 7, cv2.INPAINT_TELEA)
            src_px = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
        else:                                   # mirror
            keep = m_full < 127
            fill_cols = np.where(m_full.max(axis=0) > 127)[0]
            fill_rows = np.where(m_full.max(axis=1) > 127)[0]
            content_cols = np.where(keep.any(axis=0))[0]
            if len(content_cols):
                x0, x1 = int(content_cols.min()), int(content_cols.max())
                if fill_cols.size and fill_cols.min() < x0:
                    band_w = x0
                    src_px[:, :band_w] = np.flip(src_px[:, x0:x0 + band_w], axis=1)[:, :band_w]
                if fill_cols.size and fill_cols.max() > x1:
                    band_w = W - x1 - 1
                    src_px[:, x1 + 1:] = np.flip(src_px[:, x1 - band_w + 1:x1 + 1], axis=1)[:, :band_w]
                content_rows = np.where(keep.any(axis=1))[0]
                y0, y1 = int(content_rows.min()), int(content_rows.max())
                if fill_rows.size and fill_rows.min() < y0:
                    band_h = y0
                    src_px[:band_h, :] = np.flip(src_px[y0:y0 + band_h, :], axis=0)
                if fill_rows.size and fill_rows.max() > y1:
                    band_h = H - y1 - 1
                    src_px[y1 + 1:, :] = np.flip(src_px[y1 - band_h + 1:y1 + 1, :], axis=0)

        canvas = Image.fromarray(src_px)
        canvas.save(str(Path(args.output).with_suffix(".canvas.png")))
        print(f"[inpaint] prefill={prefill} (canvas written next to the output)", flush=True)

    # --- encode the canvas and build the latent-space mask -------------------
    from mflux.models.common.vae.vae_util import VAEUtil
    from mflux.utils.image_util import ImageUtil

    canvas = Image.open(args.image).convert("RGB").resize((W, H), Image.LANCZOS)

    if args.mirror_fill:
        # The graph only has a grey pad; mirror the real content into that band here.
        m_full = np.asarray(Image.open(args.mask).convert("L").resize((W, H), Image.BILINEAR))
        fill_cols = np.where(m_full.max(axis=0) > 127)[0]
        fill_rows = np.where(m_full.max(axis=1) > 127)[0]
        src_px = np.asarray(canvas).copy()
        keep = m_full < 127
        # left/right bands
        content_cols = np.where(keep.any(axis=0))[0]
        if len(content_cols):
            x0, x1 = int(content_cols.min()), int(content_cols.max())
            if fill_cols.size and fill_cols.min() < x0:
                band_w = x0
                mirrored = np.flip(src_px[:, x0:x0 + band_w], axis=1)
                src_px[:, :band_w] = mirrored[:, :band_w]
            if fill_cols.size and fill_cols.max() > x1:
                band_w = W - x1 - 1
                mirrored = np.flip(src_px[:, x1 - band_w + 1:x1 + 1], axis=1)
                src_px[:, x1 + 1:] = mirrored[:, :band_w]
            # top/bottom bands
            content_rows = np.where(keep.any(axis=1))[0]
            y0, y1 = int(content_rows.min()), int(content_rows.max())
            if fill_rows.size and fill_rows.min() < y0:
                band_h = y0
                src_px[:band_h, :] = np.flip(src_px[y0:y0 + band_h, :], axis=0)
            if fill_rows.size and fill_rows.max() > y1:
                band_h = H - y1 - 1
                src_px[y1 + 1:, :] = np.flip(src_px[y1 - band_h + 1:y1 + 1, :], axis=0)
        canvas = Image.fromarray(src_px)
        print("[inpaint] mirrored the padded band from real content", flush=True)
    arr = ImageUtil.to_array(canvas)
    lat = VAEUtil.encode(vae=model.vae, image=arr)
    clean = ZImageLatentCreator.pack_latents(lat, height=H, width=W)      # (16,1,H/8,W/8)

    m_img = Image.open(args.mask).convert("L").resize((W // 8, H // 8), Image.BILINEAR)
    if args.mask_grow > 0:
        from PIL import ImageFilter as _IF
        cells = max(1, args.mask_grow // 8)
        m_img = m_img.filter(_IF.MaxFilter(cells * 2 + 1))
    m_np = np.asarray(m_img, np.float32) / 255.0
    if args.mask_blur > 0:
        from PIL import ImageFilter
        m_img = m_img.filter(ImageFilter.GaussianBlur(args.mask_blur))
        m_np = np.asarray(m_img, np.float32) / 255.0
    fill = mx.array(m_np)[None, None, :, :]          # (1,1,h,w) 1 = generate
    keep = 1.0 - fill
    print(f"[inpaint] mask fill ratio={float(m_np.mean()):.3f}", flush=True)

    noise = ZImageLatentCreator.create_noise(args.seed, H, W)
    latents = noise

    text_enc, neg_enc = model._encode_prompts(
        prompt=args.prompt, negative_prompt=args.negative_prompt, guidance=0.0
    )
    predict = model._predict(model.transformer)

    start = args.start_step
    if start <= 0 and 0.0 < args.denoise < 1.0:
        start = int(round(args.steps * (1.0 - args.denoise)))
    start = max(0, min(start, args.steps - 1))
    print(f"[inpaint] denoise={args.denoise} -> start step {start} "
          f"({args.steps - start}/{args.steps} steps)", flush=True)
    for t in range(start, args.steps):
        sigma_t = sigmas[t]
        timestep = 1.0 - sigma_t
        if t == start and start > 0:
            # partial denoise: start from the (pre-filled) canvas noised to sigma_t
            latents = (1.0 - sigma_t) * clean + sigma_t * noise

        pred = predict(
            latents=latents,
            timestep=timestep,
            sigmas=sigmas,
            text_encodings=text_enc,
            negative_encodings=neg_enc,
            guidance=0.0,
        )
        latents = sched.step(noise=pred, timestep=t, latents=latents)

        sigma_next = sigmas[t + 1]
        orig_noisy = (1.0 - sigma_next) * clean + sigma_next * noise
        latents = latents * fill + orig_noisy * keep
        mx.eval(latents)
        print(f"[inpaint] step {t + 1}/{args.steps} sigma={float(sigma_t):.3f}", flush=True)

    out_lat = ZImageLatentCreator.unpack_latents(latents, height=H, width=W)
    dec = VAEUtil.decode(vae=model.vae, latent=out_lat, tiling_config=model.tiling_config)
    ImageUtil.to_pil(dec).save(args.output)
    print(f"[inpaint] wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
