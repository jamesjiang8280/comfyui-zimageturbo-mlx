"""Z-Image-Turbo on Apple Silicon via MLX -- ComfyUI nodes.

    ComfyUI (Python)  --subprocess-->  mflux z-image-turbo CLI (MLX)
                                            |
                              Tongyi-MAI/Z-Image-Turbo (Apache-2.0)

Why this exists: ComfyUI's built-in Z-Image nodes run on PyTorch/MPS.  On Apple
Silicon the same weights run several times faster through MLX, which is what
mflux provides.  These nodes keep the ComfyUI graph shape (prompt + size + seed
-> IMAGE) and delegate the diffusion to mflux.

Nodes
-----
* ``ZImage MLX Loader``        -> ZIMAGE_MLX_CONFIG
* ``ZImage MLX Text to Image`` -> IMAGE

Turbo facts worth knowing before you wire it up
-----------------------------------------------
* It is guidance-distilled: mflux forces guidance to 0 and never encodes a
  negative prompt, so this node exposes neither.
* 8-9 steps is the design point (mflux defaults to 9).  More steps mostly cost
  time.
* Low seed variance is a documented model trait, not a node bug.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .runner import (ZImageRunError, _say, find_python, render_control_hint,
                     run_controlnet, run_generate, run_inpaint, run_mat_prefill)

try:  # optional: progress bar + interruption, only available inside ComfyUI
    import comfy.model_management as comfy_mm
    import comfy.utils as comfy_utils
except Exception:  # pragma: no cover
    comfy_mm = None
    comfy_utils = None


NODE_DIR = Path(__file__).resolve().parent
VERSION = "1.0.0"

DEFAULT_REPO = "Tongyi-MAI/Z-Image-Turbo"
QUANTS = ["4", "8", "6", "bf16"]

_FIXES: list[str] = []


# ---------------------------------------------------------------- helpers ---


def _fix(name: str, msg: str) -> None:
    _FIXES.append(f"{name}: {msg}")


def _report_fixes() -> None:
    if _FIXES:
        _say("[ZImage-MLX] 参数已自动规整：" + "; ".join(_FIXES))
        _FIXES.clear()


def _as_int(value: Any, default: int, lo: int, hi: int, name: str) -> int:
    try:
        iv = int(float(value))
    except (TypeError, ValueError):
        _fix(name, f"invalid {value!r} -> {default}")
        return default
    if iv < lo or iv > hi:
        clamped = max(lo, min(hi, iv))
        _fix(name, f"{iv} 超出 [{lo},{hi}] -> {clamped}")
        iv = clamped
    return iv


def _as_float(value: Any, default: float, lo: float, hi: float, name: str) -> float:
    try:
        fv = float(value)
    except (TypeError, ValueError):
        _fix(name, f"invalid {value!r} -> {default}")
        return default
    if fv != fv:  # NaN
        _fix(name, "NaN -> default")
        return default
    if fv < lo or fv > hi:
        clamped = max(lo, min(hi, fv))
        _fix(name, f"{fv} 超出 [{lo},{hi}] -> {clamped}")
        fv = clamped
    return fv


def _as_str(value: Any, default: str, name: str, allow_numbers: bool = False) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return default
    if isinstance(value, bool):
        _fix(name, f"bool {value!r} -> default")
        return default
    if allow_numbers and isinstance(value, (int, float)):
        return str(value)
    _fix(name, f"str expected, got {value!r} -> default")
    return default


def _snap32(value: int, name: str, hi: int | None = 1536) -> int:
    """Z-Image VAE is 8x and the DiT patch is 2x2 -> multiples of 32 are safe.

    ``hi=None`` keeps the real size (used when it comes from an image, where
    clamping to 1536 would silently shrink a padded canvas).
    """
    snapped = int(round(value / 32.0)) * 32
    if hi is not None:
        snapped = min(hi, snapped)
    snapped = max(256, snapped)
    if snapped != value:
        _fix(name, f"{value} 不是 32 的倍数 -> {snapped}")
    return snapped


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    arr = image.detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 4:
        arr = arr[0]
    return Image.fromarray(arr, "RGBA" if arr.shape[-1] == 4 else "RGB")


def _mask_to_pil(mask: torch.Tensor, width: int, height: int) -> Image.Image:
    """ComfyUI MASK ([H,W] / [B,H,W]) -> 8-bit L image at canvas size."""
    m = mask.detach().float()
    if m.dim() == 4:
        m = m[..., 0]
    if m.dim() == 3:
        m = m[0]
    arr = np.clip(m.cpu().numpy(), 0.0, 1.0)
    img = Image.fromarray((arr * 255).astype(np.uint8), "L")
    if img.size != (width, height):
        img = img.resize((width, height), Image.BILINEAR)
    return img


def _composite_with_mask(
    generated: torch.Tensor,
    original: torch.Tensor,
    mask: torch.Tensor,
    feather: int,
) -> torch.Tensor:
    """generated where mask is white, original where black (ComfyUI convention).

    mflux's Z-Image pipeline has no mask argument, so the model repaints the whole
    canvas and we keep only the region the mask allows to change. For outpainting
    the padded area is white, so the subject stays pixel-identical.
    """
    gen = generated
    orig = original
    if gen.shape[1:3] != orig.shape[1:3]:
        gen = torch.nn.functional.interpolate(
            gen.permute(0, 3, 1, 2), size=(orig.shape[1], orig.shape[2]),
            mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1)

    # Normalise every mask layout to a single [H, W] plane:
    #   [H, W] | [B, H, W] | [B, H, W, C]  (ComfyUI uses [B,H,W]; pad nodes [H,W])
    m = mask.detach().float()
    if m.dim() == 4:
        m = m[..., 0]           # drop channels
    if m.dim() == 3:
        m = m[0]                # first batch item
    if m.dim() != 2:
        raise ZImageRunError(f"mask 形状异常：{tuple(mask.shape)}（应为 [H,W] 或 [B,H,W]）")

    if m.shape != (orig.shape[1], orig.shape[2]):
        m = torch.nn.functional.interpolate(
            m[None, None], size=(orig.shape[1], orig.shape[2]),
            mode="bilinear", align_corners=False,
        )[0, 0]

    if feather > 0:
        k = feather * 2 + 1
        m = torch.nn.functional.avg_pool2d(
            torch.nn.functional.pad(m[None, None], (feather,) * 4, mode="replicate"),
            kernel_size=k, stride=1,
        )[0, 0]

    a = m.clamp(0.0, 1.0)[None, :, :, None]
    return (gen * a + orig * (1.0 - a)).clamp(0.0, 1.0)


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def _model_dirs(sub: str) -> list[Path]:
    """Candidate dirs for a models/* subfolder, newest layout first.

    ComfyUI installs move around (`~/ComfyUI-Shared` today, `~/Comfy/ComfyUI-Shared`
    tomorrow), and extra_model_paths can point anywhere, so ask ComfyUI first and
    then fall back to the usual shared roots.
    """
    out: list[Path] = []
    try:
        import folder_paths  # type: ignore

        for p in folder_paths.get_folder_paths(sub):
            out.append(Path(p).expanduser())
    except Exception:
        pass
    roots = [Path.home() / "ComfyUI-Shared" / "models",
             Path.home() / "Comfy" / "ComfyUI-Shared" / "models"]
    try:
        roots += sorted(Path.home().glob("*/ComfyUI-Shared/models"))
        roots += sorted(Path.home().glob("*/Comfy/ComfyUI-Shared/models"))
    except Exception:
        pass
    for r in roots:
        out.append(r / sub)
    seen, uniq = set(), []
    for d in out:
        if str(d) not in seen:
            seen.add(str(d))
            uniq.append(d)
    return uniq


def mlx_root() -> Path:
    env = os.environ.get("ZIMAGE_MLX_MODELS_DIR", "").strip()
    if env:
        return Path(os.path.expanduser(env))
    for d in _model_dirs("MLX"):
        if d.is_dir():
            return d
    return Path.home() / "ComfyUI-Shared" / "models" / "MLX"


def default_model_dir() -> Path:
    return mlx_root() / "Z-Image-Turbo"


def mat_weights_path() -> Path | None:
    """First MAT_*.safetensors found under any ComfyUI models/inpaint dir."""
    for root in _model_dirs("inpaint"):
        if root.is_dir():
            for f in sorted(root.glob("MAT_*.safetensors")):
                return f
    return None


def mat_pkg_dir() -> str:
    """Directory that contains the GPL `mat` package (ComfyUI-Inpaint-Nodes)."""
    env = os.environ.get("ZIMAGE_MLX_MAT_PKG", "").strip()
    if env and (Path(env) / "mat" / "__init__.py").is_file():
        return env
    base = Path(__file__).resolve().parent.parent
    for cand in base.glob("*[Ii]npaint*"):
        if (cand / "mat" / "__init__.py").is_file():
            return str(cand)
    return ""


def lora_root() -> Path:
    """Where Z-Image LoRAs live (ComfyUI's loras/z-image, or ZIMAGE_MLX_LORAS_DIR)."""
    env = os.environ.get("ZIMAGE_MLX_LORAS_DIR", "").strip()
    if env:
        return Path(os.path.expanduser(env))
    for base in _model_dirs("loras"):
        cand = base / "z-image"
        if cand.is_dir():
            return cand
    return Path.home() / "ComfyUI-Shared" / "models" / "loras" / "z-image"


def lora_options() -> list[str]:
    """Relative paths of every LoRA under lora_root(), sorted."""
    root = lora_root()
    if not root.is_dir():
        return []
    out: list[str] = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in (".safetensors", ".sft"):
            out.append(str(f.relative_to(root)))
    return out


def resolve_lora(name: str) -> Path:
    root = lora_root()
    path = (root / name).expanduser()
    if not path.is_file():
        raise ZImageRunError(
            f"找不到 LoRA：{path}\n"
            f"把 .safetensors 放进 {root}（或设置 ZIMAGE_MLX_LORAS_DIR），再刷新节点列表。"
        )
    return path


def _has_transformer_weights(path: Path) -> bool:
    """True only when the dir actually carries DiT safetensors (not just config.json)."""
    tdir = path / "transformer"
    return tdir.is_dir() and any(tdir.glob("*.safetensors"))


def _is_zimage_config(path: Path) -> bool:
    """transformer/config.json declares the Z-Image DiT (weights may be absent)."""
    cfg = path / "transformer" / "config.json"
    try:
        return json.loads(cfg.read_text(encoding="utf-8")).get("_class_name") == "ZImageTransformer2DModel"
    except Exception:
        return False


def _is_zimage_diffusers(path: Path) -> bool:
    """A *runnable* diffusers snapshot of the Z-Image DiT."""
    return _has_transformer_weights(path) and _is_zimage_config(path)


def _is_mflux_saved(path: Path) -> bool:
    """An mflux-save output (quantized on disk); identified by its model json."""
    f = path / "mflux_model.json"
    if not f.is_file() or not _has_transformer_weights(path):
        return False
    try:
        blob = f.read_text(encoding="utf-8").lower()
    except Exception:
        return False
    return "z-image" in blob or "zimage" in blob


def _single_file_is_zimage(path: Path) -> bool:
    """Peek at the safetensors header: ComfyUI Z-Image DiTs carry these keys."""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(min(n, 4 << 20)))
    except Exception:
        return False
    keys = [k for k in header if k != "__metadata__"]
    has_prefix = any(k.startswith("model.diffusion_model.") for k in keys)
    has_marker = any(k.endswith(("x_embedder.weight", "cap_embedder.1.weight")) for k in keys)
    return has_prefix and has_marker


def _saved_source(path: Path) -> str:
    """Auto-prepared dirs record where they came from, so we never convert twice."""
    f = path / ".source"
    try:
        return f.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def model_options() -> list[str]:
    """Dropdown contents: MLX dirs, then single-file checkpoints, then the HF repo.

    A Z-Image-looking dir is listed even when its DiT is missing (base-only
    snapshot): it is still useful as the converter's ``--base`` and as a target
    to complete later. Picking it to *generate* fails with a precise message.
    """
    opts: list[str] = []
    root = mlx_root()
    if root.is_dir():
        for d in sorted(root.iterdir(), key=lambda x: x.name.lower()):
            if not d.is_dir():
                continue
            looks_zimage = _is_mflux_saved(d) or _is_zimage_config(d)
            if looks_zimage:
                opts.append(str(d))
    for folder in ("unet", "diffusion_models"):
        base = Path.home() / "ComfyUI-Shared" / "models" / folder
        if not base.is_dir():
            continue
        for f in sorted(base.glob("*.safetensors"), key=lambda x: x.name.lower()):
            if _single_file_is_zimage(f):
                opts.append(str(f))
    # The HF repo id is intentionally NOT listed (local snapshots are preferred and
    # an accidental pick would pull 33 GB). It only shows up when nothing local
    # exists at all, so a fresh install still has something selectable.
    return opts or [DEFAULT_REPO]


def default_model_value() -> str:
    root = mlx_root()
    preferred = root / "Z-Image-Turbo"
    if preferred.is_dir():
        return str(preferred)
    for opt in model_options():
        if opt != DEFAULT_REPO and ("-q4" in opt or _is_mflux_saved(Path(opt))):
            return opt
    opts = model_options()
    return opts[0] if opts else DEFAULT_REPO


def find_base_snapshot(exclude: str = "") -> Path | None:
    """A dir that has text_encoder/ + vae/ to lend to a finetune.

    Deliberately scans the models root instead of model_options(): a snapshot that
    only carries the shared components (no DiT) is useless as a *model* but exactly
    what the converter needs as --base.
    """
    root = mlx_root()
    if not root.is_dir():
        return None
    for p in sorted(root.iterdir()):
        if not p.is_dir() or str(p) == exclude:
            continue
        if (p / "text_encoder").is_dir() and (p / "vae").is_dir():
            return p
    return None


# ------------------------------------------------------------- controlnet ---

CONTROL_TYPES = ["canny", "depth", "pose", "hed", "mlsd"]


def controlnet_checkpoints() -> list[str]:
    """Union ControlNet safetensors found under models/MLX/* (or */controlnet)."""
    root = mlx_root()
    found: list[str] = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            for sub in (d, d / "controlnet"):
                if not sub.is_dir():
                    continue
                for f in sorted(sub.glob("*.safetensors")):
                    if "controlnet" not in f.name.lower():
                        continue
                    # dedupe by real path: composite dirs symlink the same checkpoint
                    try:
                        real = str(f.resolve())
                    except OSError:
                        continue
                    if real not in {str(Path(x).resolve()) for x in found}:
                        found.append(str(f))
    return found


def ensure_composite(base_dir: Path, ckpt: Path) -> Path:
    """A dir mflux can load as "base weights + controlnet/" in one go."""
    comp = mlx_root() / f"{base_dir.name}-cn"
    if (comp / "transformer").is_dir() and (comp / "controlnet").is_dir():
        return comp

    comp.mkdir(parents=True, exist_ok=True)
    for name in ("transformer", "text_encoder", "vae", "tokenizer"):
        src, dst = base_dir / name, comp / name
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src, target_is_directory=True)
            except OSError:
                pass
    for f in list(base_dir.glob("*.json")) + list(base_dir.glob(".source")):
        dst = comp / f.name
        if f.is_file() and not dst.exists():
            try:
                dst.symlink_to(f)
            except OSError:
                pass
    cdir = comp / "controlnet"
    cdir.mkdir(exist_ok=True)
    target = cdir / ckpt.name
    if not target.exists():
        try:
            target.symlink_to(ckpt)
        except OSError:
            pass
    _say(f"[ZImage-MLX] 组合目录就绪：{comp}")
    return comp


# ------------------------------------------------- single-file checkpoints ---


def _prepared_for(src: Path) -> Path | None:
    """Return an already-prepared MLX dir for this checkpoint, if any."""
    src = src.resolve()
    root = mlx_root()
    if root.is_dir():
        for d in root.iterdir():
            if not d.is_dir():
                continue
            if _saved_source(d) == str(src) or _saved_source(d) == str(src.parent / src.name):
                if (d / "transformer").is_dir() or _is_mflux_saved(d):
                    return d
    for name in (f"{src.stem}-q4", f"{src.stem}", f"Z-Image-{src.stem}-q4"):
        cand = root / name
        if cand.is_dir() and ((cand / "transformer").is_dir() or _is_mflux_saved(cand)):
            return cand
    return None


def _run_stream(cmd: list[str], label: str, verbose: bool) -> None:
    _say(f"[ZImage-MLX] {label}: {' '.join(str(c) for c in cmd[:8])} ...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if verbose or line.startswith(("[", "Saved", "Error", "Traceback")):
            _say("   " + line[:200])
    code = proc.wait()
    if code != 0:
        raise ZImageRunError(f"{label} 失败（退出码 {code}），详见控制台日志。")


def _prepare_from_checkpoint(src: Path, verbose: bool = False) -> Path:
    """Convert a ComfyUI single-file DiT into MLX dirs, once: bf16 then 4-bit."""
    root = mlx_root()
    root.mkdir(parents=True, exist_ok=True)
    bf16_dir = root / src.stem
    q4_dir = root / f"{src.stem}-q4"

    base = find_base_snapshot()
    if base is None:
        fetch = NODE_DIR / "scripts" / "fetch_base_assets.py"
        seen = [str(p) for p in model_options() if p != DEFAULT_REPO]
        raise ZImageRunError(
            "转换单文件需要一份基础资产快照（text_encoder/ + vae/ + tokenizer/），当前一个都没有。\n\n"
            "解决办法（二选一）：\n"
            f"  1) 下载基础资产（约 8.2GB，只下需要的部分，不用 33GB 全量）：\n"
            f"       python3 \"{fetch}\"\n"
            f"     默认落到 {root}/Z-Image-Turbo\n"
            f"  2) 在 model 下拉里直接选 {DEFAULT_REPO}，让 mflux 自己下载完整模型（约 33GB）\n\n"
            f"当前下拉里可见的路径：{seen or '（空）'}"
        )

    if not (bf16_dir / "transformer").is_dir():
        _run_stream(
            [sys.executable, str(NODE_DIR / "scripts" / "convert_zimage_checkpoint.py"),
             "--input", str(src), "--out", str(bf16_dir), "--base", str(base)],
            f"转换 {src.name} -> {bf16_dir.name}（约 12GB bf16）",
            verbose,
        )
    else:
        _say(f"[ZImage-MLX] 复用已转换的 {bf16_dir}")

    if not _is_mflux_saved(q4_dir):
        python = find_python()
        mflux_save = Path(python).parent / "mflux-save"
        if not mflux_save.is_file():
            raise ZImageRunError(f"找不到 mflux-save（应在 {mflux_save}）")
        _run_stream(
            [str(mflux_save), "--model", str(bf16_dir), "--path", str(q4_dir), "--quantize", "4"],
            f"落盘 4bit -> {q4_dir.name}",
            verbose,
        )

    try:
        (q4_dir / ".source").write_text(str(src.resolve()), encoding="utf-8")
    except OSError:
        pass
    return q4_dir


# ------------------------------------------------------------------ nodes ---


class ZImageMlxLoader:
    """Resolve the mflux interpreter + model source, emit a config object."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (
                    model_options(),
                    {
                        "default": default_model_value(),
                        "tooltip": (
                            "下拉里的本地模型可直接用；unet/ 下的单文件 .safetensors "
                            "会在首次运行时自动转换 + 量化（约 15 分钟，一次性）"
                        ),
                    },
                ),
                "quantization": (
                    QUANTS,
                    {
                        "default": "4",
                        "tooltip": "4=4bit DiT（16GB 机器推荐）；8=8bit；bf16=不量化（需 ~24GB+）",
                    },
                ),
            },
            "optional": {
                "auto_prepare": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "选中 unet/ 单文件时，首次自动转换为 MLX 目录并落盘 4bit"},
                ),
                "low_ram": ("BOOLEAN", {"default": False, "tooltip": "低内存模式：更省内存、更慢"}),
                "cache_limit_gb": (
                    "INT",
                    {"default": 0, "min": 0, "max": 64, "step": 1, "tooltip": "0=用 mflux 默认；24GB 机器可试 8-12"},
                ),
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "把 mflux 全部日志打印到 ComfyUI 控制台"}),
            },
        }

    RETURN_TYPES = ("ZIMAGE_MLX_CONFIG",)
    RETURN_NAMES = ("zimage_mlx_model",)
    FUNCTION = "load"
    CATEGORY = "ZImage MLX"

    def load(
        self,
        model: str,
        quantization: str,
        auto_prepare: bool = True,
        low_ram: bool = False,
        cache_limit_gb: int = 0,
        verbose: bool = False,
    ) -> tuple[dict[str, Any]]:
        model = _as_str(model, DEFAULT_REPO, "model").strip() or DEFAULT_REPO

        # A single-file checkpoint picked from unet/ -- prepare it once, then use the result.
        if model.lower().endswith((".safetensors", ".sft")):
            src = Path(os.path.expanduser(model))
            if not src.is_file():
                raise ZImageRunError(f"选中的单文件不存在：{src}")
            ready = _prepared_for(src)
            if ready is None:
                if not auto_prepare:
                    raise ZImageRunError(
                        f"{src.name} 还是原始单文件，需要先转换。\n"
                        "把 auto_prepare 打开（首次约 15 分钟），或手动跑 "
                        "scripts/convert_zimage_checkpoint.py。"
                    )
                ready = _prepare_from_checkpoint(src, verbose=verbose)
            model = str(ready)
        if quantization not in QUANTS:
            _fix("quantization", f"{quantization!r} -> 4")
            quantization = "4"
        cache_limit_gb = _as_int(cache_limit_gb, 0, 0, 64, "cache_limit_gb")
        _report_fixes()

        # A path must exist; a repo id is downloaded by mflux on first run.
        expanded = Path(os.path.expanduser(model))
        if expanded.is_absolute() or model.startswith("."):
            if not expanded.is_dir():
                raise ZImageRunError(
                    f"模型目录不存在：{expanded}\n"
                    "要么填 HF 仓库名（如 Tongyi-MAI/Z-Image-Turbo）让 mflux 自动下载，"
                    "要么先下载好 diffusers 目录再填路径。"
                )
            if not _has_transformer_weights(expanded):
                fetch = NODE_DIR / "scripts" / "fetch_base_assets.py"
                raise ZImageRunError(
                    f"{expanded.name} 里没有 DiT 权重（transformer/*.safetensors 为空）。\n\n"
                    "这个目录只有 text_encoder / vae / tokenizer —— 它只能当转换用的 --base，"
                    "不能直接出图。解决办法：\n"
                    f"  • 补下 DiT（bf16，约 12.3GB）：\n"
                    f"      python3 \"{fetch}\" --with-transformer\n"
                    f"  • 或者选一个已经完整的模型目录（含 transformer 权重）\n"
                    f"  • 或者选 unet/*.safetensors 单文件，让节点自动转换\n"
                )

        python = find_python()
        _say(
            f"[ZImage-MLX] v{VERSION} | model={model} | quant={quantization} | python={python}"
        )
        return (
            {
                "model": model,
                "quantization": quantization,
                "python": python,
                "low_ram": bool(low_ram),
                "cache_limit_gb": cache_limit_gb,
                "verbose": bool(verbose),
            },
        )


class ZImageMlxSampler:
    """采样器：文生图，或接 ControlNet 节点输出的控制信息。

    输入 control（可选）为空时走普通 t2i；有值则把控制图 + 类型 + 强度交给
    mflux 的 Union ControlNet 路径。两条路共用同一套加载/解析代码，所以
    prompt/尺寸/步数/种子的行为完全一致。
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "hidden": {"unique_id": "UNIQUE_ID"},
            "required": {
                "zimage_mlx_model": ("ZIMAGE_MLX_CONFIG",),
                "prompt": (
                    "STRING",
                    {"default": "", "multiline": True, "tooltip": "Z-Image 中英文都强，可直接写中文"},
                ),
                "width": ("INT", {"default": 1024, "min": 256, "max": 1536, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 1536, "step": 32}),
                "steps": (
                    "INT",
                    {"default": 8, "min": 1, "max": 50, "step": 1, "tooltip": "蒸馏模型，8-9 步即可"},
                ),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1, "step": 1}),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {"tooltip": "接图片 → 图生图（用图片自身尺寸；width/height 会被忽略）"},
                ),
                "mask": (
                    "MASK",
                    {"tooltip": "遮罩：白=重新生成（潜空间重绘），黑=逐像素保留原图"},
                ),
                "prefill": (
                    ["none", "opencv", "mirror", "mat", "mat-crop"],
                    {"default": "none",
                     "tooltip": "空区预填充：none=上游已填好；mat-crop=MAT 512 窗口（尺度正确，推荐）；"
                                "mat=MAT 整图缩放；opencv=Telea；mirror=镜像"},
                ),
                "mat_stride": (
                    "INT",
                    {"default": 256, "min": 32, "max": 512, "step": 32,
                     "tooltip": "MAT 分块步长：越小重叠越多、越慢但越平滑；512=不重叠"},
                ),
                "mat_blend": (
                    ["hanning", "linear", "gaussian", "average"],
                    {"default": "hanning",
                     "tooltip": "窗口融合权重：hanning 最平滑；average 会出现窗口接缝"},
                ),
                "denoise": (
                    "FLOAT",
                    {"default": 0.6, "min": 0.1, "max": 1.0, "step": 0.05,
                     "tooltip": "去噪比例：0.6=只精修预填充（参考工作流同款），1.0=整块重画"},
                ),
                "mask_feather": (
                    "INT",
                    {"default": 40, "min": 0, "max": 128, "step": 8,
                     "tooltip": "遮罩向外扩张的像素数（羽化宽度）：越大过渡越柔，但会吃掉更多原图边缘"},
                ),
                "image_strength": (
                    "FLOAT",
                    {"default": 0.6, "min": 0.05, "max": 1.0, "step": 0.05,
                     "tooltip": "越大越接近原图（0.9≈微调，0.3≈大幅重绘）；1.0 基本等于原图；"
                                "这是 mflux 的保留度，不是 ComfyUI 的 denoise（方向相反）"},
                ),
                "control": (
                    "ZIMAGE_MLX_CN",
                    {"tooltip": "接 Z-Image-Turbo MLX ControlNet 的输出；不接就是普通文生图"},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "sample"
    CATEGORY = "ZImage MLX"

    def sample(
        self,
        zimage_mlx_model: dict[str, Any],
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
        image: torch.Tensor | None = None,
        image_strength: float = 0.6,
        mask: torch.Tensor | None = None,
        mask_feather: int = 0,
        unique_id: str | None = None,
        prefill: str = "none",
        mat_stride: int = 256,
        mat_blend: str = "hanning",
        denoise: float = 0.6,
        control: dict[str, Any] | None = None,
    ):
        prompt = _as_str(prompt, "", "prompt", allow_numbers=True)
        if mask is not None and image is None:
            raise ZImageRunError(
                "接了 mask 但没有 image：遮罩要和底图一起用。\n"
                "扩图请用 ImagePadForOutpaint 同时给出 IMAGE 和 MASK。"
            )

        init_image = None
        if image is not None:
            # 图生图：尺寸取自输入图（快照到 32 的倍数），忽略 width/height 控件
            try:
                h, w = int(image.shape[1]), int(image.shape[2])
            except Exception:
                raise ZImageRunError("image 张量形状异常，应为 [B,H,W,C]。")
            width = _snap32(w, "width(图片)", hi=None)
            height = _snap32(h, "height(图片)", hi=None)
            if (width, height) != (w, h):
                _say(f"[ZImage-MLX] 输入图 {w}x{h} -> 吸附到 {width}x{height}")
            init_image = image
            image_strength = _as_float(image_strength, 0.6, 0.05, 1.0, "image_strength")
            # mflux: init_time_step = max(1, int(steps * strength))，即从第几步开始去噪。
            # 强度越大 -> 起点越靠后 -> 加噪越少 -> 越接近原图（与 ComfyUI 的 denoise 相反）。
        else:
            width = _snap32(_as_int(width, 1024, 256, 1536, "width"), "width")
            height = _snap32(_as_int(height, 1024, 256, 1536, "height"), "height")
        steps = _as_int(steps, 8, 1, 50, "steps")
        seed = _as_int(seed, 42, 0, 2**31 - 1, "seed")
        _report_fixes()

        if not prompt.strip():
            raise ZImageRunError("prompt 为空：Z-Image-Turbo 需要提示词。")
        if width * height > 1536 * 1536:
            raise ZImageRunError(f"{width}x{height} 超出面积上限 1536²，请降分辨率。")

        bar = None
        if comfy_utils is not None:
            try:
                bar = comfy_utils.ProgressBar(100, node_id=unique_id)
            except TypeError:
                bar = comfy_utils.ProgressBar(100)
            except Exception:
                bar = None

        def emit(phase: str, step: int, total: int, overall: float) -> None:
            """Drive the node-level bar (0-100) plus the text overlay."""
            if bar is not None:
                try:
                    bar.update_absolute(int(round(overall * 100)), 100)
                except Exception:
                    pass
            try:
                from server import PromptServer

                PromptServer.instance.send_sync("zimage-mlx.progress", {
                    "node": unique_id,
                    "phase": phase,
                    "step": int(step),
                    "steps": int(total),
                    "overall": int(round(overall * 100)),
                })
            except Exception:
                pass

        def on_progress(step: int, total: int) -> None:
            total = max(1, int(total))
            emit("采样", step, total, 0.25 + 0.70 * min(step, total) / total)

        def should_cancel() -> bool:
            if comfy_mm is None:
                return False
            try:
                return bool(comfy_mm.processing_interrupted())
            except Exception:
                return False

        verbose = bool(zimage_mlx_model.get("verbose"))

        def on_log(line: str) -> None:
            if verbose or line.startswith("[zimage-mlx]"):
                _say(line)

        with tempfile.TemporaryDirectory(prefix="zimage_mlx_") as tmp:
            tmp_dir = Path(tmp)
            out_path = tmp_dir / f"zimage_{seed}_{width}x{height}.png"

            if control and init_image is not None:
                raise ZImageRunError(
                    "mflux 的 ControlNet 管线不支持同时图生图（controlnet CLI 没有 --image）。\n"
                    "请二选一：接 control（文生图 + 控制信号），或只接 image（图生图）。"
                )

            if control and zimage_mlx_model.get("step_cache"):
                _say("[ZImage-MLX] 提示：EasyCache 只作用于文生图/图生图；"
                     "ControlNet 走的是另一套 CLIs，本次不使用步缓存")

            if mask is not None and init_image is not None:
                canvas_path = tmp_dir / "canvas.png"
                mask_path = tmp_dir / "mask.png"
                _tensor_to_pil(init_image).save(canvas_path)
                _mask_to_pil(mask, width, height).save(mask_path)

                emit("MAT 预填充", 0, 1, 0.05)
                prefill_name = str(prefill)
                if prefill_name.startswith("mat"):
                    weights = mat_weights_path()
                    if weights is None:
                        raise ZImageRunError(
                            "选了 MAT 预填充，但没找到权重。\n"
                            "把 MAT_Places_512_fp16.safetensors 放到 models/inpaint/ 下，"
                            "或改用 prefill=opencv。"
                        )
                    prefilled = tmp_dir / "prefilled.png"
                    _say(f"[ZImage-MLX] MAT 预填充（{prefill_name}）：{weights.name}")
                    run_mat_prefill(
                        python=sys.executable,
                        canvas=canvas_path,
                        mask=mask_path,
                        out_path=prefilled,
                        weights=weights,
                        mat_pkg=mat_pkg_dir(),
                        mode="crop" if prefill_name == "mat-crop" else "full",
                        stride=_as_int(mat_stride, 256, 32, 512, "mat_stride"),
                        blend=str(mat_blend),
                    )
                    canvas_path = prefilled
                _say(f"[ZImage-MLX] 走潜空间 inpaint：只重绘遮罩区，遮罩外保持原图"
                     f"（向外扩张 {_as_int(mask_feather, 24, 0, 128, 'mask_feather')}px）")
                out_path = tmp_dir / "inpaint.png"
                run_inpaint(
                    python=zimage_mlx_model["python"],
                    model=zimage_mlx_model["model"],
                    image_path=canvas_path,
                    mask_path=mask_path,
                    prompt=prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    quantize=str(zimage_mlx_model.get("quantize") or "4"),
                    mask_grow=_as_int(mask_feather, 40, 0, 128, "mask_feather"),
                    mask_blur=3,
                    prefill="none" if prefill_name.startswith("mat") else prefill_name,
                    denoise=_as_float(denoise, 0.6, 0.1, 1.0, "denoise"),
                    out_path=out_path,
                    on_progress=on_progress,
                    on_log=on_log,
                    should_cancel=should_cancel,
                )
                emit("完成", steps, steps, 1.0)
                result = _pil_to_tensor(Image.open(out_path))
                return (result,)

            if control:
                hint = tmp_dir / "control.png"
                _tensor_to_pil(control["image"]).save(hint)
                comp = ensure_composite(Path(zimage_mlx_model["model"]), Path(control["ckpt"]))
                run_controlnet(
                    python=zimage_mlx_model["python"],
                    model=str(comp),
                    controlnet_ckpt=str(control["ckpt"]),
                    control_image=hint,
                    control_type=control["type"],
                    control_strength=float(control["strength"]),
                    controlnet_strength=float(control["net_strength"]),
                    prompt=prompt,
                    preprocessed=bool(control.get("preprocessed")),
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    out_path=out_path,
                    on_progress=on_progress,
                    on_log=on_log,
                    should_cancel=should_cancel,
                )
            else:
                init_path = None
                if init_image is not None:
                    init_path = tmp_dir / "init.png"
                    _tensor_to_pil(init_image).save(init_path)
                run_generate(
                    python=zimage_mlx_model["python"],
                    model=zimage_mlx_model["model"],
                    prompt=prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    quantize=zimage_mlx_model.get("quantization", "4"),
                    out_path=out_path,
                    low_ram=bool(zimage_mlx_model.get("low_ram")),
                    cache_limit_gb=int(zimage_mlx_model.get("cache_limit_gb") or 0),
                    image_path=init_path,
                    image_strength=float(image_strength),
                    step_cache_ratio=float(zimage_mlx_model.get("step_cache_threshold") or 0.0)
                    if zimage_mlx_model.get("step_cache") else 0.0,
                    lora_paths=list(zimage_mlx_model.get("lora_paths") or []) or None,
                    lora_scales=list(zimage_mlx_model.get("lora_scales") or []) or None,
                    on_progress=on_progress,
                    on_log=on_log,
                    should_cancel=should_cancel,
                )

            image = Image.open(out_path)
            image.load()
            emit("完成", steps, steps, 1.0)
            result = _pil_to_tensor(image)

        if mask is not None and init_image is not None:
            _m = mask.detach().float()
            if _m.dim() == 4:
                _m = _m[..., 0]
            _m = _m.reshape(-1)
            if float(_m.max()) <= 1e-6:
                _say("[ZImage-MLX] 警告：mask 全黑 -> 整张图都会保留原样，没有任何区域被重绘。"
                     "扩图请把 ImagePadForOutpaint 的【遮罩】输出接到 mask（不是 LoadImage 的遮罩）")
            elif float(_m.min()) >= 1.0 - 1e-6:
                _say("[ZImage-MLX] 警告：mask 全白 -> 整张图都会被重绘（等于纯图生图）")
            result = _composite_with_mask(result, init_image, mask,
                                          _as_int(mask_feather, 0, 0, 256, "mask_feather"))
        return (result,)


class ZImageMlxControlNet:
    """ControlNet 节点：打包控制信号（图像 + 类型 + 强度），不生成图。

    重要：**喂原图**。mflux 的 control_type 不只是标签 —— 它会在编码前按类型自己
    做预处理（canny→cv2.Canny、depth→DepthPro、pose→OpenPose、hed→HED、mlsd→LSD）。
    喂已经处理过的骨架图会让 OpenPose 再去检测火柴人，结果是噪声。
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        ckpts = controlnet_checkpoints()
        return {
            "required": {
                "control_image": (
                    "IMAGE",
                    {"tooltip": "原图即可：mflux 会按 control_type 自己算 canny/depth/pose/hed/mlsd"},
                ),
                "control_type": (
                    CONTROL_TYPES,
                    {"default": "canny", "tooltip": "告诉模型这是哪一类控制信号"},
                ),
                "control_strength": (
                    "FLOAT",
                    {"default": 0.8, "min": 0.0, "max": 1.5, "step": 0.05,
                     "tooltip": "单路控制强度，模型卡推荐 0.65-1.0"},
                ),
                "controlnet_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                     "tooltip": "全局倍率，作用在所有控制上"},
                ),
            },
            "optional": {
                "controlnet_model": (
                    ckpts or ["(未找到 Union ControlNet)"],
                    {"default": ckpts[0] if ckpts else "(未找到 Union ControlNet)"},
                ),
            },
        }

    RETURN_TYPES = ("ZIMAGE_MLX_CN", "IMAGE")
    RETURN_NAMES = ("control", "control_image_preview")
    FUNCTION = "prepare"
    CATEGORY = "ZImage MLX"

    def prepare(
        self,
        control_image: torch.Tensor,
        control_type: str,
        control_strength: float,
        controlnet_strength: float,
        controlnet_model: str = "",
    ) -> tuple[dict[str, Any], torch.Tensor]:
        control_strength = _as_float(control_strength, 0.8, 0.0, 1.5, "control_strength")
        controlnet_strength = _as_float(controlnet_strength, 1.0, 0.0, 2.0, "controlnet_strength")
        if control_type not in CONTROL_TYPES:
            _fix("control_type", f"{control_type!r} -> canny")
            control_type = "canny"
        _report_fixes()

        ckpt = Path(os.path.expanduser(str(controlnet_model or "")))
        if not ckpt.is_file():
            avail = controlnet_checkpoints()
            raise ZImageRunError(
                "找不到 Union ControlNet 权重。\n"
                "下载 alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1 里的 "
                "Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors，\n"
                f"放到 {mlx_root()} 下任意目录（会递归扫描）。"
                + (f"\n当前可用：{avail[:3]}" if avail else "")
            )
        if control_image is None:
            raise ZImageRunError("control_image 为空：需要一张预处理过的控制图。")

        python = find_python()
        with tempfile.TemporaryDirectory(prefix="zimage_hint_") as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "source.png"
            _tensor_to_pil(control_image).save(src)
            hint_path = tmp_dir / "hint.png"
            render_control_hint(python=python, image=src,
                                control_type=control_type, out_path=hint_path)
            hint = Image.open(hint_path)
            hint.load()
            hint_tensor = _pil_to_tensor(hint)

        _say(
            f"[ZImage-MLX] ControlNet 就绪：{control_type} "
            f"strength={control_strength} × {controlnet_strength} | {ckpt.name} "
            f"| hint {hint.size[0]}x{hint.size[1]}"
        )
        return (
            {
                "image": hint_tensor,      # 已预处理，采样时不再处理
                "type": control_type,
                "strength": control_strength,
                "net_strength": controlnet_strength,
                "ckpt": str(ckpt),
                "preprocessed": True,
            },
            hint_tensor,
        )


class ZImageMlxLoraLoader:
    """Apply a Z-Image LoRA to the model config (chainable).

    mflux loads LoRA deltas at model build time (`--lora PATH SCALE`), so this node
    only records them in the config; the sampler passes them to the driver.
    """

    CATEGORY = "ZImage MLX"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        choices = ["none"] + lora_options()
        return {
            "required": {
                "zimage_mlx_model": ("ZIMAGE_MLX_CONFIG",),
                "lora": (
                    choices,
                    {"default": "none", "tooltip": "loras/z-image 下的 .safetensors；多选请串联多个节点"},
                ),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05,
                     "tooltip": "1.0 = 原强度；0.6~0.8 更温和，负值反向"},
                ),
                "enabled": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "关闭=直通，便于 A/B"},
                ),
            },
        }

    RETURN_TYPES = ("ZIMAGE_MLX_CONFIG",)
    RETURN_NAMES = ("zimage_mlx_model",)
    FUNCTION = "apply"

    def apply(
        self,
        zimage_mlx_model: dict[str, Any],
        lora: str = "none",
        strength: float = 1.0,
        enabled: bool = True,
    ) -> tuple[dict[str, Any]]:
        cfg = dict(zimage_mlx_model or {})
        if not enabled or not lora or lora == "none":
            if enabled:
                _say("[ZImage-MLX] LoRA: none（未选择，直通）")
            else:
                _say("[ZImage-MLX] LoRA: 已禁用，直通上游配置")
            return (cfg,)

        path = resolve_lora(lora)
        paths = list(cfg.get("lora_paths") or [])
        scales = list(cfg.get("lora_scales") or [])
        paths.append(str(path))
        scales.append(float(strength))
        cfg["lora_paths"] = paths
        cfg["lora_scales"] = scales
        _say(f"[ZImage-MLX] LoRA: {lora} @ {float(strength):.2f}"
             f"（共 {len(paths)} 个）")
        return (cfg,)


class ZImageMlxLoraStack:
    """Stack Z-Image LoRAs in one node (2 slots by default, "+" adds up to 10).

    ComfyUI shows slots 1-2; the bundled web/zimage_lora_stack.js adds the "＋" button
    that reveals the next pair (and removes the ones it hides). Every slot is declared
    here as an optional input so the JS-added widgets map to real inputs.
    """

    CATEGORY = "ZImage MLX"
    MAX_SLOTS = 10
    DEFAULT_SLOTS = 2

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        choices = ["none"] + lora_options()
        optional: dict[str, Any] = {}
        for i in range(1, cls.MAX_SLOTS + 1):
            optional[f"lora_{i}"] = (
                choices,
                {"default": "none", "tooltip": f"第 {i} 个 LoRA；none = 空槽"},
            )
            optional[f"strength_{i}"] = (
                "FLOAT",
                {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05,
                 "tooltip": f"第 {i} 个 LoRA 的强度"},
            )
        return {"required": {"zimage_mlx_model": ("ZIMAGE_MLX_CONFIG",)},
                "optional": optional}

    RETURN_TYPES = ("ZIMAGE_MLX_CONFIG",)
    RETURN_NAMES = ("zimage_mlx_model",)
    FUNCTION = "apply"

    def apply(self, zimage_mlx_model: dict[str, Any], **kwargs: Any) -> tuple[dict[str, Any]]:
        cfg = dict(zimage_mlx_model or {})
        paths = list(cfg.get("lora_paths") or [])
        scales = list(cfg.get("lora_scales") or [])

        picked: list[tuple[str, float]] = []
        for i in range(1, self.MAX_SLOTS + 1):
            name = kwargs.get(f"lora_{i}", "none")
            if not name or name == "none":
                continue
            strength = _as_float(kwargs.get(f"strength_{i}", 1.0), 1.0, -4.0, 4.0, f"strength_{i}")
            picked.append((name, strength))

        if not picked:
            _say("[ZImage-MLX] LoRA Stack: 没有选中的 LoRA（直通）")
            return (cfg,)

        for name, strength in picked:
            paths.append(str(resolve_lora(name)))
            scales.append(float(strength))
        cfg["lora_paths"] = paths
        cfg["lora_scales"] = scales
        _say("[ZImage-MLX] LoRA Stack: "
             + ", ".join(f"{n}@{s:.2f}" for n, s in picked)
             + f"（共 {len(paths)} 个）")
        return (cfg,)


class ZImageMlxEasyCache:
    """Enable mflux's StepCache for Z-Image-Turbo MLX (config in, config out).

    mflux ships a TeaCache-style StepCache but the Z-Image loop never wires it up,
    so the sampler switches to scripts/zimage_turbo_run.py which injects it into
    the stock loop. Skipped steps reuse the previous step's prediction.
    """

    CATEGORY = "ZImage MLX"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "zimage_mlx_model": ("ZIMAGE_MLX_CONFIG",),
                "enabled": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "关闭=直通，便于对比速度与画质"},
                ),
                "reuse_ratio": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 0.8,
                        "step": 0.05,
                        "tooltip": "跳过多少比例的采样步：8 步下 0.15≈跳 1 步、0.3≈跳 2 步。"
                                   "实测 512²/8 步 0.15：30.2s → 24.6s，像素平均差 7.2",
                    },
                ),
            },
        }

    RETURN_TYPES = ("ZIMAGE_MLX_CONFIG",)
    RETURN_NAMES = ("zimage_mlx_model",)
    FUNCTION = "apply"

    def apply(
        self,
        zimage_mlx_model: dict[str, Any],
        enabled: bool = True,
        reuse_ratio: float = 0.15,
    ) -> tuple[dict[str, Any]]:
        cfg = dict(zimage_mlx_model or {})
        ratio = max(0.0, min(0.8, float(reuse_ratio)))
        cfg["step_cache"] = bool(enabled and ratio > 0)
        cfg["step_cache_threshold"] = ratio
        if cfg["step_cache"]:
            _say(f"[ZImage-MLX] EasyCache: ratio={ratio:.2f}"
                 f"（约跳 {round(ratio * 8)}/8 步，完成时会报告实际跳步）")
        else:
            _say("[ZImage-MLX] EasyCache 已关闭（直通）")
        return (cfg,)


NODE_CLASS_MAPPINGS = {
    "ZImage MLX Loader": ZImageMlxLoader,
    "ZImage MLX Sampler": ZImageMlxSampler,
    "ZImage MLX ControlNet": ZImageMlxControlNet,
    "ZImage MLX EasyCache": ZImageMlxEasyCache,
    "ZImage MLX LoRA": ZImageMlxLoraLoader,
    "ZImage MLX LoRA Stack": ZImageMlxLoraStack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZImage MLX Loader": "Z-Image-Turbo MLX 模型配置",
    "ZImage MLX Sampler": "Z-Image-Turbo MLX 采样器",
    "ZImage MLX ControlNet": "Z-Image-Turbo MLX ControlNet",
    "ZImage MLX EasyCache": "Z-Image-Turbo MLX EasyCache",
    "ZImage MLX LoRA": "Z-Image-Turbo MLX LoRA",
    "ZImage MLX LoRA Stack": "Z-Image-Turbo MLX LoRA Stack",
}

_say(f"[ZImage-MLX] nodes v{VERSION} loaded")
