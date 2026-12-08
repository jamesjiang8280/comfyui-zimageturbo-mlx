"""Subprocess bridge to mflux's Z-Image-Turbo CLI (MLX on Apple Silicon).

ComfyUI stays on the Python side; the 6B S3-DiT runs inside mflux's own CLI
(``mflux.models.z_image.cli.z_image_turbo_generate``) in an isolated interpreter,
which is the same pattern the Qwen-Image-2.1 MLX node in this install uses.

Why a subprocess instead of importing mflux here:
  * mflux pins its own mlx / transformers / huggingface_hub versions, and ComfyUI
    pins different ones -- importing both into one process is how you get
    "OperatorNotImplemented" at 3am;
  * a crashed/failed generation then cannot take ComfyUI down with it;
  * the CLI is the surface mflux's own tests exercise.

Note: on Z-Image Turbo, mflux *ignores* ``--guidance`` (forced 0.0) and
``--negative-prompt`` (CFG disabled) by design -- it is a guidance-distilled
model.  Both options are therefore not exposed by the node.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

MODULE = "mflux.models.z_image.cli.z_image_turbo_generate"

# tqdm (stderr): "  6/9 [00:05<00:02,  1.20it/s]"  or  " 67%|####  | 6/9 [..."
STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*\[")          # tqdm  " 3/9 [00:12<"
STEP_RE_INPAINT = re.compile(r"step\s+(\d+)\s*/\s*(\d+)")   # our driver "[inpaint] step 3/9 sigma=..."

RATE_RE = re.compile(r"(\d+\.\d+\s*(?:s/it|it/s))")
# mflux's non-step phases, so a long load/reload doesn't look frozen
PHASE_RE = re.compile(r"(Loading|Encod\w*|Decod\w*|text encoder|VAE)")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

BAR_WIDTH = 24


def _render_bar(step: int, total: int, rate: str, elapsed: float) -> str:
    """[████░░░░] 3/8  37%  1.6s/it  已用 5s  剩余 8s"""
    frac = step / total if total else 0.0
    filled = max(0, min(BAR_WIDTH, int(round(frac * BAR_WIDTH))))
    bar = "█" * filled + "░" * (BAR_WIDTH - filled)
    line = f"[zimage-mlx] 采样 [{bar}] {step}/{total} {int(frac * 100):3d}%"
    if rate:
        line += f"  {rate}"
    line += f"  已用 {elapsed:.0f}s"
    if 0 < step < total and elapsed > 0:
        line += f"  剩余 {elapsed / step * (total - step):.0f}s"
    return line


def _logger():
    import logging
    return logging.getLogger("zimage-mlx")


def _console():
    """The real console stream.

    Some custom nodes reassign sys.stdout at import time (Krea2's worker does),
    which silently swallows every print from other nodes. sys.__stdout__ is the
    original stream Python installed and is left intact by that trick.
    """
    stream = getattr(sys, "__stdout__", None)
    return stream if stream is not None else sys.stdout


def _say(msg: str) -> None:
    """Emit one line so it lands in ComfyUI's console *and* comfyui.log.

    ComfyUI installs a root-logger handler and wraps sys.stdout in a
    LogInterceptor; writing to sys.stdout/sys.__stdout__ from a custom node is
    not surfaced in the desktop console at all. logging.info() is.
    """
    import logging
    if logging.getLogger().handlers:
        _logger().info("%s", msg)
        return
    try:                      # standalone script: no logging configured
        stream = _console()
        stream.write(str(msg) + "\n")
        stream.flush()
    except Exception:
        print(msg, flush=True)


def _emit_bar(line: str, final: bool = False) -> None:
    """One console/log line per step, carrying the bar glyphs."""
    _say(line)


class ZImageRunError(RuntimeError):
    """Raised when mflux fails (missing weights, OOM, bad args...)."""


def find_python() -> str:
    """Locate an interpreter that can import mflux's z-image CLI.

    Order: explicit override -> the sibling Qwen21 MLX venv (already provisioned
    and proven on this machine) -> whatever interpreter is running ComfyUI.
    """
    import sys

    candidates: list[str] = []
    env = os.environ.get("ZIMAGE_MLX_PYTHON", "").strip()
    if env:
        candidates.append(os.path.expanduser(env))

    # Both the raw and the symlink-resolved location, so a symlinked install
    # still finds its sibling venv.
    here = Path(__file__)
    parents = {here.parent.parent, here.resolve().parent.parent}
    for parent in parents:
        candidates.append(str(parent / "comfyui-qwen21-mlx" / ".venv" / "bin" / "python"))

    # Dedicated mflux venvs: the usual answer when ComfyUI's own env has to stay
    # clean (mflux pins its own transformers/mlx; ComfyUI pins different ones).
    home = Path.home()
    for venv in (home / "mflux-venv", home / "ComfyUI-Shared" / "mflux-venv"):
        candidates.append(str(venv / "bin" / "python"))

    candidates.append(sys.executable)

    seen: set[str] = set()
    for python in candidates:
        if python in seen:
            continue
        seen.add(python)
        if not Path(python).is_file():
            continue
        try:
            probe = subprocess.run(
                [python, "-c", "import mflux.models.z_image.cli.z_image_turbo_generate"],
                capture_output=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return python

    raise ZImageRunError(
        "找不到能运行 mflux Z-Image 的 Python 环境。\n"
        "请设置环境变量 ZIMAGE_MLX_PYTHON 指向装有 mflux 的 python，例如：\n"
        "  export ZIMAGE_MLX_PYTHON=$HOME/ComfyUI-Installs/ComfyUI/ComfyUI/"
        "custom_nodes/comfyui-qwen21-mlx/.venv/bin/python"
    )


def build_command(
    *,
    python: str,
    model: str,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    quantize: str,
    out_path: Path,
    low_ram: bool = False,
    cache_limit_gb: int = 0,
    image_path: Path | None = None,
    image_strength: float = 0.4,
    step_cache_ratio: float = 0.0,
    lora_paths: list[str] | None = None,
    lora_scales: list[float] | None = None,
) -> list[str]:
    lora_args: list[str] = []
    for path, scale in zip(lora_paths or [], lora_scales or []):
        lora_args += ["--lora", str(path), f"{float(scale):.3f}"]

    if step_cache_ratio and step_cache_ratio > 0:
        # mflux's CLI exposes no step-cache flag; our driver injects StepCache
        # into the stock loop (see scripts/zimage_turbo_run.py).
        script = Path(__file__).resolve().parent / "scripts" / "zimage_turbo_run.py"
        cmd = [
            python, str(script),
            "--model", model,
            "--prompt", prompt,
            "--width", str(width),
            "--height", str(height),
            "--steps", str(steps),
            "--seed", str(seed),
            "--step-cache-ratio", f"{float(step_cache_ratio):.3f}",
            "--output", str(out_path),
        ]
        if quantize and quantize != "bf16":
            cmd += ["--quantize", quantize]
        if image_path is not None:
            # scripts/zimage_turbo_run.py declares --image and --image-strength
            # separately (unlike mflux's own --image PATH [STRENGTH ...]).
            cmd += [
                "--image", str(image_path),
                "--image-strength", str(float(image_strength)),
            ]
        cmd += lora_args
        return cmd

    cmd = [
        python, "-m", MODULE,
        "--model", model,
        "--prompt", prompt,
        "--width", str(width),
        "--height", str(height),
        "--steps", str(steps),
        "--seed", str(seed),
        "--output", str(out_path),
    ]
    if quantize and quantize != "bf16":
        cmd += ["--quantize", quantize]
    if low_ram:
        cmd.append("--low-ram")
    if cache_limit_gb and cache_limit_gb > 0:
        cmd += ["--mlx-cache-limit-gb", str(cache_limit_gb)]
    if image_path is not None:
        cmd += ["--image", str(image_path), str(float(image_strength))]
    cmd += lora_args
    return cmd


def stream_process(
    cmd: list[str],
    *,
    label: str,
    on_progress: Callable[[int, int], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    out_path: Path | None = None,
) -> None:
    """Run a command, forward its output, and turn tqdm redraws into step lines."""
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env["PYTHONIOENCODING"] = "utf-8"

    if on_log:
        on_log("[zimage-mlx] " + " ".join(cmd))

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            bufsize=0, env=env)
    tail: list[str] = []
    pending = b""
    last_step = -1
    announced: set[str] = set()
    started = time.time()

    def handle(line: str) -> None:
        nonlocal last_step
        line = ANSI_RE.sub("", line).strip()
        if not line:
            return
        tail.append(line)
        del tail[:-40]
        if on_log:
            on_log(line)

        m = STEP_RE.search(line)
        if m is None:
            m = STEP_RE_INPAINT.search(line)
        if m:
            step, total = int(m.group(1)), int(m.group(2))
            if on_progress:
                on_progress(step, total)
            if step != last_step and step > 0:
                last_step = step
                rate = RATE_RE.search(line)
                _emit_bar(_render_bar(step, total,
                                      rate.group(1).strip() if rate else "",
                                      time.time() - started),
                          final=(total > 0 and step >= total))
            return

        ph = PHASE_RE.search(line)
        if ph and ph.group(1) not in announced:
            announced.add(ph.group(1))
            _say(f"[zimage-mlx] {line[:120]}")

    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            pending += chunk
            while True:
                cut = min((i for i in (pending.find(b"\n"), pending.find(b"\r")) if i >= 0),
                          default=-1)
                if cut < 0:
                    break
                piece, pending = pending[:cut], pending[cut + 1:]
                handle(piece.decode("utf-8", errors="replace"))
            if should_cancel and should_cancel():
                proc.kill()
                raise ZImageRunError("已取消（ComfyUI 中断）。")
        if pending:
            handle(pending.decode("utf-8", errors="replace"))
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    if code != 0:
        joined = "\n".join(tail[-15:])
        if "could not be applied" in joined or "do not match" in joined:
            joined += (
                "\n\n提示：这个 LoRA 的权重命名和 mflux 的 Z-Image 映射对不上，"
                "常见于给 diffusers/ComfyUI 转换的 LoRA。换一个 LoRA，或先在 mflux 仓库提 issue。"
            )
        raise ZImageRunError(f"{label} 退出码 {code}。最近输出：\n" + joined)
    if out_path is not None and not out_path.is_file():
        raise ZImageRunError(
            f"{label} 正常退出但没有产出图片。最近输出：\n" + "\n".join(tail[-15:])
        )
    _say(f"[zimage-mlx] 完成，用时 {time.time() - started:.1f}s"
          + (f" -> {out_path.name}" if out_path else ""))


def run_controlnet(
    *,
    python: str,
    model: str,
    controlnet_ckpt: str,
    control_image: Path,
    control_type: str,
    control_strength: float,
    controlnet_strength: float,
    prompt: str,
    preprocessed: bool = False,
    width: int = 1024,
    height: int = 1024,
    steps: int = 8,
    seed: int = 42,
    out_path: Path,
    on_progress: Callable[[int, int], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> Path:
    """ControlNet Union run through scripts/zimage_controlnet_run.py."""
    script = Path(__file__).resolve().parent / "scripts" / "zimage_controlnet_run.py"
    if not script.is_file():
        raise ZImageRunError(f"找不到 ControlNet 驱动脚本：{script}")

    _say(f"[zimage-mlx] 开始生成（ControlNet {control_type}）{width}x{height} "
          f"steps={steps} seed={seed} strength={control_strength}")
    cmd = [
        python, str(script),
        "--model", str(model),
        "--control-type", str(control_type),
        "--control-image", str(control_image),
        "--control-strength", str(control_strength),
        "--controlnet-strength", str(controlnet_strength),
        "--prompt", prompt,
        "--width", str(width), "--height", str(height),
        "--steps", str(steps), "--seed", str(seed),
        "--output", str(out_path),
    ]
    if preprocessed:
        cmd.append("--preprocessed")
    stream_process(cmd, label="mflux controlnet", on_progress=on_progress,
                   on_log=on_log, should_cancel=should_cancel, out_path=out_path)
    return out_path


def render_control_hint(
    *,
    python: str,
    image: Path,
    control_type: str,
    out_path: Path,
) -> Path:
    """Render the hint mflux would use (canny/depth/pose/hed/mlsd) as a PNG."""
    script = Path(__file__).resolve().parent / "scripts" / "zimage_control_hint.py"
    if not script.is_file():
        raise ZImageRunError(f"找不到 hint 脚本：{script}")
    cmd = [python, str(script), "--image", str(image),
           "--type", str(control_type), "--output", str(out_path)]
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0 or not out_path.is_file():
        detail = (proc.stdout or "") + (proc.stderr or "")
        raise ZImageRunError(
            f"生成 {control_type} 控制图失败（退出码 {proc.returncode}）：\n" + detail[-800:]
        )
    return out_path


def run_mat_prefill(
    *,
    python: str,
    canvas: Path,
    mask: Path,
    out_path: Path,
    weights: Path,
    mat_pkg: str = "",
    mode: str = "crop",
    stride: int = 256,
    blend: str = "hanning",
    blend_sharpness: float = 1.0,
) -> Path:
    """MAT pre-fill in a 512-window pass (needs torch -> run with ComfyUI's python)."""
    script = Path(__file__).resolve().parent / "scripts" / "mat_prefill.py"
    cmd = [python, str(script), "--canvas", str(canvas), "--mask", str(mask),
           "--out", str(out_path), "--weights", str(weights), "--mode", mode]
    if mat_pkg:
        cmd += ["--mat-pkg", str(mat_pkg)]
    if mode == "crop":
        cmd += ["--stride", str(int(stride)), "--blend", str(blend),
                "--blend-sharpness", f"{float(blend_sharpness):.2f}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_path.is_file():
        detail = (proc.stdout or "") + (proc.stderr or "")
        raise ZImageRunError("MAT 预填充失败：\n" + detail[-600:])
    for line in (proc.stdout or "").splitlines():
        if line.startswith("[mat]"):
            _say(line)
    return out_path


def run_inpaint(
    *,
    python: str,
    model: str,
    image_path: Path,
    mask_path: Path,
    prompt: str,
    width: int,
    height: int,
    steps: int = 8,
    seed: int = 42,
    quantize: str = "4",
    mask_grow: int = 40,
    mask_blur: int = 3,
    prefill: str = "none",
    denoise: float = 0.6,
    mirror_fill: bool = False,
    out_path: Path,
    on_progress: Callable[[int, int], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> Path:
    """True latent inpainting (masked diffusion), not post-composite."""
    script = Path(__file__).resolve().parent / "scripts" / "zimage_inpaint_run.py"
    if not script.is_file():
        raise ZImageRunError(f"找不到 inpaint 脚本：{script}")
    cmd = [
        python, str(script),
        "--model", model,
        "--image", str(image_path),
        "--mask", str(mask_path),
        "--prompt", prompt,
        "--width", str(width), "--height", str(height),
        "--steps", str(steps), "--seed", str(seed),
        "--mask-grow", str(max(0, int(mask_grow))),
        "--mask-blur", str(max(0, int(mask_blur))),
        "--output", str(out_path),
    ]
    if quantize and quantize != "bf16":
        cmd += ["--quantize", quantize]
    cmd += ["--prefill", str(prefill), "--denoise", f"{float(denoise):.3f}"]
    if mirror_fill:
        cmd.append("--mirror-fill")
    mode = f"局部重绘（inpaint，羽化 {mask_grow}px）"
    _say(f"[zimage-mlx] 开始{mode} {width}x{height} steps={steps} seed={seed} "
         f"quant={quantize} model={Path(model).name}")
    stream_process(cmd, label="inpaint", on_progress=on_progress, on_log=on_log,
                   should_cancel=should_cancel, out_path=out_path)
    if not out_path.is_file():
        raise ZImageRunError("inpaint 正常退出但没有产出图片。")
    return out_path


def run_generate(
    *,
    python: str,
    model: str,
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    steps: int = 9,
    seed: int = 0,
    quantize: str = "4",
    out_path: Path,
    low_ram: bool = False,
    cache_limit_gb: int = 0,
    image_path: Path | None = None,
    image_strength: float = 0.4,
    step_cache_ratio: float = 0.0,
    lora_paths: list[str] | None = None,
    lora_scales: list[float] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> Path:
    """Run one generation; returns the written PNG path.

    ``image_path`` turns it into image-to-image (mflux encodes the init image,
    renoises to ``image_strength``, denoises, decodes).
    """
    cmd = build_command(
        python=python,
        model=model,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        quantize=quantize,
        out_path=out_path,
        low_ram=low_ram,
        cache_limit_gb=cache_limit_gb,
        image_path=image_path,
        image_strength=image_strength,
        step_cache_ratio=step_cache_ratio,
        lora_paths=lora_paths,
        lora_scales=lora_scales,
    )

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    # tqdm only emits step bars when it believes it has a terminal; ComfyUI's
    # console is not one, so force the bar on (it is our only progress signal).
    env["PYTHONIOENCODING"] = "utf-8"

    if on_log:
        on_log("[zimage-mlx] " + " ".join(cmd))

    if image_path is not None:
        # mflux skips the first max(1, int(steps*strength)) steps when starting from an image
        skip = max(1, int(steps * float(image_strength)))
        mode = f"图生图 strength={image_strength}（实际去噪 {max(0, steps - skip)}/{steps} 步）"
    else:
        mode = "文生图"
    _say(
        f"[zimage-mlx] 开始{mode} {width}x{height} steps={steps} seed={seed} "
        f"quant={quantize} model={Path(model).name}"
    )

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        env=env,
    )
    tail: list[str] = []
    pending = b""
    code: int | None = None
    last_step = -1
    announced: set[str] = set()
    started = time.time()

    def handle(line: str) -> None:
        nonlocal last_step
        line = ANSI_RE.sub("", line).strip()
        if not line:
            return
        tail.append(line)
        del tail[:-40]
        if on_log:
            on_log(line)

        m = STEP_RE.search(line)
        if m is None:
            m = STEP_RE_INPAINT.search(line)
        if m:
            step, total = int(m.group(1)), int(m.group(2))
            if on_progress:
                on_progress(step, total)
            if step != last_step and step > 0:   # tqdm redraws, and step 0 is just its first frame
                last_step = step
                rate = RATE_RE.search(line)
                _emit_bar(_render_bar(step, total,
                                      rate.group(1).strip() if rate else "",
                                      time.time() - started),
                          final=(total > 0 and step >= total))
            return

        # non-step phases (load / encode / decode): show once, so a long load isn't silent
        ph = PHASE_RE.search(line)
        if ph and ph.group(1) not in announced:
            announced.add(ph.group(1))
            _say(f"[zimage-mlx] {line[:120]}")

    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            pending += chunk
            # tqdm redraws with \r, real output uses \n -> treat both as breaks.
            while True:
                cut = min(
                    (i for i in (pending.find(b"\n"), pending.find(b"\r")) if i >= 0),
                    default=-1,
                )
                if cut < 0:
                    break
                piece, pending = pending[:cut], pending[cut + 1:]
                handle(piece.decode("utf-8", errors="replace"))
            if should_cancel and should_cancel():
                proc.kill()
                raise ZImageRunError("已取消（ComfyUI 中断）。")
        if pending:
            handle(pending.decode("utf-8", errors="replace"))
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    if code != 0:
        joined = "\n".join(tail[-15:])
        if "could not be applied" in joined or "do not match" in joined:
            joined += (
                "\n\n提示：这个 LoRA 的权重命名和 mflux 的 Z-Image 映射对不上，"
                "常见于给 diffusers/ComfyUI 转换的 LoRA。换一个 LoRA，或先在 mflux 仓库提 issue。"
            )
        raise ZImageRunError(f"mflux 退出码 {code}。最近输出：\n" + joined)
    if not out_path.is_file():
        raise ZImageRunError(
            "mflux 正常退出但没有产出图片。最近输出：\n" + "\n".join(tail[-15:])
        )
    _say(f"[zimage-mlx] 完成，用时 {time.time() - started:.1f}s -> {out_path.name}")
    return out_path
