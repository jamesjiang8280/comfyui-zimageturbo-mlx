# comfyui-zimageturbo-mlx

Run **[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)** on Apple Silicon through
**MLX**, inside ComfyUI.

ComfyUI's built-in Z-Image nodes run on PyTorch/MPS. On a Mac the same weights run several times
faster through [mflux](https://github.com/filipstrand/mflux)'s MLX implementation — these nodes are
a thin ComfyUI wrapper around mflux's `z-image-turbo` CLI, plus a converter for the community
finetunes that only exist as ComfyUI single-file checkpoints.

```
ComfyUI (Python) ──subprocess──▶ mflux z-image-turbo CLI (MLX) ──▶ PNG ──▶ IMAGE
```

---

## Highlights

- **Two nodes, no graph surgery.** `ZImage MLX Loader` → `ZImage MLX Text to Image` → `SaveImage`.
- **Model dropdown** scanning your MLX snapshots and ComfyUI single-file checkpoints automatically.
- **Finetune friendly.** Point it at a `models/unet/*.safetensors` Z-Image DiT and it converts
  (ComfyUI keys → diffusers keys, fused QKV split) and quantizes it on first use.
- **Works on a 24 GB Mac.** 1024² / 8 steps in ~60 s at 4.3 GB peak with a disk-quantized model.
- **Live progress** in the ComfyUI console and progress bar.

## Requirements

| | |
|---|---|
| OS / chip | macOS on Apple Silicon (arm64) |
| ComfyUI | any recent version |
| Python | 3.10+ with [mflux](https://github.com/filipstrand/mflux) installed (`pip install mflux`) |
| RAM | 16 GB minimum with 4-bit weights, 24 GB+ comfortable |

## Install

```bash
cd ~/ComfyUI/custom_nodes
git clone https://github.com/<you>/comfyui-zimageturbo-mlx.git
```

Restart ComfyUI. The nodes appear under the **ZImage MLX** category.

### Point it at mflux

The nodes do not import mflux (its pinned `mlx`/`transformers` would fight ComfyUI's). They run it in
a subprocess, so they need an interpreter that can import `mflux.models.z_image`:

- if a sibling `custom_nodes/comfyui-qwen21-mlx/.venv` exists, it is used automatically;
- otherwise set it explicitly:

```bash
export ZIMAGE_MLX_PYTHON=/path/to/python-with-mflux
```

Check from a shell:

```bash
python3 -c "import mflux.models.z_image.cli.z_image_turbo_generate" && echo ok
```

## Getting weights

Three ways — pick one:

**A. Let mflux download the base model** (simplest; ~33 GB of fp32 originals)

Select `Tongyi-MAI/Z-Image-Turbo` in the dropdown and run once.

**B. Pre-download the snapshot** (~33 GB, visible on disk, reusable by the converter)

```bash
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1   # if hf.co is slow/blocked
python -m huggingface_hub.commands.huggingface_cli download Tongyi-MAI/Z-Image-Turbo \
    --local-dir ~/ComfyUI-Shared/models/MLX/Z-Image-Turbo \
    --include "transformer/*" "text_encoder/*" "vae/*" "tokenizer/*" "scheduler/*" "model_index.json"
```

**B2. Fetch the shared base assets (~8.2 GB, or ~20 GB with the DiT)**

A single-file finetune is only the DiT; converting it needs the Qwen3-4B encoder, the FLUX AE and the
tokenizer as a `--base`. If you do not have a snapshot yet:

```bash
python3 scripts/fetch_base_assets.py                    # shared components only (~8.2 GB, --base use)
python3 scripts/fetch_base_assets.py --with-transformer  # + the 12.3 GB bf16 DiT -> runnable model
```

The DiT comes from `mlx-community/Z-Image-Turbo-bf16` (half the bytes of the fp32 original); the rest
from `Tongyi-MAI/Z-Image-Turbo`, through hf-mirror with ranged resume (huggingface_hub stalls / 401s
on Xet for this repo).

> A directory holding only the shared components is **not** a runnable model — `transformer/` needs
> `*.safetensors` or mflux fails with `No safetensors files found`. The Loader now rejects such a
> snapshot up front and prints the command above.

On a 24 GB machine, quantize the bf16 snapshot once so loads don't thrash:

```bash
mflux-save --model ~/ComfyUI-Shared/models/MLX/Z-Image-Turbo \
           --path  ~/ComfyUI-Shared/models/MLX/Z-Image-Turbo-q4 --quantize 4
```

**B1. Fetch only the shared base assets (~8.2 GB)**

A single-file finetune is only the DiT; converting it needs the Qwen3-4B encoder, the FLUX AE and the
tokenizer as a `--base`. If you do not have a snapshot yet:

```bash
python3 scripts/fetch_base_assets.py          # -> ~/ComfyUI-Shared/models/MLX/Z-Image-Turbo
```

It pulls `text_encoder/ vae/ tokenizer/ scheduler/` from `Tongyi-MAI/Z-Image-Turbo` through
hf-mirror with ranged resume (huggingface_hub stalls / 401s on Xet for this repo).

**C. Use a ComfyUI single-file finetune** (what most community models are)

Put the `.safetensors` in `ComfyUI-Shared/models/unet/`, select it in the dropdown, and leave
`auto_prepare` on. First run converts and quantizes it (~15 min, one-off):

```
unet/foo.safetensors ──▶ models/MLX/foo/      (bf16, ~12 GB)
                     └─▶ models/MLX/foo-q4/   (4-bit, ~5.5 GB, used at run time)
```

A `.source` marker is written into the `-q4` directory, so selecting the same file again reuses it.

## Nodes

### ZImage MLX Loader

| input | notes |
|---|---|
| `model` | dropdown: MLX dirs under `models/MLX/*`, single files under `models/unet/*`, plus the HF repo id |
| `quantization` | `4` (default) / `8` / `6` / `bf16`. Ignored for already-quantized dirs |
| `auto_prepare` | convert + quantize a single-file checkpoint on first use |
| `low_ram` | slower, less memory |
| `cache_limit_gb` | cap the MLX cache, `0` = mflux default |
| `verbose` | forward all mflux output to the ComfyUI console |

New model files do not appear in the dropdown live — click **Refresh** in ComfyUI (or restart).

### ZImage MLX Text to Image

| input | default | notes |
|---|---|---|
| `prompt` | — | Chinese and English both work well |
| `width` / `height` | 1024 | multiples of 32, 256–1536 |
| `steps` | 9 | distilled model: 8–9 is the design point |
| `seed` | 42 | low seed variance is a model trait |

There is deliberately **no** `guidance` or `negative_prompt`: Z-Image Turbo is guidance-distilled,
so mflux forces guidance to 0 and never encodes a negative prompt.

Console output while running:

```
[zimage-mlx] 开始生成 1024x1024 steps=8 seed=42 quant=4 model=foo-q4
[zimage-mlx] 采样 [███░░░░░░░░░░░░░░░░░░░░░] 1/8  12%  1.92s/it  已用 3s
[zimage-mlx] 采样 [██████░░░░░░░░░░░░░░░░░░] 2/8  25%  1.71s/it  已用 6s
...
[zimage-mlx] 采样 [████████████████████████] 8/8 100%  1.44s/it  已用 14s
[zimage-mlx] 完成，用时 59.5s -> zimage_42_1024x1024.png
```

On a real terminal the bar rewrites the same line (`\r`) instead of scrolling; when stdout is a log
file (ComfyUI Desktop) it appends one line per step so nothing is lost.

## ControlNet

Z-Image-Turbo has an official **Union ControlNet** — one checkpoint that accepts five hint types:

```
alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1
└── Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors   6.71 GB
```

Drop it anywhere under `~/ComfyUI-Shared/models/MLX/` (scanned recursively) and pick it in the
`controlnet_model` dropdown.

The graph is split the way ComfyUI users expect — a ControlNet node and a Sampler node:

```
ZImage MLX Loader ─────────────────────────────┐
LoadImage (source photo) ─▶ ZImage MLX ControlNet ─▶ ZImage MLX Sampler ─▶ SaveImage
```

### ZImage MLX ControlNet

| input | notes |
|---|---|
| `control_image` | **the original photo** — see below |
| `control_type` | `canny` / `depth` / `pose` / `hed` / `mlsd` |
| `control_strength` | per-control weight, model card recommends 0.65–1.0 |
| `controlnet_strength` | global multiplier |
| `controlnet_model` | dropdown over the Union checkpoints found on disk |

**Outputs**

| output | contents |
|---|---|
| `control` | the bundle the Sampler consumes (`ZIMAGE_MLX_CN`) |
| `control_image_preview` | the **preprocessed** hint as an `IMAGE` — wire it to `PreviewImage` to see the canny/depth/pose/hed/mlsd map the model actually received |

The hint is rendered once, in the node, by the same mflux function the sampler used to run
invisibly (`ZImageControlnetUtil._preprocess`). The Sampler then passes `--preprocessed`, so the
signal is not processed twice:

![hint output](samples/sample_controlnet_hint_output.png)

⚠️ **Feed the raw photo, not a preprocessed hint.** In mflux `control_type` is not a label: before
encoding it runs the matching preprocessor itself (`canny`→OpenCV Canny, `depth`→DepthPro,
`pose`→OpenPose, `hed`→HED, `mlsd`→OpenCV LSD). Handing it a skeleton it will happily try to detect
a person *inside the skeleton* and produce mush. Because of that you also do **not** need
`comfyui_controlnet_aux` in the graph.

### ZImage MLX Sampler

Takes the optional `control` output. Without it the node is a plain text-to-image sampler, so one
sampler serves both workflows.

| input | default | notes |
|---|---|---|
| `prompt` | — | |
| `width` / `height` | 1024 | multiple of 32, 256–1536; **ignored when `image` is connected** |
| `steps` | 8 | 8–9 is the distilled design point |
| `seed` | 42 | |
| `image` (optional) | — | connect → **image-to-image**; unconnected → text-to-image |
| `image_strength` | 0.6 | only used with `image`: how far to repaint (mflux default 0.4) |
| `control` (optional) | — | output of `ZImage MLX ControlNet` |

### LoRA

`Z-Image-Turbo MLX LoRA` applies a Z-Image LoRA to the model config; chain several nodes to stack them.

```
ZImage MLX Loader ─▶ ZImage MLX LoRA ─▶ (LoRA …) ─▶ ZImage MLX Sampler
```

| input | default | notes |
|---|---|---|
| `zimage_mlx_model` | — | from the Loader (or another LoRA node) |
| `lora` | none | every `.safetensors`/`.sft` under `models/loras/z-image`, scanned recursively |
| `strength` | 1.0 | −4…4; 0.6–0.8 is gentler, negative inverts |
| `enabled` | true | off = passthrough for A/B |

The list comes from ComfyUI's `folder_paths` when available, so `extra_model_paths.yaml` and
`ZIMAGE_MLX_LORAS_DIR` both work. mflux merges the deltas at model build time, so the sampler passes
them to the driver as repeated `--lora PATH SCALE` (the LoRA is baked into the weights by default).

First run with a LoRA costs a few extra seconds (load + merge); measured 20 MB LoRA at 512²/4 steps:
8.8 s without, 16.8 s with (that includes the merge, not just sampling).

### LoRA stack (multi-slot)

`Z-Image-Turbo MLX LoRA Stack` holds several LoRAs in one node instead of chaining loaders.

- shows **2 slots** by default; `＋ 添加 LoRA 槽` reveals one more pair (up to **10**) and
  `－ 删除最后槽` removes the last one (down to 1), always with the `lora` row above `strength`
- empty slots (`none`) are ignored, so unused slots cost nothing
- the web extension in `web/zimage_lora_stack.js` does the show/hide; every slot is declared as an
  optional input on the Python side, so the values always map to real inputs

```
ZImage MLX Loader ─▶ ZImage MLX LoRA Stack ─▶ ZImage MLX Sampler
```

Measured (512², 4 steps, seed 7): no LoRA 57.9 s, one LoRA 95.9 s, two LoRAs 33.6 s — the spread is
model reload noise between subprocesses, not the LoRAs themselves; what matters is that the two-LoRA
render differs from the one-LoRA one (mean pixel diff 8.5).

⚠️ Not every Z-Image LoRA loads. mflux maps a specific key layout; adapters converted from a
different naming scheme fail with `240 of the 240 layers … could not be applied`. In this machine's
collection `hina_zImageTurbo_asianMix_v7.0-R-rev1_fp32.safetensors` is one of those — the runner now
appends a hint explaining it is a LoRA/model mapping mismatch rather than a broken file.

### 参数错位的教训（widgets_values 是位置敏感的）

ComfyUI 的工作流 JSON 里 `widgets_values` **按位置**对应 `object_info` 的输入顺序，写错顺序不会报错，
只会让界面上的参数错位。这次踩到的三处：

| 节点 | 正确顺序 | 之前写错成 |
|---|---|---|
| `ImageCrop` | `width, height, x, y` | `x, y, width, height` |
| `ImageScale` | `upscale_method, width, height, crop` | `width, height, upscale_method, crop` |
| `ZImage MLX Sampler` | `…, seed, control_after_generate, …` | 少了 `control_after_generate`，后面全部前移一位 |

另外 `control_after_generate` 只是前端控件，**不能**出现在 API 请求里；节点的 `inputs` 槽也必须显式
声明（名字要和 `object_info` 一致），否则连线解析不到。

验证方法：把工作流 JSON 按同一套位置规则转成 API prompt 再 `POST /prompt`，能跑通就说明参数没错位。

### 为什么 inpaint 路径以前没有逐步骤进度

`stream_process` 只认 tqdm 的 `3/9 [` 格式，而 `zimage_inpaint_run.py` 打印的是
`[inpaint] step 3/9 sigma=…`，正则匹配不上 → 既没有控制台进度条，也不会触发
`on_progress`（所以节点上的百分比同样不动）。

修复：加了第二条正则 `step\s+(\d+)\s*/\s*(\d+)`，两条路径（tqdm / 自研驱动）都能解析。

```
[zimage-mlx] 采样 [█████████████░░░░░░░░░░░] 5/9  55%  已用 5s  剩余 4s
[zimage-mlx] 采样 [████████████████████████] 9/9 100%  已用 12s
```

### 实时进度（节点上的百分比）

采样器现在同时给出两层进度：

| 位置 | 内容 | 来源 |
|---|---|---|
| 节点底部文字 | `采样 3/9 (33%)   总进度 62%` | `web/zimage_progress.js` 监听自定义事件 `zimage-mlx.progress` |
| 节点进度条 | 0–100（整轮进度） | `comfy.utils.ProgressBar(100, node_id=…)` |
| 顶部全局条 | 同上 | 同上（ComfyUI 会显示当前节点的进度） |
| 控制台 | 每步一行 `[zimage-mlx] 采样 [███…] 3/9 33% …` | 驱动脚本的 stderr |

进度模型：MAT 预填充 0–25%，采样 25–95%，解码/收尾到 100%。节点用 `hidden: {"unique_id": "UNIQUE_ID"}`
拿到自己的 id，事件里带回 `node / phase / step / steps / overall`，前端按 id 找到节点绘制。

### Outpaint 工作流（已端到端验证）

`Z-Image-Turbo MLX Outpaint.json` 现在是四步链路，并用 ComfyUI 的 `/prompt` API 实跑过（1376×768，success）：

```
LoadImage → ImageCrop（裁黑边，本图 左45/右35）
          → ImageScale（1024×768）
          → ImagePadForOutpaint（左右 176 → 1376×768，输出 IMAGE+MASK）
          → ZImage MLX Sampler（prefill=mat-crop, stride=128, gaussian, denoise=0.85）
          → SaveImage
```

两个曾经踩到的坑，现在在工作流里修掉了：

| 现象 | 原因 | 修复 |
|---|---|---|
| 输出被压成 1536×1536 | `_snap32` 把按图片推导的尺寸也 clamp 到 1536 | 图片尺寸路径不再上限裁剪（`hi=None`） |
| 左右出现深色竖带 | 没裁原图黑边，缩放后 ~22/17px，正好落在遮罩生长区 | 默认启用 `ImageCrop`(45/0/1968/1536) |

实测：MAT 预填充 3×8 窗口（stride 128 / gaussian）→ Z-Image 9 步精修，整张约 3 分半，输出干净连续。

### MAT 预填充（已打通，含尺度修正）

MAT（Mask-Aware Transformer，Places512）已装好：

| 位置 | 说明 |
|---|---|
| 权重 | `~/ComfyUI-Shared/models/inpaint/MAT_Places_512_fp16.safetensors`（119 MB，`spacepxl/MAT-inpainting-fp16`） |
| 架构包 | `custom_nodes/ComfyUI-Inpaint-Nodes`（Acly，GPL-3.0，**运行时依赖，未内联进本仓库**） |

采样器的 `prefill` 现在有 5 个档：

| 值 | 行为 |
|---|---|
| `none` | 上游已填好，直接精修 |
| `mat-crop` | **MAT 按 512 原生窗口分块填充（推荐）**，纹理尺度不丢 |
| `mat` | MAT 整图缩放到 512 再放大（瓷砖会被放大 3 倍） |
| `opencv` | Telea 修补 |
| `mirror` | 镜像 |

`mat-crop` 的做法：以 512×512 原生分辨率窗口扫过遮罩带，重叠处按权重融合，只把白区写回，
所以填充的纹理尺度和原图一致。两个参数可调：

| 参数 | 默认 | 说明 |
|---|---|---|
| `mat_stride` | 256 | 窗口步长（32–512）。越小重叠越多、越慢但越平滑；512 = 不重叠 |
| `mat_blend` | hanning | 融合核：`hanning`（最平滑）/ `linear` / `gaussian` / `average`（会出现窗口接缝） |

实测（1376×768，只测预填充本身的窗口接缝，倍数越小越好）：

| stride / blend | 窗口数 | 左带接缝 | 右带接缝 |
|---|---|---|---|
| 512 / average | 2×3 | **8.6×** | 2.4× |
| 256 / hanning | 2×5 | 3.6× | 2.2× |
| **128 / gaussian** | 3×8 | **2.4×** | **2.1×** |

耗时：stride 256 ≈ 20 s 预填充，stride 128 ≈ 40 s；整张（含 Z-Image 精修）约 95–110 s。实测 1376×768、9 步：

| 组合 | 左带 | 右带 | 结论 |
|---|---|---|---|
| mat（整图） + ZI 0.8 | 蓝色大瓷砖（尺度偏大） | 自然 | 干净但尺度错 |
| **mat-crop + ZI 0.85** | **细瓷砖、尺度正确** | 自然 | **最佳**（约 95 s） |
| opencv + ZI 1.0（渐进 3 段） | 尺度对、有白色伪影 | 自然 | 次选 |

MAT 预填充在 ComfyUI 的 Python 里跑（需要 torch），完成后再交给 mflux 驱动做精修，两者通过临时
PNG 交接；`ZIMAGE_MLX_MAT_PKG` 可覆盖架构包路径，`models/inpaint/MAT_*.safetensors` 会被自动发现。

### MAT 预填充（已下载并实测）

MAT（Mask-Aware Transformer，Places512）已放到 `~/ComfyUI-Shared/models/inpaint/MAT_Places_512_fp16.safetensors`
（119 MB，来自 `spacepxl/MAT-inpainting-fp16`；加载器用 chaiNNer/spandrel 的 `mat` 包，Acly 的
ComfyUI-Inpaint-Nodes 自带）。

实测（1376×768、9 步、mask_grow 40）：

| 预填充 | Z-Image denoise | 左带 | 右带 | 备注 |
|---|---|---|---|---|
| 无（灰） | 1.0 | 灰 | 灰 | 会被原样保留 |
| Telea | 0.6 / 0.75 | 灰/糊 | 灰 | 不值得保留 |
| Telea | 1.0 | 瓷砖尺度对，但有白色伪影 | 水面 | 渐进 3 段时最好 |
| **MAT** | 0.6 | 偏玻璃感 | 水面 | 保守，细节少 |
| **MAT** | **0.8** | 蓝色大瓷砖（尺度偏大） | 水面自然 | **无伪影，整体最干净** |

结论：MAT 预填充能把“死灰带”彻底消掉，但它的填充分辨率固定 512，放大会让瓷砖尺度偏大；
Telea + 1.0 反而保住了尺度。要两者兼得，需要**把 MAT 只作用在窄带上**（裁 512 上下文 → 填充 → 贴回），
这是下一步可做的事。

### 渐进式扩图（本地可用的最佳方案）

MAT/LaMa 权重在当前网络下拿不到（HF 上只有 ONNX 版，但它引用缺失的 `mat.safetensors` 外部数据；
GitHub 也不可达），所以改用**分段扩图**达到类似效果：每次只扩几十像素，让新区域紧贴“刚刚生成好的内容”。

实测（图 939×768 → 1376×768，9 步，denoise 1.0，prefill opencv）：

| 阶段 | 画布 | 每侧新增 |
|---|---|---|
| 1 | 1088×768 | 74 px |
| 2 | 1248×768 | 80 px |
| 3 | 1376×768 | 64 px |

结果左壁瓷砖透视连续、头发延续、右侧髋部与水面接上，**明显优于一次性扩 218px**（后者会出现悬空的手、
瓷砖尺度突变）。代价是 3 次采样（≈3 分钟）。

脚本用法（三段串联）：

```bash
# 每段都用上一段的输出作为下一段的底图
python zimage_inpaint_run.py --image stage1.png --mask stage1_mask.png \
    --prefill opencv --denoise 1.0 --width 1088 --height 768 ...
```

注意 `denoise` 在 prefill=opencv 时要 **1.0**：0.6~0.75 会保留 Telea 抹出的灰，反而更糟。

### 模型路径自动发现（换安装目录不会失效）

ComfyUI 的共享目录换过位置（`~/ComfyUI-Shared` → `~/Comfy/ComfyUI-Shared`），写死路径会直接导致
「找不到 MAT 权重」「下拉里没有本地模型」。现在的查找顺序：

1. `folder_paths.get_folder_paths(<子目录>)`（尊重 `extra_model_paths.yaml`）
2. `~/ComfyUI-Shared/models/<子目录>`
3. `~/Comfy/ComfyUI-Shared/models/<子目录>`
4. `~/*/ComfyUI-Shared/models/<子目录>` 与 `~/*/Comfy/ComfyUI-Shared/models/<子目录>`

`mlx_root()`（模型下拉）、`mat_weights_path()`（MAT 权重）、`lora_root()`（LoRA 下拉）都走这套逻辑，
也可以分别用 `ZIMAGE_MLX_MODELS_DIR` / `ZIMAGE_MLX_LORAS_DIR` / `ZIMAGE_MLX_MAT_PKG` 覆盖。

### 参考工作流解析：预填充 + 部分去噪

社区那套「超高清 Z-Image 扩图」不是纯扩散重绘，而是三段式：

1. `ImagePadForOutpaint` 扩画布 → `GrowMaskWithBlur` 软化遮罩；
2. **`INPAINT_InpaintWithModel` + MAT/LaMa 权重**把空区先“填死”（真实感的色块/结构/水面）；
3. `SetLatentNoiseMask` + `KSampler(denoise=0.6, steps=9, cfg=1)` 只对这个已填好的画布做**精修**；
   提示词由 `Qwen3_VQA` 看图生成，末尾再挂一个 Unblur LoRA 提升锐度。

关键点：**扩散模型不从噪声画空区，只修预填充**。这正好绕开我们之前“灰底 → 模型乱画/保留”的死结。

Sampler 现在支持等价参数：

| 参数 | 说明 |
|---|---|
| `prefill` | `none` 画面已由上游填好（推荐，配 MAT/LaMa）；`opencv` 用 Telea 修补；`mirror` 镜像 |
| `denoise` | 0.6 ≈ 只精修（同参考工作流）；1.0 = 整块重画（旧行为） |

实测（1376×768、9 步）：

| prefill | denoise | 结果 |
|---|---|---|
| opencv | 0.6 | 空区仍是灰（Telea 在 218px 宽带上只能抹灰，模型不敢改） |
| mirror | 0.6 | 镜像出“第二个脸”，鬼影 |
| opencv | **0.85** | 水面/瓷砖补上，但有残留伪影（悬空的手） |
| 无（上游已填） | **0.6** | 参考工作流的效果；需要 MAT/LaMa 权重 |

结论：**预填充的质量决定上限**。Telea 只能抹灰，镜像会复制人体；想要参考工作流那种效果，装一个
轻量 inpaint 模型（`MAT_Places512_G_fp16`，约 250MB，ComfyUI-Inpaint 节点包自带），把它的输出接到
`image`、`prefill=none`、`denoise=0.6` 即可。

### True latent inpainting (mask = only repaint that area)

Connecting `mask` to the Sampler no longer composites afterwards — it switches to `scripts/
zimage_inpaint_run.py`, which runs the denoise loop itself and pins the unmasked region to the
*original latents, noised to the current sigma*, at every step (the ComfyUI `VAEEncodeForInpaint`
algorithm). Only the white area is generated, so there is no second rendering to seam against.

| input | meaning |
|---|---|
| `mask` | white = repaint, black = keep pixel-exact |
| `mask_feather` | dilate the mask outward by N px before feathering (default 40) |

Measured on a 2048×1536 pool photo, extended to 1376×768 (176 px bands), 8 steps:

| approach | subject change | band | seam |
|---|---|---|---|
| img2img + post-composite (old) | 2.6 | filled | black/grey stripe, boundary gradient 25× the image average |
| **latent inpainting** | **4.2** | filled with real water | no stripe; boundary gradient 6.2 → **4.9** with feather 40 |

Two practical notes that came out of the sweep:

* **Crop black borders first.** This photo carries 45 px / 35 px of pure black on the left/right; that
  edge is what looked like a "seam" (110 → 41 luma across one pixel). After cropping it the same
  pipeline looked continuous.
* **Give the band mirrored content (`--mirror-fill`, on by default).** Filling with the graph's grey
  pad makes the model invent water right up to the subject's silhouette; mirroring the adjacent
  content into the band first means it has hair/body/water to continue. This is what finally made the
  left band continue the hair and the right band continue the hip instead of cutting them off.
* **Say what should continue in the prompt.** "黑色长发向左侧延伸，白色比基尼与薄纱裙向右侧延续，
  画面连续" — without it the model fills the band with generic water.
* **Feather outward, not inward.** Blurring the mask symmetrically drags the padded grey into the new
  area (a visible grey strip); dilating first (`mask_grow`) puts the transition on real photo pixels.

### Mask / outpainting (扩图)

The Sampler takes an optional `mask` (`MASK`): **white = regenerate, black = keep the input
pixels** — the same convention as ComfyUI's inpainting nodes, so `ImagePadForOutpaint` plugs straight
in.

```
LoadImage ─▶ ImagePadForOutpaint ─┬─ IMAGE ─┐
                                  └─ MASK ──┴─▶ ZImage MLX Sampler ─▶ SaveImage
```

mflux's Z-Image pipeline has no mask argument, so the node does the masking itself: the model repaints
the whole canvas and the result is composited back through the (feathered) mask. The masked-out area
therefore stays pixel-identical — measured mean difference 1.7 on the kept region.

⚠️ **`image_strength` must be low for outpainting (0.1–0.2).** It is a *retention* value, so a high
strength reproduces the padded grey border almost exactly:

| strength | border after generation |
|---|---|
| 0.30 | flat grey, std 1.4 (nothing invented) |
| 0.15 | real content, std 31.3 |

`mask_feather` (0–256) softens the seam; 32–64 works well.

**Wire the mask from `ImagePadForOutpaint`'s MASK output, not from `LoadImage`.** LoadImage's mask is
the image's alpha channel — usually all black — which keeps the whole frame and repaints nothing. The
sampler now logs a warning when the mask is entirely black or entirely white, and accepts `[H,W]`,
`[B,H,W]` and `[B,H,W,C]` masks (it used to crash on a batched mask). A reference graph ships as
`workflows/zimage_turbo_outpaint_mlx.json`.

### EasyCache (step reuse)

`Z-Image-Turbo MLX EasyCache` sits between the Loader and the Sampler and turns on mflux's
TeaCache-style `StepCache`: the steps whose sigma changes least are skipped and the previous step's
prediction is reused. It is config-in / config-out, so it can be dropped in or bypassed for A/B.

```
ZImage MLX Loader ─▶ ZImage MLX EasyCache ─▶ ZImage MLX Sampler
```

| input | default | notes |
|---|---|---|
| `enabled` | true | off = straight passthrough |
| `reuse_ratio` | 0.15 | share of steps to skip; 8 steps → 0.15 skips 1, 0.3 skips 2 |

Measured at 512² / 8 steps on a 4-bit snapshot:

| ratio | skipped | time | mean pixel difference vs no cache |
|---|---|---|---|
| 0 | — | 30.2 s | — |
| 0.15 | 1/8 | 24.6 s | 7.2 |
| 0.30 | 2/8 | 21.1 s | 11.6 |

mflux disables its cache below 10 steps; the driver lowers that floor to 2 because Z-Image-Turbo
lives at 8–9 steps, and it never skips the first step. The sampler prints how many steps were skipped
when the run finishes.

The ControlNet path does **not** use the cache (mflux's ControlNet pipeline has no cache hook), so the
node is a passthrough there and the sampler says so in the console.

### Image-to-image

Connect an `IMAGE` and the sampler switches to encode → denoise → decode. The output size follows the
**input image** (snapped to a multiple of 32); the `width`/`height` widgets are ignored, so a 768×512
photo comes back 768×512.

`image_strength` maps to mflux's `--image` strength, which is **how much of the input is kept**, not
how hard it is repainted — the direction is the opposite of ComfyUI's `denoise`:

```
init_time_step = max(1, int(steps * strength))      # mflux
latents = (1 - sigma) * encoded_image + sigma * noise
```

A larger strength starts denoising later in the schedule, so less noise is mixed in and the output
stays closer to the input. Measured on a 768×512 photo (8 steps):

| strength | mean pixel distance from input | effect |
|---|---|---|
| 0.3 | 26.4 | heavy repaint — composition survives, subject is redrawn |
| 0.6 | 12.9 | clear edit, subject kept (node default) |
| 0.9 | 5.0 | light touch-up, nearly the same picture |
| 1.0 | ≈ 0 | basically returns the input |

Because the first `max(1, int(steps * strength))` steps are skipped, a high strength also runs
*fewer* denoise steps (0.9 with 8 steps = 1 step of work), which is why it is fast and barely
changes anything. The node prints the effective count in the console.

`0.05` (the minimum) is close to pure text-to-image; there is no "0 = ignore image", because mflux
only enters the image-to-image path when strength > 0.

`control` and `image` are mutually exclusive: mflux's ControlNet CLI has no `--image`, so the node
raises a clear error rather than silently ignoring one of them.

### Verified hint types

Same source photo, four control types, 512² / 8 steps, 4-bit finetune as base:

![control types](samples/sample_controlnet_types.png)

All four follow the subject's pose and framing while changing material/background per the prompt.
`hed` uses the same native-MLX HED port (weights from `lllyasviel/Annotators`) but was not exercised
in this test run.

Timing: 512²/4 steps ≈ 25 s, 512²/8 ≈ 42 s, 768²/8 ≈ 72 s (control runs are slower than plain
text-to-image because the hint is VAE-encoded every call).

## Workflows shipped

| file | graph |
|---|---|
| `workflows/zimage_turbo_mlx.json` | Loader → Sampler → Save (text-to-image) |
| `workflows/zimage_turbo_i2i_mlx.json` | Loader + LoadImage → Sampler → Save (image-to-image) |
| `workflows/zimage_turbo_controlnet_mlx.json` | Loader + LoadImage → ControlNet → Sampler → Save + hint preview |

## Performance (measured, M5 / 24 GB)

| setup | time | peak MLX memory |
|---|---|---|
| 512² / 4 steps, bf16 weights | 709 s | 12.95 GB (heavy swap) |
| 512² / 4 steps, 4-bit on disk | 12 s | ~4.4 GB |
| 768² / 8 steps, 4-bit | 34 s | 4.41 GB |
| 1024² / 8 steps, 4-bit | 60 s | 4.34 GB |
| ControlNet canny, 512² / 4 steps | 22 s | — |
| ControlNet canny, 768² / 8 steps | 72 s | — |

The first row is the important one: on 24 GB, loading 12.3 GB of bf16 DiT plus an 8 GB text encoder
thrashes. **Quantize to disk once** and everything is fine:

```bash
mflux-save --model ~/ComfyUI-Shared/models/MLX/foo \
           --path  ~/ComfyUI-Shared/models/MLX/foo-q4 \
           --quantize 4
```

<details>
<summary>More samples</summary>

![1024x1024](samples/sample_1024x1024_8steps.png)

</details>

## Converting a single-file checkpoint manually

The node does this for you, but the script is usable standalone:

```bash
python3 scripts/convert_zimage_checkpoint.py --input model.safetensors --check   # mapping only, seconds
python3 scripts/convert_zimage_checkpoint.py --input model.safetensors \
    --out ~/ComfyUI-Shared/models/MLX/foo --base ~/ComfyUI-Shared/models/MLX/Z-Image-Turbo
```

`--check` prints a table of tensor counts and fails loudly if upstream renames anything:

```
源张量(展开 qkv)   : 521
模型参数            : 521
无对应映射规则      : 0
形状不一致          : 0
模型里没被填上的参数: 0
RESULT: OK
```

Only the DiT comes from your file — the text encoder (Qwen3-4B), FLUX AE and tokenizer are borrowed
from `--base`, which must be a complete snapshot.

## Troubleshooting

| symptom | fix |
|---|---|
| `找不到能运行 mflux Z-Image 的 Python 环境` | set `ZIMAGE_MLX_PYTHON` to an interpreter with mflux |
| `Value not in list` for `model` | the file was added after ComfyUI started — **Refresh** |
| `选中的单文件不存在` | the checkpoint moved; re-pick it in the dropdown |
| generation takes ~10 min | you are running bf16 weights on a small machine — quantize to disk |
| out of memory | lower resolution, enable `low_ram`, set `cache_limit_gb` |
| download stalls | `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1` |

## License

MIT — see [LICENSE](LICENSE). Model weights are Apache-2.0 (Tongyi-MAI).

## Credits

- [Tongyi-MAI/Z-Image](https://github.com/Tongyi-MAI/Z-Image) — the model
- [mflux](https://github.com/filipstrand/mflux) — MLX inference runtime, which does the actual work
- ComfyUI — the graph
