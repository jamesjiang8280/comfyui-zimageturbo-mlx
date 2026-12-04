// Live progress overlay for "ZImage MLX Sampler".
//
// Python sends a custom event ("zimage-mlx.progress") on every denoise step:
//   { node, phase, step, steps, overall }
// and the built-in bar (comfy.utils.ProgressBar with node_id) fills 0-100 across
// the whole run. This draws both numbers on the node body:
//   ▸ 采样 3/9 (33%)   总进度 62%
// so the per-step percentage and the run-wide percentage are visible at once.

import { app } from "../../scripts/app.js";

const EXT = "zimage.mlx.progress";
const NODE = "ZImage MLX Sampler";
const EVENT = "zimage-mlx.progress";

function api() {
  return app.api ?? window.comfyAPI?.api?.api ?? null;
}

function nodeById(id) {
  const graph = app.graph;
  if (!graph) return null;
  const n = Number(id);
  return graph.getNodeById?.(n) ?? graph._nodes_by_id?.[n] ?? null;
}

function setStatus(node, text) {
  node._zimageStatus = text;
  node.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: EXT,

  async setup() {
    const a = api();
    if (!a) return;
    a.addEventListener(EVENT, (e) => {
      const d = e?.detail ?? {};
      const node = nodeById(d.node);
      if (!node) return;
      const pct = d.steps > 0 ? Math.round((100 * d.step) / d.steps) : 0;
      const overall = d.overall ?? 0;
      if (d.phase === "完成") {
        setStatus(node, `完成 · 100%`);
      } else if (d.phase === "MAT 预填充") {
        setStatus(node, `MAT 预填充… 总进度 ${overall}%`);
      } else {
        setStatus(node, `${d.phase} ${d.step}/${d.steps} (${pct}%)   总进度 ${overall}%`);
      }
    });

    // clear the text when a new prompt starts
    const clearAll = () => {
      for (const n of app.graph?._nodes ?? []) {
        if (n._zimageStatus) setStatus(n, "");
      }
    };
    a.addEventListener("execution_start", clearAll);
    a.addEventListener("execution_error", clearAll);
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;

    const onDraw = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (ctx) {
      const r = onDraw?.apply(this, arguments);
      const txt = this._zimageStatus;
      if (!txt || this.flags?.collapsed) return r;

      ctx.save();
      ctx.font = "12px monospace";
      const w = ctx.measureText(txt).width + 16;
      const h = 20;
      const x = 10;
      const y = (this.size?.[1] ?? 0) - h - 6;
      ctx.fillStyle = "rgba(20, 24, 28, 0.82)";
      ctx.beginPath();
      ctx.roundRect?.(x - 2, y, w, h, 5);
      ctx.fill?.();
      ctx.fillStyle = txt.startsWith("完成") ? "#8ec07c" : "#e5c07b";
      ctx.fillText(txt, x + 6, y + 14);
      ctx.restore();
      return r;
    };
  },
});
