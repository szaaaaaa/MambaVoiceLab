// Local CU09 v6 smoke test. Never copy model weights, audio or screenshots.
const fs = require("node:fs");
const os = require("node:os");
const { join, dirname } = require("node:path");
const { createHash } = require("node:crypto");
const { spawnSync } = require("node:child_process");

const audio = ["zoom_asr", "confirm_asr"];
const plan = {
  baseline: ["gpu", ...audio, "zoom"],
  mvp: ["red", "blue", "frame", "zoom_asr", "preview", "confirm_asr", "zoom", "new_frame", "locate", "negative", "stop", "virtual_mic", "gpu"],
};
const arms = Object.keys(plan);
const json = value => JSON.stringify(value, null, 2) + "\n";
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const digest = file => fs.existsSync(file) ? hash(fs.readFileSync(file)) : null;

function scoreASR(root, rows) {
  const pairs = rows.filter(r => audio.includes(r.sample_id)).map(r => ({
    arm: r.arm, ref: r.reference, hyp: r.prediction ?? "",
    duration: Number.isFinite(r.ms) && r.ms >= 0 && r.duration_s > 0 ? r.duration_s : 0,
    seconds: r.ms / 1000,
  }));
  if (!pairs.length) return {};
  const result = spawnSync(join(root, ".venv/Scripts/python.exe"), ["-B", "-X", "utf8", "-c", String.raw`
import json, sys, unicodedata
from evaluation.asr.metrics import evaluate_asr_predictions
def clean(s):
    return "".join(c for c in s if not c.isspace() and not unicodedata.category(c).startswith("P"))
rows = json.load(sys.stdin)
scores = {}
for arm in ("baseline", "mvp"):
    items = [r for r in rows if r["arm"] == arm]
    if items:
        timed = sum(r["duration"] > 0 for r in items)
        report = evaluate_asr_predictions(
            [clean(r["ref"]) for r in items], [clean(r["hyp"]) for r in items],
            audio_durations_s=[r["duration"] for r in items], compute_times_s=[r["seconds"] for r in items])
        scores[arm] = dict(count=len(items), timed=timed, cer=report.cer, rtf=report.mean_rtf if timed else None)
print(json.dumps(scores))
`], { cwd: root, windowsHide: true, timeout: 15000, encoding: "utf8", input: JSON.stringify(pairs) });
  if (result.status !== 0) throw result.error || Error(result.stderr || "ASR 评分失败");
  return JSON.parse(result.stdout);
}

function begin(root) {
  const base = join(root, "outputs/research/CU09");
  const version = join(base, "v6");
  const started = new Date().toISOString();
  const prefix = "CU09-v6-" + started.split(".")[0].replace(/[-:]/g, "") + "Z-";
  fs.mkdirSync(base, { recursive: true });
  const prior = fs.readdirSync(base).filter(n => /^CU09-v\d+-\d{8}T\d{6}Z-\d{2}$/.test(n)).sort();
  const id = prefix + String(prior.filter(n => n.startsWith(prefix)).length + 1).padStart(2, "0");
  const dir = join(base, id);
  const sources = ["package.json", "package-lock.json", "inference/model_hub.py", "inference/asr/qwen_gguf.py",
    "inference/asr/nemotron_streaming.py", "evaluation/asr/metrics.py",
    ...fs.readdirSync(join(root, "evaluation/end_to_end")).filter(n => /^cu_.*\.cjs$/.test(n)).map(n => "evaluation/end_to_end/" + n),
    ...fs.readdirSync(join(root, "apps/computer-use")).filter(n => /\.(c?js|css|html|py)$/.test(n)).map(n => "apps/computer-use/" + n)];
  const inputs = ["docs/live/engineering/qwen-chain.html", "docs/live/engineering/qwen-chain-operators.svg",
    ...["zoom", "confirm"].map(n => "data/eval_sets/computer_use/mvp/" + n + ".wav")];
  const hashes = files => Object.fromEntries(files.map(n => [n, digest(join(root, n))]));
  const config = {
    command: "npm run computer-use:smoke", plan, repeats: 1, seed: 1216, temperature: 0,
    asr: "Qwen3-ASR 0.6B Q4_K Vulkan0 zh，静音预热 5 次", vision: "Qwen4-35B-A3B UD-IQ2_XXS mmproj-F16 b13171 CUDA0 CPU MoE",
    scoring: "去标点和空白后计算 CER，漏答按空串。RTF 为有效耗时除以各自音频时长的均值。整卡 MiB 为启动前读数与采样峰值。",
    inputs: hashes(inputs),
  };
  const design = fs.readFileSync(join(root, "docs/live/research/CU09_MVP.md"), "utf8").split("## 动态记录")[0];
  const snapshots = { "design.md": design, "config.json": json(config) };
  const lock = Object.fromEntries(Object.entries(snapshots).map(([name, data]) => [name, hash(data)]));
  snapshots["lock.json"] = json(lock);
  if (!fs.existsSync(version)) {
    fs.mkdirSync(version);
    for (const [name, data] of Object.entries(snapshots)) fs.writeFileSync(join(version, name), data, { flag: "wx" });
  }
  for (const [name, data] of Object.entries(snapshots)) {
    if (digest(join(version, name)) !== hash(data)) throw Error("CU09 v6 快照发生变化，请核对 " + name);
  }
  fs.mkdirSync(dir);
  const write = (name, data) => fs.writeFileSync(join(dir, name), data);
  for (const [name, data] of Object.entries(snapshots)) write(name, data);
  const weights = join(base, "weights.json");
  const precomputed = fs.existsSync(weights) ? fs.readFileSync(weights) : null;
  if (precomputed) write("weights.json", precomputed);
  const manifest = {
    experiment_id: "CU09", version: 6, run_id: id, parent_id: prior.at(-1) ?? null, owner: "Codex", started,
    status: "running", command: config.command, protocol: lock, sources: hashes(sources), inputs: config.inputs,
    weights_sha256: precomputed ? hash(precomputed) : null,
    weights_note: !precomputed ? "没有预生成的权重清单" : precomputed.includes("mmproj") ? "使用预生成的清单" : "清单未列出视觉投影",
    git_commit: spawnSync("git", ["rev-parse", "HEAD"],
      { cwd: root, windowsHide: true, encoding: "utf8" }).stdout?.trim() || null,
    env: { os: os.version(), cpu: os.cpus()[0]?.model, ram_bytes: os.totalmem(), node: process.version, electron: process.versions.electron },
  };
  write("manifest.json", json(manifest));
  write("samples.jsonl", "");
  for (const name of sources) {
    const copy = join(dir, "code", name);
    fs.mkdirSync(dirname(copy), { recursive: true });
    fs.copyFileSync(join(root, name), copy);
  }
  const rows = [];
  function record(row) {
    const key = row.sample_id;
    const group_id = audio.includes(key) ? "Huihui" : key === "gpu" ? "GPU" : ["red", "blue"].includes(key) ? "color" : "qwen-chain";
    const line = JSON.stringify({ group_id, repeat: 1, status: row.ok ? "ok" : "failed", ...row });
    fs.appendFileSync(join(dir, "samples.jsonl"), line + "\n");
    rows.push(JSON.parse(line));
  }
  function finish(error) {
    const planned = arms.flatMap(a => plan[a].map(n => a + "/" + n));
    const keys = rows.map(r => r.arm + "/" + r.sample_id);
    const missing = planned.filter(k => !keys.includes(k));
    const failed = keys.filter((k, i) => !rows[i].ok || !planned.includes(k) || keys.indexOf(k) !== i);
    const issues = error ? [String(error)] : [];
    let asr = {};
    try { asr = scoreASR(root, rows); } catch (e) { issues.push(String(e)); }
    const expected = { ...manifest.sources, ...config.inputs };
    const drift = Object.keys(expected).filter(n => !expected[n] || digest(join(root, n)) !== expected[n]);
    if (drift.length) issues.push("文件缺失或变化 " + drift.join(", "));
    const comparisons = {};
    for (const metric of ["cer", "rtf", "gpu_mib"]) {
      const [baseline, mvp] = arms.map(arm => metric === "gpu_mib"
        ? rows.find(r => r.arm === arm && r.sample_id === "gpu" && r.ok && Number.isFinite(r.prediction))?.prediction ?? null
        : asr[arm]?.[metric] ?? null);
      const paired = metric === "gpu_mib" || arms.every(arm =>
        asr[arm]?.[metric === "cer" ? "count" : "timed"] === audio.length && audio.every(n => keys.includes(arm + "/" + n)));
      const delta = baseline === null || mvp === null || !paired ? null : Number((mvp - baseline).toFixed(5));
      comparisons[metric] = { baseline, mvp, delta, improvement: delta === null ? null : -delta };
    }
    const fixed = [], lost = [];
    for (const key of audio) {
      const [before, after] = arms.map(arm => rows.find(r => r.arm === arm && r.sample_id === key));
      if (before && after && before.ok !== after.ok) (after.ok ? fixed : lost).push(key);
    }
    const status = issues.length || missing.length || failed.length ? "failed" : "completed";
    const summary = {
      status, planned: planned.length, actual: rows.length, passed: rows.length - failed.length, missing, failed, issues,
      asr, fixed, lost, comparisons, ci95: null, note: "空值表示缺测、未配齐、评分失败或无有效计时。单组工程预检不估算区间。",
    };
    write("summary.json", json(summary));
    write("report.md", [
      "# CU09 本地语音与视觉操作预检 · " + id, "",
      "验证本地语音、画面、确认与回读。状态 " + status + "，通过 " + summary.passed + "/" + rows.length + "，计划 " + planned.length + " 项。", "",
      "| 指标 | 基线 | MVP | 差值 |", "| --- | ---: | ---: | ---: |",
      ...Object.entries(comparisons).map(([k, v]) => "| " + [k, v.baseline ?? "缺测", v.mvp ?? "缺测", v.delta ?? "缺测"].join(" | ") + " |"),
      "", "失败或异常 " + ([...failed, ...issues].join("，") || "无"), "", "未运行 " + (missing.join("，") || "无"), "",
      summary.note + " GPU 读数包含其他进程。结果不能推断真人操作速度。", "",
      "在仓库根目录运行 `npm run computer-use:smoke`。逐例核对 samples.jsonl。" +
        (status === "completed" ? "接续 CU01 的人工样本验证。" : "核对失败点并修复后换运行 ID 重查。"), "",
    ].join("\n"));
    const checksums = Object.fromEntries(fs.readdirSync(dir).filter(n => n !== "manifest.json" && n !== "code")
      .filter(n => fs.statSync(join(dir, n)).isFile()).map(n => [n, digest(join(dir, n))]));
    write("manifest.json", json({ ...manifest, status, ended: new Date().toISOString(), checksums }));
    return summary;
  }
  return { dir, record, finish };
}

module.exports = { begin };
