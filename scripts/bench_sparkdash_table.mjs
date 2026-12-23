#!/usr/bin/env node
/**
 * Replicate Mia's exact sparkDash Decode (Prose, temp=1.0, thinking on, x1..x16)
 * and Prefill (4K..256K) benchmark tables directly using sparkDash's own
 * DecodeBench.js and PrefillBench.js modules — plus per-row Pearl TF telemetry.
 *
 * Usage:
 *   node scripts/bench_sparkdash_table.mjs \
 *     --label v050_pearl_on \
 *     --base-url http://127.0.0.1:8899 \
 *     --sparkdash-dir ~/code/sparkDash \
 *     --pearl-stats ~/dsgb10/service/run/pearl_stats.json \
 *     --decode-reps 3 \
 *     --out benchmarks/v050_sparkdash_pearl_v050_on.json
 */
import fs from "fs";
import os from "os";
import path from "path";
import { pathToFileURL } from "url";

function parseArgs(argv) {
  const args = {
    label: "run",
    baseUrl: "http://127.0.0.1:8899",
    modelId: "deepseek-v4.1-flash",
    sparkdashDir: path.join(os.homedir(), "code", "sparkDash"),
    pearlStats: path.join(os.homedir(), "dsgb10", "service", "run", "pearl_stats.json"),
    decodeReps: 3,
    concurrencies: [1, 2, 4, 8, 16],
    prefillSizes: [4096, 8192, 16384, 32768, 65536, 131072, 262144],
    out: null,
    progressFile: "/tmp/pearl_bench_progress.json",
    passIndex: 1,
    passTotal: 1,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--label") args.label = argv[++i];
    else if (a === "--base-url") args.baseUrl = argv[++i].replace(/\/+$/, "");
    else if (a === "--model") args.modelId = argv[++i];
    else if (a === "--sparkdash-dir") args.sparkdashDir = argv[++i];
    else if (a === "--pearl-stats") args.pearlStats = argv[++i];
    else if (a === "--decode-reps") args.decodeReps = Number(argv[++i]);
    else if (a === "--concurrencies") args.concurrencies = argv[++i].split(",").map(Number);
    else if (a === "--prefill-sizes") args.prefillSizes = argv[++i].split(",").map(Number);
    else if (a === "--out") args.out = argv[++i];
    else if (a === "--progress-file") args.progressFile = argv[++i];
    else if (a === "--pass-index") args.passIndex = Number(argv[++i]);
    else if (a === "--pass-total") args.passTotal = Number(argv[++i]);
  }
  return args;
}

function fmtDur(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "--";
  const s = Math.round(sec);
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m >= 60 ? `${Math.floor(m / 60)}h${String(m % 60).padStart(2, "0")}m` : m > 0 ? `${m}m${String(rem).padStart(2, "0")}s` : `${rem}s`;
}

function nowHMS() {
  return new Date().toTimeString().slice(0, 8);
}

class BenchProgress {
  constructor({ file, suite, label, totalSteps, passIndex = 1, passTotal = 1, outPath = null }) {
    this.file = file;
    this.suite = suite;
    this.label = label;
    this.totalSteps = Math.max(1, totalSteps);
    this.passIndex = passIndex;
    this.passTotal = Math.max(1, passTotal);
    this.outPath = outPath;
    this.startedMs = Date.now();
    this.completedSteps = 0;
    this.phase = "init";
    this.currentItem = "starting";
    this.lastSummary = "";
    this.recent = [];
    this.status = "running";
  }

  prefix() {
    const elapsedS = (Date.now() - this.startedMs) / 1000;
    const pct = Math.min(100, (this.completedSteps / this.totalSteps) * 100);
    const etaS = this.completedSteps > 0 ? (elapsedS / this.completedSteps) * (this.totalSteps - this.completedSteps) : NaN;
    const passTag = this.passTotal > 1 ? `P${this.passIndex}/${this.passTotal} ` : "";
    return `[${nowHMS()}] [${passTag}${this.completedSteps}/${this.totalSteps} | ${pct.toFixed(0).padStart(3)}% | ETA ${fmtDur(etaS)}]`;
  }

  write(extra = {}) {
    if (!this.file) return;
    const elapsedS = (Date.now() - this.startedMs) / 1000;
    const pct = Math.min(100, (this.completedSteps / this.totalSteps) * 100);
    const etaS = this.completedSteps > 0 ? Math.max(0, (elapsedS / this.completedSteps) * (this.totalSteps - this.completedSteps)) : null;
    const etaLocal = etaS !== null ? new Date(Date.now() + etaS * 1000).toTimeString().slice(0, 8) : null;
    const payload = {
      schema: 1,
      suite: this.suite,
      label: this.label,
      status: this.status,
      phase: this.phase,
      pass_index: this.passIndex,
      pass_total: this.passTotal,
      current_step: this.completedSteps,
      total_steps: this.totalSteps,
      pct_complete: Number(pct.toFixed(1)),
      started_at: new Date(this.startedMs).toISOString(),
      updated_at: new Date().toISOString(),
      elapsed_s: Number(elapsedS.toFixed(1)),
      eta_s: etaS !== null ? Number(etaS.toFixed(1)) : null,
      eta_local: etaLocal,
      current_item: this.currentItem,
      last_summary: this.lastSummary,
      recent: this.recent.slice(-12),
      out_path: this.outPath,
      pid: process.pid,
      ...extra,
    };
    try {
      const tmp = `${this.file}.tmp.${process.pid}`;
      fs.writeFileSync(tmp, JSON.stringify(payload, null, 2) + "\n", "utf8");
      fs.renameSync(tmp, this.file);
    } catch {}
  }

  stepStart(phase, item) {
    this.phase = phase;
    this.currentItem = item;
    this.write();
  }

  stepDone(phase, item, summary) {
    this.phase = phase;
    this.completedSteps += 1;
    this.currentItem = item;
    this.lastSummary = summary;
    this.recent.push({ ts: nowHMS(), phase, item, summary });
    this.write();
  }

  finish(status = "done", summary = "") {
    this.status = status;
    if (summary) this.lastSummary = summary;
    this.write();
  }
}

function readPearlStats(p) {
  try {
    if (!p || !fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch {
    return null;
  }
}

function pearlDelta(before, after) {
  if (!before || !after) return { cluster_tf: 0, pf_tf: 0, dec_tf: 0, pf_calls: 0, dec_calls: 0 };
  const dInf = Math.max(0, (after.infer_tflops || 0) - (before.infer_tflops || 0));
  const dPf = Math.max(0, (after.prefill_tflops || 0) - (before.prefill_tflops || 0));
  const dDec = Math.max(0, (after.decode_tflops || 0) - (before.decode_tflops || 0));
  const dTotCalls = Math.max(0, (after.infer_calls || 0) - (before.infer_calls || 0));
  const dDecCalls = Math.max(0, (after.decode_calls || 0) - (before.decode_calls || 0));
  return {
    cluster_tf: Number((4.0 * dInf).toFixed(3)),
    pf_tf: Number((4.0 * dPf).toFixed(3)),
    dec_tf: Number((4.0 * dDec).toFixed(3)),
    pf_calls: Math.max(0, dTotCalls - dDecCalls),
    dec_calls: dDecCalls,
  };
}

function median(arr) {
  const s = arr.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!s.length) return 0;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : Number(((s[m - 1] + s[m]) / 2).toFixed(2));
}

async function detectModelId(baseUrl, fallback) {
  try {
    const r = await fetch(`${baseUrl}/v1/models`);
    if (r.ok) {
      const j = await r.json();
      const id = j?.data?.[0]?.id;
      if (id) return id;
    }
  } catch {}
  return fallback;
}

async function main() {
  const args = parseArgs(process.argv);
  const decodeMod = await import(
    pathToFileURL(path.join(args.sparkdashDir, "server/collectors/DecodeBench.js")).href
  );
  const prefillMod = await import(
    pathToFileURL(path.join(args.sparkdashDir, "server/collectors/PrefillBench.js")).href
  );
  const streamMod = await import(
    pathToFileURL(path.join(args.sparkdashDir, "server/collectors/LlmStreaming.js")).href
  );

  const modelId = await detectModelId(args.baseUrl, args.modelId);
  const totalSteps = args.concurrencies.length * args.decodeReps + args.prefillSizes.length;
  const prog = new BenchProgress({
    file: args.progressFile,
    suite: "sparkdash_table",
    label: args.label,
    totalSteps,
    passIndex: args.passIndex,
    passTotal: args.passTotal,
    outPath: args.out,
  });
  console.log(`=== sparkDash Table Benchmark [${args.label}] url=${args.baseUrl} model=${modelId} (${totalSteps} timed steps) ===`);

  // 1. Decode warmup (Prose, temperature=1.0, thinking=true)
  prog.stepStart("decode", "warmup");
  console.log(`${prog.prefix()} [Decode] Warmup (Prose, temp=1.0, thinking=true)...`);
  await decodeMod.runConcurrencyWave({
    baseUrl: args.baseUrl,
    modelId,
    concurrency: 1,
    maxTokens: 64,
    promptType: "prose",
    temperature: 1.0,
    thinking: true,
  });

  const decodeResults = [];
  for (const c of args.concurrencies) {
    const trials = [];
    for (let rep = 1; rep <= args.decodeReps; rep++) {
      const itemLabel = `Decode x${c} rep ${rep}/${args.decodeReps}`;
      prog.stepStart("decode", itemLabel);
      const p0 = readPearlStats(args.pearlStats);
      const w = await decodeMod.runConcurrencyWave({
        baseUrl: args.baseUrl,
        modelId,
        concurrency: c,
        maxTokens: decodeMod.DEFAULT_MAX_TOKENS,
        promptType: "prose",
        temperature: 1.0,
        thinking: true,
      });
      const p1 = readPearlStats(args.pearlStats);
      const pd = pearlDelta(p0, p1);
      trials.push({
        rep,
        streamsOk: w.streamsOk,
        streamsFailed: w.streamsFailed,
        aggregateDecodeTps: w.aggregateDecodeTps,
        meanDecodeTps: w.meanDecodeTps,
        medianDecodeTps: w.medianDecodeTps,
        medianTtftMs: w.medianTtftMs,
        meanTtftMs: w.meanTtftMs,
        durationMs: w.durationMs,
        totalCompletionTokens: w.totalCompletionTokens,
        pearl: pd,
        error: w.error || null,
      });
      const summary =
        `agg=${w.aggregateDecodeTps.toFixed(1)} tok/s per_stream=${w.meanDecodeTps.toFixed(1)} tok/s ` +
        `TTFT=${w.medianTtftMs.toFixed(0)} ms TF=${pd.cluster_tf.toFixed(2)} ok=${w.streamsOk}/${c}`;
      prog.stepDone("decode", itemLabel, summary);
      console.log(`${prog.prefix()} [Decode x${String(c).padStart(2)} rep ${rep}/${args.decodeReps}] ${summary}`);
    }
    decodeResults.push({
      concurrency: c,
      aggregate_tok_s: median(trials.map((t) => t.aggregateDecodeTps)),
      per_stream_tok_s: median(trials.map((t) => t.meanDecodeTps)),
      median_stream_tok_s: median(trials.map((t) => t.medianDecodeTps)),
      ttft_ms: median(trials.map((t) => t.medianTtftMs)),
      cluster_tf: median(trials.map((t) => t.pearl.cluster_tf)),
      trials,
    });
  }

  // 2. Prefill overhead calibration (16-token tiny prompt x 3, matching sparkDash PrefillBench.js)
  prog.stepStart("prefill", "16-token overhead calibration");
  console.log(`${prog.prefix()} [Prefill] Warmup & 16-token overhead calibration...`);
  const calTtfts = [];
  for (let i = 0; i < 4; i++) {
    const prompt = prefillMod.buildPrefillPrompt(i === 0 ? 512 : 16, `cal-${Date.now()}-${i}`);
    const body = {
      model: modelId,
      messages: [{ role: "user", content: prompt }],
      max_tokens: 8,
      temperature: 0,
      stream: true,
      stream_options: { include_usage: true },
    };
    streamMod.applyThinkingFlags(body, modelId, false);
    const res = await streamMod.runStreamingRequest(
      `${args.baseUrl}/v1/chat/completions`,
      body,
      undefined,
      { retryOnThinking400: true, thinking: false }
    );
    if (i > 0 && !res.error && res.ttftMs > 0) calTtfts.push(res.ttftMs);
  }
  const overheadMs = prefillMod.medianOf(calTtfts);
  console.log(`${prog.prefix()} Calibrated fixed overhead = ${overheadMs.toFixed(1)} ms (samples: ${calTtfts.map((x) => x.toFixed(1)).join(", ")})`);

  const prefillResults = [];
  for (const sz of args.prefillSizes) {
    const ctxLbl = prefillMod.formatContextSize(sz);
    prog.stepStart("prefill", `Prefill ${ctxLbl}`);
    const p0 = readPearlStats(args.pearlStats);
    const r = await prefillMod.runPrefillMeasured(
      {
        baseUrl: args.baseUrl,
        modelId,
        targetTokens: sz,
      },
      overheadMs
    );
    const p1 = readPearlStats(args.pearlStats);
    const pd = pearlDelta(p0, p1);
    const perSampleTf = r.samples > 0 ? Number((pd.cluster_tf / r.samples).toFixed(2)) : 0;
    const row = {
      context_label: ctxLbl,
      target_tokens: sz,
      prefill_tok_s: r.prefillTps,
      ttft_ms: r.ttftMs,
      prompt_tokens: r.promptTokens,
      cached_tokens: r.cachedTokens,
      samples: r.samples,
      samples_requested: r.samplesRequested,
      method: r.method,
      cluster_tf_per_req: perSampleTf,
      cluster_tf_total: pd.cluster_tf,
      pearl_pf_calls_total: pd.pf_calls,
      error: r.error || null,
      sampleMeasurements: r.sampleMeasurements || [],
    };
    prefillResults.push(row);
    const summary =
      `rate=${row.prefill_tok_s.toFixed(1)} tok/s TTFT=${(row.ttft_ms >= 1000 ? (row.ttft_ms / 1000).toFixed(2) + " s" : row.ttft_ms.toFixed(0) + " ms")} ` +
      `tokens=${row.prompt_tokens} cached=${row.cached_tokens} TF/req=${perSampleTf.toFixed(1)} samples=${row.samples}/${row.samples_requested}` +
      (row.error ? ` ERR=${row.error}` : "");
    prog.stepDone("prefill", `Prefill ${ctxLbl}`, summary);
    console.log(`${prog.prefix()} [Prefill ${row.context_label.padStart(4)}] ${summary}`);
  }

  const outObj = {
    label: args.label,
    timestamp: new Date().toISOString(),
    base_url: args.baseUrl,
    model_id: modelId,
    decode_config: {
      promptType: "prose",
      temperature: 1.0,
      thinking: true,
      maxTokens: decodeMod.DEFAULT_MAX_TOKENS,
      reps: args.decodeReps,
    },
    prefill_overhead_ms: overheadMs,
    decode: decodeResults,
    prefill: prefillResults,
  };

  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    fs.writeFileSync(args.out, JSON.stringify(outObj, null, 2) + "\n", "utf8");
    console.log(`${prog.prefix()} Saved sparkDash benchmark JSON -> ${args.out}`);
  }
  prog.finish("done", `Completed ${args.label} -> ${args.out || "stdout"}`);
}

main().catch((err) => {
  console.error("FATAL:", err);
  process.exit(1);
});
