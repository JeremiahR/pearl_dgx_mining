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
    selfTest: false,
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
    else if (a === "--self-test") args.selfTest = true;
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

const REQUIRED_PEARL_STATS_KEYS = [
  "infer_tflops",
  "prefill_tflops",
  "decode_tflops",
  "infer_calls",
  "decode_calls",
];

function assertPearlStatsSchema(snap, label) {
  for (const key of REQUIRED_PEARL_STATS_KEYS) {
    if (!(key in snap) || typeof snap[key] !== "number" || !Number.isFinite(snap[key])) {
      throw new Error(
        `pearl_stats.json (${label}) missing numeric field '${key}' (expected pearl_runtime.cpp schema: ${REQUIRED_PEARL_STATS_KEYS.join(", ")})`
      );
    }
  }
}

function pearlDelta(before, after, sparkCount = 4) {
  if (!before || !after) return { cluster_tf: 0, pf_tf: 0, dec_tf: 0, pf_calls: 0, dec_calls: 0 };
  assertPearlStatsSchema(before, "before");
  assertPearlStatsSchema(after, "after");
  const dInf = Math.max(0, after.infer_tflops - before.infer_tflops);
  const dPf = Math.max(0, after.prefill_tflops - before.prefill_tflops);
  const dDec = Math.max(0, after.decode_tflops - before.decode_tflops);
  const dTotCalls = Math.max(0, after.infer_calls - before.infer_calls);
  const dDecCalls = Math.max(0, after.decode_calls - before.decode_calls);
  return {
    cluster_tf: Number((sparkCount * dInf).toFixed(3)),
    pf_tf: Number((sparkCount * dPf).toFixed(3)),
    dec_tf: Number((sparkCount * dDec).toFixed(3)),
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

function summarizeSamples(arr, digits = 2) {
  const s = arr.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) {
    return { n: 0, median: null, mean: null, min: null, max: null, stddev: null };
  }
  const round = (v) => Number(v.toFixed(digits));
  const mid = n >> 1;
  const med = n % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  const mean = s.reduce((acc, v) => acc + v, 0) / n;
  let stddev = 0;
  if (n >= 2) {
    const variance = s.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (n - 1);
    stddev = Math.sqrt(variance);
  }
  return {
    n,
    median: round(med),
    mean: round(mean),
    min: round(s[0]),
    max: round(s[n - 1]),
    stddev: round(stddev),
  };
}

function formatStatSummary(stat, digits = 1, unit = "") {
  if (!stat || stat.median === null) return "--";
  if (stat.n <= 1) return `${stat.median.toFixed(digits)}${unit}`;
  return `${stat.median.toFixed(digits)}${unit} [${stat.min.toFixed(digits)}..${stat.max.toFixed(digits)}, sd=${stat.stddev.toFixed(digits)}]`;
}

function summarizePrefillMeasurements(sampleMeasurements) {
  const list = Array.isArray(sampleMeasurements) ? sampleMeasurements : [];
  if (list.length === 0) {
    return {
      prefill_tok_s_stats: summarizeSamples([]),
      ttft_ms_stats: summarizeSamples([]),
    };
  }
  const tpsVals = [];
  const ttftVals = [];
  for (let i = 0; i < list.length; i++) {
    const m = list[i];
    if (!m || typeof m.prefillTps !== "number" || !Number.isFinite(m.prefillTps)) {
      throw new Error(
        `sampleMeasurements[${i}] missing finite numeric 'prefillTps' (got keys: ${m ? Object.keys(m).join(", ") : String(m)})`
      );
    }
    tpsVals.push(m.prefillTps);
    if (typeof m.ttftMs === "number" && Number.isFinite(m.ttftMs)) {
      ttftVals.push(m.ttftMs);
    }
  }
  return {
    prefill_tok_s_stats: summarizeSamples(tpsVals, 2),
    ttft_ms_stats: summarizeSamples(ttftVals, 2),
  };
}

function runSelfTest() {
  // 1. Verify pearlDelta against exact pearl_runtime.cpp JSON keys
  const pd = pearlDelta(
    { infer_tflops: 10.0, prefill_tflops: 9.0, decode_tflops: 1.0, infer_calls: 100, decode_calls: 20 },
    { infer_tflops: 15.5, prefill_tflops: 14.0, decode_tflops: 1.5, infer_calls: 160, decode_calls: 50 }
  );
  if (pd.cluster_tf !== 22 || pd.pf_tf !== 20 || pd.dec_tf !== 2 || pd.pf_calls !== 30 || pd.dec_calls !== 30) {
    throw new Error(`Unexpected pearlDelta result: ${JSON.stringify(pd)}`);
  }

  // 2. Verify pearlDelta rejects mismatched keys (e.g., infer_tflops_done) instead of silently returning 0
  let threwOnBadKey = false;
  try {
    pearlDelta(
      { infer_tflops_done: 10.0, total_tflops_done: 10.0 },
      { infer_tflops_done: 15.0, total_tflops_done: 15.0 }
    );
  } catch (err) {
    threwOnBadKey = err.message.includes("infer_tflops");
  }
  if (!threwOnBadKey) {
    throw new Error("Expected pearlDelta to throw on missing pearl_runtime.cpp schema keys");
  }

  // 3. Verify summarizeSamples exact math
  const st = summarizeSamples([10, 12, 14], 2);
  if (st.n !== 3 || st.median !== 12 || st.mean !== 12 || st.min !== 10 || st.max !== 14 || st.stddev !== 2) {
    throw new Error(`Unexpected summarizeSamples result: ${JSON.stringify(st)}`);
  }

  // 4. Verify sampleMeasurements schema uses `prefillTps` & `ttftMs` and rejects mismatched names
  const pfStats = summarizePrefillMeasurements([
    { prefillTps: 6724.3, ttftMs: 693.64 },
    { prefillTps: 10492.24, ttftMs: 473.97 },
    { prefillTps: 9534.4, ttftMs: 513.38 },
  ]);
  if (pfStats.prefill_tok_s_stats.median !== 9534.4 || pfStats.ttft_ms_stats.median !== 513.38) {
    throw new Error(`Unexpected summarizePrefillMeasurements result: ${JSON.stringify(pfStats)}`);
  }

  let threwOnBadPrefillKey = false;
  try {
    summarizePrefillMeasurements([{ prefillTokPerSec: 9534.4, ttftMs: 513.38 }]);
  } catch (err) {
    threwOnBadPrefillKey = err.message.includes("prefillTps");
  }
  if (!threwOnBadPrefillKey) {
    throw new Error("Expected summarizePrefillMeasurements to throw when prefillTps is missing");
  }

  // 5. Cross-check committed v050_sparkdash_pearl_v050_on.json if present
  const sampleBenchPath = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..", "benchmarks", "v050_sparkdash_pearl_v050_on.json");
  if (fs.existsSync(sampleBenchPath)) {
    const doc = JSON.parse(fs.readFileSync(sampleBenchPath, "utf8"));
    for (const row of doc.prefill || []) {
      const checked = summarizePrefillMeasurements(row.sampleMeasurements);
      // sparkDash PrefillBench.js selects the lower-median sample object sorted[floor((n-1)/2)]
      // so prefillTps/ttftMs/promptTokens come from a single real request; verify exact match!
      const sortedTps = row.sampleMeasurements.map((m) => m.prefillTps).sort((a, b) => a - b);
      const lowerMed = sortedTps[Math.floor((sortedTps.length - 1) / 2)];
      if (Math.abs(lowerMed - row.prefill_tok_s) > 0.05) {
        throw new Error(
          `Prefill sample selection mismatch on ${row.context_label}: lowerMed=${lowerMed} vs row=${row.prefill_tok_s}`
        );
      }
      if (row.prefill_tok_s < checked.prefill_tok_s_stats.min - 0.05 || row.prefill_tok_s > checked.prefill_tok_s_stats.max + 0.05) {
        throw new Error(
          `Prefill row=${row.prefill_tok_s} outside sampleMeasurements [${checked.prefill_tok_s_stats.min}..${checked.prefill_tok_s_stats.max}]`
        );
      }
    }
  }
  console.log("bench_sparkdash_table.mjs --self-test: OK");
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
  if (args.selfTest) {
    runSelfTest();
    return;
  }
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
    const aggStats = summarizeSamples(trials.map((t) => t.aggregateDecodeTps), 2);
    const streamStats = summarizeSamples(trials.map((t) => t.meanDecodeTps), 2);
    const ttftStats = summarizeSamples(trials.map((t) => t.medianTtftMs), 2);
    decodeResults.push({
      concurrency: c,
      aggregate_tok_s: median(trials.map((t) => t.aggregateDecodeTps)),
      per_stream_tok_s: median(trials.map((t) => t.meanDecodeTps)),
      median_stream_tok_s: median(trials.map((t) => t.medianDecodeTps)),
      ttft_ms: median(trials.map((t) => t.medianTtftMs)),
      cluster_tf: median(trials.map((t) => t.pearl.cluster_tf)),
      aggregate_tok_s_stats: aggStats,
      per_stream_tok_s_stats: streamStats,
      ttft_ms_stats: ttftStats,
      trials,
    });
    console.log(
      `${prog.prefix()} [Decode x${String(c).padStart(2)} SUMMARY n=${args.decodeReps}] ` +
        `agg=${formatStatSummary(aggStats, 1, " tok/s")} ` +
        `per_stream=${formatStatSummary(streamStats, 1, " tok/s")} ` +
        `TTFT=${formatStatSummary(ttftStats, 0, " ms")}`
    );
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
    const sampleStats = summarizePrefillMeasurements(r.sampleMeasurements || []);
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
      prefill_tok_s_stats: sampleStats.prefill_tok_s_stats,
      ttft_ms_stats: sampleStats.ttft_ms_stats,
      error: r.error || null,
      sampleMeasurements: r.sampleMeasurements || [],
    };
    prefillResults.push(row);
    const rateStr = Number.isFinite(row.prefill_tok_s)
      ? `${row.prefill_tok_s.toFixed(1)} tok/s` +
        (sampleStats.prefill_tok_s_stats.n > 1
          ? ` [${sampleStats.prefill_tok_s_stats.min.toFixed(1)}..${sampleStats.prefill_tok_s_stats.max.toFixed(1)}, sd=${sampleStats.prefill_tok_s_stats.stddev.toFixed(1)}]`
          : "")
      : "n/a";
    const ttftStr = Number.isFinite(row.ttft_ms)
      ? row.ttft_ms >= 1000
        ? `${(row.ttft_ms / 1000).toFixed(2)} s`
        : `${row.ttft_ms.toFixed(0)} ms`
      : "n/a";
    const summary =
      `rate=${rateStr} TTFT=${ttftStr} ` +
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
