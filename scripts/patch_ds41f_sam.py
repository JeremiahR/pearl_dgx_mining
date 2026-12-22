#!/usr/bin/env python3
"""Apply clean, idempotent Cross-Session Suffix Automaton (SAM) integration onto ds41f-engine.

Hooks dsgb10::CrossSessionSAM (experiments/c1_tree_ibgda/sam_cross_session.h) into:
  - engine/server/sam_cross_session.h  (copied header-only bounded-ring GSAM)
  - engine/server/copy.h               (CopyKnobs::sam/sam_cap/sam_match + CopySrc src=2 fallback)
  - engine/server/cmd.h                (Cmd::sam_hash + lockstep sync declarations)
  - engine/server/cmd.cpp              (lazy g_sam, lockstep ingest/commit, rank 1..3 hash guard, copy log)
  - engine/server/serve.cpp            (rank 0 lockstep kCmdTokens ingest + kCmdDecode/kCmdSpecBatch sam_hash)

Strictly gated by DSGB10_COPY_SAM=1 (default 0 -> 0 bytes RAM, 0 overhead, bit-identical to upstream).

Safe lossless launch flags for C=1 & C=4 coding throughput (NO DSGB10_OEA!):
  DSGB10_COPY=1
  DSGB10_COPY_ROWS=64
  DSGB10_COPY_SHARED=16        # lossless R<=16 shared steps (exact with DSGB10_NORM_EXACT=1 & OEA off!)
  DSGB10_COPY_SAM=1            # enable deterministic cross-session SAM fallback/extension
  DSGB10_COPY_SAM_CAP=262144   # 256K-token ring (57 MiB/rank); 524288 for 512K (114 MiB/rank)
  DSGB10_COPY_SAM_MATCH=8      # min suffix match length for SAM (6..12)
  DSGB10_COPY_ENTER=16         # solo enter threshold (16 or 32)
  DSGB10_COPY_SW=1
  DSGB10_COPY_DELTA=1
  DSGB10_COPY_LOG=1
  DSGB10_EXACT_SOLO=136
  DSGB10_NORM_EXACT=1
  DSGB10_WIDE_EXACT=95
  DSGB10_WIDE_EXACT_MT=2
  # IMPORTANT: Leave DSGB10_OEA and DSGB10_OEA_SOLO UNSET (off) so shared C=4 copy steps stay 100% lossless!

Usage:
  python3 scripts/patch_ds41f_sam.py <ds41f_dir> [--dry-run] [--check]
"""
import argparse
import shutil
import sys
from pathlib import Path

MARKER = "DSGB10_COPY_SAM_V040"


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str, dry_run: bool = False) -> str:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return "skip"
    for idx, (old, new) in enumerate(replacements):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"Anchor #{idx + 1} not found in {path}:\n{old[:240]}")
        if count > 1:
            raise RuntimeError(f"Anchor #{idx + 1} matched {count} times (ambiguous) in {path}:\n{old[:240]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} (all {len(replacements)} anchors verified)")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied)")
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to derived ds41f-engine directory (containing engine/server/)")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched, 1 if unpatched")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sam_src = repo_root / "experiments" / "c1_tree_ibgda" / "sam_cross_session.h"
    if not sam_src.is_file():
        raise SystemExit(f"ERROR: Missing header {sam_src}")

    ds41f = Path(args.ds41f_dir).resolve()
    srv = ds41f / "engine" / "server"
    for req in ("copy.h", "cmd.h", "cmd.cpp", "serve.cpp"):
        if not (srv / req).is_file():
            raise SystemExit(f"ERROR: Missing {srv / req}")

    if args.check:
        missing = [f for f in ("copy.h", "cmd.h", "cmd.cpp", "serve.cpp") if MARKER not in (srv / f).read_text()]
        if not (srv / "sam_cross_session.h").is_file():
            missing.append("sam_cross_session.h")
        if missing:
            print(f"[unpatched] missing {MARKER} in: {', '.join(missing)}")
            sys.exit(1)
        print(f"[patched] all files carry {MARKER}")
        sys.exit(0)

    print(f"Patching Cross-Session SAM ({MARKER}) into {srv} ...")

    # 0. Copy sam_cross_session.h into engine/server/
    sam_dst = srv / "sam_cross_session.h"
    if args.dry_run:
        print(f"  [dry]  copy {sam_src} -> {sam_dst}")
    else:
        shutil.copy2(sam_src, sam_dst)
        print(f"  [ok]   {sam_dst}")

    # 1. engine/server/copy.h
    patch_file(
        srv / "copy.h",
        [
            (
                "#include <vector>\n\nnamespace srv {",
                "#include <vector>\n"
                "#include \"server/sam_cross_session.h\"  // DSGB10_COPY_SAM_V040\n\n"
                "namespace srv {",
            ),
            (
                "  int sw = 0, delta = 0;  // copy drafts",
                "  int sw = 0, delta = 0;  // copy drafts\n"
                "  // Cross-session SAM (DSGB10_COPY_SAM=1, default 0): bounded-ring GSAM fallback/extension\n"
                "  int sam = 0, sam_cap = 262144, sam_match = 8;",
            ),
            (
                "      c.delta = env(\"DSGB10_COPY_DELTA\", 0) > 0;\n      return c;",
                "      c.delta = env(\"DSGB10_COPY_DELTA\", 0) > 0;\n"
                "      c.sam = c.on && env(\"DSGB10_COPY_SAM\", 0) > 0;\n"
                "      c.sam_cap = std::clamp(env(\"DSGB10_COPY_SAM_CAP\", (int)dsgb10::CrossSessionSAM::kDefaultCapacity),\n"
                "                             (int)dsgb10::CrossSessionSAM::kMinCapacity, 1048576);\n"
                "      c.sam_match = std::max(4, env(\"DSGB10_COPY_SAM_MATCH\", c.match));\n"
                "      return c;",
            ),
            (
                "  int visit0 = 0;             // copy drafts: acc when the request's current visit to copy steps began\n\n"
                "  // hist: the sequence before this run (n tokens: the prompt and what was generated before); first: the token the\n"
                "  // run starts from (at position n); pr: the prediction's tokens (may be empty)\n"
                "  void init(const CopyCorpus* p, const int32_t* hist, int n, int32_t first, const std::vector<int32_t>& pr) {\n"
                "    prompt = p;\n"
                "    pred.c.clear(), pred.ix.clear();\n"
                "    if (!pr.empty()) pred.set(pr.data(), (int)pr.size());\n"
                "    const int t = std::min(n, (int)CopyIndex::kBack);\n"
                "    tail.assign(hist + n - t, hist + n);\n"
                "    src = sp = -1, mlen = 0, idle = 0, fails = 0;\n"
                "    near[0] = near[1] = -1;\n"
                "    width = CopyKnobs::get().n0;\n"
                "    feed(first);\n"
                "  }",
                "  int visit0 = 0;             // copy drafts: acc when the request's current visit to copy steps began\n"
                "  const dsgb10::CrossSessionSAM* sam = nullptr;  // src == 2: deterministic cross-session SAM\n"
                "  int sam_bank = -1;\n"
                "  uint32_t sam_epoch = 0;\n"
                "  int sam_steps = 0, sam_acc = 0;\n\n"
                "  // hist: the sequence before this run (n tokens: the prompt and what was generated before); first: the token the\n"
                "  // run starts from (at position n); pr: the prediction's tokens (may be empty)\n"
                "  void init(const CopyCorpus* p, const int32_t* hist, int n, int32_t first, const std::vector<int32_t>& pr,\n"
                "            const dsgb10::CrossSessionSAM* sam_ptr = nullptr) {\n"
                "    prompt = p;\n"
                "    sam = sam_ptr;\n"
                "    sam_bank = -1, sam_epoch = 0;\n"
                "    sam_steps = 0, sam_acc = 0;\n"
                "    pred.c.clear(), pred.ix.clear();\n"
                "    if (!pr.empty()) pred.set(pr.data(), (int)pr.size());\n"
                "    const int t = std::min(n, (int)CopyIndex::kBack);\n"
                "    tail.assign(hist + n - t, hist + n);\n"
                "    src = sp = -1, mlen = 0, idle = 0, fails = 0;\n"
                "    near[0] = near[1] = -1;\n"
                "    width = CopyKnobs::get().n0;\n"
                "    feed(first);\n"
                "  }",
            ),
            (
                "    if (sp >= 0) {\n"
                "      const CopyCorpus* c = corpus(src);\n"
                "      if (sp < (int)c->c.size() && c->c[sp] == t) {\n"
                "        ++sp, ++mlen;\n"
                "        if (sp < (int)c->c.size() && c->c[sp] >= 0) return;  // the copy goes on\n"
                "      }\n"
                "    }\n"
                "    if (sp >= 0) near[src] = sp;\n"
                "    src = sp = -1, mlen = 0;\n"
                "    int l0 = 0, l1 = 0;\n"
                "    const int n = (int)tail.size();\n"
                "    const int a = prompt ? prompt->ix.find(prompt->c.data(), tail.data(), n, (int)prompt->c.size(), &l0, near[0]) : -1;\n"
                "    const int b = pred.c.empty() ? -1 : pred.ix.find(pred.c.data(), tail.data(), n, (int)pred.c.size(), &l1, near[1]);\n"
                "    if (b >= 0 && l1 >= l0) src = 1, sp = b, mlen = l1;  // equal matches: the prediction\n"
                "    else if (a >= 0) src = 0, sp = a, mlen = l0;\n"
                "  }\n"
                "  bool ready(int min_match) const { return sp >= 0 && mlen >= (min_match << (CopyKnobs::get().backoff ? std::min(fails, 3) : 0)); }\n"
                "  // the tokens predicted next, at most cap of them: how many\n"
                "  int window(int32_t* out, int cap) const {\n"
                "    if (sp < 0) return 0;\n"
                "    const CopyCorpus* c = corpus(src);\n"
                "    int n = 0;\n"
                "    for (; n < cap && sp + n < (int)c->c.size() && c->c[sp + n] >= 0; ++n) out[n] = c->c[sp + n];\n"
                "    return n;\n"
                "  }\n"
                "  // a copy step of `drafts` drafts ended with `accepted` of them accepted\n"
                "  void copied(int drafts, int accepted, int max_width) {\n"
                "    const CopyKnobs& k = CopyKnobs::get();\n"
                "    ++steps, rows += drafts, acc += accepted, idle = 0;",
                "    if (sp >= 0) {\n"
                "      if (src == 2) {\n"
                "        if (sam && sam->token_at(sam_bank, sam_epoch, sp) == t) {\n"
                "          ++sp, ++mlen;\n"
                "          if (sam->token_at(sam_bank, sam_epoch, sp) >= 0) return;  // SAM copy goes on\n"
                "        }\n"
                "      } else {\n"
                "        const CopyCorpus* c = corpus(src);\n"
                "        if (sp < (int)c->c.size() && c->c[sp] == t) {\n"
                "          ++sp, ++mlen;\n"
                "          if (sp < (int)c->c.size() && c->c[sp] >= 0) return;  // the copy goes on\n"
                "        }\n"
                "      }\n"
                "    }\n"
                "    if (sp >= 0 && (src == 0 || src == 1)) near[src] = sp;\n"
                "    src = sp = -1, mlen = 0, sam_bank = -1, sam_epoch = 0;\n"
                "    int l0 = 0, l1 = 0;\n"
                "    const int n = (int)tail.size();\n"
                "    const int a = prompt ? prompt->ix.find(prompt->c.data(), tail.data(), n, (int)prompt->c.size(), &l0, near[0]) : -1;\n"
                "    const int b = pred.c.empty() ? -1 : pred.ix.find(pred.c.data(), tail.data(), n, (int)pred.c.size(), &l1, near[1]);\n"
                "    if (b >= 0 && l1 >= l0) src = 1, sp = b, mlen = l1;  // equal matches: the prediction\n"
                "    else if (a >= 0) src = 0, sp = a, mlen = l0;\n"
                "    // Cross-session SAM fallback/extension when single-session matcher misses or falls below kn.match\n"
                "    if (sam) {\n"
                "      const CopyKnobs& kn = CopyKnobs::get();\n"
                "      if (sp < 0 || mlen < kn.match) {\n"
                "        const auto mr = sam->match(tail.data(), n, kn.sam_match, CopyIndex::kBack);\n"
                "        if (mr.bank >= 0 && mr.match_len > mlen && mr.match_len >= kn.sam_match) {\n"
                "          src = 2, sp = mr.next_pos, mlen = mr.match_len;\n"
                "          sam_bank = mr.bank, sam_epoch = mr.epoch;\n"
                "        }\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  bool ready(int min_match) const {\n"
                "    const CopyKnobs& kn = CopyKnobs::get();\n"
                "    const int base = (src == 2) ? std::max(min_match, kn.sam_match) : min_match;\n"
                "    return sp >= 0 && mlen >= (base << (kn.backoff ? std::min(fails, 3) : 0));\n"
                "  }\n"
                "  // the tokens predicted next, at most cap of them: how many\n"
                "  int window(int32_t* out, int cap) const {\n"
                "    if (sp < 0) return 0;\n"
                "    if (src == 2) return sam ? sam->read_window(sam_bank, sam_epoch, sp, out, cap) : 0;\n"
                "    const CopyCorpus* c = corpus(src);\n"
                "    int n = 0;\n"
                "    for (; n < cap && sp + n < (int)c->c.size() && c->c[sp + n] >= 0; ++n) out[n] = c->c[sp + n];\n"
                "    return n;\n"
                "  }\n"
                "  // a copy step of `drafts` drafts ended with `accepted` of them accepted\n"
                "  void copied(int drafts, int accepted, int max_width) {\n"
                "    const CopyKnobs& k = CopyKnobs::get();\n"
                "    if (src == 2) ++sam_steps, sam_acc += accepted;\n"
                "    ++steps, rows += drafts, acc += accepted, idle = 0;",
            ),
        ],
        MARKER,
        dry_run=args.dry_run,
    )

    # 2. engine/server/cmd.h
    patch_file(
        srv / "cmd.h",
        [
            (
                "  int32_t delta = 0;\n"
                "  uint64_t hist_hash = 0;\n"
                "};\n\n"
                "// copy drafts: slot s's prediction (the client's `prediction` text as token ids; n = 0: none), kept until the next\n"
                "void set_prediction(int slot, const int32_t* t, int n);",
                "  int32_t delta = 0;\n"
                "  uint64_t hist_hash = 0;\n"
                "  uint64_t sam_hash = 0;  // DSGB10_COPY_SAM_V040: rank 0 SAM state hash for TP=4 lockstep check\n"
                "};\n\n"
                "// copy drafts: slot s's prediction (the client's `prediction` text as token ids; n = 0: none), kept until the next\n"
                "void set_prediction(int slot, const int32_t* t, int n);\n"
                "// cross-session SAM (DSGB10_COPY_SAM=1): lockstep prompt ingestion & deterministic TP state hash\n"
                "void copy_sam_on_tokens(const model::Model& m, int slot);\n"
                "uint64_t copy_sam_state_hash();",
            ),
        ],
        MARKER,
        dry_run=args.dry_run,
    )

    # 3. engine/server/cmd.cpp
    patch_file(
        srv / "cmd.cpp",
        [
            (
                "CopyCorpus g_corpus[model::kMaxSlots];         // each slot's prompt, kept between requests\n"
                "std::vector<int32_t> g_pred[model::kMaxSlots];  // each slot's prediction\n"
                "// slot's copy state for a run from `token` at pos0: the sequence before it is the model's history of the slot\n"
                "// (every rank holds it whole with DSGB10_COPY: serve sends the prompt from position 0)\n"
                "bool copy_init(model::Model& m, int slot, int pos0, int32_t token, CopySrc& s) {\n"
                "  const std::vector<int32_t>& h = m.history(slot);\n"
                "  if (slot < 0 || slot >= model::kMaxSlots || pos0 < 1 || (int)h.size() < pos0) return false;\n"
                "  g_corpus[slot].set(h.data(), pos0);\n"
                "  s.init(&g_corpus[slot], h.data(), pos0, token, g_pred[slot]);\n"
                "  return true;\n"
                "}\n"
                "}  // namespace\n\n"
                "void set_prediction(int slot, const int32_t* t, int n) {\n"
                "  if (slot < 0 || slot >= model::kMaxSlots) return;\n"
                "  g_pred[slot].assign(t, t + std::max(0, n));\n"
                "}",
                "CopyCorpus g_corpus[model::kMaxSlots];         // each slot's prompt, kept between requests\n"
                "std::vector<int32_t> g_pred[model::kMaxSlots];  // each slot's prediction\n"
                "// DSGB10_COPY_SAM_V040: lazy-allocated bounded-ring cross-session SAM (0 bytes RAM when DSGB10_COPY_SAM=0)\n"
                "dsgb10::CrossSessionSAM& g_sam() {\n"
                "  static dsgb10::CrossSessionSAM s((size_t)CopyKnobs::get().sam_cap);\n"
                "  return s;\n"
                "}\n"
                "std::vector<int32_t> g_sam_seen[model::kMaxSlots];\n"
                "void copy_sam_ingest_slot_prefix(int slot, const int32_t* h, int n) {\n"
                "  if (!CopyKnobs::get().sam || slot < 0 || slot >= model::kMaxSlots || !h || n <= 0) return;\n"
                "  auto& seen = g_sam_seen[slot];\n"
                "  size_t keep = 0;\n"
                "  if (seen.size() <= (size_t)n && (seen.empty() || std::memcmp(seen.data(), h, seen.size() * 4) == 0)) {\n"
                "    keep = seen.size();\n"
                "  }\n"
                "  dsgb10::CrossSessionSAM& sam = g_sam();\n"
                "  if (keep == 0) sam.append_separator();\n"
                "  if ((int)keep < n) sam.append_tokens(h + keep, (size_t)(n - (int)keep), false);\n"
                "  seen.assign(h, h + n);\n"
                "}\n"
                "void copy_sam_commit_generated(int slot, int pos0, const int32_t* gen, int n_gen) {\n"
                "  if (!CopyKnobs::get().sam || slot < 0 || slot >= model::kMaxSlots || !gen || n_gen <= 0) return;\n"
                "  auto& seen = g_sam_seen[slot];\n"
                "  dsgb10::CrossSessionSAM& sam = g_sam();\n"
                "  if ((int)seen.size() == pos0) {\n"
                "    sam.append_tokens(gen, (size_t)n_gen, false);\n"
                "    seen.insert(seen.end(), gen, gen + n_gen);\n"
                "  } else if ((int)seen.size() > pos0 && (int)seen.size() < pos0 + n_gen) {\n"
                "    const int skip = (int)seen.size() - pos0;\n"
                "    sam.append_tokens(gen + skip, (size_t)(n_gen - skip), false);\n"
                "    seen.insert(seen.end(), gen + skip, gen + n_gen);\n"
                "  } else if ((int)seen.size() >= pos0 + n_gen) {\n"
                "    return;\n"
                "  } else {\n"
                "    sam.append_tokens(gen, (size_t)n_gen, true);\n"
                "    seen.clear();\n"
                "  }\n"
                "}\n"
                "// slot's copy state for a run from `token` at pos0: the sequence before it is the model's history of the slot\n"
                "// (every rank holds it whole with DSGB10_COPY: serve sends the prompt from position 0)\n"
                "bool copy_init(model::Model& m, int slot, int pos0, int32_t token, CopySrc& s) {\n"
                "  const std::vector<int32_t>& h = m.history(slot);\n"
                "  if (slot < 0 || slot >= model::kMaxSlots || pos0 < 1 || (int)h.size() < pos0) return false;\n"
                "  g_corpus[slot].set(h.data(), pos0);\n"
                "  s.init(&g_corpus[slot], h.data(), pos0, token, g_pred[slot], CopyKnobs::get().sam ? &g_sam() : nullptr);\n"
                "  return true;\n"
                "}\n"
                "}  // namespace\n\n"
                "void set_prediction(int slot, const int32_t* t, int n) {\n"
                "  if (slot < 0 || slot >= model::kMaxSlots) return;\n"
                "  g_pred[slot].assign(t, t + std::max(0, n));\n"
                "}\n\n"
                "void copy_sam_on_tokens(const model::Model& m, int slot) {\n"
                "  if (!CopyKnobs::get().sam || slot < 0 || slot >= model::kMaxSlots) return;\n"
                "  const std::vector<int32_t>& h = m.history(slot);\n"
                "  if (!h.empty()) copy_sam_ingest_slot_prefix(slot, h.data(), (int)h.size());\n"
                "}\n\n"
                "uint64_t copy_sam_state_hash() {\n"
                "  return CopyKnobs::get().sam ? g_sam().state_hash() : 0ull;\n"
                "}",
            ),
            (
                "  int switches = 0, bsteps = 0, at0 = copy ? 0 : -1, src0 = cs.src, mlen0 = cs.mlen;\n"
                "  int unprod = 0;  // copy drafts (DSGB10_COPY_SW): visits to copy steps in a row that ended with under kn.enter copied tokens\n"
                "  for (bool first = true;; first = false) {\n"
                "    const int base = tot.sampled;\n"
                "    DecodeEnd e;\n"
                "    if (!copy) {\n"
                "      e = spec_loop(m, cc, wd, [&](int i, const model::SampleOut& o, int row) {\n"
                "        last = o.row[row].token;\n"
                "        if (on) on(base + i, o, row);\n"
                "      }, &cs, kn.sw ? kn.enter << std::min(unprod, 3) : kn.enter, kn.mintok - base, on_flush);\n"
                "    } else {\n"
                "      g_bits_mode = 1;\n"
                "      cs.visit0 = cs.acc;\n"
                "      BatchEntry x;\n"
                "      x.slot = m.slot(), x.handle = cc.handle, x.pos0 = cc.pos0, x.token = cc.tokens[0];\n"
                "      x.max_new = cc.max_new, x.limit = cc.limit, x.snap_every = cc.snap_every;\n"
                "      x.n_stop = cc.n_stop;\n"
                "      std::copy(cc.stop, cc.stop + kMaxStop, x.stop);\n"
                "      x.sp = cc.sp;\n"
                "      x.spec_tok = cc.spec_tok, x.spec_ms = cc.spec_ms;\n"
                "      Cmd cb = cc;\n"
                "      cb.n = 1, cb.flags = 0;\n"
                "      int i = 0;\n"
                "      SpecBatchStats st;\n"
                "      e = spec_batch_loop(m, cb, std::vector<BatchEntry>{x}, wd, [&](int, const model::SampleOut& o, int row) {\n"
                "        last = o.row[row].token;\n"
                "        if (on) on(base + i, o, row);\n"
                "        ++i;\n"
                "      }, &st, &cs, kn.exit, on_flush ? OnBatchFlush([&](int) { on_flush(); }) : OnBatchFlush())[0];",
                "  int switches = 0, bsteps = 0, at0 = copy ? 0 : -1, src0 = cs.src, mlen0 = cs.mlen;\n"
                "  int unprod = 0;  // copy drafts (DSGB10_COPY_SW): visits to copy steps in a row that ended with under kn.enter copied tokens\n"
                "  std::vector<int32_t> sam_gen;\n"
                "  if (kn.sam) {\n"
                "    sam_gen.reserve((size_t)std::min(c.max_new + 1, 4096));\n"
                "    sam_gen.push_back(c.tokens[0]);\n"
                "  }\n"
                "  for (bool first = true;; first = false) {\n"
                "    const int base = tot.sampled;\n"
                "    DecodeEnd e;\n"
                "    if (!copy) {\n"
                "      e = spec_loop(m, cc, wd, [&](int i, const model::SampleOut& o, int row) {\n"
                "        last = o.row[row].token;\n"
                "        if (kn.sam) sam_gen.push_back(last);\n"
                "        if (on) on(base + i, o, row);\n"
                "      }, &cs, kn.sw ? kn.enter << std::min(unprod, 3) : kn.enter, kn.mintok - base, on_flush);\n"
                "    } else {\n"
                "      g_bits_mode = 1;\n"
                "      cs.visit0 = cs.acc;\n"
                "      BatchEntry x;\n"
                "      x.slot = m.slot(), x.handle = cc.handle, x.pos0 = cc.pos0, x.token = cc.tokens[0];\n"
                "      x.max_new = cc.max_new, x.limit = cc.limit, x.snap_every = cc.snap_every;\n"
                "      x.n_stop = cc.n_stop;\n"
                "      std::copy(cc.stop, cc.stop + kMaxStop, x.stop);\n"
                "      x.sp = cc.sp;\n"
                "      x.spec_tok = cc.spec_tok, x.spec_ms = cc.spec_ms;\n"
                "      Cmd cb = cc;\n"
                "      cb.n = 1, cb.flags = 0;\n"
                "      int i = 0;\n"
                "      SpecBatchStats st;\n"
                "      e = spec_batch_loop(m, cb, std::vector<BatchEntry>{x}, wd, [&](int, const model::SampleOut& o, int row) {\n"
                "        last = o.row[row].token;\n"
                "        if (kn.sam) sam_gen.push_back(last);\n"
                "        if (on) on(base + i, o, row);\n"
                "        ++i;\n"
                "      }, &st, &cs, kn.exit, on_flush ? OnBatchFlush([&](int) { on_flush(); }) : OnBatchFlush())[0];",
            ),
            (
                "  tot.copy_steps = cs.steps, tot.copy_rows = cs.rows, tot.copy_acc = cs.acc;\n"
                "  if (kn.log && on)\n"
                "    std::fprintf(stderr, \"copy: one request: %d tokens, %d copy steps (%d whole), %d drafts, %d accepted, %d switches, %d \"\n"
                "                         \"batch steps; first copy mode at token %d (source %d, %d matched), prompt %d\\n\",\n"
                "                 tot.sampled, cs.steps, cs.whole, cs.rows, cs.acc, switches, bsteps, at0, src0, mlen0, c.pos0);\n"
                "  return tot;",
                "  tot.copy_steps = cs.steps, tot.copy_rows = cs.rows, tot.copy_acc = cs.acc;\n"
                "  if (kn.sam) copy_sam_commit_generated(m.slot(), c.pos0, sam_gen.data(), (int)sam_gen.size());\n"
                "  if (kn.log && on) {\n"
                "    if (kn.sam)\n"
                "      std::fprintf(stderr, \"copy: one request: %d tokens, %d copy steps (%d whole), %d drafts, %d accepted, %d switches, %d \"\n"
                "                           \"batch steps; first copy mode at token %d (source %d, %d matched), prompt %d; sam: %d steps, %d acc, \"\n"
                "                           \"tot %llu tok, rot %llu, hash %016llx\\n\",\n"
                "                   tot.sampled, cs.steps, cs.whole, cs.rows, cs.acc, switches, bsteps, at0, src0, mlen0, c.pos0,\n"
                "                   cs.sam_steps, cs.sam_acc, (unsigned long long)g_sam().total_tokens(),\n"
                "                   (unsigned long long)g_sam().rotations(), (unsigned long long)g_sam().state_hash());\n"
                "    else\n"
                "      std::fprintf(stderr, \"copy: one request: %d tokens, %d copy steps (%d whole), %d drafts, %d accepted, %d switches, %d \"\n"
                "                           \"batch steps; first copy mode at token %d (source %d, %d matched), prompt %d\\n\",\n"
                "                   tot.sampled, cs.steps, cs.whole, cs.rows, cs.acc, switches, bsteps, at0, src0, mlen0, c.pos0);\n"
                "  }\n"
                "  return tot;",
            ),
            (
                "  m.use_slot(slot0);\n"
                "  if (st) *st = stats;\n"
                "  if (copy && kn.log && on && !solo)\n"
                "    for (int k = 0; k < n; ++k)\n"
                "      if (src[k] && src[k]->steps)\n"
                "        std::fprintf(stderr, \"copy: entry %d of %d (slot %d): %d tokens, %d copy steps (%d whole), %d drafts, %d accepted\\n\",\n"
                "                     k, n, e[k].slot, end[k].sampled, src[k]->steps, src[k]->whole, src[k]->rows, src[k]->acc);\n"
                "  return end;",
                "  m.use_slot(slot0);\n"
                "  if (st) *st = stats;\n"
                "  if (copy && kn.sam && !ext) {\n"
                "    for (int k = 0; k < n; ++k) {\n"
                "      const int ng = std::min((int)toks[k].size(), 1 + end[k].sampled);\n"
                "      copy_sam_commit_generated(e[k].slot, e[k].pos0, toks[k].data(), ng);\n"
                "    }\n"
                "  }\n"
                "  if (copy && kn.log && on && !solo)\n"
                "    for (int k = 0; k < n; ++k)\n"
                "      if (src[k] && src[k]->steps) {\n"
                "        if (kn.sam)\n"
                "          std::fprintf(stderr, \"copy: entry %d of %d (slot %d): %d tokens, %d copy steps (%d whole), %d drafts, %d accepted; \"\n"
                "                               \"sam: %d steps, %d acc, hash %016llx\\n\",\n"
                "                       k, n, e[k].slot, end[k].sampled, src[k]->steps, src[k]->whole, src[k]->rows, src[k]->acc,\n"
                "                       src[k]->sam_steps, src[k]->sam_acc, (unsigned long long)g_sam().state_hash());\n"
                "        else\n"
                "          std::fprintf(stderr, \"copy: entry %d of %d (slot %d): %d tokens, %d copy steps (%d whole), %d drafts, %d accepted\\n\",\n"
                "                       k, n, e[k].slot, end[k].sampled, src[k]->steps, src[k]->whole, src[k]->rows, src[k]->acc);\n"
                "      }\n"
                "  return end;",
            ),
            (
                "    } else if (c.op == kCmdDecode) {\n"
                "      decode_loop(m, c, wd, nullptr);\n"
                "    } else if (c.op == kCmdBatch || c.op == kCmdSpecBatch) {\n"
                "      std::vector<BatchEntry> e(c.n);\n"
                "      bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);\n"
                "      if (c.op == kCmdSpecBatch) spec_batch_loop(m, c, e, wd, nullptr);\n"
                "      else batch_loop(m, c, e, wd, nullptr);",
                "    } else if (c.op == kCmdDecode) {\n"
                "      if (c.sam_hash && c.sam_hash != copy_sam_state_hash())\n"
                "        die(\"copy sam: rank %d state hash %016llx != rank 0 %016llx (kCmdDecode)\", rank,\n"
                "            (unsigned long long)copy_sam_state_hash(), (unsigned long long)c.sam_hash);\n"
                "      decode_loop(m, c, wd, nullptr);\n"
                "    } else if (c.op == kCmdBatch || c.op == kCmdSpecBatch) {\n"
                "      std::vector<BatchEntry> e(c.n);\n"
                "      bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);\n"
                "      if (c.op == kCmdSpecBatch) {\n"
                "        if (c.sam_hash && c.sam_hash != copy_sam_state_hash())\n"
                "          die(\"copy sam: rank %d state hash %016llx != rank 0 %016llx (kCmdSpecBatch)\", rank,\n"
                "              (unsigned long long)copy_sam_state_hash(), (unsigned long long)c.sam_hash);\n"
                "        spec_batch_loop(m, c, e, wd, nullptr);\n"
                "      } else {\n"
                "        batch_loop(m, c, e, wd, nullptr);\n"
                "      }",
            ),
            (
                "      set_prediction(m.slot(), pr.data(), (int)pr.size());\n"
                "    } else if (c.op == kCmdImages) {",
                "      set_prediction(m.slot(), pr.data(), (int)pr.size());\n"
                "      if (CopyKnobs::get().sam && m.spec_copy()) copy_sam_on_tokens(m, m.slot());\n"
                "    } else if (c.op == kCmdImages) {",
            ),
        ],
        MARKER,
        dry_run=args.dry_run,
    )

    # 4. engine/server/serve.cpp
    patch_file(
        srv / "serve.cpp",
        [
            (
                "      if (copy_on) {  // the request's prediction, to every rank (none: the slot's earlier one is dropped)\n"
                "        if (c.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);\n"
                "        set_prediction(s, f.rq.pred.data(), c.n_pred);\n"
                "      }",
                "      if (copy_on) {  // the request's prediction, to every rank (none: the slot's earlier one is dropped)\n"
                "        if (c.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);\n"
                "        set_prediction(s, f.rq.pred.data(), c.n_pred);\n"
                "        if (CopyKnobs::get().sam) copy_sam_on_tokens(m_, s);  // DSGB10_COPY_SAM_V040\n"
                "      }",
            ),
            (
                "    c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run\n"
                "    const double t_dec = now_s();\n"
                "    issue(c);",
                "    c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run\n"
                "    if (CopyKnobs::get().sam && m_.spec_copy()) c.sam_hash = copy_sam_state_hash();\n"
                "    const double t_dec = now_s();\n"
                "    issue(c);",
            ),
            (
                "    const double t_dec = now_s();\n"
                "    issue(c);\n"
                "    bcast_payload(ring_, e.data(), e.size() * sizeof(BatchEntry), 0);",
                "    if (drafts && CopyKnobs::get().sam && m_.spec_copy()) c.sam_hash = copy_sam_state_hash();\n"
                "    const double t_dec = now_s();\n"
                "    issue(c);\n"
                "    bcast_payload(ring_, e.data(), e.size() * sizeof(BatchEntry), 0);",
            ),
        ],
        MARKER,
        dry_run=args.dry_run,
    )

    print("Done.")


if __name__ == "__main__":
    main()
