#!/usr/bin/env python3
"""Apply clean, idempotent Cross-Session Suffix Automaton v2 (SAM v2) + 100% Lossless DSpark Draft-Skip
onto ds41f-engine (works cleanly on BOTH fresh stock trees AND v0.4.0-patched trees).

Hooks dsgb10::CrossSessionSAM v2 (experiments/c1_tree_ibgda/sam_cross_session.h) into:
  - engine/server/sam_cross_session.h  (header-only bounded-ring GSAM v2: stream isolation, prompt dedup, freq-short)
  - engine/server/copy.h               (CopyKnobs SAM v2 + adaptive burst ladder 8->24->48->64 + qualified short match)
  - engine/server/cmd.h                (Cmd::sam_hash + lockstep sync declarations)
  - engine/server/cmd.cpp              (lazy g_sam, prompt dedup, live 64-tok mid-stream ingest, CopyWin lookahead)
  - engine/server/serve.cpp            (rank 0 lockstep kCmdTokens ingest + kCmdDecode/kCmdSpecBatch sam_hash)
  - engine/model/spec.cu               (100% lossless device-side DSpark draft-skip on hot copy/SAM bursts)

Strictly gated by env vars (all default 0 -> 0 bytes RAM, 0 overhead, bit-identical to upstream):
  DSGB10_COPY_SAM=0|1|2        # 0: off, 1: v0.4.0 compat, 2: SAM v2 preset (live+dedup+short+burst)
  DSGB10_COPY_SAM_CAP=262144   # 256K-token ring (59 MiB/rank); 524288 for 512K (118 MiB/rank)
  DSGB10_COPY_SAM_MATCH=8      # base minimum suffix match length for SAM (6..12)
  DSGB10_SAM_LIVE=0|1          # mid-stream live chunk ingestion during decode (auto-on when COPY_SAM=2)
  DSGB10_SAM_LIVE_CHUNK=64     # tokens per live SAM flush chunk (16..512, default 64)
  DSGB10_SAM_DEDUP=0|1         # exact verbatim 256-tok prompt chunk dedup (auto-on when COPY_SAM=2)
  DSGB10_SAM_SHORT=4           # freq-qualified short code match length (4..sam_match; 4 when COPY_SAM=2)
  DSGB10_SAM_SHORT_FREQ=2      # minimum bank occurrence count for short matches (default 2)
  DSGB10_SAM_BURST=0|1         # adaptive burst escalation 8->24->48->63 + forgiving partial accept (auto-on COPY_SAM=2)
  DSGB10_SAM_SKIP_DRAFT=0|1|N  # 100% lossless DSpark draft-skip on hot copy/SAM bursts (1 -> min 16 rem tokens)

Usage:
  python3 scripts/patch_ds41f_sam.py <ds41f_dir> [--dry-run] [--check]
"""
import argparse
import shutil
import sys
from pathlib import Path

MARKER_V040 = "DSGB10_COPY_SAM_V040"
MARKER_V2 = "DSGB10_COPY_SAM_V2"


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str, dry_run: bool = False) -> str:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return "skip"
    for idx, (old, new) in enumerate(replacements):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"Anchor #{idx + 1} not found in {path}:\n{old[:260]}")
        if count > 1:
            raise RuntimeError(f"Anchor #{idx + 1} matched {count} times (ambiguous) in {path}:\n{old[:260]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} ({len(replacements)} anchors verified for {marker})")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied for {marker})")
    return "ok"


def apply_v040_text_in_memory(name: str, text: str) -> str:
    """Upgrade stock unpatched file text to v0.4.0 layout in-memory so v2 upgrade anchors always match cleanly."""
    if MARKER_V040 in text:
        return text
    if name == "copy.h":
        reps = [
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
        ]
    elif name == "cmd.cpp":
        reps = [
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
        ]
    else:
        return text
    for idx, (old, new) in enumerate(reps):
        if text.count(old) != 1:
            raise RuntimeError(f"Base v0.4.0 anchor #{idx + 1} failed in {name} (count={text.count(old)}):\n{old[:240]}")
        text = text.replace(old, new, 1)
    return text


def patch_upgradable(path: Path, name: str, v2_replacements: list[tuple[str, str]], dry_run: bool = False) -> str:
    text = path.read_text()
    if MARKER_V2 in text:
        print(f"  [skip] {path} already patched ({MARKER_V2})")
        return "skip"
    text = apply_v040_text_in_memory(name, text)
    for idx, (old, new) in enumerate(v2_replacements):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"V2 anchor #{idx + 1} not found in {path}:\n{old[:260]}")
        if count > 1:
            raise RuntimeError(f"V2 anchor #{idx + 1} matched {count} times (ambiguous) in {path}:\n{old[:260]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} ({len(v2_replacements)} v2 anchors verified)")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(v2_replacements)} v2 anchors applied)")
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to derived ds41f-engine directory (containing engine/server/ and engine/model/)")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched with SAM v2, 1 if unpatched")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sam_src = repo_root / "experiments" / "c1_tree_ibgda" / "sam_cross_session.h"
    if not sam_src.is_file():
        raise SystemExit(f"ERROR: Missing header {sam_src}")

    ds41f = Path(args.ds41f_dir).resolve()
    srv = ds41f / "engine" / "server"
    mdl = ds41f / "engine" / "model"
    for req in (srv / "copy.h", srv / "cmd.h", srv / "cmd.cpp", srv / "serve.cpp", mdl / "spec.cu"):
        if not req.is_file():
            raise SystemExit(f"ERROR: Missing {req}")

    if args.check:
        missing = []
        for f in (srv / "copy.h", srv / "cmd.cpp", mdl / "spec.cu"):
            if MARKER_V2 not in f.read_text():
                missing.append(str(f.name))
        for f in (srv / "cmd.h", srv / "serve.cpp"):
            if MARKER_V040 not in f.read_text():
                missing.append(str(f.name))
        if not (srv / "sam_cross_session.h").is_file() or "append_prompt_dedup" not in (srv / "sam_cross_session.h").read_text():
            missing.append("sam_cross_session.h(v2)")
        if missing:
            print(f"[unpatched] missing {MARKER_V2} in: {', '.join(missing)}")
            sys.exit(1)
        print(f"[patched] all files carry {MARKER_V2} (SAM v2 + DSpark Draft-Skip)")
        sys.exit(0)

    print(f"Patching Cross-Session SAM v2 + DSpark Draft-Skip ({MARKER_V2}) into {ds41f} ...")

    # 0. Copy sam_cross_session.h (v2) into engine/server/
    sam_dst = srv / "sam_cross_session.h"
    if args.dry_run:
        print(f"  [dry]  copy {sam_src} -> {sam_dst}")
    else:
        shutil.copy2(sam_src, sam_dst)
        print(f"  [ok]   {sam_dst}")

    # 1. engine/server/copy.h (SAM v2 knobs, freq-qualified short match, adaptive burst 8->24->48->63, skip_draft knob)
    patch_upgradable(
        srv / "copy.h",
        "copy.h",
        [
            (
                "  // Cross-session SAM (DSGB10_COPY_SAM=1, default 0): bounded-ring GSAM fallback/extension\n"
                "  int sam = 0, sam_cap = 262144, sam_match = 8;",
                "  // Cross-session SAM v2 (DSGB10_COPY_SAM_V2): 0=off, 1=v0.4.0 compat, 2=v2 preset (live+dedup+short+burst)\n"
                "  int sam = 0, sam_cap = 262144, sam_match = 8;\n"
                "  int sam_live = 0, sam_live_chunk = 64, sam_dedup = 0, sam_short = 8, sam_short_freq = 2;\n"
                "  int sam_burst = 0, sam_skip_draft = 0;",
            ),
            (
                "      c.sam = c.on && env(\"DSGB10_COPY_SAM\", 0) > 0;\n"
                "      c.sam_cap = std::clamp(env(\"DSGB10_COPY_SAM_CAP\", (int)dsgb10::CrossSessionSAM::kDefaultCapacity),\n"
                "                             (int)dsgb10::CrossSessionSAM::kMinCapacity, 1048576);\n"
                "      c.sam_match = std::max(4, env(\"DSGB10_COPY_SAM_MATCH\", c.match));\n"
                "      return c;",
                "      c.sam = c.on ? std::max(0, env(\"DSGB10_COPY_SAM\", 0)) : 0;\n"
                "      c.sam_cap = std::clamp(env(\"DSGB10_COPY_SAM_CAP\", (int)dsgb10::CrossSessionSAM::kDefaultCapacity),\n"
                "                             (int)dsgb10::CrossSessionSAM::kMinCapacity, 1048576);\n"
                "      c.sam_match = std::max(4, env(\"DSGB10_COPY_SAM_MATCH\", c.match));\n"
                "      const int v2 = c.sam >= 2 ? 1 : 0;\n"
                "      c.sam_live = c.sam > 0 && env(\"DSGB10_SAM_LIVE\", v2) > 0;\n"
                "      c.sam_live_chunk = std::clamp(env(\"DSGB10_SAM_LIVE_CHUNK\", 64), 16, 512);\n"
                "      c.sam_dedup = c.sam > 0 && env(\"DSGB10_SAM_DEDUP\", v2) > 0;\n"
                "      c.sam_short = std::clamp(env(\"DSGB10_SAM_SHORT\", v2 ? 4 : c.sam_match), 4, c.sam_match);\n"
                "      c.sam_short_freq = std::max(1, env(\"DSGB10_SAM_SHORT_FREQ\", 2));\n"
                "      c.sam_burst = c.sam > 0 && env(\"DSGB10_SAM_BURST\", v2) > 0;\n"
                "      const int sd_raw = c.on ? env(\"DSGB10_SAM_SKIP_DRAFT\", 0) : 0;\n"
                "      c.sam_skip_draft = sd_raw <= 0 ? 0 : (sd_raw == 1 ? 16 : std::max(4, sd_raw));\n"
                "      return c;",
            ),
            (
                "    width = CopyKnobs::get().n0;\n"
                "    feed(first);",
                "    width = CopyKnobs::get().sam_burst ? std::min(8, CopyKnobs::get().n0) : CopyKnobs::get().n0;\n"
                "    feed(first);",
            ),
            (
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
                "  }",
                "    // Cross-session SAM v2 fallback/extension: qualified short matches (M=4, freq>=2) & longer-match override\n"
                "    if (sam) {\n"
                "      const CopyKnobs& kn = CopyKnobs::get();\n"
                "      const bool try_sam = (sp < 0 || mlen < kn.match || (kn.sam >= 2 && src == 0 && mlen < 16));\n"
                "      if (try_sam) {\n"
                "        const auto mr = (kn.sam_short < kn.sam_match)\n"
                "                            ? sam->match_qualified(tail.data(), n, kn.sam_match, kn.sam_short,\n"
                "                                                   (uint32_t)kn.sam_short_freq, 4, CopyIndex::kBack)\n"
                "                            : sam->match(tail.data(), n, kn.sam_match, CopyIndex::kBack);\n"
                "        if (mr.bank >= 0 && mr.match_len > mlen && mr.match_len >= kn.sam_short) {\n"
                "          src = 2, sp = mr.next_pos, mlen = mr.match_len;\n"
                "          sam_bank = mr.bank, sam_epoch = mr.epoch;\n"
                "        }\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  bool ready(int min_match) const {\n"
                "    const CopyKnobs& kn = CopyKnobs::get();\n"
                "    int base = min_match;\n"
                "    if (src == 2) {\n"
                "      // In SAM v2 with qualified short match, allow entering copy steps at sam_short once match_qualified passed.\n"
                "      base = (kn.sam_short < kn.sam_match && min_match <= kn.match) ? kn.sam_short : std::max(min_match, kn.sam_match);\n"
                "    }\n"
                "    return sp >= 0 && mlen >= (base << (kn.backoff ? std::min(fails, 3) : 0));\n"
                "  }",
            ),
            (
                "    if (accepted >= drafts) ++whole, fails = 0, width = std::min(2 * width + 1, max_width);\n"
                "    else ++fails, width = k.reset ? std::max(k.n0, width / 2) : k.n0;\n"
                "    width = std::max(1, std::min(width, max_width));",
                "    if (k.sam_burst && src == 2) {\n"
                "      // SAM v2 adaptive burst ladder: 8 -> 24 -> 48 -> 63 (max_width), forgiving on strong partial hits\n"
                "      if (accepted >= drafts) {\n"
                "        ++whole, fails = 0;\n"
                "        width = (width < 24) ? 24 : (width < 48) ? 48 : max_width;\n"
                "      } else if (accepted >= 8 && accepted * 2 >= drafts) {\n"
                "        width = std::max(8, accepted);\n"
                "      } else {\n"
                "        ++fails;\n"
                "        width = std::min(8, k.n0);\n"
                "      }\n"
                "    } else {\n"
                "      if (accepted >= drafts) ++whole, fails = 0, width = std::min(2 * width + 1, max_width);\n"
                "      else ++fails, width = k.reset ? std::max(k.n0, width / 2) : k.n0;\n"
                "    }\n"
                "    width = std::max(1, std::min(width, max_width));",
            ),
        ],
        dry_run=args.dry_run,
    )

    # 2. engine/server/cmd.h (v0.4.0 fields remain identical and sufficient for SAM v2)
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
                "// cross-session SAM (DSGB10_COPY_SAM=1|2): lockstep prompt ingestion & deterministic TP state hash\n"
                "void copy_sam_on_tokens(const model::Model& m, int slot);\n"
                "uint64_t copy_sam_state_hash();",
            ),
        ],
        MARKER_V040,
        dry_run=args.dry_run,
    )

    # 3. engine/server/cmd.cpp (SAM v2 dedup + stream isolation + live 64-tok ingest + CopyWin draft-skip lookahead)
    patch_upgradable(
        srv / "cmd.cpp",
        "cmd.cpp",
        [
            (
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
                "}",
                "// DSGB10_COPY_SAM_V2: stream-isolated live chunk ingest & exact verbatim prompt chunk dedup\n"
                "void copy_sam_ingest_slot_prefix(int slot, const int32_t* h, int n) {\n"
                "  const CopyKnobs& kn = CopyKnobs::get();\n"
                "  if (!kn.sam || slot < 0 || slot >= model::kMaxSlots || !h || n <= 0) return;\n"
                "  auto& seen = g_sam_seen[slot];\n"
                "  size_t keep = 0;\n"
                "  if (seen.size() <= (size_t)n && (seen.empty() || std::memcmp(seen.data(), h, seen.size() * 4) == 0)) {\n"
                "    keep = seen.size();\n"
                "  }\n"
                "  dsgb10::CrossSessionSAM& sam = g_sam();\n"
                "  if ((int)keep < n) {\n"
                "    if (kn.sam_dedup && keep == 0 && n >= 512) {\n"
                "      sam.append_prompt_dedup(slot, h, (size_t)n);\n"
                "    } else if (kn.sam >= 2 || kn.sam_live) {\n"
                "      const size_t ov = std::min<size_t>(keep, 16);\n"
                "      sam.append_stream_tokens(slot, h + keep, (size_t)(n - (int)keep),\n"
                "                               ov > 0 ? h + keep - ov : nullptr, ov);\n"
                "    } else {\n"
                "      if (keep == 0) sam.append_separator();\n"
                "      sam.append_tokens(h + keep, (size_t)(n - (int)keep), false);\n"
                "    }\n"
                "  }\n"
                "  seen.assign(h, h + n);\n"
                "}\n"
                "void copy_sam_commit_generated(int slot, int pos0, const int32_t* gen, int n_gen) {\n"
                "  const CopyKnobs& kn = CopyKnobs::get();\n"
                "  if (!kn.sam || slot < 0 || slot >= model::kMaxSlots || !gen || n_gen <= 0) return;\n"
                "  auto& seen = g_sam_seen[slot];\n"
                "  dsgb10::CrossSessionSAM& sam = g_sam();\n"
                "  const bool use_v2 = (kn.sam >= 2 || kn.sam_live);\n"
                "  if ((int)seen.size() == pos0) {\n"
                "    if (use_v2) {\n"
                "      const size_t ov = std::min<size_t>(seen.size(), 16);\n"
                "      sam.append_stream_tokens(slot, gen, (size_t)n_gen,\n"
                "                               ov > 0 ? seen.data() + seen.size() - ov : nullptr, ov);\n"
                "    } else {\n"
                "      sam.append_tokens(gen, (size_t)n_gen, false);\n"
                "    }\n"
                "    seen.insert(seen.end(), gen, gen + n_gen);\n"
                "  } else if ((int)seen.size() > pos0 && (int)seen.size() < pos0 + n_gen) {\n"
                "    const int skip = (int)seen.size() - pos0;\n"
                "    if (use_v2) {\n"
                "      const size_t ov = std::min<size_t>(seen.size(), 16);\n"
                "      sam.append_stream_tokens(slot, gen + skip, (size_t)(n_gen - skip),\n"
                "                               ov > 0 ? seen.data() + seen.size() - ov : nullptr, ov);\n"
                "    } else {\n"
                "      sam.append_tokens(gen + skip, (size_t)(n_gen - skip), false);\n"
                "    }\n"
                "    seen.insert(seen.end(), gen + skip, gen + n_gen);\n"
                "  } else if ((int)seen.size() >= pos0 + n_gen) {\n"
                "    return;\n"
                "  } else {\n"
                "    if (use_v2) sam.append_stream_tokens(slot, gen, (size_t)n_gen);\n"
                "    else sam.append_tokens(gen, (size_t)n_gen, true);\n"
                "    seen.clear();\n"
                "  }\n"
                "}",
            ),
            (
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
                "  std::vector<int32_t> sam_gen;\n"
                "  int sam_flushed = 0;\n"
                "  if (kn.sam) {\n"
                "    sam_gen.reserve((size_t)std::min(c.max_new + 1, 4096));\n"
                "    sam_gen.push_back(c.tokens[0]);\n"
                "  }\n"
                "  auto sam_live_push = [&](int32_t tok) {\n"
                "    if (!kn.sam) return;\n"
                "    sam_gen.push_back(tok);\n"
                "    if (kn.sam_live && (int)sam_gen.size() - sam_flushed >= kn.sam_live_chunk) {\n"
                "      copy_sam_commit_generated(m.slot(), c.pos0, sam_gen.data(), (int)sam_gen.size());\n"
                "      sam_flushed = (int)sam_gen.size();\n"
                "    }\n"
                "  };\n"
                "  for (bool first = true;; first = false) {\n"
                "    const int base = tot.sampled;\n"
                "    DecodeEnd e;\n"
                "    if (!copy) {\n"
                "      e = spec_loop(m, cc, wd, [&](int i, const model::SampleOut& o, int row) {\n"
                "        last = o.row[row].token;\n"
                "        sam_live_push(last);\n"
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
                "        sam_live_push(last);\n"
                "        if (on) on(base + i, o, row);\n"
                "        ++i;\n"
                "      }, &st, &cs, kn.exit, on_flush ? OnBatchFlush([&](int) { on_flush(); }) : OnBatchFlush())[0];",
            ),
            (
                "      nc = std::min(nc, (int)model::ops::kCopyWin);\n"
                "      const int rows_all = std::min(S == 1 ? kn.rows : kn.shared, m.spec_batch_rows());\n"
                "      b.copy_cap = rows_all;\n"
                "      int off = 0, nw = 0;\n"
                "      for (int j = 0; j < nc; ++j) {\n"
                "        const int k = cand[j];\n"
                "        const int width = std::min(src[k]->width, std::max(1, (rows_all - S) / nc));\n"
                "        const int a = ahead ? run_rows[k] : 0;\n"
                "        const int room = model::ops::kCopyTok / nc;\n"
                "        const int want = std::min(1 + a + width, room);\n"
                "        b.copy_tok[off] = nx[k].tok[0];\n"
                "        const int got = 1 + src[k]->window(b.copy_tok + off + 1, want - 1);\n"
                "        if (got < 2 + a) continue;  // nothing past the step running\n"
                "        b.copy[nw++] = model::ops::CopyWin{k, nx[k].pos0, off, got, width, kn.mode};\n"
                "        off += got;\n"
                "        bound = std::max(bound, nx[k].pos0 + a + width);\n"
                "      }",
                "      const int nc_all = nc;\n"
                "      nc = std::min(nc, (int)model::ops::kCopyWin);\n"
                "      const int rows_all = std::min(S == 1 ? kn.rows : kn.shared, m.spec_batch_rows());\n"
                "      b.copy_cap = rows_all;\n"
                "      // DSGB10_SAM_SKIP_DRAFT: approve device-side DSpark draft-skip (CopyWin::mode bit 1) only when\n"
                "      // draft-agreement mode bit 0 is off AND entry k won't be rotated out of CopyWin next step.\n"
                "      const bool allow_skip = (kn.sam_skip_draft > 0 && !(kn.mode & 1) && nc_all <= (int)model::ops::kCopyWin);\n"
                "      const int skip_extra = allow_skip ? (kn.sam_skip_draft + 1) : 0;\n"
                "      int off = 0, nw = 0;\n"
                "      for (int j = 0; j < nc; ++j) {\n"
                "        const int k = cand[j];\n"
                "        const int width = std::min(src[k]->width, std::max(1, (rows_all - S) / nc));\n"
                "        const int a = ahead ? run_rows[k] : 0;\n"
                "        const int room = model::ops::kCopyTok / nc;\n"
                "        const int want = std::min(1 + a + width + skip_extra, room);\n"
                "        b.copy_tok[off] = nx[k].tok[0];\n"
                "        const int got = 1 + src[k]->window(b.copy_tok + off + 1, want - 1);\n"
                "        if (got < 2 + a) continue;  // nothing past the step running\n"
                "        const int cmode = kn.mode | (allow_skip ? 2 : 0);\n"
                "        b.copy[nw++] = model::ops::CopyWin{k, nx[k].pos0, off, got, width, cmode};\n"
                "        off += got;\n"
                "        bound = std::max(bound, nx[k].pos0 + a + width);\n"
                "      }",
            ),
            (
                "  std::vector<std::vector<int32_t>> toks(n);  // tok_0, tok_1, ..: positions pos0, pos0 + 1, ..",
                "  std::vector<std::vector<int32_t>> toks(n);  // tok_0, tok_1, ..: positions pos0, pos0 + 1, ..\n"
                "  std::vector<int> sam_flushed(n, 0);          // SAM v2: per-entry tokens already live-flushed to g_sam()",
            ),
            (
                "        if (!stop && d.sampled >= e[k].max_new) stop = true, d.why = kEndLength;\n"
                "      }\n"
                "      if (gt_on) {",
                "        if (!stop && d.sampled >= e[k].max_new) stop = true, d.why = kEndLength;\n"
                "      }\n"
                "      if (copy && kn.sam_live && !ext) {\n"
                "        const int ng = std::min((int)toks[k].size(), 1 + d.sampled);\n"
                "        if (ng - sam_flushed[k] >= kn.sam_live_chunk) {\n"
                "          copy_sam_commit_generated(e[k].slot, e[k].pos0, toks[k].data(), ng);\n"
                "          sam_flushed[k] = ng;\n"
                "        }\n"
                "      }\n"
                "      if (gt_on) {",
            ),
        ],
        dry_run=args.dry_run,
    )

    # 4. engine/server/serve.cpp (v0.4.0 lockstep hooks remain identical for SAM v2)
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
        MARKER_V040,
        dry_run=args.dry_run,
    )

    # 5. engine/model/spec.cu (100% lossless device-side DSpark draft-skip on hot copy/SAM bursts)
    patch_file(
        mdl / "spec.cu",
        [
            (
                "    const int P = s.pos0 + s.count;\n"
                "    maxk = max(0, min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));",
                "    const int P = s.pos0 + s.count;\n"
                "    maxk = (s.actual_nd < 0) ? 0 : max(0, min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));",
            ),
            (
                "// Select active sessions that can actually use draft proposals (maxk > 0) after accept updates SpecState.\n"
                "// Populates compact bent/pstab tables and sets hpass = Sd (0 = empty no-draft body, 1..bents = draft passes).\n"
                "__global__ void k_spec_draft_select(const ops::StepIn* in, const ops::SpecState* ss, int* bent, int* pstab,\n"
                "                                    cudaGraphConditionalHandle hpass, int ndb, int skip_zero) {\n"
                "  if (threadIdx.x != 0) return;\n"
                "  const int ns = min(max(in->nsess, 1), ops::kMaxSess);\n"
                "  int Sd = 0;\n"
                "  for (int k = 0; k < ns; ++k) {\n"
                "    if (!in->sess_on[k]) continue;\n"
                "    if (skip_zero) {\n"
                "      const int P = ss[k].pos0 + ss[k].count;\n"
                "      const int maxk = max(0, min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));\n"
                "      if (maxk <= 0) continue;\n"
                "    }\n"
                "    bent[Sd] = k;\n"
                "    const int sl = in->sess_slot[k];\n"
                "    for (int j = 0; j < ndb; ++j) pstab[Sd * ndb + j] = sl;\n"
                "    ++Sd;\n"
                "  }\n"
                "  cudaGraphSetConditional(hpass, (unsigned)Sd);\n"
                "}",
                "// DSGB10_COPY_SAM_V2 (DSGB10_SAM_SKIP_DRAFT): 100% lossless DSpark draft-skip on hot copy/SAM bursts.\n"
                "// Runs AFTER accept() (DSpark sliding-window KV is 100% intact) and checks actual verified ss[k].bonus\n"
                "// against host-approved CopyWin (mode bit 1 set, mode bit 0 clear). Zero miss penalty & TP=4 lockstep safe.\n"
                "__device__ __forceinline__ bool copy_covers_next(const ops::StepIn* in, int k, int P, int32_t bonus, int min_rem) {\n"
                "  if (!in->copy_on || min_rem <= 0) return false;\n"
                "  if (P >= in->spos_end[k] - 1) return false;\n"
                "  for (int w = 0; w < ops::kCopyWin; ++w) {\n"
                "    const ops::CopyWin& c = in->copy[w];\n"
                "    if (c.ent != k || c.n < 2 || c.off < 0 || c.off + c.n > ops::kCopyTok) continue;\n"
                "    if ((c.mode & 1) || !(c.mode & 2)) return false;\n"
                "    const int off = P - c.pos0;\n"
                "    if (off < 0 || off >= c.n - 1) return false;\n"
                "    if (in->copy_tok[c.off + off] != bonus) return false;\n"
                "    return (c.n - 1 - off) >= min_rem;\n"
                "  }\n"
                "  return false;\n"
                "}\n\n"
                "// Select active sessions that can actually use draft proposals (maxk > 0) after accept updates SpecState.\n"
                "// Populates compact bent/pstab tables and sets hpass = Sd (0 = empty no-draft body, 1..bents = draft passes).\n"
                "__global__ void k_spec_draft_select(const ops::StepIn* in, ops::SpecState* ss, int* bent, int* pstab,\n"
                "                                    cudaGraphConditionalHandle hpass, int ndb, int skip_zero, int skip_copy_min) {\n"
                "  if (threadIdx.x != 0) return;\n"
                "  const int ns = min(max(in->nsess, 1), ops::kMaxSess);\n"
                "  int Sd = 0;\n"
                "  for (int k = 0; k < ns; ++k) {\n"
                "    if (!in->sess_on[k]) continue;\n"
                "    const int P = ss[k].pos0 + ss[k].count;\n"
                "    if (skip_copy_min > 0 && copy_covers_next(in, k, P, ss[k].bonus, skip_copy_min)) {\n"
                "      ss[k].actual_nd = -1;\n"
                "      continue;\n"
                "    }\n"
                "    ss[k].actual_nd = 0;\n"
                "    if (skip_zero) {\n"
                "      const int maxk = max(0, min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));\n"
                "      if (maxk <= 0) continue;\n"
                "    }\n"
                "    bent[Sd] = k;\n"
                "    const int sl = in->sess_slot[k];\n"
                "    for (int j = 0; j < ndb; ++j) pstab[Sd * ndb + j] = sl;\n"
                "    ++Sd;\n"
                "  }\n"
                "  cudaGraphSetConditional(hpass, (unsigned)Sd);\n"
                "}",
            ),
            (
                "    k_spec_draft_select<<<1, 32, 0, st>>>(in_d, sp.ss, sp.bent, sp.pstab, hpass, dspark::draft_rows_batch(),\n"
                "                                          skip_zero ? 1 : 0);",
                "    static const int skip_copy_min = [] {\n"
                "      const char* v = std::getenv(\"DSGB10_SAM_SKIP_DRAFT\");\n"
                "      if (!v || !*v) return 0;\n"
                "      const int x = std::atoi(v);\n"
                "      return x <= 0 ? 0 : (x == 1 ? 16 : std::max(4, x));\n"
                "    }();\n"
                "    k_spec_draft_select<<<1, 32, 0, st>>>(in_d, sp.ss, sp.bent, sp.pstab, hpass, dspark::draft_rows_batch(),\n"
                "                                          skip_zero ? 1 : 0, skip_copy_min);",
            ),
        ],
        MARKER_V2,
        dry_run=args.dry_run,
    )

    print("Done.")


if __name__ == "__main__":
    main()
