#!/usr/bin/env python3
"""Apply clean, idempotent PearlQuant v0.4.1 E8 Cold Session Store compression onto ds41f-engine.

Runtime gating (enabled by default in start.sh as DSGB10_SPILL_E8=1; note E8 is LOSSY KV compression cos≈0.986 on SSD-spilled sessions):
  DSGB10_SPILL_E8=0  (binary default) : Raw uncompressed spill (100% upstream bit-identical path)
  DSGB10_SPILL_E8=1  (start.sh prod)  : E8-3bit + RHT lossy KV & IK (Page 3.50->2.50 MiB, Snap 2.81->1.06 MiB, End 5.81->2.38 MiB)
  DSGB10_SPILL_E8=2                   : E8-2bit + RHT lossy KV & IK (Page 3.50->1.69 MiB, Snap 2.81->0.75 MiB, End 5.81->1.69 MiB)
  DSGB10_SPILL_E8=3                   : E8-3bit + RHT lossy KV + bit-exact verbatim MXFP4 Indexer Keys (Page 3.50->2.63 MiB)

Invariants preserved:
  - Fixed-rate deterministic compressed sizes rounded to kPoolGrain (64 KiB O_DIRECT):
    every TP rank allocates identical offsets in dpool.
  - Exact GPU block_sum checksums verified over the on-disk compressed bytes on every unspill.
  - 64-byte magic/version header ("PQE8V041") validated on GPU during decompress with fatal check.
  - Separate 3 MiB spill/unspill device scratch buffers prevent aliasing when store_alloc inside
    state_unspill triggers state_spill(victim).
  - Full forward/backward compatibility with existing DSGB10K1 uncompressed kept sessions
    and mixed-codec DSGB10E8 kept session indices.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MARKER = "PEARL_V041_E8_SPILL"


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str) -> bool:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return False
    for idx, (old, new) in enumerate(replacements, 1):
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"Expected unique anchor #{idx} in {path} (found {count}):\n{old[:240]}"
            )
        text = text.replace(old, new, 1)
    path.write_text(text)
    print(f"  [ok]   {path}")
    return True


def install_header(src_hdr: Path, dst_hdr: Path) -> None:
    if not src_hdr.is_file():
        raise FileNotFoundError(f"Codec header not found: {src_hdr}")
    if dst_hdr.is_file() and dst_hdr.read_bytes() == src_hdr.read_bytes():
        print(f"  [skip] {dst_hdr} up to date")
        return
    shutil.copy2(src_hdr, dst_hdr)
    print(f"  [ok]   copied {src_hdr.name} -> {dst_hdr}")


def apply_patch(ds41f_dir: Path, codec_header: Path) -> None:
    model_dir = ds41f_dir / "engine" / "model"
    state_h = model_dir / "state.h"
    state_cu = model_dir / "state.cu"
    if not state_h.is_file() or not state_cu.is_file():
        raise FileNotFoundError(f"Expected {state_h} and {state_cu}")

    # 1. Install header-only CUDA codec into engine/model/e8_session_codec.cuh
    install_header(codec_header, model_dir / "e8_session_codec.cuh")

    # 2. Patch engine/model/state.h: add per-session dcodec + lazy scratch/err buffers to Store
    patch_file(
        state_h,
        [
            (
                "    size_t dend = Pool::kNone;\n"
                "    uint64_t dseq = 0;  // its last write (reading it back waits for that)\n"
                "    bool kept = false;  // as an earlier run kept it, not read back since: a block that differs is fatal",
                "    size_t dend = Pool::kNone;\n"
                "    uint64_t dseq = 0;  // its last write (reading it back waits for that)\n"
                "    bool kept = false;  // as an earlier run kept it, not read back since: a block that differs is fatal\n"
                f"    uint8_t dcodec = 0;  // {MARKER}: 0=raw, 1=E8-3bit, 2=E8-2bit, 3=E8-3bit+ExactIK",
            ),
            (
                "    size_t dend = Pool::kNone;\n"
                "    uint64_t dend_sum = 0;\n"
                "  };",
                "    size_t dend = Pool::kNone;\n"
                "    uint64_t dend_sum = 0;\n"
                f"    uint8_t dcodec = 0;  // {MARKER}\n"
                "  };",
            ),
            (
                "  std::vector<int> evicted;  // sessions evicted to make room, since rank 0's server last asked",
                "  std::vector<int> evicted;  // sessions evicted to make room, since rank 0's server last asked\n"
                f"  // {MARKER}: lazily allocated GPU scratch buffers (separate spill/unspill to avoid aliasing)\n"
                "  uint8_t* e8_spill_buf = nullptr;\n"
                "  uint8_t* e8_unspill_buf = nullptr;\n"
                "  size_t e8_buf_bytes = 0;\n"
                "  uint32_t* e8_err = nullptr;      // pinned mapped host ptr\n"
                "  uint32_t* e8_err_dev = nullptr;  // device ptr for e8_err",
            ),
        ],
        MARKER,
    )

    # 3. Patch engine/model/state.cu
    patch_file(
        state_cu,
        [
            # 3a. Include <cstdlib> and e8_session_codec.cuh
            (
                '#include <cstdio>\n'
                '#include <cstring>\n',
                '#include <cstdio>\n'
                '#include <cstdlib>\n'
                '#include <cstring>\n',
            ),
            (
                '#include "model/spill.h"\n',
                '#include "model/e8_session_codec.cuh"  // ' + MARKER + '\n'
                '#include "model/spill.h"\n',
            ),
            # 3b. Add runtime env gating + per-codec disk size helpers + lazy scratch allocator
            (
                "// A window snapshot's block and an end snapshot's: the draft module's windows follow the layers' rows\n"
                "size_t snap_bytes(bool spec) { return kSnapBytes + (spec ? kSpecSnapBytes : 0); }\n"
                "size_t end_bytes(bool spec) { return kEndBytes + (spec ? kSpecEndBytes : 0); }",
                "// A window snapshot's block and an end snapshot's: the draft module's windows follow the layers' rows\n"
                "size_t snap_bytes(bool spec) { return kSnapBytes + (spec ? kSpecSnapBytes : 0); }\n"
                "size_t end_bytes(bool spec) { return kEndBytes + (spec ? kSpecEndBytes : 0); }\n"
                "\n"
                f"// {MARKER}: runtime-gated E8 cold session store codec (DSGB10_SPILL_E8=0|1|2|3, default 0)\n"
                "uint8_t spill_e8_mode() {\n"
                "  static const uint8_t m = []() -> uint8_t {\n"
                "    const char* v = std::getenv(\"DSGB10_SPILL_E8\");\n"
                "    if (!v || !*v || std::strcmp(v, \"0\") == 0) return 0;\n"
                "    if (std::strcmp(v, \"2\") == 0 || std::strcmp(v, \"2bit\") == 0) return (uint8_t)pearl_e8::kE8_2Bit;\n"
                "    if (std::strcmp(v, \"3\") == 0 || std::strcmp(v, \"3bit_exact_ik\") == 0)\n"
                "      return (uint8_t)pearl_e8::kE8_3Bit_ExactIK;\n"
                "    return (uint8_t)pearl_e8::kE8_3Bit;\n"
                "  }();\n"
                "  return m;\n"
                "}\n"
                "size_t disk_page_bytes(uint8_t codec) {\n"
                "  return codec ? pearl_e8::page_disk_bytes((pearl_e8::CodecMode)codec) : kPageBytes;\n"
                "}\n"
                "size_t disk_snap_bytes(bool spec, uint8_t codec) {\n"
                "  return codec ? pearl_e8::snap_disk_bytes(spec, (pearl_e8::CodecMode)codec) : snap_bytes(spec);\n"
                "}\n"
                "size_t disk_end_bytes(bool spec, uint8_t codec) {\n"
                "  return codec ? pearl_e8::end_disk_bytes(spec, (pearl_e8::CodecMode)codec) : end_bytes(spec);\n"
                "}\n"
                "void ensure_e8_buffers(Store& s, bool spec) {\n"
                "  const size_t need = pearl_e8::max_compressed_bytes(spec);\n"
                "  if (s.e8_buf_bytes < need) {\n"
                "    if (s.e8_spill_buf) CUDA_CHECK(cudaFree(s.e8_spill_buf));\n"
                "    if (s.e8_unspill_buf) CUDA_CHECK(cudaFree(s.e8_unspill_buf));\n"
                "    CUDA_CHECK(cudaMalloc(&s.e8_spill_buf, need));\n"
                "    CUDA_CHECK(cudaMalloc(&s.e8_unspill_buf, need));\n"
                "    s.e8_buf_bytes = need;\n"
                "  }\n"
                "  if (!s.e8_err) {\n"
                "    CUDA_CHECK(cudaHostAlloc(&s.e8_err, sizeof(uint32_t), cudaHostAllocMapped));\n"
                "    CUDA_CHECK(cudaHostGetDevicePointer(&s.e8_err_dev, s.e8_err, 0));\n"
                "    *s.e8_err = 0;\n"
                "  }\n"
                "}",
            ),
            # 3c. Clean up GPU E8 scratch buffers in Store::~Store() after disk writer stops
            (
                "Store::~Store() = default;",
                f"Store::~Store() {{  // {MARKER}\n"
                "  disk.reset();\n"
                "  if (e8_spill_buf) cudaFree(e8_spill_buf);\n"
                "  if (e8_unspill_buf) cudaFree(e8_unspill_buf);\n"
                "  if (e8_err) cudaFreeHost(e8_err);\n"
                "}",
            ),
            # 3d. Kept index magic: backward-compatible DSGB10K1 (raw) + DSGB10E8 (per-session dcodec)
            (
                "constexpr char kKeptMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'K', '1'};",
                "constexpr char kKeptMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'K', '1'};\n"
                f"constexpr char kKeptMagicE8[8] = {{'D', 'S', 'G', 'B', '1', '0', 'E', '8'}};  // {MARKER}",
            ),
            (
                "  if (std::memcmp(hd.magic, kKeptMagic, sizeof kKeptMagic) != 0) return bad(\"not a kept index\");",
                "  const bool is_k1 = std::memcmp(hd.magic, kKeptMagic, sizeof kKeptMagic) == 0;\n"
                "  const bool is_e8 = std::memcmp(hd.magic, kKeptMagicE8, sizeof kKeptMagicE8) == 0;\n"
                "  if (!is_k1 && !is_e8) return bad(\"not a kept index\");",
            ),
            (
                "    k.used = r.get<uint64_t>();\n"
                "    if (!r.ok || k.h <= 0 || !hs.insert(k.h).second || np < 0 || np > max_pages || ns < 0 || ns > 4096 || (he != 0 && he != 1) ||\n"
                "        k.saved < 0 || k.saved > np * kPagePos || k.end_pos < -1 || k.end_pos > opt.max_ctx)\n"
                "      return bad(\"a bad session record\");\n"
                "    for (int j = 0; j < np; ++j) {\n"
                "      const size_t off = r.get<uint64_t>();\n"
                "      const uint64_t sum = r.get<uint64_t>();\n"
                "      if (!block(off, kPageBytes)) return bad(\"a block outside the file\");\n"
                "      k.pages.emplace_back(off, sum);\n"
                "    }\n"
                "    for (int j = 0; j < ns; ++j) {\n"
                "      const int pos = r.get<int32_t>();\n"
                "      (void)r.get<int32_t>();\n"
                "      const size_t off = r.get<uint64_t>();\n"
                "      const uint64_t sum = r.get<uint64_t>();\n"
                "      if (pos < kSnapRows || pos > opt.max_ctx || !k.snaps.emplace(pos, std::make_pair(off, sum)).second ||\n"
                "          !block(off, snap_bytes(sp)))\n"
                "        return bad(\"a bad snapshot record\");\n"
                "    }\n"
                "    if (he) {\n"
                "      k.dend = r.get<uint64_t>(), k.dend_sum = r.get<uint64_t>();\n"
                "      if (!block(k.dend, end_bytes(sp))) return bad(\"a block outside the file\");\n"
                "    }",
                "    k.used = r.get<uint64_t>();\n"
                "    const uint32_t dc = is_e8 ? r.get<uint32_t>() : 0u;\n"
                "    if (!r.ok || dc > (uint32_t)pearl_e8::kE8_3Bit_ExactIK || k.h <= 0 || !hs.insert(k.h).second || np < 0 || np > max_pages || ns < 0 || ns > 4096 || (he != 0 && he != 1) ||\n"
                "        k.saved < 0 || k.saved > np * kPagePos || k.end_pos < -1 || k.end_pos > opt.max_ctx)\n"
                "      return bad(\"a bad session record\");\n"
                "    k.dcodec = (uint8_t)dc;\n"
                "    for (int j = 0; j < np; ++j) {\n"
                "      const size_t off = r.get<uint64_t>();\n"
                "      const uint64_t sum = r.get<uint64_t>();\n"
                "      if (!block(off, disk_page_bytes(k.dcodec))) return bad(\"a block outside the file\");\n"
                "      k.pages.emplace_back(off, sum);\n"
                "    }\n"
                "    for (int j = 0; j < ns; ++j) {\n"
                "      const int pos = r.get<int32_t>();\n"
                "      (void)r.get<int32_t>();\n"
                "      const size_t off = r.get<uint64_t>();\n"
                "      const uint64_t sum = r.get<uint64_t>();\n"
                "      if (pos < kSnapRows || pos > opt.max_ctx || !k.snaps.emplace(pos, std::make_pair(off, sum)).second ||\n"
                "          !block(off, disk_snap_bytes(sp, k.dcodec)))\n"
                "        return bad(\"a bad snapshot record\");\n"
                "    }\n"
                "    if (he) {\n"
                "      k.dend = r.get<uint64_t>(), k.dend_sum = r.get<uint64_t>();\n"
                "      if (!block(k.dend, disk_end_bytes(sp, k.dcodec))) return bad(\"a block outside the file\");\n"
                "    }",
            ),
            # 3e. state_disk reuse: preserve per-session dcodec and reserve exact disk sizes
            (
                "      ss.saved = k.saved, ss.end_pos = k.end_pos, ss.used = k.used;\n"
                "      for (const auto& [off, sum] : k.pages) take(off, kPageBytes, sum), ss.dpages.push_back(off);\n"
                "      for (const auto& [pos, os] : k.snaps) take(os.first, snap_bytes(sp), os.second), ss.dsnaps.emplace(pos, os.first);\n"
                "      if (k.dend != Pool::kNone) take(k.dend, end_bytes(sp), k.dend_sum), ss.dend = k.dend;",
                "      ss.saved = k.saved, ss.end_pos = k.end_pos, ss.used = k.used, ss.dcodec = k.dcodec;\n"
                "      for (const auto& [off, sum] : k.pages) take(off, disk_page_bytes(k.dcodec), sum), ss.dpages.push_back(off);\n"
                "      for (const auto& [pos, os] : k.snaps) take(os.first, disk_snap_bytes(sp, k.dcodec), os.second), ss.dsnaps.emplace(pos, os.first);\n"
                "      if (k.dend != Pool::kNone) take(k.dend, disk_end_bytes(sp, k.dcodec), k.dend_sum), ss.dend = k.dend;",
            ),
            # 3f. state_keep: emit DSGB10K1 if all raw (100% legacy compatible), else DSGB10E8 with per-session dcodec
            (
                "  int n = 0;\n"
                "  for (const auto& [h, ss] : s.sess) {\n"
                "    if (!ss.disk) continue;\n"
                "    ++n;\n"
                "    put<int32_t>(f, h), put<int32_t>(f, ss.saved), put<int32_t>(f, ss.end_pos);\n"
                "    put<int32_t>(f, (int32_t)ss.dpages.size()), put<int32_t>(f, (int32_t)ss.dsnaps.size());\n"
                "    put<int32_t>(f, ss.dend != Pool::kNone), put<uint64_t>(f, ss.used);\n"
                "    for (const size_t o : ss.dpages) put<uint64_t>(f, o), put<uint64_t>(f, *s.disk->sum(o, false));\n"
                "    for (const auto& [pos, o] : ss.dsnaps)\n"
                "      put<int32_t>(f, pos), put<int32_t>(f, 0), put<uint64_t>(f, o), put<uint64_t>(f, *s.disk->sum(o, false));\n"
                "    if (ss.dend != Pool::kNone) put<uint64_t>(f, ss.dend), put<uint64_t>(f, *s.disk->sum(ss.dend, false));\n"
                "  }\n"
                "  KeptHeader hd{};\n"
                "  std::memcpy(hd.magic, kKeptMagic, sizeof kKeptMagic);",
                "  bool any_e8 = false;\n"
                "  for (const auto& [h, ss] : s.sess)\n"
                "    if (ss.disk && ss.dcodec) any_e8 = true;\n"
                "  int n = 0;\n"
                "  for (const auto& [h, ss] : s.sess) {\n"
                "    if (!ss.disk) continue;\n"
                "    ++n;\n"
                "    put<int32_t>(f, h), put<int32_t>(f, ss.saved), put<int32_t>(f, ss.end_pos);\n"
                "    put<int32_t>(f, (int32_t)ss.dpages.size()), put<int32_t>(f, (int32_t)ss.dsnaps.size());\n"
                "    put<int32_t>(f, ss.dend != Pool::kNone), put<uint64_t>(f, ss.used);\n"
                "    if (any_e8) put<uint32_t>(f, (uint32_t)ss.dcodec);\n"
                "    for (const size_t o : ss.dpages) put<uint64_t>(f, o), put<uint64_t>(f, *s.disk->sum(o, false));\n"
                "    for (const auto& [pos, o] : ss.dsnaps)\n"
                "      put<int32_t>(f, pos), put<int32_t>(f, 0), put<uint64_t>(f, o), put<uint64_t>(f, *s.disk->sum(o, false));\n"
                "    if (ss.dend != Pool::kNone) put<uint64_t>(f, ss.dend), put<uint64_t>(f, *s.disk->sum(ss.dend, false));\n"
                "  }\n"
                "  KeptHeader hd{};\n"
                "  std::memcpy(hd.magic, any_e8 ? kKeptMagicE8 : kKeptMagic, sizeof kKeptMagic);",
            ),
            # 3g. disk_release: release exact per-session compressed block sizes
            (
                "void disk_release(Store& s, Store::Sess& ss, bool spec) {\n"
                "  for (const size_t o : ss.dpages) s.dpool.give_off(o, kPageBytes), s.dbytes -= Pool::round(kPageBytes);\n"
                "  for (const auto& sn : ss.dsnaps) s.dpool.give_off(sn.second, snap_bytes(spec)), s.dbytes -= Pool::round(snap_bytes(spec));\n"
                "  if (ss.dend != Pool::kNone) s.dpool.give_off(ss.dend, end_bytes(spec)), s.dbytes -= Pool::round(end_bytes(spec));\n"
                "  ss.dpages.clear();\n"
                "  ss.dsnaps.clear();\n"
                "  ss.dend = Pool::kNone;\n"
                "}",
                "void disk_release(Store& s, Store::Sess& ss, bool spec) {\n"
                "  const size_t pb = disk_page_bytes(ss.dcodec);\n"
                "  const size_t sb = disk_snap_bytes(spec, ss.dcodec);\n"
                "  const size_t eb = disk_end_bytes(spec, ss.dcodec);\n"
                "  for (const size_t o : ss.dpages) s.dpool.give_off(o, pb), s.dbytes -= Pool::round(pb);\n"
                "  for (const auto& sn : ss.dsnaps) s.dpool.give_off(sn.second, sb), s.dbytes -= Pool::round(sb);\n"
                "  if (ss.dend != Pool::kNone) s.dpool.give_off(ss.dend, eb), s.dbytes -= Pool::round(eb);\n"
                "  ss.dpages.clear();\n"
                "  ss.dsnaps.clear();\n"
                "  ss.dend = Pool::kNone;\n"
                "  ss.dcodec = 0;\n"
                "}",
            ),
            # 3h. state_spill: on-GPU E8 compress -> checksum -> staging write (or untouched raw path when codec==0)
            (
                "  bool room = s.disk != nullptr;\n"
                "  for (size_t i = 0; room && i < ss.pages.size(); ++i)\n"
                "    room = (dp.emplace_back(disk_take(h, kPageBytes)), dp.back() != Pool::kNone);\n"
                "  for (auto i = ss.snaps.begin(); room && i != ss.snaps.end(); ++i)\n"
                "    room = (ds[i->first] = disk_take(h, snap_bytes(sp))) != Pool::kNone;\n"
                "  if (room && ss.end) room = (de = disk_take(h, end_bytes(sp))) != Pool::kNone;\n"
                "  if (!room) {\n"
                "    if (s.disk) {\n"
                "      if (!dp.empty() && dp.back() == Pool::kNone) dp.pop_back();\n"
                "      for (auto i = ds.begin(); i != ds.end();)\n"
                "        i = i->second == Pool::kNone ? ds.erase(i) : std::next(i);\n"
                "      Store::Sess tmp;\n"
                "      tmp.dpages = dp, tmp.dsnaps = ds, tmp.dend = de;\n"
                "      disk_release(s, tmp, sp);\n"
                "    }\n"
                "    state_free(h);\n"
                "    s.evicted.push_back(h);\n"
                "    return;\n"
                "  }\n"
                "  const size_t b0 = s.bytes;  // spilling only releases blocks\n"
                "  s.disk->begin(st);  // the checksums of what goes out, then the copies (each timed: spill.cpp)\n"
                "  for (size_t i = 0; i < ss.pages.size(); ++i) sum_block(ss.pages[i], kPageBytes, s.disk->sum(dp[i], false), st);\n"
                "  for (const auto& sn : ss.snaps) sum_block(sn.second, snap_bytes(sp), s.disk->sum(ds.at(sn.first), false), st);\n"
                "  if (ss.end) sum_block(ss.end, end_bytes(sp), s.disk->sum(de, false), st);\n"
                "  for (size_t i = 0; i < ss.pages.size(); ++i) {\n"
                "    ss.dseq = s.disk->write(ss.pages[i], kPageBytes, dp[i], st);\n"
                "    store_release(ss.pages[i], kPageBytes);\n"
                "  }\n"
                "  for (const auto& sn : ss.snaps) {\n"
                "    ss.dseq = s.disk->write(sn.second, snap_bytes(sp), ds.at(sn.first), st);\n"
                "    store_release(sn.second, snap_bytes(sp));\n"
                "  }\n"
                "  if (ss.end) {\n"
                "    ss.dseq = s.disk->write(ss.end, end_bytes(sp), de, st);\n"
                "    store_release(ss.end, end_bytes(sp));\n"
                "  }\n"
                "  s.disk->flush(st);\n"
                "  ss.pages.clear();\n"
                "  ss.snaps.clear();\n"
                "  ss.end = nullptr;\n"
                "  ss.disk = true;\n"
                "  ss.dpages = std::move(dp);\n"
                "  ss.dsnaps = std::move(ds);\n"
                "  ss.dend = de;\n"
                "  if (rank == 0)\n"
                "    std::printf(\"state: session %d spilled to disk (%.1f MiB; %.2f of %.2f GiB of the file in use; host %.2f ms)\\n\", h,\n"
                "                (b0 - s.bytes) / 1048576.0, s.dbytes / 1073741824.0, s.dpool.size / 1073741824.0,\n"
                "                1e3 * (wall_s() - t0));",
                "  const uint8_t codec = spill_e8_mode();\n"
                "  const size_t dpb = disk_page_bytes(codec);\n"
                "  const size_t dsb = disk_snap_bytes(sp, codec);\n"
                "  const size_t deb = disk_end_bytes(sp, codec);\n"
                "  bool room = s.disk != nullptr;\n"
                "  for (size_t i = 0; room && i < ss.pages.size(); ++i)\n"
                "    room = (dp.emplace_back(disk_take(h, dpb)), dp.back() != Pool::kNone);\n"
                "  for (auto i = ss.snaps.begin(); room && i != ss.snaps.end(); ++i)\n"
                "    room = (ds[i->first] = disk_take(h, dsb)) != Pool::kNone;\n"
                "  if (room && ss.end) room = (de = disk_take(h, deb)) != Pool::kNone;\n"
                "  if (!room) {\n"
                "    if (s.disk) {\n"
                "      if (!dp.empty() && dp.back() == Pool::kNone) dp.pop_back();\n"
                "      for (auto i = ds.begin(); i != ds.end();)\n"
                "        i = i->second == Pool::kNone ? ds.erase(i) : std::next(i);\n"
                "      Store::Sess tmp;\n"
                "      tmp.dpages = dp, tmp.dsnaps = ds, tmp.dend = de, tmp.dcodec = codec;\n"
                "      disk_release(s, tmp, sp);\n"
                "    }\n"
                "    state_free(h);\n"
                "    s.evicted.push_back(h);\n"
                "    return;\n"
                "  }\n"
                "  const size_t b0 = s.bytes;  // spilling only releases blocks\n"
                "  size_t disk_written = 0;\n"
                "  s.disk->begin(st);  // the checksums (and E8 encode) of what goes out, then the copies\n"
                "  if (!codec) {\n"
                "    for (size_t i = 0; i < ss.pages.size(); ++i) sum_block(ss.pages[i], kPageBytes, s.disk->sum(dp[i], false), st);\n"
                "    for (const auto& sn : ss.snaps) sum_block(sn.second, snap_bytes(sp), s.disk->sum(ds.at(sn.first), false), st);\n"
                "    if (ss.end) sum_block(ss.end, end_bytes(sp), s.disk->sum(de, false), st);\n"
                "    for (size_t i = 0; i < ss.pages.size(); ++i) {\n"
                "      ss.dseq = s.disk->write(ss.pages[i], kPageBytes, dp[i], st);\n"
                "      disk_written += Pool::round(kPageBytes);\n"
                "      store_release(ss.pages[i], kPageBytes);\n"
                "    }\n"
                "    for (const auto& sn : ss.snaps) {\n"
                "      ss.dseq = s.disk->write(sn.second, snap_bytes(sp), ds.at(sn.first), st);\n"
                "      disk_written += Pool::round(snap_bytes(sp));\n"
                "      store_release(sn.second, snap_bytes(sp));\n"
                "    }\n"
                "    if (ss.end) {\n"
                "      ss.dseq = s.disk->write(ss.end, end_bytes(sp), de, st);\n"
                "      disk_written += Pool::round(end_bytes(sp));\n"
                "      store_release(ss.end, end_bytes(sp));\n"
                "    }\n"
                "  } else {\n"
                "    ensure_e8_buffers(s, sp);\n"
                "    const auto cm = (pearl_e8::CodecMode)codec;\n"
                "    for (size_t i = 0; i < ss.pages.size(); ++i) {\n"
                "      pearl_e8::compress_page(ss.pages[i], s.e8_spill_buf, cm, st);\n"
                "      sum_block(s.e8_spill_buf, dpb, s.disk->sum(dp[i], false), st);\n"
                "      ss.dseq = s.disk->write(s.e8_spill_buf, dpb, dp[i], st);\n"
                "      disk_written += Pool::round(dpb);\n"
                "      store_release(ss.pages[i], kPageBytes);\n"
                "    }\n"
                "    for (const auto& sn : ss.snaps) {\n"
                "      pearl_e8::compress_snap(sn.second, s.e8_spill_buf, sp, cm, st);\n"
                "      sum_block(s.e8_spill_buf, dsb, s.disk->sum(ds.at(sn.first), false), st);\n"
                "      ss.dseq = s.disk->write(s.e8_spill_buf, dsb, ds.at(sn.first), st);\n"
                "      disk_written += Pool::round(dsb);\n"
                "      store_release(sn.second, snap_bytes(sp));\n"
                "    }\n"
                "    if (ss.end) {\n"
                "      pearl_e8::compress_end(ss.end, s.e8_spill_buf, sp, cm, st);\n"
                "      sum_block(s.e8_spill_buf, deb, s.disk->sum(de, false), st);\n"
                "      ss.dseq = s.disk->write(s.e8_spill_buf, deb, de, st);\n"
                "      disk_written += Pool::round(deb);\n"
                "      store_release(ss.end, end_bytes(sp));\n"
                "    }\n"
                "  }\n"
                "  s.disk->flush(st);\n"
                "  ss.pages.clear();\n"
                "  ss.snaps.clear();\n"
                "  ss.end = nullptr;\n"
                "  ss.disk = true;\n"
                "  ss.dcodec = codec;\n"
                "  ss.dpages = std::move(dp);\n"
                "  ss.dsnaps = std::move(ds);\n"
                "  ss.dend = de;\n"
                "  if (rank == 0) {\n"
                "    if (codec)\n"
                "      std::printf(\"state: session %d spilled to disk (E8 mode=%u: %.1f -> %.1f MiB, %.2fx; %.2f of %.2f GiB of the file in use; host %.2f ms)\\n\",\n"
                "                  h, (unsigned)codec, (b0 - s.bytes) / 1048576.0, disk_written / 1048576.0,\n"
                "                  (b0 - s.bytes) / std::max<double>(1.0, (double)disk_written),\n"
                "                  s.dbytes / 1073741824.0, s.dpool.size / 1073741824.0, 1e3 * (wall_s() - t0));\n"
                "    else\n"
                "      std::printf(\"state: session %d spilled to disk (%.1f MiB; %.2f of %.2f GiB of the file in use; host %.2f ms)\\n\", h,\n"
                "                  (b0 - s.bytes) / 1048576.0, s.dbytes / 1073741824.0, s.dpool.size / 1073741824.0,\n"
                "                  1e3 * (wall_s() - t0));\n"
                "  }",
            ),
            # 3i. state_unspill: exact checksum check + on-GPU E8 decompress with magic/version validation (v1.7 PR #21 compatible)
            (
                "  size_t got = 0;\n"
                "  std::vector<size_t> back;  // the file offsets of the blocks that came back\n"
                "  const auto read = [&](uint8_t* dst, size_t bytes, size_t off) {\n"
                "    s.disk->read(dst, bytes, off, st);\n"
                "    sum_block(dst, bytes, s.disk->sum(off, true), st);\n"
                "    back.push_back(off);\n"
                "    got += Pool::round(bytes);\n"
                "  };\n"
                "  s.pinned.push_back(h);  // its own blocks' allocations never evict it\n"
                "  for (size_t i = 0; i < ss.dpages.size(); ++i) {\n"
                "    uint8_t* p = store_alloc(h, kPageBytes);\n"
                "    if (!p) break;\n"
                "    ss.pages.push_back(p);\n"
                "  }\n"
                "  ss.saved = std::min(ss.saved, (int)ss.pages.size() * kPagePos);\n"
                "  const auto restore_end = [&] {\n"
                "    if (ss.dend != Pool::kNone && ss.end_pos <= ss.saved)\n"
                "      if ((ss.end = store_alloc(h, end_bytes(sp)))) read(ss.end, end_bytes(sp), ss.dend);\n"
                "    if (!ss.end) ss.end_pos = -1;\n"
                "  };\n"
                "  if (!window_first) restore_end();\n"
                "\n"
                "  // Pages alone cannot resume a displaced session. Give one reachable window\n"
                "  // priority over later snapshots, which may lie beyond the pages that fit.\n"
                "  const auto window_at = [&](int saved) {\n"
                "    if (preferred_snap >= 0 && (preferred_snap & ~1) <= saved) {\n"
                "      auto exact = ss.dsnaps.find(preferred_snap);\n"
                "      if (exact != ss.dsnaps.end()) return exact;\n"
                "    }\n"
                "    const int cap = window_limit >= 0 ? std::min(saved, window_limit) : saved;\n"
                "    if (cap <= 0) return ss.dsnaps.end();\n"
                "    auto w = ss.dsnaps.upper_bound(cap | 1);  // odd snapshot keys restart one position earlier\n"
                "    if (w == ss.dsnaps.begin()) return ss.dsnaps.end();\n"
                "    --w;\n"
                "    return w->first > 1 ? w : ss.dsnaps.end();\n"
                "  };\n"
                "  auto window = window_at(ss.saved);\n"
                "  if (window != ss.dsnaps.end()) {\n"
                "    uint8_t* buf = store_alloc(h, snap_bytes(sp));\n"
                "    if (!buf && !ss.end && !ss.pages.empty() && kPageBytes >= snap_bytes(sp)) {\n"
                "      const int shorter = std::min(ss.saved, (int)(ss.pages.size() - 1) * kPagePos);\n"
                "      auto earlier = window_at(shorter);\n"
                "      if (earlier != ss.dsnaps.end()) {\n"
                "        // The last page has not been read yet. Exchange it for a snapshot only\n"
                "        // if the remaining contiguous pages cover that snapshot's restart.\n"
                "        store_release(ss.pages.back(), kPageBytes);\n"
                "        ss.pages.pop_back();\n"
                "        ss.saved = shorter;\n"
                "        window = earlier;\n"
                "        buf = store_alloc(h, snap_bytes(sp));\n"
                "      }\n"
                "    }\n"
                "    if (buf) {\n"
                "      read(buf, snap_bytes(sp), window->second);\n"
                "      ss.snaps.emplace(window->first, buf);\n"
                "    }\n"
                "  }\n"
                "  if (window_first) restore_end();\n"
                "  for (size_t i = 0; i < ss.pages.size(); ++i) read(ss.pages[i], kPageBytes, ss.dpages[i]);\n"
                "  for (auto i = ss.dsnaps.rbegin(); i != ss.dsnaps.rend(); ++i) {\n"
                "    if (ss.snaps.count(i->first)) continue;\n"
                "    if (i->first > ss.saved) continue;  // disk_release still returns the skipped blocks\n"
                "    uint8_t* b = store_alloc(h, snap_bytes(sp));\n"
                "    if (!b) break;\n"
                "    read(b, snap_bytes(sp), i->second);\n"
                "    ss.snaps.emplace(i->first, b);\n"
                "  }\n"
                "  s.pinned.pop_back();\n"
                "  CUDA_CHECK(cudaStreamSynchronize(st));\n"
                "  const double t2 = wall_s();\n"
                "  size_t bad = 0;\n"
                "  uint64_t fp = 0;  // the checksums' xor, logged: a check that compared nothing would show as 0\n"
                "  for (const size_t o : back) bad += *s.disk->sum(o, false) != *s.disk->sum(o, true), fp ^= *s.disk->sum(o, true);\n"
                "  // A rank-local cold fallback would leave the other ranks using a different state.\n"
                "  if (bad)\n"
                "    die(\"state: session %d: checksum mismatch in %zu of %zu blocks from %s (rank %d)\",\n"
                "        h, bad, back.size(), s.disk->path().c_str(), rank);",
                "  const uint8_t codec = ss.dcodec;\n"
                "  if (codec) {\n"
                "    ensure_e8_buffers(s, sp);\n"
                "    *s.e8_err = 0;\n"
                "  }\n"
                "  size_t got = 0;\n"
                "  std::vector<size_t> back;  // the file offsets of the blocks that came back\n"
                "  const auto read = [&](uint8_t* dst, size_t bytes, size_t off, pearl_e8::BlockType btype) {\n"
                "    if (!codec) {\n"
                "      s.disk->read(dst, bytes, off, st);\n"
                "      sum_block(dst, bytes, s.disk->sum(off, true), st);\n"
                "      back.push_back(off);\n"
                "      got += Pool::round(bytes);\n"
                "      return;\n"
                "    }\n"
                "    const auto cm = (pearl_e8::CodecMode)codec;\n"
                "    const size_t db = btype == pearl_e8::kBlockPage ? pearl_e8::page_disk_bytes(cm)\n"
                "                    : btype == pearl_e8::kBlockSnap ? pearl_e8::snap_disk_bytes(sp, cm)\n"
                "                                                    : pearl_e8::end_disk_bytes(sp, cm);\n"
                "    s.disk->read(s.e8_unspill_buf, db, off, st);\n"
                "    sum_block(s.e8_unspill_buf, db, s.disk->sum(off, true), st);\n"
                "    if (btype == pearl_e8::kBlockPage) pearl_e8::decompress_page(s.e8_unspill_buf, dst, cm, s.e8_err_dev, st);\n"
                "    else if (btype == pearl_e8::kBlockSnap) pearl_e8::decompress_snap(s.e8_unspill_buf, dst, sp, cm, s.e8_err_dev, st);\n"
                "    else pearl_e8::decompress_end(s.e8_unspill_buf, dst, sp, cm, s.e8_err_dev, st);\n"
                "    back.push_back(off);\n"
                "    got += Pool::round(db);\n"
                "  };\n"
                "  s.pinned.push_back(h);  // its own blocks' allocations never evict it\n"
                "  for (size_t i = 0; i < ss.dpages.size(); ++i) {\n"
                "    uint8_t* p = store_alloc(h, kPageBytes);\n"
                "    if (!p) break;\n"
                "    ss.pages.push_back(p);\n"
                "  }\n"
                "  ss.saved = std::min(ss.saved, (int)ss.pages.size() * kPagePos);\n"
                "  const auto restore_end = [&] {\n"
                "    if (ss.dend != Pool::kNone && ss.end_pos <= ss.saved)\n"
                "      if ((ss.end = store_alloc(h, end_bytes(sp)))) read(ss.end, end_bytes(sp), ss.dend, pearl_e8::kBlockEnd);\n"
                "    if (!ss.end) ss.end_pos = -1;\n"
                "  };\n"
                "  if (!window_first) restore_end();\n"
                "\n"
                "  const auto window_at = [&](int saved) {\n"
                "    if (preferred_snap >= 0 && (preferred_snap & ~1) <= saved) {\n"
                "      auto exact = ss.dsnaps.find(preferred_snap);\n"
                "      if (exact != ss.dsnaps.end()) return exact;\n"
                "    }\n"
                "    const int cap = window_limit >= 0 ? std::min(saved, window_limit) : saved;\n"
                "    if (cap <= 0) return ss.dsnaps.end();\n"
                "    auto w = ss.dsnaps.upper_bound(cap | 1);\n"
                "    if (w == ss.dsnaps.begin()) return ss.dsnaps.end();\n"
                "    --w;\n"
                "    return w->first > 1 ? w : ss.dsnaps.end();\n"
                "  };\n"
                "  auto window = window_at(ss.saved);\n"
                "  if (window != ss.dsnaps.end()) {\n"
                "    uint8_t* buf = store_alloc(h, snap_bytes(sp));\n"
                "    if (!buf && !ss.end && !ss.pages.empty() && kPageBytes >= snap_bytes(sp)) {\n"
                "      const int shorter = std::min(ss.saved, (int)(ss.pages.size() - 1) * kPagePos);\n"
                "      auto earlier = window_at(shorter);\n"
                "      if (earlier != ss.dsnaps.end()) {\n"
                "        store_release(ss.pages.back(), kPageBytes);\n"
                "        ss.pages.pop_back();\n"
                "        ss.saved = shorter;\n"
                "        window = earlier;\n"
                "        buf = store_alloc(h, snap_bytes(sp));\n"
                "      }\n"
                "    }\n"
                "    if (buf) {\n"
                "      read(buf, snap_bytes(sp), window->second, pearl_e8::kBlockSnap);\n"
                "      ss.snaps.emplace(window->first, buf);\n"
                "    }\n"
                "  }\n"
                "  if (window_first) restore_end();\n"
                "  for (size_t i = 0; i < ss.pages.size(); ++i) read(ss.pages[i], kPageBytes, ss.dpages[i], pearl_e8::kBlockPage);\n"
                "  for (auto i = ss.dsnaps.rbegin(); i != ss.dsnaps.rend(); ++i) {\n"
                "    if (ss.snaps.count(i->first)) continue;\n"
                "    if (i->first > ss.saved) continue;\n"
                "    uint8_t* b = store_alloc(h, snap_bytes(sp));\n"
                "    if (!b) break;\n"
                "    read(b, snap_bytes(sp), i->second, pearl_e8::kBlockSnap);\n"
                "    ss.snaps.emplace(i->first, b);\n"
                "  }\n"
                "  s.pinned.pop_back();\n"
                "  CUDA_CHECK(cudaStreamSynchronize(st));\n"
                "  const double t2 = wall_s();\n"
                "  size_t bad = 0;\n"
                "  uint64_t fp = 0;  // the checksums' xor, logged: a check that compared nothing would show as 0\n"
                "  for (const size_t o : back) bad += *s.disk->sum(o, false) != *s.disk->sum(o, true), fp ^= *s.disk->sum(o, true);\n"
                "  // A rank-local cold fallback would leave the other ranks using a different state.\n"
                "  if (bad)\n"
                "    die(\"state: session %d: checksum mismatch in %zu of %zu blocks from %s (rank %d)\",\n"
                "        h, bad, back.size(), s.disk->path().c_str(), rank);\n"
                "  if (codec && *s.e8_err)\n"
                "    die(\"state: session %d: invalid E8 block header (mode=%u) from %s (rank %d)\",\n"
                "        h, (unsigned)codec, s.disk->path().c_str(), rank);",
            ),
            # 3j. state_drop, state_drop_snap, Model::state_info: use per-session disk sizes
            (
                "  if (ss.disk) {  // the file's blocks\n"
                "    for (auto i = ss.dsnaps.upper_bound(from); i != ss.dsnaps.end();) {\n"
                "      s.dpool.give_off(i->second, snap_bytes(sp)), s.dbytes -= Pool::round(snap_bytes(sp));\n"
                "      i = ss.dsnaps.erase(i);\n"
                "    }\n"
                "    if (ss.end_pos > from) {\n"
                "      if (ss.dend != Pool::kNone) s.dpool.give_off(ss.dend, end_bytes(sp)), s.dbytes -= Pool::round(end_bytes(sp));\n"
                "      ss.dend = Pool::kNone;\n"
                "      ss.end_pos = -1;\n"
                "    }\n"
                "    ss.saved = std::min(ss.saved, from);\n"
                "    while ((int)ss.dpages.size() > (ss.saved + kPagePos - 1) / kPagePos) {\n"
                "      s.dpool.give_off(ss.dpages.back(), kPageBytes), s.dbytes -= Pool::round(kPageBytes);\n"
                "      ss.dpages.pop_back();\n"
                "    }\n"
                "    return;\n"
                "  }",
                "  if (ss.disk) {  // the file's blocks\n"
                "    const size_t dpb = disk_page_bytes(ss.dcodec);\n"
                "    const size_t dsb = disk_snap_bytes(sp, ss.dcodec);\n"
                "    const size_t deb = disk_end_bytes(sp, ss.dcodec);\n"
                "    for (auto i = ss.dsnaps.upper_bound(from); i != ss.dsnaps.end();) {\n"
                "      s.dpool.give_off(i->second, dsb), s.dbytes -= Pool::round(dsb);\n"
                "      i = ss.dsnaps.erase(i);\n"
                "    }\n"
                "    if (ss.end_pos > from) {\n"
                "      if (ss.dend != Pool::kNone) s.dpool.give_off(ss.dend, deb), s.dbytes -= Pool::round(deb);\n"
                "      ss.dend = Pool::kNone;\n"
                "      ss.end_pos = -1;\n"
                "    }\n"
                "    ss.saved = std::min(ss.saved, from);\n"
                "    while ((int)ss.dpages.size() > (ss.saved + kPagePos - 1) / kPagePos) {\n"
                "      s.dpool.give_off(ss.dpages.back(), dpb), s.dbytes -= Pool::round(dpb);\n"
                "      ss.dpages.pop_back();\n"
                "    }\n"
                "    return;\n"
                "  }",
            ),
            (
                "  if (it->second.disk) {\n"
                "    const auto i = it->second.dsnaps.find(pos);\n"
                "    if (i == it->second.dsnaps.end()) return;\n"
                "    s.dpool.give_off(i->second, snap_bytes(spec != nullptr)), s.dbytes -= Pool::round(snap_bytes(spec != nullptr));\n"
                "    it->second.dsnaps.erase(i);\n"
                "    return;\n"
                "  }",
                "  if (it->second.disk) {\n"
                "    const auto i = it->second.dsnaps.find(pos);\n"
                "    if (i == it->second.dsnaps.end()) return;\n"
                "    const size_t dsb = disk_snap_bytes(spec != nullptr, it->second.dcodec);\n"
                "    s.dpool.give_off(i->second, dsb), s.dbytes -= Pool::round(dsb);\n"
                "    it->second.dsnaps.erase(i);\n"
                "    return;\n"
                "  }",
            ),
            (
                "    r.disk_bytes = ss.dpages.size() * Pool::round(kPageBytes) + ss.dsnaps.size() * Pool::round(snap_bytes(spec)) +\n"
                "                   (ss.dend != Pool::kNone ? Pool::round(end_bytes(spec)) : 0);",
                "    r.disk_bytes = ss.dpages.size() * Pool::round(disk_page_bytes(ss.dcodec)) +\n"
                "                   ss.dsnaps.size() * Pool::round(disk_snap_bytes(spec, ss.dcodec)) +\n"
                "                   (ss.dend != Pool::kNone ? Pool::round(disk_end_bytes(spec, ss.dcodec)) : 0);",
            ),
        ],
        MARKER,
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_hdr = repo_root / "experiments" / "kv_e8" / "e8_session_codec.cuh"
    ap = argparse.ArgumentParser(
        description="Apply PearlQuant v0.4.1 E8 Cold Session Store compression patch to ds41f-engine."
    )
    ap.add_argument("ds41f_dir", type=Path, help="Path to ds41f-engine checkout")
    ap.add_argument(
        "--codec-header",
        type=Path,
        default=default_hdr,
        help=f"Path to e8_session_codec.cuh (default: {default_hdr})",
    )
    args = ap.parse_args()
    ds41f_dir = args.ds41f_dir.resolve()
    codec_hdr = args.codec_header.resolve()
    print(f"Applying PearlQuant v0.4.1 E8 Cold Session Store patch to {ds41f_dir} ...")
    apply_patch(ds41f_dir, codec_hdr)
    print("Done. Set DSGB10_SPILL_E8=1 (E8-3bit), 2 (E8-2bit), or 3 (E8-3bit+ExactIK) to enable at runtime (default 0).")


if __name__ == "__main__":
    main()
