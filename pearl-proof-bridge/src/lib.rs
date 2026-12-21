use std::ffi::CString;
use std::os::raw::{c_char, c_int};
use std::slice;

use anyhow::{Context, Result, ensure};
use base64::Engine;
use pearl_blake3::{MerkleTree, blake3_digest};
use primitive_types::U256;
use zk_pow::v2::ffi::plain_proof::MatrixMerkleProof;
use zk_pow::v4::api::plain_proof::PlainProofV4;
use zk_pow::v4::api::prequant::BLOCK_SIZE;
use zk_pow::v4::api::primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides};
use zk_pow::v4::api::proof_utils::{nbits_to_difficulty, operand_digest_fp10};
use zk_pow::v4::api::public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant};
use zk_pow::v4::api::verify::{diagnose_jackpot_policy, verify_plain_proof};
use zk_pow::v4::api::zk::Fp8Prover;

const LABEL_KEY_A: &[u8] = b"pearl/v4/FP8/key-A";
const LABEL_KEY_B: &[u8] = b"pearl/v4/FP8/key-B";
const LABEL_SEED_A: &[u8] = b"pearl/v4/FP8/seed-A";
const LABEL_SEED_B: &[u8] = b"pearl/v4/FP8/seed-B";
const LABEL_NOISE_LINE: &[u8] = b"pearl/v4/FP8/noise-line";
const LABEL_JACKPOT: &[u8] = b"pearl/v4/FP8/jackpot";

fn subkey(label: &[u8], parent: Option<&Hash256>) -> Hash256 {
    blake3_digest(label, parent.copied())
}

fn hash_labelled(msg: &[u8], label: &[u8], parent: Option<&Hash256>) -> Hash256 {
    blake3_digest(msg, Some(subkey(label, parent)))
}

fn encode_p_b(k: u32, r: u16, n: u32, hash_id_b: u8, w: u32) -> [u8; 19] {
    let mut out = [0u8; 19];
    out[0..4].copy_from_slice(&k.to_le_bytes());
    out[4..6].copy_from_slice(&r.to_le_bytes());
    out[6] = Quant::Fp8E4M3Prequant as u8;
    out[7] = Device::B200 as u8;
    out[8..12].copy_from_slice(&n.to_le_bytes());
    out[12] = hash_id_b;
    out[13..17].copy_from_slice(&w.to_le_bytes());
    out[17..19].copy_from_slice(&0u16.to_le_bytes()); // dense: e = 0
    out
}

fn encode_p_a(m: u32, hash_id_a: u8, h: u32) -> [u8; 9] {
    let mut out = [0u8; 9];
    out[0..4].copy_from_slice(&m.to_le_bytes());
    out[4] = hash_id_a;
    out[5..9].copy_from_slice(&h.to_le_bytes());
    out
}

fn copy_out(dst: *mut u8, src: &Hash256) {
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, 32);
    }
}

fn set_error(err_out: *mut *mut c_char, msg: &str) {
    if !err_out.is_null() {
        let safe = msg.replace('\0', " ");
        if let Ok(cs) = CString::new(safe) {
            unsafe {
                *err_out = cs.into_raw();
            }
        }
    }
}

/// keyA = H_"key-A"(proposed_header_76)
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_key_a(header76: *const u8, out32: *mut u8) -> c_int {
    if header76.is_null() || out32.is_null() {
        return -1;
    }
    let h = unsafe { slice::from_raw_parts(header76, 76) };
    let k = hash_labelled(h, LABEL_KEY_A, None);
    copy_out(out32, &k);
    0
}

/// keyB = H_"key-B"(ancestor_header_108)
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_key_b(ancestor108: *const u8, out32: *mut u8) -> c_int {
    if ancestor108.is_null() || out32.is_null() {
        return -1;
    }
    let a = unsafe { slice::from_raw_parts(ancestor108, 108) };
    let k = hash_labelled(a, LABEL_KEY_B, None);
    copy_out(out32, &k);
    0
}

/// HA/HB = BLAKE3(values_root || scales_root; key)
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_operand_digest(
    values_root32: *const u8,
    scales_root32: *const u8,
    key32: *const u8,
    out32: *mut u8,
) -> c_int {
    if values_root32.is_null() || scales_root32.is_null() || key32.is_null() || out32.is_null() {
        return -1;
    }
    let vr: Hash256 = unsafe { slice::from_raw_parts(values_root32, 32) }.try_into().unwrap();
    let sr: Hash256 = unsafe { slice::from_raw_parts(scales_root32, 32) }.try_into().unwrap();
    let key: Hash256 = unsafe { slice::from_raw_parts(key32, 32) }.try_into().unwrap();
    let d = operand_digest_fp10(&vr, &sr, &key);
    copy_out(out32, &d);
    0
}

/// Derive seedB and noise_key_B = Subkey("noise-line", seedB) for dense Blackwell job.
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_seed_b(
    hb32: *const u8,
    key_b32: *const u8,
    k: u32,
    r: u16,
    n: u32,
    hash_id_b: u8,
    w: u32,
    out_seed_b32: *mut u8,
    out_noise_key_b32: *mut u8,
) -> c_int {
    if hb32.is_null() || key_b32.is_null() || out_seed_b32.is_null() || out_noise_key_b32.is_null() {
        return -1;
    }
    let hb = unsafe { slice::from_raw_parts(hb32, 32) };
    let kb = unsafe { slice::from_raw_parts(key_b32, 32) };
    let pb = encode_p_b(k, r, n, hash_id_b, w);
    let mut msg = Vec::with_capacity(32 + 32 + 19);
    msg.extend_from_slice(hb);
    msg.extend_from_slice(kb);
    msg.extend_from_slice(&pb);
    let seed_b = hash_labelled(&msg, LABEL_SEED_B, None);
    let noise_key_b = subkey(LABEL_NOISE_LINE, Some(&seed_b));
    copy_out(out_seed_b32, &seed_b);
    copy_out(out_noise_key_b32, &noise_key_b);
    0
}

/// Derive seedA, noise_key_A, and jackpot_key for dense job.
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_seed_a(
    ha32: *const u8,
    seed_b32: *const u8,
    key_a32: *const u8,
    m: u32,
    hash_id_a: u8,
    h: u32,
    out_seed_a32: *mut u8,
    out_noise_key_a32: *mut u8,
    out_jackpot_key32: *mut u8,
) -> c_int {
    if ha32.is_null()
        || seed_b32.is_null()
        || key_a32.is_null()
        || out_seed_a32.is_null()
        || out_noise_key_a32.is_null()
        || out_jackpot_key32.is_null()
    {
        return -1;
    }
    let ha = unsafe { slice::from_raw_parts(ha32, 32) };
    let sb = unsafe { slice::from_raw_parts(seed_b32, 32) };
    let ka = unsafe { slice::from_raw_parts(key_a32, 32) };
    let pa = encode_p_a(m, hash_id_a, h);
    let mut msg = Vec::with_capacity(32 + 32 + 32 + 9);
    msg.extend_from_slice(ha);
    msg.extend_from_slice(sb);
    msg.extend_from_slice(ka);
    msg.extend_from_slice(&pa);
    let seed_a = hash_labelled(&msg, LABEL_SEED_A, None);
    let noise_key_a = subkey(LABEL_NOISE_LINE, Some(&seed_a));
    let jp_key = subkey(LABEL_JACKPOT, Some(&seed_a));
    copy_out(out_seed_a32, &seed_a);
    copy_out(out_noise_key_a32, &noise_key_a);
    copy_out(out_jackpot_key32, &jp_key);
    0
}

/// Compute exact 256-bit little-endian winning threshold: min(U256::MAX, target * (h * w * k)).
/// `target32_le` is the 32-byte little-endian target (e.g. from gateway `target` integer or `nbits`).
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_compute_bound(
    target32_le: *const u8,
    h: u32,
    w: u32,
    k: u32,
    out_bound32_le: *mut u8,
) -> c_int {
    if target32_le.is_null() || out_bound32_le.is_null() {
        return -1;
    }
    let tbytes = unsafe { slice::from_raw_parts(target32_le, 32) };
    let target = U256::from_little_endian(tbytes);
    let adjustment = h.checked_mul(w).and_then(|x| x.checked_mul(k)).unwrap_or(u32::MAX);
    let bound = if adjustment == 0 {
        U256::zero()
    } else if target > U256::MAX / adjustment {
        U256::MAX
    } else {
        target * adjustment
    };
    let mut out = [0u8; 32];
    bound.to_little_endian(&mut out);
    copy_out(out_bound32_le, &out);
    0
}

/// Convert 32-byte little-endian U256 target to Bitcoin/Pearl compact nBits (inverse of nbits_to_difficulty).
#[unsafe(no_mangle)]
pub extern "C" fn pearl_target_to_nbits(target32_le: *const u8) -> u32 {
    if target32_le.is_null() {
        return 0;
    }
    let tbytes = unsafe { slice::from_raw_parts(target32_le, 32) };
    let target = U256::from_little_endian(tbytes);
    if target.is_zero() {
        return 0;
    }
    let bits = target.bits();
    let mut size = ((bits + 7) / 8) as u32;
    let mut compact: u32 = if size <= 3 {
        (target.low_u32()) << (8 * (3 - size))
    } else {
        (target >> (8 * (size - 3) as usize)).low_u32() & 0x00FF_FFFF
    };
    if (compact & 0x0080_0000) != 0 {
        compact >>= 8;
        size += 1;
    }
    compact | (size << 24)
}

/// Compute target32_le directly from compact `nbits`.
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_nbits_to_target(nbits: u32, out_target32_le: *mut u8) -> c_int {
    if out_target32_le.is_null() {
        return -1;
    }
    let target = nbits_to_difficulty(nbits);
    let mut out = [0u8; 32];
    target.to_little_endian(&mut out);
    copy_out(out_target32_le, &out);
    0
}

/// Compute canonical keyed-BLAKE3 Merkle root (with zero-padding to chunk_len).
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_merkle_root(
    data: *const u8,
    len: usize,
    key32: *const u8,
    chunk_len: usize,
    out_root32: *mut u8,
) -> c_int {
    if data.is_null() || key32.is_null() || out_root32.is_null() {
        return -1;
    }
    let Some(hash_id) = HashId::from_chunk_len(chunk_len) else {
        return -2;
    };
    let raw = unsafe { slice::from_raw_parts(data, len) };
    let key: Hash256 = unsafe { slice::from_raw_parts(key32, 32) }.try_into().unwrap();
    let padded = hash_id.pad(raw);
    let Ok(tree) = MerkleTree::with_chunk_len(&padded, key, hash_id.chunk_len()) else {
        return -3;
    };
    copy_out(out_root32, &tree.root());
    0
}

fn leaf_indices_for_rows(row_start: usize, row_count: usize, row_bytes: usize, chunk_len: usize) -> Vec<usize> {
    let byte_start = row_start * row_bytes;
    let byte_end = (row_start + row_count) * row_bytes;
    if byte_end <= byte_start {
        return vec![];
    }
    let first_leaf = byte_start / chunk_len;
    let last_leaf = (byte_end - 1) / chunk_len;
    (first_leaf..=last_leaf).collect()
}

fn build_plane_proof(
    data: &[u8],
    key: Hash256,
    hash_id: HashId,
    row_start: usize,
    row_count: usize,
    row_bytes: usize,
) -> Result<MatrixMerkleProof> {
    let chunk_len = hash_id.chunk_len();
    let padded = hash_id.pad(data);
    let tree = MerkleTree::with_chunk_len(&padded, key, chunk_len)?;
    let leaves = leaf_indices_for_rows(row_start, row_count, row_bytes, chunk_len);
    let proof = tree.get_multileaf_proof(&leaves);
    let row_indices: Vec<usize> = (row_start..row_start + row_count).collect();
    Ok(MatrixMerkleProof { proof, row_indices })
}

#[repr(C)]
pub struct PearlV4ProofRequest {
    pub proposed_header76: *const u8,
    pub ancestor_headers: *const u8, // num_ancestors * 108 bytes, parent first
    pub num_ancestors: u32,
    pub ancestor_index: u32, // 0 = immediate parent, 1 = grandparent, etc.
    pub nbits_override: u32, // 0 = use proposed_header.nbits

    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub r: u16,
    pub hash_id_a: u8,
    pub hash_id_b: u8,
    pub tile_rows: u32, // h
    pub tile_cols: u32, // w
    pub tile_row_idx: u32, // tile index (row_start = tile_row_idx * h)
    pub tile_col_idx: u32, // tile index (col_start = tile_col_idx * w)

    pub a_codes: *const i8,   // m * k
    pub a_scales: *const u16, // m * (k / 8)
    pub b_codes: *const i8,   // n * k
    pub b_scales: *const u16, // n * (k / 8)

    pub run_zk_prove_test: u8, // if non-zero, also run full Plonky2/Starky ZK prove+verify!
}

fn build_and_verify_inner(req: &PearlV4ProofRequest) -> Result<String> {
    ensure!(req.num_ancestors >= 1 && req.ancestor_index < req.num_ancestors, "invalid ancestor_index");
    let proposed_bytes = unsafe { slice::from_raw_parts(req.proposed_header76, 76) };
    let proposed = IncompleteBlockHeader::from_bytes(proposed_bytes).context("parse proposed header")?;

    let anc_all = unsafe { slice::from_raw_parts(req.ancestor_headers, req.num_ancestors as usize * 108) };
    let mut ancestors = Vec::with_capacity(req.num_ancestors as usize);
    for i in 0..req.num_ancestors as usize {
        ancestors.push(BlockHeader::from_bytes(&anc_all[i * 108..(i + 1) * 108]).context("parse ancestor header")?);
    }
    let anc_idx = req.ancestor_index as usize;
    let ancestor_header = ancestors[anc_idx];
    let ancestor_chain = ancestors[0..anc_idx].to_vec();

    let hash_id_a = HashId::try_from(req.hash_id_a)?;
    let hash_id_b = HashId::try_from(req.hash_id_b)?;
    let m = req.m as usize;
    let n = req.n as usize;
    let k = req.k as usize;
    let h = req.tile_rows as usize;
    let w = req.tile_cols as usize;
    let row_start = req.tile_row_idx as usize * h;
    let col_start = req.tile_col_idx as usize * w;

    let key_a = hash_labelled(proposed_bytes, LABEL_KEY_A, None);
    let key_b = hash_labelled(&ancestor_header.to_bytes(), LABEL_KEY_B, None);

    let a_codes = unsafe { slice::from_raw_parts(req.a_codes as *const u8, m * k) };
    let a_scales = unsafe { slice::from_raw_parts(req.a_scales as *const u8, m * (k / BLOCK_SIZE) * 2) };
    let b_codes = unsafe { slice::from_raw_parts(req.b_codes as *const u8, n * k) };
    let b_scales = unsafe { slice::from_raw_parts(req.b_scales as *const u8, n * (k / BLOCK_SIZE) * 2) };

    let val_a = build_plane_proof(a_codes, key_a, hash_id_a, row_start, h, k)?;
    let scl_a = build_plane_proof(a_scales, key_a, hash_id_a, row_start, h, (k / BLOCK_SIZE) * 2)?;
    let val_b = build_plane_proof(b_codes, key_b, hash_id_b, col_start, w, k)?;
    let scl_b = build_plane_proof(b_scales, key_b, hash_id_b, col_start, w, (k / BLOCK_SIZE) * 2)?;

    let job = JobParams {
        ancestor_header,
        common: CommonParams {
            k: req.k,
            r: req.r,
            quant: Quant::Fp8E4M3Prequant,
            device: Device::B200,
        },
        operands: Sides {
            a: OperandParams {
                num_rows: req.m,
                hash_id: hash_id_a,
                tile_size: req.tile_rows,
            },
            b: OperandParams {
                num_rows: req.n,
                hash_id: hash_id_b,
                tile_size: req.tile_cols,
            },
        },
        moe: None,
    };

    let plain = PlainProofV4 {
        job,
        ancestor_chain,
        values: Sides { a: val_a, b: val_b },
        scales: Sides { a: scl_a, b: scl_b },
        moe_witness: None,
    };

    let nbits_ov = if req.nbits_override != 0 {
        Some(req.nbits_override)
    } else {
        None
    };

    if let Err(e) = verify_plain_proof(&proposed, &plain, nbits_ov) {
        let diag = diagnose_jackpot_policy(&proposed, &plain).unwrap_or_else(|de| format!("diag err: {de:#}"));
        anyhow::bail!("verify_plain_proof failed: {e:#} | {diag}");
    }

    if req.run_zk_prove_test != 0 {
        let mut prover = Fp8Prover::setup(Device::B200).context("ZK prover setup")?;
        let (public_data, proof_bytes) = prover.prove(&proposed, &plain).context("ZK prove")?;
        let verifier = zk_pow::v4::api::zk::Fp8Verifier::generate(
            &plain.parse_proof(&proposed)?.1,
            &proposed,
            &mut plonky2::util::timing::TimingTree::default(),
        )
        .context("ZK verifier generate")?;
        if let Some(share_bits) = nbits_ov {
            verifier
                .verify_share(&proposed, &plain.ancestor_chain, &public_data, &proof_bytes, share_bits)
                .context("ZK verify_share")?;
        } else {
            verifier
                .verify_block(&proposed, &plain.ancestor_chain, &public_data, &proof_bytes)
                .context("ZK verify_block")?;
        }
    }

    let wire = plain.to_bytes().context("serialize PlainProofV4")?;
    Ok(base64::engine::general_purpose::STANDARD.encode(&wire))
}

/// Build canonical PlainProofV4, verify locally with zk-pow V4 (and optionally ZK prove+verify),
/// and return a heap-allocated base64 C string (caller frees with `pearl_v4_free_string`).
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_build_and_verify_proof(
    req: *const PearlV4ProofRequest,
    out_base64: *mut *mut c_char,
    out_err: *mut *mut c_char,
) -> c_int {
    if req.is_null() || out_base64.is_null() {
        set_error(out_err, "null pointer");
        return -1;
    }
    unsafe {
        *out_base64 = std::ptr::null_mut();
        if !out_err.is_null() {
            *out_err = std::ptr::null_mut();
        }
    }
    let req_ref = unsafe { &*req };
    match build_and_verify_inner(req_ref) {
        Ok(b64) => match CString::new(b64) {
            Ok(cs) => {
                unsafe {
                    *out_base64 = cs.into_raw();
                }
                0
            }
            Err(e) => {
                set_error(out_err, &format!("cstring error: {e}"));
                -2
            }
        },
        Err(e) => {
            set_error(out_err, &format!("{e:#}"));
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pearl_v4_free_string(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            let _ = CString::from_raw(s);
        }
    }
}

// ============================================================================
// Pearl V3 (cert_version == 3, INT7 + SeedDerivation::Salted) FFI Bridge
// ============================================================================

#[repr(C)]
pub struct PearlV3ProofRequest {
    pub header76: *const u8,
    pub cert_version: u32,    // 3 = Salted (V3), <=2 = Legacy
    pub nbits_override: u32,  // 0 = use header.nbits, else share_bits
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u16,
    pub a_i8: *const i8,          // m * k
    pub b_i8: *const i8,          // n * k (row-major B^T)
    pub row_indices: *const u32,  // n_rows strictly increasing
    pub n_rows: u32,
    pub col_indices: *const u32,  // n_cols strictly increasing
    pub n_cols: u32,
    pub run_zk_prove_test: u8,    // non-zero: also run full Plonky2 V2/V3 prove+verify
}

fn v3_parse_header(header76: &[u8]) -> Result<zk_pow::v2::api::proof::IncompleteBlockHeader> {
    ensure!(header76.len() == 76, "expected 76-byte incomplete header");
    let version = u32::from_le_bytes(header76[0..4].try_into().unwrap());
    let mut prev_block = [0u8; 32];
    for i in 0..32 {
        prev_block[i] = header76[4 + 31 - i];
    }
    let mut merkle_root = [0u8; 32];
    for i in 0..32 {
        merkle_root[i] = header76[36 + 31 - i];
    }
    let timestamp = u32::from_le_bytes(header76[68..72].try_into().unwrap());
    let nbits = u32::from_le_bytes(header76[72..76].try_into().unwrap());
    Ok(zk_pow::v2::api::proof::IncompleteBlockHeader {
        version,
        prev_block,
        merkle_root,
        timestamp,
        nbits,
    })
}

fn v3_seed_derivation(cert_version: u32) -> zk_pow::v2::api::seed::SeedDerivation {
    if cert_version >= 3 {
        zk_pow::v2::api::seed::SeedDerivation::Salted
    } else {
        zk_pow::v2::api::seed::SeedDerivation::Legacy
    }
}

/// Compute exact V3 job_key = blake3(header76 || MiningConfiguration(52)).
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v3_job_key(
    header76: *const u8,
    k: u32,
    rank: u16,
    row_offsets: *const u32,
    n_rows: u32,
    col_offsets: *const u32,
    n_cols: u32,
    out_job_key32: *mut u8,
) -> c_int {
    if header76.is_null() || row_offsets.is_null() || col_offsets.is_null() || out_job_key32.is_null() {
        return -1;
    }
    let hdr = unsafe { slice::from_raw_parts(header76, 76) };
    let r_off = unsafe { slice::from_raw_parts(row_offsets, n_rows as usize) };
    let c_off = unsafe { slice::from_raw_parts(col_offsets, n_cols as usize) };
    let Ok(rows_pattern) = zk_pow::v2::api::proof::PeriodicPattern::from_list(r_off) else {
        return -2;
    };
    let Ok(cols_pattern) = zk_pow::v2::api::proof::PeriodicPattern::from_list(c_off) else {
        return -3;
    };
    let cfg = zk_pow::v2::api::proof::MiningConfiguration {
        common_dim: k,
        rank,
        mma_type: zk_pow::v2::api::proof::MMAType::Int7xInt7ToInt32,
        rows_pattern,
        cols_pattern,
        moe: None,
    };
    let mut data = Vec::with_capacity(128);
    data.extend_from_slice(hdr);
    data.extend_from_slice(&cfg.to_bytes());
    let jk = blake3_digest(&data, None);
    copy_out(out_job_key32, &jk);
    0
}

/// Derive V3 b_noise_seed (and optionally a_noise_seed if raw_hash_a32 != null).
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v3_derive_seeds(
    job_key32: *const u8,
    raw_hash_a32: *const u8,
    raw_hash_b32: *const u8,
    m: u32,
    n: u32,
    cert_version: u32,
    out_b_seed32: *mut u8,
    out_a_seed32: *mut u8,
) -> c_int {
    if job_key32.is_null() || raw_hash_b32.is_null() || out_b_seed32.is_null() {
        return -1;
    }
    let jk: Hash256 = unsafe { slice::from_raw_parts(job_key32, 32) }.try_into().unwrap();
    let rb: Hash256 = unsafe { slice::from_raw_parts(raw_hash_b32, 32) }.try_into().unwrap();
    let ra: Hash256 = if !raw_hash_a32.is_null() {
        unsafe { slice::from_raw_parts(raw_hash_a32, 32) }.try_into().unwrap()
    } else {
        [0u8; 32]
    };
    let sd = v3_seed_derivation(cert_version);
    let (hash_a, hash_b) = sd.bind_roots(&ra, &rb, m, n);

    let mut buf_b = [0u8; 64];
    buf_b[..32].copy_from_slice(&jk);
    buf_b[32..64].copy_from_slice(&hash_b);
    let b_seed = blake3_digest(&buf_b, None);
    copy_out(out_b_seed32, &b_seed);

    if !raw_hash_a32.is_null() && !out_a_seed32.is_null() {
        let mut buf_a = [0u8; 64];
        buf_a[..32].copy_from_slice(&b_seed);
        buf_a[32..64].copy_from_slice(&hash_a);
        let a_seed = blake3_digest(&buf_a, None);
        copy_out(out_a_seed32, &a_seed);
    }
    0
}

/// Compute V3 penalized jackpot threshold: min(U256::MAX, target * (h * w * (k / rank) * 128)).
#[unsafe(no_mangle)]
pub extern "C" fn pearl_v3_compute_bound(
    target32_le: *const u8,
    h: u32,
    w: u32,
    k: u32,
    rank: u16,
    out_bound32_le: *mut u8,
) -> c_int {
    if target32_le.is_null() || out_bound32_le.is_null() || rank < 128 {
        return -1;
    }
    let tbytes = unsafe { slice::from_raw_parts(target32_le, 32) };
    let target = U256::from_little_endian(tbytes);
    let adj = (h as usize)
        .saturating_mul(w as usize)
        .saturating_mul((k as usize) / (rank as usize))
        .saturating_mul(zk_pow::v2::api::sanity_checks::PENALTY_BASE_RANK);
    let bound = if adj == 0 {
        U256::zero()
    } else if target > U256::MAX / adj {
        U256::MAX
    } else {
        target * adj
    };
    let mut out = [0u8; 32];
    bound.to_little_endian(&mut out);
    copy_out(out_bound32_le, &out);
    0
}

fn build_v3_matrix_proof(data: &[u8], key: Hash256, indices: &[usize], k: usize) -> MatrixMerkleProof {
    let padded = pearl_blake3::pad_to_chunk_boundary(data);
    let tree = MerkleTree::new(&padded, key);
    let chunk_len = pearl_blake3::BLAKE3_CHUNK_LEN;
    let mut leaf_set = std::collections::BTreeSet::new();
    for &row in indices {
        let b0 = row * k;
        let b1 = (row + 1) * k;
        for leaf in (b0 / chunk_len)..=((b1 - 1) / chunk_len) {
            leaf_set.insert(leaf);
        }
    }
    let leaves: Vec<usize> = leaf_set.into_iter().collect();
    let proof = tree.get_multileaf_proof(&leaves);
    MatrixMerkleProof {
        proof,
        row_indices: indices.to_vec(),
    }
}

fn build_and_verify_v3_inner(req: &PearlV3ProofRequest) -> Result<String> {
    let hdr_bytes = unsafe { slice::from_raw_parts(req.header76, 76) };
    let header = v3_parse_header(hdr_bytes)?;
    let sd = v3_seed_derivation(req.cert_version);
    let m = req.m as usize;
    let n = req.n as usize;
    let k = req.k as usize;
    let rank = req.rank as usize;

    let r_idx_u32 = unsafe { slice::from_raw_parts(req.row_indices, req.n_rows as usize) };
    let c_idx_u32 = unsafe { slice::from_raw_parts(req.col_indices, req.n_cols as usize) };
    let r_idx: Vec<usize> = r_idx_u32.iter().map(|&x| x as usize).collect();
    let c_idx: Vec<usize> = c_idx_u32.iter().map(|&x| x as usize).collect();

    let (rows_pattern, _t_rows) = zk_pow::v2::api::plain_proof::list_to_pattern(r_idx_u32)?;
    let (cols_pattern, _t_cols) = zk_pow::v2::api::plain_proof::list_to_pattern(c_idx_u32)?;
    let cfg = zk_pow::v2::api::proof::MiningConfiguration {
        common_dim: req.k,
        rank: req.rank,
        mma_type: zk_pow::v2::api::proof::MMAType::Int7xInt7ToInt32,
        rows_pattern,
        cols_pattern,
        moe: None,
    };
    let mut jk_data = Vec::with_capacity(128);
    jk_data.extend_from_slice(hdr_bytes);
    jk_data.extend_from_slice(&cfg.to_bytes());
    let job_key = blake3_digest(&jk_data, None);

    let a_bytes = unsafe { slice::from_raw_parts(req.a_i8 as *const u8, m * k) };
    let b_bytes = unsafe { slice::from_raw_parts(req.b_i8 as *const u8, n * k) };

    let a_proof = build_v3_matrix_proof(a_bytes, job_key, &r_idx, k);
    let bt_proof = build_v3_matrix_proof(b_bytes, job_key, &c_idx, k);

    let plain = zk_pow::v2::ffi::plain_proof::PlainProof {
        m,
        n,
        k,
        noise_rank: rank,
        a: a_proof,
        bt: bt_proof,
        moe: None,
    };

    let nbits_ov = if req.nbits_override != 0 {
        Some(req.nbits_override)
    } else {
        None
    };

    if let Err(e) = zk_pow::v2::api::verify::verify_plain_proof(&header, &plain, nbits_ov, sd) {
        let (priv_p, pub_p) = zk_pow::v2::api::plain_proof::parse_plain_proof(header, &plain, sd)?;
        let compiled = zk_pow::v2::api::proof_utils::CompiledPublicParams::from(&pub_p);
        let noise = zk_pow::v2::circuit::pearl_noise::compute_noise(&compiled);
        let mut jt = vec![vec![0i32; c_idx.len()]; r_idx.len()];
        let mut jp = [0u32; 16];
        for ll in (rank..=k).step_by(rank) {
            for u in 0..r_idx.len() {
                for v in 0..c_idx.len() {
                    for l in (ll - rank)..ll {
                        jt[u][v] += (priv_p.s_a[u][l] as i32 + noise.a[u][l] as i32)
                            * (priv_p.s_b[v][l] as i32 + noise.b[v][l] as i32);
                    }
                }
            }
            let xored = jt.iter().flatten().fold(0u32, |a, &x| a ^ x as u32);
            let tid = (ll / rank - 1) % 16;
            jp[tid] = jp[tid].rotate_left(13) ^ xored;
        }
        let jh = zk_pow::v2::api::proof_utils::compute_jackpot_hash(&jp, compiled.commitment_hash.1);
        let bnd = zk_pow::v2::api::sanity_checks::extract_difficulty_bound(
            nbits_ov.unwrap_or(header.nbits),
            &pub_p.mining_config,
        );
        let mut jh_rev = jh;
        jh_rev.reverse();
        let mut bnd_b = [0u8; 32];
        bnd.to_big_endian(&mut bnd_b);
        anyhow::bail!(
            "v2/v3 verify_plain_proof failed: {e:#} | nbits_ov={nbits_ov:?} rust_jh={} rust_bnd={} r0={} c0={}",
            jh_rev.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            bnd_b.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            r_idx[0],
            c_idx[0]
        );
    }

    if req.run_zk_prove_test != 0 {
        let mut cache = zk_pow::v2::circuit::circuit_utils::CircuitCache::default();
        let res = zk_pow::v2::api::prove::zk_prove_plain_proof(header, &plain, &mut cache, true, sd)
            .context("v2/v3 zk_prove_plain_proof failed")?;
        let (pub_p, zk_proof) = zk_pow::v2::api::proof::ZKProof::deserialize(
            header,
            sd,
            &res.public_data,
            &res.proof_data,
        )?;
        zk_pow::v2::api::verify::verify_block(&pub_p, &zk_proof, &mut cache)
            .context("v2/v3 verify_block failed")?;
    }

    let bytes = bincode::serialize(&plain).context("bincode serialize PlainProof")?;
    Ok(base64::engine::general_purpose::STANDARD.encode(&bytes))
}

#[unsafe(no_mangle)]
pub extern "C" fn pearl_v3_build_and_verify_proof(
    req: *const PearlV3ProofRequest,
    out_base64: *mut *mut c_char,
    out_err: *mut *mut c_char,
) -> c_int {
    if req.is_null() || out_base64.is_null() {
        set_error(out_err, "null pointer");
        return -1;
    }
    unsafe {
        *out_base64 = std::ptr::null_mut();
        if !out_err.is_null() {
            *out_err = std::ptr::null_mut();
        }
    }
    let req_ref = unsafe { &*req };
    match build_and_verify_v3_inner(req_ref) {
        Ok(b64) => match CString::new(b64) {
            Ok(cs) => {
                unsafe {
                    *out_base64 = cs.into_raw();
                }
                0
            }
            Err(e) => {
                set_error(out_err, &format!("cstring error: {e}"));
                -2
            }
        },
        Err(e) => {
            set_error(out_err, &format!("{e:#}"));
            -3
        }
    }
}
