// SPDX-License-Identifier: GPL-3.0-or-later
//! Mini-NNUE (`768 -> 64 -> 1` v2 and HalfKA-Lite `4 x 768 -> 256 -> 1` v3) evaluation network,
//! lazy dual-perspective incremental accumulator (`push/pop`), zero-loss `v2 -> v3` warm-start
//! migrator, portable versioned `.bin` serialization (`CHEVO01\0` & `CHEVO03\0`), sparse TD-Leaf
//! backprop with Search-Eval consistency, and learned piece-value estimator.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::OnceLock;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use shakmaty::fen::Fen;
use shakmaty::{
    Bitboard, CastlingMode, Chess, Color, EnPassantMode, File as ChessFile, FromSetup, Move,
    Position, Role, Square,
};

use crate::eval::material_and_dominant_eval_cp;
use crate::see::{SEE_BISHOP, SEE_KNIGHT, SEE_PAWN, SEE_QUEEN, SEE_ROOK};
use crate::style::EngineStyle;

/// Number of input features per king bucket: 12 piece types (6 own + 6 opponent) × 64 squares.
pub const INPUT_SIZE: usize = 768;

/// Legacy v2 default hidden layer width (`768 -> 64 -> 1`).
pub const DEFAULT_HIDDEN_SIZE: usize = 64;

/// HalfKA-Lite v3 number of symmetric king quadrants (`4 King Buckets`).
pub const V3_KING_BUCKETS: usize = 4;

/// HalfKA-Lite v3 hidden layer width (`4 x 768 -> 256 -> 1`).
pub const V3_HIDDEN_SIZE: usize = 256;

/// 8-byte magic header for the legacy v2 portable `.bin` format (`1 x 768 -> H -> 1`).
pub const MAGIC_HEADER: &[u8; 8] = b"CHEVO01\0";

/// 8-byte magic header for the v3 HalfKA-Lite portable `.bin` format (`K x 768 -> H -> 1`).
pub const MAGIC_HEADER_V3: &[u8; 8] = b"CHEVO03\0";

/// Multiplier converting raw network output to centipawns.
pub const EVAL_SCALE_CP: f32 = 400.0;

/// Maximum smooth positional/tactical residual magnitude (in centipawns) contributed by the NNUE
/// via `NNUE_RESIDUAL_MAX_CP * raw_nnue.tanh()` on top of the classical material base,
/// preventing material distortion while preserving smooth gradients everywhere.
pub const NNUE_RESIDUAL_MAX_CP: f32 = 220.0;

/// Default, minimum, and maximum UCI `NnueClamp` range (centipawns).
pub const DEFAULT_NNUE_CLAMP_CP: i32 = 220;
pub const MIN_NNUE_CLAMP_CP: i32 = 100;
pub const MAX_NNUE_CLAMP_CP: i32 = 1000;

/// Maximum number of pieces on a standard chess board.
const MAX_ACTIVE_FEATURES: usize = 32;

/// Stack buffer limit for zero-allocation evaluation and incremental accumulator (`H <= 256`).
pub const MAX_STACK_HIDDEN: usize = 256;

/// Maximum plies held in the incremental accumulator stack (`>= MAX_PLY`).
const ACC_STACK_CAPACITY: usize = 104;

/// Maximum lazy delta walk length before preferring a fresh accumulator rebuild.
const MAX_LAZY_WALK_STEPS: usize = 10;

/// Fast inline range-reduced Padé `[5/6]` approximation of `tanh(x)` (`tanh(2u) = 2t/(1+t^2)`)
/// with `< 1.1e-4` max error across all `f32` (`< 0.03 cp` across `±220 cp`) and zero `libm` calls.
#[inline(always)]
pub fn fast_tanh(x: f32) -> f32 {
    if x >= 4.9 {
        return 1.0;
    }
    if x <= -4.9 {
        return -1.0;
    }
    let u = 0.5 * x;
    let u2 = u * u;
    let num = u * (135_135.0 + u2 * (17_325.0 + u2 * 378.0));
    let den = 135_135.0 + u2 * (62_370.0 + u2 * (3_150.0 + u2 * 28.0));
    let t = num / den;
    ((2.0 * t) / (1.0 + t * t)).clamp(-1.0, 1.0)
}

/// Fast inline round-to-nearest `f32 -> i32` avoiding baseline x86-64 `roundf()` library calls.
#[inline(always)]
fn fast_round_i32(x: f32) -> i32 {
    (if x >= 0.0 { x + 0.5 } else { x - 0.5 }) as i32
}

#[inline(always)]
fn default_king_buckets() -> usize {
    1
}

/// Errors that can occur during `.bin` or checkpoint serialization/deserialization or migration.
#[derive(Debug)]
pub enum ModelError {
    Io(io::Error),
    InvalidMagic([u8; 8]),
    InvalidKingBuckets(u32),
    InvalidHiddenSize(u32),
    InvalidWeightCount { expected: usize, actual: usize },
    UnsupportedMigration(String),
    Bincode(bincode::Error),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "I/O error: {e}"),
            ModelError::InvalidMagic(m) => write!(f, "invalid magic header: {m:?}"),
            ModelError::InvalidKingBuckets(k) => write!(f, "invalid king_buckets: {k}"),
            ModelError::InvalidHiddenSize(h) => write!(f, "invalid hidden_size: {h}"),
            ModelError::InvalidWeightCount { expected, actual } => {
                write!(f, "invalid weight count: expected {expected}, got {actual}")
            }
            ModelError::UnsupportedMigration(msg) => write!(f, "unsupported migration: {msg}"),
            ModelError::Bincode(e) => write!(f, "checkpoint bincode error: {e}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<io::Error> for ModelError {
    fn from(value: io::Error) -> Self {
        ModelError::Io(value)
    }
}

impl From<bincode::Error> for ModelError {
    fn from(value: bincode::Error) -> Self {
        ModelError::Bincode(value)
    }
}

/// Discovered relative piece values estimated from the trained Mini-NNUE weights,
/// normalized so that `pawn == 1.0` (when the raw pawn weight is non-zero).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PieceValueEstimate {
    pub pawn: f32,
    pub knight: f32,
    pub bishop: f32,
    pub rook: f32,
    pub queen: f32,
    /// Unnormalized average pawn contribution in raw network output units.
    pub raw_pawn: f32,
}

/// Compact, sparse-input `K x 768 -> H -> 1` Mini-NNUE network using SCReLU activation.
///
/// - Legacy `v2`: `king_buckets = 1`, `hidden_size = 64` (`CHEVO01\0`).
/// - HalfKA-Lite `v3`: `king_buckets = 4`, `hidden_size = 256` (`CHEVO03\0`).
///
/// Weights `w1` are stored in row-major `[king_buckets][INPUT_SIZE][hidden_size]` layout so every
/// `(bucket, feature)` accesses a contiguous `hidden_size`-element slice in L1 cache.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiniNnue {
    #[serde(default = "default_king_buckets")]
    pub king_buckets: usize,
    pub hidden_size: usize,
    pub total_games_trained: u64,
    pub default_aggression: f32,
    pub default_contempt: f32,
    /// Input-to-hidden weights, length `king_buckets * INPUT_SIZE * hidden_size`.
    pub w1: Vec<f32>,
    /// Hidden biases, length `hidden_size`.
    pub b1: Vec<f32>,
    /// Hidden-to-output weights, length `hidden_size`.
    pub w2: Vec<f32>,
    /// Output scalar bias.
    pub b2: f32,
}

#[inline(always)]
fn screlu(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}

#[inline(always)]
fn screlu_deriv(x: f32) -> f32 {
    if x > 0.0 && x < 1.0 {
        2.0 * x
    } else {
        0.0
    }
}

#[inline(always)]
fn role_to_feature_idx(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

/// Maps a king square from perspective `pov` into one of `num_buckets` symmetric quadrants:
/// - `0`: Queenside (`a-d`), own half (relative ranks `1-4`)
/// - `1`: Kingside (`e-h`), own half (relative ranks `1-4`)
/// - `2`: Queenside (`a-d`), enemy half (relative ranks `5-8`)
/// - `3`: Kingside (`e-h`), enemy half (relative ranks `5-8`)
///
/// For legacy `v2` models (`num_buckets <= 1`), always returns `0`.
#[inline(always)]
pub fn king_bucket(king_sq: Square, pov: Color, num_buckets: usize) -> usize {
    if num_buckets <= 1 {
        return 0;
    }
    let mapped = if pov == Color::Black {
        king_sq.flip_vertical()
    } else {
        king_sq
    };
    let file_side = usize::from(usize::from(mapped.file()) >= 4);
    let rank_half = usize::from(usize::from(mapped.rank()) >= 4);
    let bucket = (rank_half << 1) | file_side;
    bucket % num_buckets
}

/// Returns the active king bucket (`0..num_buckets`) for perspective `pov` on `pos`.
#[inline(always)]
pub fn king_bucket_for_pov(pos: &Chess, pov: Color, num_buckets: usize) -> usize {
    if num_buckets <= 1 {
        return 0;
    }
    pos.board()
        .king_of(pov)
        .map(|sq| king_bucket(sq, pov, num_buckets))
        .unwrap_or(1 % num_buckets)
}

/// Computes the canonical `0..768` piece-square feature index from perspective `pov`.
#[inline(always)]
pub fn feature_index(pov: Color, piece_color: Color, role: Role, sq: Square) -> usize {
    let color_offset = if piece_color == pov { 0usize } else { 6usize };
    let r_idx = role_to_feature_idx(role);
    let mapped_sq = if pov == Color::Black {
        sq.flip_vertical()
    } else {
        sq
    };
    (color_offset + r_idx) * 64 + usize::from(mapped_sq)
}

/// Computes classical material difference in centipawns from the Side-to-Move's perspective
/// using standard piece values (`P=100, N=320, B=330, R=500, Q=900`). Zero heap allocations.
#[inline]
pub fn classical_material_cp(pos: &Chess) -> i32 {
    let board = pos.board();
    let stm = pos.turn();
    let own_bb = board.by_color(stm);
    let opp_bb = board.by_color(!stm);

    let pawns =
        (own_bb & board.pawns()).count() as i32 - (opp_bb & board.pawns()).count() as i32;
    let knights =
        (own_bb & board.knights()).count() as i32 - (opp_bb & board.knights()).count() as i32;
    let bishops =
        (own_bb & board.bishops()).count() as i32 - (opp_bb & board.bishops()).count() as i32;
    let rooks =
        (own_bb & board.rooks()).count() as i32 - (opp_bb & board.rooks()).count() as i32;
    let queens =
        (own_bb & board.queens()).count() as i32 - (opp_bb & board.queens()).count() as i32;

    pawns * SEE_PAWN
        + knights * SEE_KNIGHT
        + bishops * SEE_BISHOP
        + rooks * SEE_ROOK
        + queens * SEE_QUEEN
}

/// Extracts active feature indices (`0..768`) from a specific perspective `pov`
/// into a stack buffer with zero heap allocations.
#[inline]
pub fn extract_active_features_for_pov(
    pos: &Chess,
    pov: Color,
    out: &mut [usize; MAX_ACTIVE_FEATURES],
) -> usize {
    let flip = pov == Color::Black;
    let board = pos.board();
    let mut count = 0usize;

    let sides = [(0usize, pov), (6usize, !pov)];
    let roles = [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
        Role::King,
    ];

    for (color_offset, color) in sides {
        let side_bb = board.by_color(color);
        for (r_idx, role) in roles.iter().copied().enumerate() {
            let bb = side_bb & board.by_role(role);
            let base = (color_offset + r_idx) * 64;
            for sq in bb {
                let mapped_sq = if flip { sq.flip_vertical() } else { sq };
                if count < MAX_ACTIVE_FEATURES {
                    out[count] = base + usize::from(mapped_sq);
                    count += 1;
                }
            }
        }
    }

    count
}

/// Extracts active feature indices (`0..768`) from the Side-to-Move (STM) perspective
/// into a stack buffer with zero heap allocations.
#[inline]
pub fn extract_active_features(pos: &Chess, out: &mut [usize; MAX_ACTIVE_FEATURES]) -> usize {
    extract_active_features_for_pov(pos, pos.turn(), out)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn screlu_dot_256_avx2(acc: &[f32; V3_HIDDEN_SIZE], w2: &[f32; V3_HIDDEN_SIZE], b2: f32) -> f32 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();

    let ap = acc.as_ptr();
    let wp = w2.as_ptr();
    let mut j = 0usize;
    while j < V3_HIDDEN_SIZE {
        let x0 = _mm256_loadu_ps(ap.add(j));
        let c0 = _mm256_min_ps(_mm256_max_ps(x0, zero), one);
        sum0 = _mm256_fmadd_ps(_mm256_mul_ps(c0, c0), _mm256_loadu_ps(wp.add(j)), sum0);

        let x1 = _mm256_loadu_ps(ap.add(j + 8));
        let c1 = _mm256_min_ps(_mm256_max_ps(x1, zero), one);
        sum1 = _mm256_fmadd_ps(_mm256_mul_ps(c1, c1), _mm256_loadu_ps(wp.add(j + 8)), sum1);

        let x2 = _mm256_loadu_ps(ap.add(j + 16));
        let c2 = _mm256_min_ps(_mm256_max_ps(x2, zero), one);
        sum2 = _mm256_fmadd_ps(_mm256_mul_ps(c2, c2), _mm256_loadu_ps(wp.add(j + 16)), sum2);

        let x3 = _mm256_loadu_ps(ap.add(j + 24));
        let c3 = _mm256_min_ps(_mm256_max_ps(x3, zero), one);
        sum3 = _mm256_fmadd_ps(_mm256_mul_ps(c3, c3), _mm256_loadu_ps(wp.add(j + 24)), sum3);

        j += 32;
    }

    let s01 = _mm256_add_ps(sum0, sum1);
    let s23 = _mm256_add_ps(sum2, sum3);
    let s = _mm256_add_ps(s01, s23);
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let total = _mm_add_ss(sums, shuf2);
    b2 + _mm_cvtss_f32(total)
}

/// Bit-exact scalar equivalent of x86 `VPMULHRSW` (`_mm256_mulhrs_epi16`).
#[inline(always)]
fn mulhrs_i16_scalar(a: i16, b: i16) -> i16 {
    (((((a as i32) * (b as i32)) >> 14) + 1) >> 1) as i16
}

/// Scalar `i16` SCReLU dot product (bit-identical to AVX2 `vpmulhrsw` + `vpmaddwd`).
#[inline(always)]
fn screlu_dot_i16_scalar(
    acc: &[i16],
    w2_q: &[i16],
    h: usize,
    qa: i16,
    shift: i32,
) -> i32 {
    let mut sum = 0i32;
    let sh = shift as u32;
    for j in 0..h {
        let v = acc[j].clamp(0, qa);
        let vs = v << sh;
        let vsq = mulhrs_i16_scalar(vs, vs);
        sum += (vsq as i32) * (w2_q[j] as i32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let s128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(s128, 0b_01_00_11_10);
    let s64 = _mm_add_epi32(s128, shuf);
    let shuf2 = _mm_shuffle_epi32(s64, 0b_00_00_00_01);
    let s32 = _mm_add_epi32(s64, shuf2);
    _mm_cvtsi128_si32(s32)
}

/// AVX2 `i16` SCReLU dot product for `H = 256` (`16` neurons/YMM, 4-way unrolled).
///
/// Computes `sum_j mulhrs(clamp(acc[j], 0, qa) << shift)^2 * w2_q[j]` into `i32`,
/// guaranteed overflow-free and bit-identical to [`screlu_dot_i16_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_256_i16_avx2(
    acc: &[i16; MAX_STACK_HIDDEN],
    w2_q: &[i16; MAX_STACK_HIDDEN],
    qa: i16,
    shift: i32,
) -> i32 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let v_qa = _mm256_set1_epi16(qa);
    let v_sh = _mm_cvtsi32_si128(shift);
    let mut sum0 = _mm256_setzero_si256();
    let mut sum1 = _mm256_setzero_si256();
    let mut sum2 = _mm256_setzero_si256();
    let mut sum3 = _mm256_setzero_si256();

    let ap = acc.as_ptr();
    let wp = w2_q.as_ptr();
    let mut j = 0usize;
    while j < V3_HIDDEN_SIZE {
        let a0 = _mm256_loadu_si256(ap.add(j) as *const __m256i);
        let c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), v_qa);
        let s0 = _mm256_sll_epi16(c0, v_sh);
        let q0 = _mm256_mulhrs_epi16(s0, s0);
        let w0 = _mm256_loadu_si256(wp.add(j) as *const __m256i);
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(q0, w0));

        let a1 = _mm256_loadu_si256(ap.add(j + 16) as *const __m256i);
        let c1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), v_qa);
        let s1 = _mm256_sll_epi16(c1, v_sh);
        let q1 = _mm256_mulhrs_epi16(s1, s1);
        let w1 = _mm256_loadu_si256(wp.add(j + 16) as *const __m256i);
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(q1, w1));

        let a2 = _mm256_loadu_si256(ap.add(j + 32) as *const __m256i);
        let c2 = _mm256_min_epi16(_mm256_max_epi16(a2, zero), v_qa);
        let s2 = _mm256_sll_epi16(c2, v_sh);
        let q2 = _mm256_mulhrs_epi16(s2, s2);
        let w2 = _mm256_loadu_si256(wp.add(j + 32) as *const __m256i);
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(q2, w2));

        let a3 = _mm256_loadu_si256(ap.add(j + 48) as *const __m256i);
        let c3 = _mm256_min_epi16(_mm256_max_epi16(a3, zero), v_qa);
        let s3 = _mm256_sll_epi16(c3, v_sh);
        let q3 = _mm256_mulhrs_epi16(s3, s3);
        let w3 = _mm256_loadu_si256(wp.add(j + 48) as *const __m256i);
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(q3, w3));

        j += 64;
    }

    let total = _mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3));
    hsum_epi32_avx2(total)
}

/// AVX2 `i16` SCReLU dot product for `H = 64` (4 fully unrolled YMM blocks, zero loop overhead).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_64_i16_avx2(
    acc: &[i16; MAX_STACK_HIDDEN],
    w2_q: &[i16; MAX_STACK_HIDDEN],
    qa: i16,
    shift: i32,
) -> i32 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let v_qa = _mm256_set1_epi16(qa);
    let v_sh = _mm_cvtsi32_si128(shift);

    let ap = acc.as_ptr();
    let wp = w2_q.as_ptr();

    let a0 = _mm256_loadu_si256(ap as *const __m256i);
    let s0 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(a0, zero), v_qa), v_sh);
    let p0 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s0, s0), _mm256_loadu_si256(wp as *const __m256i));

    let a1 = _mm256_loadu_si256(ap.add(16) as *const __m256i);
    let s1 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(a1, zero), v_qa), v_sh);
    let p1 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s1, s1), _mm256_loadu_si256(wp.add(16) as *const __m256i));

    let a2 = _mm256_loadu_si256(ap.add(32) as *const __m256i);
    let s2 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(a2, zero), v_qa), v_sh);
    let p2 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s2, s2), _mm256_loadu_si256(wp.add(32) as *const __m256i));

    let a3 = _mm256_loadu_si256(ap.add(48) as *const __m256i);
    let s3 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(a3, zero), v_qa), v_sh);
    let p3 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s3, s3), _mm256_loadu_si256(wp.add(48) as *const __m256i));

    let total = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
    hsum_epi32_avx2(total)
}

/// Fused single-pass `i16` AVX2 accumulator delta for `H = 256` (`16` YMM vectors).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_delta_256_i16_avx2(
    src: &[i16; MAX_STACK_HIDDEN],
    dst: &mut [i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    subs: &[u16; 2],
    sub_len: usize,
    adds: &[u16; 2],
    add_len: usize,
) {
    use std::arch::x86_64::*;

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w1_q.as_ptr().add(bucket_offset);

    match (sub_len, add_len) {
        (1, 1) => {
            let s0 = wp.add((subs[0] as usize) * V3_HIDDEN_SIZE);
            let a0 = wp.add((adds[0] as usize) * V3_HIDDEN_SIZE);
            let mut j = 0usize;
            while j < V3_HIDDEN_SIZE {
                let v0 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(sp.add(j) as *const __m256i),
                        _mm256_loadu_si256(s0.add(j) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j) as *mut __m256i, v0);

                let v1 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(sp.add(j + 16) as *const __m256i),
                        _mm256_loadu_si256(s0.add(j + 16) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j + 16) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j + 16) as *mut __m256i, v1);

                let v2 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(sp.add(j + 32) as *const __m256i),
                        _mm256_loadu_si256(s0.add(j + 32) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j + 32) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j + 32) as *mut __m256i, v2);

                let v3 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(sp.add(j + 48) as *const __m256i),
                        _mm256_loadu_si256(s0.add(j + 48) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j + 48) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j + 48) as *mut __m256i, v3);

                j += 64;
            }
        }
        (2, 1) => {
            let s0 = wp.add((subs[0] as usize) * V3_HIDDEN_SIZE);
            let s1 = wp.add((subs[1] as usize) * V3_HIDDEN_SIZE);
            let a0 = wp.add((adds[0] as usize) * V3_HIDDEN_SIZE);
            let mut j = 0usize;
            while j < V3_HIDDEN_SIZE {
                let v0 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(sp.add(j) as *const __m256i),
                            _mm256_loadu_si256(s0.add(j) as *const __m256i),
                        ),
                        _mm256_loadu_si256(s1.add(j) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j) as *mut __m256i, v0);

                let v1 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(sp.add(j + 16) as *const __m256i),
                            _mm256_loadu_si256(s0.add(j + 16) as *const __m256i),
                        ),
                        _mm256_loadu_si256(s1.add(j + 16) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j + 16) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j + 16) as *mut __m256i, v1);

                j += 32;
            }
        }
        (2, 2) => {
            let s0 = wp.add((subs[0] as usize) * V3_HIDDEN_SIZE);
            let s1 = wp.add((subs[1] as usize) * V3_HIDDEN_SIZE);
            let a0 = wp.add((adds[0] as usize) * V3_HIDDEN_SIZE);
            let a1 = wp.add((adds[1] as usize) * V3_HIDDEN_SIZE);
            let mut j = 0usize;
            while j < V3_HIDDEN_SIZE {
                let v = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_sub_epi16(
                                _mm256_loadu_si256(sp.add(j) as *const __m256i),
                                _mm256_loadu_si256(s0.add(j) as *const __m256i),
                            ),
                            _mm256_loadu_si256(s1.add(j) as *const __m256i),
                        ),
                        _mm256_loadu_si256(a0.add(j) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a1.add(j) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j) as *mut __m256i, v);
                j += 16;
            }
        }
        _ => {
            dst.copy_from_slice(src);
            for &f in &subs[..sub_len] {
                let r = wp.add((f as usize) * V3_HIDDEN_SIZE);
                let mut j = 0usize;
                while j < V3_HIDDEN_SIZE {
                    let v = _mm256_sub_epi16(
                        _mm256_loadu_si256(dp.add(j) as *const __m256i),
                        _mm256_loadu_si256(r.add(j) as *const __m256i),
                    );
                    _mm256_storeu_si256(dp.add(j) as *mut __m256i, v);
                    j += 16;
                }
            }
            for &f in &adds[..add_len] {
                let r = wp.add((f as usize) * V3_HIDDEN_SIZE);
                let mut j = 0usize;
                while j < V3_HIDDEN_SIZE {
                    let v = _mm256_add_epi16(
                        _mm256_loadu_si256(dp.add(j) as *const __m256i),
                        _mm256_loadu_si256(r.add(j) as *const __m256i),
                    );
                    _mm256_storeu_si256(dp.add(j) as *mut __m256i, v);
                    j += 16;
                }
            }
        }
    }
}

/// Fused single-pass `i16` AVX2 accumulator delta for `H = 64` (4 unrolled YMM registers, zero loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_delta_64_i16_avx2(
    src: &[i16; MAX_STACK_HIDDEN],
    dst: &mut [i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    subs: &[u16; 2],
    sub_len: usize,
    adds: &[u16; 2],
    add_len: usize,
) {
    use std::arch::x86_64::*;

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w1_q.as_ptr().add(bucket_offset);

    let mut r0 = _mm256_loadu_si256(sp as *const __m256i);
    let mut r1 = _mm256_loadu_si256(sp.add(16) as *const __m256i);
    let mut r2 = _mm256_loadu_si256(sp.add(32) as *const __m256i);
    let mut r3 = _mm256_loadu_si256(sp.add(48) as *const __m256i);

    for &f in &subs[..sub_len] {
        let p = wp.add((f as usize) * DEFAULT_HIDDEN_SIZE);
        r0 = _mm256_sub_epi16(r0, _mm256_loadu_si256(p as *const __m256i));
        r1 = _mm256_sub_epi16(r1, _mm256_loadu_si256(p.add(16) as *const __m256i));
        r2 = _mm256_sub_epi16(r2, _mm256_loadu_si256(p.add(32) as *const __m256i));
        r3 = _mm256_sub_epi16(r3, _mm256_loadu_si256(p.add(48) as *const __m256i));
    }
    for &f in &adds[..add_len] {
        let p = wp.add((f as usize) * DEFAULT_HIDDEN_SIZE);
        r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(p as *const __m256i));
        r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(p.add(16) as *const __m256i));
        r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(p.add(32) as *const __m256i));
        r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(p.add(48) as *const __m256i));
    }

    _mm256_storeu_si256(dp as *mut __m256i, r0);
    _mm256_storeu_si256(dp.add(16) as *mut __m256i, r1);
    _mm256_storeu_si256(dp.add(32) as *mut __m256i, r2);
    _mm256_storeu_si256(dp.add(48) as *mut __m256i, r3);
}

/// Single-pass fused `i16` AVX2 delta update + SCReLU dot product for `H = 256` (`1`-ply step).
///
/// Updates `dst` from `src` and immediately computes the SCReLU dot product from live YMM registers
/// in ONE AVX2 function call (zero `dst` reload and a single `vzeroupper` transition).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_delta_and_eval_256_i16_avx2(
    src: &[i16; MAX_STACK_HIDDEN],
    dst: &mut [i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    subs: &[u16; 2],
    sub_len: usize,
    adds: &[u16; 2],
    add_len: usize,
    w2_q: &[i16; MAX_STACK_HIDDEN],
    qa: i16,
    shift: i32,
) -> i32 {
    use std::arch::x86_64::*;

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w1_q.as_ptr().add(bucket_offset);
    let w2p = w2_q.as_ptr();

    let zero = _mm256_setzero_si256();
    let v_qa = _mm256_set1_epi16(qa);
    let v_sh = _mm_cvtsi32_si128(shift);
    let mut sum0 = _mm256_setzero_si256();
    let mut sum1 = _mm256_setzero_si256();

    match (sub_len, add_len) {
        (1, 1) => {
            let s0 = wp.add((subs[0] as usize) * V3_HIDDEN_SIZE);
            let a0 = wp.add((adds[0] as usize) * V3_HIDDEN_SIZE);
            let mut j = 0usize;
            while j < V3_HIDDEN_SIZE {
                let v0 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(sp.add(j) as *const __m256i),
                        _mm256_loadu_si256(s0.add(j) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j) as *mut __m256i, v0);
                let sh0 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(v0, zero), v_qa), v_sh);
                sum0 = _mm256_add_epi32(
                    sum0,
                    _mm256_madd_epi16(
                        _mm256_mulhrs_epi16(sh0, sh0),
                        _mm256_loadu_si256(w2p.add(j) as *const __m256i),
                    ),
                );

                let v1 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(sp.add(j + 16) as *const __m256i),
                        _mm256_loadu_si256(s0.add(j + 16) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j + 16) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j + 16) as *mut __m256i, v1);
                let sh1 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(v1, zero), v_qa), v_sh);
                sum1 = _mm256_add_epi32(
                    sum1,
                    _mm256_madd_epi16(
                        _mm256_mulhrs_epi16(sh1, sh1),
                        _mm256_loadu_si256(w2p.add(j + 16) as *const __m256i),
                    ),
                );

                j += 32;
            }
            hsum_epi32_avx2(_mm256_add_epi32(sum0, sum1))
        }
        (2, 1) => {
            let s0 = wp.add((subs[0] as usize) * V3_HIDDEN_SIZE);
            let s1 = wp.add((subs[1] as usize) * V3_HIDDEN_SIZE);
            let a0 = wp.add((adds[0] as usize) * V3_HIDDEN_SIZE);
            let mut j = 0usize;
            while j < V3_HIDDEN_SIZE {
                let v0 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(sp.add(j) as *const __m256i),
                            _mm256_loadu_si256(s0.add(j) as *const __m256i),
                        ),
                        _mm256_loadu_si256(s1.add(j) as *const __m256i),
                    ),
                    _mm256_loadu_si256(a0.add(j) as *const __m256i),
                );
                _mm256_storeu_si256(dp.add(j) as *mut __m256i, v0);
                let sh0 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(v0, zero), v_qa), v_sh);
                sum0 = _mm256_add_epi32(
                    sum0,
                    _mm256_madd_epi16(
                        _mm256_mulhrs_epi16(sh0, sh0),
                        _mm256_loadu_si256(w2p.add(j) as *const __m256i),
                    ),
                );
                j += 16;
            }
            hsum_epi32_avx2(sum0)
        }
        _ => {
            apply_delta_256_i16_avx2(src, dst, w1_q, bucket_offset, subs, sub_len, adds, add_len);
            screlu_dot_256_i16_avx2(dst, w2_q, qa, shift)
        }
    }
}

/// Single-pass fused `i16` AVX2 delta update + SCReLU dot product for `H = 64` (4 live YMM regs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_delta_and_eval_64_i16_avx2(
    src: &[i16; MAX_STACK_HIDDEN],
    dst: &mut [i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    subs: &[u16; 2],
    sub_len: usize,
    adds: &[u16; 2],
    add_len: usize,
    w2_q: &[i16; MAX_STACK_HIDDEN],
    qa: i16,
    shift: i32,
) -> i32 {
    use std::arch::x86_64::*;

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w1_q.as_ptr().add(bucket_offset);
    let w2p = w2_q.as_ptr();

    let mut r0 = _mm256_loadu_si256(sp as *const __m256i);
    let mut r1 = _mm256_loadu_si256(sp.add(16) as *const __m256i);
    let mut r2 = _mm256_loadu_si256(sp.add(32) as *const __m256i);
    let mut r3 = _mm256_loadu_si256(sp.add(48) as *const __m256i);

    for &f in &subs[..sub_len] {
        let p = wp.add((f as usize) * DEFAULT_HIDDEN_SIZE);
        r0 = _mm256_sub_epi16(r0, _mm256_loadu_si256(p as *const __m256i));
        r1 = _mm256_sub_epi16(r1, _mm256_loadu_si256(p.add(16) as *const __m256i));
        r2 = _mm256_sub_epi16(r2, _mm256_loadu_si256(p.add(32) as *const __m256i));
        r3 = _mm256_sub_epi16(r3, _mm256_loadu_si256(p.add(48) as *const __m256i));
    }
    for &f in &adds[..add_len] {
        let p = wp.add((f as usize) * DEFAULT_HIDDEN_SIZE);
        r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(p as *const __m256i));
        r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(p.add(16) as *const __m256i));
        r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(p.add(32) as *const __m256i));
        r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(p.add(48) as *const __m256i));
    }

    _mm256_storeu_si256(dp as *mut __m256i, r0);
    _mm256_storeu_si256(dp.add(16) as *mut __m256i, r1);
    _mm256_storeu_si256(dp.add(32) as *mut __m256i, r2);
    _mm256_storeu_si256(dp.add(48) as *mut __m256i, r3);

    let zero = _mm256_setzero_si256();
    let v_qa = _mm256_set1_epi16(qa);
    let v_sh = _mm_cvtsi32_si128(shift);

    let s0 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(r0, zero), v_qa), v_sh);
    let p0 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s0, s0), _mm256_loadu_si256(w2p as *const __m256i));

    let s1 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(r1, zero), v_qa), v_sh);
    let p1 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s1, s1), _mm256_loadu_si256(w2p.add(16) as *const __m256i));

    let s2 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(r2, zero), v_qa), v_sh);
    let p2 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s2, s2), _mm256_loadu_si256(w2p.add(32) as *const __m256i));

    let s3 = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(r3, zero), v_qa), v_sh);
    let p3 = _mm256_madd_epi16(_mm256_mulhrs_epi16(s3, s3), _mm256_loadu_si256(w2p.add(48) as *const __m256i));

    hsum_epi32_avx2(_mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)))
}

/// Register-resident `i16` AVX2 full accumulator refresh for `H = 256` (two 128-neuron passes,
/// keeping 8 YMM accumulators in registers across the entire feature loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn refresh_256_i16_avx2(
    dst: &mut [i16; MAX_STACK_HIDDEN],
    b1_q: &[i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    features: &[usize],
) {
    use std::arch::x86_64::*;

    let bp = b1_q.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w1_q.as_ptr().add(bucket_offset);

    for half in [0usize, 128usize] {
        let mut r0 = _mm256_loadu_si256(bp.add(half) as *const __m256i);
        let mut r1 = _mm256_loadu_si256(bp.add(half + 16) as *const __m256i);
        let mut r2 = _mm256_loadu_si256(bp.add(half + 32) as *const __m256i);
        let mut r3 = _mm256_loadu_si256(bp.add(half + 48) as *const __m256i);
        let mut r4 = _mm256_loadu_si256(bp.add(half + 64) as *const __m256i);
        let mut r5 = _mm256_loadu_si256(bp.add(half + 80) as *const __m256i);
        let mut r6 = _mm256_loadu_si256(bp.add(half + 96) as *const __m256i);
        let mut r7 = _mm256_loadu_si256(bp.add(half + 112) as *const __m256i);

        for &feat in features {
            let p = wp.add(feat * V3_HIDDEN_SIZE + half);
            r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(p as *const __m256i));
            r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(p.add(16) as *const __m256i));
            r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(p.add(32) as *const __m256i));
            r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(p.add(48) as *const __m256i));
            r4 = _mm256_add_epi16(r4, _mm256_loadu_si256(p.add(64) as *const __m256i));
            r5 = _mm256_add_epi16(r5, _mm256_loadu_si256(p.add(80) as *const __m256i));
            r6 = _mm256_add_epi16(r6, _mm256_loadu_si256(p.add(96) as *const __m256i));
            r7 = _mm256_add_epi16(r7, _mm256_loadu_si256(p.add(112) as *const __m256i));
        }

        _mm256_storeu_si256(dp.add(half) as *mut __m256i, r0);
        _mm256_storeu_si256(dp.add(half + 16) as *mut __m256i, r1);
        _mm256_storeu_si256(dp.add(half + 32) as *mut __m256i, r2);
        _mm256_storeu_si256(dp.add(half + 48) as *mut __m256i, r3);
        _mm256_storeu_si256(dp.add(half + 64) as *mut __m256i, r4);
        _mm256_storeu_si256(dp.add(half + 80) as *mut __m256i, r5);
        _mm256_storeu_si256(dp.add(half + 96) as *mut __m256i, r6);
        _mm256_storeu_si256(dp.add(half + 112) as *mut __m256i, r7);
    }
}

/// Register-resident `i16` AVX2 full accumulator refresh for `H = 64` (4 YMM registers, zero
/// memory writes inside the feature loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn refresh_64_i16_avx2(
    dst: &mut [i16; MAX_STACK_HIDDEN],
    b1_q: &[i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    features: &[usize],
) {
    use std::arch::x86_64::*;

    let bp = b1_q.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w1_q.as_ptr().add(bucket_offset);

    let mut r0 = _mm256_loadu_si256(bp as *const __m256i);
    let mut r1 = _mm256_loadu_si256(bp.add(16) as *const __m256i);
    let mut r2 = _mm256_loadu_si256(bp.add(32) as *const __m256i);
    let mut r3 = _mm256_loadu_si256(bp.add(48) as *const __m256i);

    for &feat in features {
        let p = wp.add(feat * DEFAULT_HIDDEN_SIZE);
        r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(p as *const __m256i));
        r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(p.add(16) as *const __m256i));
        r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(p.add(32) as *const __m256i));
        r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(p.add(48) as *const __m256i));
    }

    _mm256_storeu_si256(dp as *mut __m256i, r0);
    _mm256_storeu_si256(dp.add(16) as *mut __m256i, r1);
    _mm256_storeu_si256(dp.add(32) as *mut __m256i, r2);
    _mm256_storeu_si256(dp.add(48) as *mut __m256i, r3);
}

/// Fast 4-way unrolled SCReLU dot product for `H = 256` (AVX2+FMA runtime-dispatched on x86_64).
#[inline(always)]
fn screlu_dot_256(acc: &[f32; V3_HIDDEN_SIZE], w2: &[f32; V3_HIDDEN_SIZE], b2: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { screlu_dot_256_avx2(acc, w2, b2) };
        }
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut j = 0usize;
    while j < V3_HIDDEN_SIZE {
        s0 += screlu(acc[j]) * w2[j];
        s1 += screlu(acc[j + 1]) * w2[j + 1];
        s2 += screlu(acc[j + 2]) * w2[j + 2];
        s3 += screlu(acc[j + 3]) * w2[j + 3];
        j += 4;
    }
    b2 + (s0 + s1) + (s2 + s3)
}

/// Fast 4-way unrolled SCReLU dot product for `H = 64`.
#[inline(always)]
fn screlu_dot_64(acc: &[f32; DEFAULT_HIDDEN_SIZE], w2: &[f32; DEFAULT_HIDDEN_SIZE], b2: f32) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut j = 0usize;
    while j < DEFAULT_HIDDEN_SIZE {
        s0 += screlu(acc[j]) * w2[j];
        s1 += screlu(acc[j + 1]) * w2[j + 1];
        s2 += screlu(acc[j + 2]) * w2[j + 2];
        s3 += screlu(acc[j + 3]) * w2[j + 3];
        j += 4;
    }
    b2 + (s0 + s1) + (s2 + s3)
}

impl MiniNnue {
    /// Creates a new randomly initialized legacy v2 Mini-NNUE (`768 -> 64 -> 1`).
    pub fn new_random() -> Self {
        let mut rng = rand::thread_rng();
        Self::new_with_rng(DEFAULT_HIDDEN_SIZE, &mut rng)
    }

    /// Creates a deterministic randomly initialized legacy v2 Mini-NNUE from a 64-bit seed.
    pub fn new_seeded(seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Self::new_with_rng(DEFAULT_HIDDEN_SIZE, &mut rng)
    }

    /// Creates a deterministic HalfKA-Lite v3 Mini-NNUE (`4 x 768 -> 256 -> 1`) from a 64-bit seed.
    pub fn new_v3_seeded(seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Self::new_bucketed_with_rng(V3_KING_BUCKETS, V3_HIDDEN_SIZE, &mut rng)
    }

    /// Creates a randomly initialized single-bucket (`v2`) Mini-NNUE with custom hidden size and RNG.
    pub fn new_with_rng<R: Rng + ?Sized>(hidden_size: usize, rng: &mut R) -> Self {
        Self::new_bucketed_with_rng(1, hidden_size, rng)
    }

    /// Creates a randomly initialized king-bucketed (`K x 768 -> H -> 1`) Mini-NNUE.
    pub fn new_bucketed_with_rng<R: Rng + ?Sized>(
        king_buckets: usize,
        hidden_size: usize,
        rng: &mut R,
    ) -> Self {
        assert!(king_buckets > 0, "king_buckets must be > 0");
        assert!(hidden_size > 0, "hidden_size must be > 0");

        let limit1 = (1.0f32 / 32.0f32.sqrt()) * 0.25;
        let limit2 = (1.0f32 / (hidden_size as f32).sqrt()) * 0.25;

        let total_w1 = king_buckets * INPUT_SIZE * hidden_size;
        let mut w1 = Vec::with_capacity(total_w1);
        for _ in 0..total_w1 {
            w1.push(rng.gen_range(-limit1..limit1));
        }

        // Small positive bias ensures active gradients on SCReLU right from game 0.
        let b1 = vec![0.25f32; hidden_size];

        let mut w2 = Vec::with_capacity(hidden_size);
        for _ in 0..hidden_size {
            w2.push(rng.gen_range(-limit2..limit2));
        }

        Self {
            king_buckets,
            hidden_size,
            total_games_trained: 0,
            default_aggression: 0.0,
            default_contempt: 0.0,
            w1,
            b1,
            w2,
            b2: 0.0,
        }
    }

    /// Returns `true` if this model uses the HalfKA-Lite v3 king-bucketed format.
    #[inline(always)]
    pub fn is_v3(&self) -> bool {
        self.king_buckets > 1
    }

    /// Builds an overflow-proof quantized `i16` inference mirror of this network for AVX2 SIMD
    /// evaluation (zero change to the underlying `f32` weights or `.bin` serialization format).
    pub fn quantize(&self) -> QuantizedNnue {
        QuantizedNnue::from_model(self)
    }

    /// Zero-loss warm-start migration from a `v2` (`1 x 768 -> 64 -> 1`) model into a
    /// HalfKA-Lite `v3` (`4 x 768 -> 256 -> 1`) model:
    /// - Copies `v2.W1[feat][0..64]` verbatim into `v3.W1[bucket][feat][0..64]` for all 4 king buckets.
    /// - Copies `v2.b1[0..64]` -> `v3.b1[0..64]`, `v2.W2[0..64]` -> `v3.W2[0..64]`, `v2.b2` -> `v3.b2`.
    /// - Initializes new hidden neurons `64..256` with tiny symmetry-breaking `W1` noise (`±1e-3`),
    ///   active SCReLU bias `b1 = 0.25`, and `W2[64..256] = 0.0` so initial evaluations match `v2`
    ///   within `<= 1 cp` (exact `0.0` mathematical difference) across every chess position!
    pub fn migrate_v2_to_v3(&self, seed: u64) -> Result<Self, ModelError> {
        if self.king_buckets != 1 {
            return Err(ModelError::UnsupportedMigration(format!(
                "expected v2 source with king_buckets=1, got {}",
                self.king_buckets
            )));
        }
        if self.hidden_size > V3_HIDDEN_SIZE {
            return Err(ModelError::UnsupportedMigration(format!(
                "source hidden_size ({}) exceeds v3 hidden_size ({V3_HIDDEN_SIZE})",
                self.hidden_size
            )));
        }
        let expected_w1 = INPUT_SIZE * self.hidden_size;
        if self.w1.len() != expected_w1
            || self.b1.len() != self.hidden_size
            || self.w2.len() != self.hidden_size
        {
            return Err(ModelError::InvalidWeightCount {
                expected: expected_w1,
                actual: self.w1.len(),
            });
        }

        let old_h = self.hidden_size;
        let new_h = V3_HIDDEN_SIZE;
        let new_k = V3_KING_BUCKETS;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let mut w1 = vec![0.0f32; new_k * INPUT_SIZE * new_h];
        for bucket in 0..new_k {
            let bucket_base = bucket * INPUT_SIZE * new_h;
            for feat in 0..INPUT_SIZE {
                let src = &self.w1[feat * old_h..(feat + 1) * old_h];
                let dst_start = bucket_base + feat * new_h;
                w1[dst_start..dst_start + old_h].copy_from_slice(src);
                for j in old_h..new_h {
                    w1[dst_start + j] = rng.gen_range(-1e-3f32..=1e-3f32);
                }
            }
        }

        let mut b1 = vec![0.25f32; new_h];
        b1[..old_h].copy_from_slice(&self.b1);

        let mut w2 = vec![0.0f32; new_h];
        w2[..old_h].copy_from_slice(&self.w2);

        Ok(Self {
            king_buckets: new_k,
            hidden_size: new_h,
            total_games_trained: self.total_games_trained,
            default_aggression: self.default_aggression,
            default_contempt: self.default_contempt,
            w1,
            b1,
            w2,
            b2: self.b2,
        })
    }

    /// Returns the contiguous `W1` weight row slice for `(bucket, feat)`.
    #[inline(always)]
    pub fn w1_row(&self, bucket: usize, feat: usize) -> &[f32] {
        let h = self.hidden_size;
        let start = (bucket * INPUT_SIZE + feat) * h;
        &self.w1[start..start + h]
    }

    /// Evaluates the scalar network output from an already-computed hidden pre-activation slice.
    #[inline(always)]
    pub fn evaluate_from_acc(&self, acc: &[f32]) -> f32 {
        let h = self.hidden_size;
        if h == V3_HIDDEN_SIZE {
            let acc_arr: &[f32; V3_HIDDEN_SIZE] = acc[..V3_HIDDEN_SIZE].try_into().unwrap();
            let w2_arr: &[f32; V3_HIDDEN_SIZE] = self.w2.as_slice().try_into().unwrap();
            return screlu_dot_256(acc_arr, w2_arr, self.b2);
        }
        if h == DEFAULT_HIDDEN_SIZE {
            let acc_arr: &[f32; DEFAULT_HIDDEN_SIZE] =
                acc[..DEFAULT_HIDDEN_SIZE].try_into().unwrap();
            let w2_arr: &[f32; DEFAULT_HIDDEN_SIZE] = self.w2.as_slice().try_into().unwrap();
            return screlu_dot_64(acc_arr, w2_arr, self.b2);
        }
        let mut out = self.b2;
        for j in 0..h {
            out += screlu(acc[j]) * self.w2[j];
        }
        out
    }

    /// Ultra-fast sparse forward pass returning the raw scalar network output
    /// from the Side-to-Move's perspective. Zero heap allocations for `hidden_size <= 256`.
    #[inline]
    pub fn evaluate(&self, pos: &Chess) -> f32 {
        let mut features = [0usize; MAX_ACTIVE_FEATURES];
        let count = extract_active_features(pos, &mut features);
        let bucket = king_bucket_for_pov(pos, pos.turn(), self.king_buckets);
        self.evaluate_bucket_features(bucket, &features[..count])
    }

    /// Hybrid position evaluation in centipawns from the Side-to-Move's perspective:
    /// `classical_material_cp(pos) + nnue_residual_cp(pos)`.
    #[inline]
    pub fn evaluate_cp(&self, pos: &Chess) -> i32 {
        let base_cp = classical_material_cp(pos);
        let residual_cp = self.evaluate_residual_cp(pos);
        (base_cp + residual_cp).clamp(-25_000, 25_000)
    }

    /// Returns only the smoothly bounded positional/tactical NNUE residual in centipawns
    /// (`(-220, +220) cp`), computed as `NNUE_RESIDUAL_MAX_CP * raw_nnue.tanh()`.
    #[inline]
    pub fn evaluate_residual_cp(&self, pos: &Chess) -> i32 {
        (self.evaluate(pos).tanh() * NNUE_RESIDUAL_MAX_CP).round() as i32
    }

    /// Sparse forward pass over an explicit slice of active feature indices (`0..768`)
    /// using king bucket `0` (legacy helper).
    #[inline]
    pub fn evaluate_features(&self, active_features: &[usize]) -> f32 {
        self.evaluate_bucket_features(0, active_features)
    }

    /// Sparse forward pass over an explicit `(bucket, active_features)` pair.
    #[inline]
    pub fn evaluate_bucket_features(&self, bucket: usize, active_features: &[usize]) -> f32 {
        let h = self.hidden_size;
        let bucket_offset = bucket * INPUT_SIZE * h;

        if h == V3_HIDDEN_SIZE {
            let mut acc = [0.0f32; V3_HIDDEN_SIZE];
            acc.copy_from_slice(&self.b1);
            for &feat in active_features {
                let start = bucket_offset + feat * V3_HIDDEN_SIZE;
                let row = &self.w1[start..start + V3_HIDDEN_SIZE];
                for j in 0..V3_HIDDEN_SIZE {
                    acc[j] += row[j];
                }
            }
            let w2_arr: &[f32; V3_HIDDEN_SIZE] = self.w2.as_slice().try_into().unwrap();
            return screlu_dot_256(&acc, w2_arr, self.b2);
        }

        if h == DEFAULT_HIDDEN_SIZE {
            let mut acc = [0.0f32; DEFAULT_HIDDEN_SIZE];
            acc.copy_from_slice(&self.b1);
            for &feat in active_features {
                let start = bucket_offset + feat * DEFAULT_HIDDEN_SIZE;
                let row = &self.w1[start..start + DEFAULT_HIDDEN_SIZE];
                for j in 0..DEFAULT_HIDDEN_SIZE {
                    acc[j] += row[j];
                }
            }
            let w2_arr: &[f32; DEFAULT_HIDDEN_SIZE] = self.w2.as_slice().try_into().unwrap();
            return screlu_dot_64(&acc, w2_arr, self.b2);
        }

        if h <= MAX_STACK_HIDDEN {
            let mut acc = [0.0f32; MAX_STACK_HIDDEN];
            acc[..h].copy_from_slice(&self.b1);
            for &feat in active_features {
                let start = bucket_offset + feat * h;
                let row = &self.w1[start..start + h];
                for j in 0..h {
                    acc[j] += row[j];
                }
            }
            return self.evaluate_from_acc(&acc[..h]);
        }

        let mut acc = self.b1.clone();
        for &feat in active_features {
            let start = bucket_offset + feat * h;
            let row = &self.w1[start..start + h];
            for j in 0..h {
                acc[j] += row[j];
            }
        }
        self.evaluate_from_acc(&acc)
    }

    /// Performs a single sparse backpropagation step (MSE / TD-Leaf update) on `pos`
    /// toward `target` (in raw network output units).
    pub fn update_weights(&mut self, pos: &Chess, target: f32, learning_rate: f32) -> f32 {
        let mut features = [0usize; MAX_ACTIVE_FEATURES];
        let count = extract_active_features(pos, &mut features);
        let bucket = king_bucket_for_pov(pos, pos.turn(), self.king_buckets);
        self.update_weights_bucket_features(bucket, &features[..count], target, learning_rate)
    }

    /// Convenience wrapper accepting a target in centipawns.
    #[inline]
    pub fn update_weights_cp(&mut self, pos: &Chess, target_cp: f32, learning_rate: f32) -> f32 {
        self.update_weights(pos, target_cp / EVAL_SCALE_CP, learning_rate)
    }

    /// Sparse backpropagation over explicit active feature indices (bucket 0).
    pub fn update_weights_features(
        &mut self,
        active_features: &[usize],
        target: f32,
        learning_rate: f32,
    ) -> f32 {
        self.update_weights_bucket_features(0, active_features, target, learning_rate)
    }

    /// Sparse backpropagation over explicit `(bucket, active_features)`.
    pub fn update_weights_bucket_features(
        &mut self,
        bucket: usize,
        active_features: &[usize],
        target: f32,
        learning_rate: f32,
    ) -> f32 {
        let h = self.hidden_size;
        let bucket_offset = bucket * INPUT_SIZE * h;
        let mut pre = self.b1.clone();

        for &feat in active_features {
            let start = bucket_offset + feat * h;
            let row = &self.w1[start..start + h];
            for j in 0..h {
                pre[j] += row[j];
            }
        }

        let mut act = vec![0.0f32; h];
        let mut pred = self.b2;
        for j in 0..h {
            let a = screlu(pre[j]);
            act[j] = a;
            pred += a * self.w2[j];
        }

        let raw_err = pred - target;
        let loss = 0.5 * raw_err * raw_err;
        let err = raw_err.clamp(-5.0, 5.0);

        let mut d_hidden = vec![0.0f32; h];
        for j in 0..h {
            let dh = err * self.w2[j] * screlu_deriv(pre[j]);
            d_hidden[j] = dh;
            self.w2[j] -= learning_rate * (err * act[j]);
            self.b1[j] -= learning_rate * dh;
        }
        self.b2 -= learning_rate * err;

        for &feat in active_features {
            let start = bucket_offset + feat * h;
            let row = &mut self.w1[start..start + h];
            for j in 0..h {
                row[j] -= learning_rate * d_hidden[j];
            }
        }

        loss
    }

    /// Estimates effective marginal piece values (`P, N, B, R, Q`) via full-board piece ablation
    /// across 10 fixed, balanced opening/middlegame positions, normalized so Pawn = 1.0.
    pub fn estimate_piece_values(&self) -> PieceValueEstimate {
        let positions = piece_ablation_positions();
        let roles = [
            Role::Pawn,
            Role::Knight,
            Role::Bishop,
            Role::Rook,
            Role::Queen,
        ];
        let mut sums = [0.0f64; 5];
        let mut counts = [0usize; 5];

        for pos in positions {
            let base_eval = self.evaluate_cp(pos) as f64;
            let stm = pos.turn();
            let board = pos.board();
            for (ri, &role) in roles.iter().enumerate() {
                for sq in board.by_role(role) & board.by_color(stm) {
                    let mut setup = pos.clone().into_setup(EnPassantMode::Legal);
                    setup.board.discard_piece_at(sq);
                    if role == Role::Rook {
                        setup.castling_rights = Bitboard::EMPTY;
                    }
                    if let Ok(reduced) = Chess::from_setup(setup, CastlingMode::Standard) {
                        let red_eval = self.evaluate_cp(&reduced) as f64;
                        sums[ri] += base_eval - red_eval;
                        counts[ri] += 1;
                    }
                }
            }
        }

        let fallback = [
            SEE_PAWN as f32,
            SEE_KNIGHT as f32,
            SEE_BISHOP as f32,
            SEE_ROOK as f32,
            SEE_QUEEN as f32,
        ];
        let mut effective_cp = [0.0f32; 5];
        for i in 0..5 {
            effective_cp[i] = if counts[i] > 0 {
                (sums[i] / counts[i] as f64) as f32
            } else {
                fallback[i]
            };
        }

        let eff_pawn = if effective_cp[0] > 10.0 {
            effective_cp[0]
        } else {
            SEE_PAWN as f32
        };

        PieceValueEstimate {
            pawn: 1.0,
            knight: effective_cp[1] / eff_pawn,
            bishop: effective_cp[2] / eff_pawn,
            rook: effective_cp[3] / eff_pawn,
            queen: effective_cp[4] / eff_pawn,
            raw_pawn: eff_pawn / EVAL_SCALE_CP,
        }
    }

    /// Returns `(w1_l2_norm, w1_max_abs, w2_l2_norm)` for training health diagnostics.
    pub fn weight_norms(&self) -> (f32, f32, f32) {
        let mut w1_sq = 0.0f64;
        let mut w1_max = 0.0f32;
        for &v in &self.w1 {
            let av = v.abs();
            if av > w1_max {
                w1_max = av;
            }
            w1_sq += (v as f64) * (v as f64);
        }
        let mut w2_sq = 0.0f64;
        for &v in &self.w2 {
            w2_sq += (v as f64) * (v as f64);
        }
        (w1_sq.sqrt() as f32, w1_max, w2_sq.sqrt() as f32)
    }

    /// Returns the exact byte size of the portable `.bin` format for this model.
    pub fn bin_byte_size(&self) -> usize {
        // v2 (`CHEVO01\0`): 8 (magic) + 4 (hidden) + 8 (games) + 4 (aggr) + 4 (contempt) = 28 bytes
        // v3 (`CHEVO03\0`): 8 (magic) + 4 (king_buckets) + 4 (hidden) + 8 (games) + 4 (aggr) + 4 (contempt) = 32 bytes
        let header = if self.king_buckets > 1 { 32 } else { 28 };
        let floats =
            self.king_buckets * INPUT_SIZE * self.hidden_size + self.hidden_size + self.hidden_size + 1;
        header + floats * 4
    }

    /// Saves the model to the open portable little-endian `.bin` format (`CHEVO01\0` or `CHEVO03\0`).
    pub fn save_bin<P: AsRef<Path>>(&self, path: P) -> Result<(), ModelError> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_bin(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    /// Loads a model from either `v2` (`CHEVO01\0`) or `v3` (`CHEVO03\0`) portable `.bin` format.
    pub fn load_bin<P: AsRef<Path>>(path: P) -> Result<Self, ModelError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::read_bin(&mut reader)
    }

    /// Writes the portable `.bin` representation to any `Write` stream.
    ///
    /// - `king_buckets == 1`: writes legacy `CHEVO01\0` (28-byte header, 100% v2-compatible).
    /// - `king_buckets > 1`: writes HalfKA-Lite `CHEVO03\0` (32-byte header with `king_buckets: u32`).
    pub fn write_bin<W: Write>(&self, writer: &mut W) -> Result<(), ModelError> {
        let expected_w1 = self.king_buckets * INPUT_SIZE * self.hidden_size;
        if self.king_buckets == 0
            || self.w1.len() != expected_w1
            || self.b1.len() != self.hidden_size
            || self.w2.len() != self.hidden_size
        {
            return Err(ModelError::InvalidWeightCount {
                expected: expected_w1,
                actual: self.w1.len(),
            });
        }

        if self.king_buckets > 1 {
            writer.write_all(MAGIC_HEADER_V3)?;
            writer.write_all(&(self.king_buckets as u32).to_le_bytes())?;
        } else {
            writer.write_all(MAGIC_HEADER)?;
        }
        writer.write_all(&(self.hidden_size as u32).to_le_bytes())?;
        writer.write_all(&self.total_games_trained.to_le_bytes())?;
        writer.write_all(&self.default_aggression.to_le_bytes())?;
        writer.write_all(&self.default_contempt.to_le_bytes())?;

        write_f32_slice(writer, &self.w1)?;
        write_f32_slice(writer, &self.b1)?;
        write_f32_slice(writer, &self.w2)?;
        writer.write_all(&self.b2.to_le_bytes())?;

        Ok(())
    }

    /// Reads either `v2` (`CHEVO01\0`) or `v3` (`CHEVO03\0`) `.bin` representation from any `Read` stream.
    pub fn read_bin<R: Read>(reader: &mut R) -> Result<Self, ModelError> {
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        let king_buckets = if &magic == MAGIC_HEADER {
            1usize
        } else if &magic == MAGIC_HEADER_V3 {
            let kb = read_u32_le(reader)?;
            if kb == 0 || kb > 64 {
                return Err(ModelError::InvalidKingBuckets(kb));
            }
            kb as usize
        } else {
            return Err(ModelError::InvalidMagic(magic));
        };

        let hidden_size_u32 = read_u32_le(reader)?;
        if hidden_size_u32 == 0 || hidden_size_u32 > 4096 {
            return Err(ModelError::InvalidHiddenSize(hidden_size_u32));
        }
        let hidden_size = hidden_size_u32 as usize;

        let total_games_trained = read_u64_le(reader)?;
        let default_aggression = read_f32_le(reader)?;
        let default_contempt = read_f32_le(reader)?;

        let w1 = read_f32_vec(reader, king_buckets * INPUT_SIZE * hidden_size)?;
        let b1 = read_f32_vec(reader, hidden_size)?;
        let w2 = read_f32_vec(reader, hidden_size)?;
        let b2 = read_f32_le(reader)?;

        Ok(Self {
            king_buckets,
            hidden_size,
            total_games_trained,
            default_aggression,
            default_contempt,
            w1,
            b1,
            w2,
            b2,
        })
    }

    /// Saves a full training checkpoint using `bincode` (for internal training pipelines).
    pub fn save_checkpoint<P: AsRef<Path>>(&self, path: P) -> Result<(), ModelError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        bincode::serialize_into(&mut writer, self)?;
        writer.flush()?;
        Ok(())
    }

    /// Loads a training checkpoint previously saved with [`Self::save_checkpoint`].
    pub fn load_checkpoint<P: AsRef<Path>>(path: P) -> Result<Self, ModelError> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let model = bincode::deserialize_from(reader)?;
        Ok(model)
    }
}

// ============================================================================
// Lazy Dual-Perspective Incremental Accumulator Stack (`push/pop`)
// ============================================================================

/// Compact stack-only record of changed input features for one move transition (both POVs).
#[derive(Clone, Copy, Default)]
struct MoveDelta {
    /// Features to subtract for `[White POV, Black POV]` (max 2: moved piece + capture or castle rook).
    sub: [[u16; 2]; 2],
    sub_len: [u8; 2],
    /// Features to add for `[White POV, Black POV]` (max 2: arrived piece + castle rook).
    add: [[u16; 2]; 2],
    add_len: [u8; 2],
    /// True if `[White POV, Black POV]` king crossed a king-bucket boundary and requires refresh.
    needs_refresh: [bool; 2],
}

impl MoveDelta {
    #[inline(always)]
    fn push_sub_both(&mut self, piece_color: Color, role: Role, sq: Square) {
        let fw = feature_index(Color::White, piece_color, role, sq) as u16;
        let fb = feature_index(Color::Black, piece_color, role, sq) as u16;
        let lw = self.sub_len[0] as usize;
        let lb = self.sub_len[1] as usize;
        self.sub[0][lw] = fw;
        self.sub_len[0] = (lw + 1) as u8;
        self.sub[1][lb] = fb;
        self.sub_len[1] = (lb + 1) as u8;
    }

    #[inline(always)]
    fn push_add_both(&mut self, piece_color: Color, role: Role, sq: Square) {
        let fw = feature_index(Color::White, piece_color, role, sq) as u16;
        let fb = feature_index(Color::Black, piece_color, role, sq) as u16;
        let lw = self.add_len[0] as usize;
        let lb = self.add_len[1] as usize;
        self.add[0][lw] = fw;
        self.add_len[0] = (lw + 1) as u8;
        self.add[1][lb] = fb;
        self.add_len[1] = (lb + 1) as u8;
    }

    /// Builds a `MoveDelta` and updated `[white_bucket, black_bucket]` in O(1) without cloning `Chess`.
    #[inline(always)]
    fn from_move(
        pos_before: &Chess,
        mv: &Move,
        parent_buckets: [u8; 2],
        num_buckets: usize,
    ) -> (Self, [u8; 2]) {
        let mut d = Self::default();
        let mut buckets = parent_buckets;
        let stm = pos_before.turn();
        let opp = !stm;
        let stm_idx = usize::from(stm == Color::Black);

        match *mv {
            Move::Normal {
                role,
                from,
                capture,
                to,
                promotion,
            } => {
                d.push_sub_both(stm, role, from);
                if let Some(cap_role) = capture {
                    d.push_sub_both(opp, cap_role, to);
                }
                let final_role = promotion.unwrap_or(role);
                d.push_add_both(stm, final_role, to);

                if role == Role::King && num_buckets > 1 {
                    let new_b = king_bucket(to, stm, num_buckets) as u8;
                    if new_b != buckets[stm_idx] {
                        buckets[stm_idx] = new_b;
                        d.needs_refresh[stm_idx] = true;
                    }
                }
            }
            Move::EnPassant { from, to } => {
                let cap_sq = Square::from_coords(to.file(), from.rank());
                d.push_sub_both(stm, Role::Pawn, from);
                d.push_sub_both(opp, Role::Pawn, cap_sq);
                d.push_add_both(stm, Role::Pawn, to);
            }
            Move::Castle { king, rook } => {
                let is_kingside = usize::from(rook.file()) > usize::from(king.file());
                let (king_to_file, rook_to_file) = if is_kingside {
                    (ChessFile::G, ChessFile::F)
                } else {
                    (ChessFile::C, ChessFile::D)
                };
                let king_to = Square::from_coords(king_to_file, king.rank());
                let rook_to = Square::from_coords(rook_to_file, rook.rank());

                d.push_sub_both(stm, Role::King, king);
                d.push_sub_both(stm, Role::Rook, rook);
                d.push_add_both(stm, Role::King, king_to);
                d.push_add_both(stm, Role::Rook, rook_to);

                if num_buckets > 1 {
                    let new_b = king_bucket(king_to, stm, num_buckets) as u8;
                    if new_b != buckets[stm_idx] {
                        buckets[stm_idx] = new_b;
                        d.needs_refresh[stm_idx] = true;
                    }
                }
            }
            Move::Put { role, to } => {
                d.push_add_both(stm, role, to);
                if role == Role::King && num_buckets > 1 {
                    let new_b = king_bucket(to, stm, num_buckets) as u8;
                    if new_b != buckets[stm_idx] {
                        buckets[stm_idx] = new_b;
                        d.needs_refresh[stm_idx] = true;
                    }
                }
            }
        }

        (d, buckets)
    }
}

/// Compact weight fingerprint used by [`NnueAccumulatorStack`] to detect weight updates or
/// model swaps in ~10 ns without allocating or scanning the whole weight tensor.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct ModelFingerprint {
    king_buckets: usize,
    hidden_size: usize,
    total_games_trained: u64,
    w1_len: usize,
    b2_bits: u32,
    sample_hash: u64,
}

impl ModelFingerprint {
    #[inline]
    fn of(model: &MiniNnue) -> Self {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |acc: &mut u64, bits: u32| {
            *acc ^= bits as u64;
            *acc = acc.wrapping_mul(0x0100_0000_01b3);
        };
        let n1 = model.w1.len();
        if n1 > 0 {
            let step = (n1 / 16).max(1);
            let mut idx = 0usize;
            while idx < n1 {
                mix(&mut h, model.w1[idx].to_bits());
                idx += step;
            }
            mix(&mut h, model.w1[n1 - 1].to_bits());
        }
        for &v in &model.b1 {
            mix(&mut h, v.to_bits());
        }
        for &v in &model.w2 {
            mix(&mut h, v.to_bits());
        }
        Self {
            king_buckets: model.king_buckets,
            hidden_size: model.hidden_size,
            total_games_trained: model.total_games_trained,
            w1_len: n1,
            b2_bits: model.b2.to_bits(),
            sample_hash: h,
        }
    }
}

/// Overflow-proof quantized `i16` inference representation of a `MiniNnue` (`v2` `H=64` or `v3` `4×H=256`).
///
/// - Uses power-of-2 accumulator quantization `qa ∈ {64, 128, 256, 512, 1024, 2048, 4096}` with
///   `shift = 14 - log2(qa)` so `(qa << shift) == 16384` always, and `VPMULHRSW` (`_mm256_mulhrs_epi16`)
///   computes rounded `SCReLU` `c^2` in `[0, 8192]` (13-bit precision) in a single AVX2 instruction.
/// - Dynamically scales `w2` into `[-960, +960]` so `sum_{j=0}^{255} vsq[j] * w2_q[j] <= 2.01B < i32::MAX`
///   is mathematically guaranteed overflow-free for ANY trained or random network.
/// - Halves weight cache footprint (`1.5 MB` for v3, `98 KB` L2-resident for v2) and matches `f32`
///   within `<= 1 cp` across all positions without touching the portable `.bin` format.
#[derive(Clone, Debug)]
pub struct QuantizedNnue {
    fp: ModelFingerprint,
    pub king_buckets: usize,
    pub hidden_size: usize,
    pub qa: i16,
    pub shift: i32,
    pub inv_scale: f32,
    pub b2: f32,
    /// Quantized `W1` in `[king_buckets][INPUT_SIZE][hidden_size]` layout (`i16`).
    pub w1_q: Vec<i16>,
    /// Quantized `b1` padded to `MAX_STACK_HIDDEN` (`i16`).
    pub b1_q: [i16; MAX_STACK_HIDDEN],
    /// Quantized `w2` padded to `MAX_STACK_HIDDEN` (`i16`).
    pub w2_q: [i16; MAX_STACK_HIDDEN],
}

impl QuantizedNnue {
    /// Quantizes a `MiniNnue` (`hidden_size <= MAX_STACK_HIDDEN`) into overflow-proof `i16` weights.
    pub fn from_model(model: &MiniNnue) -> Self {
        let h = model.hidden_size.min(MAX_STACK_HIDDEN);
        let mut max_w1 = 0.0f32;
        for &v in &model.w1 {
            max_w1 = max_w1.max(v.abs());
        }
        let mut max_b1 = 0.0f32;
        for &v in &model.b1[..h] {
            max_b1 = max_b1.max(v.abs());
        }
        let mut max_w2 = 0.0f32;
        for &v in &model.w2[..h] {
            max_w2 = max_w2.max(v.abs());
        }

        // Largest power-of-2 QA in {4096..=64} keeping 32-piece accumulator well within i16::MAX.
        let worst_acc = (32.0 * max_w1 + max_b1).max(1.0);
        let candidates: [(i16, i32); 7] = [
            (4096, 2),
            (2048, 3),
            (1024, 4),
            (512, 5),
            (256, 6),
            (128, 7),
            (64, 8),
        ];
        let mut qa = 64i16;
        let mut shift = 8i32;
        for &(cand_qa, cand_shift) in &candidates {
            if worst_acc * (cand_qa as f32) <= 28_000.0 {
                qa = cand_qa;
                shift = cand_shift;
                break;
            }
        }

        // Dynamic QB keeping |w2_q[j]| <= 960 -> sum_256(8192 * 960) = 2.01B < i32::MAX.
        let qb = (960.0 / max_w2.max(1e-4)).floor().clamp(1.0, 65_536.0);
        let inv_scale = 1.0f32 / (8192.0 * qb);

        let qa_f = qa as f32;
        let mut w1_q = Vec::with_capacity(model.w1.len());
        for &v in &model.w1 {
            w1_q.push((v * qa_f).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16);
        }

        let mut b1_q = [0i16; MAX_STACK_HIDDEN];
        for j in 0..h {
            b1_q[j] = (model.b1[j] * qa_f)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }

        let mut w2_q = [0i16; MAX_STACK_HIDDEN];
        for j in 0..h {
            w2_q[j] = (model.w2[j] * qb).round().clamp(-960.0, 960.0) as i16;
        }

        Self {
            fp: ModelFingerprint::of(model),
            king_buckets: model.king_buckets,
            hidden_size: h,
            qa,
            shift,
            inv_scale,
            b2: model.b2,
            w1_q,
            b1_q,
            w2_q,
        }
    }

    /// Evaluates the raw network output from an already-materialized `i16` accumulator
    /// using AVX2 SIMD when `use_avx2 == true`, or bit-identical scalar `i16` fallback otherwise.
    #[inline(always)]
    pub fn evaluate_acc(&self, acc: &[i16; MAX_STACK_HIDDEN], use_avx2: bool) -> f32 {
        let h = self.hidden_size;
        let sum_i32 = if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                if h == V3_HIDDEN_SIZE {
                    unsafe { screlu_dot_256_i16_avx2(acc, &self.w2_q, self.qa, self.shift) }
                } else if h == DEFAULT_HIDDEN_SIZE {
                    unsafe { screlu_dot_64_i16_avx2(acc, &self.w2_q, self.qa, self.shift) }
                } else {
                    screlu_dot_i16_scalar(acc, &self.w2_q, h, self.qa, self.shift)
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                screlu_dot_i16_scalar(acc, &self.w2_q, h, self.qa, self.shift)
            }
        } else {
            screlu_dot_i16_scalar(acc, &self.w2_q, h, self.qa, self.shift)
        };
        self.b2 + (sum_i32 as f32) * self.inv_scale
    }

    /// Full fresh `i16` forward pass from `pos` (dispatched to AVX2 when available).
    pub fn evaluate_pos(&self, pos: &Chess) -> f32 {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        self.evaluate_pos_with_mode(pos, use_avx2)
    }

    /// Full fresh `i16` forward pass forcing scalar fallback (for bit-exactness verification tests).
    pub fn evaluate_pos_scalar(&self, pos: &Chess) -> f32 {
        self.evaluate_pos_with_mode(pos, false)
    }

    /// Full fresh `i16` forward pass with explicit AVX2/scalar dispatch flag.
    pub fn evaluate_pos_with_mode(&self, pos: &Chess, use_avx2: bool) -> f32 {
        let mut features = [0usize; MAX_ACTIVE_FEATURES];
        let count = extract_active_features(pos, &mut features);
        let bucket = king_bucket_for_pov(pos, pos.turn(), self.king_buckets);
        let h = self.hidden_size;
        let bucket_offset = bucket * INPUT_SIZE * h;

        let mut acc = [0i16; MAX_STACK_HIDDEN];
        refresh_i16(
            &mut acc,
            &self.b1_q,
            &self.w1_q,
            bucket_offset,
            h,
            &features[..count],
            use_avx2,
        );
        self.evaluate_acc(&acc, use_avx2)
    }

    /// Returns the smoothly bounded NNUE residual in centipawns (`(-220, +220) cp`).
    #[inline(always)]
    pub fn evaluate_residual_cp_pos(&self, pos: &Chess) -> i32 {
        (fast_tanh(self.evaluate_pos(pos)) * NNUE_RESIDUAL_MAX_CP).round() as i32
    }
}

#[repr(align(32))]
#[derive(Clone, Copy)]
struct AccFrame {
    /// Quantized `i16` pre-activation accumulators for `[White POV, Black POV]` (1024 B/frame).
    acc: [[i16; MAX_STACK_HIDDEN]; 2],
    /// Whether `[White POV, Black POV]` is materialized for this ply.
    computed: [bool; 2],
    /// Active king bucket index for `[White POV, Black POV]`.
    king_bucket: [u8; 2],
    /// Incremental transition from `ply - 1` to `ply`.
    delta: MoveDelta,
}

impl Default for AccFrame {
    fn default() -> Self {
        Self {
            acc: [[0i16; MAX_STACK_HIDDEN]; 2],
            computed: [false; 2],
            king_bucket: [0; 2],
            delta: MoveDelta::default(),
        }
    }
}

/// Dispatched `i16` full accumulator refresh (`H=256` AVX2, `H=64` AVX2, or scalar fallback).
#[inline(always)]
fn refresh_i16(
    dst: &mut [i16; MAX_STACK_HIDDEN],
    b1_q: &[i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    h: usize,
    features: &[usize],
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        if h == V3_HIDDEN_SIZE {
            unsafe {
                refresh_256_i16_avx2(dst, b1_q, w1_q, bucket_offset, features);
            }
            return;
        }
        if h == DEFAULT_HIDDEN_SIZE {
            unsafe {
                refresh_64_i16_avx2(dst, b1_q, w1_q, bucket_offset, features);
            }
            return;
        }
    }
    let _ = use_avx2;
    dst[..h].copy_from_slice(&b1_q[..h]);
    for &feat in features {
        let start = bucket_offset + feat * h;
        let row = &w1_q[start..start + h];
        for j in 0..h {
            dst[j] = dst[j].wrapping_add(row[j]);
        }
    }
}

/// Fused single-pass `i16` delta update (`H=256` AVX2, `H=64` AVX2, or scalar fallback).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_delta_i16(
    src: &[i16; MAX_STACK_HIDDEN],
    dst: &mut [i16; MAX_STACK_HIDDEN],
    w1_q: &[i16],
    bucket_offset: usize,
    h: usize,
    subs: &[u16; 2],
    sub_len: usize,
    adds: &[u16; 2],
    add_len: usize,
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        if h == V3_HIDDEN_SIZE {
            unsafe {
                apply_delta_256_i16_avx2(
                    src,
                    dst,
                    w1_q,
                    bucket_offset,
                    subs,
                    sub_len,
                    adds,
                    add_len,
                );
            }
            return;
        }
        if h == DEFAULT_HIDDEN_SIZE {
            unsafe {
                apply_delta_64_i16_avx2(
                    src,
                    dst,
                    w1_q,
                    bucket_offset,
                    subs,
                    sub_len,
                    adds,
                    add_len,
                );
            }
            return;
        }
    }
    let _ = use_avx2;
    match (sub_len, add_len) {
        (1, 1) => {
            let s0 = &w1_q[bucket_offset + (subs[0] as usize) * h
                ..bucket_offset + (subs[0] as usize + 1) * h];
            let a0 = &w1_q[bucket_offset + (adds[0] as usize) * h
                ..bucket_offset + (adds[0] as usize + 1) * h];
            for j in 0..h {
                dst[j] = src[j].wrapping_sub(s0[j]).wrapping_add(a0[j]);
            }
        }
        (2, 1) => {
            let s0 = &w1_q[bucket_offset + (subs[0] as usize) * h
                ..bucket_offset + (subs[0] as usize + 1) * h];
            let s1 = &w1_q[bucket_offset + (subs[1] as usize) * h
                ..bucket_offset + (subs[1] as usize + 1) * h];
            let a0 = &w1_q[bucket_offset + (adds[0] as usize) * h
                ..bucket_offset + (adds[0] as usize + 1) * h];
            for j in 0..h {
                dst[j] = src[j]
                    .wrapping_sub(s0[j])
                    .wrapping_sub(s1[j])
                    .wrapping_add(a0[j]);
            }
        }
        (2, 2) => {
            let s0 = &w1_q[bucket_offset + (subs[0] as usize) * h
                ..bucket_offset + (subs[0] as usize + 1) * h];
            let s1 = &w1_q[bucket_offset + (subs[1] as usize) * h
                ..bucket_offset + (subs[1] as usize + 1) * h];
            let a0 = &w1_q[bucket_offset + (adds[0] as usize) * h
                ..bucket_offset + (adds[0] as usize + 1) * h];
            let a1 = &w1_q[bucket_offset + (adds[1] as usize) * h
                ..bucket_offset + (adds[1] as usize + 1) * h];
            for j in 0..h {
                dst[j] = src[j]
                    .wrapping_sub(s0[j])
                    .wrapping_sub(s1[j])
                    .wrapping_add(a0[j])
                    .wrapping_add(a1[j]);
            }
        }
        _ => {
            dst[..h].copy_from_slice(&src[..h]);
            for &f in &subs[..sub_len] {
                let start = bucket_offset + (f as usize) * h;
                let r = &w1_q[start..start + h];
                for j in 0..h {
                    dst[j] = dst[j].wrapping_sub(r[j]);
                }
            }
            for &f in &adds[..add_len] {
                let start = bucket_offset + (f as usize) * h;
                let r = &w1_q[start..start + h];
                for j in 0..h {
                    dst[j] = dst[j].wrapping_add(r[j]);
                }
            }
        }
    }
}

/// Stack-based lazy dual-perspective `i16` AVX2 incremental NNUE accumulator (`push/pop`).
///
/// Allocated once inside `Searcher::new` (~108 KB stack + cached quantized `i16` weights).
/// - `push_move` records only a compact O(1) feature delta (`~5 ns`, zero vector work).
/// - `pop` is implicit (passing `acc_ply` down the recursion stack costs `0 ns`).
/// - When `evaluate_at` is called, only the queried perspective (`stm`) is materialized using
///   fused single-pass `i16` AVX2 deltas (16 neurons/register) or register-resident full refresh
///   on king-bucket crossings, with a bit-identical scalar `i16` fallback on non-AVX2 CPUs.
pub struct NnueAccumulatorStack {
    frames: Box<[AccFrame]>,
    quant: Option<QuantizedNnue>,
    use_avx2: bool,
}

impl Default for NnueAccumulatorStack {
    fn default() -> Self {
        Self::new()
    }
}

impl NnueAccumulatorStack {
    /// Allocates the fixed-capacity `i16` accumulator stack once on the heap.
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = has_avx2();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Self {
            frames: vec![AccFrame::default(); ACC_STACK_CAPACITY].into_boxed_slice(),
            quant: None,
            use_avx2,
        }
    }

    /// Returns `true` if AVX2 `i16` SIMD execution is active on this CPU.
    #[inline(always)]
    pub fn is_avx2_enabled(&self) -> bool {
        self.use_avx2
    }

    /// Ensures the cached quantized `i16` weights match `model` (O(1) ~10 ns fingerprint check
    /// on repeated searches with unchanged weights; rebuilds automatically after training updates).
    #[inline]
    fn ensure_quant(&mut self, model: &MiniNnue) {
        let fp = ModelFingerprint::of(model);
        let needs_rebuild = match self.quant.as_ref() {
            Some(q) => q.fp != fp,
            None => true,
        };
        if needs_rebuild {
            self.quant = Some(QuantizedNnue::from_model(model));
        }
    }

    /// Initializes frame `0` from the root position (both White & Black perspectives).
    pub fn reset_root(&mut self, root: &Chess, model: &MiniNnue) {
        if model.hidden_size > MAX_STACK_HIDDEN {
            return;
        }
        self.ensure_quant(model);
        let kb = model.king_buckets;
        let bw = king_bucket_for_pov(root, Color::White, kb);
        let bb = king_bucket_for_pov(root, Color::Black, kb);
        self.frames[0].king_bucket = [bw as u8, bb as u8];
        self.frames[0].delta = MoveDelta::default();
        self.refresh_perspective(0, Color::White, bw, root);
        self.refresh_perspective(0, Color::Black, bb, root);
    }

    /// Pushes a move transition from `parent_ply` to `parent_ply + 1` in O(1) (lazy: zero SIMD ops).
    #[inline(always)]
    pub fn push_move(
        &mut self,
        parent_ply: usize,
        pos_before: &Chess,
        mv: &Move,
        model: &MiniNnue,
    ) -> usize {
        let child_ply = parent_ply + 1;
        debug_assert!(child_ply < self.frames.len());
        let parent_buckets = self.frames[parent_ply].king_bucket;
        let (delta, child_buckets) =
            MoveDelta::from_move(pos_before, mv, parent_buckets, model.king_buckets);
        let frame = &mut self.frames[child_ply];
        frame.delta = delta;
        frame.king_bucket = child_buckets;
        frame.computed = [false, false];
        child_ply
    }

    /// Evaluates the raw NNUE output at `acc_ply` for `pos` using lazy `i16` AVX2 incremental updates.
    #[inline]
    pub fn evaluate_at(&mut self, acc_ply: usize, pos: &Chess, model: &MiniNnue) -> f32 {
        let h = model.hidden_size;
        if h > MAX_STACK_HIDDEN || acc_ply >= self.frames.len() {
            return model.evaluate(pos);
        }
        if self.quant.is_none() {
            self.ensure_quant(model);
        }
        let pov = pos.turn();
        let c = usize::from(pov == Color::Black);

        if !self.frames[acc_ply].computed[c] {
            // Ultra-fast fused 1-ply AVX2 path: parent is already computed and no king-bucket refresh!
            #[cfg(target_arch = "x86_64")]
            if self.use_avx2
                && acc_ply > 0
                && self.frames[acc_ply - 1].computed[c]
                && !self.frames[acc_ply].delta.needs_refresh[c]
                && (h == V3_HIDDEN_SIZE || h == DEFAULT_HIDDEN_SIZE)
            {
                let quant = self.quant.as_ref().unwrap();
                let bucket = self.frames[acc_ply].king_bucket[c] as usize;
                let bucket_offset = bucket * INPUT_SIZE * h;
                let delta = self.frames[acc_ply].delta;
                let sub_len = delta.sub_len[c] as usize;
                let add_len = delta.add_len[c] as usize;

                let (left, right) = self.frames.split_at_mut(acc_ply);
                let src = &left[acc_ply - 1].acc[c];
                let dst = &mut right[0].acc[c];

                let sum_i32 = if h == V3_HIDDEN_SIZE {
                    unsafe {
                        apply_delta_and_eval_256_i16_avx2(
                            src,
                            dst,
                            &quant.w1_q,
                            bucket_offset,
                            &delta.sub[c],
                            sub_len,
                            &delta.add[c],
                            add_len,
                            &quant.w2_q,
                            quant.qa,
                            quant.shift,
                        )
                    }
                } else {
                    unsafe {
                        apply_delta_and_eval_64_i16_avx2(
                            src,
                            dst,
                            &quant.w1_q,
                            bucket_offset,
                            &delta.sub[c],
                            sub_len,
                            &delta.add[c],
                            add_len,
                            &quant.w2_q,
                            quant.qa,
                            quant.shift,
                        )
                    }
                };
                right[0].computed[c] = true;
                return quant.b2 + (sum_i32 as f32) * quant.inv_scale;
            }

            self.materialize_perspective(acc_ply, pov, c, pos);
        }

        let quant = self.quant.as_ref().unwrap();
        quant.evaluate_acc(&self.frames[acc_ply].acc[c], self.use_avx2)
    }

    /// Evaluates the smoothly bounded NNUE residual in centipawns (`(-220, +220) cp`)
    /// using the lazy `i16` AVX2 incremental accumulator at `acc_ply` and inline `fast_tanh`.
    #[inline]
    pub fn evaluate_residual_cp_at(&mut self, acc_ply: usize, pos: &Chess, model: &MiniNnue) -> i32 {
        self.evaluate_residual_cp_at_clamped(acc_ply, pos, model, NNUE_RESIDUAL_MAX_CP)
    }

    /// Evaluates the smoothly bounded NNUE residual in centipawns with a configurable `clamp_cp`
    /// ceiling (e.g. UCI `NnueClamp` in `100..=1000`, default `220.0`).
    #[inline]
    pub fn evaluate_residual_cp_at_clamped(
        &mut self,
        acc_ply: usize,
        pos: &Chess,
        model: &MiniNnue,
        clamp_cp: f32,
    ) -> i32 {
        fast_round_i32(fast_tanh(self.evaluate_at(acc_ply, pos, model)) * clamp_cp)
    }

    #[inline]
    fn materialize_perspective(&mut self, acc_ply: usize, pov: Color, c: usize, pos: &Chess) {
        // Walk back to the nearest computed ancestor without a bucket refresh along the way.
        let mut anc = acc_ply;
        let mut steps = 0usize;
        let mut can_incremental = true;

        while anc > 0 && !self.frames[anc].computed[c] {
            if self.frames[anc].delta.needs_refresh[c] || steps >= MAX_LAZY_WALK_STEPS {
                can_incremental = false;
                break;
            }
            anc -= 1;
            steps += 1;
        }

        if !can_incremental || !self.frames[anc].computed[c] {
            let bucket = self.frames[acc_ply].king_bucket[c] as usize;
            self.refresh_perspective(acc_ply, pov, bucket, pos);
            return;
        }

        let use_avx2 = self.use_avx2;
        let quant = self.quant.as_ref().unwrap();
        let h = quant.hidden_size;
        let w1_q = &quant.w1_q;

        for k in (anc + 1)..=acc_ply {
            let bucket = self.frames[k].king_bucket[c] as usize;
            let bucket_offset = bucket * INPUT_SIZE * h;
            let delta = self.frames[k].delta;
            let sub_len = delta.sub_len[c] as usize;
            let add_len = delta.add_len[c] as usize;

            let (left, right) = self.frames.split_at_mut(k);
            let src = &left[k - 1].acc[c];
            let dst = &mut right[0].acc[c];

            apply_delta_i16(
                src,
                dst,
                w1_q,
                bucket_offset,
                h,
                &delta.sub[c],
                sub_len,
                &delta.add[c],
                add_len,
                use_avx2,
            );
            right[0].computed[c] = true;
        }
    }

    #[inline]
    fn refresh_perspective(&mut self, acc_ply: usize, pov: Color, bucket: usize, pos: &Chess) {
        let c = usize::from(pov == Color::Black);
        let mut features = [0usize; MAX_ACTIVE_FEATURES];
        let count = extract_active_features_for_pov(pos, pov, &mut features);

        let use_avx2 = self.use_avx2;
        let quant = self.quant.as_ref().unwrap();
        let h = quant.hidden_size;
        let bucket_offset = bucket * INPUT_SIZE * h;

        let dst = &mut self.frames[acc_ply].acc[c];
        refresh_i16(
            dst,
            &quant.b1_q,
            &quant.w1_q,
            bucket_offset,
            h,
            &features[..count],
            use_avx2,
        );
        self.frames[acc_ply].computed[c] = true;
    }
}

/// Fixed bank of 10 balanced real opening/middlegame positions used for full-board marginal
/// piece-value ablation (`estimate_piece_values`), parsed once per process.
fn piece_ablation_positions() -> &'static [Chess] {
    static POSITIONS: OnceLock<Vec<Chess>> = OnceLock::new();
    POSITIONS.get_or_init(|| {
        const FENS: [&str; 10] = [
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
            "r1bq1rk1/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w - - 2 8",
            "r2q1rk1/1p2bppp/p1n1bn2/3pp3/4P3/1NN1BP2/PPP3PP/R2QKB1R w KQ - 0 10",
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N2NP1/PP2PPBP/R1BQ1RK1 b - - 2 8",
            "r1bq1rk1/pp1nbppp/2p1pn2/3p4/3PP3/2N2N2/PPP1BPPP/R1BQ1RK1 w - - 4 8",
            "r2q1rk1/pp1nbppp/2p1pn2/5b2/3P4/2NB1N2/PPP2PPP/R1BQR1K1 b - - 5 9",
            "r1bq1rk1/ppp1npbp/3p2p1/3Pp3/2P1P3/2N2N2/PP2BPPP/R1BQ1RK1 w - - 1 9",
            "r1bq1rk1/pp2ppbp/2np1np1/8/2PP4/2N2NP1/PP2PPBP/R1BQ1RK1 w - - 2 8",
            "r1bq1rk1/pp2pppp/2n2n2/2bp4/3P4/2N1PN2/PP2BPPP/R1BQ1RK1 b - - 4 8",
            "r2qr1k1/1p1nbppp/p2p1n2/4p3/4P3/1NN1BP2/PPP1Q1PP/2KR1B1R b - - 1 12",
        ];
        FENS.iter()
            .filter_map(|s| {
                s.parse::<Fen>()
                    .ok()
                    .and_then(|f| f.into_position(CastlingMode::Standard).ok())
            })
            .collect()
    })
}

fn write_f32_slice<W: Write>(writer: &mut W, data: &[f32]) -> io::Result<()> {
    let mut buf = [0u8; 1024];
    for chunk in data.chunks(256) {
        let mut offset = 0;
        for &val in chunk {
            buf[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
            offset += 4;
        }
        writer.write_all(&buf[..offset])?;
    }
    Ok(())
}

fn read_u32_le<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    reader.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    reader.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_le<R: Read>(reader: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    reader.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(reader: &mut R, len: usize) -> io::Result<Vec<f32>> {
    let mut raw = vec![0u8; len * 4];
    reader.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Reusable batch gradient accumulator for sparse Mini-NNUE (v2 & HalfKA-Lite v3) TD-Leaf updates.
#[derive(Debug, Clone)]
pub struct NnueGradients {
    pub king_buckets: usize,
    pub hidden_size: usize,
    pub d_w1: Vec<f32>,
    pub d_b1: Vec<f32>,
    pub d_w2: Vec<f32>,
    pub d_b2: f32,
    pub total_weight: f32,
    pub sample_count: usize,
}

impl NnueGradients {
    /// Creates a zero-initialized single-bucket (`v2`) gradient accumulator matching `hidden_size`.
    pub fn new(hidden_size: usize) -> Self {
        Self::new_with_buckets(1, hidden_size)
    }

    /// Creates a zero-initialized king-bucketed gradient accumulator (`king_buckets x 768 -> H -> 1`).
    pub fn new_with_buckets(king_buckets: usize, hidden_size: usize) -> Self {
        Self {
            king_buckets,
            hidden_size,
            d_w1: vec![0.0; king_buckets * INPUT_SIZE * hidden_size],
            d_b1: vec![0.0; hidden_size],
            d_w2: vec![0.0; hidden_size],
            d_b2: 0.0,
            total_weight: 0.0,
            sample_count: 0,
        }
    }

    /// Creates a zero-initialized gradient accumulator matching `model`'s exact dimensions.
    pub fn for_model(model: &MiniNnue) -> Self {
        Self::new_with_buckets(model.king_buckets, model.hidden_size)
    }

    /// Zeroes all gradient buffers in-place without reallocating.
    pub fn clear(&mut self) {
        self.d_w1.fill(0.0);
        self.d_b1.fill(0.0);
        self.d_w2.fill(0.0);
        self.d_b2 = 0.0;
        self.total_weight = 0.0;
        self.sample_count = 0;
    }

    /// Accumulates sparse TD-Leaf gradients in `tanh` win-expectancy space (`(-1, +1)`) using the
    /// EXACT same evaluation base as search (`classical_material_cp + style.scale_dominant_cp(dominant_eval_cp)`),
    /// eliminating the v2 training–search target mismatch!
    pub fn accumulate_tanh_td_with_style(
        &mut self,
        model: &MiniNnue,
        pos: &Chess,
        style: EngineStyle,
        target_tanh: f32,
        sample_weight: f32,
    ) -> f32 {
        let mut features = [0usize; MAX_ACTIVE_FEATURES];
        let count = extract_active_features(pos, &mut features);
        let bucket = king_bucket_for_pov(pos, pos.turn(), model.king_buckets);
        let (material_cp, dominant_cp) = material_and_dominant_eval_cp(pos);
        let scaled_dominant_cp = style.scale_dominant_cp(dominant_cp);
        let base_raw = ((material_cp + scaled_dominant_cp) as f32) / EVAL_SCALE_CP;
        self.accumulate_tanh_td_bucket_features(
            model,
            bucket,
            &features[..count],
            base_raw,
            target_tanh,
            sample_weight,
        )
    }

    /// Convenience wrapper using `model`'s default style (`default_aggression`, `default_contempt`)
    /// so training base always includes `dominant_eval_cp` consistently with search.
    pub fn accumulate_tanh_td(
        &mut self,
        model: &MiniNnue,
        pos: &Chess,
        target_tanh: f32,
        sample_weight: f32,
    ) -> f32 {
        let style = EngineStyle::new(model.default_aggression, model.default_contempt);
        self.accumulate_tanh_td_with_style(model, pos, style, target_tanh, sample_weight)
    }

    /// Sparse `tanh`-space TD-Leaf gradient accumulation over active feature indices (bucket 0).
    pub fn accumulate_tanh_td_features(
        &mut self,
        model: &MiniNnue,
        active_features: &[usize],
        base_raw: f32,
        target_tanh: f32,
        sample_weight: f32,
    ) -> f32 {
        self.accumulate_tanh_td_bucket_features(
            model,
            0,
            active_features,
            base_raw,
            target_tanh,
            sample_weight,
        )
    }

    /// Sparse `tanh`-space TD-Leaf gradient accumulation over explicit `(bucket, active_features)`
    /// with an additive fixed search-consistent base `base_raw`.
    pub fn accumulate_tanh_td_bucket_features(
        &mut self,
        model: &MiniNnue,
        bucket: usize,
        active_features: &[usize],
        base_raw: f32,
        target_tanh: f32,
        sample_weight: f32,
    ) -> f32 {
        let h = model.hidden_size;
        debug_assert_eq!(self.hidden_size, h);
        debug_assert_eq!(self.king_buckets, model.king_buckets);
        let bucket_offset = bucket * INPUT_SIZE * h;

        let mut pre = [0.0f32; MAX_STACK_HIDDEN];
        let mut act = [0.0f32; MAX_STACK_HIDDEN];
        let mut d_hidden = [0.0f32; MAX_STACK_HIDDEN];

        let res_scale = NNUE_RESIDUAL_MAX_CP / EVAL_SCALE_CP;

        if h <= MAX_STACK_HIDDEN {
            pre[..h].copy_from_slice(&model.b1);
            for &feat in active_features {
                let start = bucket_offset + feat * h;
                let row = &model.w1[start..start + h];
                for j in 0..h {
                    pre[j] += row[j];
                }
            }

            let mut pred = model.b2;
            for j in 0..h {
                let a = screlu(pre[j]);
                act[j] = a;
                pred += a * model.w2[j];
            }

            let pred_tanh = pred.tanh();
            let p = (base_raw + res_scale * pred_tanh).tanh();
            let err = p - target_tanh;
            let loss = 0.5 * err * err;

            let tanh_deriv = (1.0 - p * p).max(1e-3);
            let pred_tanh_deriv = (1.0 - pred_tanh * pred_tanh).max(1e-3);
            let d_out = (err * tanh_deriv * res_scale * pred_tanh_deriv * sample_weight)
                .clamp(-2.0, 2.0);

            self.d_b2 += d_out;
            for j in 0..h {
                self.d_w2[j] += d_out * act[j];
                let dh = d_out * model.w2[j] * screlu_deriv(pre[j]);
                d_hidden[j] = dh;
                self.d_b1[j] += dh;
            }

            for &feat in active_features {
                let start = bucket_offset + feat * h;
                let row = &mut self.d_w1[start..start + h];
                for j in 0..h {
                    row[j] += d_hidden[j];
                }
            }

            self.total_weight += sample_weight;
            self.sample_count += 1;
            return loss;
        }

        // General fallback for hidden_size > 256.
        let mut pre_v = model.b1.clone();
        for &feat in active_features {
            let start = bucket_offset + feat * h;
            let row = &model.w1[start..start + h];
            for j in 0..h {
                pre_v[j] += row[j];
            }
        }
        let mut act_v = vec![0.0f32; h];
        let mut pred = model.b2;
        for j in 0..h {
            let a = screlu(pre_v[j]);
            act_v[j] = a;
            pred += a * model.w2[j];
        }
        let pred_tanh = pred.tanh();
        let p = (base_raw + res_scale * pred_tanh).tanh();
        let err = p - target_tanh;
        let loss = 0.5 * err * err;
        let tanh_deriv = (1.0 - p * p).max(1e-3);
        let pred_tanh_deriv = (1.0 - pred_tanh * pred_tanh).max(1e-3);
        let d_out =
            (err * tanh_deriv * res_scale * pred_tanh_deriv * sample_weight).clamp(-2.0, 2.0);

        self.d_b2 += d_out;
        let mut dh_v = vec![0.0f32; h];
        for j in 0..h {
            self.d_w2[j] += d_out * act_v[j];
            let dh = d_out * model.w2[j] * screlu_deriv(pre_v[j]);
            dh_v[j] = dh;
            self.d_b1[j] += dh;
        }
        for &feat in active_features {
            let start = bucket_offset + feat * h;
            let row = &mut self.d_w1[start..start + h];
            for j in 0..h {
                row[j] += dh_v[j];
            }
        }

        self.total_weight += sample_weight;
        self.sample_count += 1;
        loss
    }
}

/// Lightweight AdamW optimizer state persisted inside `.ckpt` checkpoints
/// for fast, oscillation-free convergence of sparse NNUE piece-square features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdamState {
    #[serde(default = "default_king_buckets")]
    pub king_buckets: usize,
    pub hidden_size: usize,
    pub step: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub m_w1: Vec<f32>,
    pub v_w1: Vec<f32>,
    pub m_b1: Vec<f32>,
    pub v_b1: Vec<f32>,
    pub m_w2: Vec<f32>,
    pub v_w2: Vec<f32>,
    pub m_b2: f32,
    pub v_b2: f32,
}

impl AdamState {
    /// Creates a fresh single-bucket (`v2`) AdamW optimizer state for `768 -> hidden_size -> 1`.
    pub fn new(hidden_size: usize) -> Self {
        Self::new_with_buckets(1, hidden_size)
    }

    /// Creates a fresh AdamW optimizer state for `king_buckets x 768 -> hidden_size -> 1`.
    pub fn new_with_buckets(king_buckets: usize, hidden_size: usize) -> Self {
        let w1_len = king_buckets * INPUT_SIZE * hidden_size;
        Self {
            king_buckets,
            hidden_size,
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            m_w1: vec![0.0; w1_len],
            v_w1: vec![0.0; w1_len],
            m_b1: vec![0.0; hidden_size],
            v_b1: vec![0.0; hidden_size],
            m_w2: vec![0.0; hidden_size],
            v_w2: vec![0.0; hidden_size],
            m_b2: 0.0,
            v_b2: 0.0,
        }
    }

    /// Creates a fresh AdamW optimizer state matching `model`'s exact dimensions.
    pub fn for_model(model: &MiniNnue) -> Self {
        Self::new_with_buckets(model.king_buckets, model.hidden_size)
    }

    /// Applies one bias-corrected AdamW step with global L2 gradient clipping
    /// and gentle decoupled weight decay (`weight_decay` on weights only, not biases).
    pub fn apply_gradients(
        &mut self,
        model: &mut MiniNnue,
        grads: &NnueGradients,
        learning_rate: f32,
        weight_decay: f32,
        max_grad_norm: f32,
    ) {
        self.apply_gradients_differential(
            model,
            grads,
            learning_rate,
            weight_decay,
            max_grad_norm,
            0,
            1.0,
            1.0,
        );
    }

    /// Applies one bias-corrected AdamW step with **differential learning rates** for zero-forgetting
    /// warm-start expansion (`HalfKA-Lite` `4x768 -> 256 -> 1`):
    /// - Neurons `0..inherited_neurons` (e.g. `0..64` inherited from v2) receive
    ///   `learning_rate * inherited_lr_scale` (e.g. `0.20x`).
    /// - Newly expanded neurons `inherited_neurons..hidden_size` (e.g. `64..256`) receive
    ///   `learning_rate * new_lr_scale` (e.g. `1.00x`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_gradients_differential(
        &mut self,
        model: &mut MiniNnue,
        grads: &NnueGradients,
        learning_rate: f32,
        weight_decay: f32,
        max_grad_norm: f32,
        inherited_neurons: usize,
        inherited_lr_scale: f32,
        new_lr_scale: f32,
    ) {
        if grads.total_weight <= 0.0 || grads.sample_count == 0 {
            return;
        }
        debug_assert_eq!(self.hidden_size, model.hidden_size);
        debug_assert_eq!(self.king_buckets, model.king_buckets);

        let inv_w = 1.0 / grads.total_weight;

        let mut sq_norm = (grads.d_b2 * inv_w).powi(2);
        for &g in &grads.d_w1 {
            let v = g * inv_w;
            sq_norm += v * v;
        }
        for &g in &grads.d_b1 {
            let v = g * inv_w;
            sq_norm += v * v;
        }
        for &g in &grads.d_w2 {
            let v = g * inv_w;
            sq_norm += v * v;
        }
        let norm = sq_norm.sqrt();
        let clip_scale = if norm > max_grad_norm && norm > 0.0 {
            max_grad_norm / norm
        } else {
            1.0
        };
        let scale = inv_w * clip_scale;

        self.step = self.step.saturating_add(1);
        let t = self.step as i32;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let one_minus_b1 = 1.0 - b1;
        let one_minus_b2 = 1.0 - b2;
        let bc1 = 1.0 - b1.powi(t.min(100_000));
        let bc2 = 1.0 - b2.powi(t.min(100_000));
        let eps = self.eps;

        let h = model.hidden_size;
        let inh_cut = inherited_neurons.min(h);
        let lr_inh = learning_rate * inherited_lr_scale;
        let lr_new = learning_rate * new_lr_scale;
        let wd_inh = 1.0 - lr_inh * weight_decay;
        let wd_new = 1.0 - lr_new * weight_decay;

        // Update W1 (row-major `[bucket][feat][hidden]`) with per-neuron differential LR + decoupled weight decay.
        for (row_idx, chunk) in model.w1.chunks_exact_mut(h).enumerate() {
            let base = row_idx * h;
            for j in 0..h {
                let idx = base + j;
                let g = grads.d_w1[idx] * scale;
                let m = b1 * self.m_w1[idx] + one_minus_b1 * g;
                let v = b2 * self.v_w1[idx] + one_minus_b2 * g * g;
                self.m_w1[idx] = m;
                self.v_w1[idx] = v;
                let m_hat = m / bc1;
                let v_hat = v / bc2;
                let (lr_j, wd_j) = if j < inh_cut {
                    (lr_inh, wd_inh)
                } else {
                    (lr_new, wd_new)
                };
                chunk[j] = chunk[j] * wd_j - lr_j * (m_hat / (v_hat.sqrt() + eps));
            }
        }

        // Update B1 (no weight decay).
        for j in 0..h {
            let g = grads.d_b1[j] * scale;
            let m = b1 * self.m_b1[j] + one_minus_b1 * g;
            let v = b2 * self.v_b1[j] + one_minus_b2 * g * g;
            self.m_b1[j] = m;
            self.v_b1[j] = v;
            let m_hat = m / bc1;
            let v_hat = v / bc2;
            let lr_j = if j < inh_cut { lr_inh } else { lr_new };
            model.b1[j] -= lr_j * (m_hat / (v_hat.sqrt() + eps));
        }

        // Update W2 (with decoupled weight decay).
        for j in 0..h {
            let g = grads.d_w2[j] * scale;
            let m = b1 * self.m_w2[j] + one_minus_b1 * g;
            let v = b2 * self.v_w2[j] + one_minus_b2 * g * g;
            self.m_w2[j] = m;
            self.v_w2[j] = v;
            let m_hat = m / bc1;
            let v_hat = v / bc2;
            let (lr_j, wd_j) = if j < inh_cut {
                (lr_inh, wd_inh)
            } else {
                (lr_new, wd_new)
            };
            model.w2[j] = model.w2[j] * wd_j - lr_j * (m_hat / (v_hat.sqrt() + eps));
        }

        // Update B2 (scalar output bias inherited from v2 -> uses inherited LR when active).
        {
            let g = grads.d_b2 * scale;
            let m = b1 * self.m_b2 + one_minus_b1 * g;
            let v = b2 * self.v_b2 + one_minus_b2 * g * g;
            self.m_b2 = m;
            self.v_b2 = v;
            let m_hat = m / bc1;
            let v_hat = v / bc2;
            let lr_b2 = if inh_cut > 0 { lr_inh } else { lr_new };
            model.b2 -= lr_b2 * (m_hat / (v_hat.sqrt() + eps));
        }
    }
}
