// SPDX-License-Identifier: GPL-3.0-or-later
//! `chess-core`: Search, bitboard positional evaluation, and 197 KB Mini-NNUE inference core
//! powering **Bytal Engine**.
//!
//! Modules:
//! - [`model`]: Sparse `768 -> 64 -> 1` (and HalfKA-Lite) Mini-NNUE with AVX2 `i16` SIMD,
//!   lazy dual-perspective incremental accumulator, and portable `.bin` serialization.
//! - [`eval`]: O(1) bitboard dominant positional evaluation (mobility, pins, king pressure, passed pawns).
//! - [`endgame_patterns`]: O(1) interior node recognizer and mop-up evaluation (`KQvK`, `KRvK`, `KRRvK`, `KBBvK`).
//! - [`style`]: Aggression scaling and phase/score-aware dynamic draw contempt (`Contempt=0 -> 0 cp`).
//! - [`see`]: Static Exchange Evaluation (`see`, `see_ge`).
//! - [`search`]: Iterative Deepening PVS Alpha-Beta, QSearch, ProbCut, Singular Extensions,
//!   bitboard legal TT-move decoding, and large-RAM Transposition Table.

pub mod endgame_patterns;
pub mod eval;
pub mod model;
pub mod search;
pub mod see;
pub mod style;

pub use endgame_patterns::{
    mop_up_eval, recognize_known_win, EndgameMatch, EndgamePatternEntry, EndgamePatternKind,
    EndgamePatternRegistry, PatternMatcherFn, DEFAULT_PATTERN_ENTRIES, DEFAULT_PATTERN_REGISTRY,
    KNOWN_WIN_SCORE, KNOWN_WIN_THRESHOLD, NORMAL_EVAL_MAX_CP,
};
pub use eval::{
    dominant_eval_breakdown, dominant_eval_cp, DominantEvalBreakdown, SideDominantMetrics,
    MAX_DOMINANT_STYLE_CP,
};
pub use model::{
    classical_material_cp, fast_tanh, feature_index, king_bucket, king_bucket_for_pov, AdamState,
    MiniNnue, ModelError, NnueAccumulatorStack, NnueGradients, PieceValueEstimate, QuantizedNnue,
    DEFAULT_HIDDEN_SIZE, DEFAULT_NNUE_CLAMP_CP, EVAL_SCALE_CP, INPUT_SIZE, MAGIC_HEADER,
    MAGIC_HEADER_V3, MAX_NNUE_CLAMP_CP, MIN_NNUE_CLAMP_CP, NNUE_RESIDUAL_MAX_CP, V3_HIDDEN_SIZE,
    V3_KING_BUCKETS,
};
pub use search::{
    find_forced_mate, CandidateLine, HistoryTables, SearchInfo, SearchLimits, SearchResult,
    Searcher, TacticalContext, TacticalFlags, TranspositionTable, DEFAULT_HASH_MB, MATE_SCORE,
    MATE_THRESHOLD, MAX_HASH_MB,
};
pub use see::{
    is_piece_safe, piece_value_cp, see, see_ge, SEE_BISHOP, SEE_KING, SEE_KNIGHT, SEE_PAWN,
    SEE_QUEEN, SEE_ROOK,
};
pub use style::{
    game_phase_24, EngineStyle, CONTEMPT_SCALE_CP, DOMINANT_SCALE_MIN, DOMINANT_SCALE_SPAN,
};
