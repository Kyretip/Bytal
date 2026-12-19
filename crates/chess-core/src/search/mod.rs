// SPDX-License-Identifier: GPL-3.0-or-later
//! Modular, zero-allocation, bitboard-accelerated search and move ordering layer.
//!
//! Submodules:
//! - [`tt`]: 16-byte cache-aligned Transposition Table, move encoding, and Zobrist hashing.
//! - [`tactics`]: O(1) bitboard detection of checks, knight forks, discovered attacks, and pins.
//! - [`history`]: Fixed-size Killer, Countermove, Butterfly, and 1/2/4-ply Continuation History tables.
//! - [`ordering`]: 5-tier tactical move ordering and Quiescence move filtering.
//! - [`mate`]: Bitboard-filtered stack-only forced checkmate scanner.
//! - [`engine`]: Iterative Deepening PVS Negamax, Quiescence Search, Check & Forced-Move Extensions.

pub mod engine;
pub mod history;
pub mod mate;
pub mod ordering;
pub mod tactics;
pub mod tt;

pub use engine::{
    static_eval, CandidateLine, SearchInfo, SearchLimits, SearchResult, Searcher,
};
pub use history::{
    CaptureMoveKey, HistoryTables, NodeHistoryCtx, PlyMove, QuietMoveKey, CAPTURE_HIST_SIDE_LEN,
    CONT_DIM, MAX_HISTORY_SCORE,
};
pub use mate::find_forced_mate;
pub use ordering::{
    gen_legal_captures_and_promos, mvv_lva_score, score_move, ScoredMoveMeta, SCORE_COUNTERMOVE,
    SCORE_EQUAL_CAPTURE, SCORE_KILLER_0, SCORE_KILLER_1, SCORE_LOSING_CAPTURE,
    SCORE_SACRIFICE_CHECK, SCORE_TACTICAL_BASE, SCORE_TT, SCORE_WINNING_CAPTURE,
};
pub use tactics::{CheckContext, TacticalContext, TacticalFlags};
pub use tt::{
    decode_legal_tt_move, encode_move, position_hash, score_from_tt, score_to_tt,
    TranspositionTable, DEFAULT_HASH_MB, MATE_SCORE, MATE_THRESHOLD, MAX_HASH_MB, MAX_PLY,
    NONE_MOVE,
};
