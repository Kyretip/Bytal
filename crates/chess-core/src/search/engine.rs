// SPDX-License-Identifier: GPL-3.0-or-later
//! Core Iterative Deepening PVS Negamax + Quiescence Search engine.
//!
//! Priority guarantees:
//! 1. Forced checkmate (`MATE_SCORE - ply`) has absolute priority over any material gain;
//!    mate-distance pruning always selects the shortest forced mate.
//! 2. Profitable captures (`SEE > 0`) are never overlooked when no forced mate exists.
//! 3. Check extensions (+1 ply) and forced single-reply extensions (+1 ply, up to +2 combined)
//!    operate automatically so 2-4 move forced mates and smothered mates never hit the horizon.
//! 4. Quiescence search resolves captures, promotions, and checks (pruning `SEE < 0` non-checks
//!    while always examining checking moves including sacrifices).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use shakmaty::{Chess, Color, Move, Position, Role};

use crate::endgame_patterns::{
    recognize_known_win, KNOWN_WIN_THRESHOLD, NORMAL_EVAL_MAX_CP,
};
use crate::eval::material_and_dominant_eval_cp;
use crate::model::{
    classical_material_cp, MiniNnue, NnueAccumulatorStack, DEFAULT_NNUE_CLAMP_CP,
    MAX_NNUE_CLAMP_CP, MIN_NNUE_CLAMP_CP,
};
use crate::see::see_ge;
use crate::style::EngineStyle;

use super::history::{CaptureMoveKey, HistoryTables, PlyMove, QuietMoveKey};
use super::mate::find_forced_mate_with_nodes;
use super::ordering::{
    filter_and_score_qsearch_captures_only, filter_and_score_qsearch_with_checks,
    gen_legal_captures_and_promos, mvv_lva_score, pick_next, score_all_moves, ScoredMoveMeta,
    SCORE_COUNTERMOVE, SCORE_LOSING_CAPTURE, SCORE_WINNING_CAPTURE,
};
use super::tactics::{has_any_capture_or_promotion, CheckContext, TacticalContext};
use super::tt::{
    decode_legal_tt_move, encode_move, position_hash, score_from_tt, TranspositionTable, TtEntry,
    DEFAULT_HASH_MB, INF, MATE_SCORE, MATE_THRESHOLD, MAX_PLY, NONE_MOVE, TT_EXACT, TT_LOWER,
    TT_UPPER,
};

/// Maximum total check + forced-move + singular extensions along a single search line.
const MAX_EXTENSIONS: u8 = 10;

/// Maximum extensions cap specifically for singular extensions (prevents deep non-PV cascades).
const MAX_SINGULAR_EXTENSIONS: u8 = 6;

/// Maximum checking depth inside Quiescence Search to prevent perpetual check loops.
const MAX_QSEARCH_CHECKS: u8 = 4;

/// Maximum quiet moves tracked per node for history malus updates (stack-only).
const MAX_FAILED_QUIETS: usize = 64;

/// Maximum capture moves tracked per node for capture-history malus updates (stack-only).
const MAX_FAILED_CAPTURES: usize = 32;

/// Sentinel value indicating no cached static evaluation at a ply (e.g., when in check).
const EVAL_NONE: i32 = i32::MIN;

/// Flexible stopping criteria and configuration for a search call.
#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub max_nodes: Option<u64>,
    pub max_time_ms: Option<u64>,
    pub max_depth: Option<u8>,
    pub stop_flag: Option<Arc<AtomicBool>>,
    /// Number of top candidate lines to track at root (default: 3 for "Beyin Röntgeni").
    pub multi_pv: usize,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            max_nodes: None,
            max_time_ms: None,
            max_depth: Some(6),
            stop_flag: None,
            multi_pv: 3,
        }
    }
}

impl SearchLimits {
    pub fn nodes(max_nodes: u64) -> Self {
        Self {
            max_nodes: Some(max_nodes),
            max_time_ms: None,
            max_depth: None,
            stop_flag: None,
            multi_pv: 3,
        }
    }

    pub fn movetime(max_time_ms: u64) -> Self {
        Self {
            max_nodes: None,
            max_time_ms: Some(max_time_ms),
            max_depth: None,
            stop_flag: None,
            multi_pv: 3,
        }
    }

    pub fn depth(max_depth: u8) -> Self {
        Self {
            max_nodes: None,
            max_time_ms: None,
            max_depth: Some(max_depth),
            stop_flag: None,
            multi_pv: 3,
        }
    }
}

/// A single top candidate move with its evaluated score and short principal variation.
#[derive(Clone, Debug)]
pub struct CandidateLine {
    pub mv: Move,
    pub score_cp: i32,
    pub pv: Vec<Move>,
}

/// Progress snapshot reported after each completed Iterative Deepening depth.
#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: u8,
    pub seldepth: u8,
    pub score_cp: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub nps: u64,
    pub pv: Vec<Move>,
}

/// Complete output of a search call, ready for UCI output, Brain X-Ray UI, and TD-Leaf training.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub score_cp: i32,
    pub depth: u8,
    pub seldepth: u8,
    pub nodes: u64,
    pub pv: Vec<Move>,
    pub top_lines: Vec<CandidateLine>,
    /// Position reached at the end of `pv` (for TD-Leaf weight updates).
    pub leaf_position: Chess,
}

/// Reusable zero-per-node-allocation search engine holding Transposition Table,
/// Killer / Countermove / Butterfly / Capture / Continuation History (`1-ply`, `2-ply`, `4-ply`),
/// lazy incremental NNUE accumulator stack, static eval stack (for `improving`),
/// singular-extension excluded move stack, PV triangular table, and move/hash stacks.
pub struct Searcher {
    tt: TranspositionTable,
    history: HistoryTables,
    acc_stack: NnueAccumulatorStack,
    move_stack: [PlyMove; MAX_PLY],
    static_eval_stack: [i32; MAX_PLY],
    excluded_move: [u16; MAX_PLY],
    pv_table: [[u16; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    path_hashes: [u64; MAX_PLY],
    nodes: u64,
    seldepth: u8,
    aborted: bool,
    start_time: Instant,
    max_nodes: Option<u64>,
    max_time_ms: Option<u64>,
    stop_flag: Option<Arc<AtomicBool>>,
    root_color: Color,
    root_is_known_win: bool,
    root_eval_cp: i32,
    nnue_clamp_cp: i32,
}

impl Default for Searcher {
    fn default() -> Self {
        Self::new(DEFAULT_HASH_MB)
    }
}

impl Searcher {
    /// Creates a new `Searcher` with a Transposition Table of `hash_mb` MB.
    pub fn new(hash_mb: usize) -> Self {
        Self::with_tt(TranspositionTable::new(hash_mb))
    }

    /// Creates a new `Searcher` with a compact Transposition Table of `hash_kb` KB
    /// (ideal for L2-cache-friendly parallel training workers).
    pub fn new_kb(hash_kb: usize) -> Self {
        Self::with_tt(TranspositionTable::new_kb(hash_kb))
    }

    fn with_tt(tt: TranspositionTable) -> Self {
        Self {
            tt,
            history: HistoryTables::new(),
            acc_stack: NnueAccumulatorStack::new(),
            move_stack: [PlyMove::NULL; MAX_PLY],
            static_eval_stack: [EVAL_NONE; MAX_PLY],
            excluded_move: [NONE_MOVE; MAX_PLY],
            pv_table: [[NONE_MOVE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            path_hashes: [0; MAX_PLY],
            nodes: 0,
            seldepth: 0,
            aborted: false,
            start_time: Instant::now(),
            max_nodes: None,
            max_time_ms: None,
            stop_flag: None,
            root_color: Color::White,
            root_is_known_win: false,
            root_eval_cp: 0,
            nnue_clamp_cp: DEFAULT_NNUE_CLAMP_CP,
        }
    }

    /// Sets the configurable NNUE residual clamp in centipawns (`100..=1000`, default `220`).
    pub fn set_nnue_clamp_cp(&mut self, clamp_cp: i32) {
        self.nnue_clamp_cp = clamp_cp.clamp(MIN_NNUE_CLAMP_CP, MAX_NNUE_CLAMP_CP);
    }

    /// Returns the active NNUE residual clamp in centipawns.
    #[inline(always)]
    pub fn nnue_clamp_cp(&self) -> i32 {
        self.nnue_clamp_cp
    }

    /// Lightweight per-game reset that bumps TT generation and decays butterfly history
    /// without reallocating or sweeping large tables.
    pub fn reset_for_new_game(&mut self) {
        self.tt.new_search();
        self.history.prepare_search();
    }

    /// Clears the Transposition Table and all history / continuation tables.
    pub fn clear(&mut self) {
        self.tt.clear();
        self.history.clear();
    }

    /// Resizes the Transposition Table in megabytes.
    pub fn set_hash_mb(&mut self, hash_mb: usize) {
        self.tt.resize(hash_mb);
    }

    /// Returns a reference to the underlying Transposition Table.
    pub fn tt(&self) -> &TranspositionTable {
        &self.tt
    }

    /// Returns a reference to the search history & continuation history tables.
    pub fn history(&self) -> &HistoryTables {
        &self.history
    }

    /// Runs an Iterative Deepening Alpha-Beta search without an info callback or prior game history.
    pub fn search(
        &mut self,
        pos: &Chess,
        model: &MiniNnue,
        style: EngineStyle,
        limits: &SearchLimits,
    ) -> SearchResult {
        self.search_with_history(pos, model, style, limits, &[], None)
    }

    /// Runs an Iterative Deepening Alpha-Beta search with optional game history hashes
    /// (for repetition detection) and an optional per-depth progress callback (for UCI `info`).
    pub fn search_with_history(
        &mut self,
        pos: &Chess,
        model: &MiniNnue,
        style: EngineStyle,
        limits: &SearchLimits,
        history_hashes: &[u64],
        mut on_info: Option<&mut dyn FnMut(&SearchInfo)>,
    ) -> SearchResult {
        self.tt.new_search();
        self.history.prepare_search();
        self.move_stack = [PlyMove::NULL; MAX_PLY];
        self.static_eval_stack = [EVAL_NONE; MAX_PLY];
        self.excluded_move = [NONE_MOVE; MAX_PLY];
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.start_time = Instant::now();
        self.max_nodes = limits.max_nodes;
        self.max_time_ms = limits.max_time_ms;
        self.stop_flag = limits.stop_flag.clone();
        self.root_color = pos.turn();
        self.root_is_known_win = recognize_known_win(pos).is_some();

        let legal_moves = pos.legal_moves();
        if legal_moves.is_empty() {
            let score_cp = if pos.is_check() {
                -MATE_SCORE
            } else {
                style.draw_score_cp(pos.turn(), self.root_color)
            };
            return SearchResult {
                best_move: None,
                score_cp,
                depth: 0,
                seldepth: 0,
                nodes: 0,
                pv: Vec::new(),
                top_lines: Vec::new(),
                leaf_position: pos.clone(),
            };
        }

        // Ultra-fast root forced checkmate scanner:
        // - Always checks Mate-in-1 and checking Mate-in-2 (guaranteed shortest possible mate).
        // - Also checks checking Mate-in-3 on tight node budgets where full Alpha-Beta cannot reach depth 5.
        let tight_node_budget = limits.max_nodes.map(|n| (1_000..=4_000).contains(&n)).unwrap_or(false);
        let max_mate_in = if tight_node_budget { 3 } else { 2 };
        let mate_budget = if tight_node_budget { 4_000 } else { 2_000 };

        let (forced_mate, scanned_nodes) = find_forced_mate_with_nodes(pos, max_mate_in, mate_budget);
        self.nodes += scanned_nodes;
        if let Some(mate_pv) = forced_mate {
            let mate_ply = mate_pv.len().max(1) as i32;
            let score_cp = MATE_SCORE - mate_ply;
            let depth = mate_pv.len().min(u8::MAX as usize) as u8;
            self.seldepth = depth;
            let best_mv = mate_pv[0].clone();
            let mut leaf_position = pos.clone();
            for mv in &mate_pv {
                leaf_position.play_unchecked(mv);
            }
            if let Some(cb) = on_info.as_deref_mut() {
                let elapsed_ms = self.start_time.elapsed().as_millis() as u64;
                let nps = compute_nps(self.nodes, elapsed_ms);
                cb(&SearchInfo {
                    depth,
                    seldepth: depth,
                    score_cp,
                    nodes: self.nodes,
                    time_ms: elapsed_ms,
                    nps,
                    pv: mate_pv.clone(),
                });
            }
            return SearchResult {
                best_move: Some(best_mv.clone()),
                score_cp,
                depth,
                seldepth: depth,
                nodes: self.nodes,
                pv: mate_pv.clone(),
                top_lines: vec![CandidateLine {
                    mv: best_mv,
                    score_cp,
                    pv: mate_pv,
                }],
                leaf_position,
            };
        }

        let root_hash = position_hash(pos);
        self.path_hashes[0] = root_hash;
        self.acc_stack.reset_root(pos, model);
        self.root_eval_cp = if !pos.is_check() {
            let ev = self.static_eval_at(0, pos, model, style);
            self.static_eval_stack[0] = ev;
            ev
        } else {
            classical_material_cp(pos)
        };

        // Seed root move ordering using the full 5-tier tactical scorer.
        let tt_root_move = self
            .tt
            .probe(root_hash)
            .map(|e| e.best_move)
            .unwrap_or(NONE_MOVE);

        let root_ctx = TacticalContext::new(pos);
        let mut root_scored = [ScoredMoveMeta::default(); 256];
        let scored_len = score_all_moves(
            pos,
            &legal_moves,
            None,
            tt_root_move,
            &root_ctx,
            &self.history,
            [NONE_MOVE; 2],
            NONE_MOVE,
            PlyMove::NULL,
            PlyMove::NULL,
            PlyMove::NULL,
            &mut root_scored,
        );

        let mut root_moves: Vec<RootMoveEntry> = (0..scored_len)
            .map(|i| {
                let meta = root_scored[i];
                RootMoveEntry {
                    mv: legal_moves[meta.index as usize].clone(),
                    encoded: meta.encoded,
                    sort_score: meta.score,
                }
            })
            .collect();
        root_moves.sort_by(|a, b| b.sort_score.cmp(&a.sort_score));

        let target_max_depth = limits
            .max_depth
            .unwrap_or(MAX_PLY as u8 - 4)
            .min(MAX_PLY as u8 - 4)
            .max(1);
        let pv_count = limits.multi_pv.max(1).min(root_moves.len());

        let mut committed_depth: u8 = 0;
        let mut committed_seldepth: u8 = 0;
        let mut committed_score: i32 = 0;
        let mut committed_best_move: Option<Move> = Some(root_moves[0].mv.clone());
        let mut committed_pv: Vec<Move> = vec![root_moves[0].mv.clone()];
        let mut committed_top_lines: Vec<CandidateLine> = Vec::new();

        for depth in 1..=target_max_depth {
            if depth > 1 && self.should_stop_now() {
                break;
            }
            self.seldepth = depth;

            if pv_count == 1 {
                // Single-PV fast path with Aspiration Windows (depth >= 4, delta = 20 cp, exponential widening).
                let (mut asp_alpha, mut asp_beta, mut delta) =
                    if depth >= 4 && committed_score.abs() < KNOWN_WIN_THRESHOLD - 100 {
                        let d = 20;
                        (
                            (committed_score - d).max(-INF),
                            (committed_score + d).min(INF),
                            d,
                        )
                    } else {
                        (-INF, INF, INF)
                    };

                let mut iter_best_idx: Option<usize> = None;
                let mut iter_best_score: i32 = -INF;
                let mut iter_best_pv: Vec<u16> = Vec::new();

                loop {
                    let mut alpha = asp_alpha;
                    let beta = asp_beta;
                    let mut best_score = -INF;
                    let mut best_idx = 0usize;
                    let mut best_pv_packed: Vec<u16> = Vec::new();

                    for idx in 0..root_moves.len() {
                        if depth > 1 && self.check_limits() {
                            break;
                        }

                        let mv = &root_moves[idx].mv;
                        let encoded = root_moves[idx].encoded;
                        self.move_stack[0] = PlyMove::from_move(mv);
                        let child_acc = self.acc_stack.push_move(0, pos, mv, model);

                        let mut next = pos.clone();
                        next.play_unchecked(mv);

                        self.pv_len[1] = 1;
                        let child_depth = depth - 1;

                        let score = if idx == 0 {
                            -self.negamax(
                                &next,
                                child_depth,
                                -beta,
                                -alpha,
                                1,
                                child_acc,
                                0,
                                true,
                                false,
                                model,
                                style,
                                history_hashes,
                            )
                        } else {
                            let mut s = -self.negamax(
                                &next,
                                child_depth,
                                -(alpha + 1),
                                -alpha,
                                1,
                                child_acc,
                                0,
                                true,
                                true,
                                model,
                                style,
                                history_hashes,
                            );
                            if !self.aborted && s > alpha && s < beta {
                                self.pv_len[1] = 1;
                                s = -self.negamax(
                                    &next,
                                    child_depth,
                                    -beta,
                                    -alpha,
                                    1,
                                    child_acc,
                                    0,
                                    true,
                                    false,
                                    model,
                                    style,
                                    history_hashes,
                                );
                            }
                            s
                        };

                        if self.aborted {
                            break;
                        }

                        if score > best_score {
                            best_score = score;
                            best_idx = idx;

                            if score > alpha {
                                alpha = score;
                                best_pv_packed.clear();
                                best_pv_packed.push(encoded);
                                let tail_end = self.pv_len[1].min(MAX_PLY);
                                if tail_end > 1 {
                                    best_pv_packed.extend_from_slice(&self.pv_table[1][1..tail_end]);
                                }

                                if alpha >= beta {
                                    break;
                                }
                            }
                        }
                    }

                    if self.aborted {
                        if committed_depth == 0 && best_score > -INF {
                            iter_best_idx = Some(best_idx);
                            iter_best_score = best_score;
                            iter_best_pv = best_pv_packed;
                        }
                        break;
                    }

                    // Aspiration window verification with exponential widening (avoids low/high ping-pong).
                    if best_score <= asp_alpha {
                        delta = (delta * 2).min(INF);
                        asp_alpha = if delta >= 1000 {
                            -INF
                        } else {
                            (best_score - delta).max(-INF)
                        };
                        continue;
                    }
                    if best_score >= asp_beta {
                        if best_idx != 0 {
                            let best_entry = root_moves.remove(best_idx);
                            root_moves.insert(0, best_entry);
                        }
                        delta = (delta * 2).min(INF);
                        asp_beta = if delta >= 1000 {
                            INF
                        } else {
                            (best_score + delta).min(INF)
                        };
                        continue;
                    }

                    iter_best_idx = Some(best_idx);
                    iter_best_score = best_score;
                    iter_best_pv = best_pv_packed;
                    break;
                }

                if let Some(b_idx) = iter_best_idx {
                    if !self.aborted || committed_depth == 0 {
                        // Promote best root move to front for next iteration.
                        if b_idx != 0 {
                            let best_entry = root_moves.remove(b_idx);
                            root_moves.insert(0, best_entry);
                        }

                        let decoded_pv = decode_pv_line(pos, &iter_best_pv);
                        let best_mv = root_moves[0].mv.clone();
                        let pv = if decoded_pv.is_empty() {
                            vec![best_mv.clone()]
                        } else {
                            decoded_pv
                        };

                        committed_depth = if self.aborted { 1 } else { depth };
                        committed_seldepth = self.seldepth.max(committed_depth);
                        committed_score = iter_best_score;
                        self.root_eval_cp = committed_score;
                        committed_best_move = Some(best_mv.clone());
                        committed_pv = pv.clone();
                        committed_top_lines = vec![CandidateLine {
                            mv: best_mv,
                            score_cp: iter_best_score,
                            pv,
                        }];

                        let best_enc = root_moves[0].encoded;
                        self.tt.store(
                            root_hash,
                            best_enc,
                            committed_score,
                            committed_depth as i8,
                            TT_EXACT,
                            0,
                        );

                        if !self.aborted {
                            if let Some(cb) = on_info.as_deref_mut() {
                                let elapsed_ms = self.start_time.elapsed().as_millis() as u64;
                                cb(&SearchInfo {
                                    depth: committed_depth,
                                    seldepth: committed_seldepth,
                                    score_cp: committed_score,
                                    nodes: self.nodes,
                                    time_ms: elapsed_ms,
                                    nps: compute_nps(self.nodes, elapsed_ms),
                                    pv: committed_pv.clone(),
                                });
                            }
                        }

                        if self.aborted {
                            break;
                        }

                        // Stop early once a proven mate within current search depth is confirmed.
                        if committed_score >= MATE_THRESHOLD {
                            let mate_plies = (MATE_SCORE - committed_score).max(1) as u8;
                            if depth >= mate_plies && depth >= 2 {
                                break;
                            }
                        }
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                // Multi-PV root loop (tracks top-k distinct root candidate lines).
                let mut depth_top: Vec<RootScoredLine> = Vec::with_capacity(pv_count + 1);
                let mut move_scores: Vec<(usize, i32)> = Vec::with_capacity(root_moves.len());

                for idx in 0..root_moves.len() {
                    if depth > 1 && self.check_limits() {
                        break;
                    }

                    let mv = &root_moves[idx].mv;
                    let encoded = root_moves[idx].encoded;
                    self.move_stack[0] = PlyMove::from_move(mv);
                    let child_acc = self.acc_stack.push_move(0, pos, mv, model);

                    let mut next = pos.clone();
                    next.play_unchecked(mv);

                    self.pv_len[1] = 1;
                    let child_depth = depth - 1;

                    let alpha = if depth_top.len() < pv_count {
                        -INF
                    } else {
                        depth_top[pv_count - 1].score
                    };

                    let score = if depth_top.len() < pv_count {
                        -self.negamax(
                            &next,
                            child_depth,
                            -INF,
                            INF,
                            1,
                            child_acc,
                            0,
                            true,
                            false,
                            model,
                            style,
                            history_hashes,
                        )
                    } else {
                        let mut s = -self.negamax(
                            &next,
                            child_depth,
                            -(alpha + 1),
                            -alpha,
                            1,
                            child_acc,
                            0,
                            true,
                            true,
                            model,
                            style,
                            history_hashes,
                        );
                        if !self.aborted && s > alpha {
                            self.pv_len[1] = 1;
                            s = -self.negamax(
                                &next,
                                child_depth,
                                -INF,
                                -alpha,
                                1,
                                child_acc,
                                0,
                                true,
                                false,
                                model,
                                style,
                                history_hashes,
                            );
                        }
                        s
                    };

                    if self.aborted {
                        break;
                    }

                    move_scores.push((idx, score));

                    if depth_top.len() < pv_count || score > depth_top[pv_count - 1].score {
                        let mut pv_packed = Vec::with_capacity(self.pv_len[1]);
                        pv_packed.push(encoded);
                        let tail_end = self.pv_len[1].min(MAX_PLY);
                        if tail_end > 1 {
                            pv_packed.extend_from_slice(&self.pv_table[1][1..tail_end]);
                        }

                        depth_top.push(RootScoredLine {
                            root_idx: idx,
                            score,
                            pv_packed,
                        });
                        depth_top.sort_by(|a, b| b.score.cmp(&a.score));
                        if depth_top.len() > pv_count {
                            depth_top.truncate(pv_count);
                        }
                    }
                }

                if !self.aborted && !depth_top.is_empty() {
                    for (idx, sc) in move_scores {
                        root_moves[idx].sort_score = sc;
                    }
                    for (rank, line) in depth_top.iter().enumerate() {
                        root_moves[line.root_idx].sort_score =
                            100_000 + line.score - (rank as i32);
                    }

                    let top_lines: Vec<CandidateLine> = depth_top
                        .iter()
                        .map(|line| {
                            let decoded_pv = decode_pv_line(pos, &line.pv_packed);
                            let mv = root_moves[line.root_idx].mv.clone();
                            let pv = if decoded_pv.is_empty() {
                                vec![mv.clone()]
                            } else {
                                decoded_pv
                            };
                            CandidateLine {
                                mv,
                                score_cp: line.score,
                                pv,
                            }
                        })
                        .collect();

                    root_moves.sort_by(|a, b| b.sort_score.cmp(&a.sort_score));

                    committed_depth = depth;
                    committed_seldepth = self.seldepth.max(committed_depth);
                    committed_score = top_lines[0].score_cp;
                    self.root_eval_cp = committed_score;
                    committed_best_move = Some(top_lines[0].mv.clone());
                    committed_pv = top_lines[0].pv.clone();
                    committed_top_lines = top_lines;

                    let best_enc = encode_move(committed_best_move.as_ref().unwrap());
                    self.tt
                        .store(root_hash, best_enc, committed_score, depth as i8, TT_EXACT, 0);

                    if let Some(cb) = on_info.as_deref_mut() {
                        let elapsed_ms = self.start_time.elapsed().as_millis() as u64;
                        cb(&SearchInfo {
                            depth: committed_depth,
                            seldepth: committed_seldepth,
                            score_cp: committed_score,
                            nodes: self.nodes,
                            time_ms: elapsed_ms,
                            nps: compute_nps(self.nodes, elapsed_ms),
                            pv: committed_pv.clone(),
                        });
                    }

                    if committed_score >= MATE_THRESHOLD {
                        let mate_plies = (MATE_SCORE - committed_score).max(1) as u8;
                        if depth >= mate_plies && depth >= 2 {
                            break;
                        }
                    }
                } else if committed_depth == 0 && !depth_top.is_empty() {
                    let top_lines: Vec<CandidateLine> = depth_top
                        .iter()
                        .map(|line| {
                            let decoded_pv = decode_pv_line(pos, &line.pv_packed);
                            let mv = root_moves[line.root_idx].mv.clone();
                            let pv = if decoded_pv.is_empty() {
                                vec![mv.clone()]
                            } else {
                                decoded_pv
                            };
                            CandidateLine {
                                mv,
                                score_cp: line.score,
                                pv,
                            }
                        })
                        .collect();
                    committed_depth = 1;
                    committed_seldepth = self.seldepth.max(1);
                    committed_score = top_lines[0].score_cp;
                    committed_best_move = Some(top_lines[0].mv.clone());
                    committed_pv = top_lines[0].pv.clone();
                    committed_top_lines = top_lines;
                    break;
                } else {
                    break;
                }
            }
        }

        // Reconstruct leaf position at the end of the principal variation for TD-Leaf training.
        let mut leaf_position = pos.clone();
        for mv in &committed_pv {
            leaf_position.play_unchecked(mv);
        }

        SearchResult {
            best_move: committed_best_move,
            score_cp: committed_score,
            depth: committed_depth,
            seldepth: committed_seldepth.max(committed_depth),
            nodes: self.nodes,
            pv: committed_pv,
            top_lines: committed_top_lines,
            leaf_position,
        }
    }

    #[inline]
    fn static_eval_at(
        &mut self,
        acc_ply: usize,
        pos: &Chess,
        model: &MiniNnue,
        style: EngineStyle,
    ) -> i32 {
        if let Some(matched) = recognize_known_win(pos) {
            return matched.score_for_stm(pos.turn(), 0);
        }
        let (material_cp, dominant_cp) = material_and_dominant_eval_cp(pos);
        let residual_cp = self.acc_stack.evaluate_residual_cp_at_clamped(
            acc_ply,
            pos,
            model,
            self.nnue_clamp_cp as f32,
        );
        let scaled_dominant_cp = style.scale_dominant_cp(dominant_cp);
        (material_cp + residual_cp + scaled_dominant_cp)
            .clamp(-NORMAL_EVAL_MAX_CP, NORMAL_EVAL_MAX_CP)
    }

    #[inline(always)]
    fn draw_score(&self, pos: &Chess, style: EngineStyle) -> i32 {
        style.dynamic_draw_score_cp(pos, self.root_color, self.root_eval_cp)
    }

    /// Out-of-line ProbCut helper (`depth >= 6`, non-PV) so its `MoveList` + `pc_scored`
    /// (`~3.5 KB`) NEVER bloat `negamax`'s per-ply stack frame at shallow depths (1..5).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn try_probcut(
        &mut self,
        pos: &Chess,
        hash: u64,
        depth: u8,
        beta: i32,
        ply: usize,
        acc_ply: usize,
        extensions: u8,
        cut_node: bool,
        base_eval: i32,
        tt_entry: Option<TtEntry>,
        model: &MiniNnue,
        style: EngineStyle,
        history_hashes: &[u64],
    ) -> Option<i32> {
        let probcut_beta = (beta + 200).min(KNOWN_WIN_THRESHOLD - 100);
        if let Some(entry) = tt_entry {
            if entry.depth >= (depth as i8) - 3
                && entry.flag == TT_UPPER
                && score_from_tt(entry.score as i32, ply) < probcut_beta
            {
                return None;
            }
        }
        if !has_any_capture_or_promotion(pos) {
            return None;
        }
        let pc_moves = gen_legal_captures_and_promos(pos);
        let pc_see_thresh = (probcut_beta - base_eval).max(1);
        let mut pc_scored = [ScoredMoveMeta::default(); 256];
        let mut pc_count = 0usize;
        for (i, mv) in pc_moves.iter().enumerate() {
            if see_ge(pos, mv, pc_see_thresh) {
                pc_scored[pc_count] = ScoredMoveMeta {
                    index: i as u8,
                    flags: Default::default(),
                    encoded: encode_move(mv),
                    score: mvv_lva_score(mv),
                };
                pc_count += 1;
            }
        }
        let pc_depth = depth - 4;
        for i in 0..pc_count {
            let meta = pick_next(&mut pc_scored[..pc_count], i);
            let mv = &pc_moves[meta.index as usize];
            self.move_stack[ply] = PlyMove::from_move(mv);
            let child_acc = self.acc_stack.push_move(acc_ply, pos, mv, model);
            let mut next = pos.clone();
            next.play_unchecked(mv);

            let mut pc_score = -self.quiescence(
                &next,
                -probcut_beta,
                -probcut_beta + 1,
                ply + 1,
                child_acc,
                0,
                0,
                None,
                model,
                style,
            );
            if self.aborted {
                return Some(0);
            }
            if pc_score >= probcut_beta {
                pc_score = -self.negamax(
                    &next,
                    pc_depth,
                    -probcut_beta,
                    -probcut_beta + 1,
                    ply + 1,
                    child_acc,
                    extensions,
                    true,
                    !cut_node,
                    model,
                    style,
                    history_hashes,
                );
                if self.aborted {
                    return Some(0);
                }
            }
            if pc_score >= probcut_beta {
                self.tt.store(
                    hash,
                    meta.encoded,
                    pc_score,
                    (depth - 3) as i8,
                    TT_LOWER,
                    ply,
                );
                return Some(pc_score);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &Chess,
        mut depth: u8,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        acc_ply: usize,
        mut extensions: u8,
        allow_null: bool,
        cut_node: bool,
        model: &MiniNnue,
        style: EngineStyle,
        history_hashes: &[u64],
    ) -> i32 {
        let ply_u8 = ply as u8;
        if ply_u8 > self.seldepth {
            self.seldepth = ply_u8;
        }

        let excluded = self.excluded_move[ply];
        if excluded == NONE_MOVE {
            self.pv_len[ply] = ply;
        }

        if self.check_limits() {
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return self.static_eval_at(acc_ply, pos, model, style);
        }

        // Mate-distance pruning: always prefer the shortest mate and prune impossible mate windows.
        alpha = alpha.max(-MATE_SCORE + ply as i32);
        beta = beta.min(MATE_SCORE - ply as i32 - 1);
        if alpha >= beta {
            return alpha;
        }

        let in_check = pos.is_check();

        // Check Extension (+1 ply automatically on checked nodes, including sacrifice checks).
        if in_check && excluded == NONE_MOVE && extensions < MAX_EXTENSIONS && ply + 2 < MAX_PLY {
            depth = depth.saturating_add(1);
            extensions += 1;
        }

        let halfmoves = pos.halfmoves() as usize;

        // Draw detection: 50-move rule or insufficient material (O(1) fast-path before Zobrist).
        let board = pos.board();
        if halfmoves >= 100
            || ((board.pawns() | board.rooks() | board.queens()).is_empty()
                && pos.is_insufficient_material())
        {
            return self.draw_score(pos, style);
        }

        // Interior Node Recognizer (Pattern Hunt):
        if excluded == NONE_MOVE && !self.root_is_known_win && !in_check {
            if let Some(matched) = recognize_known_win(pos) {
                if halfmoves >= 4 {
                    let hash = position_hash(pos);
                    if self.is_repetition(hash, ply, halfmoves, history_hashes) {
                        return self.draw_score(pos, style);
                    }
                }
                self.nodes += 1;
                return matched.score_for_stm(pos.turn(), ply);
            }
        }

        // Horizon reached: drop into Quiescence Search BEFORE computing Zobrist hash when
        // halfmoves < 4 makes any repetition mathematically impossible!
        if depth == 0 {
            if halfmoves >= 4 {
                let hash = position_hash(pos);
                if self.is_repetition(hash, ply, halfmoves, history_hashes) {
                    return self.draw_score(pos, style);
                }
            }
            return self.quiescence(pos, alpha, beta, ply, acc_ply, 0, 0, None, model, style);
        }

        let hash = position_hash(pos);
        if excluded == NONE_MOVE
            && halfmoves >= 4
            && self.is_repetition(hash, ply, halfmoves, history_hashes)
        {
            return self.draw_score(pos, style);
        }

        self.nodes += 1;
        if excluded == NONE_MOVE {
            self.path_hashes[ply] = hash;
        }

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;

        // Transposition Table probe (skipped when running an excluded-move singular verification).
        let tt_entry = if excluded == NONE_MOVE {
            self.tt.probe(hash)
        } else {
            None
        };
        let mut tt_move = NONE_MOVE;
        if let Some(entry) = tt_entry {
            tt_move = entry.best_move;
            if !is_pv && entry.depth >= depth as i8 {
                let tt_score = score_from_tt(entry.score as i32, ply);
                match entry.flag {
                    TT_EXACT => return tt_score,
                    TT_LOWER if tt_score >= beta => return tt_score,
                    TT_UPPER if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }

        // Compute static evaluation, TT-refined eval, and `improving` flag (`raw_eval > prev_2ply_eval`).
        // Fast thanks to the lazy `i16` AVX2 incremental NNUE accumulator!
        let mut cached_eval: Option<i32> = None;
        let mut raw_static_eval: Option<i32> = None;
        let improving: bool;
        if in_check {
            if excluded == NONE_MOVE {
                self.static_eval_stack[ply] = EVAL_NONE;
            }
            improving = false;
        } else if excluded == NONE_MOVE {
            let raw_ev = self.static_eval_at(acc_ply, pos, model, style);
            self.static_eval_stack[ply] = raw_ev;
            raw_static_eval = Some(raw_ev);
            improving = if ply >= 2 && self.static_eval_stack[ply - 2] != EVAL_NONE {
                raw_ev > self.static_eval_stack[ply - 2]
            } else if ply >= 4 && self.static_eval_stack[ply - 4] != EVAL_NONE {
                raw_ev > self.static_eval_stack[ply - 4]
            } else {
                true
            };
            // Tighten static eval using TT bound when available (Stockfish standard).
            let mut refined = raw_ev;
            if let Some(entry) = tt_entry {
                let tt_sc = score_from_tt(entry.score as i32, ply);
                if tt_sc.abs() < KNOWN_WIN_THRESHOLD - 100 {
                    match entry.flag {
                        TT_EXACT => refined = tt_sc,
                        TT_LOWER if tt_sc > refined => refined = tt_sc,
                        TT_UPPER if tt_sc < refined => refined = tt_sc,
                        _ => {}
                    }
                }
            }
            cached_eval = Some(refined);
        } else {
            // Inside singular verification: reuse the static eval already computed at `ply`.
            let ev = self.static_eval_stack[ply];
            if ev != EVAL_NONE {
                cached_eval = Some(ev);
                raw_static_eval = Some(ev);
                improving = if ply >= 2 && self.static_eval_stack[ply - 2] != EVAL_NONE {
                    ev > self.static_eval_stack[ply - 2]
                } else {
                    true
                };
            } else {
                improving = false;
            }
        }

        // Safe non-PV static pruning (disabled during excluded-move singular search and near mate/known-win windows).
        let non_mate_window = alpha > -KNOWN_WIN_THRESHOLD && beta < KNOWN_WIN_THRESHOLD;
        let can_rfp = ply >= 2 && depth <= 7;
        let can_razor = ply >= 2 && depth <= 2;
        let can_nmp = allow_null && depth >= 3 && has_non_pawn_material(pos, pos.turn());

        if excluded == NONE_MOVE && !is_pv && !in_check && non_mate_window {
            if let Some(eval) = cached_eval {
                // Improving-aware Reverse Futility Pruning (ply >= 1, depth <= 7):
                let rfp_margin = if improving {
                    85 * (depth as i32)
                } else {
                    120 * (depth as i32)
                };
                if can_rfp && eval - rfp_margin >= beta {
                    return eval;
                }

                // Razoring at depth <= 2: verify via QSearch before pruning.
                let razor_margin = 220 + 180 * ((depth as i32) - 1);
                if can_razor && eval + razor_margin <= alpha {
                    let q = self.quiescence(
                        pos,
                        alpha,
                        alpha + 1,
                        ply,
                        acc_ply,
                        0,
                        0,
                        raw_static_eval,
                        model,
                        style,
                    );
                    if self.aborted {
                        return 0;
                    }
                    if q <= alpha {
                        return q;
                    }
                }

                // Null-Move Pruning (zero-cost accumulator reuse: passes same `acc_ply`!).
                if can_nmp && eval >= beta {
                    if let Ok(null_pos) = pos.clone().swap_turn() {
                        self.move_stack[ply] = PlyMove::NULL;
                        let eval_bonus = ((eval - beta) / 200).clamp(0, 3) as u8;
                        let r = 3 + (depth / 3) + eval_bonus;
                        let null_depth = depth.saturating_sub(1 + r);
                        let null_score = -self.negamax(
                            &null_pos,
                            null_depth,
                            -beta,
                            -beta + 1,
                            ply + 1,
                            acc_ply,
                            extensions,
                            false,
                            !cut_node,
                            model,
                            style,
                            history_hashes,
                        );
                        if self.aborted {
                            return 0;
                        }
                        if null_score >= beta {
                            return if null_score >= KNOWN_WIN_THRESHOLD {
                                beta
                            } else {
                                null_score
                            };
                        }
                    }
                }

                // ProbCut (depth >= 6, non-PV): delegated out-of-line so its stack arrays
                // never bloat `negamax`'s hot stack frame at depths 1..5.
                if depth >= 6 {
                    if let Some(pc_score) = self.try_probcut(
                        pos,
                        hash,
                        depth,
                        beta,
                        ply,
                        acc_ply,
                        extensions,
                        cut_node,
                        raw_static_eval.unwrap_or(eval),
                        tt_entry,
                        model,
                        style,
                        history_hashes,
                    ) {
                        return pc_score;
                    }
                }
            }
        }

        // Internal Iterative Reduction (IIR) when no TT move is available at high depth.
        if excluded == NONE_MOVE && depth >= 4 && tt_move == NONE_MOVE && !in_check {
            depth -= 1;
        }

        let stm = pos.turn();
        let prev_1 = if ply >= 1 {
            self.move_stack[ply - 1]
        } else {
            PlyMove::NULL
        };
        let prev_2 = if ply >= 2 {
            self.move_stack[ply - 2]
        } else {
            PlyMove::NULL
        };
        let prev_4 = if ply >= 4 {
            self.move_stack[ply - 4]
        } else {
            PlyMove::NULL
        };

        let mut best_score = -INF;
        let mut best_move = NONE_MOVE;
        let mut moves_searched = 0usize;

        // Track tried quiet and capture moves on the stack for history malus updates on cutoff.
        let mut failed_quiets = [QuietMoveKey::default(); MAX_FAILED_QUIETS];
        let mut failed_quiet_count = 0usize;
        let mut failed_captures = [CaptureMoveKey::default(); MAX_FAILED_CAPTURES];
        let mut failed_capture_count = 0usize;

        // TT-First Lazy MoveGen:
        // When `!in_check` and Singular Extension is not eligible, decode & verify the TT move
        // in O(1) (~15 ns) and search it BEFORE calling `pos.legal_moves()` (~194 ns) or
        // `score_all_moves()` (~230 ns). On every TT beta cutoff (~55-65% of cut nodes), both
        // move generation and scoring are skipped completely!
        let can_singular = ply > 0
            && depth >= 7
            && excluded == NONE_MOVE
            && extensions < MAX_SINGULAR_EXTENSIONS
            && ply + 2 < MAX_PLY
            && tt_entry
                .map(|entry| {
                    entry.depth >= (depth as i8) - 3
                        && entry.flag != TT_UPPER
                        && score_from_tt(entry.score as i32, ply).abs() < KNOWN_WIN_THRESHOLD - 100
                })
                .unwrap_or(false);

        let mut searched_tt_move = NONE_MOVE;
        if !in_check && !can_singular && tt_move != NONE_MOVE && tt_move != excluded {
            if let Some(mv) = decode_legal_tt_move(pos, tt_move) {
                let is_cap_or_promo = mv.is_capture() || mv.is_promotion();
                if excluded == NONE_MOVE {
                    self.pv_len[ply] = ply;
                }
                self.move_stack[ply] = PlyMove::from_move(&mv);
                let child_acc = self.acc_stack.push_move(acc_ply, pos, &mv, model);

                let mut next = pos.clone();
                next.play_unchecked(&mv);

                let child_depth = depth - 1;
                let child_cut = if is_pv { false } else { !cut_node };
                let score = -self.negamax(
                    &next,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    child_acc,
                    extensions,
                    true,
                    child_cut,
                    model,
                    style,
                    history_hashes,
                );
                if self.aborted {
                    return 0;
                }

                searched_tt_move = tt_move;
                moves_searched = 1;
                best_score = score;
                best_move = tt_move;

                if score > alpha {
                    alpha = score;
                    if excluded == NONE_MOVE {
                        self.update_pv(ply, tt_move);
                    }

                    if alpha >= beta {
                        if !is_cap_or_promo {
                            self.history.record_quiet_cutoff(
                                stm,
                                ply,
                                depth,
                                QuietMoveKey::from_move(&mv),
                                tt_move,
                                &[],
                                prev_1,
                                prev_2,
                                prev_4,
                            );
                        } else {
                            self.history.record_capture_cutoff(
                                stm,
                                depth,
                                CaptureMoveKey::from_move(&mv),
                                &[],
                            );
                        }
                        if excluded == NONE_MOVE {
                            self.tt
                                .store(hash, tt_move, best_score, depth as i8, TT_LOWER, ply);
                        }
                        return best_score;
                    }
                }

                if !is_cap_or_promo {
                    if failed_quiet_count < MAX_FAILED_QUIETS {
                        failed_quiets[failed_quiet_count] = QuietMoveKey::from_move(&mv);
                        failed_quiet_count += 1;
                    }
                } else if failed_capture_count < MAX_FAILED_CAPTURES {
                    failed_captures[failed_capture_count] = CaptureMoveKey::from_move(&mv);
                    failed_capture_count += 1;
                }
            }
        }

        let moves = pos.legal_moves();
        let move_count = moves.len();
        if move_count == 0 {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                self.draw_score(pos, style)
            };
        }

        // If lazy TT move was the ONLY legal move, skip scoring/loop completely.
        if searched_tt_move != NONE_MOVE && move_count == 1 {
            if excluded == NONE_MOVE {
                let flag = if best_score <= orig_alpha {
                    TT_UPPER
                } else if best_score >= beta {
                    TT_LOWER
                } else {
                    TT_EXACT
                };
                self.tt
                    .store(hash, best_move, best_score, depth as i8, flag, ply);
            }
            return best_score;
        }

        // Forced-Move Extension (+1 ply on single legal reply; combined with Check Extension = +2 ply!).
        if searched_tt_move == NONE_MOVE
            && excluded == NONE_MOVE
            && move_count == 1
            && extensions < MAX_EXTENSIONS
            && ply + 2 < MAX_PLY
        {
            depth = depth.saturating_add(1);
            extensions += 1;
        }

        // Locate TT move index in `moves` (to skip duplicate scoring/searching, or run Singular TT path).
        let mut tt_idx: Option<usize> = None;
        if tt_move != NONE_MOVE && tt_move != excluded {
            for (i, mv) in moves.iter().enumerate() {
                if encode_move(mv) == tt_move {
                    tt_idx = Some(i);
                    break;
                }
            }
        }

        if searched_tt_move == NONE_MOVE {
            if let Some(idx) = tt_idx {
                let mv = &moves[idx];
                let is_cap_or_promo = mv.is_capture() || mv.is_promotion();

                // Enhanced Safe Singular Extension (depth >= 7):
                // - Extends uniquely strong TT moves by +1 ply (+2 on sharply singular non-PV lines).
                // - Multi-Cut pruning when an alternative already beats beta on non-PV nodes.
                // - Gentle negative extension (-1) when TT move isn't singular on high-depth cut nodes.
                let mut tt_ext: u8 = 0;
                let mut tt_neg_ext: u8 = 0;
                if can_singular && move_count > 1 {
                    if let Some(entry) = tt_entry {
                        let tt_score = score_from_tt(entry.score as i32, ply);
                        let singular_beta =
                            (tt_score - 2 * (depth as i32)).max(-KNOWN_WIN_THRESHOLD + 100);
                        let singular_depth = (depth - 1) / 2;

                        self.excluded_move[ply] = tt_move;
                        let singular_score = self.negamax(
                            pos,
                            singular_depth,
                            singular_beta - 1,
                            singular_beta,
                            ply,
                            acc_ply,
                            extensions,
                            false,
                            cut_node,
                            model,
                            style,
                            history_hashes,
                        );
                        self.excluded_move[ply] = NONE_MOVE;

                        if self.aborted {
                            return 0;
                        }

                        if singular_score < singular_beta {
                            tt_ext = 1;
                            if !is_pv
                                && !in_check
                                && depth >= 9
                                && singular_score + 25 < singular_beta
                                && extensions + 2 <= MAX_SINGULAR_EXTENSIONS
                            {
                                tt_ext = 2;
                            }
                        } else if !is_pv && singular_beta >= beta {
                            // Multi-Cut: another move already exceeds beta without even playing TT move!
                            return singular_beta;
                        } else if !is_pv && !in_check && depth >= 8 && tt_score >= beta {
                            // Negative extension: TT move is not uniquely forcing on a likely cut node.
                            tt_neg_ext = 1;
                        }
                    }
                }

                if excluded == NONE_MOVE {
                    self.pv_len[ply] = ply;
                }
                self.move_stack[ply] = PlyMove::from_move(mv);
                let child_acc = self.acc_stack.push_move(acc_ply, pos, mv, model);

                let mut next = pos.clone();
                next.play_unchecked(mv);

                let child_depth = (depth - 1).saturating_add(tt_ext).saturating_sub(tt_neg_ext);
                let child_cut = if is_pv { false } else { !cut_node };
                let score = -self.negamax(
                    &next,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    child_acc,
                    extensions + tt_ext,
                    true,
                    child_cut,
                    model,
                    style,
                    history_hashes,
                );
                if self.aborted {
                    return 0;
                }

                searched_tt_move = tt_move;
                moves_searched = 1;
                best_score = score;
                best_move = tt_move;

                if score > alpha {
                    alpha = score;
                    if excluded == NONE_MOVE {
                        self.update_pv(ply, tt_move);
                    }

                    if alpha >= beta {
                        if !is_cap_or_promo {
                            self.history.record_quiet_cutoff(
                                stm,
                                ply,
                                depth,
                                QuietMoveKey::from_move(mv),
                                tt_move,
                                &[],
                                prev_1,
                                prev_2,
                                prev_4,
                            );
                        } else {
                            self.history.record_capture_cutoff(
                                stm,
                                depth,
                                CaptureMoveKey::from_move(mv),
                                &[],
                            );
                        }
                        if excluded == NONE_MOVE {
                            self.tt
                                .store(hash, tt_move, best_score, depth as i8, TT_LOWER, ply);
                        }
                        return best_score;
                    }
                }

                if !is_cap_or_promo {
                    if failed_quiet_count < MAX_FAILED_QUIETS {
                        failed_quiets[failed_quiet_count] = QuietMoveKey::from_move(mv);
                        failed_quiet_count += 1;
                    }
                } else if failed_capture_count < MAX_FAILED_CAPTURES {
                    failed_captures[failed_capture_count] = CaptureMoveKey::from_move(mv);
                    failed_capture_count += 1;
                }
            }
        }

        // Score remaining legal moves (skipping already-searched TT move) and pick incrementally
        // via selection sort (`pick_next`) so early cutoffs never sort remaining moves!
        let ctx = TacticalContext::new(pos);
        let killers = self.history.killers_at(ply);
        let countermove = self.history.countermove(stm, prev_1);
        let mut scored = [ScoredMoveMeta::default(); 256];
        let rem_count = score_all_moves(
            pos,
            &moves,
            tt_idx,
            tt_move,
            &ctx,
            &self.history,
            killers,
            countermove,
            prev_1,
            prev_2,
            prev_4,
            &mut scored,
        );

        let futility_eval = if !is_pv && !in_check && depth <= 5 && non_mate_window {
            cached_eval
        } else {
            None
        };

        // Improving-aware Late Move Pruning (LMP) up to depth 4.
        let lmp_limit = if !is_pv && !in_check && depth <= 4 && non_mate_window {
            let d = depth as usize;
            Some(if improving {
                4 + d * d
            } else {
                2 + (d * d) / 2
            })
        } else {
            None
        };

        let futility_step = if improving { 105 } else { 80 };

        for i in 0..rem_count {
            let meta = pick_next(&mut scored[..rem_count], i);
            let enc = meta.encoded;
            if enc == excluded || (searched_tt_move != NONE_MOVE && enc == searched_tt_move) {
                continue;
            }
            let mv = &moves[meta.index as usize];
            let is_capture_or_promo = mv.is_capture() || mv.is_promotion();
            let is_tactical = is_capture_or_promo || meta.flags.is_any();
            let base_r = lmr_reduction(depth, moves_searched.max(1));

            // Conservative improving-aware quiet pruning (LMP, Futility, History, Quiet SEE):
            // NEVER prunes captures, promotions, checks, knight forks, discovered attacks, pins,
            // killers, countermoves, or mate windows.
            if moves_searched > 0
                && !is_tactical
                && meta.score < SCORE_COUNTERMOVE
                && meta.score > SCORE_LOSING_CAPTURE
            {
                if let Some(limit) = lmp_limit {
                    if moves_searched >= limit {
                        continue;
                    }
                }
                if !is_pv && !in_check && depth <= 3 && non_mate_window {
                    if meta.score < -3_500 * (depth as i32) {
                        continue;
                    }
                }
                if let Some(ev) = futility_eval {
                    let lmr_d = depth.saturating_sub(base_r).max(1) as i32;
                    if ev + 100 + futility_step * lmr_d <= alpha {
                        continue;
                    }
                }
                if !is_pv && !in_check && depth <= 4 && non_mate_window {
                    let d = depth as i32;
                    if !see_ge(pos, mv, -25 * d * d) {
                        continue;
                    }
                }
            }

            // Non-checking losing-capture SEE pruning (`depth <= 6`, `SEE < -90 * depth`).
            if !is_pv
                && !in_check
                && depth <= 6
                && non_mate_window
                && moves_searched > 0
                && !meta.flags.is_check()
                && meta.score <= SCORE_LOSING_CAPTURE
            {
                if !see_ge(pos, mv, -90 * (depth as i32)) {
                    continue;
                }
            }

            self.move_stack[ply] = PlyMove::from_move(mv);
            let child_acc = self.acc_stack.push_move(acc_ply, pos, mv, model);

            let mut next = pos.clone();
            next.play_unchecked(mv);

            let child_depth = depth - 1;
            let score = if moves_searched == 0 {
                let first_cut = if is_pv { false } else { !cut_node };
                -self.negamax(
                    &next,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    child_acc,
                    extensions,
                    true,
                    first_cut,
                    model,
                    style,
                    history_hashes,
                )
            } else {
                // Smooth log-table LMR with Cut-Node, Improving, PV, and History modulation
                // (+ conservative losing-capture LMR). Never reduces checks or tactical motifs!
                let mut reduction = 0u8;
                if depth >= 2 && moves_searched >= 2 && !in_check && non_mate_window {
                    if !is_tactical && meta.score < SCORE_COUNTERMOVE {
                        let hist_adj = -(meta.score / 8_192).clamp(-2, 2);
                        let pv_adj = if is_pv { -1i32 } else { 0i32 };
                        let imp_adj = if !improving { 1i32 } else { 0i32 };
                        let cut_adj = if cut_node && !is_pv { 1i32 } else { 0i32 };
                        reduction = (base_r as i32 + hist_adj + pv_adj + imp_adj + cut_adj)
                            .clamp(0, (child_depth.saturating_sub(1)) as i32)
                            as u8;
                    } else if depth >= 3
                        && !meta.flags.is_check()
                        && meta.score <= SCORE_LOSING_CAPTURE
                    {
                        reduction = ((base_r / 2).max(1)).min(child_depth.saturating_sub(1));
                    }
                }

                // PVS zero-window scout (optionally LMR-reduced).
                let mut s = -self.negamax(
                    &next,
                    child_depth - reduction,
                    -(alpha + 1),
                    -alpha,
                    ply + 1,
                    child_acc,
                    extensions,
                    true,
                    true,
                    model,
                    style,
                    history_hashes,
                );

                // Re-search at full depth if reduced search beat alpha.
                if !self.aborted && reduction > 0 && s > alpha {
                    s = -self.negamax(
                        &next,
                        child_depth,
                        -(alpha + 1),
                        -alpha,
                        ply + 1,
                        child_acc,
                        extensions,
                        true,
                        !cut_node,
                        model,
                        style,
                        history_hashes,
                    );
                }

                // Full-window PV re-search if zero-window scout fell inside (alpha, beta).
                if !self.aborted && s > alpha && s < beta {
                    s = -self.negamax(
                        &next,
                        child_depth,
                        -beta,
                        -alpha,
                        ply + 1,
                        child_acc,
                        extensions,
                        true,
                        false,
                        model,
                        style,
                        history_hashes,
                    );
                }
                s
            };

            if self.aborted {
                return 0;
            }

            moves_searched += 1;

            if score > best_score {
                best_score = score;
                best_move = enc;

                if score > alpha {
                    alpha = score;
                    if excluded == NONE_MOVE {
                        self.update_pv(ply, enc);
                    }

                    if alpha >= beta {
                        if !is_capture_or_promo {
                            self.history.record_quiet_cutoff(
                                stm,
                                ply,
                                depth,
                                QuietMoveKey::from_move(mv),
                                enc,
                                &failed_quiets[..failed_quiet_count],
                                prev_1,
                                prev_2,
                                prev_4,
                            );
                            self.history.penalize_failed_captures(
                                stm,
                                depth,
                                &failed_captures[..failed_capture_count],
                            );
                        } else {
                            self.history.record_capture_cutoff(
                                stm,
                                depth,
                                CaptureMoveKey::from_move(mv),
                                &failed_captures[..failed_capture_count],
                            );
                        }
                        break;
                    }
                }
            }

            if !is_capture_or_promo {
                if failed_quiet_count < MAX_FAILED_QUIETS {
                    failed_quiets[failed_quiet_count] = QuietMoveKey::from_move(mv);
                    failed_quiet_count += 1;
                }
            } else if failed_capture_count < MAX_FAILED_CAPTURES {
                failed_captures[failed_capture_count] = CaptureMoveKey::from_move(mv);
                failed_capture_count += 1;
            }
        }

        if excluded == NONE_MOVE {
            let flag = if best_score <= orig_alpha {
                TT_UPPER
            } else if best_score >= beta {
                TT_LOWER
            } else {
                TT_EXACT
            };
            self.tt
                .store(hash, best_move, best_score, depth as i8, flag, ply);
        }

        best_score
    }

    /// Quiescence search resolving captures, promotions, and checks to eliminate the horizon effect.
    #[allow(clippy::too_many_arguments)]
    fn quiescence(
        &mut self,
        pos: &Chess,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        acc_ply: usize,
        q_ply: u8,
        q_checks: u8,
        known_eval: Option<i32>,
        model: &MiniNnue,
        style: EngineStyle,
    ) -> i32 {
        let ply_u8 = ply as u8;
        if ply_u8 > self.seldepth {
            self.seldepth = ply_u8;
        }
        self.pv_len[ply] = ply;
        self.nodes += 1;

        if self.check_limits() {
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return known_eval.unwrap_or_else(|| self.static_eval_at(acc_ply, pos, model, style));
        }

        // Mate-distance pruning in QSearch too.
        alpha = alpha.max(-MATE_SCORE + ply as i32);
        beta = beta.min(MATE_SCORE - ply as i32 - 1);
        if alpha >= beta {
            return alpha;
        }

        let board = pos.board();
        if pos.halfmoves() >= 100
            || ((board.pawns() | board.rooks() | board.queens()).is_empty()
                && pos.is_insufficient_material())
        {
            return self.draw_score(pos, style);
        }

        let in_check = pos.is_check();

        // In check: cannot stand pat; search all legal evasions (captures of checker first!).
        if in_check {
            let moves = pos.legal_moves();
            let move_count = moves.len();
            if move_count == 0 {
                return -MATE_SCORE + ply as i32;
            }
            if q_checks >= MAX_QSEARCH_CHECKS {
                return known_eval
                    .unwrap_or_else(|| self.static_eval_at(acc_ply, pos, model, style));
            }

            let mut scored = [ScoredMoveMeta::default(); 256];
            for (i, mv) in moves.iter().enumerate() {
                let s = if mv.is_capture() || mv.is_promotion() {
                    if see_ge(pos, mv, 0) {
                        SCORE_WINNING_CAPTURE + mvv_lva_score(mv) * 64
                    } else {
                        -10_000 + mvv_lva_score(mv)
                    }
                } else {
                    0
                };
                scored[i] = ScoredMoveMeta {
                    index: i as u8,
                    flags: Default::default(),
                    encoded: encode_move(mv),
                    score: s,
                };
            }

            let mut best = -INF;
            for i in 0..move_count {
                let meta = pick_next(&mut scored[..move_count], i);
                let mv = &moves[meta.index as usize];
                let enc = meta.encoded;

                let child_acc = self.acc_stack.push_move(acc_ply, pos, mv, model);
                let mut next = pos.clone();
                next.play_unchecked(mv);

                let score = -self.quiescence(
                    &next,
                    -beta,
                    -alpha,
                    ply + 1,
                    child_acc,
                    q_ply.saturating_add(1),
                    q_checks.saturating_add(1),
                    None,
                    model,
                    style,
                );
                if self.aborted {
                    return 0;
                }

                if score > best {
                    best = score;
                    if score > alpha {
                        alpha = score;
                        self.update_pv(ply, enc);
                        if alpha >= beta {
                            return best;
                        }
                    }
                }
            }

            return best;
        }

        // Not in check: check Interior Node Recognizer when a forced capture chain settles into
        // a guaranteed winning endgame pattern right inside Quiescence Search!
        if !self.root_is_known_win {
            if let Some(matched) = recognize_known_win(pos) {
                return matched.score_for_stm(pos.turn(), ply);
            }
        }

        // Not in check: examine checking moves at the main horizon (`q_ply == 0`) and on direct follow-ups.
        let include_checks = (q_ply == 0 || (q_checks == 1 && q_ply <= 2)) && q_checks < 2;
        let allow_delta = alpha > -KNOWN_WIN_THRESHOLD && beta < KNOWN_WIN_THRESHOLD;

        // Exact Lazy Stand-Pat / Big-Delta Fast Exit:
        // Since |nnue_residual| <= 220 cp and |scaled_dominant| <= 900 * dominant_scale,
        // a 4-ns `classical_material_cp` check can mathematically prove immediate beta cutoffs
        // or big-delta exits without running `dominant_eval` (135 ns) or NNUE!
        if known_eval.is_none() && allow_delta {
            let mat_cp = classical_material_cp(pos);
            let max_pos_cp = self.nnue_clamp_cp
                + (900.0 * style.dominant_scale()) as i32
                + 2;
            if mat_cp - max_pos_cp >= beta {
                return mat_cp - max_pos_cp;
            }
            if !include_checks && mat_cp + max_pos_cp + 1_050 < alpha {
                let stm = pos.turn();
                let seventh_rank = if stm == Color::White {
                    shakmaty::Bitboard::from(shakmaty::Rank::Seventh)
                } else {
                    shakmaty::Bitboard::from(shakmaty::Rank::Second)
                };
                if (board.pawns() & board.by_color(stm) & seventh_rank).is_empty() {
                    return alpha;
                }
            }
        }

        // Not in check: standing-pat evaluation FIRST (avoids movegen on immediate cutoffs).
        let stand_pat =
            known_eval.unwrap_or_else(|| self.static_eval_at(acc_ply, pos, model, style));
        if stand_pat >= beta {
            return stand_pat;
        }

        let mut best = stand_pat;
        if stand_pat > alpha {
            alpha = stand_pat;
        }

        // Big Delta Pruning when not generating checks.
        if !include_checks && allow_delta && stand_pat + 1_050 < alpha {
            let stm = pos.turn();
            let seventh_rank = if stm == Color::White {
                shakmaty::Bitboard::from(shakmaty::Rank::Seventh)
            } else {
                shakmaty::Bitboard::from(shakmaty::Rank::Second)
            };
            if (board.pawns() & board.by_color(stm) & seventh_rank).is_empty() {
                return best;
            }
        }

        // O(1) bitboard pre-filter: skip full `pos.legal_moves()` completely when no capture,
        // promotion, or (when enabled) check can possibly exist!
        let mut scored = [ScoredMoveMeta::default(); 256];
        let (moves, tactical_count) = if include_checks {
            let ctx = CheckContext::new(pos);
            if !ctx.has_any_tactical_or_check(pos) {
                return best;
            }
            let moves = pos.legal_moves();
            if moves.is_empty() {
                return self.draw_score(pos, style);
            }
            let tc = filter_and_score_qsearch_with_checks(
                pos,
                &moves,
                &ctx,
                stand_pat,
                alpha,
                allow_delta,
                &mut scored,
            );
            (moves, tc)
        } else {
            if !has_any_capture_or_promotion(pos) {
                return best;
            }
            // Fast pure-bitboard capture & promotion generator: skips ~35 quiet moves completely!
            let moves = gen_legal_captures_and_promos(pos);
            if moves.is_empty() {
                return best;
            }
            let tc = filter_and_score_qsearch_captures_only(
                pos,
                &moves,
                stand_pat,
                alpha,
                allow_delta,
                &mut scored,
            );
            (moves, tc)
        };

        for i in 0..tactical_count {
            let meta = pick_next(&mut scored[..tactical_count], i);
            let mv = &moves[meta.index as usize];
            let enc = meta.encoded;

            let child_acc = self.acc_stack.push_move(acc_ply, pos, mv, model);
            let mut next = pos.clone();
            next.play_unchecked(mv);

            let score = -self.quiescence(
                &next,
                -beta,
                -alpha,
                ply + 1,
                child_acc,
                q_ply.saturating_add(1),
                q_checks,
                None,
                model,
                style,
            );
            if self.aborted {
                return 0;
            }

            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    self.update_pv(ply, enc);
                    if alpha >= beta {
                        return best;
                    }
                }
            }
        }

        best
    }

    #[inline(always)]
    fn update_pv(&mut self, ply: usize, mv: u16) {
        self.pv_table[ply][ply] = mv;
        let next_ply = ply + 1;
        let child_len = if next_ply < MAX_PLY {
            self.pv_len[next_ply]
        } else {
            next_ply
        };
        let copy_end = child_len.min(MAX_PLY);
        for i in next_ply..copy_end {
            self.pv_table[ply][i] = self.pv_table[next_ply][i];
        }
        self.pv_len[ply] = copy_end.max(next_ply);
    }

    #[inline(always)]
    fn is_repetition(
        &self,
        hash: u64,
        ply: usize,
        halfmoves: usize,
        history_hashes: &[u64],
    ) -> bool {
        // Scan backwards by 2 plies (same side to move), bounded by the 50-move reversible clock.
        let min_ply = ply.saturating_sub(halfmoves);
        let mut i = ply;
        while i >= min_ply + 2 {
            i -= 2;
            if self.path_hashes[i] == hash {
                return true;
            }
        }

        // Only check prior game history when the reversible window reaches back to root.
        if halfmoves >= ply && !history_hashes.is_empty() {
            let lookback = (halfmoves - ply + 1).min(history_hashes.len());
            let start = history_hashes.len() - lookback;
            for &h in &history_hashes[start..] {
                if h == hash {
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    fn check_limits(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if let Some(limit) = self.max_nodes {
            if self.nodes >= limit {
                self.aborted = true;
                return true;
            }
        }
        // Amortize OS clock & atomic stop-flag checks every 2048 nodes.
        if (self.nodes & 2047) == 0 {
            if let Some(ms) = self.max_time_ms {
                if self.start_time.elapsed().as_millis() as u64 >= ms {
                    self.aborted = true;
                    return true;
                }
            }
            if let Some(ref flag) = self.stop_flag {
                if flag.load(Ordering::Relaxed) {
                    self.aborted = true;
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn should_stop_now(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if let Some(limit) = self.max_nodes {
            if self.nodes >= limit {
                self.aborted = true;
                return true;
            }
        }
        if let Some(ms) = self.max_time_ms {
            if self.start_time.elapsed().as_millis() as u64 >= ms {
                self.aborted = true;
                return true;
            }
        }
        if let Some(ref flag) = self.stop_flag {
            if flag.load(Ordering::Relaxed) {
                self.aborted = true;
                return true;
            }
        }
        false
    }
}

struct RootMoveEntry {
    mv: Move,
    encoded: u16,
    sort_score: i32,
}

struct RootScoredLine {
    root_idx: usize,
    score: i32,
    pv_packed: Vec<u16>,
}

/// Compile-time `const` integer log approximation (`~64 * ln(n)`) for building `LMR_TABLE`
/// with zero runtime `OnceLock` or atomic overhead inside the search loop.
const fn approx_ln_64(n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    // `ln(n) = (msb + frac) * ln(2)`, where `64 * ln(2) ≈ 44.36`.
    let msb = (usize::BITS - 1 - n.leading_zeros()) as usize;
    let base = 1usize << msb;
    // Linear interpolation on `[2^msb, 2^(msb+1)]` scaled by 64.
    let frac_64 = ((n - base) * 64) / base;
    (msb * 44) + (frac_64 * 44) / 64
}

const fn build_lmr_table() -> [[u8; 64]; 64] {
    let mut t = [[0u8; 64]; 64];
    let mut d = 1usize;
    while d < 64 {
        let ld = approx_ln_64(d);
        let mut m = 1usize;
        while m < 64 {
            let lm = approx_ln_64(m);
            // `0.75 + ln(d) * ln(m) / 2.25` in fixed point (`64*64*2.25 = 9216`).
            let r = (6_912 + ld * lm) / 9_216;
            let capped = if r < 1 {
                1
            } else if r >= d {
                d - 1
            } else {
                r
            };
            t[d][m] = capped as u8;
            m += 1;
        }
        d += 1;
    }
    t
}

/// Compile-time smooth logarithmic LMR table (`[depth][moves_searched]`).
const LMR_TABLE: [[u8; 64]; 64] = build_lmr_table();

/// O(1) zero-branch table lookup for Late Move Reductions (zero `OnceLock` overhead).
#[inline(always)]
fn lmr_reduction(depth: u8, moves_searched: usize) -> u8 {
    let d = (depth as usize).min(63);
    let m = moves_searched.min(63);
    LMR_TABLE[d][m]
}

/// Checks whether `side` has at least one non-pawn, non-king piece (zugzwang guard for NMP).
#[inline(always)]
fn has_non_pawn_material(pos: &Chess, side: Color) -> bool {
    let board = pos.board();
    let own = board.by_color(side);
    let non_pawn_king = board.knights() | board.bishops() | board.rooks() | board.queens();
    (own & non_pawn_king).any()
}

/// Computes nodes-per-second safely without division by zero.
#[inline(always)]
fn compute_nps(nodes: u64, elapsed_ms: u64) -> u64 {
    if elapsed_ms > 0 {
        nodes.saturating_mul(1000) / elapsed_ms
    } else {
        nodes.saturating_mul(1000)
    }
}

/// Computes combined static evaluation:
/// - Exact Mop-Up evaluation when already inside a recognized winning endgame (`KQvK`, `KRvK`, etc.).
/// - Otherwise: Classical material + smoothly bounded Mini-NNUE residual (`±220 cp`)
///   + `EngineStyle`-scaled O(1) Dominant Signature Eval, clamped strictly below `KNOWN_WIN_THRESHOLD`.
#[inline]
pub fn static_eval(pos: &Chess, model: &MiniNnue, style: EngineStyle) -> i32 {
    if let Some(matched) = recognize_known_win(pos) {
        return matched.score_for_stm(pos.turn(), 0);
    }
    let (material_cp, dominant_cp) = material_and_dominant_eval_cp(pos);
    let residual_cp = model.evaluate_residual_cp(pos);
    let scaled_dominant_cp = style.scale_dominant_cp(dominant_cp);
    (material_cp + residual_cp + scaled_dominant_cp)
        .clamp(-NORMAL_EVAL_MAX_CP, NORMAL_EVAL_MAX_CP)
}

fn decode_pv_line(root: &Chess, packed_pv: &[u16]) -> Vec<Move> {
    let mut pos = root.clone();
    let mut out = Vec::with_capacity(packed_pv.len());

    for &enc in packed_pv {
        if enc == NONE_MOVE {
            break;
        }
        let legal = pos.legal_moves();
        if let Some(mv) = legal.into_iter().find(|m| encode_move(m) == enc) {
            pos.play_unchecked(&mv);
            out.push(mv);
        } else {
            break;
        }
    }
    out
}

/// Unused Role import guard (kept minimal).
#[allow(dead_code)]
const fn _role_check(_: Role) {}
