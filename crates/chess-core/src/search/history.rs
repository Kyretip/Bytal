// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-size, zero-per-node-allocation Move Ordering History tables:
//! - Killer moves (2 slots per ply)
//! - Countermoves (indexed by opponent's `[color][role][to_sq]`)
//! - Main Butterfly History (`[color][from][to]`)
//! - 1-ply, 2-ply, and 4-ply Continuation History tables (STM-canonical `[384][384]` each)
//!
//! All large tables are allocated once as fixed-length boxed slices inside `Searcher::new`
//! so `Searcher` never overflows small OS thread stacks and performs ZERO heap allocations
//! during search. All updates use gravity (saturating exponential moving average) so tables
//! stay self-bounded without requiring full-table sweeps between moves.

use shakmaty::{Color, Move, Role, Square};

use super::tactics::role_idx;
use super::tt::{encode_move, MAX_PLY, NONE_MOVE};

/// STM-canonical piece-to dimension: `6 piece roles * 64 squares = 384`.
pub const CONT_DIM: usize = 6 * 64;
const CONT_LEN: usize = CONT_DIM * CONT_DIM;

/// Capture history table size per side: `[piece: 6][to_sq: 64][captured_piece: 6] = 2304`.
pub const CAPTURE_HIST_SIDE_LEN: usize = 6 * 64 * 6;
const CAPTURE_HIST_LEN: usize = 2 * CAPTURE_HIST_SIDE_LEN;

/// Maximum magnitude for history & continuation history entries (gravity saturation cap).
pub const MAX_HISTORY_SCORE: i32 = 16_384;

/// Compact `Copy` key for recording capture/promotion moves in Capture History without cloning `Move`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CaptureMoveKey {
    pub role_idx: u8,
    pub to: u8,
    pub captured_idx: u8,
}

impl CaptureMoveKey {
    #[inline(always)]
    pub fn from_move(mv: &Move) -> Self {
        let cap_role = mv.capture().or_else(|| mv.promotion()).unwrap_or(Role::Pawn);
        Self {
            role_idx: role_idx(mv.role()) as u8,
            to: usize::from(mv.to()) as u8,
            captured_idx: role_idx(cap_role) as u8,
        }
    }
}

/// Compact `Copy` key for recording quiet moves in history / continuation tables without cloning `Move`.
#[derive(Clone, Copy, Debug, Default)]
pub struct QuietMoveKey {
    pub from: u8,
    pub to: u8,
    pub role_idx: u8,
}

impl QuietMoveKey {
    #[inline(always)]
    pub fn from_move(mv: &Move) -> Self {
        let role = mv.promotion().unwrap_or_else(|| mv.role());
        Self {
            from: mv.from().map(usize::from).unwrap_or(0) as u8,
            to: usize::from(mv.to()) as u8,
            role_idx: role_idx(role) as u8,
        }
    }
}

/// Compact record of a move played on the search stack for continuation history lookup.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlyMove {
    pub role_idx: u8,
    pub to_sq: u8,
    pub encoded: u16,
    pub valid: bool,
}

impl PlyMove {
    pub const NULL: Self = Self {
        role_idx: 0,
        to_sq: 0,
        encoded: NONE_MOVE,
        valid: false,
    };

    #[inline(always)]
    pub fn from_move(mv: &Move) -> Self {
        let role = mv.promotion().unwrap_or_else(|| mv.role());
        Self {
            role_idx: role_idx(role) as u8,
            to_sq: usize::from(mv.to()) as u8,
            encoded: encode_move(mv),
            valid: true,
        }
    }
}

/// Computes the STM-canonical `[0..384)` piece-to index for continuation history.
///
/// When `stm == Color::Black`, squares are vertically flipped (`a1 <-> a8`) so both White
/// and Black share identical geometric continuation patterns.
#[inline(always)]
pub fn cont_index(role_i: usize, sq_idx: usize, stm: Color) -> usize {
    let mapped_sq = if stm == Color::Black {
        sq_idx ^ 56 // vertical rank flip: (7 - rank) * 8 + file
    } else {
        sq_idx
    };
    role_i * 64 + mapped_sq
}

/// Gravity (saturating EMA) update: prevents overflow and naturally decays stale entries
/// without needing O(N) table sweeps on every search call.
#[inline(always)]
fn update_gravity(slot: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE);
    let cur = *slot as i32;
    let next = cur + clamped - (cur * clamped.abs()) / MAX_HISTORY_SCORE;
    *slot = next.clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE) as i16;
}

/// Pre-sliced per-node continuation, butterfly & capture history view (computed ONCE per node
/// so move scoring touches only compact L1-friendly slices).
#[derive(Clone, Copy)]
pub struct NodeHistoryCtx<'a> {
    main: &'a [[i16; 64]; 64],
    capture: &'a [i16],
    c1: Option<&'a [i16]>,
    c2: Option<&'a [i16]>,
    c4: Option<&'a [i16]>,
    flip_mask: usize,
}

impl<'a> NodeHistoryCtx<'a> {
    #[inline(always)]
    pub fn quiet_score(&self, mv: &Move) -> i32 {
        let from = mv.from().map(usize::from).unwrap_or(0);
        let to = usize::from(mv.to());
        let mut score = self.main[from][to] as i32;

        let curr_role = role_idx(mv.promotion().unwrap_or_else(|| mv.role()));
        let curr_idx = curr_role * 64 + (to ^ self.flip_mask);

        if let Some(row) = self.c1 {
            score += row[curr_idx] as i32;
        }
        if let Some(row) = self.c2 {
            score += row[curr_idx] as i32;
        }
        if let Some(row) = self.c4 {
            score += (row[curr_idx] as i32) >> 1;
        }

        score
    }

    #[inline(always)]
    pub fn capture_score(&self, mv: &Move) -> i32 {
        let piece = role_idx(mv.role());
        let to = usize::from(mv.to());
        let cap = mv
            .capture()
            .or_else(|| mv.promotion())
            .map(role_idx)
            .unwrap_or(0);
        self.capture[(piece * 64 + to) * 6 + cap] as i32
    }
}

/// Fixed-size search history & move-context tables (zero heap allocation during search).
pub struct HistoryTables {
    /// Two killer quiet moves per ply.
    killers: [[u16; 2]; MAX_PLY],
    /// Countermove heuristic: best quiet refutation to opponent's `[opp_color][role][to_sq]`.
    countermoves: [[[u16; 64]; 6]; 2],
    /// Main butterfly history: `[stm][from][to]`.
    main_history: [[[i16; 64]; 64]; 2],
    /// Capture history: `[stm][piece][to_sq][captured_piece]` (flattened).
    capture_history: Box<[i16]>,
    /// 1-ply Continuation History (Countermove History): `[opp_prev_1][curr]`.
    cont_1ply: Box<[i16]>,
    /// 2-ply Continuation History (Follow-up History): `[our_prev_2][curr]`.
    cont_2ply: Box<[i16]>,
    /// 4-ply Continuation History (Deep Attack Continuity): `[our_prev_4][curr]`.
    cont_4ply: Box<[i16]>,
}

impl HistoryTables {
    /// Allocates all fixed-size history tables once. Uses `Vec::into_boxed_slice` to avoid
    /// large stack temporaries even in unoptimized debug builds.
    pub fn new() -> Self {
        Self {
            killers: [[NONE_MOVE; 2]; MAX_PLY],
            countermoves: [[[NONE_MOVE; 64]; 6]; 2],
            main_history: [[[0; 64]; 64]; 2],
            capture_history: vec![0i16; CAPTURE_HIST_LEN].into_boxed_slice(),
            cont_1ply: vec![0i16; CONT_LEN].into_boxed_slice(),
            cont_2ply: vec![0i16; CONT_LEN].into_boxed_slice(),
            cont_4ply: vec![0i16; CONT_LEN].into_boxed_slice(),
        }
    }

    /// Full reset (e.g. `ucinewgame` / `Searcher::clear`).
    pub fn clear(&mut self) {
        self.killers = [[NONE_MOVE; 2]; MAX_PLY];
        self.countermoves = [[[NONE_MOVE; 64]; 6]; 2];
        self.main_history = [[[0; 64]; 64]; 2];
        self.capture_history.fill(0);
        self.cont_1ply.fill(0);
        self.cont_2ply.fill(0);
        self.cont_4ply.fill(0);
    }

    /// Lightweight per-search/per-game preparation: clears killers and decays main & capture
    /// history (fast L1 sweep); continuation tables self-decay via gravity updates.
    pub fn prepare_search(&mut self) {
        self.killers = [[NONE_MOVE; 2]; MAX_PLY];
        for side in &mut self.main_history {
            for from in side.iter_mut() {
                for val in from.iter_mut() {
                    *val >>= 2;
                }
            }
        }
        for val in self.capture_history.iter_mut() {
            *val >>= 2;
        }
    }

    #[inline(always)]
    pub fn killers_at(&self, ply: usize) -> [u16; 2] {
        self.killers[ply]
    }

    #[inline(always)]
    pub fn countermove(&self, stm: Color, prev_1: PlyMove) -> u16 {
        if !prev_1.valid {
            return NONE_MOVE;
        }
        let opp_idx = usize::from(stm == Color::White); // !stm
        self.countermoves[opp_idx][prev_1.role_idx as usize][prev_1.to_sq as usize]
    }

    /// Builds a pre-sliced L1-cache-friendly node context for scoring all quiet moves at a node.
    #[inline(always)]
    pub fn node_ctx(
        &self,
        stm: Color,
        prev_1: PlyMove,
        prev_2: PlyMove,
        prev_4: PlyMove,
    ) -> NodeHistoryCtx<'_> {
        let stm_idx = usize::from(stm == Color::Black);
        let flip_mask = if stm == Color::Black { 56 } else { 0 };
        let c1 = if prev_1.valid {
            let p1 = (prev_1.role_idx as usize) * 64 + ((prev_1.to_sq as usize) ^ flip_mask);
            let start = p1 * CONT_DIM;
            Some(&self.cont_1ply[start..start + CONT_DIM])
        } else {
            None
        };
        let c2 = if prev_2.valid {
            let p2 = (prev_2.role_idx as usize) * 64 + ((prev_2.to_sq as usize) ^ flip_mask);
            let start = p2 * CONT_DIM;
            Some(&self.cont_2ply[start..start + CONT_DIM])
        } else {
            None
        };
        let c4 = if prev_4.valid {
            let p4 = (prev_4.role_idx as usize) * 64 + ((prev_4.to_sq as usize) ^ flip_mask);
            let start = p4 * CONT_DIM;
            Some(&self.cont_4ply[start..start + CONT_DIM])
        } else {
            None
        };

        let cap_start = stm_idx * CAPTURE_HIST_SIDE_LEN;
        NodeHistoryCtx {
            main: &self.main_history[stm_idx],
            capture: &self.capture_history[cap_start..cap_start + CAPTURE_HIST_SIDE_LEN],
            c1,
            c2,
            c4,
            flip_mask,
        }
    }

    /// Returns the combined quiet move ordering score from Main History + 1-ply, 2-ply,
    /// and 4-ply Continuation History.
    #[inline(always)]
    pub fn quiet_score(
        &self,
        stm: Color,
        mv: &Move,
        prev_1: PlyMove,
        prev_2: PlyMove,
        prev_4: PlyMove,
    ) -> i32 {
        let stm_idx = usize::from(stm == Color::Black);
        let from = mv.from().map(usize::from).unwrap_or(0);
        let to = usize::from(mv.to());
        let mut score = self.main_history[stm_idx][from][to] as i32;

        let curr_role = role_idx(mv.promotion().unwrap_or_else(|| mv.role()));
        let curr_idx = cont_index(curr_role, to, stm);

        if prev_1.valid {
            let p1 = cont_index(prev_1.role_idx as usize, prev_1.to_sq as usize, stm);
            score += self.cont_1ply[p1 * CONT_DIM + curr_idx] as i32;
        }
        if prev_2.valid {
            let p2 = cont_index(prev_2.role_idx as usize, prev_2.to_sq as usize, stm);
            score += self.cont_2ply[p2 * CONT_DIM + curr_idx] as i32;
        }
        if prev_4.valid {
            let p4 = cont_index(prev_4.role_idx as usize, prev_4.to_sq as usize, stm);
            // Weight 4-ply continuation at 0.5x so immediate 1-ply/2-ply patterns dominate.
            score += (self.cont_4ply[p4 * CONT_DIM + curr_idx] as i32) >> 1;
        }

        score
    }

    /// Queries an individual continuation table (primarily for unit tests / diagnostics).
    #[inline]
    pub fn continuation_entry(
        &self,
        ply_offset: u8,
        stm: Color,
        prev_role: Role,
        prev_to: Square,
        curr_role: Role,
        curr_to: Square,
    ) -> i16 {
        let p = cont_index(role_idx(prev_role), usize::from(prev_to), stm);
        let c = cont_index(role_idx(curr_role), usize::from(curr_to), stm);
        let flat = p * CONT_DIM + c;
        match ply_offset {
            1 => self.cont_1ply[flat],
            2 => self.cont_2ply[flat],
            4 => self.cont_4ply[flat],
            _ => 0,
        }
    }

    /// Updates killer slot, countermove, main history, and 1-ply/2-ply/4-ply continuation
    /// history on a quiet beta cutoff, applying a negative malus to previously tried quiet moves.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn record_quiet_cutoff(
        &mut self,
        stm: Color,
        ply: usize,
        depth: u8,
        best_key: QuietMoveKey,
        best_enc: u16,
        failed_quiets: &[QuietMoveKey],
        prev_1: PlyMove,
        prev_2: PlyMove,
        prev_4: PlyMove,
    ) {
        // 1. Killer slots (shift slot 0 -> slot 1 if distinct).
        if self.killers[ply][0] != best_enc {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = best_enc;
        }

        // 2. Countermove table.
        if prev_1.valid {
            let opp_idx = usize::from(stm == Color::White);
            self.countermoves[opp_idx][prev_1.role_idx as usize][prev_1.to_sq as usize] = best_enc;
        }

        let d = depth as i32;
        let bonus = (d * d * 32).min(4_096);

        // 3. Positive bonus for the cutoff move.
        self.update_quiet_stats(stm, best_key, bonus, prev_1, prev_2, prev_4);

        // 4. Negative malus for quiet moves searched before the cutoff move that failed low.
        let malus = -bonus;
        for &qkey in failed_quiets {
            self.update_quiet_stats(stm, qkey, malus, prev_1, prev_2, prev_4);
        }
    }

    #[inline(always)]
    fn update_quiet_stats(
        &mut self,
        stm: Color,
        qkey: QuietMoveKey,
        delta: i32,
        prev_1: PlyMove,
        prev_2: PlyMove,
        prev_4: PlyMove,
    ) {
        let stm_idx = usize::from(stm == Color::Black);
        let from = qkey.from as usize;
        let to = qkey.to as usize;
        update_gravity(&mut self.main_history[stm_idx][from][to], delta);

        let curr_idx = cont_index(qkey.role_idx as usize, to, stm);

        if prev_1.valid {
            let p1 = cont_index(prev_1.role_idx as usize, prev_1.to_sq as usize, stm);
            update_gravity(&mut self.cont_1ply[p1 * CONT_DIM + curr_idx], delta);
        }
        if prev_2.valid {
            let p2 = cont_index(prev_2.role_idx as usize, prev_2.to_sq as usize, stm);
            update_gravity(&mut self.cont_2ply[p2 * CONT_DIM + curr_idx], delta);
        }
        if prev_4.valid {
            let p4 = cont_index(prev_4.role_idx as usize, prev_4.to_sq as usize, stm);
            update_gravity(&mut self.cont_4ply[p4 * CONT_DIM + curr_idx], delta);
        }
    }

    /// Returns the capture history score for `mv` (`[stm][piece][to_sq][captured_piece]`).
    #[inline(always)]
    pub fn capture_score(&self, stm: Color, mv: &Move) -> i32 {
        let stm_idx = usize::from(stm == Color::Black);
        let piece = role_idx(mv.role());
        let to = usize::from(mv.to());
        let cap = mv
            .capture()
            .or_else(|| mv.promotion())
            .map(role_idx)
            .unwrap_or(0);
        let idx = stm_idx * CAPTURE_HIST_SIDE_LEN + (piece * 64 + to) * 6 + cap;
        self.capture_history[idx] as i32
    }

    /// Queries an individual capture history entry (for diagnostics and unit tests).
    #[inline]
    pub fn capture_entry(&self, stm: Color, piece: Role, to: Square, captured: Role) -> i16 {
        let stm_idx = usize::from(stm == Color::Black);
        let idx = stm_idx * CAPTURE_HIST_SIDE_LEN
            + (role_idx(piece) * 64 + usize::from(to)) * 6
            + role_idx(captured);
        self.capture_history[idx]
    }

    /// Records a capture/promotion beta cutoff with gravity bonus, applying negative malus to
    /// previously tried captures that failed low.
    #[inline]
    pub fn record_capture_cutoff(
        &mut self,
        stm: Color,
        depth: u8,
        best_cap: CaptureMoveKey,
        failed_captures: &[CaptureMoveKey],
    ) {
        let d = depth as i32;
        let bonus = (d * d * 32).min(4_096);
        self.update_capture_stat(stm, best_cap, bonus);
        let malus = -bonus;
        for &ckey in failed_captures {
            self.update_capture_stat(stm, ckey, malus);
        }
    }

    /// Penalizes previously tried captures that failed low when a quiet move causes a cutoff.
    #[inline]
    pub fn penalize_failed_captures(
        &mut self,
        stm: Color,
        depth: u8,
        failed_captures: &[CaptureMoveKey],
    ) {
        if failed_captures.is_empty() {
            return;
        }
        let d = depth as i32;
        let malus = -((d * d * 24).min(3_072));
        for &ckey in failed_captures {
            self.update_capture_stat(stm, ckey, malus);
        }
    }

    #[inline(always)]
    fn update_capture_stat(&mut self, stm: Color, ckey: CaptureMoveKey, delta: i32) {
        let stm_idx = usize::from(stm == Color::Black);
        let idx = stm_idx * CAPTURE_HIST_SIDE_LEN
            + ((ckey.role_idx as usize) * 64 + (ckey.to as usize)) * 6
            + (ckey.captured_idx as usize);
        update_gravity(&mut self.capture_history[idx], delta);
    }
}

impl Default for HistoryTables {
    fn default() -> Self {
        Self::new()
    }
}
