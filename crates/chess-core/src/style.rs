// SPDX-License-Identifier: GPL-3.0-or-later
//! Unified, zero-overhead personality layer (`EngineStyle`).
//!
//! Instead of recomputing redundant bitboard heuristics or calling `is_piece_safe`
//! at every leaf node, `EngineStyle` modulates:
//! 1. **Dominant Signature Scale (`dominant_scale`)**: Zero-cost scalar multiplier on
//!    [`crate::eval::dominant_eval_cp`]:
//!    `scale = 0.70 + 0.60 * aggression`
//!    (`0.00 -> 0.70x` calm, `0.20 -> 0.82x` positional sparring,
//!     `0.50 -> 1.00x` neutral baseline, `0.80 -> 1.18x` controlled dominant).
//! 2. **Soft Draw Contempt (`draw_score_cp`)**: Search-only draw aversion capped at
//!    `±35 cp` (`CONTEMPT_SCALE_CP = 35.0`) so the engine seeks winning chances without
//!    burning material to dodge equal positions.

use serde::{Deserialize, Serialize};
use shakmaty::{Chess, Color, Position};

/// Computes classical 0..=24 game phase (`N=1, B=1, R=2, Q=4`; 24 = opening, 0 = pure pawn endgame).
#[inline(always)]
pub fn game_phase_24(pos: &Chess) -> i32 {
    let b = pos.board();
    let p = (b.knights().count() as i32)
        + (b.bishops().count() as i32)
        + (b.rooks().count() as i32) * 2
        + (b.queens().count() as i32) * 4;
    p.min(24)
}

/// Soft centipawn scale for search-only draw contempt (`-contempt * 35 cp`).
/// At `contempt = 0.35`, draws evaluate at `-12 cp`; at `contempt = 0.50`, `-18 cp`;
/// at `contempt = 1.0`, `-35 cp` — preventing unsound sacrifices in equal positions.
pub const CONTEMPT_SCALE_CP: f32 = 35.0;

/// Base scalar applied to `dominant_eval_cp` at `aggression = 0.0`.
pub const DOMINANT_SCALE_MIN: f32 = 0.70;

/// Linear slope of the `dominant_eval_cp` multiplier across `aggression ∈ [0.0, 1.0]`.
pub const DOMINANT_SCALE_SPAN: f32 = 0.60;

/// Personality parameters modulating search evaluation balance and draw contempt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EngineStyle {
    /// Dominant-style intensity in `0.0..=1.0`.
    /// Maps linearly to `dominant_scale = 0.70 + 0.60 * aggression` (`0.50 -> 1.00x` neutral).
    pub aggression: f32,
    /// Search-only draw aversion in `-1.0..=1.0`.
    /// Positive values gently avoid draws (`-contempt * 35 cp`); negative values seek draws.
    pub contempt: f32,
}

impl Default for EngineStyle {
    fn default() -> Self {
        Self {
            aggression: 0.50,
            contempt: 0.0,
        }
    }
}

impl EngineStyle {
    /// Creates a new `EngineStyle`, clamping parameters to their valid ranges.
    #[inline]
    pub fn new(aggression: f32, contempt: f32) -> Self {
        Self {
            aggression: aggression.clamp(0.0, 1.0),
            contempt: contempt.clamp(-1.0, 1.0),
        }
    }

    /// Zero-cost scalar multiplier applied to `dominant_eval_cp`:
    /// `0.70 + 0.60 * aggression`.
    ///
    /// - `0.00` -> `0.70x` (calm / defensive)
    /// - `0.20` -> `0.82x` (positional sparring)
    /// - `0.50` -> `1.00x` (exact neutral dominant baseline)
    /// - `0.80` -> `1.18x` (controlled dominant pressure)
    /// - `1.00` -> `1.30x` (maximum dominant intensity)
    #[inline(always)]
    pub fn dominant_scale(self) -> f32 {
        DOMINANT_SCALE_MIN + DOMINANT_SCALE_SPAN * self.aggression.clamp(0.0, 1.0)
    }

    /// Applies [`Self::dominant_scale`] directly to a `dominant_eval_cp` value with zero
    /// additional bitboard work.
    #[inline(always)]
    pub fn scale_dominant_cp(self, dominant_cp: i32) -> i32 {
        ((dominant_cp as f32) * self.dominant_scale()).round() as i32
    }

    /// Base draw evaluation from the engine's own perspective: `-contempt * 35` cp.
    #[inline(always)]
    pub fn base_draw_score_cp(&self) -> i32 {
        -(self.contempt.clamp(-1.0, 1.0) * CONTEMPT_SCALE_CP).round() as i32
    }

    /// Draw score in centipawns from the current node's Side-to-Move (`stm`) Negamax perspective,
    /// relative to the search root's color (`root_color`).
    #[inline(always)]
    pub fn draw_score_cp(&self, stm: Color, root_color: Color) -> i32 {
        let base = self.base_draw_score_cp();
        if stm == root_color {
            base
        } else {
            -base
        }
    }

    /// Phase- and score-aware dynamic draw score from `pos.turn()`'s Negamax perspective:
    /// - When `contempt == 0.0` (default UCI `Contempt=0`), ALWAYS returns `0 cp` (zero distortion).
    /// - When `contempt > 0.0`, applies phase-weighted (`phase > 8`) and score-tapered
    ///   (`root_eval_cp > -40`) negative draw contempt so the engine keeps opening/middlegame
    ///   positions sharp when pressing, while tapering cleanly to `0 cp` in endgames (`phase <= 8`)
    ///   or when behind (`root_eval_cp <= -40`).
    /// - When `contempt < 0.0`, applies phase-weighted positive draw-seeking score.
    #[inline(always)]
    pub fn dynamic_draw_score_cp(&self, pos: &Chess, root_color: Color, root_eval_cp: i32) -> i32 {
        let c = self.contempt.clamp(-1.0, 1.0);
        if c == 0.0 {
            return 0;
        }
        let phase = game_phase_24(pos);
        if phase <= 8 {
            return 0;
        }
        let phase_frac = ((phase - 8) as f32) / 16.0; // (0.0, 1.0]

        let root_draw = if c < 0.0 {
            // Explicitly draw-seeking contempt: positive draw score scaled by phase.
            ((-c * CONTEMPT_SCALE_CP) * phase_frac).round() as i32
        } else if root_eval_cp <= -40 {
            // Behind guard: never refuse a draw when worse.
            0
        } else {
            let eval_factor = if root_eval_cp < 20 {
                ((root_eval_cp + 40) as f32) / 60.0
            } else {
                1.0
            };
            -((c * CONTEMPT_SCALE_CP * phase_frac * eval_factor).round() as i32)
        };

        if pos.turn() == root_color {
            root_draw
        } else {
            -root_draw
        }
    }
}
