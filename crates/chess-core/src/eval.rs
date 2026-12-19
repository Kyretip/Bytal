// SPDX-License-Identifier: GPL-3.0-or-later
//! Ultra-fast O(1) Bitboard Signature Style Evaluation (`Dominant & Suffocating`).
//!
//! Adds lightweight, Negamax-antisymmetric, zero-allocation hybrid terms on top of Mini-NNUE:
//! 1. **Asymmetric Mobility (Lockdown / Suffocation)**: Concave safe-mobility curve that values
//!    restricting an opponent piece to 0, 1, or 2 safe squares ~2x–5x more than expanding an
//!    already-active friendly piece.
//! 2. **Pin & Tension Holding**: Rewards absolute (King) and relative (Queen) pins, with a strong
//!    pile-up bonus when additional friendly pieces attack the pinned piece.
//! 3. **Domino Effect (Initiative & King Ring Pressure)**: Rewards coordinated attacks on the
//!    8-square enemy king ring, open/semi-open files aimed at the king, and simultaneous
//!    multi-piece threats.
//! 4. **Anti-Simplification Under Attack**: Discourages equal-material Queen/active-piece trades
//!    while holding attacking initiative (always overridden by `KNOWN_WIN_SCORE` patterns).
//! 5. **Exponential Passed Pawns**: Compile-time bitboard masks awarding exponentially growing
//!    bonuses as passed pawns approach promotion.

use std::sync::OnceLock;

use shakmaty::{attacks, Bitboard, Board, Chess, Color, Position, Square};

use crate::see::{SEE_BISHOP, SEE_KNIGHT, SEE_PAWN, SEE_QUEEN, SEE_ROOK};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_popcnt_bmi1() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("popcnt")
            && std::arch::is_x86_feature_detected!("bmi1")
    })
}

const NOT_A: u64 = !0x0101_0101_0101_0101u64;
const NOT_H: u64 = !0x8080_8080_8080_8080u64;

/// File bitboard masks (`FILE_A .. FILE_H`).
const FILE_MASKS: [u64; 8] = [
    0x0101_0101_0101_0101,
    0x0202_0202_0202_0202,
    0x0404_0404_0404_0404,
    0x0808_0808_0808_0808,
    0x1010_1010_1010_1010,
    0x2020_2020_2020_2020,
    0x4040_4040_4040_4040,
    0x8080_8080_8080_8080,
];

/// Steep concave safe-mobility table per non-pawn piece (`0..=15` safe squares).
///
/// Marginal slope:
/// - Restricting an enemy piece from 4 -> 2 safe squares: `+11 cp` (`5.5 cp/sq`)
/// - Restricting an enemy piece from 2 -> 0 safe squares: `+22 cp` (`11 cp/sq`)
/// - Expanding an active piece from 5 -> 7 safe squares: `+4 cp` (`2 cp/sq`)
/// This achieves ~2x–5x asymmetric suffocation priority while preserving exact Negamax antisymmetry.
const SAFE_MOBILITY_CP: [i32; 16] = [
    -34, // 0 safe squares: completely locked / trapped
    -22, // 1 safe square: suffocated
    -12, // 2 safe squares: heavily cramped
    -5,  // 3 safe squares
    -1,  // 4 safe squares
    2,   // 5 safe squares
    4,   // 6 safe squares
    6,   // 7 safe squares
    7,   // 8 safe squares
    8,   // 9 safe squares
    9,   // 10 safe squares
    10,  // 11 safe squares
    11,  // 12 safe squares
    11,  // 13 safe squares
    12,  // 14 safe squares
    12,  // 15+ safe squares
];

/// Exponential passed-pawn bonus by relative rank (`0..=7`, where `6` is 1 step from promotion).
const PASSED_PAWN_RANK_CP: [i32; 8] = [0, 10, 18, 34, 64, 120, 220, 0];

/// Precomputed White passed-pawn front-span masks (`[sq]` = same + adjacent files strictly ahead).
const WHITE_PASSED_MASK: [u64; 64] = build_passed_masks(true);

/// Precomputed Black passed-pawn front-span masks.
const BLACK_PASSED_MASK: [u64; 64] = build_passed_masks(false);

const fn build_passed_masks(is_white: bool) -> [u64; 64] {
    let mut masks = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let f = sq % 8;
        let r = sq / 8;
        let mut file_band = FILE_MASKS[f];
        if f > 0 {
            file_band |= FILE_MASKS[f - 1];
        }
        if f < 7 {
            file_band |= FILE_MASKS[f + 1];
        }

        let mut rank_ahead = 0u64;
        if is_white {
            let mut rr = r + 1;
            while rr < 8 {
                rank_ahead |= 0xFFu64 << (rr * 8);
                rr += 1;
            }
        } else {
            let mut rr = 0usize;
            while rr < r {
                rank_ahead |= 0xFFu64 << (rr * 8);
                rr += 1;
            }
        }
        masks[sq] = file_band & rank_ahead;
        sq += 1;
    }
    masks
}

/// Hard cap for non-passed-pawn dominant style terms so positional bias never overrides material blunders.
pub const MAX_DOMINANT_STYLE_CP: i32 = 300;

/// Per-side single-pass bitboard evaluation metrics (stack-only, zero allocations).
#[derive(Clone, Copy, Debug, Default)]
pub struct SideDominantMetrics {
    pub mobility_cp: i32,
    pub trapped_pieces: i32,
    pub pin_tension_cp: i32,
    pub king_pressure_cp: i32,
    pub open_file_cp: i32,
    pub multi_threat_cp: i32,
    pub passed_pawn_cp: i32,
    pub initiative_score: i32,
    pub attacker_weight: i32,
    pub material_cp: i32,
    pub has_queen: bool,
}

/// Detailed breakdown of the dominant signature evaluation from Side-to-Move's perspective.
#[derive(Clone, Copy, Debug, Default)]
pub struct DominantEvalBreakdown {
    pub material_cp: i32,
    pub mobility_cp: i32,
    pub pin_tension_cp: i32,
    pub king_pressure_cp: i32,
    pub open_file_cp: i32,
    pub multi_threat_cp: i32,
    pub anti_simplification_cp: i32,
    pub passed_pawn_cp: i32,
    pub total_cp: i32,
}

#[inline(always)]
fn pawn_attacks_mask(pawns: Bitboard, color: Color) -> Bitboard {
    let p = pawns.0;
    if color == Color::White {
        Bitboard(((p & NOT_A) << 7) | ((p & NOT_H) << 9))
    } else {
        Bitboard(((p & NOT_H) >> 7) | ((p & NOT_A) >> 9))
    }
}

/// Computes all dominant-style bitboard metrics for one side in a single tight pass (~25 ns).
#[inline(always)]
fn evaluate_side(
    board: &Board,
    us: Color,
    enemy: Color,
    us_pawn_atk: Bitboard,
    enemy_pawn_atk: Bitboard,
    occupied: Bitboard,
    endgame_scale_num: i32, // 4 (opening) .. 7 (endgame), divided by 4
) -> SideDominantMetrics {
    let us_bb = board.by_color(us);
    let enemy_bb = board.by_color(enemy);
    let all_pawns = board.pawns();
    let us_pawns = all_pawns & us_bb;
    let enemy_pawns = all_pawns & enemy_bb;
    let mob_area = !us_bb & !enemy_pawn_atk;

    let enemy_king = board.king_of(enemy);
    let enemy_king_ring = enemy_king
        .map(attacks::king_attacks)
        .unwrap_or(Bitboard::EMPTY);
    let enemy_king_file = enemy_king.map(|k| usize::from(k.file())).unwrap_or(4);

    let mut all_piece_atk = Bitboard::EMPTY;
    let mut double_atk = Bitboard::EMPTY;

    let mut mobility_cp = 0i32;
    let mut trapped_pieces = 0i32;
    let mut ring_hits = 0i32;
    let mut ring_attackers = 0i32;
    let mut open_file_cp = 0i32;
    let mut attacker_weight = 0i32;
    let mut material_cp = (us_pawns.count() as i32) * SEE_PAWN;

    // Knights.
    for sq in board.knights() & us_bb {
        material_cp += SEE_KNIGHT;
        let atk = attacks::knight_attacks(sq);
        double_atk |= all_piece_atk & atk;
        all_piece_atk |= atk;

        let safe_mob = (atk & mob_area).count() as usize;
        mobility_cp += SAFE_MOBILITY_CP[safe_mob.min(15)];
        if safe_mob <= 2 {
            trapped_pieces += 1;
        }
        let rh = (atk & enemy_king_ring).count() as i32;
        if rh > 0 {
            ring_hits += rh * 2;
            ring_attackers += 1;
        }
        attacker_weight += 1;
    }

    // Bishops.
    let us_bishops = board.bishops() & us_bb;
    for sq in us_bishops {
        material_cp += SEE_BISHOP;
        let atk = attacks::bishop_attacks(sq, occupied);
        double_atk |= all_piece_atk & atk;
        all_piece_atk |= atk;

        let safe_mob = (atk & mob_area).count() as usize;
        mobility_cp += SAFE_MOBILITY_CP[safe_mob.min(15)];
        if safe_mob <= 2 {
            trapped_pieces += 1;
        }
        let rh = (atk & enemy_king_ring).count() as i32;
        if rh > 0 {
            ring_hits += rh * 2;
            ring_attackers += 1;
        }
        attacker_weight += 1;
    }

    // Rooks.
    let us_rooks = board.rooks() & us_bb;
    for sq in us_rooks {
        material_cp += SEE_ROOK;
        let atk = attacks::rook_attacks(sq, occupied);
        double_atk |= all_piece_atk & atk;
        all_piece_atk |= atk;

        let safe_mob = (atk & mob_area).count() as usize;
        mobility_cp += SAFE_MOBILITY_CP[safe_mob.min(15)];
        if safe_mob <= 2 {
            trapped_pieces += 1;
        }
        let rh = (atk & enemy_king_ring).count() as i32;
        if rh > 0 {
            ring_hits += rh * 3;
            ring_attackers += 1;
        }

        // Open / semi-open file bonus (stronger when aligned with or adjacent to enemy King).
        let f = usize::from(sq.file());
        let file_bb = Bitboard(FILE_MASKS[f]);
        if (file_bb & us_pawns).is_empty() {
            let king_adj = f.abs_diff(enemy_king_file) <= 1;
            if (file_bb & enemy_pawns).is_empty() {
                open_file_cp += if king_adj { 18 } else { 10 };
            } else {
                open_file_cp += if king_adj { 11 } else { 5 };
            }
        }
        attacker_weight += 2;
    }

    // Queens.
    let us_queens = board.queens() & us_bb;
    let has_queen = us_queens.any();
    for sq in us_queens {
        material_cp += SEE_QUEEN;
        let atk = attacks::queen_attacks(sq, occupied);
        double_atk |= all_piece_atk & atk;
        all_piece_atk |= atk;

        let safe_mob = (atk & mob_area).count() as usize;
        mobility_cp += SAFE_MOBILITY_CP[safe_mob.min(15)];
        if safe_mob <= 2 {
            trapped_pieces += 1;
        }
        let rh = (atk & enemy_king_ring).count() as i32;
        if rh > 0 {
            ring_hits += rh * 4;
            ring_attackers += 1;
        }
        attacker_weight += 3;
    }

    // Include pawn attacks in combined & double attack maps for pin pile-up and multi-threat checks.
    double_atk |= all_piece_atk & us_pawn_atk;
    let total_atk = all_piece_atk | us_pawn_atk;

    // 2. Pins & Tension Holding (King absolute pins + Queen relative pins + extra pile-up bonus).
    let mut pin_tension_cp = 0i32;
    let ortho_sliders = us_rooks | us_queens;
    let diag_sliders = us_bishops | us_queens;
    let enemy_non_pawn_king = enemy_bb & !(all_pawns | board.kings());

    if let Some(ek) = enemy_king {
        if (ortho_sliders | diag_sliders).any() {
            let snipers = (ortho_sliders & attacks::rook_attacks(ek, Bitboard::EMPTY))
                | (diag_sliders & attacks::bishop_attacks(ek, Bitboard::EMPTY));
            if snipers.any() {
                for sniper in snipers {
                    let between = attacks::between(ek, sniper) & occupied;
                    if between.count() == 1 && (between & enemy_bb).any() {
                        let is_piece = (between & enemy_non_pawn_king).any();
                        pin_tension_cp += if is_piece { 24 } else { 10 };
                        // Tension / Pile-up bonus: another friendly piece or pawn ALSO attacks the pinned piece!
                        if (double_atk & between).any() {
                            pin_tension_cp += if is_piece { 26 } else { 10 };
                        }
                    }
                }
            }
        }
    }

    // Relative pins against enemy Queen (Rook or Bishop pinning a minor/Rook to enemy Queen).
    if (us_rooks | us_bishops).any() {
        if let Some(eq) = (board.queens() & enemy_bb).first() {
            let rel_snipers = (us_rooks & attacks::rook_attacks(eq, Bitboard::EMPTY))
                | (us_bishops & attacks::bishop_attacks(eq, Bitboard::EMPTY));
            if rel_snipers.any() {
                let enemy_rel_targets = enemy_non_pawn_king & !board.queens();
                for sniper in rel_snipers {
                    let between = attacks::between(eq, sniper) & occupied;
                    if between.count() == 1 && (between & enemy_rel_targets).any() {
                        pin_tension_cp += 18;
                        if (double_atk & between).any() {
                            pin_tension_cp += 20;
                        }
                    }
                }
            }
        }
    }

    // 3. Domino Effect: Coordinated King Ring Pressure & Multi-Threats.
    let king_pressure_cp = if ring_attackers >= 2 {
        ring_hits * 4 + (ring_attackers - 1) * 12
    } else {
        ring_hits * 3
    };

    let threatened_pieces = (total_atk & enemy_non_pawn_king).count() as i32;
    let pawn_threats = (us_pawn_atk & enemy_non_pawn_king).count() as i32;
    let double_threats = (double_atk & enemy_non_pawn_king).count() as i32;
    let multi_threat_cp = if threatened_pieces >= 2 {
        (threatened_pieces - 1) * 8
    } else {
        0
    } + pawn_threats * 10
        + double_threats * 8;

    // 4. Exponential Passed Pawns (scaled higher in endgames).
    let mut passed_pawn_cp = 0i32;
    let passed_table = if us == Color::White {
        &WHITE_PASSED_MASK
    } else {
        &BLACK_PASSED_MASK
    };
    for sq in us_pawns {
        let sq_idx = usize::from(sq);
        if (Bitboard(passed_table[sq_idx]) & enemy_pawns).is_empty() {
            let rel_rank = if us == Color::White {
                usize::from(sq.rank())
            } else {
                7 - usize::from(sq.rank())
            };
            let mut bonus = PASSED_PAWN_RANK_CP[rel_rank];
            // Unblocked promotion step bonus.
            let front_idx = if us == Color::White {
                sq_idx + 8
            } else {
                sq_idx.saturating_sub(8)
            };
            if front_idx < 64 && !occupied.contains(Square::new(front_idx as u32)) {
                bonus += (rel_rank as i32) * 5;
            }
            passed_pawn_cp += (bonus * endgame_scale_num) / 4;
        }
    }

    let initiative_score = king_pressure_cp + pin_tension_cp + open_file_cp;

    SideDominantMetrics {
        mobility_cp,
        trapped_pieces,
        pin_tension_cp,
        king_pressure_cp,
        open_file_cp,
        multi_threat_cp,
        passed_pawn_cp,
        initiative_score,
        attacker_weight,
        material_cp,
        has_queen,
    }
}

/// Computes the full breakdown of the Signature Dominant & Suffocating evaluation
/// from the Side-to-Move's perspective.
#[inline(always)]
fn dominant_eval_breakdown_impl(pos: &Chess) -> DominantEvalBreakdown {
    let board = pos.board();
    let stm = pos.turn();
    let opp = !stm;
    let occupied = board.occupied();

    let stm_pawns = board.pawns() & board.by_color(stm);
    let opp_pawns = board.pawns() & board.by_color(opp);
    let stm_pawn_atk = pawn_attacks_mask(stm_pawns, stm);
    let opp_pawn_atk = pawn_attacks_mask(opp_pawns, opp);

    // Phase-based passed-pawn multiplier (`4` in full middlegame -> `7` in pure endgame).
    let non_pawn_count =
        (board.knights() | board.bishops() | board.rooks() | board.queens()).count() as i32;
    let endgame_scale_num = if non_pawn_count <= 2 {
        7
    } else if non_pawn_count <= 6 {
        6
    } else if non_pawn_count <= 10 {
        5
    } else {
        4
    };

    let us = evaluate_side(
        board,
        stm,
        opp,
        stm_pawn_atk,
        opp_pawn_atk,
        occupied,
        endgame_scale_num,
    );
    let them = evaluate_side(
        board,
        opp,
        stm,
        opp_pawn_atk,
        stm_pawn_atk,
        occupied,
        endgame_scale_num,
    );

    let mobility_cp = us.mobility_cp - them.mobility_cp;
    let pin_tension_cp = us.pin_tension_cp - them.pin_tension_cp;
    let king_pressure_cp = us.king_pressure_cp - them.king_pressure_cp;
    let open_file_cp = us.open_file_cp - them.open_file_cp;
    let multi_threat_cp = us.multi_threat_cp - them.multi_threat_cp;
    let passed_pawn_cp = us.passed_pawn_cp - them.passed_pawn_cp;

    // 5. Anti-Simplification Under Attack (equal material + clear attacking initiative).
    // Antisymmetric: attacking side wants to KEEP Queens & active pieces; defender wants to trade.
    let mat_diff = us.material_cp - them.material_cp;
    let mut anti_simplification_cp = 0i32;
    if mat_diff.abs() <= 200 {
        let init_diff = us.initiative_score - them.initiative_score;
        if init_diff >= 20 {
            let keep_bonus = (us.attacker_weight * 3 + if us.has_queen { 12 } else { 0 }).min(36);
            anti_simplification_cp = keep_bonus;
        } else if init_diff <= -20 {
            let keep_bonus =
                (them.attacker_weight * 3 + if them.has_queen { 12 } else { 0 }).min(36);
            anti_simplification_cp = -keep_bonus;
        }
    }

    let style_core = (mobility_cp
        + pin_tension_cp
        + king_pressure_cp
        + open_file_cp
        + multi_threat_cp
        + anti_simplification_cp)
        .clamp(-MAX_DOMINANT_STYLE_CP, MAX_DOMINANT_STYLE_CP);

    let total_cp = (style_core + passed_pawn_cp).clamp(-900, 900);

    DominantEvalBreakdown {
        material_cp: mat_diff,
        mobility_cp,
        pin_tension_cp,
        king_pressure_cp,
        open_file_cp,
        multi_threat_cp,
        anti_simplification_cp,
        passed_pawn_cp,
        total_cp,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt", enable = "bmi1")]
unsafe fn dominant_eval_breakdown_hw(pos: &Chess) -> DominantEvalBreakdown {
    dominant_eval_breakdown_impl(pos)
}

/// Computes the full breakdown of the Signature Dominant & Suffocating evaluation
/// from the Side-to-Move's perspective (hardware `POPCNT`/`BMI1` dispatched with scalar fallback).
#[inline]
pub fn dominant_eval_breakdown(pos: &Chess) -> DominantEvalBreakdown {
    #[cfg(target_arch = "x86_64")]
    {
        if has_popcnt_bmi1() {
            return unsafe { dominant_eval_breakdown_hw(pos) };
        }
    }
    dominant_eval_breakdown_impl(pos)
}

/// Hot-path O(1) bitboard dominant evaluation returning `(material_cp, dominant_cp)` in a single pass.
#[inline(always)]
pub fn material_and_dominant_eval_cp(pos: &Chess) -> (i32, i32) {
    let bd = dominant_eval_breakdown(pos);
    (bd.material_cp, bd.total_cp)
}

/// Hot-path O(1) bitboard dominant evaluation scalar in centipawns (STM perspective).
#[inline(always)]
pub fn dominant_eval_cp(pos: &Chess) -> i32 {
    dominant_eval_breakdown(pos).total_cp
}
