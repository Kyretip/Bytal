// SPDX-License-Identifier: GPL-3.0-or-later
//! Zero-allocation, bitboard-accelerated 5-tier Tactical Move Ordering:
//!
//! 1. Hash (TT) move
//! 2. Profitable captures (`SEE > 0`, MVV-LVA + SEE ordered) & safe promotions, then `SEE == 0` captures
//! 3. O(1) bitboard tactical moves: Checks (safe, discovered, and sacrifice checks),
//!    Knight forks, Discovered attacks, and Pin-creating moves
//! 4. Killer moves (slots 0 & 1) and Countermove
//! 5. Quiet moves ordered by Main History + 1-ply, 2-ply, 4-ply Continuation History
//! 6. Losing non-checking captures (`SEE < 0`)

use std::sync::OnceLock;

use shakmaty::{attacks, Bitboard, Board, Chess, Color, Move, MoveList, Position, Rank, Role, Square};

use crate::see::{piece_value_cp, see_ge};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_popcnt_bmi1() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("popcnt")
            && std::arch::is_x86_feature_detected!("bmi1")
    })
}

use super::history::{HistoryTables, NodeHistoryCtx, PlyMove};
use super::tactics::{CheckContext, TacticalContext, TacticalFlags};
use super::tt::{encode_move, NONE_MOVE};

// Strictly separated score bands for deterministic priority ordering.
pub const SCORE_TT: i32 = 10_000_000;
pub const SCORE_WINNING_CAPTURE: i32 = 6_000_000;
pub const SCORE_EQUAL_CAPTURE: i32 = 5_000_000;
pub const SCORE_TACTICAL_BASE: i32 = 2_600_000;
pub const SCORE_SAFE_CHECK_BONUS: i32 = 900_000;
pub const SCORE_DISCOVERED_CHECK_BONUS: i32 = 350_000;
pub const SCORE_KNIGHT_FORK_BONUS: i32 = 650_000;
pub const SCORE_DISCOVERED_ATTACK_BONUS: i32 = 450_000;
pub const SCORE_PIN_BONUS: i32 = 300_000;
pub const SCORE_SACRIFICE_CHECK: i32 = 2_350_000;
pub const SCORE_KILLER_0: i32 = 2_000_000;
pub const SCORE_KILLER_1: i32 = 1_900_000;
pub const SCORE_COUNTERMOVE: i32 = 1_800_000;
pub const SCORE_LOSING_CAPTURE: i32 = -2_000_000;

/// Compact per-move metadata computed during scoring (zero heap allocations).
#[derive(Clone, Copy, Default)]
pub struct ScoredMoveMeta {
    pub index: u8,
    pub flags: TacticalFlags,
    pub encoded: u16,
    pub score: i32,
}

#[inline(always)]
pub const fn mvv_lva_piece_order(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    }
}

/// Computes standard MVV-LVA priority score (Victim * 16 - Attacker + Promotion bonus).
#[inline(always)]
pub fn mvv_lva_score(mv: &Move) -> i32 {
    let mut s = 0;
    if let Some(victim) = mv.capture() {
        s += mvv_lva_piece_order(victim) * 16 - mvv_lva_piece_order(mv.role());
    }
    if let Some(promo) = mv.promotion() {
        s += mvv_lva_piece_order(promo) * 20;
    }
    s
}

/// Scores a single move using pre-sliced node history rows (hot path).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn score_move_fast(
    pos: &Chess,
    mv: &Move,
    enc: u16,
    tt_move: u16,
    ctx: &TacticalContext,
    hist_ctx: &NodeHistoryCtx<'_>,
    killers: [u16; 2],
    countermove: u16,
) -> (i32, TacticalFlags) {
    // Tier 1: Hash (TT) move.
    if enc == tt_move && tt_move != NONE_MOVE {
        return (SCORE_TT, ctx.classify(mv));
    }

    // Tier 2: Captures & Promotions (strictly partitioned by SEE, refined by MVV-LVA + Capture History).
    // Fast path: only tests `gives_check` (skipping fork/pin/DA bitboard checks on captures)
    // and tests `see_ge(0)` first so losing captures need at most ONE SEE call!
    if mv.is_capture() || mv.is_promotion() {
        let gives_check = ctx.gives_check(mv);
        let flags = if gives_check {
            TacticalFlags(TacticalFlags::CHECK)
        } else {
            TacticalFlags::empty()
        };
        let mvv = mvv_lva_score(mv);
        let cap_hist = hist_ctx.capture_score(mv);

        // O(1) trivial winning capture shortcut (victim strictly worth more than attacker or Queen promo).
        let trivial_win = mv.promotion() == Some(Role::Queen)
            || mv
                .capture()
                .map(|v| piece_value_cp(v) > piece_value_cp(mv.role()))
                .unwrap_or(false);

        if trivial_win || see_ge(pos, mv, 1) {
            let check_tiebreak = if gives_check { 25_000 } else { 0 };
            return (
                SCORE_WINNING_CAPTURE + mvv * 256 + (cap_hist >> 1) + check_tiebreak,
                flags,
            );
        }

        if see_ge(pos, mv, 0) {
            let check_tiebreak = if gives_check { 25_000 } else { 0 };
            return (
                SCORE_EQUAL_CAPTURE + mvv * 256 + (cap_hist >> 1) + check_tiebreak,
                flags,
            );
        }

        // SEE < 0 capture: if it delivers check (e.g., smothered-mate Queen sacrifice Qg8+!),
        // place it in Tier 3 (sacrifice checks) rather than burying it below quiet moves.
        if gives_check {
            return (SCORE_SACRIFICE_CHECK + (cap_hist >> 2), flags);
        }

        // Losing non-checking capture goes strictly below quiet moves (ordered by MVV-LVA + Capture History,
        // avoiding a redundant third full `see()` call!).
        return (SCORE_LOSING_CAPTURE + mvv * 32 + (cap_hist >> 2), flags);
    }

    let flags = ctx.classify(mv);

    // Tier 3: O(1) bitboard tactical quiet moves (Checks, Knight Forks, Discovered Attacks, Pins).
    if flags.is_any() {
        let is_safe = see_ge(pos, mv, 0);
        if is_safe {
            let mut bonus = SCORE_TACTICAL_BASE;
            if flags.is_check() {
                bonus += SCORE_SAFE_CHECK_BONUS;
            }
            if flags.is_discovered_check() {
                bonus += SCORE_DISCOVERED_CHECK_BONUS;
            }
            if flags.is_knight_fork() {
                bonus += SCORE_KNIGHT_FORK_BONUS;
            }
            if flags.is_discovered_attack() {
                bonus += SCORE_DISCOVERED_ATTACK_BONUS;
            }
            if flags.is_pin() {
                bonus += SCORE_PIN_BONUS;
            }
            return (bonus, flags);
        } else if flags.is_check() {
            let dc_bonus = if flags.is_discovered_check() { 50_000 } else { 0 };
            return (SCORE_SACRIFICE_CHECK + dc_bonus, flags);
        }
    }

    // Tier 4: Killer Moves & Countermove.
    if enc == killers[0] && killers[0] != NONE_MOVE {
        return (SCORE_KILLER_0, flags);
    }
    if enc == killers[1] && killers[1] != NONE_MOVE {
        return (SCORE_KILLER_1, flags);
    }
    if enc == countermove && countermove != NONE_MOVE {
        return (SCORE_COUNTERMOVE, flags);
    }

    // Tier 5: Quiet moves ordered by Main History + 1-ply, 2-ply, 4-ply Continuation History.
    let hist = hist_ctx.quiet_score(mv);
    (hist.clamp(-1_000_000, 1_000_000), flags)
}

/// Public convenience wrapper for scoring a single move according to the 5-tier tactical hierarchy.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn score_move(
    pos: &Chess,
    mv: &Move,
    enc: u16,
    tt_move: u16,
    ctx: &TacticalContext,
    history: &HistoryTables,
    killers: [u16; 2],
    countermove: u16,
    prev_1: PlyMove,
    prev_2: PlyMove,
    prev_4: PlyMove,
) -> (i32, TacticalFlags) {
    let hist_ctx = history.node_ctx(pos.turn(), prev_1, prev_2, prev_4);
    score_move_fast(pos, mv, enc, tt_move, ctx, &hist_ctx, killers, countermove)
}

/// Scores all legal moves into stack-allocated `out`, optionally skipping an already-searched
/// `skip_idx` (when the TT move was tried on the fast path).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn score_all_moves(
    pos: &Chess,
    moves: &MoveList,
    skip_idx: Option<usize>,
    tt_move: u16,
    ctx: &TacticalContext,
    history: &HistoryTables,
    killers: [u16; 2],
    countermove: u16,
    prev_1: PlyMove,
    prev_2: PlyMove,
    prev_4: PlyMove,
    out: &mut [ScoredMoveMeta; 256],
) -> usize {
    let hist_ctx = history.node_ctx(pos.turn(), prev_1, prev_2, prev_4);
    let mut count = 0usize;
    for (i, mv) in moves.iter().enumerate() {
        if Some(i) == skip_idx {
            continue;
        }
        let enc = encode_move(mv);
        let (score, flags) =
            score_move_fast(pos, mv, enc, tt_move, ctx, &hist_ctx, killers, countermove);
        out[count] = ScoredMoveMeta {
            index: i as u8,
            flags,
            encoded: enc,
            score,
        };
        count += 1;
    }
    count
}

/// Picks the next highest-scoring move via incremental selection sort (O(1) best-case on cutoffs).
#[inline(always)]
pub fn pick_next(items: &mut [ScoredMoveMeta], start: usize) -> ScoredMoveMeta {
    let mut best_idx = start;
    let mut best_score = items[start].score;
    for j in (start + 1)..items.len() {
        let s = items[j].score;
        if s > best_score {
            best_score = s;
            best_idx = j;
        }
    }
    if best_idx != start {
        items.swap(start, best_idx);
    }
    items[start]
}

/// Ultra-fast Quiescence tactical move filter when `include_checks == false` (captures & promotions only).
/// Zero `CheckContext` construction, delta-pruned BEFORE `see_ge(0)`.
#[inline]
pub fn filter_and_score_qsearch_captures_only(
    pos: &Chess,
    moves: &MoveList,
    stand_pat: i32,
    alpha: i32,
    allow_delta: bool,
    out: &mut [ScoredMoveMeta; 256],
) -> usize {
    let mut count = 0usize;

    for (i, mv) in moves.iter().enumerate() {
        if !mv.is_capture() && !mv.is_promotion() {
            continue;
        }

        // Delta prune hopeless non-promotion captures before running SEE.
        if allow_delta && !mv.is_promotion() {
            if let Some(victim) = mv.capture() {
                if stand_pat + piece_value_cp(victim) + 250 < alpha {
                    continue;
                }
            }
        }

        // Single O(1) threshold SEE check: prune `SEE < 0` captures immediately!
        if !see_ge(pos, mv, 0) {
            continue;
        }

        out[count] = ScoredMoveMeta {
            index: i as u8,
            flags: TacticalFlags::empty(),
            encoded: encode_move(mv),
            score: SCORE_WINNING_CAPTURE + mvv_lva_score(mv) * 64,
        };
        count += 1;
    }

    count
}

/// Quiescence tactical move filter when `include_checks == true`:
/// - Includes captures, promotions, AND all checking moves (including `SEE < 0` sacrifice checks!).
/// - Prunes `SEE < 0` non-checking captures using O(1) `see_ge(pos, mv, 0)`.
/// - Uses ultra-lean `CheckContext` (~10 ns) instead of full `TacticalContext`.
#[inline]
pub fn filter_and_score_qsearch_with_checks(
    pos: &Chess,
    moves: &MoveList,
    ctx: &CheckContext,
    stand_pat: i32,
    alpha: i32,
    allow_delta: bool,
    out: &mut [ScoredMoveMeta; 256],
) -> usize {
    let mut count = 0usize;

    for (i, mv) in moves.iter().enumerate() {
        let is_cap_or_promo = mv.is_capture() || mv.is_promotion();
        let gives_check = ctx.gives_check(mv);

        if !is_cap_or_promo && !gives_check {
            continue;
        }

        let score = if is_cap_or_promo {
            if !gives_check {
                if allow_delta && !mv.is_promotion() {
                    if let Some(victim) = mv.capture() {
                        if stand_pat + piece_value_cp(victim) + 250 < alpha {
                            continue;
                        }
                    }
                }
                if !see_ge(pos, mv, 0) {
                    continue;
                }
                SCORE_WINNING_CAPTURE + mvv_lva_score(mv) * 64
            } else if see_ge(pos, mv, 0) {
                SCORE_WINNING_CAPTURE + mvv_lva_score(mv) * 64 + 50_000
            } else {
                SCORE_SACRIFICE_CHECK
            }
        } else if see_ge(pos, mv, 0) {
            SCORE_TACTICAL_BASE + SCORE_SAFE_CHECK_BONUS
        } else {
            SCORE_SACRIFICE_CHECK
        };

        out[count] = ScoredMoveMeta {
            index: i as u8,
            flags: if gives_check {
                TacticalFlags(TacticalFlags::CHECK)
            } else {
                TacticalFlags::empty()
            },
            encoded: encode_move(mv),
            score,
        };
        count += 1;
    }

    count
}

/// O(1) attack test checking whether `sq` is attacked by `attacker_color` on `board` given
/// explicit occupancy `occ` (ignoring any piece currently standing on `sq`, which is being captured).
#[inline(always)]
fn is_square_attacked_for_king_capture(
    board: &Board,
    attacker_color: Color,
    sq: Square,
    occ_without_king: Bitboard,
) -> bool {
    let not_sq = !Bitboard::from_square(sq);
    let att_bb = board.by_color(attacker_color) & not_sq;
    if (attacks::pawn_attacks(!attacker_color, sq) & board.pawns() & att_bb).any() {
        return true;
    }
    if (attacks::knight_attacks(sq) & board.knights() & att_bb).any() {
        return true;
    }
    if (attacks::king_attacks(sq) & board.kings() & att_bb).any() {
        return true;
    }
    let diag = (board.bishops() | board.queens()) & att_bb;
    if (attacks::bishop_attacks(sq, occ_without_king) & diag).any() {
        return true;
    }
    let ortho = (board.rooks() | board.queens()) & att_bb;
    if (attacks::rook_attacks(sq, occ_without_king) & ortho).any() {
        return true;
    }
    false
}

/// Ultra-fast pure-bitboard generator of ALL legal captures, en passant captures, and pawn
/// promotions for a non-checked standard chess position (`!pos.is_check()`).
///
/// Avoids generating ~30–40 quiet moves and castling in `shakmaty::Position::legal_moves()`,
/// yielding a major NPS boost in Quiescence Search and ProbCut while remaining 100% exact
/// (handles pins, en-passant horizontal discovered-check pins, promotions, and king captures).
#[inline(always)]
fn gen_legal_captures_and_promos_impl(pos: &Chess) -> MoveList {
    let mut moves = MoveList::new();
    let board = pos.board();
    let us = pos.turn();
    let them = !us;
    let Some(king) = board.king_of(us) else {
        return moves;
    };

    let occupied = board.occupied();
    let us_bb = board.by_color(us);
    let enemy_bb = board.by_color(them);

    // 1. Compute absolute pin blockers on our king (O(1) magic bitboards).
    let enemy_ortho = (board.rooks() | board.queens()) & enemy_bb;
    let enemy_diag = (board.bishops() | board.queens()) & enemy_bb;
    let mut pinned = Bitboard::EMPTY;
    let snipers = (enemy_ortho & attacks::rook_attacks(king, Bitboard::EMPTY))
        | (enemy_diag & attacks::bishop_attacks(king, Bitboard::EMPTY));
    if snipers.any() {
        for sniper in snipers {
            let between = attacks::between(king, sniper) & occupied;
            if between.count() == 1 && (between & us_bb).any() {
                pinned |= between;
            }
        }
    }

    // 2. Pawns: captures, capture-promotions, and quiet promotions.
    let our_pawns = board.pawns() & us_bb;
    let promo_rank = if us == Color::White {
        Bitboard::from(Rank::Seventh)
    } else {
        Bitboard::from(Rank::Second)
    };
    let promo_pawns = our_pawns & promo_rank;
    let normal_pawns = our_pawns & !promo_rank;

    for from in normal_pawns {
        let is_pinned = pinned.contains(from);
        let caps = attacks::pawn_attacks(us, from) & enemy_bb;
        for to in caps {
            if is_pinned && !attacks::aligned(king, from, to) {
                continue;
            }
            if let Some(victim) = board.role_at(to) {
                moves.push(Move::Normal {
                    role: Role::Pawn,
                    from,
                    capture: Some(victim),
                    to,
                    promotion: None,
                });
            }
        }
    }

    if promo_pawns.any() {
        let push_delta: i32 = if us == Color::White { 8 } else { -8 };
        for from in promo_pawns {
            let is_pinned = pinned.contains(from);
            // Capture promotions.
            for to in attacks::pawn_attacks(us, from) & enemy_bb {
                if is_pinned && !attacks::aligned(king, from, to) {
                    continue;
                }
                if let Some(victim) = board.role_at(to) {
                    for promo in [Role::Queen, Role::Knight, Role::Rook, Role::Bishop] {
                        moves.push(Move::Normal {
                            role: Role::Pawn,
                            from,
                            capture: Some(victim),
                            to,
                            promotion: Some(promo),
                        });
                    }
                }
            }
            // Quiet promotions.
            if let Some(to) = from.offset(push_delta) {
                if !occupied.contains(to) && (!is_pinned || attacks::aligned(king, from, to)) {
                    for promo in [Role::Queen, Role::Knight, Role::Rook, Role::Bishop] {
                        moves.push(Move::Normal {
                            role: Role::Pawn,
                            from,
                            capture: None,
                            to,
                            promotion: Some(promo),
                        });
                    }
                }
            }
        }
    }

    // 3. En passant captures (with full horizontal/diagonal discovered-check legality test).
    if let Some(ep_sq) = pos.maybe_ep_square() {
        let ep_candidates = attacks::pawn_attacks(them, ep_sq) & our_pawns;
        for from in ep_candidates {
            let cap_sq = Square::from_coords(ep_sq.file(), from.rank());
            let occ_after = (occupied ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq))
                | Bitboard::from_square(ep_sq);
            let king_safe = (attacks::rook_attacks(king, occ_after) & enemy_ortho).is_empty()
                && (attacks::bishop_attacks(king, occ_after) & enemy_diag).is_empty();
            if king_safe {
                moves.push(Move::EnPassant { from, to: ep_sq });
            }
        }
    }

    // 4. Knights (pinned knights can never legally move).
    for from in board.knights() & us_bb & !pinned {
        for to in attacks::knight_attacks(from) & enemy_bb {
            if let Some(victim) = board.role_at(to) {
                moves.push(Move::Normal {
                    role: Role::Knight,
                    from,
                    capture: Some(victim),
                    to,
                    promotion: None,
                });
            }
        }
    }

    // 5. Bishops.
    for from in board.bishops() & us_bb {
        let is_pinned = pinned.contains(from);
        for to in attacks::bishop_attacks(from, occupied) & enemy_bb {
            if is_pinned && !attacks::aligned(king, from, to) {
                continue;
            }
            if let Some(victim) = board.role_at(to) {
                moves.push(Move::Normal {
                    role: Role::Bishop,
                    from,
                    capture: Some(victim),
                    to,
                    promotion: None,
                });
            }
        }
    }

    // 6. Rooks.
    for from in board.rooks() & us_bb {
        let is_pinned = pinned.contains(from);
        for to in attacks::rook_attacks(from, occupied) & enemy_bb {
            if is_pinned && !attacks::aligned(king, from, to) {
                continue;
            }
            if let Some(victim) = board.role_at(to) {
                moves.push(Move::Normal {
                    role: Role::Rook,
                    from,
                    capture: Some(victim),
                    to,
                    promotion: None,
                });
            }
        }
    }

    // 7. Queens.
    for from in board.queens() & us_bb {
        let is_pinned = pinned.contains(from);
        for to in attacks::queen_attacks(from, occupied) & enemy_bb {
            if is_pinned && !attacks::aligned(king, from, to) {
                continue;
            }
            if let Some(victim) = board.role_at(to) {
                moves.push(Move::Normal {
                    role: Role::Queen,
                    from,
                    capture: Some(victim),
                    to,
                    promotion: None,
                });
            }
        }
    }

    // 8. King captures (destination must not be attacked when our king vacates its square).
    let king_caps = attacks::king_attacks(king) & enemy_bb;
    if king_caps.any() {
        let occ_no_king = occupied ^ Bitboard::from_square(king);
        for to in king_caps {
            if !is_square_attacked_for_king_capture(board, them, to, occ_no_king) {
                if let Some(victim) = board.role_at(to) {
                    moves.push(Move::Normal {
                        role: Role::King,
                        from: king,
                        capture: Some(victim),
                        to,
                        promotion: None,
                    });
                }
            }
        }
    }

    moves
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt", enable = "bmi1")]
unsafe fn gen_legal_captures_and_promos_hw(pos: &Chess) -> MoveList {
    gen_legal_captures_and_promos_impl(pos)
}

/// Ultra-fast pure-bitboard generator of ALL legal captures, en passant captures, and pawn
/// promotions for a non-checked standard chess position (`!pos.is_check()`), hardware
/// `POPCNT`/`BMI1` dispatched with portable scalar fallback.
#[inline]
pub fn gen_legal_captures_and_promos(pos: &Chess) -> MoveList {
    #[cfg(target_arch = "x86_64")]
    {
        if has_popcnt_bmi1() {
            return unsafe { gen_legal_captures_and_promos_hw(pos) };
        }
    }
    gen_legal_captures_and_promos_impl(pos)
}
