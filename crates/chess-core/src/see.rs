// SPDX-License-Identifier: GPL-3.0-or-later
//! Bitboard-based Static Exchange Evaluation (SEE) with X-ray slider discovery
//! and O(1) short-circuiting threshold evaluation (`see_ge`).
//!
//! Zero heap allocations; evaluates the net centipawn material outcome of captures,
//! promotions, en passant, and quiet moves onto potentially attacked squares.

use shakmaty::{attacks, Bitboard, Board, Chess, Color, Move, Position, Role, Square};

/// Standard SEE / hybrid classical material values in centipawns.
pub const SEE_PAWN: i32 = 100;
pub const SEE_KNIGHT: i32 = 320;
pub const SEE_BISHOP: i32 = 330;
pub const SEE_ROOK: i32 = 500;
pub const SEE_QUEEN: i32 = 900;
pub const SEE_KING: i32 = 20_000;

/// Returns the standard centipawn value of a chess piece role.
#[inline(always)]
pub const fn piece_value_cp(role: Role) -> i32 {
    match role {
        Role::Pawn => SEE_PAWN,
        Role::Knight => SEE_KNIGHT,
        Role::Bishop => SEE_BISHOP,
        Role::Rook => SEE_ROOK,
        Role::Queen => SEE_QUEEN,
        Role::King => SEE_KING,
    }
}

/// Computes initial direct & X-ray attackers of both colors onto `to` given `ray_occ`
/// (which includes `to` and excludes `from` / en-passant victim) and `non_target_occ`.
#[inline(always)]
fn initial_attackers(
    board: &Board,
    to: Square,
    ray_occ: Bitboard,
    non_target_occ: Bitboard,
) -> Bitboard {
    let white_bb = board.by_color(Color::White);
    let black_bb = board.by_color(Color::Black);
    let pawns = board.pawns();
    let diag_sliders = board.bishops() | board.queens();
    let ortho_sliders = board.rooks() | board.queens();

    ((attacks::pawn_attacks(Color::Black, to) & white_bb & pawns)
        | (attacks::pawn_attacks(Color::White, to) & black_bb & pawns)
        | (attacks::knight_attacks(to) & board.knights())
        | (attacks::bishop_attacks(to, ray_occ) & diag_sliders)
        | (attacks::rook_attacks(to, ray_occ) & ortho_sliders)
        | (attacks::king_attacks(to) & board.kings()))
        & non_target_occ
}

/// Ultra-fast O(1) short-circuiting threshold SEE: returns `true` iff `see(pos, mv) >= threshold`.
///
/// Resolves ~80% of captures and quiet moves in a few integer instructions without
/// touching attack tables (e.g., `PxQ`, `NxQ`, quiet moves with `threshold > 0`, etc.).
#[inline]
pub fn see_ge(pos: &Chess, mv: &Move, threshold: i32) -> bool {
    if mv.is_castle() {
        return 0 >= threshold;
    }

    let Some(from) = mv.from() else {
        return 0 >= threshold;
    };

    let captured_val = mv.capture().map(piece_value_cp).unwrap_or(0);
    let promo_bonus = mv
        .promotion()
        .map(|p| piece_value_cp(p) - SEE_PAWN)
        .unwrap_or(0);

    // Even if opponent does not recapture at all, can we meet `threshold`?
    let mut swap = captured_val + promo_bonus - threshold;
    if swap < 0 {
        return false;
    }

    // Even if opponent captures our moving piece for free, do we still meet `threshold`?
    let moving_val = piece_value_cp(mv.promotion().unwrap_or_else(|| mv.role()));
    swap = moving_val - swap - 1;
    if swap < 0 {
        return true;
    }

    let to = mv.to();
    let us = pos.turn();
    let board = pos.board();

    let mut occupied = board.occupied() ^ Bitboard::from_square(from);
    if matches!(mv, Move::EnPassant { .. }) {
        let ep_sq = Square::from_coords(to.file(), from.rank());
        occupied ^= Bitboard::from_square(ep_sq);
    }

    let to_bb = Bitboard::from_square(to);
    let mut non_target_occ = occupied & !to_bb;
    let ray_occ = occupied | to_bb;

    let white_bb = board.by_color(Color::White);
    let black_bb = board.by_color(Color::Black);
    let pawns = board.pawns();
    let knights = board.knights();
    let bishops = board.bishops();
    let rooks = board.rooks();
    let queens = board.queens();
    let kings = board.kings();
    let diag_sliders = bishops | queens;
    let ortho_sliders = rooks | queens;

    let mut attackers = initial_attackers(board, to, ray_occ, non_target_occ);
    let mut side = !us;
    let mut res = true;

    loop {
        let (side_bb, opp_bb) = if side == Color::White {
            (white_bb, black_bb)
        } else {
            (black_bb, white_bb)
        };

        let side_attackers = attackers & side_bb;
        if side_attackers.is_empty() {
            break;
        }

        // Select the least valuable attacker for `side`.
        let (lva_role, lva_sq) = if let Some(sq) = (side_attackers & pawns).first() {
            (Role::Pawn, sq)
        } else if let Some(sq) = (side_attackers & knights).first() {
            (Role::Knight, sq)
        } else if let Some(sq) = (side_attackers & bishops).first() {
            (Role::Bishop, sq)
        } else if let Some(sq) = (side_attackers & rooks).first() {
            (Role::Rook, sq)
        } else if let Some(sq) = (side_attackers & queens).first() {
            (Role::Queen, sq)
        } else if let Some(sq) = (side_attackers & kings).first() {
            // King cannot recapture if the opponent still has any attacker on `to`.
            if (attackers & opp_bb).any() {
                break;
            }
            (Role::King, sq)
        } else {
            break;
        };

        res = !res;
        swap = piece_value_cp(lva_role) - 1 - swap;
        if swap < 0 {
            // Even if the opponent recaptures this attacker, `side` already wins the threshold.
            break;
        }

        let sq_bb = Bitboard::from_square(lva_sq);
        non_target_occ ^= sq_bb;
        attackers ^= sq_bb;

        let cur_ray_occ = non_target_occ | to_bb;
        match lva_role {
            Role::Pawn | Role::Bishop | Role::Queen => {
                let remaining_diag = diag_sliders & non_target_occ;
                if remaining_diag.any() {
                    attackers |= attacks::bishop_attacks(to, cur_ray_occ) & remaining_diag;
                }
            }
            _ => {}
        }
        match lva_role {
            Role::Rook | Role::Queen => {
                let remaining_ortho = ortho_sliders & non_target_occ;
                if remaining_ortho.any() {
                    attackers |= attacks::rook_attacks(to, cur_ray_occ) & remaining_ortho;
                }
            }
            _ => {}
        }

        side = !side;
    }

    res
}

/// Evaluates the exact net centipawn material balance of playing `mv` in `pos` assuming both
/// sides repeatedly capture on the destination square starting from the least valuable
/// attacker, accounting for X-ray sliders revealed along orthogonal and diagonal rays.
///
/// Works for captures, promotions, en passant, AND quiet moves (e.g., testing whether
/// a checking move drops the checking piece on an attacked square).
#[inline]
pub fn see(pos: &Chess, mv: &Move) -> i32 {
    if mv.is_castle() {
        return 0;
    }

    let Some(from) = mv.from() else {
        return 0;
    };
    let to = mv.to();
    let us = pos.turn();
    let board = pos.board();

    let mut gain = [0i32; 32];
    let mut d = 0usize;

    let captured_val = mv.capture().map(piece_value_cp).unwrap_or(0);
    let promo_bonus = mv
        .promotion()
        .map(|p| piece_value_cp(p) - SEE_PAWN)
        .unwrap_or(0);
    gain[0] = captured_val + promo_bonus;

    let mut current_piece_val = piece_value_cp(mv.promotion().unwrap_or_else(|| mv.role()));

    // Remove the moving piece from `from` (and captured en-passant pawn if applicable).
    let mut occupied = board.occupied() ^ Bitboard::from_square(from);
    if matches!(mv, Move::EnPassant { .. }) {
        let ep_sq = Square::from_coords(to.file(), from.rank());
        occupied ^= Bitboard::from_square(ep_sq);
    }

    let to_bb = Bitboard::from_square(to);
    let mut non_target_occ = occupied & !to_bb;
    let ray_occ = occupied | to_bb;

    let white_bb = board.by_color(Color::White);
    let black_bb = board.by_color(Color::Black);
    let pawns = board.pawns();
    let knights = board.knights();
    let bishops = board.bishops();
    let rooks = board.rooks();
    let queens = board.queens();
    let kings = board.kings();
    let diag_sliders = bishops | queens;
    let ortho_sliders = rooks | queens;

    let mut attackers = initial_attackers(board, to, ray_occ, non_target_occ);
    let mut side = !us;

    while d + 1 < gain.len() {
        let (side_bb, opp_bb) = if side == Color::White {
            (white_bb, black_bb)
        } else {
            (black_bb, white_bb)
        };
        let side_attackers = attackers & side_bb;
        if side_attackers.is_empty() {
            break;
        }

        // Pick the least valuable attacker for `side`.
        let (lva_role, lva_sq) = if let Some(sq) = (side_attackers & pawns).first() {
            (Role::Pawn, sq)
        } else if let Some(sq) = (side_attackers & knights).first() {
            (Role::Knight, sq)
        } else if let Some(sq) = (side_attackers & bishops).first() {
            (Role::Bishop, sq)
        } else if let Some(sq) = (side_attackers & rooks).first() {
            (Role::Rook, sq)
        } else if let Some(sq) = (side_attackers & queens).first() {
            (Role::Queen, sq)
        } else if let Some(sq) = (side_attackers & kings).first() {
            if (attackers & opp_bb).any() {
                break;
            }
            (Role::King, sq)
        } else {
            break;
        };

        d += 1;
        gain[d] = current_piece_val - gain[d - 1];
        current_piece_val = piece_value_cp(lva_role);

        // Remove the attacker from the board and uncover any X-ray sliders behind it.
        let sq_bb = Bitboard::from_square(lva_sq);
        non_target_occ ^= sq_bb;
        attackers ^= sq_bb;

        let cur_ray_occ = non_target_occ | to_bb;
        match lva_role {
            Role::Pawn | Role::Bishop | Role::Queen => {
                let remaining_diag = diag_sliders & non_target_occ;
                if remaining_diag.any() {
                    attackers |= attacks::bishop_attacks(to, cur_ray_occ) & remaining_diag;
                }
            }
            _ => {}
        }
        match lva_role {
            Role::Rook | Role::Queen => {
                let remaining_ortho = ortho_sliders & non_target_occ;
                if remaining_ortho.any() {
                    attackers |= attacks::rook_attacks(to, cur_ray_occ) & remaining_ortho;
                }
            }
            _ => {}
        }

        side = !side;
    }

    // Minimax backward propagation: each side may choose to stand pat instead of recapturing.
    while d > 0 {
        gain[d - 1] = -((-gain[d - 1]).max(gain[d]));
        d -= 1;
    }

    gain[0]
}

/// Fast bitboard check: returns `true` if a piece of `role` belonging to `us` on `sq`
/// is NOT hanging / en prise (neither attacked by a strictly cheaper enemy piece, nor
/// attacked while undefended by any friendly piece).
#[inline]
pub fn is_piece_safe(board: &Board, sq: Square, us: Color, role: Role) -> bool {
    let enemy = !us;
    let occupied = board.occupied();
    let enemy_attackers = board.attacks_to(sq, enemy, occupied);
    if enemy_attackers.is_empty() {
        return true;
    }

    let my_val = piece_value_cp(role);

    if (enemy_attackers & board.pawns()).any() && SEE_PAWN < my_val {
        return false;
    }
    if (enemy_attackers & board.knights()).any() && SEE_KNIGHT < my_val {
        return false;
    }
    if (enemy_attackers & board.bishops()).any() && SEE_BISHOP < my_val {
        return false;
    }
    if (enemy_attackers & board.rooks()).any() && SEE_ROOK < my_val {
        return false;
    }
    if (enemy_attackers & board.queens()).any() && SEE_QUEEN < my_val {
        return false;
    }

    board.attacks_to(sq, us, occupied).any()
}
