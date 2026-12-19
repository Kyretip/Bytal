// SPDX-License-Identifier: GPL-3.0-or-later
//! O(1) Bitboard Interior Node Recognizer, Extensible Endgame Pattern Registry,
//! and Mop-Up Evaluation (`KQvK`, `KRvK`, `KRRvK`, `KBBvK`, Rule of the Square).
//!
//! Priority hierarchy in search:
//! `FORCED_MATE (30_000 - ply) > KNOWN_WIN_SCORE (20_000 + mop_up - ply) > NORMAL_EVAL ([-15_000, +15_000])`.
//!
//! Performance guarantee:
//! On >99% of middlegame/opening search nodes, `recognize_known_win` exits in ~2 CPU instructions
//! (`occ_count > 5 && non_pawn_pieces.any()`), preserving high NPS.

use shakmaty::{attacks, Bitboard, Board, Chess, Color, Position, Square};

/// Base score returned when a guaranteed winning endgame pattern is recognized.
/// Strictly below `MATE_THRESHOLD (29_000)` and strictly above clamped normal eval (`15_000`).
pub const KNOWN_WIN_SCORE: i32 = 20_000;

/// Threshold above which a score represents a guaranteed known winning pattern (or forced mate).
pub const KNOWN_WIN_THRESHOLD: i32 = 18_000;

/// Maximum magnitude of normal non-pattern static evaluation so it never overlaps `KNOWN_WIN_THRESHOLD`.
pub const NORMAL_EVAL_MAX_CP: i32 = 15_000;

/// Standard light-square bitboard mask (for opposite-colored bishop detection in `KBBvK`).
const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AAu64;
const DARK_SQUARES: u64 = !LIGHT_SQUARES;

/// Center Manhattan Distance table (`0` at d4/d5/e4/e5, `6` at corners a1/h1/a8/h8).
const CENTER_MANHATTAN_DIST: [i32; 64] = build_center_manhattan_table();

const fn build_center_manhattan_table() -> [i32; 64] {
    let mut table = [0i32; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq % 8) as i32;
        let r = (sq / 8) as i32;
        let df = if f < 3 {
            3 - f
        } else if f > 4 {
            f - 4
        } else {
            0
        };
        let dr = if r < 3 {
            3 - r
        } else if r > 4 {
            r - 4
        } else {
            0
        };
        table[sq] = df + dr;
        sq += 1;
    }
    table
}

/// Identifies a recognized guaranteed winning endgame pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndgamePatternKind {
    KQvK,
    KRvK,
    KRRvK,
    KBBvK,
    UnstoppablePassedPawn,
    /// Extension slot for custom/future patterns (e.g., `KPvK` critical squares, `KBNvK`).
    Custom(&'static str),
}

/// Result of an interior node endgame recognition check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndgameMatch {
    pub kind: EndgamePatternKind,
    pub winner: Color,
    /// Positive mop-up progress score (`0..=1_500`) from `winner`'s perspective.
    pub mop_up_cp: i32,
}

impl EndgameMatch {
    /// Converts the match into a signed score from the Side-to-Move (`stm`) perspective,
    /// preferring shorter paths (`- ply` for winner, `+ ply` for loser).
    #[inline(always)]
    pub fn score_for_stm(&self, stm: Color, ply: usize) -> i32 {
        let raw = KNOWN_WIN_SCORE + self.mop_up_cp.clamp(0, 1_500) - (ply as i32);
        if stm == self.winner {
            raw
        } else {
            -raw
        }
    }
}

/// Pure function signature for zero-allocation O(1) pattern recognizers in the registry.
pub type PatternMatcherFn = fn(&Chess) -> Option<EndgameMatch>;

/// Single entry in the extensible endgame pattern registry.
#[derive(Clone, Copy)]
pub struct EndgamePatternEntry {
    pub name: &'static str,
    pub kind: EndgamePatternKind,
    pub matcher: PatternMatcherFn,
}

/// Zero-allocation static pattern registry enabling future endgame patterns
/// (e.g., `KPvK` critical squares, `KBNvK`) to be added cleanly without touching search logic.
#[derive(Clone, Copy)]
pub struct EndgamePatternRegistry {
    entries: &'static [EndgamePatternEntry],
}

impl EndgamePatternRegistry {
    /// Creates a registry backed by a static slice of pattern entries.
    pub const fn from_slice(entries: &'static [EndgamePatternEntry]) -> Self {
        Self { entries }
    }

    /// Returns all registered pattern entries.
    #[inline(always)]
    pub const fn entries(&self) -> &'static [EndgamePatternEntry] {
        self.entries
    }

    /// Evaluates registered recognizers in order and returns the first guaranteed winning match.
    #[inline]
    pub fn recognize(&self, pos: &Chess) -> Option<EndgameMatch> {
        let board = pos.board();
        let occ_count = board.occupied().count();
        let non_pawn_pieces = board.knights() | board.bishops() | board.rooks() | board.queens();

        // Ultra-fast O(1) guard: skips >99% of opening/middlegame nodes in 2 CPU instructions.
        if occ_count > 5 && non_pawn_pieces.any() {
            return None;
        }

        // Near 50-move draw limit: decline guaranteed win cutoff so search handles exact draw clock.
        if pos.halfmoves() >= 90 {
            return None;
        }

        // If side to move is in check, let search detect immediate checkmate (`MATE_SCORE`) first.
        if pos.is_check() {
            return None;
        }

        for entry in self.entries {
            if let Some(m) = (entry.matcher)(pos) {
                return Some(m);
            }
        }
        None
    }
}

/// Built-in default pattern registry covering `KRRvK`, `KQvK`, `KRvK`, `KBBvK`,
/// and `UnstoppablePassedPawn` (Rule of the Square).
pub const DEFAULT_PATTERN_ENTRIES: &[EndgamePatternEntry] = &[
    EndgamePatternEntry {
        name: "KRRvK",
        kind: EndgamePatternKind::KRRvK,
        matcher: match_krr_v_k,
    },
    EndgamePatternEntry {
        name: "KQvK",
        kind: EndgamePatternKind::KQvK,
        matcher: match_kq_v_k,
    },
    EndgamePatternEntry {
        name: "KRvK",
        kind: EndgamePatternKind::KRvK,
        matcher: match_kr_v_k,
    },
    EndgamePatternEntry {
        name: "KBBvK",
        kind: EndgamePatternKind::KBBvK,
        matcher: match_kbb_v_k,
    },
    EndgamePatternEntry {
        name: "UnstoppablePassedPawn",
        kind: EndgamePatternKind::UnstoppablePassedPawn,
        matcher: match_rule_of_the_square,
    },
];

/// Global default zero-allocation endgame pattern registry.
pub const DEFAULT_PATTERN_REGISTRY: EndgamePatternRegistry =
    EndgamePatternRegistry::from_slice(DEFAULT_PATTERN_ENTRIES);

/// Fast O(1) entry point using [`DEFAULT_PATTERN_REGISTRY`].
#[inline(always)]
pub fn recognize_known_win(pos: &Chess) -> Option<EndgameMatch> {
    DEFAULT_PATTERN_REGISTRY.recognize(pos)
}

#[inline(always)]
fn manhattan_dist(a: Square, b: Square) -> i32 {
    let df = (i32::from(a.file()) - i32::from(b.file())).abs();
    let dr = (i32::from(a.rank()) - i32::from(b.rank())).abs();
    df + dr
}

#[inline(always)]
fn chebyshev_dist(a: Square, b: Square) -> i32 {
    let df = (i32::from(a.file()) - i32::from(b.file())).abs();
    let dr = (i32::from(a.rank()) - i32::from(b.rank())).abs();
    df.max(dr)
}

/// Computes all squares attacked by `side`, optionally excluding `ignore_sq` from ray occupancy
/// (used to compute exact X-ray coverage of squares around the enemy King).
#[inline]
fn all_attacks_of_side(board: &Board, side: Color, ignore_sq: Option<Square>) -> Bitboard {
    let side_bb = board.by_color(side);
    let mut occ = board.occupied();
    if let Some(sq) = ignore_sq {
        occ &= !Bitboard::from_square(sq);
    }

    let mut atk = Bitboard::EMPTY;

    let pawns = board.pawns() & side_bb;
    for sq in pawns {
        atk |= attacks::pawn_attacks(side, sq);
    }
    for sq in board.knights() & side_bb {
        atk |= attacks::knight_attacks(sq);
    }
    for sq in board.bishops() & side_bb {
        atk |= attacks::bishop_attacks(sq, occ);
    }
    for sq in board.rooks() & side_bb {
        atk |= attacks::rook_attacks(sq, occ);
    }
    for sq in board.queens() & side_bb {
        atk |= attacks::queen_attacks(sq, occ);
    }
    if let Some(k) = board.king_of(side) {
        atk |= attacks::king_attacks(k);
    }

    atk
}

/// Verifies that when `loser` (with bare King) is to move:
/// 1. `loser`'s King cannot immediately capture an undefended winning piece (unless `allow_one_loss`).
/// 2. `loser`'s King has at least one legal escape square (not stalemate!).
#[inline]
fn is_bare_king_pattern_safe(
    pos: &Chess,
    winner: Color,
    allow_one_loss: bool,
) -> bool {
    let loser = !winner;
    let board = pos.board();
    let Some(lose_king) = board.king_of(loser) else {
        return false;
    };
    let win_bb = board.by_color(winner);
    let win_king = board.king_of(winner);
    let win_pieces = win_bb & !win_king.map(Bitboard::from_square).unwrap_or(Bitboard::EMPTY);

    if pos.turn() == winner {
        return true;
    }

    // Loser is to move: check stalemate first via exact X-ray-aware attacks!
    let win_atk_xray = all_attacks_of_side(board, winner, Some(lose_king));
    let lk_moves = attacks::king_attacks(lose_king) & !win_atk_xray;
    if lk_moves.is_empty() {
        // Stalemate (not check, since caller ensured `!pos.is_check()`).
        return false;
    }

    // Check if loser's King can capture an undefended winning piece right now.
    let capturable = lk_moves & win_pieces;
    if capturable.is_empty() {
        return true;
    }

    // In `KRRvK` (`allow_one_loss = true`), losing 1 Rook still leaves `KRvK` (guaranteed win).
    allow_one_loss && win_pieces.count() >= 2
}

/// Fast O(1) Mop-Up evaluation driving the losing King to the edge/corner, bringing the winning
/// King close, and shrinking the Rook/Queen confinement box for crisp mate conversion without
/// 50-move draws or stalemates.
#[inline]
pub fn mop_up_eval(pos: &Chess, winner: Color) -> i32 {
    let board = pos.board();
    let loser = !winner;
    let (Some(win_k), Some(lose_k)) = (board.king_of(winner), board.king_of(loser)) else {
        return 0;
    };

    let cmd = CENTER_MANHATTAN_DIST[usize::from(lose_k)];
    let king_dist = manhattan_dist(win_k, lose_k);

    // Core Mop-Up: push enemy king to edge/corner + bring winning king closer.
    let mut bonus = cmd * 26 + (14 - king_dist) * 14;

    // Penalize stalemate-adjacent / zero-mobility traps? No, search handles stalemate via 0 score;
    // rewarding fewer safe squares (down to 1..2) actively hems the losing king into the corner.
    let win_atk = all_attacks_of_side(board, winner, Some(lose_k));
    let lk_safe = (attacks::king_attacks(lose_k) & !win_atk).count() as i32;
    bonus += (8 - lk_safe) * 10;

    // Rook / Queen confinement box area (dramatically speeds up `KRvK` and `KQvK` conversion).
    let win_bb = board.by_color(winner);
    let sliders = (board.queens() | board.rooks()) & win_bb;
    if let Some(sq) = sliders.first() {
        let kf = i32::from(lose_k.file());
        let kr = i32::from(lose_k.rank());
        let sf = i32::from(sq.file());
        let sr = i32::from(sq.rank());

        let width = if kf < sf {
            sf
        } else if kf > sf {
            7 - sf
        } else {
            8
        };
        let height = if kr < sr {
            sr
        } else if kr > sr {
            7 - sr
        } else {
            8
        };
        let box_area = (width * height).clamp(1, 64);
        bonus += (64 - box_area) * 4;
    }

    // Extra corner incentive when driving with two bishops (`KBBvK`).
    if (board.bishops() & win_bb).count() >= 2 && sliders.is_empty() {
        // Reward corners (cmd == 5 or 6) strongly for bishop pair checkmate.
        bonus += cmd * 16;
    }

    bonus.clamp(0, 1_450)
}

/// Helper: identifies `(winner, winner_piece_count)` when one side has ONLY a bare King.
#[inline(always)]
fn bare_king_winner(board: &Board) -> Option<(Color, usize)> {
    let w_cnt = board.by_color(Color::White).count();
    let b_cnt = board.by_color(Color::Black).count();
    if b_cnt == 1 && w_cnt >= 2 {
        Some((Color::White, w_cnt))
    } else if w_cnt == 1 && b_cnt >= 2 {
        Some((Color::Black, b_cnt))
    } else {
        None
    }
}

/// Recognizes `KRRvK` (2+ Rooks vs bare King, or Queen + extra piece vs bare King).
fn match_krr_v_k(pos: &Chess) -> Option<EndgameMatch> {
    let board = pos.board();
    let (winner, w_cnt) = bare_king_winner(board)?;
    if w_cnt < 3 {
        return None;
    }
    let win_bb = board.by_color(winner);
    let rooks = (board.rooks() & win_bb).count();
    let queens = (board.queens() & win_bb).count();

    if rooks >= 2 || (queens >= 1 && w_cnt >= 3) {
        if !is_bare_king_pattern_safe(pos, winner, true) {
            return None;
        }
        return Some(EndgameMatch {
            kind: EndgamePatternKind::KRRvK,
            winner,
            mop_up_cp: (mop_up_eval(pos, winner) + 320).min(1_500),
        });
    }
    None
}

/// Recognizes `KQvK` (King + Queen vs bare King).
fn match_kq_v_k(pos: &Chess) -> Option<EndgameMatch> {
    let board = pos.board();
    let (winner, w_cnt) = bare_king_winner(board)?;
    if w_cnt != 2 {
        return None;
    }
    let win_bb = board.by_color(winner);
    if (board.queens() & win_bb).count() == 1 {
        if !is_bare_king_pattern_safe(pos, winner, false) {
            return None;
        }
        return Some(EndgameMatch {
            kind: EndgamePatternKind::KQvK,
            winner,
            mop_up_cp: (mop_up_eval(pos, winner) + 220).min(1_500),
        });
    }
    None
}

/// Recognizes `KRvK` (King + Rook vs bare King).
fn match_kr_v_k(pos: &Chess) -> Option<EndgameMatch> {
    let board = pos.board();
    let (winner, w_cnt) = bare_king_winner(board)?;
    if w_cnt != 2 {
        return None;
    }
    let win_bb = board.by_color(winner);
    if (board.rooks() & win_bb).count() == 1 {
        if !is_bare_king_pattern_safe(pos, winner, false) {
            return None;
        }
        return Some(EndgameMatch {
            kind: EndgamePatternKind::KRvK,
            winner,
            mop_up_cp: (mop_up_eval(pos, winner) + 100).min(1_500),
        });
    }
    None
}

/// Recognizes `KBBvK` (King + opposite-colored Bishop pair vs bare King).
fn match_kbb_v_k(pos: &Chess) -> Option<EndgameMatch> {
    let board = pos.board();
    let (winner, w_cnt) = bare_king_winner(board)?;
    if w_cnt != 3 {
        return None;
    }
    let win_bb = board.by_color(winner);
    let bishops = board.bishops() & win_bb;
    if bishops.count() == 2
        && (bishops.0 & LIGHT_SQUARES) != 0
        && (bishops.0 & DARK_SQUARES) != 0
    {
        if !is_bare_king_pattern_safe(pos, winner, false) {
            return None;
        }
        return Some(EndgameMatch {
            kind: EndgamePatternKind::KBBvK,
            winner,
            mop_up_cp: (mop_up_eval(pos, winner) + 40).min(1_500),
        });
    }
    None
}

/// Computes the minimum ply-steps required for a pawn on `sq` to reach its promotion square
/// (accounting for the 2-step jump from the starting rank if unblocked).
#[inline(always)]
fn pawn_steps_to_promo(color: Color, sq: Square, occupied: Bitboard) -> Option<(i32, Square)> {
    let file = sq.file();
    let rank = usize::from(sq.rank());

    match color {
        Color::White => {
            // Check every square in front of the pawn along its file is completely empty.
            let mut r = rank + 1;
            while r <= 7 {
                let s = Square::from_coords(file, shakmaty::Rank::new(r as u32));
                if occupied.contains(s) {
                    return None;
                }
                r += 1;
            }
            let raw_steps = (7 - rank) as i32;
            let steps = if rank == 1 { raw_steps - 1 } else { raw_steps };
            Some((steps, Square::from_coords(file, shakmaty::Rank::Eighth)))
        }
        Color::Black => {
            let mut r = rank;
            while r > 0 {
                r -= 1;
                let s = Square::from_coords(file, shakmaty::Rank::new(r as u32));
                if occupied.contains(s) {
                    return None;
                }
            }
            let raw_steps = rank as i32;
            let steps = if rank == 6 { raw_steps - 1 } else { raw_steps };
            Some((steps, Square::from_coords(file, shakmaty::Rank::First)))
        }
    }
}

/// Recognizes **Unstoppable Passed Pawn (Rule of the Square)** in pure King + Pawn endgames:
/// when a side has a clear, unblocked passed pawn whose promotion square cannot be reached by
/// the enemy King in time (with tempo adjustment for side-to-move) and the opponent has no
/// counter-racing pawn.
fn match_rule_of_the_square(pos: &Chess) -> Option<EndgameMatch> {
    let board = pos.board();
    // Must be a pure King + Pawn endgame (zero minor/major pieces).
    if (board.knights() | board.bishops() | board.rooks() | board.queens()).any() {
        return None;
    }

    let pawns = board.pawns();
    if pawns.is_empty() {
        return None;
    }

    let occupied = board.occupied();
    let stm = pos.turn();

    for winner in [Color::White, Color::Black] {
        let loser = !winner;
        let Some(lose_k) = board.king_of(loser) else {
            continue;
        };
        let win_pawns = pawns & board.by_color(winner);
        if win_pawns.is_empty() {
            continue;
        }
        let lose_pawns = pawns & board.by_color(loser);

        // Compute fastest opponent pawn race distance (if opponent has any pawns).
        let mut fastest_loser_steps = 99i32;
        for lp in lose_pawns {
            let r = usize::from(lp.rank()) as i32;
            let raw = if loser == Color::White {
                if r == 1 { 5 } else { 7 - r }
            } else if r == 6 {
                5
            } else {
                r
            };
            if raw < fastest_loser_steps {
                fastest_loser_steps = raw;
            }
        }

        let mut best_unstoppable: Option<i32> = None;

        for sq in win_pawns {
            // Check passed-pawn status (no enemy pawn on adjacent or same files ahead).
            let file_idx = usize::from(sq.file());
            let rank_idx = usize::from(sq.rank());
            let mut has_enemy_blocker = false;
            for lp in lose_pawns {
                let lf = usize::from(lp.file());
                let lr = usize::from(lp.rank());
                let adjacent_file = lf.abs_diff(file_idx) <= 1;
                let ahead = if winner == Color::White {
                    lr > rank_idx
                } else {
                    lr < rank_idx
                };
                if adjacent_file && ahead {
                    has_enemy_blocker = true;
                    break;
                }
            }
            if has_enemy_blocker {
                continue;
            }

            let Some((steps, promo_sq)) = pawn_steps_to_promo(winner, sq, occupied) else {
                continue;
            };

            // Rule of the Square with side-to-move tempo adjustment.
            let king_dist = chebyshev_dist(lose_k, promo_sq);
            let tempo_penalty = i32::from(stm == loser);
            if steps + tempo_penalty >= king_dist {
                continue;
            }

            // Ensure loser cannot immediately capture the pawn if adjacent and undefended.
            if stm == loser && attacks::king_attacks(lose_k).contains(sq) {
                if board.attacks_to(sq, winner, occupied).is_empty() {
                    continue;
                }
            }

            // Ensure winner promotes with >= 2 full tempos to spare over any enemy pawn race.
            if lose_pawns.any() && steps + 2 > fastest_loser_steps {
                continue;
            }

            // If loser has bare king and is to move, ensure not stalemated.
            if lose_pawns.is_empty() && stm == loser {
                let win_atk = all_attacks_of_side(board, winner, Some(lose_k));
                if (attacks::king_attacks(lose_k) & !win_atk).is_empty() {
                    continue;
                }
            }

            let progress_bonus = (7 - steps).max(0) * 45;
            best_unstoppable = Some(best_unstoppable.map_or(progress_bonus, |b| b.max(progress_bonus)));
        }

        if let Some(prog) = best_unstoppable {
            return Some(EndgameMatch {
                kind: EndgamePatternKind::UnstoppablePassedPawn,
                winner,
                mop_up_cp: (mop_up_eval(pos, winner) / 2 + prog).min(1_500),
            });
        }
    }

    None
}
