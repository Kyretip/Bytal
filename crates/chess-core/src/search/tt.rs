// SPDX-License-Identifier: GPL-3.0-or-later
//! Cache-aligned Transposition Table (16 bytes/entry), compact move encoding,
//! mate-distance ply normalization, and Zobrist position hashing.

use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{attacks, Bitboard, Chess, Color, EnPassantMode, Move, Position, Role, Square};

use crate::endgame_patterns::KNOWN_WIN_THRESHOLD;

/// Default transposition table size in megabytes.
pub const DEFAULT_HASH_MB: usize = 32;

/// Maximum transposition table size in megabytes (2 GiB).
pub const MAX_HASH_MB: usize = 2048;

/// Score representing an immediate checkmate (adjusted by ply: `MATE_SCORE - ply`).
pub const MATE_SCORE: i32 = 30_000;

/// Threshold above which a score represents a forced checkmate.
pub const MATE_THRESHOLD: i32 = 29_000;

/// Alpha-Beta infinity sentinel (strictly greater than `MATE_SCORE`).
pub const INF: i32 = 32_000;

/// Maximum search depth / stack ply.
pub const MAX_PLY: usize = 96;

/// Sentinel representing no move in 16-bit compact encoding.
pub const NONE_MOVE: u16 = 0;

/// Transposition table entry bound flags.
pub const TT_EMPTY: u8 = 0;
pub const TT_EXACT: u8 = 1;
pub const TT_LOWER: u8 = 2;
pub const TT_UPPER: u8 = 3;

/// Compact 16-byte transposition table entry (4 entries per 64-byte cache line).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TtEntry {
    pub key: u64,
    pub best_move: u16,
    pub score: i16,
    pub depth: i8,
    pub flag: u8,
    pub age: u8,
    pub _pad: u8,
}

/// Fixed-size, zero-per-node-allocation hash table for caching search results.
///
/// Uses Lemire/Stockfish fast-range high-64 multiply indexing (`((key as u128 * len) >> 64)`),
/// utilizing 100% of allocated RAM for any size from 64 KB up to 2048 MB without power-of-two
/// rounding loss or panic risk.
pub struct TranspositionTable {
    entries: Vec<TtEntry>,
    len: usize,
    generation: u8,
}

impl TranspositionTable {
    /// Computes the exact number of `TtEntry` slots allocated for `hash_mb` MB (`1..=MAX_HASH_MB`).
    pub fn entry_count_for_mb(hash_mb: usize) -> usize {
        let clamped_mb = hash_mb.clamp(1, MAX_HASH_MB);
        Self::entry_count_for_kb(clamped_mb.saturating_mul(1024))
    }

    /// Computes the exact number of `TtEntry` slots allocated for `hash_kb` KB.
    pub fn entry_count_for_kb(hash_kb: usize) -> usize {
        let clamped_kb = hash_kb.clamp(64, MAX_HASH_MB * 1024);
        let bytes = clamped_kb.saturating_mul(1024);
        let entry_size = std::mem::size_of::<TtEntry>();
        (bytes / entry_size).max(1024)
    }

    /// Allocates a transposition table of `hash_mb` megabytes (`1..=2048` MB).
    pub fn new(hash_mb: usize) -> Self {
        let clamped_mb = hash_mb.clamp(1, MAX_HASH_MB);
        Self::new_kb(clamped_mb.saturating_mul(1024))
    }

    /// Allocates a transposition table sized in kilobytes (`64 KB ..= 2048 MB`).
    /// Ideal for both L2-cache-resident parallel training workers and large RAM UCI analysis.
    pub fn new_kb(hash_kb: usize) -> Self {
        let count = Self::entry_count_for_kb(hash_kb);
        let mut entries = Vec::new();
        entries.resize(count, TtEntry::default());

        Self {
            entries,
            len: count,
            generation: 0,
        }
    }

    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        (((key as u128).wrapping_mul(self.len as u128)) >> 64) as usize
    }

    /// Clears all entries and resets the generation counter.
    pub fn clear(&mut self) {
        self.entries.fill(TtEntry::default());
        self.generation = 0;
    }

    /// Resizes the transposition table to `hash_mb` megabytes and clears it.
    pub fn resize(&mut self, hash_mb: usize) {
        // Drop old backing buffer before allocating the new one so peak RAM stays 1x during resize.
        self.entries = Vec::new();
        self.len = 0;
        *self = Self::new(hash_mb);
    }

    /// Returns the number of slots in the table.
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Returns the memory footprint in bytes.
    pub fn size_bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<TtEntry>()
    }

    #[inline(always)]
    pub(crate) fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    #[inline(always)]
    pub(crate) fn probe(&self, key: u64) -> Option<TtEntry> {
        let idx = self.index(key);
        let entry = unsafe { *self.entries.get_unchecked(idx) };
        if entry.flag != TT_EMPTY && entry.key == key {
            Some(entry)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn store(
        &mut self,
        key: u64,
        best_move: u16,
        score: i32,
        depth: i8,
        flag: u8,
        ply: usize,
    ) {
        let idx = self.index(key);
        let existing = unsafe { *self.entries.get_unchecked(idx) };

        let should_replace = existing.flag == TT_EMPTY
            || existing.age != self.generation
            || existing.key != key
            || depth >= existing.depth
            || flag == TT_EXACT;

        if should_replace {
            let stored_score = score_to_tt(score, ply);
            let mv = if best_move != NONE_MOVE {
                best_move
            } else if existing.key == key {
                existing.best_move
            } else {
                NONE_MOVE
            };

            unsafe {
                *self.entries.get_unchecked_mut(idx) = TtEntry {
                    key,
                    best_move: mv,
                    score: stored_score.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    depth,
                    flag,
                    age: self.generation,
                    _pad: 0,
                };
            }
        }
    }
}

/// Computes the 64-bit Zobrist hash of a chess position (consistent across search and UCI history).
#[inline]
pub fn position_hash(pos: &Chess) -> u64 {
    let z: Zobrist64 = pos.zobrist_hash(EnPassantMode::Legal);
    z.0
}

/// Encodes a chess move into a compact 16-bit representation (`from | (to << 6) | (promo << 12)`).
#[inline(always)]
pub fn encode_move(mv: &Move) -> u16 {
    let from = mv.from().map(usize::from).unwrap_or(0) as u16;
    let to = usize::from(mv.to()) as u16;
    let promo = match mv.promotion() {
        None => 0u16,
        Some(Role::Knight) => 1,
        Some(Role::Bishop) => 2,
        Some(Role::Rook) => 3,
        Some(Role::Queen) => 4,
        Some(_) => 0,
    };
    from | (to << 6) | (promo << 12)
}

/// Cold out-of-line legality verifier for rare special TT moves (castling / en passant)
/// so `shakmaty`'s `MoveList` is NEVER allocated on `negamax`'s stack frame.
#[cold]
#[inline(never)]
fn verify_special_tt_move(pos: &Chess, cand: &Move) -> bool {
    pos.is_legal(cand)
}

/// Decodes a compact 16-bit TT move and verifies full chess legality on `pos` in ~10 ns
/// with ZERO heap or `MoveList` stack allocation (pure bitboard geometry + king-safety check).
///
/// Handles normal moves, captures, promotions, castling (`king -> own rook`), and en passant,
/// returning `None` for `NONE_MOVE` or any hash-collision / stale pseudo-move.
#[inline]
pub fn decode_legal_tt_move(pos: &Chess, encoded: u16) -> Option<Move> {
    if encoded == NONE_MOVE {
        return None;
    }
    let from_idx = (encoded & 63) as u32;
    let to_idx = ((encoded >> 6) & 63) as u32;
    if from_idx == to_idx {
        return None;
    }
    let from = Square::new(from_idx);
    let to = Square::new(to_idx);
    let promo = match encoded >> 12 {
        0 => None,
        1 => Some(Role::Knight),
        2 => Some(Role::Bishop),
        3 => Some(Role::Rook),
        4 => Some(Role::Queen),
        _ => return None,
    };

    let board = pos.board();
    let stm = pos.turn();
    let piece = board.piece_at(from)?;
    if piece.color != stm {
        return None;
    }

    // Rare special moves: castling and en passant use cold out-of-line exact verifier.
    if piece.role == Role::King
        && promo.is_none()
        && matches!(board.piece_at(to), Some(p) if p.color == stm && p.role == Role::Rook)
    {
        let cand = Move::Castle {
            king: from,
            rook: to,
        };
        return if verify_special_tt_move(pos, &cand) {
            Some(cand)
        } else {
            None
        };
    }
    if piece.role == Role::Pawn && promo.is_none() && pos.maybe_ep_square() == Some(to) {
        let cand = Move::EnPassant { from, to };
        return if verify_special_tt_move(pos, &cand) {
            Some(cand)
        } else {
            None
        };
    }

    // Normal move / capture / promotion: pure bitboard pseudo-legal + king-safety verification.
    let capture = match board.piece_at(to) {
        Some(p) if p.color == stm => return None,
        Some(p) if p.role == Role::King => return None,
        Some(p) => Some(p.role),
        None => None,
    };

    let occ = board.occupied();
    let pseudo_ok = match piece.role {
        Role::Pawn => {
            let on_backrank = Bitboard::BACKRANKS.contains(to);
            if promo.is_some() != on_backrank {
                return None;
            }
            if capture.is_some() {
                attacks::pawn_attacks(stm, from).contains(to)
            } else if stm == Color::White {
                to_idx == from_idx + 8
                    || (from_idx / 8 == 1
                        && to_idx == from_idx + 16
                        && !occ.contains(Square::new(from_idx + 8)))
            } else {
                from_idx == to_idx + 8
                    || (from_idx / 8 == 6
                        && from_idx == to_idx + 16
                        && !occ.contains(Square::new(from_idx - 8)))
            }
        }
        Role::Knight => promo.is_none() && attacks::knight_attacks(from).contains(to),
        Role::Bishop => promo.is_none() && attacks::bishop_attacks(from, occ).contains(to),
        Role::Rook => promo.is_none() && attacks::rook_attacks(from, occ).contains(to),
        Role::Queen => promo.is_none() && attacks::queen_attacks(from, occ).contains(to),
        Role::King => promo.is_none() && attacks::king_attacks(from).contains(to),
    };
    if !pseudo_ok {
        return None;
    }

    // Verify our king is not in check after moving `from -> to` (handles pins, king moves, checks).
    let from_bb = Bitboard::from_square(from);
    let to_bb = Bitboard::from_square(to);
    let occ_after = (occ ^ from_bb) | to_bb;
    let king_sq = if piece.role == Role::King {
        to
    } else {
        board.king_of(stm)?
    };
    let enemy_bb = board.by_color(!stm) & !to_bb;

    if (attacks::pawn_attacks(stm, king_sq) & board.pawns() & enemy_bb).any()
        || (attacks::knight_attacks(king_sq) & board.knights() & enemy_bb).any()
        || (attacks::king_attacks(king_sq) & board.kings() & enemy_bb).any()
        || (attacks::bishop_attacks(king_sq, occ_after)
            & (board.bishops() | board.queens())
            & enemy_bb)
            .any()
        || (attacks::rook_attacks(king_sq, occ_after)
            & (board.rooks() | board.queens())
            & enemy_bb)
            .any()
    {
        return None;
    }

    Some(Move::Normal {
        role: piece.role,
        from,
        capture,
        to,
        promotion: promo,
    })
}

/// Normalizes a mate or known-win score to be relative to the current node before writing to TT.
#[inline(always)]
pub fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= KNOWN_WIN_THRESHOLD {
        score + ply as i32
    } else if score <= -KNOWN_WIN_THRESHOLD {
        score - ply as i32
    } else {
        score
    }
}

/// Restores a mate or known-win score from TT back to root-relative ply distance.
#[inline(always)]
pub fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= KNOWN_WIN_THRESHOLD {
        score - ply as i32
    } else if score <= -KNOWN_WIN_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}
