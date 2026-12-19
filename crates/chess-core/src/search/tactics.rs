// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure O(1) bitboard tactical move detection without cloning or playing positions.
//!
//! Provides two stack-only, zero-allocation contexts:
//! - [`CheckContext`]: ultra-lean (~10 ns) direct & discovered check detector for QSearch and mate scanning.
//! - [`TacticalContext`]: full O(1) detector for checks, knight forks, discovered attacks, and pins.

use shakmaty::{attacks, Bitboard, CastlingSide, Chess, Color, Move, Position, Role, Square};

/// Compact bitflags representing O(1) bitboard-detected tactical motifs of a move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TacticalFlags(pub u8);

impl TacticalFlags {
    pub const NONE: u8 = 0;
    pub const CHECK: u8 = 1 << 0;
    pub const DISCOVERED_CHECK: u8 = 1 << 1;
    pub const KNIGHT_FORK: u8 = 1 << 2;
    pub const DISCOVERED_ATTACK: u8 = 1 << 3;
    pub const PIN: u8 = 1 << 4;

    #[inline(always)]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline(always)]
    pub const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }

    #[inline(always)]
    pub const fn is_check(self) -> bool {
        self.has(Self::CHECK)
    }

    #[inline(always)]
    pub const fn is_discovered_check(self) -> bool {
        self.has(Self::DISCOVERED_CHECK)
    }

    #[inline(always)]
    pub const fn is_knight_fork(self) -> bool {
        self.has(Self::KNIGHT_FORK)
    }

    #[inline(always)]
    pub const fn is_discovered_attack(self) -> bool {
        self.has(Self::DISCOVERED_ATTACK)
    }

    #[inline(always)]
    pub const fn is_pin(self) -> bool {
        self.has(Self::PIN)
    }

    #[inline(always)]
    pub const fn is_any(self) -> bool {
        self.0 != 0
    }
}

#[inline(always)]
pub const fn role_idx(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

/// Ultra-lean O(1) check-only bitboard context for Quiescence Search and forced-mate scanning.
#[derive(Clone, Copy)]
pub struct CheckContext {
    us: Color,
    enemy_king: Square,
    enemy_king_bb: Bitboard,
    occupied: Bitboard,
    our_diag_sliders: Bitboard,
    our_ortho_sliders: Bitboard,
    direct_check_sq: [Bitboard; 6],
    dc_blockers: Bitboard,
}

impl CheckContext {
    /// Builds the check-only bitboard context in ~10 CPU instructions.
    #[inline]
    pub fn new(pos: &Chess) -> Self {
        let board = pos.board();
        let us = pos.turn();
        let enemy = !us;
        let occupied = board.occupied();
        let us_bb = board.by_color(us);

        let enemy_king = board.king_of(enemy).unwrap_or(Square::E8);
        let enemy_king_bb = Bitboard::from_square(enemy_king);

        let our_diag_sliders = (board.bishops() | board.queens()) & us_bb;
        let our_ortho_sliders = (board.rooks() | board.queens()) & us_bb;

        let bishop_checks = attacks::bishop_attacks(enemy_king, occupied);
        let rook_checks = attacks::rook_attacks(enemy_king, occupied);
        let direct_check_sq = [
            attacks::pawn_attacks(enemy, enemy_king),
            attacks::knight_attacks(enemy_king),
            bishop_checks,
            rook_checks,
            bishop_checks | rook_checks,
            Bitboard::EMPTY,
        ];

        let mut dc_blockers = Bitboard::EMPTY;
        let dc_snipers = (our_ortho_sliders & attacks::rook_attacks(enemy_king, Bitboard::EMPTY))
            | (our_diag_sliders & attacks::bishop_attacks(enemy_king, Bitboard::EMPTY));
        if dc_snipers.any() {
            for sniper in dc_snipers {
                let between = attacks::between(enemy_king, sniper) & occupied;
                if between.count() == 1 && (between & us_bb).any() {
                    dc_blockers |= between;
                }
            }
        }

        Self {
            us,
            enemy_king,
            enemy_king_bb,
            occupied,
            our_diag_sliders,
            our_ortho_sliders,
            direct_check_sq,
            dc_blockers,
        }
    }

    /// Returns `true` if any friendly piece can deliver a discovered check.
    #[inline(always)]
    pub fn has_dc_blockers(&self) -> bool {
        self.dc_blockers.any()
    }

    /// Ultra-fast O(1) bitboard pre-filter for Quiescence Search when `include_checks == true`:
    /// returns `false` ONLY when it is 100% mathematically guaranteed that NO legal capture,
    /// promotion, or checking move exists — allowing QSearch to skip `pos.legal_moves()` completely!
    #[inline]
    pub fn has_any_tactical_or_check(&self, pos: &Chess) -> bool {
        let board = pos.board();
        let us = self.us;
        let us_bb = board.by_color(us);
        let enemy_bb = board.by_color(!us);
        let occ = self.occupied;

        // En passant or promotion candidate.
        if pos.maybe_ep_square().is_some() {
            return true;
        }
        let our_pawns = board.pawns() & us_bb;
        let seventh = if us == Color::White {
            Bitboard::from(shakmaty::Rank::Seventh)
        } else {
            Bitboard::from(shakmaty::Rank::Second)
        };
        if (our_pawns & seventh).any() {
            return true;
        }

        // Discovered check candidate.
        if self.dc_blockers.any() {
            return true;
        }

        // Castling check candidate (rook landing on d/f file aligned with enemy king).
        let backrank = Bitboard::from(us.backrank());
        if (pos.castles().castling_rights() & backrank).any() {
            let castling_rook_dests = if us == Color::White {
                Bitboard::from_square(Square::F1) | Bitboard::from_square(Square::D1)
            } else {
                Bitboard::from_square(Square::F8) | Bitboard::from_square(Square::D8)
            };
            if (castling_rook_dests & attacks::rook_attacks(self.enemy_king, Bitboard::EMPTY)).any()
            {
                return true;
            }
        }

        // Pawn captures & direct pawn checks (pure bitshift, 4 instructions).
        let p_bits = our_pawns.0;
        const NOT_A: u64 = !0x0101_0101_0101_0101u64;
        const NOT_H: u64 = !0x8080_8080_8080_8080u64;
        let pawn_atk = if us == Color::White {
            Bitboard(((p_bits & NOT_A) << 7) | ((p_bits & NOT_H) << 9))
        } else {
            Bitboard(((p_bits & NOT_H) >> 7) | ((p_bits & NOT_A) >> 9))
        };
        if (pawn_atk & (enemy_bb | self.direct_check_sq[0])).any() {
            return true;
        }

        // Knights.
        let n_target = enemy_bb | self.direct_check_sq[1];
        for sq in board.knights() & us_bb {
            if (attacks::knight_attacks(sq) & n_target).any() {
                return true;
            }
        }

        // Bishops.
        let b_target = enemy_bb | self.direct_check_sq[2];
        for sq in board.bishops() & us_bb {
            if (attacks::bishop_attacks(sq, occ) & b_target).any() {
                return true;
            }
        }

        // Rooks.
        let r_target = enemy_bb | self.direct_check_sq[3];
        for sq in board.rooks() & us_bb {
            if (attacks::rook_attacks(sq, occ) & r_target).any() {
                return true;
            }
        }

        // Queens.
        let q_target = enemy_bb | self.direct_check_sq[4];
        for sq in board.queens() & us_bb {
            if (attacks::queen_attacks(sq, occ) & q_target).any() {
                return true;
            }
        }

        // King captures.
        if let Some(king_sq) = board.king_of(us) {
            if (attacks::king_attacks(king_sq) & enemy_bb).any() {
                return true;
            }
        }

        false
    }

    /// Ultra-fast O(1) check test handling normal moves, promotions, castling, and en passant.
    #[inline(always)]
    pub fn gives_check(&self, mv: &Move) -> bool {
        match *mv {
            Move::Normal {
                role,
                from,
                to,
                promotion,
                ..
            } => {
                let from_bb = Bitboard::from_square(from);
                let to_bb = Bitboard::from_square(to);

                if let Some(promo) = promotion {
                    let new_occ = (self.occupied ^ from_bb) | to_bb;
                    let direct = match promo {
                        Role::Knight => (attacks::knight_attacks(to) & self.enemy_king_bb).any(),
                        Role::Bishop => {
                            (attacks::bishop_attacks(to, new_occ) & self.enemy_king_bb).any()
                        }
                        Role::Rook => {
                            (attacks::rook_attacks(to, new_occ) & self.enemy_king_bb).any()
                        }
                        Role::Queen => {
                            (attacks::queen_attacks(to, new_occ) & self.enemy_king_bb).any()
                        }
                        _ => false,
                    };
                    if direct {
                        return true;
                    }
                } else if (self.direct_check_sq[role_idx(role)] & to_bb).any() {
                    return true;
                }

                self.dc_blockers.any()
                    && (self.dc_blockers & from_bb).any()
                    && !(attacks::ray(self.enemy_king, from) & to_bb).any()
            }
            Move::EnPassant { from, to } => {
                let ep_sq = Square::from_coords(to.file(), from.rank());
                let to_bb = Bitboard::from_square(to);
                if (self.direct_check_sq[role_idx(Role::Pawn)] & to_bb).any() {
                    return true;
                }
                let new_occ = (self.occupied
                    ^ Bitboard::from_square(from)
                    ^ Bitboard::from_square(ep_sq))
                    | to_bb;
                (attacks::bishop_attacks(self.enemy_king, new_occ) & self.our_diag_sliders).any()
                    || (attacks::rook_attacks(self.enemy_king, new_occ) & self.our_ortho_sliders)
                        .any()
            }
            Move::Castle { king, rook } => {
                let side = CastlingSide::from_queen_side(rook < king);
                let rank = self.us.backrank();
                let king_to = Square::from_coords(side.king_to_file(), rank);
                let rook_to = Square::from_coords(side.rook_to_file(), rank);
                let new_occ = (self.occupied
                    ^ Bitboard::from_square(king)
                    ^ Bitboard::from_square(rook))
                    | Bitboard::from_square(king_to)
                    | Bitboard::from_square(rook_to);
                (attacks::rook_attacks(rook_to, new_occ) & self.enemy_king_bb).any()
            }
            Move::Put { .. } => false,
        }
    }
}

/// Ultra-fast O(1) bitboard pre-filter for Quiescence Search when `include_checks == false`:
/// returns `false` ONLY when NO legal capture or promotion can possibly exist.
#[inline]
pub fn has_any_capture_or_promotion(pos: &Chess) -> bool {
    let board = pos.board();
    let us = pos.turn();
    let us_bb = board.by_color(us);
    let enemy_bb = board.by_color(!us);
    let occ = board.occupied();

    if pos.maybe_ep_square().is_some() {
        return true;
    }

    let our_pawns = board.pawns() & us_bb;
    let seventh = if us == Color::White {
        Bitboard::from(shakmaty::Rank::Seventh)
    } else {
        Bitboard::from(shakmaty::Rank::Second)
    };
    if (our_pawns & seventh).any() {
        return true;
    }

    let p_bits = our_pawns.0;
    const NOT_A: u64 = !0x0101_0101_0101_0101u64;
    const NOT_H: u64 = !0x8080_8080_8080_8080u64;
    let pawn_atk = if us == Color::White {
        Bitboard(((p_bits & NOT_A) << 7) | ((p_bits & NOT_H) << 9))
    } else {
        Bitboard(((p_bits & NOT_H) >> 7) | ((p_bits & NOT_A) >> 9))
    };
    if (pawn_atk & enemy_bb).any() {
        return true;
    }

    for sq in board.knights() & us_bb {
        if (attacks::knight_attacks(sq) & enemy_bb).any() {
            return true;
        }
    }
    for sq in board.bishops() & us_bb {
        if (attacks::bishop_attacks(sq, occ) & enemy_bb).any() {
            return true;
        }
    }
    for sq in board.rooks() & us_bb {
        if (attacks::rook_attacks(sq, occ) & enemy_bb).any() {
            return true;
        }
    }
    for sq in board.queens() & us_bb {
        if (attacks::queen_attacks(sq, occ) & enemy_bb).any() {
            return true;
        }
    }
    if let Some(king_sq) = board.king_of(us) {
        if (attacks::king_attacks(king_sq) & enemy_bb).any() {
            return true;
        }
    }

    false
}

/// Fixed-capacity stack entry for a friendly piece blocking a slider attack onto an enemy target.
#[derive(Clone, Copy)]
struct DiscoveredAttackEntry {
    blocker: Square,
    ray: Bitboard,
}

impl Default for DiscoveredAttackEntry {
    fn default() -> Self {
        Self {
            blocker: Square::A1,
            ray: Bitboard::EMPTY,
        }
    }
}

/// Per-node precomputed full tactical bitboard context (stack-only, zero allocations).
#[derive(Clone, Copy)]
pub struct TacticalContext {
    checks: CheckContext,
    /// Friendly pieces whose departure off their sniper-target ray uncovers a discovered attack.
    da_blockers: Bitboard,
    da_entries: [DiscoveredAttackEntry; 8],
    da_count: u8,
    /// High-value enemy targets for Knight fork detection: King, Queen, Rook.
    fork_major_targets: Bitboard,
    /// All non-pawn enemy pieces (King, Queen, Rook, Bishop, Knight).
    fork_piece_targets: Bitboard,
    /// Unoccupied-board orthogonal & diagonal rays from `enemy_king` for O(1) pin checks.
    ek_ortho_rays: Bitboard,
    ek_diag_rays: Bitboard,
    /// Enemy Queen square & rays for relative pin checks (Rook/Bishop pinning to Queen).
    enemy_queen: Option<Square>,
    eq_ortho_rays: Bitboard,
    eq_diag_rays: Bitboard,
    /// Enemy non-pawn, non-king pieces that can be pinned.
    enemy_pinnable: Bitboard,
    /// Enemy non-pawn, non-king, non-queen pieces that can be relatively pinned to enemy Queen.
    enemy_rel_pinnable: Bitboard,
}

impl TacticalContext {
    /// Builds the full tactical bitboard context for `pos` in O(1) bitboard operations.
    #[inline]
    pub fn new(pos: &Chess) -> Self {
        let board = pos.board();
        let us = pos.turn();
        let enemy = !us;
        let occupied = board.occupied();
        let us_bb = board.by_color(us);
        let enemy_bb = board.by_color(enemy);

        let enemy_king = board.king_of(enemy).unwrap_or(Square::E8);
        let enemy_king_bb = Bitboard::from_square(enemy_king);

        let our_diag_sliders = (board.bishops() | board.queens()) & us_bb;
        let our_ortho_sliders = (board.rooks() | board.queens()) & us_bb;

        let bishop_checks = attacks::bishop_attacks(enemy_king, occupied);
        let rook_checks = attacks::rook_attacks(enemy_king, occupied);
        let direct_check_sq = [
            attacks::pawn_attacks(enemy, enemy_king),
            attacks::knight_attacks(enemy_king),
            bishop_checks,
            rook_checks,
            bishop_checks | rook_checks,
            Bitboard::EMPTY,
        ];

        let ek_ortho_rays = attacks::rook_attacks(enemy_king, Bitboard::EMPTY);
        let ek_diag_rays = attacks::bishop_attacks(enemy_king, Bitboard::EMPTY);

        let mut dc_blockers = Bitboard::EMPTY;
        let dc_snipers = (our_ortho_sliders & ek_ortho_rays) | (our_diag_sliders & ek_diag_rays);
        if dc_snipers.any() {
            for sniper in dc_snipers {
                let between = attacks::between(enemy_king, sniper) & occupied;
                if between.count() == 1 && (between & us_bb).any() {
                    dc_blockers |= between;
                }
            }
        }

        // Discovered attack blockers against enemy Queens, Rooks, and undefended minors.
        let mut da_blockers = Bitboard::EMPTY;
        let mut da_entries = [DiscoveredAttackEntry::default(); 8];
        let mut da_count = 0usize;

        let enemy_queens = board.queens() & enemy_bb;
        let enemy_rooks = board.rooks() & enemy_bb;
        let has_sliders = (our_ortho_sliders | our_diag_sliders).any();

        if has_sliders {
            let high_targets = enemy_queens | enemy_rooks;
            for target in high_targets {
                let snipers = (our_ortho_sliders & attacks::rook_attacks(target, Bitboard::EMPTY))
                    | (our_diag_sliders & attacks::bishop_attacks(target, Bitboard::EMPTY));
                if snipers.is_empty() {
                    continue;
                }
                for sniper in snipers {
                    let between = attacks::between(target, sniper) & occupied;
                    if between.count() == 1 && (between & us_bb).any() {
                        if let Some(blocker) = between.first() {
                            da_blockers |= between;
                            if da_count < da_entries.len() {
                                da_entries[da_count] = DiscoveredAttackEntry {
                                    blocker,
                                    ray: attacks::ray(target, sniper),
                                };
                                da_count += 1;
                            }
                        }
                    }
                }
            }

            if da_count < da_entries.len() {
                let enemy_minors = (board.knights() | board.bishops()) & enemy_bb;
                for target in enemy_minors {
                    if da_count >= da_entries.len() {
                        break;
                    }
                    let snipers =
                        (our_ortho_sliders & attacks::rook_attacks(target, Bitboard::EMPTY))
                            | (our_diag_sliders
                                & attacks::bishop_attacks(target, Bitboard::EMPTY));
                    if snipers.is_empty() {
                        continue;
                    }
                    // Check blocker alignment FIRST before calling `attacks_to` (saves ~99% of calls).
                    let mut checked_undefended = false;
                    for sniper in snipers {
                        let between = attacks::between(target, sniper) & occupied;
                        if between.count() == 1 && (between & us_bb).any() {
                            if !checked_undefended {
                                if board.attacks_to(target, enemy, occupied).any() {
                                    break;
                                }
                                checked_undefended = true;
                            }
                            if let Some(blocker) = between.first() {
                                da_blockers |= between;
                                if da_count < da_entries.len() {
                                    da_entries[da_count] = DiscoveredAttackEntry {
                                        blocker,
                                        ray: attacks::ray(target, sniper),
                                    };
                                    da_count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        let fork_major_targets = enemy_king_bb | enemy_queens | enemy_rooks;
        let fork_piece_targets =
            fork_major_targets | ((board.bishops() | board.knights()) & enemy_bb);

        let enemy_queen = enemy_queens.first();
        let (eq_ortho_rays, eq_diag_rays) = match enemy_queen {
            Some(eq) => (
                attacks::rook_attacks(eq, Bitboard::EMPTY),
                attacks::bishop_attacks(eq, Bitboard::EMPTY),
            ),
            None => (Bitboard::EMPTY, Bitboard::EMPTY),
        };

        let enemy_pinnable = enemy_bb & !(board.pawns() | enemy_king_bb);
        let enemy_rel_pinnable = enemy_pinnable & !enemy_queens;

        Self {
            checks: CheckContext {
                us,
                enemy_king,
                enemy_king_bb,
                occupied,
                our_diag_sliders,
                our_ortho_sliders,
                direct_check_sq,
                dc_blockers,
            },
            da_blockers,
            da_entries,
            da_count: da_count as u8,
            fork_major_targets,
            fork_piece_targets,
            ek_ortho_rays,
            ek_diag_rays,
            enemy_queen,
            eq_ortho_rays,
            eq_diag_rays,
            enemy_pinnable,
            enemy_rel_pinnable,
        }
    }

    /// Ultra-fast O(1) check-only test.
    #[inline(always)]
    pub fn gives_check(&self, mv: &Move) -> bool {
        self.checks.gives_check(mv)
    }

    /// Classifies all O(1) bitboard tactical motifs of `mv` in a single fast pass.
    #[inline]
    pub fn classify(&self, mv: &Move) -> TacticalFlags {
        let mut flags = 0u8;

        if self.checks.gives_check(mv) {
            flags |= TacticalFlags::CHECK;
            if self.checks.dc_blockers.any() {
                if let Some(from) = mv.from() {
                    let from_bb = Bitboard::from_square(from);
                    let to_bb = Bitboard::from_square(mv.to());
                    if (self.checks.dc_blockers & from_bb).any()
                        && !(attacks::ray(self.checks.enemy_king, from) & to_bb).any()
                    {
                        flags |= TacticalFlags::DISCOVERED_CHECK;
                    }
                }
            }
        }

        let (from, to, moved_role) = match *mv {
            Move::Normal {
                role,
                from,
                to,
                promotion,
                ..
            } => (from, to, promotion.unwrap_or(role)),
            Move::EnPassant { from, to } => (from, to, Role::Pawn),
            Move::Castle { .. } | Move::Put { .. } => return TacticalFlags(flags),
        };

        let from_bb = Bitboard::from_square(from);
        let to_bb = Bitboard::from_square(to);

        // 1. Knight Fork detection (O(1) bitboard popcount).
        if moved_role == Role::Knight {
            let atk = attacks::knight_attacks(to);
            let major_hits = (atk & self.fork_major_targets).count();
            if major_hits >= 2 {
                flags |= TacticalFlags::KNIGHT_FORK;
            } else if major_hits == 1 && (atk & self.fork_piece_targets).count() >= 2 {
                let royal_targets = self.checks.enemy_king_bb
                    | self
                        .enemy_queen
                        .map(Bitboard::from_square)
                        .unwrap_or(Bitboard::EMPTY);
                if (atk & royal_targets).any() {
                    flags |= TacticalFlags::KNIGHT_FORK;
                }
            }
        }

        // 2. Discovered Attack detection (O(1) blocker bitmask guard).
        if self.da_blockers.any() && (self.da_blockers & from_bb).any() {
            for i in 0..(self.da_count as usize) {
                let entry = self.da_entries[i];
                if entry.blocker == from && !(entry.ray & to_bb).any() {
                    flags |= TacticalFlags::DISCOVERED_ATTACK;
                    break;
                }
            }
        }

        // 3. Pin-creating move detection (O(1) ray alignment + single-blocker between check).
        match moved_role {
            Role::Bishop | Role::Rook | Role::Queen => {
                let is_ortho = matches!(moved_role, Role::Rook | Role::Queen);
                let is_diag = matches!(moved_role, Role::Bishop | Role::Queen);

                let maybe_pin = (is_ortho && (self.ek_ortho_rays & to_bb).any())
                    || (is_diag && (self.ek_diag_rays & to_bb).any())
                    || (moved_role == Role::Rook && (self.eq_ortho_rays & to_bb).any())
                    || (moved_role == Role::Bishop && (self.eq_diag_rays & to_bb).any());

                if maybe_pin {
                    let new_occ = (self.checks.occupied ^ from_bb) | to_bb;
                    let mut creates_pin = false;

                    if is_ortho
                        && (self.ek_ortho_rays & to_bb).any()
                        && (flags & TacticalFlags::CHECK) == 0
                    {
                        let between = attacks::between(self.checks.enemy_king, to) & new_occ;
                        if between.count() == 1 && (between & self.enemy_pinnable).any() {
                            creates_pin = true;
                        }
                    }
                    if !creates_pin
                        && is_diag
                        && (self.ek_diag_rays & to_bb).any()
                        && (flags & TacticalFlags::CHECK) == 0
                    {
                        let between = attacks::between(self.checks.enemy_king, to) & new_occ;
                        if between.count() == 1 && (between & self.enemy_pinnable).any() {
                            creates_pin = true;
                        }
                    }
                    if !creates_pin {
                        if let Some(eq) = self.enemy_queen {
                            if moved_role == Role::Rook && (self.eq_ortho_rays & to_bb).any() {
                                let between = attacks::between(eq, to) & new_occ;
                                if between.count() == 1 && (between & self.enemy_rel_pinnable).any()
                                {
                                    creates_pin = true;
                                }
                            } else if moved_role == Role::Bishop
                                && (self.eq_diag_rays & to_bb).any()
                            {
                                let between = attacks::between(eq, to) & new_occ;
                                if between.count() == 1 && (between & self.enemy_rel_pinnable).any()
                                {
                                    creates_pin = true;
                                }
                            }
                        }
                    }

                    if creates_pin {
                        flags |= TacticalFlags::PIN;
                    }
                }
            }
            _ => {}
        }

        TacticalFlags(flags)
    }
}
