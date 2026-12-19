// SPDX-License-Identifier: GPL-3.0-or-later
//! Bitboard-accelerated stack-only forced checkmate scanner (`Mate-in-1` .. `Mate-in-3`).
//!
//! Uses O(1) `TacticalContext::gives_check` filtering so non-checking moves NEVER clone `Chess`.
//! Expands only attacker checking moves and all defender legal evasions, always proving
//! the shortest forcing checkmate line first (M1 before M2 before M3).

use shakmaty::{Chess, Move, Position, Role};

use super::tactics::CheckContext;

/// Ultra-fast stack-only forced checkmate scanner (`Mate-in-1`, `Mate-in-2`, `Mate-in-3`).
///
/// Returns the shortest proven checkmate PV (`Vec<Move>`) if a checking forced mate exists
/// within `max_mate_in` attacker moves and `node_budget` internal nodes.
pub fn find_forced_mate(pos: &Chess, max_mate_in: u8, node_budget: u64) -> Option<Vec<Move>> {
    find_forced_mate_with_nodes(pos, max_mate_in, node_budget).0
}

#[derive(Clone)]
struct StackMatePv {
    moves: [Option<Move>; 6],
    len: usize,
}

impl StackMatePv {
    #[inline]
    fn empty() -> Self {
        Self {
            moves: [None, None, None, None, None, None],
            len: 0,
        }
    }

    #[inline]
    fn from_single(mv: Move) -> Self {
        let mut s = Self::empty();
        s.moves[0] = Some(mv);
        s.len = 1;
        s
    }

    #[inline]
    fn prepend(mv: Move, tail: &StackMatePv) -> Self {
        let mut s = Self::empty();
        s.moves[0] = Some(mv);
        let copy_len = tail.len.min(5);
        for i in 0..copy_len {
            s.moves[i + 1] = tail.moves[i].clone();
        }
        s.len = 1 + copy_len;
        s
    }

    fn into_vec(self) -> Vec<Move> {
        self.moves[..self.len]
            .iter()
            .filter_map(|m| m.clone())
            .collect()
    }
}

pub(crate) fn find_forced_mate_with_nodes(
    pos: &Chess,
    max_mate_in: u8,
    node_budget: u64,
) -> (Option<Vec<Move>>, u64) {
    let max_m = max_mate_in.clamp(1, 3);
    let mut remaining = node_budget.max(1);

    // Iterative check-depth deepening ensures shortest mate (M1 before M2 before M3).
    for checks in 1..=max_m {
        if remaining == 0 {
            break;
        }
        if let Some(pv) = attacker_check_mate(pos, checks, &mut remaining) {
            return (Some(pv.into_vec()), node_budget - remaining);
        }
    }

    (None, node_budget - remaining)
}

fn attacker_check_mate(
    pos: &Chess,
    remaining_checks: u8,
    budget: &mut u64,
) -> Option<StackMatePv> {
    if *budget == 0 {
        return None;
    }
    *budget -= 1;

    let moves = pos.legal_moves();
    if moves.is_empty() {
        return None;
    }

    let ctx = CheckContext::new(pos);

    if remaining_checks == 1 {
        for mv in &moves {
            if !ctx.gives_check(mv) {
                continue;
            }
            let mut next = pos.clone();
            next.play_unchecked(mv);
            if next.is_checkmate() {
                return Some(StackMatePv::from_single(mv.clone()));
            }
        }
        return None;
    }

    for mv in &moves {
        if *budget == 0 {
            return None;
        }
        if !ctx.gives_check(mv) {
            continue;
        }
        let mut next = pos.clone();
        next.play_unchecked(mv);
        if next.is_checkmate() {
            return Some(StackMatePv::from_single(mv.clone()));
        }
        if let Some(defense_pv) = defender_all_mated(&next, remaining_checks - 1, budget) {
            return Some(StackMatePv::prepend(mv.clone(), &defense_pv));
        }
    }

    None
}

fn defender_all_mated(
    pos: &Chess,
    remaining_attacker_checks: u8,
    budget: &mut u64,
) -> Option<StackMatePv> {
    let replies = pos.legal_moves();
    if replies.is_empty() {
        return if pos.is_check() {
            Some(StackMatePv::empty())
        } else {
            None
        };
    }

    // Fail-fast ordering: test captures (capturing the checker) & king escapes first
    // so non-mating sacrifices are refuted immediately.
    let count = replies.len();
    let mut order = [0u8; 256];
    let mut priorities = [0i8; 256];
    for i in 0..count {
        order[i] = i as u8;
        let r = &replies[i];
        priorities[i] = if r.is_capture() {
            3
        } else if r.role() == Role::King {
            2
        } else {
            1
        };
    }

    let mut longest_pv: Option<StackMatePv> = None;

    for i in 0..count {
        let mut best_idx = i;
        let mut best_p = priorities[i];
        for j in (i + 1)..count {
            if priorities[j] > best_p {
                best_p = priorities[j];
                best_idx = j;
            }
        }
        if best_idx != i {
            priorities.swap(i, best_idx);
            order.swap(i, best_idx);
        }

        if *budget == 0 {
            return None;
        }

        let reply = &replies[order[i] as usize];
        let mut next = pos.clone();
        next.play_unchecked(reply);

        let sub_pv = attacker_check_mate(&next, remaining_attacker_checks, budget)?;
        let candidate = StackMatePv::prepend(reply.clone(), &sub_pv);
        if longest_pv
            .as_ref()
            .map(|p| candidate.len > p.len)
            .unwrap_or(true)
        {
            longest_pv = Some(candidate);
        }
    }

    longest_pv
}
