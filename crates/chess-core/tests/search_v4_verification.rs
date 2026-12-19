// SPDX-License-Identifier: GPL-3.0-or-later
use std::collections::BTreeSet;
use std::path::Path;

use chess_core::search::{decode_legal_tt_move, encode_move, gen_legal_captures_and_promos};
use chess_core::{
    fast_tanh, game_phase_24, EngineStyle, MiniNnue, NnueAccumulatorStack,
    SearchLimits, Searcher, DEFAULT_HIDDEN_SIZE, DEFAULT_NNUE_CLAMP_CP, MAX_NNUE_CLAMP_CP,
    MIN_NNUE_CLAMP_CP, V3_HIDDEN_SIZE,
};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Position};

const BENCH_FENS: [&str; 20] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 7",
    "2kr1b1r/ppp2ppp/2np1n2/4p3/4P1b1/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 2 8",
    "r1bq1rk1/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w - - 2 8",
    "r2q1rk1/1p2bppp/p1n1bn2/3pp3/4P3/1NN1BP2/PPP3PP/R2QKB1R w KQ - 0 10",
    "r2qr1k1/1p1nbppp/p2p1n2/4p3/4P3/1NN1BP2/PPP1Q1PP/2KR1B1R b - - 1 12",
    "8/5pk1/8/6p1/8/5P2/6K1/8 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/2k5/2p5/8/5K2/5P2/8 b - - 0 1",
    "4k3/8/8/3K4/8/8/4P3/8 w - - 0 1",
    "8/8/6K1/8/8/1k6/1p6/8 w - - 0 1",
    "8/1K6/8/8/8/6k1/6p1/8 b - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2r3k1/5ppp/p3p3/1p1n4/3P4/P3PN2/1P3PPP/2R3K1 b - - 0 22",
    "3r2k1/pp3ppp/2n1b3/2bp4/8/2P1PN2/PP2BPPP/R2Q1RK1 w - - 0 14",
    "r1b2rk1/pp2bppp/1qnp1n2/4p3/2P1P3/2N2NP1/PP2PPBP/R1BQ1RK1 b - - 4 9",
    "2kr3r/ppp1qppp/2n1bn2/3pp3/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 9",
    "6k1/5ppp/8/2K5/8/8/5PPP/8 w - - 0 40",
];

fn parse_fen(fen: &str) -> Chess {
    fen.parse::<Fen>()
        .expect("valid FEN")
        .into_position(CastlingMode::Standard)
        .expect("valid position")
}

#[test]
fn test_fast_tanh_accuracy() {
    for i in -600..=600 {
        let x = (i as f32) * 0.01;
        let err = (fast_tanh(x) - x.tanh()).abs();
        assert!(
            err < 3e-4,
            "fast_tanh({x})={} vs tanh={} (err={err})",
            fast_tanh(x),
            x.tanh()
        );
    }
}

#[test]
fn test_i16_avx2_bit_exact_with_scalar_and_f32_parity_v2_and_v3() {
    let mut models: Vec<(&str, MiniNnue)> = vec![
        ("seeded_v2_64", MiniNnue::new_seeded(4242)),
        ("seeded_v3_256", MiniNnue::new_v3_seeded(9009)),
    ];

    let bytal_path = Path::new("../../model/bytal.bin");
    if bytal_path.exists() {
        models.push(("bytal_197kb", MiniNnue::load_bin(bytal_path).expect("load model/bytal.bin")));
    }

    let mut stack = NnueAccumulatorStack::new();

    for (name, model) in &models {
        assert!(
            model.hidden_size == DEFAULT_HIDDEN_SIZE || model.hidden_size == V3_HIDDEN_SIZE,
            "unexpected hidden size for {name}"
        );
        let q = model.quantize();
        for (idx, fen) in BENCH_FENS.iter().enumerate() {
            let pos = parse_fen(fen);

            // 1. AVX2 i16 vs Scalar i16 MUST be bit-for-bit identical!
            let avx_val = q.evaluate_pos(&pos);
            let scalar_val = q.evaluate_pos_scalar(&pos);
            assert_eq!(
                avx_val.to_bits(),
                scalar_val.to_bits(),
                "{name} pos #{idx}: AVX2 ({avx_val}) != scalar ({scalar_val})"
            );

            // 2. Incremental stack root evaluation matches fresh QuantizedNnue bit-for-bit!
            stack.reset_root(&pos, model);
            let stack_val = stack.evaluate_at(0, &pos, model);
            assert_eq!(
                stack_val.to_bits(),
                avx_val.to_bits(),
                "{name} pos #{idx}: stack ({stack_val}) != quant ({avx_val})"
            );

            // 3. Quantized i16 residual cp matches reference f32 within <= 1 cp!
            let cp_q = stack.evaluate_residual_cp_at(0, &pos, model);
            let cp_f = model.evaluate_residual_cp(&pos);
            assert!(
                (cp_q - cp_f).abs() <= 1,
                "{name} pos #{idx}: quantized={cp_q} cp vs f32={cp_f} cp"
            );
        }
    }
}

fn perft_and_verify_captures(pos: &Chess, depth: u8) -> u64 {
    if !pos.is_check() {
        let legal = pos.legal_moves();
        let expected: BTreeSet<u16> = legal
            .iter()
            .filter(|m| m.is_capture() || m.is_promotion())
            .map(encode_move)
            .collect();
        let fast = gen_legal_captures_and_promos(pos);
        let actual: BTreeSet<u16> = fast.iter().map(encode_move).collect();
        assert_eq!(
            actual,
            expected,
            "gen_legal_captures_and_promos mismatch!\nexpected_len={} actual_len={}\nfast={fast:?}",
            expected.len(),
            actual.len()
        );
        assert_eq!(
            fast.len(),
            expected.len(),
            "duplicate moves in gen_legal_captures_and_promos: {fast:?}"
        );
    }

    if depth == 0 {
        return 1;
    }

    let moves = pos.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }

    let mut nodes = 0u64;
    for mv in moves {
        let mut next = pos.clone();
        next.play_unchecked(&mv);
        nodes += perft_and_verify_captures(&next, depth - 1);
    }
    nodes
}

#[test]
fn test_perft_and_qsearch_capture_generator_exactness() {
    // Standard startpos perft(3) = 8,902
    assert_eq!(perft_and_verify_captures(&Chess::default(), 3), 8_902);

    // Kiwipete perft(3) = 97,862 (pins, castling, captures, promotions, king moves)
    let kiwipete = parse_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    assert_eq!(perft_and_verify_captures(&kiwipete, 3), 97_862);

    // Classic horizontal en-passant pin + promotions + pinned captures (perft(3) = 2,812)
    let ep_pin = parse_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
    assert_eq!(perft_and_verify_captures(&ep_pin, 3), 2_812);

    // Promotion-heavy position (perft(3) = 9,467)
    let promo = parse_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1");
    assert_eq!(perft_and_verify_captures(&promo, 3), 9_467);
}

#[test]
fn test_seldepth_and_singular_search_sanity() {
    let model = MiniNnue::new_v3_seeded(7777);
    let mut searcher = Searcher::new(32);
    let kiwipete = parse_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");

    let mut reported_seldepths = Vec::new();
    let mut on_info = |info: &chess_core::SearchInfo| {
        assert!(
            info.seldepth >= info.depth,
            "seldepth ({}) must be >= depth ({})",
            info.seldepth,
            info.depth
        );
        reported_seldepths.push((info.depth, info.seldepth));
    };

    let res = searcher.search_with_history(
        &kiwipete,
        &model,
        EngineStyle::new(0.5, 0.0),
        &SearchLimits {
            max_depth: Some(9),
            max_nodes: None,
            max_time_ms: None,
            stop_flag: None,
            multi_pv: 1,
        },
        &[],
        Some(&mut on_info),
    );

    assert!(res.best_move.is_some());
    assert_eq!(res.depth, 9);
    assert!(
        res.seldepth >= res.depth,
        "result seldepth ({}) < depth ({})",
        res.seldepth,
        res.depth
    );
    assert!(
        reported_seldepths.iter().any(|&(d, sd)| sd > d),
        "expected QSearch/extensions to push seldepth > depth on Kiwipete, got {reported_seldepths:?}"
    );

    // Verify legal move on sharp tactical position (back-rank / knight-rook mating net)
    let mate3 = parse_fen("r5rk/6pp/5p2/4N3/8/8/5PPP/4R1K1 w - - 0 1");
    let res_m = searcher.search(
        &mate3,
        &model,
        EngineStyle::default(),
        &SearchLimits::depth(7),
    );
    let best = UciMove::from_standard(res_m.best_move.as_ref().unwrap()).to_string();
    assert!(!best.is_empty());
    assert!(res_m.seldepth >= res_m.depth);
}

#[test]
fn test_v41_tt_move_decode_exactness_endgame_eval_dynamic_contempt_and_nnue_clamp() {
    // 1. decode_legal_tt_move exactness across castling, EP, promotions, captures, and corrupt keys.
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "1n2k3/P6p/8/3pP3/8/8/5p1P/3K2N1 w - d6 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    ];
    for fen in fens {
        let pos = parse_fen(fen);
        let legal = pos.legal_moves();
        for mv in &legal {
            let enc = encode_move(mv);
            let decoded = decode_legal_tt_move(&pos, enc)
                .unwrap_or_else(|| panic!("failed to decode legal move {mv:?} in {fen}"));
            assert_eq!(decoded, *mv, "roundtrip mismatch in {fen}");
        }
        // Exhaustively verify ALL 65,536 16-bit encodings: decoded move is Some iff it is legal!
        let mut decoded_count = 0usize;
        for raw in 0u16..=u16::MAX {
            if let Some(m) = decode_legal_tt_move(&pos, raw) {
                assert!(pos.is_legal(&m), "decoded illegal move {m:?} from raw={raw} on {fen}");
                assert_eq!(encode_move(&m), raw, "non-canonical raw={raw} decoded as {m:?}");
                decoded_count += 1;
            }
        }
        assert_eq!(decoded_count, legal.len(), "decoded set size mismatch on {fen}");
    }

    // 2. Dynamic phase- & score-aware contempt (v4.1.1: Contempt=0 is STRICTLY 0 cp!).
    let style_zero = EngineStyle::new(0.20, 0.00);
    let style_alfa = EngineStyle::new(0.80, 0.50);
    let start = Chess::default();
    assert_eq!(game_phase_24(&start), 24);
    assert_eq!(style_zero.dynamic_draw_score_cp(&start, shakmaty::Color::White, 25), 0);
    assert_eq!(style_zero.dynamic_draw_score_cp(&start, shakmaty::Color::White, 0), 0);
    assert_eq!(style_zero.dynamic_draw_score_cp(&start, shakmaty::Color::White, -50), 0);

    // When UCI Contempt > 0, opening/middlegame applies negative draw score when pressing,
    // and tapers cleanly to 0 when behind (<= -40 cp) or in endgames (phase <= 8).
    let d_alfa_mid = style_alfa.dynamic_draw_score_cp(&start, shakmaty::Color::White, 25);
    assert!((-22..=-14).contains(&d_alfa_mid), "expected -14..-22 cp at c=0.50, got {d_alfa_mid}");
    assert_eq!(style_alfa.dynamic_draw_score_cp(&start, shakmaty::Color::White, -40), 0);
    assert_eq!(style_alfa.dynamic_draw_score_cp(&start, shakmaty::Color::White, -100), 0);
    let active_k = parse_fen("6k1/5p2/8/8/4K3/8/5P2/8 w - - 0 40");
    assert_eq!(style_alfa.dynamic_draw_score_cp(&active_k, shakmaty::Color::White, 50), 0);

    // 4. Configurable NnueClamp bounds & default.
    let mut searcher = Searcher::new(16);
    assert_eq!(searcher.nnue_clamp_cp(), DEFAULT_NNUE_CLAMP_CP);
    searcher.set_nnue_clamp_cp(50);
    assert_eq!(searcher.nnue_clamp_cp(), MIN_NNUE_CLAMP_CP);
    searcher.set_nnue_clamp_cp(2000);
    assert_eq!(searcher.nnue_clamp_cp(), MAX_NNUE_CLAMP_CP);
    searcher.set_nnue_clamp_cp(450);
    assert_eq!(searcher.nnue_clamp_cp(), 450);
}

#[test]
#[ignore]
fn bench_hot_path_components() {
    use chess_core::eval::material_and_dominant_eval_cp;
    use chess_core::search::{position_hash, HistoryTables, PlyMove, TacticalContext, SCORE_TT};
    use chess_core::see_ge;
    use std::hint::black_box;
    use std::time::Instant;

    let pos = parse_fen("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7");
    let v3 = MiniNnue::new_v3_seeded(1);
    let v2 = MiniNnue::new_seeded(1);
    let mut stack = NnueAccumulatorStack::new();
    let legal = pos.legal_moves();
    let quiet_mv = legal.iter().find(|m| !m.is_capture()).unwrap().clone();
    let cap_mv = legal.iter().find(|m| m.is_capture()).unwrap_or(&quiet_mv).clone();

    let n = 100_000usize;

    let t = Instant::now();
    for _ in 0..n {
        black_box(material_and_dominant_eval_cp(black_box(&pos)));
    }
    println!("dominant_eval     : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let t = Instant::now();
    for _ in 0..n {
        black_box(position_hash(black_box(&pos)));
    }
    println!("position_hash     : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let t = Instant::now();
    for _ in 0..n {
        black_box(black_box(&pos).legal_moves());
    }
    println!("legal_moves       : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let t = Instant::now();
    for _ in 0..n {
        black_box(gen_legal_captures_and_promos(black_box(&pos)));
    }
    println!("gen_captures_fast : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let t = Instant::now();
    for _ in 0..n {
        let mut p2 = black_box(&pos).clone();
        p2.play_unchecked(black_box(&quiet_mv));
        black_box(p2);
    }
    println!("clone+play        : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let t = Instant::now();
    for _ in 0..n {
        black_box(TacticalContext::new(black_box(&pos)));
    }
    println!("TacticalContext   : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let t = Instant::now();
    for _ in 0..n {
        black_box(see_ge(black_box(&pos), black_box(&quiet_mv), -25));
    }
    println!("see_ge(quiet,-25) : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let mut next = pos.clone();
    next.play_unchecked(&quiet_mv);
    stack.reset_root(&pos, &v3);
    let t = Instant::now();
    for _ in 0..n {
        let c = stack.push_move(0, &pos, &quiet_mv, &v3);
        black_box(stack.evaluate_residual_cp_at(c, &next, &v3));
    }
    println!("NNUE v3 (256 i16) : {:6.1} ns (avx2={})", t.elapsed().as_nanos() as f64 / n as f64, stack.is_avx2_enabled());

    stack.reset_root(&pos, &v2);
    let t = Instant::now();
    for _ in 0..n {
        let c = stack.push_move(0, &pos, &quiet_mv, &v2);
        black_box(stack.evaluate_residual_cp_at(c, &next, &v2));
    }
    println!("NNUE v2 (64  i16) : {:6.1} ns (avx2={})", t.elapsed().as_nanos() as f64 / n as f64, stack.is_avx2_enabled());

    // Break down NNUE v2/v3: push_move vs evaluate_at (cached vs uncached) vs score_all_moves
    let t = Instant::now();
    for _ in 0..n {
        black_box(stack.push_move(0, &pos, &quiet_mv, &v2));
    }
    println!("  push_move only  : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let c1 = stack.push_move(0, &pos, &quiet_mv, &v2);
    let _ = stack.evaluate_at(c1, &next, &v2);
    let t = Instant::now();
    for _ in 0..n {
        black_box(stack.evaluate_at(c1, &next, &v2));
    }
    println!("  v2 dot only     : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    stack.reset_root(&pos, &v3);
    let c3 = stack.push_move(0, &pos, &quiet_mv, &v3);
    let _ = stack.evaluate_at(c3, &next, &v3);
    let t = Instant::now();
    for _ in 0..n {
        black_box(stack.evaluate_at(c3, &next, &v3));
    }
    println!("  v3 dot only     : {:6.1} ns", t.elapsed().as_nanos() as f64 / n as f64);

    let hist = HistoryTables::new();
    let ctx = TacticalContext::new(&pos);
    let t = Instant::now();
    for _ in 0..n {
        let mut s = 0i32;
        for mv in &legal {
            let (sc, _) = chess_core::search::score_move(&pos, mv, 0, 0, &ctx, &hist, [0; 2], 0, PlyMove::NULL, PlyMove::NULL, PlyMove::NULL);
            s = s.wrapping_add(sc);
        }
        black_box(s);
    }
    println!("score_all({:2} mvs) : {:6.1} ns", legal.len(), t.elapsed().as_nanos() as f64 / n as f64);
    let _ = (SCORE_TT, cap_mv);
}
