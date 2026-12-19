// SPDX-License-Identifier: GPL-3.0-or-later
//! `bytal`: Standalone UCI chess engine CLI for **Bytal Engine**, powered by `chess-core`.
//!
//! Automatically loads `model/bytal.bin` (relative to the working directory or executable path)
//! unless overridden via `--weights <path.bin>` or UCI `setoption name Weights value <path>`.
//!
//! CLI flags:
//!   --weights <path.bin>    Load Mini-NNUE .bin weights (default: auto-detect model/bytal.bin)
//!   --aggression <0.0..1.0> Tactical aggression level (default: from loaded weights)
//!   --contempt <-1.0..1.0>  Draw contempt level (default: 0.0)
//!   --hash <MB>             Transposition Table size in MB (1..=2048, default 32)
//!   --nnue-clamp <cp>       NNUE residual clamp in cp (100..=1000, default 220)

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

const ENGINE_NAME: &str = "Bytal Engine 1.0";
const ENGINE_AUTHOR: &str = "kyretip";
const DEFAULT_WEIGHTS_REL: &str = "model/bytal.bin";

/// Resolves the default `model/bytal.bin` path relative to the current working directory
/// or the executable location (including `target/release/bytal`).
fn resolve_default_weights_path() -> Option<PathBuf> {
    let cwd_candidate = PathBuf::from(DEFAULT_WEIGHTS_REL);
    if cwd_candidate.is_file() {
        return Some(cwd_candidate);
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            for ancestor in [
                Some(dir),
                dir.parent(),
                dir.parent().and_then(|p| p.parent()),
                dir.parent()
                    .and_then(|p| p.parent())
                    .and_then(|p| p.parent()),
            ] {
                if let Some(base) = ancestor {
                    let cand = base.join(DEFAULT_WEIGHTS_REL);
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

use chess_core::search::position_hash;
use chess_core::{
    EngineStyle, MiniNnue, SearchInfo, SearchLimits, Searcher, DEFAULT_HASH_MB,
    DEFAULT_NNUE_CLAMP_CP, MATE_SCORE, MATE_THRESHOLD, MAX_HASH_MB, MAX_NNUE_CLAMP_CP,
    MIN_NNUE_CLAMP_CP,
};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Position};

struct CliConfig {
    weights: Option<String>,
    aggression: Option<f32>,
    contempt: Option<f32>,
    hash_mb: usize,
    nnue_clamp: i32,
}

fn parse_cli_args() -> CliConfig {
    let mut args = env::args().skip(1);
    let mut config = CliConfig {
        weights: None,
        aggression: None,
        contempt: None,
        hash_mb: DEFAULT_HASH_MB,
        nnue_clamp: DEFAULT_NNUE_CLAMP_CP,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--weights" => {
                let val = args.next().unwrap_or_else(|| {
                    eprintln!("Error: --weights requires a file path");
                    process::exit(2);
                });
                config.weights = Some(val);
            }
            "--aggression" => {
                let val = args.next().unwrap_or_else(|| {
                    eprintln!("Error: --aggression requires a float in 0.0..=1.0");
                    process::exit(2);
                });
                let parsed: f32 = val.parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --aggression value '{val}'");
                    process::exit(2);
                });
                config.aggression = Some(parsed.clamp(0.0, 1.0));
            }
            "--contempt" => {
                let val = args.next().unwrap_or_else(|| {
                    eprintln!("Error: --contempt requires a float in -1.0..=1.0");
                    process::exit(2);
                });
                let parsed: f32 = val.parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --contempt value '{val}'");
                    process::exit(2);
                });
                config.contempt = Some(parsed.clamp(-1.0, 1.0));
            }
            "--hash" => {
                let val = args.next().unwrap_or_else(|| {
                    eprintln!("Error: --hash requires an integer MB value (1..={MAX_HASH_MB})");
                    process::exit(2);
                });
                let parsed: usize = val.parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --hash value '{val}'");
                    process::exit(2);
                });
                config.hash_mb = parsed.clamp(1, MAX_HASH_MB);
            }
            "--nnue-clamp" => {
                let val = args.next().unwrap_or_else(|| {
                    eprintln!(
                        "Error: --nnue-clamp requires an integer cp value ({MIN_NNUE_CLAMP_CP}..={MAX_NNUE_CLAMP_CP})"
                    );
                    process::exit(2);
                });
                let parsed: i32 = val.parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --nnue-clamp value '{val}'");
                    process::exit(2);
                });
                config.nnue_clamp = parsed.clamp(MIN_NNUE_CLAMP_CP, MAX_NNUE_CLAMP_CP);
            }
            "--help" | "-h" => {
                println!(
                    "{ENGINE_NAME}\n\
                     Usage: bytal [OPTIONS]\n\
                     Options:\n\
                       --weights <path.bin>       Load Mini-NNUE .bin weights (default: auto-detect {DEFAULT_WEIGHTS_REL})\n\
                       --aggression <0.0..1.0>    Set tactical aggression (default: from loaded weights)\n\
                       --contempt <-1.0..1.0>     Set draw contempt (default: 0.0)\n\
                       --hash <MB>                Transposition Table size in MB, 1..={MAX_HASH_MB} (default: {DEFAULT_HASH_MB})\n\
                       --nnue-clamp <cp>          NNUE residual clamp in cp, {MIN_NNUE_CLAMP_CP}..={MAX_NNUE_CLAMP_CP} (default: {DEFAULT_NNUE_CLAMP_CP})"
                );
                process::exit(0);
            }
            other => {
                eprintln!("Warning: ignoring unknown argument '{other}'");
            }
        }
    }

    config
}

struct UciEngine {
    model: Arc<MiniNnue>,
    style: EngineStyle,
    hash_mb: usize,
    pos: Chess,
    history_hashes: Vec<u64>,
    searcher: Arc<Mutex<Searcher>>,
    stop_flag: Arc<AtomicBool>,
    search_thread: Option<JoinHandle<()>>,
    search_is_infinite: bool,
}

impl UciEngine {
    fn from_config(cfg: CliConfig) -> Self {
        let model = if let Some(ref path) = cfg.weights {
            match MiniNnue::load_bin(path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Error: failed to load weights from '{path}': {e}");
                    process::exit(1);
                }
            }
        } else if let Some(default_path) = resolve_default_weights_path() {
            match MiniNnue::load_bin(&default_path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!(
                        "Error: failed to load default weights from '{}': {e}",
                        default_path.display()
                    );
                    process::exit(1);
                }
            }
        } else {
            MiniNnue::new_random()
        };

        let aggression = cfg.aggression.unwrap_or(model.default_aggression);
        // Contempt defaults strictly to 0.0 (neutral draw evaluation) unless explicitly set.
        let contempt = cfg.contempt.unwrap_or(0.0);
        let style = EngineStyle::new(aggression, contempt);

        let mut searcher = Searcher::new(cfg.hash_mb);
        searcher.set_nnue_clamp_cp(cfg.nnue_clamp);

        Self {
            model: Arc::new(model),
            style,
            hash_mb: cfg.hash_mb,
            pos: Chess::default(),
            history_hashes: Vec::new(),
            searcher: Arc::new(Mutex::new(searcher)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            search_thread: None,
            search_is_infinite: false,
        }
    }

    fn stop_and_join(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.search_thread.take() {
            let _ = handle.join();
        }
        self.search_is_infinite = false;
    }

    fn join_on_eof(&mut self) {
        if self.search_is_infinite {
            self.stop_flag.store(true, Ordering::SeqCst);
        }
        if let Some(handle) = self.search_thread.take() {
            let _ = handle.join();
        }
        self.search_is_infinite = false;
    }

    fn handle_uci(&self) {
        let mut out = io::stdout().lock();
        let default_aggr = (self.model.default_aggression.clamp(0.0, 1.0) * 100.0).round() as i32;
        let _ = writeln!(out, "id name {ENGINE_NAME}");
        let _ = writeln!(out, "id author {ENGINE_AUTHOR}");
        let _ = writeln!(
            out,
            "option name Weights type string default {DEFAULT_WEIGHTS_REL}"
        );
        let _ = writeln!(
            out,
            "option name Aggression type spin default {default_aggr} min 0 max 100"
        );
        let _ = writeln!(
            out,
            "option name Contempt type spin default 0 min -100 max 100"
        );
        let _ = writeln!(
            out,
            "option name Hash type spin default {} min 1 max {}",
            DEFAULT_HASH_MB, MAX_HASH_MB
        );
        let _ = writeln!(
            out,
            "option name NnueClamp type spin default {} min {} max {}",
            DEFAULT_NNUE_CLAMP_CP, MIN_NNUE_CLAMP_CP, MAX_NNUE_CLAMP_CP
        );
        let _ = writeln!(out, "uciok");
        let _ = out.flush();
    }

    fn handle_isready(&self) {
        let mut out = io::stdout().lock();
        let _ = writeln!(out, "readyok");
        let _ = out.flush();
    }

    fn handle_setoption(&mut self, line: &str) {
        self.stop_and_join();

        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(name_pos) = tokens.iter().position(|t| t.eq_ignore_ascii_case("name")) else {
            return;
        };
        let value_pos = tokens.iter().position(|t| t.eq_ignore_ascii_case("value"));

        let name_end = value_pos.unwrap_or(tokens.len());
        if name_pos + 1 >= name_end {
            return;
        }
        let option_name = tokens[name_pos + 1..name_end].join(" ").to_ascii_lowercase();
        let option_value = value_pos
            .map(|vp| {
                if vp + 1 < tokens.len() {
                    tokens[vp + 1..].join(" ")
                } else {
                    String::new()
                }
            })
            .unwrap_or_default();

        match option_name.as_str() {
            "weights" => {
                let trimmed = option_value.trim();
                let target_path = if trimmed.is_empty()
                    || trimmed.eq_ignore_ascii_case("<empty>")
                    || trimmed == DEFAULT_WEIGHTS_REL
                {
                    resolve_default_weights_path()
                } else {
                    Some(PathBuf::from(trimmed))
                };
                match target_path {
                    Some(path) => match MiniNnue::load_bin(&path) {
                        Ok(m) => {
                            self.model = Arc::new(m);
                        }
                        Err(e) => {
                            let mut out = io::stdout().lock();
                            let _ = writeln!(
                                out,
                                "info string Failed to load weights '{}': {e}",
                                path.display()
                            );
                            let _ = out.flush();
                        }
                    },
                    None => {
                        self.model = Arc::new(MiniNnue::new_random());
                    }
                }
            }
            "aggression" => {
                if let Ok(v) = option_value.trim().parse::<i32>() {
                    self.style.aggression = (v.clamp(0, 100) as f32) / 100.0;
                }
            }
            "contempt" => {
                if let Ok(v) = option_value.trim().parse::<i32>() {
                    self.style.contempt = (v.clamp(-100, 100) as f32) / 100.0;
                }
            }
            "hash" => {
                if let Ok(mb) = option_value.trim().parse::<usize>() {
                    self.hash_mb = mb.clamp(1, MAX_HASH_MB);
                    if let Ok(mut searcher) = self.searcher.lock() {
                        searcher.set_hash_mb(self.hash_mb);
                    }
                }
            }
            "nnueclamp" => {
                if let Ok(cp) = option_value.trim().parse::<i32>() {
                    let clamped = cp.clamp(MIN_NNUE_CLAMP_CP, MAX_NNUE_CLAMP_CP);
                    if let Ok(mut searcher) = self.searcher.lock() {
                        searcher.set_nnue_clamp_cp(clamped);
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_ucinewgame(&mut self) {
        self.stop_and_join();
        self.pos = Chess::default();
        self.history_hashes.clear();
        if let Ok(mut searcher) = self.searcher.lock() {
            searcher.clear();
        }
    }

    fn handle_position(&mut self, line: &str) {
        self.stop_and_join();

        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 2 {
            return;
        }

        let moves_idx = tokens.iter().position(|t| *t == "moves");
        let mut new_pos = match tokens[1] {
            "startpos" => Chess::default(),
            "fen" => {
                let fen_end = moves_idx.unwrap_or(tokens.len());
                if fen_end <= 2 {
                    return;
                }
                let fen_str = tokens[2..fen_end].join(" ");
                match fen_str.parse::<Fen>() {
                    Ok(fen) => match fen.into_position(CastlingMode::Standard) {
                        Ok(p) => p,
                        Err(e) => {
                            let mut out = io::stdout().lock();
                            let _ = writeln!(out, "info string Invalid FEN position: {e}");
                            let _ = out.flush();
                            return;
                        }
                    },
                    Err(e) => {
                        let mut out = io::stdout().lock();
                        let _ = writeln!(out, "info string Failed to parse FEN: {e}");
                        let _ = out.flush();
                        return;
                    }
                }
            }
            _ => return,
        };

        let mut hashes = Vec::new();
        if let Some(mi) = moves_idx {
            for &mv_str in &tokens[mi + 1..] {
                hashes.push(position_hash(&new_pos));
                let Ok(uci) = mv_str.parse::<UciMove>() else {
                    break;
                };
                let Ok(mv) = uci.to_move(&new_pos) else {
                    break;
                };
                new_pos.play_unchecked(&mv);
            }
        }

        self.pos = new_pos;
        self.history_hashes = hashes;
    }

    fn handle_go(&mut self, line: &str) {
        self.stop_and_join();

        let tokens: Vec<&str> = line.split_whitespace().collect();
        let mut movetime: Option<u64> = None;
        let mut nodes: Option<u64> = None;
        let mut depth: Option<u8> = None;
        let mut wtime: Option<u64> = None;
        let mut btime: Option<u64> = None;
        let mut winc: u64 = 0;
        let mut binc: u64 = 0;
        let mut movestogo: Option<u64> = None;
        let mut infinite = false;

        let mut i = 1;
        while i < tokens.len() {
            match tokens[i] {
                "movetime" if i + 1 < tokens.len() => {
                    movetime = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "nodes" if i + 1 < tokens.len() => {
                    nodes = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "depth" if i + 1 < tokens.len() => {
                    depth = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "wtime" if i + 1 < tokens.len() => {
                    wtime = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "btime" if i + 1 < tokens.len() => {
                    btime = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "winc" if i + 1 < tokens.len() => {
                    winc = tokens[i + 1].parse().unwrap_or(0);
                    i += 2;
                }
                "binc" if i + 1 < tokens.len() => {
                    binc = tokens[i + 1].parse().unwrap_or(0);
                    i += 2;
                }
                "movestogo" if i + 1 < tokens.len() => {
                    movestogo = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "infinite" => {
                    infinite = true;
                    i += 1;
                }
                _ => {
                    i += 1;
                }
            }
        }

        // Compute clock-based movetime if wtime/btime was provided without explicit movetime.
        let computed_time_ms = if let Some(mt) = movetime {
            Some(mt)
        } else if !infinite && nodes.is_none() && depth.is_none() {
            let (our_time, our_inc) = match self.pos.turn() {
                Color::White => (wtime, winc),
                Color::Black => (btime, binc),
            };
            our_time.map(|rem| {
                let mtg = movestogo.unwrap_or(30).max(1);
                let base = rem / mtg + (our_inc * 3) / 4;
                let max_safe = (rem / 3).max(10);
                base.clamp(10, max_safe)
            })
        } else {
            None
        };

        let is_unbounded =
            infinite || (computed_time_ms.is_none() && nodes.is_none() && depth.is_none());

        self.stop_flag.store(false, Ordering::SeqCst);
        self.search_is_infinite = is_unbounded;

        let limits = SearchLimits {
            max_nodes: nodes,
            max_time_ms: computed_time_ms,
            max_depth: depth,
            stop_flag: Some(Arc::clone(&self.stop_flag)),
            multi_pv: 1,
        };

        let pos = self.pos.clone();
        let history = self.history_hashes.clone();
        let model = Arc::clone(&self.model);
        let style = self.style;
        let searcher = Arc::clone(&self.searcher);

        let handle = thread::spawn(move || {
            let mut guard = match searcher.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };

            let mut on_info = |info: &SearchInfo| {
                let score_str = format_uci_score(info.score_cp);
                let pv_str = info
                    .pv
                    .iter()
                    .map(|m| UciMove::from_standard(m).to_string())
                    .collect::<Vec<_>>()
                    .join(" ");

                let mut out = io::stdout().lock();
                let _ = writeln!(
                    out,
                    "info depth {} seldepth {} score {} nodes {} nps {} time {} pv {}",
                    info.depth,
                    info.seldepth,
                    score_str,
                    info.nodes,
                    info.nps,
                    info.time_ms,
                    pv_str
                );
                let _ = out.flush();
            };

            let result = guard.search_with_history(
                &pos,
                &model,
                style,
                &limits,
                &history,
                Some(&mut on_info),
            );

            let best_str = result
                .best_move
                .as_ref()
                .map(|m| UciMove::from_standard(m).to_string())
                .unwrap_or_else(|| "0000".to_string());

            let mut out = io::stdout().lock();
            let _ = writeln!(out, "bestmove {best_str}");
            let _ = out.flush();
        });

        self.search_thread = Some(handle);
    }
}

fn format_uci_score(score_cp: i32) -> String {
    if score_cp >= MATE_THRESHOLD {
        let plies = (MATE_SCORE - score_cp).max(1);
        let moves = (plies + 1) / 2;
        format!("mate {moves}")
    } else if score_cp <= -MATE_THRESHOLD {
        let plies = (MATE_SCORE + score_cp).max(1);
        let moves = (plies + 1) / 2;
        format!("mate -{moves}")
    } else {
        format!("cp {score_cp}")
    }
}

fn main() {
    let config = parse_cli_args();
    let mut engine = UciEngine::from_config(config);

    let stdin = io::stdin();
    let mut line = String::new();

    loop {
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => {
                // EOF on stdin: allow finite searches to finish and emit bestmove.
                engine.join_on_eof();
                break;
            }
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let cmd = trimmed.split_whitespace().next().unwrap_or("");
                match cmd {
                    "uci" => engine.handle_uci(),
                    "isready" => engine.handle_isready(),
                    "setoption" => engine.handle_setoption(trimmed),
                    "ucinewgame" => engine.handle_ucinewgame(),
                    "position" => engine.handle_position(trimmed),
                    "go" => engine.handle_go(trimmed),
                    "stop" => engine.stop_and_join(),
                    "quit" => {
                        engine.stop_and_join();
                        break;
                    }
                    _ => {}
                }
            }
            Err(_) => {
                engine.stop_and_join();
                break;
            }
        }
    }
}
