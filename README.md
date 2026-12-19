# Bytal Engine

<p align="center">
  <img src="assets/bytal-logo.jpg" alt="Bytal Engine Logo" width="180" />
</p>

**Bytal Engine** is a compact, aggressive Rust UCI chess engine powered by a custom **197 KB (`197,152`-byte)** Mini-NNUE network (`model/bytal.bin`).

Rather than shipping another multi-megabyte, passive, draw-seeking engine clone, Bytal Engine is built around a focused engineering goal: **fit the entire neural network comfortably inside CPU cache** to maximize single-thread throughput, tactical sharpness, and dominant, initiative-driven attacking chess.

---

## Architecture & Engineering Highlights

- **Hybrid 197 KB Mini-NNUE Evaluation (`768 → 64 → 1`, SCReLU):**
  - Combines classical material, a fast O(1) bitboard positional layer (`dominant_eval` covering asymmetric mobility, pin tension, king-ring pressure, and passed pawns), and a quantized **`i16` AVX2 SIMD** Mini-NNUE residual (`model/bytal.bin`, exact size `197,152` bytes).
  - Uses a **lazy dual-perspective incremental accumulator** (`push/pop`) with scalar fallback on non-AVX2 CPUs.
  - Calibrated at the experimentally validated **`NnueClamp = 220`** residual bound and neutral **`Contempt = 0`** draw evaluation (phase- and score-tapered dynamic contempt activates only when explicitly enabled via UCI `Contempt > 0`).
- **Search Core:**
  - Iterative Deepening Principal Variation Search (PVS) with Aspiration Windows.
  - Quiescence Search (captures, promotions, and checking sacrifices) + Static Exchange Evaluation (`SEE`).
  - Zero-allocation bitboard legal TT-move decoding (`decode_legal_tt_move`) with TT-first lazy move ordering and incremental selection sort.
  - Out-of-line `ProbCut` (lean shallow-ply stack frames), Safe Singular Extensions, Check & Forced-Move Extensions, Null-Move Pruning, Improving-aware LMR / RFP / LMP, Capture & Continuation History, and `seldepth` reporting.
  - Cache-aligned large-RAM Transposition Table (`Hash = 1..2048 MB`) with interior endgame pattern recognizers (`KQvK`, `KRvK`, `KRRvK`, `KBBvK`).
- **Single-Thread Throughput:**
  - **~1.3M – 1.8M NPS** single-thread (`Hash = 256 MB`, X-Ray benchmarks across middlegame, tactical, and endgame positions) with a minimal L1/L2 cache footprint.
- **Dependency Transparency & Roadmap Note:**
  - Chess rules, board state, and full move generation currently rely on [`shakmaty`](https://crates.io/crates/shakmaty). While `decode_legal_tt_move` bypasses `shakmaty::legal_moves()` on TT cutoffs, replacing the remaining `shakmaty::legal_moves()` / `Chess::clone()` hot path with a custom in-place bitboard make/unmake layer is the primary remaining speed lever (+1.5–2.0 ply potential) for future releases.

---

## Training Methodology & Evolution (Aggressive Lineage)

Bytal Engine's weights (`model/bytal.bin`) evolved through three disciplined stages without adding a single byte to the 197 KB architecture:

1. **Stage 1 — Evolutionary Self-Play Roots:**
   Adversarial self-play forged the engine's aggressive, initiative-first tactical identity (ALFA lineage) paired with `dominant_eval` (`default_aggression = 0.80`).
2. **Stage 2 — Stockfish 19 Depth-8 Distillation (`lite+ v1.0`):**
   Fine-tuned on 225,000 quiet middlegame and endgame positions labeled by Stockfish 19 at Depth 8, delivering **`+119.1 ± 69.6 Elo`** (`+62 =9 -29`, `66.5%`) over the self-play baseline inside the exact same 197 KB footprint.
3. **Stage 3 — 100% Stockfish 19 Depth-10 + Decision-Band Focus (`lite+ v2.0 → bytal.bin`):**
   - Trained on **540,526** unique, phase-balanced quiet positions (`27.6%` Middlegame, `30.0%` Late-Middlegame, `42.4%` Endgame) combining archive games, 400 DAgger games against SF19 2800/2900, and 1-ply quiet neighbor expansion — **100% freshly labeled at Stockfish 19 Depth 10**, with dead/mate extremes (`|eval| > 1500 cp`) filtered out.
   - **197 KB Capacity Optimization:** Applied **`1.60x` sample weighting** to the critical decision band (`|eval| <= 300 cp`), down-weighted decided extremes (`0.45x` / `0.15x`), and trained with **Cosine LR decay** + **Anchor L2** regularization to patch positional and endgame blind spots without erasing aggressive character.
   - Delivered a further **`+130.9 ± 65.1 Elo`** (`+58 =20 -22`, `68.0%`) and drove critical `±300 cp` validation MAE down to **`119.9 cp`**.

| Milestone | Size | Validation / Match Gain | Cumulative Gain |
| --- | :---: | --- | :---: |
| Self-Play Baseline | `197,152 B` | Aggressive core established | — |
| `lite+ v1.0` (SF19 Depth 8, 225k) | `197,152 B` | `+119.1 ± 69.6 Elo` (`66.5%`, 100 games) | `+119 Elo` |
| **`bytal.bin` (`lite+ v2.0`, SF19 Depth 10, 540k)** | **`197,152 B`** | **`+130.9 ± 65.1 Elo`** (`68.0%`, 100 games) | **~`+250 Elo`** |

---

## Strength & Benchmarks

All matches below were executed under identical, reproducible conditions:
**`3s + 0.05s`** ultra-blitz · **`Hash = 64 MB`** · **`NnueClamp = 220`** · **`Contempt = 0`** · **`Threads = 1`** · **8 parallel games** · balanced color-swapped openings · **0 crashes, 0 illegal moves, 0 timeouts across the full 660-game validation suite (280 games for `bytal.bin` detailed below)**.

### Self-Evolution A/B (`bytal.bin` vs `lite+ v1.0`)

| Matchup | Games | W-D-L | Score % (W / B) | Draw % | Avg Moves | Elo (`±95% CI`) |
| --- | ---: | :---: | :---: | :---: | ---: | :---: |
| **`bytal.bin` (`v2.0`)** vs `lite+ v1.0` | 100 | **`+58 =20 -22`** | **68.00%** (`67% / 69%`) | 20.0% | 63.5 | **`+130.9 ± 65.1`** |

### Stockfish 19 `UCI_LimitStrength` Ladder (180 Games)

| Opponent | Games | W-D-L | Score % | White % / Black % | Avg Depth (Bytal / SF19) |
| --- | ---: | :---: | :---: | :---: | :---: |
| Stockfish 19 (`UCI_Elo = 2600`) | 60 | `+13 =15 -32` | **34.17%** | `26.7% / 41.7%` | `9.04 / 11.09` |
| Stockfish 19 (`UCI_Elo = 2700`) | 60 | `+6 =19 -35` | **25.83%** | `23.3% / 28.3%` | `10.02 / 11.54` |
| Stockfish 19 (`UCI_Elo = 2800`) | 60 | `+4 =18 -38` | **21.67%** | `26.7% / 16.7%` | `9.67 / 11.26` |
| **Combined Logistic MLE** | **180** | **`+23 =52 -105`** | **27.22%** | — | **`2520.5 ± 46.9` SF19 Elo** |

> **Benchmark Context:** This `2520.5 ± 46.9` SF19 MLE rating was measured at `3s + 0.05s` (~100 ms/move, ~9.5 ply average depth under 8-way CPU concurrency). In standard single-thread blitz (`3+0`, `5+0`) and rapid time controls, Bytal Engine searches noticeably deeper (`13–15+` ply) and scales meaningfully stronger in practical play.

---

## Build & Usage (Standard UCI)

### Quick Start (Pre-built Binary — No Rust Required)

Windows (`x86_64`) users can run Bytal Engine immediately without installing Rust or Cargo:

1. Download **`bytal-engine-v1.0.0-windows-x86_64.zip`** from the [**Latest GitHub Release**](https://github.com/kyretip/bytal/releases/latest).
2. Extract the archive to any folder (keep `bytal.exe` and the `model/bytal.bin` folder together).
3. Run `bytal.exe` directly or register it as a **UCI** engine in **CuteChess, Arena, En Croissant, or BanksiaGUI** — `model/bytal.bin` is detected and loaded automatically.

### Prerequisites (Build from Source)
- Rust toolchain (`1.75+`, Cargo)

### Build from Source

```bash
git clone https://github.com/kyretip/bytal.git
cd bytal
cargo build --release
```

The compiled UCI binary is produced at:
- **Windows:** `target/release/bytal.exe`
- **Linux / macOS:** `target/release/bytal`

When launched from the repository root (or when `model/bytal.bin` is placed alongside the binary), Bytal Engine **automatically loads `model/bytal.bin`** with zero extra flags.

### CLI Flags & UCI Options

| UCI Option | Type | Default | Range | Notes |
| --- | :---: | :---: | :---: | --- |
| `Weights` | string | `model/bytal.bin` | file path | Auto-detected relative to CWD or binary; overrideable via `--weights <path>` |
| `Hash` | spin | `32` | `1 .. 2048` | Transposition Table size in MB (`64`–`256` recommended for blitz/analysis) |
| `NnueClamp` | spin | `220` | `100 .. 1000` | NNUE residual clamp in centipawns (keep `220` for `bytal.bin`) |
| `Contempt` | spin | `0` | `-100 .. 100` | `0` = strictly neutral draws; `> 0` activates phase/score-tapered draw aversion |
| `Aggression` | spin | `80` | `0 .. 100` | Scales positional initiative & king-pressure heuristics (loaded from `bytal.bin`) |

### Quick UCI Terminal Session

```text
$ ./target/release/bytal
uci
id name Bytal Engine 1.0
id author kyretip
option name Weights type string default model/bytal.bin
option name Aggression type spin default 80 min 0 max 100
option name Contempt type spin default 0 min -100 max 100
option name Hash type spin default 32 min 1 max 2048
option name NnueClamp type spin default 220 min 100 max 1000
uciok
isready
readyok
ucinewgame
position startpos moves e2e4 e7e5
go movetime 500
info depth 12 seldepth 29 score cp 32 nodes 710758 nps 1518713 time 468 pv g1f3 g8f6 b1c3 b8c6 f1b5 f8b4 e1g1 e8g8 d1e2 b4e7 h2h3 d7d5
bestmove g1f3
quit
```

### GUI & Bot Integration

- **CuteChess / Arena / En Croissant / BanksiaGUI:**
  1. Register `target/release/bytal` (or `bytal.exe`) as a **UCI** engine.
  2. Set the **Working Directory** to the `bytal` folder (or copy the `model/` folder next to the executable) so `model/bytal.bin` loads automatically.
  3. Recommended tournament settings: `Hash = 64` (bullet) or `256` (blitz/rapid), `NnueClamp = 220`, `Contempt = 0`.
- **`lichess-bot`:**
  Point `engine.dir` to the `bytal` directory, `engine.name` to `target/release/bytal` (or `bytal.exe`), `engine.protocol: "uci"`, and configure `uci_options` (`Hash: 128`, `NnueClamp: 220`, `Contempt: 0`).

---

## License

Bytal Engine is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see the full text in [LICENSE](LICENSE) and third-party attributions in [NOTICE.md](NOTICE.md).

- **Third-Party Chess Rules Dependency:** Chess rules, board representation, and legal move generation use [`shakmaty`](https://crates.io/crates/shakmaty), licensed under `GPL-3.0-or-later`.
- **Original Neural Weights & Training Transparency:** `model/bytal.bin` (`197,152` bytes) is an original, custom-trained Mini-NNUE architecture (`768 → 64 → 1`, SCReLU). During offline distillation, Stockfish 19 was used solely as an external teacher to generate scalar Depth-10 centipawn evaluation targets; **no Stockfish source code or `.nnue` weight files are included in this repository**.
