# Legal Notice & Third-Party Attributions

## Bytal Engine

Copyright (c) 2026 kyretip

Bytal Engine is free software licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**.
See the complete license text in [`LICENSE`](LICENSE).

---

## Third-Party Crate Dependencies

Bytal Engine links against the following direct Rust crate dependencies (all compatible with `GPL-3.0-or-later`):

- **`shakmaty` (`0.27`)** — Chess rules, board representation, and legal move generation.
  Licensed under `GPL-3.0-or-later` (Niklas Fiekas and contributors).
- **`bincode` (`1`)** — Binary serialization support. Licensed under `MIT`.
- **`serde` (`1`)** — Serialization framework. Licensed under `MIT OR Apache-2.0`.
- **`rand` (`0.8`)** & **`rand_chacha` (`0.3`)** — Deterministic PRNG utilities. Licensed under `MIT OR Apache-2.0`.

All transitive dependencies verified via `cargo tree` use permissive licenses (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `Unicode-3.0`) or `GPL-3.0+`, with zero licensing conflicts.

---

## Neural Network Weights (`model/bytal.bin`)

`model/bytal.bin` (`197,152` bytes) is an original, custom-designed Mini-NNUE network (`768 -> 64 -> 1`, SCReLU activation) trained independently for Bytal Engine. During offline supervised distillation, external Stockfish 19 scalar Depth-10 centipawn evaluation outputs were used strictly as training targets. **No Stockfish source code, derivative architecture, or `.nnue` weight files are included in this repository or its binary releases.**
