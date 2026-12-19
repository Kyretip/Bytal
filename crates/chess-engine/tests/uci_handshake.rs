// SPDX-License-Identifier: GPL-3.0-or-later
use std::io::Write;
use std::process::{Command, Stdio};

use shakmaty::uci::UciMove;
use shakmaty::Chess;

#[test]
fn test_uci_handshake_autoload_and_go_nodes() {
    let exe = env!("CARGO_BIN_EXE_bytal");
    let mut child = Command::new(exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to launch bytal binary");

    {
        let stdin = child.stdin.as_mut().expect("stdin available");
        writeln!(stdin, "uci").unwrap();
        writeln!(stdin, "isready").unwrap();
        writeln!(stdin, "setoption name Hash value 16").unwrap();
        writeln!(stdin, "ucinewgame").unwrap();
        writeln!(stdin, "position startpos").unwrap();
        writeln!(stdin, "go nodes 2000").unwrap();
        stdin.flush().unwrap();
    }

    let output = child.wait_with_output().expect("wait for bytal");
    assert!(
        output.status.success(),
        "bytal exited with non-zero status: {:?}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    println!("[UCI Handshake Output]\n{stdout}");

    assert!(stdout.contains("id name Bytal Engine 1.0"), "missing id name");
    assert!(stdout.contains("id author kyretip"), "missing id author");
    assert!(
        stdout.contains("option name Weights type string default model/bytal.bin"),
        "missing Weights option"
    );
    assert!(
        stdout.contains("option name Aggression type spin default 80"),
        "expected model/bytal.bin (default aggression 80) to auto-load, got:\n{stdout}"
    );
    assert!(
        stdout.contains("option name Contempt type spin default 0"),
        "missing Contempt default 0"
    );
    assert!(
        stdout.contains("option name NnueClamp type spin default 220 min 100 max 1000"),
        "missing NnueClamp default 220"
    );
    assert!(stdout.contains("option name Hash type spin"), "missing Hash option");
    assert!(stdout.contains("uciok"), "missing uciok");
    assert!(stdout.contains("readyok"), "missing readyok");
    assert!(stdout.contains("info depth "), "missing search info line");
    assert!(stdout.contains(" seldepth "), "missing seldepth field");

    let bestmove_line = stdout
        .lines()
        .find(|l| l.starts_with("bestmove "))
        .expect("missing bestmove line");
    let mv_str = bestmove_line
        .split_whitespace()
        .nth(1)
        .expect("bestmove token missing");
    assert_ne!(mv_str, "0000", "bestmove must be a legal move on startpos");

    let start = Chess::default();
    let uci_mv: UciMove = mv_str.parse().expect("valid UCI move syntax");
    uci_mv
        .to_move(&start)
        .expect("bestmove must be legal in starting position");
}

#[test]
fn test_uci_fen_mate_in_one() {
    let exe = env!("CARGO_BIN_EXE_bytal");
    let mut child = Command::new(exe)
        .args(["--hash", "8"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to launch bytal binary");

    {
        let stdin = child.stdin.as_mut().expect("stdin available");
        writeln!(stdin, "uci").unwrap();
        writeln!(stdin, "isready").unwrap();
        writeln!(stdin, "position fen 6k1/5ppp/8/8/8/8/8/K2R4 w - - 0 1").unwrap();
        writeln!(stdin, "go depth 3").unwrap();
        stdin.flush().unwrap();
    }

    let output = child.wait_with_output().expect("wait for bytal");
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("bestmove d1d8"),
        "expected UCI engine to play d1d8 mate-in-1, got:\n{stdout}"
    );
    assert!(
        stdout.contains("score mate 1"),
        "expected UCI engine to report score mate 1, got:\n{stdout}"
    );
}
