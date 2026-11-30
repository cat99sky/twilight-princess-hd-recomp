use std::{
    env,
    fs::File,
    io::{BufRead, BufReader},
};

#[derive(Debug, PartialEq)]
struct State {
    action: u32,
    phase: u32,
    ticks: u32,
    x: f64,
}

fn trace(path: &str, handoff: u64) -> Result<Vec<(u64, State)>, String> {
    let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut first = None;
    let mut rows: Vec<(u64, State)> = Vec::new();
    let mut reached_handoff = false;
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if !line.starts_with("[enemy] ") {
            continue;
        }
        let w: Vec<_> = line.split_whitespace().collect();
        let invalid = || format!("{path}: malformed enemy sample: {line}");
        if w.len() != 8 {
            return Err(invalid());
        }
        let frame: u64 = w[1].parse().map_err(|_| invalid())?;
        let (enemy, controller) = first.get_or_insert_with(|| (w[2].to_owned(), w[3].to_owned()));
        if enemy != w[2] || controller != w[3] {
            continue;
        }
        if let Some((previous, _)) = rows.last() {
            if previous.checked_add(1) != Some(frame) {
                return Err(format!(
                    "{path}: enemy samples jump from {previous} to {frame}"
                ));
            }
        }
        if frame >= handoff {
            reached_handoff = true;
            break;
        }
        let state = State {
            action: w[4].parse().map_err(|_| invalid())?,
            phase: w[5].parse().map_err(|_| invalid())?,
            ticks: w[6].parse().map_err(|_| invalid())?,
            x: w[7].parse().map_err(|_| invalid())?,
        };
        if !state.x.is_finite() {
            return Err(invalid());
        }
        rows.push((frame, state));
    }
    if rows.is_empty() || !reached_handoff {
        return Err(format!("{path}: incomplete pre-handoff trace"));
    }
    Ok(rows)
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if !(4..=5).contains(&args.len()) {
        return Err("usage: compare_spawn LOG_A LOG_B HANDOFF_A [HANDOFF_B]".into());
    }
    let end = args[3].parse().map_err(|_| "invalid handoff frame")?;
    let a = trace(&args[1], end)?;
    let other_end = match args.get(4) {
        Some(s) => s.parse().map_err(|_| "invalid second handoff frame")?,
        None => end,
    };
    let b = trace(&args[2], other_end)?;
    println!(
        "Spawn frames {} / {}. Last pre-handoff samples {:?} / {:?}",
        a[0].0,
        b[0].0,
        a.last(),
        b.last()
    );
    for (n, (l, r)) in a.iter().zip(&b).enumerate() {
        if l.1 != r.1 {
            return Err(format!(
                "enemy update {n}: frame {} {:?} versus frame {} {:?}",
                l.0, l.1, r.0, r.1
            ));
        }
    }
    if a.len() != b.len() {
        return Err(format!("unequal update counts {} / {}", a.len(), b.len()));
    }
    println!("All {} enemy updates matched.", a.len());
    Ok(())
}
