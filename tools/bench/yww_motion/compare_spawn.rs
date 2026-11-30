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
    let mut declared_spawn = None;
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if let Some(header) = line.strip_prefix("[spawn-replay] spawn ") {
            let (birth, end) = header
                .split_once(" handoff ")
                .ok_or_else(|| format!("{path}: malformed replay header"))?;
            let birth: u64 = birth
                .parse()
                .map_err(|_| format!("{path}: invalid spawn frame"))?;
            let end: u64 = end
                .parse()
                .map_err(|_| format!("{path}: invalid handoff frame"))?;
            if declared_spawn.replace(birth).is_some() || end != handoff || birth >= end {
                return Err(format!("{path}: unexpected replay header: {header}"));
            }
            continue;
        }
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
    if declared_spawn.is_some_and(|birth| rows[0].0 != birth) {
        return Err(format!("{path}: trace is missing the initial enemy update"));
    }
    Ok(rows)
}

fn player_at(path: &str, handoff: u64) -> Result<(f64, f64, u8, u8), String> {
    let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if !line.starts_with("[contact] ") {
            continue;
        }
        let w: Vec<_> = line.split_whitespace().collect();
        let invalid = || format!("{path}: invalid player sample: {line}");
        if w.len() != 11 {
            return Err(invalid());
        }
        if w[1].parse::<u64>().map_err(|_| invalid())? == handoff {
            let x: f64 = w[4].parse().map_err(|_| invalid())?;
            let y: f64 = w[5].parse().map_err(|_| invalid())?;
            if !x.is_finite() || !y.is_finite() {
                return Err(invalid());
            }
            return Ok((
                x,
                y,
                u8::from_str_radix(w[6], 16).map_err(|_| invalid())?,
                u8::from_str_radix(w[7], 16).map_err(|_| invalid())?,
            ));
        }
    }
    Err(format!("{path}: missing player at handoff {handoff}"))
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
    let left = player_at(&args[1], end)?;
    let right = player_at(&args[2], other_end)?;
    if left != right {
        return Err(format!(
            "different player states at handoff: {left:?} / {right:?}"
        ));
    }
    println!(
        "All {} enemy updates and player handoff {left:?} matched.",
        a.len()
    );
    Ok(())
}
