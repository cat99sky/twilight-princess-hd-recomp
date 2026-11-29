// Analyze the diagnostic executable's stderr, one original-speed or candidate run at a time.
use std::error::Error;
use std::io::{self, BufRead};

struct Sample {
    ms: f64,
    x: f64,
    y: f64,
    grounded: bool,
    draws: u64,
    roots: u64,
    swaps: u64,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut samples: Vec<Sample> = Vec::new();
    let mut inputs = Vec::new();
    for line in io::stdin().lock().lines() {
        let line = line?;
        if let Some(input) = line.strip_prefix("[wall-pad] ") {
            let (ms, buttons) = input.split_once(' ').ok_or("incomplete input edge")?;
            inputs.push((ms.parse::<f64>()?, buttons.trim().parse::<u8>()?));
        }
        let Some(data) = line.strip_prefix("[contact] ") else {
            continue;
        };
        let fields: Vec<_> = data.split_whitespace().collect();
        let [frame, ms, _player, x, y, _state, ground, draws, roots, swaps] = fields[..] else {
            return Err(format!("incomplete contact record: {data}").into());
        };
        let row = Sample {
            ms: ms.parse()?,
            x: x.parse()?,
            y: y.parse()?,
            grounded: u8::from_str_radix(ground, 16)? != 0,
            draws: draws.parse()?,
            roots: roots.parse()?,
            swaps: swaps.parse()?,
        };
        if !row.ms.is_finite() || !row.x.is_finite() || !row.y.is_finite() {
            return Err("non-finite time or position".into());
        }
        if let Some(prev) = samples.last() {
            if row.ms < prev.ms
                || row.draws < prev.draws
                || row.roots < prev.roots
                || row.swaps < prev.swaps
            {
                return Err("capture timestamp or counter went backwards".into());
            }
            if prev.grounded != row.grounded {
                eprintln!("ground={} frame={frame} ms={:.2}", row.grounded, row.ms);
            }
        }
        samples.push(row);
    }
    let first = samples.first().ok_or("no contact records")?;
    if first.ms > 250.0 || samples.last().unwrap().ms < 5250.0 {
        return Err("capture does not cover 250 to 5250 ms".into());
    }
    let nearest = |ms: f64| {
        samples
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (a.ms - ms).abs().total_cmp(&(b.ms - ms).abs()))
            .unwrap()
    };
    let (i, a) = nearest(250.0);
    let (j, b) = nearest(5250.0);
    let seconds = (b.ms - a.ms) / 1000.0;
    println!("window_ms={:.4}..{:.4} updates/s={:.4} draw_roots/s={:.4} swaps/s={:.4} draw_calls/s={:.1}",
        a.ms, b.ms, (j-i) as f64 / seconds, (b.roots-a.roots) as f64 / seconds,
        (b.swaps-a.swaps) as f64 / seconds, (b.draws-a.draws) as f64 / seconds);
    let (_, position) = nearest(500.0);
    let (_, next) = nearest(1000.0);
    println!(
        "travel_500_to_1000={:.5} mean_speed={:.5}",
        next.x - position.x,
        (next.x - position.x) * 1000.0 / (next.ms - position.ms)
    );
    println!(
        "start_x={:.4} at_ms={:.4} x={:.4} displacement={:.4}",
        first.x,
        position.ms,
        position.x,
        position.x - first.x
    );
    if let [(_, 0), (press_ms, 2), (release_ms, 0)] = inputs.as_slice() {
        let grounded = samples
            .windows(2)
            .position(|pair| {
                pair[0].grounded
                    && !pair[1].grounded
                    && pair[1].ms >= *press_ms
                    && pair[1].ms <= *release_ms
            })
            .ok_or("standing jump did not leave the ground during the press")?;
        let air = &samples[grounded + 1..];
        let landing = air
            .iter()
            .position(|s| s.grounded)
            .ok_or("standing jump did not land")?;
        let apex = air[..landing]
            .iter()
            .max_by(|a, b| a.y.total_cmp(&b.y))
            .unwrap();
        println!("standing_jump press_ms={press_ms:.2} release_ms={release_ms:.2} takeoff_ms={:.2} apex_ms={:.2} landing_ms={:.2} rise={:.5} air_ms={:.2}",
            air[0].ms, apex.ms, air[landing].ms, apex.y-samples[grounded].y, air[landing].ms-air[0].ms);
    }
    Ok(())
}
