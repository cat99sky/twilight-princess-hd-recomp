// Read a Wayland long-replay log from stdin. Use the shared player-clock
// window for display and simulation rates, and AX's own clock for PCM.
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::{self, BufRead};

fn main() -> Result<(), Box<dyn Error>> {
    let mut player = Vec::new();
    let mut shown = BTreeMap::new();
    let mut discarded = BTreeSet::new();
    let mut audio = Vec::new();
    let mut extents = BTreeSet::new();
    let mut clock = None;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["[display-extent]", w, h] => {
                extents.insert((w.parse::<u32>()?, h.parse::<u32>()?));
            }
            ["[display-clock]", id] => clock = Some(id.parse::<u32>()?),
            ["[contact]", frame, ms, _, x, y, _, _, _, root, swap] => {
                player.push((
                    frame.parse::<u64>()?,
                    ms.parse::<f64>()?,
                    x.parse::<f64>()?,
                    y.parse::<f64>()?,
                    root.parse::<u64>()?,
                    swap.parse::<u64>()?,
                ));
            }
            ["[display-present]", frame, ns, _, seq, flags] => {
                if shown
                    .insert(
                        frame.parse::<u64>()?,
                        (
                            ns.parse::<u64>()?,
                            seq.parse::<u64>()?,
                            flags.parse::<u32>()?,
                        ),
                    )
                    .is_some()
                {
                    return Err("multiple TV commits reported for one game frame".into());
                }
            }
            ["[display-discard]", frame] => {
                discarded.insert(frame.parse::<u64>()?);
            }
            ["[audio-clock]", ns, frames, peak] => {
                audio.push((
                    ns.parse::<u64>()?,
                    frames.parse::<u64>()?,
                    peak.parse::<u32>()?,
                ));
            }
            _ => {}
        }
    }
    if extents != BTreeSet::from([(3840, 2160)]) || clock != Some(1) {
        return Err(format!(
            "4K TV swapchain and CLOCK_MONOTONIC required: {extents:?}, {clock:?}"
        )
        .into());
    }
    let first = player
        .iter()
        .position(|p| p.1 >= 500.)
        .ok_or("missing start")?;
    let last = player
        .iter()
        .rposition(|p| p.1 <= 40500.)
        .ok_or("missing end")?;
    if last <= first || player[last].1 - player[first].1 < 39000. {
        return Err("less than 39 seconds of player measurements".into());
    }
    let (a, b) = (player[first], player[last]);
    let seconds = (b.1 - a.1) / 1000.;
    println!("game_frames={}..{} elapsed_s={seconds:.3} player_hz={:.3} draw_root_hz={:.3} swap_hz={:.3}",
             a.0,b.0,(last-first) as f64/seconds,(b.4-a.4) as f64/seconds,(b.5-a.5) as f64/seconds);
    for ms in [500., 5000., 10000., 20000., 30000., 40000.] {
        let p = player
            .iter()
            .min_by(|x, y| (x.1 - ms).abs().total_cmp(&(y.1 - ms).abs()))
            .unwrap();
        println!("sample_ms={:.1} x={:.4} y={:.4}", p.1, p.2, p.3);
    }
    let samples: Vec<_> = shown.range(a.0..=b.0).map(|(_, s)| *s).collect();
    let drops = discarded.range(a.0..=b.0).count();
    println!(
        "presented={} discarded={} unaccounted={}",
        samples.len(),
        drops,
        (b.0 - a.0 + 1) as i64 - samples.len() as i64 - drops as i64
    );
    if samples.len() < 2 {
        return Err("no usable compositor presentation interval".into());
    }
    let mut delta = Vec::new();
    let mut same = 0;
    for pair in samples.windows(2) {
        let dt = pair[1]
            .0
            .checked_sub(pair[0].0)
            .ok_or("presentation clock went backwards")?;
        if dt == 0 {
            same += 1;
        } else {
            delta.push(dt);
        }
    }
    if delta.is_empty() {
        return Err("no distinct presentation timestamps".into());
    }
    let elapsed = (samples.last().unwrap().0 - samples[0].0) as f64 / 1e9;
    delta.sort_unstable();
    let quantile = |p: f64| delta[(p * delta.len() as f64).ceil() as usize - 1] as f64 / 1e6;
    let flags = samples.iter().map(|s| s.2).collect::<BTreeSet<_>>();
    println!("distinct_present_hz={:.3} same_timestamp={same} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3} max_ms={:.3} flags={flags:?}",
             delta.len() as f64/elapsed,quantile(0.50),quantile(0.95),quantile(0.99),quantile(1.));
    let bins: Vec<_> = audio
        .iter()
        .filter(|s| (500_000_000..=40_500_000_000).contains(&s.0))
        .collect();
    let start = bins.first().ok_or("missing audio bins")?;
    let end = bins.last().unwrap();
    if end.0 <= start.0 {
        return Err("no usable audio interval".into());
    }
    println!(
        "pcm_frames_per_sec={:.2} non_silent_bins={}/{}",
        (end.1 - start.1) as f64 * 1e9 / (end.0 - start.0) as f64,
        bins.iter().filter(|p| p.2 > 0).count(),
        bins.len()
    );
    Ok(())
}
