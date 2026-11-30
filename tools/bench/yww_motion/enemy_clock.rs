// Join a single enemy's action transitions to the measured player clock.
use std::collections::BTreeMap;
use std::error::Error;
use std::io::{self, BufRead};

fn main() -> Result<(), Box<dyn Error>> {
    let arg = std::env::args()
        .nth(1)
        .ok_or("expected a hexadecimal enemy object address")?;
    let target = u32::from_str_radix(arg.trim_start_matches("0x"), 16)?;
    let mut times = BTreeMap::new();
    let mut enemy = BTreeMap::new();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        match fields.next() {
            Some("[contact]") => {
                let frame: u64 = fields.next().ok_or("missing contact frame")?.parse()?;
                let ms: f64 = fields.next().ok_or("missing time")?.parse()?;
                if !ms.is_finite() || times.insert(frame, ms).is_some() {
                    return Err("invalid time or duplicate contact frame".into());
                }
            }
            Some("[enemy]") => {
                let frame: u64 = fields.next().ok_or("missing enemy frame")?.parse()?;
                let object = u32::from_str_radix(fields.next().ok_or("missing object")?, 16)?;
                if object != target {
                    continue;
                }
                let _controller = fields.next().ok_or("missing controller")?;
                let action: u32 = fields.next().ok_or("missing action")?.parse()?;
                let substate: u32 = fields.next().ok_or("missing substate")?.parse()?;
                let tick: u32 = fields.next().ok_or("missing tick")?.parse()?;
                let x: f64 = fields.next().ok_or("missing X")?.parse()?;
                if !x.is_finite() || enemy.insert(frame, (action, substate, tick, x)).is_some() {
                    return Err("invalid position or duplicate enemy frame".into());
                }
            }
            _ => {}
        }
    }
    let mut previous = None;
    println!("frame,ms,action,substate,tick,x");
    for (frame, (action, substate, tick, x)) in enemy {
        if let Some(ms) = times.get(&frame) {
            if previous != Some((action, substate)) {
                println!("{frame},{ms:.3},{action},{substate},{tick},{x:.6}");
                previous = Some((action, substate));
            }
        }
    }
    previous.ok_or("no enemy samples in the measured player window")?;
    Ok(())
}
