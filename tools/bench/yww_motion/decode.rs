//! Decode the Linux x86-64 probe's paired snapshots into one row per callback.
use std::env;
use std::fs;
use std::io::{self, Write};

const HEADER: usize = 20;
const RECORD: usize = HEADER + 4096;

fn word(record: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(record[offset..offset + 4].try_into().unwrap())
}

fn timestamp(record: &[u8]) -> u64 {
    u64::from_le_bytes(record[12..HEADER].try_into().unwrap())
}

fn position(record: &[u8]) -> [f32; 3] {
    [0xa0, 0xa4, 0xa8].map(|offset| {
        let i = HEADER + offset;
        f32::from_be_bytes(record[i..i + 4].try_into().unwrap())
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args_os().nth(1).ok_or("usage: decode TRACE.bin")?;
    let data = fs::read(path)?;
    if data.is_empty() || data.len() % (2 * RECORD) != 0 {
        return Err("empty trace or incomplete callback pair".into());
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "swap,object,enter_ns,exit_ns,x_before,y_before,z_before,x_after,y_after,z_after"
    )?;
    for pair in data.chunks_exact(2 * RECORD) {
        let (before, after) = pair.split_at(RECORD);
        if before[..8] != after[..8]
            || word(before, 8) != 0
            || word(after, 8) != 1
            || timestamp(after) < timestamp(before)
        {
            return Err("unmatched callback entry and exit".into());
        }
        write!(
            out,
            "{},0x{:08x},{},{}",
            word(before, 0),
            word(before, 4),
            timestamp(before),
            timestamp(after)
        )?;
        for value in position(before).into_iter().chain(position(after)) {
            write!(out, ",{value}")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
