// Transform one freshly generated JP v32 unit for the isolated motion benchmark.
use std::error::Error;
use std::io::{self, Read, Write};

fn main() -> Result<(), Box<dyn Error>> {
    let mut unit = String::new();
    io::stdin().read_to_string(&mut unit)?;
    if unit.contains("yww_bench_step") {
        return Err("input already contains the benchmark patch".into());
    }
    // At each site the operand is a rate, or a change of rate, per original tick.
    // Apply dt once at that site, before velocity or acceleration is clamped.
    let sites = [
        // Action 27 reads elapsed updates before testing its airborne recovery timeout.
        ("0289EAB8: 83DF01EC", "ld32("),
        ("02886234: EFFF082A", "c->f[1].ps0);"),
        ("028862D4: EFFF0828", "c->f[1].ps0);"),
        ("02886340: ED60573A", "c->f[0].ps0 *"),
        ("02886734: C01F0664", "ldf32(ea);"),
        ("028867FC: C01F0664", "ldf32(ea);"),
        ("0288689C: C17F0664", "ldf32(ea);"),
        ("02886914: C13F0660", "ldf32(ea);"),
        ("02886784: EC00582A", "c->f[11].ps0);"),
        ("0288684C: EC00382A", "c->f[7].ps0);"),
        ("02886968: ECE7602A", "c->f[12].ps0);"),
    ];
    for (marker, operand) in sites {
        let mut lines = unit.lines().filter(|line| line.contains(marker));
        let line = lines
            .next()
            .ok_or_else(|| format!("missing instruction {marker}"))?;
        if lines.next().is_some() || line.matches(operand).count() != 1 {
            return Err(format!("unexpected instruction at {marker}").into());
        }
        let patched = line.replace(operand, &format!("yww_bench_step(c->r[31]) * {operand}"));
        unit = unit.replacen(line, &patched, 1);
    }
    let mut out = io::stdout().lock();
    out.write_all(b"extern double yww_bench_step(unsigned controller);\n")?;
    out.write_all(unit.as_bytes())?;
    Ok(())
}
