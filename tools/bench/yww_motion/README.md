# Yoshi 1-1 player motion baseline

The [wall-clock follow-up](wall-clock.md) records the position writers, grounded-state transition and independent draw counts under the same timed controls at two clock rates.

The [native substep experiment](substep.md) tests changes to running and jumping against that baseline in a separate diagnostic build.

This developer-only capture measures the Japanese v32 player's callback independently of the GX2 exchange counter on x86-64 Linux. The guest PC is `028F5C9C`. The task dispatcher calls it at `02BD7C84` with the player object in r3. The corresponding method pointer at `1020E120` belongs to the `Player00` virtual table. The callback copies three words from object offsets `A0/A4/A8` to `5B0/5B4/5B8` on entry.

Use a separate build of the runtime for RPX SHA-256 `b403574f845cb3375444dbd10a3d6c16bf2e916a36079ef803cfe981caaf0005`. In a diagnostic checkout, add these two lines after CMake defines the `wwhd` executable and build it using the normal Yoshi settings:

```cmake
target_sources(wwhd PRIVATE tools/bench/yww_motion/probe.c)
target_link_options(wwhd PRIVATE "LINKER:--wrap=ppc_dispatch")
```

Start the diagnostic binary in a fresh writable directory using the save copy, process-local input and Vulkan configuration in the [1-1 replay report](../../../docs/yww-steamos-frame-pacing.md). Set `WWHD_INTERP=0`. Run through exchange 6560 or later. Preserve the directory containing `player-trace.bin`. The probe records 4 KiB of guest object memory immediately before and after each matching callback in the inclusive range 6220–6550, with monotonic timestamps. The guest swap counter labels each call. Call counts come from the wrapper, independently of that counter. Full snapshots are for local investigation. The CSV exports only the three selected fields.

```sh
rustc --edition=2021 -O tools/bench/yww_motion/decode.rs -o /tmp/yww-motion-decode
/tmp/yww-motion-decode /path/to/player-trace.bin > player-motion.csv
```

Compare the pre/post columns within one callback to locate motion updates, then compare consecutive rows for travel distance and timing. Changing the game speed changes the meaning of a frame-indexed input replay. A 60/120 gameplay comparison requires the same inputs scheduled by elapsed time. The probe does not measure physical presentation or identify each contact solver.

## SteamOS 60 Hz baseline

The [recorded 1-1 trace](baseline-1-1.csv) contains 331 consecutive entry/exit pairs from one player object over swaps 6220 through 6550. All 331 exit snapshots contained the entry position at offsets `5B0/5B4/5B8`. Position changed inside 300 calls. The raw snapshot SHA-256 is `e04095e637168f836f5ea1b6c019acd5e37d6325005d5edab0ce452d284c3460`. The cached Vulkan runtime ran at 3840×2160 in a hidden SteamOS window on an RX 7900 XT. Timestamps in the CSV are host monotonic nanoseconds, including scheduling and capture overhead.

| Measurement | Observed value |
| --- | ---: |
| Stationary position before the right input (6220–6249) | X 38.5, Y 63.025 |
| Rightward travel between entries 6280 and 6310 | 5.00004 world units in 500.44 ms |
| First rise after the scripted jump | 6412 |
| Highest point before the character returned to the starting height | 6433, +4.60142 world units |
| First return to starting height | 6488, 1264.68 ms after first rise |

An independent run with `WWHD_TRACE_SWAP=7200` and `WWHD_TRACE_VPAD=20000` counted 600 VPAD reads and 300 swaps between the log markers for 6250 and 6550. The runtime's swap trace reaches `gfl::DrawEndRootTask` at guest entry `02BD89A0`. The player trace instead observes writes during the callback at `028F5C9C`. The coordinate samples identify where to start narrowing the movement and ground-contact writers; the first return to starting height is a position observation.
