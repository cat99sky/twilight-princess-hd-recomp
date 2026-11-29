# Wall-clock input and ground-contact baseline

The Japanese v32 1-1 benchmark uses a hidden 3840×2160 Vulkan window on a SteamOS RX 7900 XT. It reuses the save and pre-course inputs from the [motion baseline](README.md). At the first controller-0 poll at or after swap 6250, it starts a monotonic clock. The script holds right from 100 to 5300 ms and jump from 2750 to 3470 ms. `[wall-pad]` logs when the guest actually samples each change. The two runs observed corresponding input edges within 0.05 ms of each other.

For this alternate diagnostic build, select the same JP v32 RPX hash as in the motion baseline, use a fresh output directory, and build `wwhd` with the following target options **in place of** the binary snapshot probe:

```cmake
target_sources(wwhd PRIVATE tools/bench/yww_motion/wall_clock.cpp)
foreach(sym ppc_dispatch ppc_watch_store _ZN8crashrec4readEi
            imp_gx2_GX2DrawEx imp_gx2_GX2DrawIndexedEx imp_gx2_GX2SwapScanBuffers)
    target_link_options(wwhd PRIVATE "LINKER:--wrap=${sym}")
endforeach()
```

Use `WWHD_NO_HOST_INPUT=1`, leave the game's `WWHD_WATCH_STORE` unset, and disable frame captures in the measurement window. For the original-speed run use `WWHD_INTERP=0`. For the accelerated comparison use `WWHD_INTERP=1 WWHD_INTERP_FPS=120`. Allow at least 5.6 seconds of wall time after the control handoff. `[contact]` records each completed player update, its entry timestamp and the draw and swap counters. `[writer]` records the native return address of changed guest stores. Resolve these addresses with `addr2line -f -e <same unstripped executable>`.

| Observed in the segment nearest 250–5250 ms | Original speed | Accelerated comparison |
| --- | ---: | ---: |
| Independent player updates/s | 59.94 | 119.88 |
| Draw-end task calls/s | 59.94 | 119.88 |
| GX2 swaps/s | 59.94 | 119.88 |
| X nearest 500 ms, from a starting X of 38.5 | 41.2382 | 45.2382 |

Counter rates use the difference between endpoint counts divided by actual elapsed time. The update count comes from the number of player callbacks between those endpoints. `[contact]` also counts indexed and non-indexed GX2 draw commands separately from the draw-end task. Full-scanout timing requires a visible run. The [sample CSV](wall-clock-samples.csv) records the requested and observed time for each lookup. Labels `60` and `fast` identify the two input replays. Label `pred` is a separate original-speed repeat that also sampled the collision-state source.

## Writes and landing

Recompute rates and grounded-byte transitions from any full run with the standalone Rust analyzer:

```sh
rustc --edition=2021 -O tools/bench/yww_motion/wall_clock_report.rs -o /tmp/yww-wall-report
/tmp/yww-wall-report < game.log
```

Two original-speed repeats followed the first player's physics body and controller. Hardware write sampling over 4.62 seconds caught 388 X stores and 388 Y stores, all in `02131DAC` (guest stores `02131DCC` and `02131DD0`). The same sample caught 37 writes to the controller's contact word, from `02892178` (29), `02871468` (4) and `028714FC` (4).

A separate guest entry trace filtered that setter by the first player's body pointer. Between completed player callbacks 6250 and 6570 it observed 854 calls returning to `02313DC4` and 619 returning to `02314D98`. The first path adds supplied X and Y deltas to the current body position at `02313D98` and `02313DA8` inside `02313D78`. The second passes absolute coordinates. Either path may run several times per update. To repeat the caller check, read the handle through `player+59C`, read the first body through `handle+6C`, and set `WWHD_WATCH=02131DAC WWHD_WATCH_IF=3=<body-address-in-hex>` with a sufficiently large `WWHD_WATCH_LIMIT` for the interval.

* The first player's position setter writes X at guest PC `0280E0D8` and Y at `0280E0E0`. Store tracing and stack sampling showed the path `028F5C9C → 028FE6F8 → 028F224C → 0280E098`. The setter copies the resolved coordinates. Upstream, `028FE6F8` gets the position from the player's physics handle at offset `59C`, via `02312D9C`.
* The `PlCollision` method at `029001F8` reads its owner, obtains the controller through `player[4FC] → part[28]`, and tests whether the controller word at `1C` is zero. The player's callback mirrors that word at `player+45C` (store PC `028F477C`). In the original-speed repeat the live source predicate agreed with the separate `player+524` byte on all 336 callback exits. The byte's set and clear writers resolved to `0204B410` and `0204B474`.
* With the wall-timed jump, the original-speed repeat left the grounded state at 2769.75 ms (6416), and returned at 3770.79 ms (6476). In the earlier, frame-scheduled trace, the same player's state and byte report landing at 6489; position had already reached the starting height at 6488. The two schedules used different jump-hold durations.

Increasing clock frequency alone changes running speed and leads to different terrain by the time the same jump input arrives. A native 120 Hz implementation needs a shorter simulation step before collision resolution. Scaling the setter's output would leave the upstream collision calculation on a different trajectory.
