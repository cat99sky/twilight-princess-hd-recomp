# JP v32 native motion substep experiment

This diagnostic build advances the first player's movement on each real game update in World 1-1 on the RX 7900 XT. The integration interval is half of an original gameplay tick. It acts on a player's acceleration, velocity and requested displacement before terrain contact resolution. The SteamOS library now launches the native 4K60 build with empty launch options. The 120 Hz experiment is paused after reports of accelerated gameplay and frontend frame counts diverging from the game swap rate. To reproduce the archived configuration, use `YWW_FPS=120 %command%`. [Deployment and hardware measurements](https://github.com/cat99sky/steamos/blob/7ff330e0/scripts/yww/README.md)

## Reproduce

1. Follow the [wall-clock baseline](wall-clock.md) using a fresh copy of the generated C directory and the same JP v32 RPX (`b403574f845cb3375444dbd10a3d6c16bf2e916a36079ef803cfe981caaf0005`). Set CMake's `GEN_DIR` to the copy. Locate the generated unit containing both `f_02886130` and `f_028866EC`; with the tested recompiler settings it is `code_074.c`.
2. Compile the Rust transformer, write its output to a separate file, and replace that unit in the diagnostic copy after the transformer exits successfully. It checks the instruction addresses, PowerPC opcodes and translated operands, and rejects a second application.
3. Use the CMake linker wrappers from the wall-clock baseline. Add `target_compile_definitions(wwhd PRIVATE YWW_BENCH_HALF_STEP)` and `target_link_options(wwhd PRIVATE "LINKER:--wrap=f_02312E74")`. Rebuild the generated game code and `wwhd`.
4. Use the same isolated save, process-local pad controls, shader cache, and 3840×2160 Vulkan configuration. Set `WWHD_INTERP=1 WWHD_INTERP_FPS=120 YWW_HALF_MOVE=1` for the candidate. Yoshi's profiler must report zero hold passes. For the normal-speed control set `WWHD_INTERP=0`. This benchmark first resolves the player and its controller at the wall-clock handoff.
5. For an isolated standing jump, add `YWW_STANDING_JUMP=1` to both runs. The pad stays neutral horizontally. The probe requests A from 300 to 1020 milliseconds and logs the edges as the guest reads them. Compare the actual press and release times alongside the grounded transitions.

```sh
rustc --edition=2021 -O tools/bench/yww_motion/run_substep.rs -o /tmp/yww-substep
/tmp/yww-substep < "$GEN_DIR/code_074.c" > "$GEN_DIR/code_074.substep" &&
    mv "$GEN_DIR/code_074.substep" "$GEN_DIR/code_074.c"
rustc --edition=2021 -O tools/bench/yww_motion/wall_clock_report.rs -o /tmp/yww-wall-report
/tmp/yww-wall-report < game.log
```

## What changes in the simulation

The player's `PlCollision` method at `028FFDE0` splits the requested velocity into X and Y movement. The calls to `02312E74` returning to `028FFE78` and `028FFE98` copy each request into a stack-local collision work list. Each copied vector is scaled before the game queries its terrain and selects a response. The resolved coordinates and penetration corrections stay in world units.

The run controller at `02886130` advances or decays an acceleration ramp before adding acceleration to horizontal velocity. The transformation scales both updates by the step duration and retains the game's limits and initial run impulse. The air controller at `028866EC` uses the magnitudes at offsets `660` and `664` to apply acceleration to velocity, and updates the magnitudes for the next step. The experimental build also scales these increments. The player handle and controller come from the current player callback; the step conversion applies only to that controller. Timers, other actors, flutter and display presentation require separate evidence.

## SteamOS results

The [measurements](substep-results.csv) include a 60 Hz reference, a clock-only 120 Hz comparison, a displacement-only build, and the candidate. The ramp-only build also corrects horizontal acceleration. The final build adds the air controller changes. All captures used real Vulkan draws in a hidden 3840×2160 window, with process-local input, no host input and zero recorded hold passes.

| Measurement | Original | Clock only | Half displacement | Final candidate |
| --- | ---: | ---: | ---: | ---: |
| Rightward travel at wall-clock 500 ms, starting at rest | 2.73822 | 6.73825 | 3.36907 | 2.69086 |
| Travel between 500 and 1000 ms | 5.00004 | 4.40008 | 4.99992 | 4.99992 |
| Standing-jump height | 4.60142 | — | 2.55471 | 4.55014 |
| Standing-jump airborne time (ms) | 1017.69 | — | 917.59 | 1034.41 |

The first player and draw-root callbacks and GX2 swaps independently measured 119.88/s for the candidate standing jump. The A press was sampled at 300.29 ms for both the original and the candidate; release was sampled at 1034.36 and 1028.04 ms, respectively. Both runs reached peak height at approximately 668 ms. The candidate's first airborne sample came 8.29 ms earlier and its first grounded sample came 8.42 ms later. A separate control with the final binary, normal clock and the feature off measured 4.60142 units and 1017.65 ms.

In the combined run, all three counters measured 117.68/s over the common five-second interval. The guest swap intervals had P95 of 8.4 ms, P99 of 12.7 ms and a maximum of 43.9 ms. At about 1502 ms, before the scheduled A press, the original run was grounded at (51.2383, 63.0250) and the candidate was airborne at (50.1241, 63.7849). The intervals and the position difference make the remaining timing error observable. Benchmark swap intervals are logged to 0.1 ms; counts of swaps exceeding 20 ms use the same interval as the update-rate calculation.

This comparison covers the start of 1-1, including the first encounter. Whole-course event timing, cold save readback after a clear, audio synchronization, and actual visible presentations at 4K remain unverified.

## Adjacent guest frames

A separate candidate replay captured the 3840×2160 TV images at GX2 swaps 6320–6323. Each player callback advanced X by about 0.08333 units, and each adjacent pair had different pixels within the central 1920×1080 region. The [per-frame table](substep-frames.csv) includes SHA-256 of that region in packed RGB24. FFmpeg used `crop=1920:1080:960:540,format=rgb24` and the `framehash` muxer. PNG readback took about 0.42 seconds per capture, so frame pacing comes exclusively from the separate timing runs.

## First moving enemy

The [native map replay and action-clock measurements](map60-replay.md) use the 60 Hz world map and start both captures at the same nominal rate. They include the subsequent Enemy100 clock correction.

In separate runs the JP v32 virtual table identified the first enemy as `Enemy100Object`. The existing runtime trace `WWHD_WATCH=0243babc WWHD_WATCH_EXPR=3+a0 WWHD_WATCH_LIMIT=8000` recorded its X position at callback entry. Group records by guest object and match the preceding swap marker to the player trace. The first instance was `2A59B930` in these runs. From approximately 1000 to 1350 ms, it moved left by 0.42001 units in the original run and 0.84002 in the player-only candidate. The starting positions already differed when the timed pad trace began.

An optional third run adds `YWW_ENEMY_STEP=1` to the 120 Hz candidate and scales the two movement requests prepared by the shared enemy collision routine at `02496818` and `02496838`. In the same interval this enemy remained at X 53.44018. The player's first airborne sample before the A press occurred at 1551.98 ms (original), 1451.90 ms (player-only) and 1643.76 ms (with enemy scaling). This trial moves the first encounter to the other side of the reference time. Reproducing the enemy's movement and idle state transitions from spawn is still necessary. The separate switch allows repeating this negative result without enabling it in the player benchmark.

## Hit reaction after the first enemy contact

With the [seeded spawn and handoff](map60-replay.md#repeating-the-first-enemys-patrol), the two rates first lost ground contact at nearly the same position. The JP v32 player's hurt handler `0289EA98` reads elapsed updates at controller offset `1EC` and compares them against the game's timeout at `102B76AC`. At 120 Hz that comparison expired in midair. The Rust transformer now converts the elapsed count to original gameplay ticks at its read site (`0289EAB8`). Ground and terrain checks still run on each update.

The [per-update recordings](evidence/hit-recovery.csv) include positions, grounded flags, actions and elapsed updates from both binaries. The captures used two independent native Linux binaries on SteamOS. We compiled the Rust transformer and its resulting hurt handler directly on the host and linked the handler against the symbols from the pinned diagnostic executable. Each process used its own save and cache. All three captures held right through the first hit, with no jump input during the reaction. Action sequences below start at the first airborne sample.

| First hit in 1-1 | 60 Hz control | Previous 120 | Corrected 120 |
| --- | ---: | ---: | ---: |
| X at first airborne sample | 54.138317 | 54.140663 | 54.140663 |
| Action after hit (27) | 21 at update 22 | 20 at update 35 | 21 at update 44 |
| Elapsed updates to first grounded sample | 22 | 44 | 44 |
| X on landing | 51.952351 | 52.221062 | 51.947697 |
| Peak Y | 64.555000 | 64.553429 | 64.553429 |

Running the updated binary at 60 Hz reproduced the original action sequence, landing position and peak height. At 120 the landing X error fell from 0.268711 to 0.004654. Further along the no-jump replay, the 120 player briefly lost ground contact again at X 60.525 where the 60 control remained grounded. These results cover the hit reaction.
