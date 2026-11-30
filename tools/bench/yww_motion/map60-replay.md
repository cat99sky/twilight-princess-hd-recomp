# World 1 and 1-1 on the Japanese 60 Hz map build

The [visible 4K acceptance run](visible-1-1.md) extends the timed pad replay to forty seconds and measures compositor presentation and PCM output.

Apply the [v32 native map change](https://github.com/cat99sky/twilight-princess-hd-recomp/pull/8) to the diagnostic build. Start both cases at the game's 60 Hz rate. Use the 812-bead isolated save and the 4K Vulkan configuration from the [motion baseline](wall-clock.md).

The following process-local inputs take the player to 1-1 from that save. Each range includes both endpoints.

* Set `WWHD_PRESS` to `1892-1901:8000,2017-2025:8000,2268-2276:8000,2333-2341:8000,2504-2512:8000,2650-2660:8000`. Append a nine-frame A press every 120 frames, starting at 3920 and ending with `5480-5488:8000`.
* Set `WWHD_KEYS` to `3520-3565:D+W,3566-3587:W`. The wall-clock pad takes over at the first channel-zero read at or after the compiled start frame. The capture at frame 5900 shows the player in 1-1.
* Use `WWHD_INTERP=0 WWHD_INTERP_FPS=120 YWW_ENEMY_TRACE=1` for both cases. Add `YWW_ALIGNED_START=1 YWW_HALF_MOVE=1` for the candidate. For the enemy movement trial also set `YWW_ENEMY_STEP=1`. On this title the candidate executes the game and draw callback each tick. Check the profiler's hold count.

## Player and enemy measurements

With the default handoff at 6250, the player started at X 38.5, Y 63.025 in all three processes. Every run used the same timed pad pattern. Each rate below was independently counted over the same approximately five-second wall-clock interval.

| Measurement | 60 Hz | 120 with player substeps | 120 with enemy motion also halved |
| --- | ---: | ---: | ---: |
| Player callbacks, draw roots, swaps (each per second) | 59.54 | 118.22 | 118.28 |
| Swap interval P95 / P99 in ms | 16.7 / 28.2 | 8.4 / 9.9 | 8.3 / 11.6 |
| Player X travel from 500 to 1000 ms | 5.00004 | 4.99992 | 4.99992 |
| Enemy action 3, substate 0, duration over 31 updates | 517.16 ms | 258.39 ms | 258.57 ms |
| Enemy X travel during those 31 updates | 1.24003 | 1.24003 | 0.62001 |

The enemy spawned at frame 4598 at X 54.5 in the control and the player-only case. At frame 4710 the enemy chose different substates in those two processes while both games still ran at 60 Hz. Handoff at the same frame aligns the player start, but first-contact time alone cannot establish equivalent enemy behavior. The table instead identifies the same complete action and substate in each capture. The shared guest action controller increments two integer counters at `021922AC` and `021922B4`. A movement-only correction leaves the measured action clock running twice as fast.

To inspect transitions, compile `enemy_clock.rs` with Rust and pass the observed guest object address. The tool joins by exchange number, so the order in which the two callbacks write their records is immaterial.

```sh
rustc --edition=2021 -O enemy_clock.rs -o /tmp/yww-enemy-clock
/tmp/yww-enemy-clock 2a59b930 < game.log
```

Set the compile definition `YWW_BENCH_START_FRAME=4598` to start the timed pad and optional 120 Hz handoff at enemy spawn. Keep it identical for both runs.

## First enemy action clock

In the half-step diagnostic build, add `YWW_BENCH_ENEMY_CLOCK` and the linker option `LINKER:--wrap=f_02192154`. Set `YWW_ENEMY_CLOCK=1` and `YWW_ENEMY_STEP=1` in the aligned 120 case. The wrapper advances the shared integer action state machine at 60 Hz only when called from the identified Enemy100 controller. Its movement and collision requests continue every game update. Keeping action dispatch and timer increments together avoids delivering an action event twice at the same integer tick.

The first enemy spawned at X 54.5 in all three runs. Start the walking measurement at its first entry into action 31, substate 0. The walking and pause intervals refer to this same enemy.

| Measurement from spawn | 60 Hz | 120 with enemy motion halved | 120 with enemy motion and action clock corrected |
| --- | ---: | ---: | ---: |
| Measured walking interval | 500.42 ms | 500.45 ms | 500.41 ms |
| Enemy X displacement | −0.600014 | −0.599899 | −0.599899 |
| Enemy action ticks during the interval | 30 | 60 | 30 |
| Game updates during the interval | 30 | 60 | 60 |
| Following pause (action 31, substate 1) | 266.92 ms | 133.44 ms | 267.10 ms |

An earlier startup action (2, substate 1) still took 349.35 ms at 60 Hz and 176.57 ms in the clock-corrected candidate, including scene startup overhead. This experiment covers one controller and a walking state. The full course, audio timing, and visible scanout are still outstanding.

The separate 6250-handoff run with the clock enabled recorded 118.28 player updates, draw roots, and swaps per second, zero hold passes, and P95 / P99 / maximum swap intervals of 8.3 / 11.9 / 36.6 ms. Action 3, substate 0 advanced 1.24003 units in 517.18 ms, matching the control's 1.24003 in 517.16 ms. Enemy X at handoff was 46.31981 versus the control's 56.44004. The player's first loss of ground contact occurred at 926 versus 1819 ms, and travel from 500 to 1000 ms was 3.66661 versus 5.00004 units. Use the spawn and matched-action measurements for the controller comparison. The compound replay has not demonstrated equivalent level behavior.

## Repeating the first enemy's patrol

Independent 60 Hz processes started with the same player position and the same save. Their first patrol lasted 99 and 110 moving updates. In JP v32 the action at `02432980` calls the guest C random-number generator at `024329B8` and uses its remainder to set the patrol duration. Fixing the game's boot seed alone still produced a different action at enemy update 116. Other calls consume the same random stream before the level begins.

For the measured x86-64 acceptance executable, [spawn_replay.gdb](spawn_replay.gdb) sets the guest generator state once at the first Enemy100 update, using the two seed words and initialization flag written by the original game's `srand(812)`. It schedules the existing input and optional 120 Hz handoff 1,652 exchanges later. Run the two modes in separate processes with private save and cache directories, the same startup inputs as above, and `WWHD_NO_HOST_INPUT=1`. Pass the native executable and its usual arguments to GDB on SteamOS:

```sh
export YWW_PATROL_TAPE_MODE=replay YWW_PATROL_TAPE="$tools/evidence/first-patrol.txt"
gdb -q -nx -batch -x "$tools/spawn_replay.gdb" --args "$bench/accept4k" --game "$game" --save "$isolated_save" > game.log 2>&1
rustc --edition=2021 -O "$tools/compare_spawn.rs" -o "$bench/compare_spawn"
"$bench/compare_spawn" control/game.log candidate/game.log 6251 6250
```

Supply the handoff frames printed in the two logs. The comparator checks each consecutive pre-handoff sample of the first actor by age, including action, phase, counter and X. It also compares the player X, Y, state and grounded flag on the handoff frame. It rejects a partial capture or a replay that starts the player moving early. The fixture checks the executable SHA-256 before changing process memory. It uses the diagnostic binary's symbols and layout and runs only when explicitly invoked.

On the SteamOS RX 7900 XT, three independent 4K Vulkan processes (60, 60, and the aligned 120 candidate) matched all 1,652 samples. A fourth control spawned one exchange later and matched the same complete sequence. The last pre-handoff enemy sample was action 31, phase 0, counter 11, X 53.499977. The player's initial position was X 38.500000, Y 63.025002. At the first loss of ground contact the player's X was 54.138317 in both controls and 54.140663 in the candidate. In the candidate the player subsequently recovered horizontal control earlier during the hit reaction. Concurrent runs are used here only for comparing game state.

Under concurrent game load a later seed-only pair first diverged at enemy update 639. Action 31 consumed a different shared random draw before handoff. The Rust comparator rejected the pair. Both processes ran the 40-second input sequence, but the elapsed milestone times from that pair cannot measure equivalent gameplay.

Recording mode writes the first actor's actual guest random results before handoff. Use `YWW_PATROL_TAPE_MODE=record` and set `YWW_PATROL_TAPE` to a new file in a private directory. Each line contains the update since spawn, guest call site and returned random value in decimal. Replay lets the original shared generator advance, checks the actor, update and call site, and supplies the recorded result to that caller. A missing or surplus draw fails the run. The game calculates the patrol duration and all movement itself. The fixture stops substituting samples at handoff.

A stress test changed the 120 process's shared generator seed at spawn to 0x55aa. All seven recorded Enemy100 draws differed from its live values. Replaying them restored the reference's complete 1,652-update enemy sequence. A leftover frame-6250 right input still displaced the player before later handoffs; the player-state check rejected that run. Use the map navigation inputs alone before the relative handoff.

The final 40-second pair used map navigation alone and replayed all seven recorded draws. The first enemy matched all 1,652 updates, and both players began grounded at (38.5, 63.0250015). The 60 / 120 starting exchanges were 6255 / 6252. During concurrent hardware use the players reached X 100 at 14.942 / 16.766 seconds and ended at X 122.165 / 142.229. The candidate returned to the course start during this interval. No results screen or new course unlock was observed. These timings include contention and cannot establish dedicated display performance.
