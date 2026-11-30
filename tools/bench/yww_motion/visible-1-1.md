# Visible 1-1 playback on SteamOS

Use the Japanese v32 [map replay and enemy-clock build](map60-replay.md). Both rates start from the same copy of the 812-bead save. Recreate the test process, save directory and writable cache for each run. For the warm pair, initialize both cache directories from the same earlier run.

## Building the display and audio probes

1. Generate a client header and private protocol implementation from the standard Wayland `presentation-time.xml` with `wayland-scanner client-header` and `wayland-scanner private-code`. Name the header `presentation-time-client-protocol.h`.
2. Compile the generated C, the adjacent `presentation.cpp` and the existing `wall_clock.cpp`. Link them to the diagnostic executable with `wayland-client`. Compile the Vulkan backend with `YWW_BENCH_WAYLAND_PRESENT`, and the wall-clock probe with `YWW_BENCH_AUDIO_CLOCK` and the existing player and enemy-clock definitions. Add the linker option `LINKER:--wrap=_ZN5audio4pushEPKsi`. The audio probe counts stereo sample frames submitted to SDL; it does not record audio samples.
3. Enable `YWW_BENCH_LONG_REPLAY=1` in both runs, with the default handoff at 6250. The first 5.6 s follow the original run-and-jump sequence. From 5.6 to 40.5 s hold right and press A for 1 s every 1.4 s. Input is sampled inside the game process. Use `WWHD_INTERP=0 WWHD_INTERP_FPS=120` to boot both cases. Only the candidate gets `YWW_ALIGNED_START=1 YWW_HALF_MOVE=1 YWW_ENEMY_STEP=1 YWW_ENEMY_CLOCK=1`.
4. Run on the physical GPU in the active Gamescope session with the native Wayland SDL driver, fullscreen TV, `WWHD_RES_SCALE=3 WWHD_NO_GAMEPAD=1 WWHD_NO_HOST_INPUT=1`. Mount the GPU and the session socket. The external controller devices are unnecessary. Confirm the game has focus; record the swapchain extent and a Gamescope screenshot. Read the compositor screenshot before the timed input begins. The external output used DP-3 on a 3840×2160 VRR panel at a nominal 239.99 Hz.
5. Leave enough time after the sample for the last presentation events to arrive. In the measured runs the 60 and 120 cases exited at exchange 8850 and 11350 respectively. Use this Rust reporter on either original stderr or the compressed evidence:

```sh
rustc --edition=2021 -O display_report.rs -o /tmp/yww-display-report
gzip -dc evidence/visible-120.log.gz | /tmp/yww-display-report
```

## Reading the measurements

Each primary Vulkan present requests feedback on the TV's Wayland surface. The render-thread frame counter labels the request before the WSI commit. The reporter counts distinct compositor timestamps and reports discarded or missing callbacks separately. The flag value 11 indicates vsync, hardware timestamps and zero-copy. The probe separately counts player callbacks, draw roots, guest swaps, and audio sample frames. The player callback is absent during parts of the course, including transitions. The PCM rate measures the game-to-SDL stream; audiovisual event alignment requires a separate check. [Wayland presentation-time protocol](https://wayland.app/protocols/presentation-time)

In the first visible experiment the TV surface was 1280×720 even though the game's scan-buffer capture and the monitor were both 3840×2160. Gamescope sent an xdg configure size of 0×0, leaving the application's initial 1280×720 window size in effect. The explicit Wayland fullscreen path now uses the desktop mode for the initial window. The reporter requires a 3840×2160 TV swapchain throughout the capture and a monotonic display clock.

## RX 7900 XT results on November 30, 2026

Both runs used the same executable (SHA-256 `4ac8db5654fc066be64f4512cdaee30da1e58cd53e4c783d741035eafcb11374`). The Vulkan TV swapchain and both compositor screenshots were 3840×2160. Gamescope reported focus on the game's Steam app ID. All measured frames received individual timestamped TV presentation callbacks, with zero discards, missing callbacks or repeated timestamps. The profiler reported zero hold passes.

| Visible 1-1 movement | 60 Hz control | 120 Hz candidate |
| --- | ---: | ---: |
| Player clock interval | 39.990 s | 39.998 s |
| Presented TV frames | 2,398 | 4,791 |
| Distinct presentations per second | 59.938 | 119.756 |
| Presentation interval P50 / P95 / P99 | 16.672 / 17.346 / 20.675 ms | 8.333 / 8.954 / 9.840 ms |
| Longest presentation interval | 41.005 ms | 41.793 ms |
| Player callbacks / draw roots / swaps per second | 57.589 / 59.939 / 59.939 | 115.455 / 119.755 / 119.755 |
| PCM sample frames per second | 47,999.92 | 47,999.89 |
| Non-silent half-second bins | 80/80 | 80/80 |

The candidate first reached X 100 at 10.494 s; the control reached it at 11.612 s. The control stopped advancing near X 122. The candidate reached X 169.78 and returned to its initial X of 38.5 at 22.965 and 39.074 s. The next two presentation intervals were 37.25 and 41.79 ms respectively; these were the only intervals above 25 ms in the measurement window. GX2's corresponding swap intervals were 32.1 and 39.4 ms. This localizes the long frames to the returns to the start; it does not identify the subsystem that stalled.

This route did not reach the goal. Original-speed obstacles, jumps and collisions across the course, and event-level audio/visual alignment are open. Repeatable guest-state initialization is tracked in [SteamOS #149](https://github.com/cat99sky/steamos/issues/149).

The compressed logs retain frame/counter, pad, audio-clock and presentation records. The full source log SHA-256 values are `87d7871281b23826e473ac027267cb8f4526b093a457cd387ff297d01824f547` (60) and `6098c55f4448380b2c65d62d21ef06f3b1aa0ce3071c68aae497e885a469cba3` (120). The [full-resolution Gamescope capture](evidence/gamescope-1-1-4k.jpg) is JPEG-encoded from the pre-input 1-1 PNG, SHA-256 `ae0c72c71e87414261c0bfe73bcaf0f18419b867aefe160cf42bb5106f6f033a` for the source PNG.
