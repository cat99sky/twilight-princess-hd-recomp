# Yoshi's Woolly World frame pacing on SteamOS

Tested with the Japanese Wii U v32 executable, the native recompiler and the Vulkan backend on a Radeon RX 7900 XT.

## Route and measurements

Each run started from the same copy of a save. Frame-indexed, process-local VPAD input entered World 1-1 and held right from exchange 6250, followed by repeated jumps from 6411. Screenshots at 6250 and 9100 checked the scene. All comparisons below use the 2,400 GX2 swap intervals from 6601 through 9000. Each configuration ran once. The hidden X11 game windows used real Vulkan rendering on the shared SteamOS machine. The intervals measure the guest swap path upstream of Gamescope and the display.

The baseline used the Steam library executable and its existing cache. The quiet build only reduced repeated `GX2SetSpecialState` logging. The polling build also changed the amiibo worker termination check. Cache experiments used the same save and input and are identified separately. Render scale is the game's internal resolution multiplier.

To repeat the capture with a matching starting save, enable `WWHD_PROFILE=1`, `WWHD_LOG_SLOW_SWAP=0.001`, `WWHD_NO_HOST_INPUT=1`, `WWHD_DUMP_FRAMES=6250,9100` and `WWHD_EXIT_AT_FRAME=9120`. Keep the save and cache copies private to the run. The following generates the process-local input schedule:

```python
press = "1892-1901:8000,2017-2025:8000,2268-2276:8000,2333-2341:8000,2504-2512:8000,2650-2660:8000,4678-4685:8000,5214-5220:8000,5266-5273:8000,5620-5628:8000"
keys = ["2760-2782:D+W", "2783-2793:W", "6250-6410:D"]
for frame in range(6411, 9121, 84):
    keys.extend([f"{frame}-{frame+60}:D+K", f"{frame+61}-{frame+83}:D"])
print("WWHD_PRESS=" + press)
print("WWHD_KEYS=" + ",".join(keys))
```

## Results for World 1-1

| Build and initial cache | Scale | Swaps/s | P95 ms | P99 ms | Swaps >24 ms | Swaps >33.33 ms | Worst ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steam library, original cache | 3× | 59.71 | 16.7 | 16.7 | 15 | 2 | 92.6 |
| Quiet logging, original cache | 3× | 59.71 | 16.7 | 16.7 | 19 | 2 | 87.6 |
| Quiet logging, original cache | 1× | 59.74 | 16.7 | 16.7 | 15 | 2 | 88.0 |
| Quiet logging, experimental 120, original cache | 3× | 118.81 | 8.4 | 10.0 | 14 | 2 | 88.6 |
| Polling fix, original cache | 3× | 59.73 | 16.7 | 16.7 | 2 | 2 | 84.8 |
| Polling fix, empty caches | 3× | 58.98 | 16.7 | 16.7 | 8 | 6 | 298.3 |
| Polling and cache fixes, original cache | 3× | 59.75 | 18.6 | 20.5 | 7 | 2 | 91.1 |
| Same build, warmed SPIR-V file | 3× | 59.89 | 16.8 | 19.0 | 1 | 0 | 28.5 |

The final replay reset the Mesa and Vulkan pipeline caches to the original snapshots and carried forward only the SPIR-V file built in the previous run. The file gained 31 records, dropped 28 and retained every shared record byte-for-byte. The two repeatable stalls at 6617 and 6957 fell from 69.1 and 92.6 ms in the Steam build to 16.7 ms each. One other swap took 28.5 ms at 6822. First-use compilation can still stall when visiting new scenes. A single shared-machine run per setting does not characterize the whole game's frame-time distribution.

## Periodic amiibo worker stall

The 1-1 trace starts a `gfl::NFP::tagDetectThread_` worker about once per 180 swaps. The caller stops detection, checks for termination and sleeps for 20 ms before checking again if the worker is still running. The recompiler now emits a 2 ms polling interval for that exact executable. The stop request, termination check and subsequent reuse of the worker are preserved. The median swap interval following a worker start in the measurement window fell from 24.9 to 16.7 ms.

The library executable printed 123,158 ignored special-state diagnostics in this replay. Deduplicating them reduced the count to two, but the standalone change left the periodic stall and the two longest frames. Set `WWHD_TRACE_SPECIAL_STATE=1` to trace every ignored call that was previously logged.

## Synchronous shader compilation

Frames 6617 and 6957 remained slow at both 1× and 3×. CPU sampling with `perf record --all-user --user-callchains --clockid mono -F 599 -e cycles:u --call-graph fp` against the polling build found glslang parsing or SPIR-V generation on the render thread in 29 of 34 samples and 46 of 52 samples respectively during those two intervals. Anchors use the monotonic timestamp when the observer read each line, with roughly 2 ms polling granularity.

The existing SPIR-V file held 790 records and had 1,348 bytes free under the 128 MiB limit. A run from an empty cache produced 415 records for the test route, including 32 absent from the full file. Previously, reaching the limit prevented the new shaders from persisting on subsequent launches. The replacement policy keeps the same file format and size limit. On a miss it reclaims loaded records that have not been used in the current run until the new shader fits. Live shader modules remain available for drawing.

## 120 Hz trial

At 3×, setting `WWHD_INTERP=1 WWHD_INTERP_FPS=120` on the quiet build raised mean swap rate from 59.71 to 118.81 per second. In all sampled profile windows the runtime reported zero render-only passes and one counted logic step per swap. Frame 9100 reached the same section of the course at both rates. The runtime's interpolated passes depend on title-specific hooks. Keep `WWHD_INTERP=0` for Yoshi's normal-speed launch.

The connected display advertised 4K 120 Hz and its active CRTC mode was 4K 239.99 Hz. Normal-speed 120 Hz needs separate timing and presentation validation with a visible window. [Tracking issue](https://github.com/cat99sky/steamos/issues/144)

The Cemu community's Yoshi frame-rate patch changes the world map's 30 Hz mode and targets the US v32 module. Its implementation supplies no 120 Hz game-loop hook for the Japanese v32 course. [Cemu world map patch](https://github.com/cemu-project/cemu_graphic_packs/blob/496df20311147cfd22523445eea71961115602ab/Mods/YoshisWoollyWorld_60fpsMap/patches.txt)

One presentation-side candidate is AMD FidelityFX Frame Interpolation. Its dispatch consumes depth, motion vectors and optical flow alongside color. Evaluating this route requires identifying those inputs in Yoshi's Vulkan rendering, measuring interpolation within the 8.33 ms presentation budget, and checking HUD and input latency. This trial measured only the runtime's existing interpolation switch. [AMD integration reference](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/frame-interpolation/)
