# YWW Vulkan regression checks

The Linux 60 Hz profile uses the shared Vulkan renderer. A change to this renderer needs a rebuild. These checks use the placeholder guest and synthetic textures. Earlier game reports apply to their original binaries.

## Reproduce

Use the Vulkan build directory containing wwhd. Run the general input tests with standard hotkeys enabled. A release build must also build the test targets before CTest runs.

```sh
set -eu
cmake --build .
env -u WWHD_GAME_UI_ONLY -u WWHD_INTERP -u WWHD_INTERP_FPS ctest --output-on-failure
export WWHD_GAME_UI_ONLY=1 WWHD_INTERP=0 WWHD_INTERP_FPS=60
export WWHD_VK_VALIDATION=1
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
./wwhd --renderer-smoke
WWHD_VK_INVALIDATE_VERIFY=1 WWHD_VK_PROGRAM_HASH_VERIFY=1 WWHD_VK_SAMPLER_MEMO=1   WWHD_VK_TEXTURE_BUDGET=1 WWHD_VK_ATTACHMENT_VIEW_USAGE=1 ./wwhd --renderer-smoke
WWHD_VK_INVALIDATE_INDEX=0 WWHD_VK_PROGRAM_HASH_WATCH=0 WWHD_VK_TEXTURE_STAGING=buffer   WWHD_VK_ATTACHMENT_VIEW_USAGE=0 ./wwhd --renderer-smoke
WWHD_SMOKE_SWAPS=1 timeout 30 ./wwhd --renderer-smoke
```

Install Khronos validation layers for these commands. The isolated swap check needs a render thread, capped timing and a fresh process. It holds the consumer for 70 ms, checks the two-slot limit and waits for all 64 swaps to run. The counter tracks renderer progress. It cannot measure display latency.

## Changes and controls

- Guest views carry inclusive mip and array ranges. Four GPU samples must read red values 10, 50, 110 and 150. Checks also cover relocated mip storage, 2D to 1D reuse, sampler LOD, attachment usage and fallback sampling.
- A texture-only invalidation preserves a GPU producer. CPU plus texture invalidation (0x42) can replace a single-level render target. Partial merges currently cover matching raw 2D colour layouts, including linear/sRGB aliases and sub-texel writes. Partial depth, converted and volume updates keep the GPU copy. The smoke test checks neighbours, whole-image replacement and a 3x target.
- The interval index batches new images, checks their exact guest ranges and resets on snapshot restore. WWHD_VK_INVALIDATE_INDEX=0 selects the full walk. WWHD_VK_PROGRAM_HASH_WATCH=0 hashes programs on the first lookup each frame. Verification switches add expensive reference checks.
- Texture copies use up to 16 MiB of the active submission's upload arena by default. WWHD_VK_TEXTURE_STAGING_MB changes this threshold. Larger transfers use dedicated buffers. WWHD_VK_TEXTURE_STAGING=buffer forces that path.
- WWHD_VK_TEXTURE_BUDGET=1 enables an optional sweep every 30 frames using one quarter of the largest local heap, or WWHD_VK_TEXTURE_BUDGET_MB if set. This is a soft target for reconstructible guest textures only. Recently used images are pinned for three frames. GPU-owned images are excluded. Allocation retirement follows submission fences.
- WWHD_VK_STATS=1 reports stream-out synchronous flush time in addition to shader and pipeline timings. Stream-out still synchronizes before CPU access. Scratch initialization skips redundant clears of copied regions.

For hardware acceptance compare cold and warm map, 1-1 knitting and 1-4 door sequences at 1x, 2x and 3x. Record the runtime revision, device and driver, P95/P99 frame times, frames over 33.3 ms, memory peaks and actual presentations. Repeat separately for the optional co-op build.
