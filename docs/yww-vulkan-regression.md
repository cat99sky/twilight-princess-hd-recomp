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
WWHD_VK_INVALIDATE_INDEX=0 WWHD_VK_PROGRAM_HASH_WATCH=0 WWHD_VK_TEXTURE_STAGING=buffer WWHD_VK_STREAM_ASYNC=0 WWHD_VK_ATTACHMENT_VIEW_USAGE=0 ./wwhd --renderer-smoke
WWHD_NO_RENDER_THREAD=1 WWHD_VK_LAZY_DRAW_DONE=0 ./wwhd --renderer-smoke
WWHD_SMOKE_SWAPS=1 timeout 30 ./wwhd --renderer-smoke
```

Install Khronos validation layers for these commands. The isolated swap check needs a render thread, capped timing and a fresh process. It holds the consumer for 70 ms, checks the two-slot limit and waits for all 64 swaps to run. The counter tracks renderer progress. It cannot measure display latency.

## Changes and controls

- Guest views carry inclusive mip and array ranges. Four GPU samples must read red values 10, 50, 110 and 150. Checks also cover relocated mip storage, 2D to 1D reuse, sampler LOD, attachment usage and fallback sampling.
- Texture-only invalidation preserves a GPU producer. Combined CPU and texture invalidation (0x42) applies the announced bytes to an uncompressed, single-level render target. The merge uses the same LatteAddrLib addressing and format converters as the full upload. Depth and stencil have separate transfer regions. A 3D image uses Z offsets within layer zero. Only a split texel needs a readback of its native footprint.
- The tests compare D16, D32F, packed D24/S8 and D32F/S8 array updates at 1x and 2x, linear/sRGB aliases, cross-slice volume writes, padded strides and packed colours. Micro-tiled and macro-tiled depth and thick volumes are compared against full guest decodes.
- The interval index batches new images, checks their exact guest ranges and resets on snapshot restore. WWHD_VK_INVALIDATE_INDEX=0 selects the full walk. WWHD_VK_PROGRAM_HASH_WATCH=0 hashes programs on the first lookup each frame. Verification switches add expensive reference checks.
- Texture copies use up to 16 MiB of the active submission's upload arena by default. WWHD_VK_TEXTURE_STAGING_MB changes this threshold. Larger transfers use dedicated buffers. WWHD_VK_TEXTURE_STAGING=buffer forces that path.
- WWHD_VK_TEXTURE_BUDGET=1 enables an optional sweep every 30 frames using one quarter of the largest local heap, or WWHD_VK_TEXTURE_BUDGET_MB if set. This is a soft target for reconstructible guest textures only. Recently used images are pinned for three frames. GPU-owned images are excluded. Allocation retirement follows submission fences.
- WWHD_VK_STATS=1 reports exports, direct vertex ranges, writeback batches and actual fence waits. WWHD_VK_STREAM_ASYNC=0 restores immediate guest visibility. Inline rendering also publishes each export immediately.

## Stream output lifetime

The [Cemu range forwarding design](https://github.com/cemu-project/Cemu/blob/c9f3f1b43562e819a393f1cc92ce877484aeb368/src/Cafe/HW/Latte/Core/LatteStreamoutGPU.cpp#L138) is adapted to coherent Vulkan storage buffers. For known output sizes the renderer advances GX2 offsets at issue, submits the export with shader-to-vertex and shader-to-host dependencies and tracks up to three producers on the single graphics queue. An aligned, fully covered vertex range binds the same buffer. Its storage stays live until the consuming submission retires. At most four idle buffers of up to 16 MiB each are retained.

Partial or ambiguous ranges, overlapping CPU consumers, DrawDone, snapshot drains, swap, fences and worker batch completion publish pending results in order. The newest producer fence covers the earlier ones. An explicit CPU overwrite preserves the announced subrange. Guest code must still synchronize before reading GPU results. When the index buffer itself overlaps an unpublished result, publish it before decoding its words on the CPU.

### Indexed vertex exports

The discard pass uses the existing index converter for little- and big-endian 16- and 32-bit words. It removes enabled restart markers before applying the signed base. Each restart-delimited run emits complete independent primitives. The output preserves repeated vertices, alternates triangle strip winding and discards incomplete tails. Each slot clips at a whole primitive. The model follows [Vulkan transform feedback](https://docs.vulkan.org/spec/latest/chapters/vertexpostproc.html#vertexpostproc-transform-feedback) for assembly and the local Cemu-derived raster conversion for quads. Wii U captures are still needed to verify hardware parity.

| Input run with n vertices | Records per instance |
| --- | --- |
| Points | n |
| Independent lines or triangles | n rounded down to a multiple of 2 or 3 |
| Line strip or loop | 2(n-1) or 2n when n is at least 2 |
| Triangle strip or fan | 3(n-2) when n is at least 3 |
| Quads | 6 per complete group of 4 |
| Quad strip | 6 per additional pair after the first pair |

A four-corner rectangle follows the existing quad convention. The raster pass retains its original draw topology.

A consecutive range uses the normal vertex bindings. For a reordered or repeated range, vertex-rate attributes are gathered into a compact upload. A negative vertices-per-instance uniform tells the bundled Latte emitter to read the biased guest ID for R0.x from a storage-buffer prefix. Export addresses still use dense invocation IDs. Instance-rate bindings retain their own indexing. Word-aligned, fully forwarded gathers use batched GPU copies and a transfer-to-vertex barrier. Other gathers use guest memory after resolving overlaps.

Run `--renderer-smoke` with vertex stores enabled. The synthetic GX2 packets exercise a translated Latte program, all four encodings, repeated indices, signed bases, restart-only draws, consecutive markers, two instances, masked writes and independent output slot capacities. A 131-record chain crosses the copy batch limit and checks that async forwarding adds no CPU publish. Repeat with `WWHD_VK_STREAM_ASYNC=0` and `WWHD_NO_RENDER_THREAD=1` to check fallback bytes. Invalid index addresses, unsupported types and out-of-range fetches must leave both cursors unchanged. Mixed input rates within a binding, instance divisors other than one and devices without vertex stores remain unsupported.

### Geometry stream output

The Vulkan discard pass uses the bundled Cemu ES, GS and copy shader parsers. GX2 geometry mode binds the vertex program in ES and the copy program in VS. The pipeline uses the actual input primitive and binds GS descriptors in set 1. The variant key includes all three programs, fetch state, output mode, ring parameters and stream strides. The smoke test changes programs in place and checks recovery after invalid descriptors.

Straight-line point shaders and single complete line or triangle shaders can write directly into the existing asynchronous stream buffer. For other programs, each invocation has a separate window of values, validity words and emit/cut markers. The worker resolves that submission before returning the actual GX2 offsets. It assembles each strip independently, preserving guest padding and ignoring unused ring capacity. This fallback can wait for the GPU.

The geometry fixture covers direct and GX2RBuffer program pointers, point, line and triangle inputs, indexed and sequential draws, two instances, two copy destinations, standalone cuts, emit-and-cut, incomplete output and slot clipping. Check for both geometry pass messages. Devices without geometry shaders or vertex stores cannot run this fixture. The scope is Vulkan stream output in GX2 scenario G with direct R0 input selectors. Geometry rasterization, adjacency, ES passthrough and Metal geometry support are outside this path.

### Forwarding controls

The smoke test uses a real vertex shader with storage writes and a 62,424-byte output at 24-byte stride. On a device supporting vertex stores, 25 synthetic exports produce 17 writeback batches and 12 direct range lookups (six actual draws and six subrange probes) in async mode, or 25 batches and no direct lookups in synchronous mode. Both paths check rendered pixels and guest bytes. The actual wait count depends on scheduling. These tests do not measure title frame rate.

For hardware acceptance compare cold and warm map, 1-1 knitting and 1-4 door sequences at 1x, 2x and 3x. Record the runtime revision, device and driver, P95/P99 frame times, frames over 33.3 ms, memory peaks and actual presentations. Repeat separately for the optional co-op build.
