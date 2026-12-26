# Credits

- **[ZeldaWWHDRecomp](https://github.com/ZeldaWWHDRecomp/ZeldaWWHDRecomp)**, the Wind Waker HD port this Twilight Princess HD port is forked from: the recompiler, Cafe OS layer, renderers, installer and almost everything else. Lukas S (lsch) and contributors: rhemfur (Rhener Furtado), Sean13128, Eduardo Serralvo Gil, Manoah B., depende3000, fda, arcadematicas, mhbxyz. MPL-2.0.
- **[Cemu](https://github.com/cemu-project/Cemu)**, whose documentation of the Wii U GPU and GX2 the original project follows.
- **[zeldaret/tp](https://github.com/zeldaret/tp)**, the Twilight Princess decompilation: names and structures used throughout.

## YWW Vulkan updates

- [ZeldaWWHDRecomp v0.6.2](https://github.com/ZeldaWWHDRecomp/ZeldaWWHDRecomp/tree/0ba6a4bc62fd3ea931bd253b61f4296dc55ee391/runtime/src/gfx/vulkan) contributors, MPL-2.0. Imported interval_index.h, program_hash_cache.h, sampler_filtering.h, attachment_view_usage.h, validation_diagnostics.h and texture_budget.h with their tests (budget cases extracted from artistic_mips_test.cpp). Adapted the footprint checks and shader program write tracking to this renderer.
- [Cemu Latte](https://github.com/cemu-project/Cemu/tree/c9f3f1b43562e819a393f1cc92ce877484aeb368/src/Cafe/HW/Latte) provided the behavioral reference for mip and layer ranges, image reuse, sampler LOD and stream-out range forwarding. The indexed export pass follows [LatteIndices](https://github.com/cemu-project/Cemu/blob/c9f3f1b43562e819a393f1cc92ce877484aeb368/src/Cafe/HW/Latte/Core/LatteIndices.cpp) for index formats and adapts the bundled LatteDecompilerEmitGLSL.cpp to keep guest vertex IDs separate from ordered storage writes. The geometry stream path adapts the bundled LatteGSCopyShaderParser and geometry decompiler, following [GX2SetGeometryShader](https://github.com/cemu-project/Cemu/blob/c9f3f1b43562e819a393f1cc92ce877484aeb368/src/Cafe/OS/libs/gx2/GX2_shader_legacy.cpp#L81) for program and register binding. See also the [AMD R700 instruction reference](https://www.amd.com/system/files/TechDocs/R700-Family_Instruction_Set_Architecture.pdf#page=111) for emission and cut instructions. The Vulkan overlay path also uses the bundled LatteAddrLib for micro and macro tile addressing.

## How this was made

Asad's additions on top of the original project were developed with AI assistance (Claude, by Anthropic). All bugs in those additions are ours, not the original authors'.
