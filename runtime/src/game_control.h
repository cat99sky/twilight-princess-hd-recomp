#pragma once
#include "input.h"
#include <cstddef>

#ifdef WWHD_GAME_CONTROL
// Stable C ABI of the Rust game-process-device static library.
struct GameControlPad { uint32_t buttons; float lx, ly, rx, ry; };
extern "C" bool game_control_start();
extern "C" GameControlPad game_control_sample();
extern "C" uint64_t game_control_capture_request(uint64_t frame);
extern "C" void game_control_capture(uint64_t ticket, uint64_t frame,
    const uint8_t* rgba, size_t length, uint32_t width, uint32_t height);

inline void merge_game_control(input::PadState& pad) {
    const auto injected = game_control_sample();
    static constexpr uint32_t mapping[] = {
        input::kB,input::kA,input::kX,input::kY,input::kL,input::kR,input::kZL,input::kZR,
        input::kPlus,input::kMinus,input::kHome,input::kUp,input::kDown,input::kLeft,
        input::kRight,input::kStickL,input::kStickR
    };
    for (unsigned i=0; i<sizeof(mapping)/sizeof(mapping[0]); ++i)
        if (injected.buttons & (1u << i)) pad.buttons |= mapping[i];
    if (injected.lx || injected.ly) {pad.lx=injected.lx; pad.ly=injected.ly;}
    if (injected.rx || injected.ry) {pad.rx=injected.rx; pad.ry=injected.ry;}
}
#else
inline bool game_control_start() { return true; }
inline void merge_game_control(input::PadState&) {}
#endif

