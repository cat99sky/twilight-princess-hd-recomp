// Japanese YWW v32 diagnostic executable only. Linker switches are in wall-clock.md.
#include "input.h"
#include "interp.h"
#include "ppc.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>

#ifndef YWW_BENCH_START_FRAME
#define YWW_BENCH_START_FRAME 6250
#endif

extern "C" void __real_ppc_dispatch(Cpu *);
extern uint64_t exchange_number() asm("_ZN6interp11logic_stepsEv");
extern input::PadState original_pad_read(int) asm("__real__ZN8crashrec4readEi");
extern input::PadState timed_pad_read(int) asm("__wrap__ZN8crashrec4readEi");
extern "C" void __real_imp_gx2_GX2DrawEx(Cpu *);
extern "C" void __real_imp_gx2_GX2DrawIndexedEx(Cpu *);
extern "C" void __real_imp_gx2_GX2SwapScanBuffers(Cpu *);
extern "C" {
extern int g_watch_store_on;
extern uint32_t g_watch_store_lo, g_watch_store_hi;
}

static std::atomic<uint64_t> origin{0}, draws{0}, draw_roots{0}, swaps{0};
static thread_local uint32_t player, frame;

static bool env_is(const char *key, const char *expected) {
    const char *value = std::getenv(key);
    return value && std::strcmp(value, expected) == 0;
}

static bool long_replay() {
    static const bool enabled = env_is("YWW_BENCH_LONG_REPLAY", "1");
    return enabled;
}

#ifdef YWW_BENCH_HALF_STEP
static thread_local uint32_t physics_handle, motion_controller;
extern "C" void __real_f_02312E74(Cpu *);

static bool candidate_enabled() {
    static const bool requested = env_is("YWW_HALF_MOVE", "1") && env_is("WWHD_INTERP_FPS", "120");
    return requested && interp::mode() && interp::fps() == 120;
}

#ifdef YWW_BENCH_ENEMY_CLOCK
extern "C" void __real_f_02192154(Cpu *);

// The JP v32 Enemy100 action controller calls this state machine once per
// update. Its caller overwrites r3 and r4 immediately on return. Preserve
// one-shot events and integer action ticks together at their original rate.
extern "C" void __wrap_f_02192154(Cpu *c) {
    static const bool requested = env_is("YWW_ENEMY_CLOCK", "1");
    if (c->lr == 0x02431B08 && requested && candidate_enabled() &&
        (exchange_number() & 1u)) return;
    __real_f_02192154(c);
}
#endif

extern "C" double yww_bench_step(unsigned controller) {
    return candidate_enabled() && controller && controller == motion_controller ? 0.5 : 1.0;
}

// PlCollision prepares distinct Y and X requests on the guest stack. Scale each
// copied request before the game queries the terrain and resolves contacts.
extern "C" void __wrap_f_02312E74(Cpu *c) {
    const bool owner = physics_handle && c->r[29] == physics_handle;
    const bool request = c->lr == 0x028FFE78 || c->lr == 0x028FFE98;
    static const bool trace_enemy_step = env_is("YWW_ENEMY_STEP", "1");
    const bool enemy_request = trace_enemy_step && (c->lr == 0x0249681C || c->lr == 0x0249683C);
    if (!candidate_enabled() || (!(owner && motion_controller && request) && !enemy_request)) {
        __real_f_02312E74(c);
        return;
    }
    const uint32_t base = c->r[3];
    const uint32_t index = ld32(base + 0x1a54);
    if (index >= 5) std::abort();
    __real_f_02312E74(c);
    const uint32_t xy = base + index * 0x544 + 0x53c;
    stf32(xy, ldf32(xy) * 0.5);
    stf32(xy + 4, ldf32(xy + 4) * 0.5);
}
#endif

static uint64_t monotonic_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

#ifdef YWW_BENCH_AUDIO_CLOCK
extern void real_audio_push(const int16_t *, int) asm("__real__ZN5audio4pushEPKsi");
extern void timed_audio_push(const int16_t *, int) asm("__wrap__ZN5audio4pushEPKsi");
void timed_audio_push(const int16_t *pcm, int count) {
    real_audio_push(pcm, count);
    const auto start = origin.load();
    if (!start || count <= 0) return;
    const auto elapsed = monotonic_ns() - start;
    if (elapsed > 41000000000ULL) return;
    static thread_local uint64_t frames = 0, next = 0;
    static thread_local int peak = 0;
    frames += count;
    for (int i = 0; i < count * 2; ++i) {
        const int level = std::abs(static_cast<int>(pcm[i]));
        if (level > peak) peak = level;
    }
    if (elapsed >= next) {
        std::fprintf(stderr, "[audio-clock] %" PRIu64 " %" PRIu64 " %d\n", elapsed, frames, peak);
        next = elapsed + 500000000;
        peak = 0;
    }
}
#endif

// Enable the recompiler's existing debug store path before guest threads start.
// Only the active player callback and the four watched fields produce a record.
__attribute__((constructor)) static void enable_store_watch() {
    g_watch_store_lo = 0x26000000;
    g_watch_store_hi = 0x32000000;
    g_watch_store_on = 1;
}

extern "C" void __wrap_ppc_watch_store(uint32_t ea, uint32_t value, int width) {
    if (!player || ea < player) return;
    const uint32_t off = ea - player;
    if (off != 0xa0 && off != 0xa4 && !(off <= 0x45f && off + width > 0x45f) &&
        !(off <= 0x524 && off + width > 0x524)) return;
    const auto old = width == 4 ? ld32(ea) : width == 2 ? ld16(ea) : ld8(ea);
    if (value != old)
        fprintf(stderr, "[writer] %u %x %d %x %x %p\n", frame, off, width, old, value,
                __builtin_return_address(0));
}

input::PadState timed_pad_read(int channel) {
    auto pad = original_pad_read(channel);
    if (channel != 0 || exchange_number() < YWW_BENCH_START_FRAME) return pad;
    const auto now = monotonic_ns();
    uint64_t start = origin.load();
    if (!start && origin.compare_exchange_strong(start, now)) {
        start = now;
#ifdef YWW_BENCH_HALF_STEP
        if (env_is("YWW_ALIGNED_START", "1") && env_is("YWW_HALF_MOVE", "1") &&
            env_is("WWHD_INTERP", "0") && env_is("WWHD_INTERP_FPS", "120")) {
            interp::set_fps(120);
            interp::set_mode(1);
        }
#endif
    }
    const double ms = now >= start ? (now - start) / 1e6 : 0.0;
    static const bool standing_jump = env_is("YWW_STANDING_JUMP", "1");
    pad.lx = !standing_jump && ms >= 100 && ms < 5300 ? 1.0f : 0.0f;
    pad.ly = 0;
    const double press = standing_jump ? 300 : 2750;
    pad.buttons = ms >= press && ms < press + 720 ? input::kA : 0;
    if (long_replay() && ms >= 5600) {
        pad.lx = ms < 40500 ? 1.0f : 0.0f;
        const auto phase_ms = static_cast<uint64_t>(ms - 5600) % 1400;
        pad.buttons = ms < 40500 && phase_ms < 1000 ? input::kA : 0;
    }
    static thread_local int previous = -1;
    const int mask = (pad.lx > 0) + 2 * (pad.buttons != 0);
    if (mask != previous) {
        fprintf(stderr, "[wall-pad] %.3f %d\n", ms, mask);
        previous = mask;
    }
    return pad;
}

extern "C" void __wrap_imp_gx2_GX2DrawEx(Cpu *c) {
    ++draws;
    __real_imp_gx2_GX2DrawEx(c);
}
extern "C" void __wrap_imp_gx2_GX2DrawIndexedEx(Cpu *c) {
    ++draws;
    __real_imp_gx2_GX2DrawIndexedEx(c);
}
extern "C" void __wrap_imp_gx2_GX2SwapScanBuffers(Cpu *c) {
    ++swaps;
    __real_imp_gx2_GX2SwapScanBuffers(c);
}

extern "C" void __wrap_ppc_dispatch(Cpu *c) {
    if (c->pc == 0x02BD89A0) ++draw_roots;
    static const bool trace_enemy = env_is("YWW_ENEMY_TRACE", "1");
    if (trace_enemy && c->pc == 0x02431AEC && c->lr == 0x0249D6EC) {
        const auto controller = c->r[3];
        __real_ppc_dispatch(c);
        const auto enemy = ld32(controller + 0x60);
        if (enemy) {
            fprintf(stderr, "[enemy] %" PRIu64 " %08x %08x %u %u %u %.6f\n",
                    exchange_number(), enemy, controller, ld32(controller + 0x30),
                    ld32(controller + 0x4c), ld32(controller + 0x58), ldf32(enemy + 0xa0));
        }
        return;
    }
    const auto start = origin.load();
    if (c->pc != 0x028F5C9C || c->lr != 0x02BD7C88 || !start) {
        __real_ppc_dispatch(c);
        return;
    }
    const uint32_t object = c->r[3];
#ifdef YWW_BENCH_HALF_STEP
    physics_handle = ld32(object + 0x59c);
    const auto controller_part = ld32(object + 0x4fc);
    motion_controller = controller_part ? ld32(controller_part + 0x28) : 0;
#endif
    const double ms = (monotonic_ns() - start) / 1e6;
    if (ms > (long_replay() ? 40500 : 5600)) {
        __real_ppc_dispatch(c);
        return;
    }
    if (object < g_watch_store_lo || object > g_watch_store_hi - 0x525) {
        fprintf(stderr, "[contact] player %08x is outside the monitored heap range\n", object);
        std::abort();
    }
    frame = exchange_number();
    player = ms <= 5600 ? object : 0;
    __real_ppc_dispatch(c);
    player = 0;
    fprintf(stderr, "[contact] %u %.4f %08x %.7f %.7f %02x %02x %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
            frame, ms, object, ldf32(object + 0xa0), ldf32(object + 0xa4), ld8(object + 0x45f),
            ld8(object + 0x524), draws.load(), draw_roots.load(), swaps.load());
    const auto part = ld32(object + 0x4fc);
    const auto controller = part ? ld32(part + 0x28) : 0;
    if (controller) {
        const auto state = ld32(controller + 0x1c);
        fprintf(stderr, "[predicate] %u %08x %08x %u %u\n", frame, part, controller, state, state == 0);
    }
}
