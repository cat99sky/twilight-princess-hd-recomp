// Diagnostic build only. The standard Wayland presentation-time protocol ties
// each feedback object to the next commit of the primary SDL game surface.
#include <SDL3/SDL.h>
#include "presentation-time-client-protocol.h"
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
struct Observer {
    wl_event_queue *queue{};
    struct wp_presentation *presentation{};
    wl_display *display{};
    bool initialized{};
};
Observer observer;

void global(void *, wl_registry *registry, uint32_t name, const char *iface, uint32_t) {
    if (!std::strcmp(iface, wp_presentation_interface.name))
        observer.presentation = static_cast<struct wp_presentation *>(
            wl_registry_bind(registry, name, &wp_presentation_interface, 1));
}
void removed(void *, wl_registry *, uint32_t) {}
void clock_id(void *, struct wp_presentation *, uint32_t id) {
    std::fprintf(stderr, "[display-clock] %u\n", id);
}
void output(void *, struct wp_presentation_feedback *, wl_output *) {}
void shown(void *data, struct wp_presentation_feedback *feedback, uint32_t hi, uint32_t lo,
           uint32_t ns, uint32_t refresh, uint32_t seq_hi, uint32_t seq_lo, uint32_t flags) {
    std::unique_ptr<uint64_t> frame(static_cast<uint64_t *>(data));
    uint64_t time = ((uint64_t(hi) << 32) | lo) * 1000000000 + ns;
    uint64_t sequence = (uint64_t(seq_hi) << 32) | seq_lo;
    std::fprintf(stderr, "[display-present] %" PRIu64 " %" PRIu64 " %u %" PRIu64 " %u\n",
                 *frame, time, refresh, sequence, flags);
    wp_presentation_feedback_destroy(feedback);
}
void discarded(void *data, struct wp_presentation_feedback *feedback) {
    std::unique_ptr<uint64_t> frame(static_cast<uint64_t *>(data));
    std::fprintf(stderr, "[display-discard] %" PRIu64 "\n", *frame);
    wp_presentation_feedback_destroy(feedback);
}
}

void yww_bench_present(SDL_Window *window, uint64_t frame) {
    const auto props = SDL_GetWindowProperties(window);
    auto *surface = static_cast<wl_surface *>(SDL_GetPointerProperty(
        props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr));
    if (!surface) return;
    if (!observer.initialized) {
        observer.initialized = true;
        observer.display = static_cast<wl_display *>(SDL_GetPointerProperty(
            props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr));
        if (!observer.display) return;
        observer.queue = wl_display_create_queue(observer.display);
        if (!observer.queue) return;
        auto *proxy = static_cast<wl_display *>(wl_proxy_create_wrapper(observer.display));
        wl_proxy_set_queue(reinterpret_cast<wl_proxy *>(proxy), observer.queue);
        auto *registry = wl_display_get_registry(proxy);
        wl_proxy_wrapper_destroy(proxy);
        static const wl_registry_listener registry_listener{global, removed};
        wl_registry_add_listener(registry, &registry_listener, nullptr);
        wl_display_roundtrip_queue(observer.display, observer.queue);
        wl_registry_destroy(registry);
        if (!observer.presentation) return;
        static const wp_presentation_listener listener{clock_id};
        wp_presentation_add_listener(observer.presentation, &listener, nullptr);
    }
    if (!observer.presentation) return;
    wl_display_dispatch_queue_pending(observer.display, observer.queue);
    if (frame < 6000) return;
    auto *feedback = wp_presentation_feedback(observer.presentation, surface);
    static const wp_presentation_feedback_listener listener{output, shown, discarded};
    wp_presentation_feedback_add_listener(feedback, &listener, new uint64_t(frame));
}
