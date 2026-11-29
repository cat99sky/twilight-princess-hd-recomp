#define _GNU_SOURCE
#include "ppc.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <sys/uio.h>

extern void __real_ppc_dispatch(Cpu *);
// With interpolation disabled this labels the sample by its last guest swap.
extern uint64_t exchange_number(void) __asm__("_ZN6interp11logic_stepsEv");
static FILE *output;

static void record_player(uint32_t object, uint32_t frame, uint32_t after) {
    if (!output) {
        output = fopen("player-trace.bin", "wbx");
        if (!output) {
            perror("open player-trace.bin in a fresh capture directory");
            exit(EXIT_FAILURE);
        }
    }
    unsigned char bytes[4096];
    struct iovec local = {bytes, sizeof bytes};
    struct iovec remote = {ppc_ptr(object), sizeof bytes};
    if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) != sizeof bytes) {
        fprintf(stderr, "incomplete snapshot for object %08x at swap %u\n", object, frame);
        exit(EXIT_FAILURE);
    }
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    uint64_t ns = (uint64_t)t.tv_sec * 1000000000u + t.tv_nsec;
    uint32_t header[] = {frame, object, after};
    if (fwrite(header, sizeof header, 1, output) != 1 ||
        fwrite(&ns, sizeof ns, 1, output) != 1 ||
        fwrite(bytes, sizeof bytes, 1, output) != 1) {
        perror("write player trace");
        exit(EXIT_FAILURE);
    }
}

void __wrap_ppc_dispatch(Cpu *c) {
    if (c->pc == 0x028F5C9Cu && c->lr == 0x02BD7C88u) {
        uint32_t frame = exchange_number();
        uint32_t object = c->r[3];
        if (frame >= 6220 && frame <= 6550) {
            record_player(object, frame, 0);
            __real_ppc_dispatch(c);
            record_player(object, frame, 1);
            if (frame == 6550 && fflush(output) != 0) {
                perror("flush player trace");
                exit(EXIT_FAILURE);
            }
            return;
        }
    }
    __real_ppc_dispatch(c);
}
