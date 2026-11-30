# JP v32, x86-64 SteamOS, 1-1 acceptance executable built for PR 7.
# Run in a new isolated process using the startup inputs in map60-replay.md.
set pagination off
set confirm off
set debuginfod enabled off
set print thread-events off
handle SIGSEGV nostop noprint pass
handle SIGBUS nostop noprint pass
handle SIGUSR1 nostop noprint pass
handle SIGUSR2 nostop noprint pass
python
import hashlib
from pathlib import Path
image = Path(gdb.current_progspace().filename)
with image.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
if digest not in {
    '4ac8db5654fc066be64f4512cdaee30da1e58cd53e4c783d741035eafcb11374',
    '03d1b52506fc48fa31f859b66eb8c3f8643d42a4ffb923435bdc17a7ea35e90a',
}:
    raise gdb.GdbError('Expected the JP v32 4K acceptance executable')
end
tbreak *f_02431AEC
commands
silent
python
inf = gdb.selected_inferior()
def read_u32(address, order):
    return int.from_bytes(inf.read_memory(address, 4), order)
# Named guest controller, called from Enemy100's update path.
cpu = int(gdb.parse_and_eval('$rdi'))
if read_u32(cpu + 0x80, 'little') != 0x0249D6EC:
    raise gdb.GdbError('Unexpected caller at first Enemy100 update')
spawn = int(gdb.parse_and_eval("*(unsigned long long*)&'_ZN6interpL7g_stepsE'"))
# Process-local compiled immediate in the diagnostic pad handoff.
gate = 0x5D1291
if bytes(inf.read_memory(gate-2, 6)) != bytes.fromhex('483d6a180000'):
    raise gdb.GdbError('Unexpected pad handoff instruction')
handoff = spawn + 1652
inf.write_memory(gate, handoff.to_bytes(4, 'little'))
# Exact guest srand(812) layout at 02D05170. All guest threads are stopped.
rng = 0x200000000000 + 0x10323380
print('[spawn-seed] old', bytes(inf.read_memory(rng, 12)).hex())
inf.write_memory(rng, bytes.fromhex('0000032c0000000000000001'))
import os
mode = os.environ.get('YWW_PATROL_TAPE_MODE')
if mode in ('record', 'replay'):
    tape = Path(os.environ['YWW_PATROL_TAPE'])
    first_controller = read_u32(cpu + 12, 'little')
    # Native return addresses for the seven guest rand calls in Enemy100.
    # The original draw has completed and advanced the shared generator.
    sites = {0x27a4eec: 0x0243246c, 0x27a6afb: 0x024329b8,
             0x27ad9ab: 0x02433b38, 0x27ae17d: 0x02433c10,
             0x27bc149: 0x02436124, 0x27bcd8a: 0x02436438,
             0x27c6f1a: 0x02437fb8}
    output = tape.open('x') if mode == 'record' else None
    samples = [] if output else [tuple(map(int, line.split())) for line in tape.read_text().splitlines()]
    if any(len(s) != 3 or not (0 <= s[2] < 32768) for s in samples):
        raise gdb.GdbError('Malformed guest random draw recording')
    consumed = replaced = 0
    class PatrolDraw(gdb.Breakpoint):
        def __init__(self, address, site):
            super().__init__('*' + hex(address), internal=True)
            self.site = site
        def stop(self):
            global consumed, replaced
            step = int(gdb.parse_and_eval("*(unsigned long long*)&'_ZN6interpL7g_stepsE'"))
            if step >= handoff:
                return False
            # The enemy dispatch wrapper keeps its controller in the saved RBX.
            owner = gdb.newest_frame()
            while owner and owner.pc() != 0x5d165f:
                owner = owner.older()
            if not owner or int(owner.read_register('rbx')) != first_controller:
                return False
            addr = int(gdb.parse_and_eval('$rbx')) + 12
            raw = read_u32(addr, 'little')
            key = (step - spawn, self.site)
            if output:
                print(*key, raw, file=output, flush=True)
            elif consumed >= len(samples) or samples[consumed][:2] != key:
                print('[patrol-tape] unexpected draw at', key, flush=True)
                return True
            else:
                value = samples[consumed][2]
                replaced += int(raw != value)
                inf.write_memory(addr, value.to_bytes(4, 'little'))
            consumed += 1
            return False
    class TapeEnd(gdb.Breakpoint):
        def stop(self):
            self.enabled = False
            for bp in hooks:
                bp.enabled = False
            if output:
                output.close()
            print('[patrol-tape]', mode, 'draws', consumed, 'changed', replaced, flush=True)
            return consumed == 0 or (not output and consumed != len(samples))
    hooks = [PatrolDraw(addr, site) for addr, site in sites.items()]
    TapeEnd('*0x5d1843', internal=True, temporary=True)
elif mode is not None:
    raise gdb.GdbError('Expected record or replay in YWW_PATROL_TAPE_MODE')
print('[spawn-replay] spawn', spawn, 'handoff', handoff, flush=True)
end
continue
end
run
if $_isvoid($_exitcode)
  quit 1
end
quit $_exitcode
