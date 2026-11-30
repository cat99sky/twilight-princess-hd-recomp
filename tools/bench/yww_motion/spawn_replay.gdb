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
print('[spawn-replay] spawn', spawn, 'handoff', handoff, flush=True)
end
continue
end
run
if $_isvoid($_exitcode)
  quit 1
end
quit $_exitcode
