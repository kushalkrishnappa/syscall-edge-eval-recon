# eBPF syscall sensor (Linux-only)

The kernel-side sensor for the two-tier runtime agent. It captures syscall
entries per thread and streams them to the Go userspace agent, which windows
them per TID, scores them with the edge tier, and forwards flagged windows to
the backend confirmer.

> **Status: reference implementation, not built or run in this repo's macOS dev
> environment.** eBPF (CO-RE, BPF ring buffer, tracepoints) requires a Linux
> kernel ≥ 5.8 with BTF. The C program and the Go loader here are written to be
> compiled and verified on a Linux host / CI (design milestone M4); the rest of
> the agent (`edge/`, `window/`, `alert/`) is OS-independent and is unit-tested
> on any platform via `go -C agent test ./...`.

## Files

- `syscall_sensor.bpf.c` — CO-RE eBPF program:
  - `tp/raw_syscalls/sys_enter` → emit `(pid, tid, syscall_id, ts)` to a BPF ring
    buffer.
  - `tp/sched/sched_process_exit` → emit a thread-exit marker so userspace evicts
    that TID's window state (PRD REQ-02 / REQ-05).
  - cgroup-scoped: a single-entry `config` map holds the target cgroup id set by
    userspace (`0` ⇒ trace everything). This replaces the PRD's untenable
    host-wide capture.
  - Ring-buffer full ⇒ the event is dropped (bounded, observable — the honest
    reframing of PRD REQ-03, which asked for the physically impossible "zero
    dropped events during kernel panics").
- `../sensor/` — the Go loader (`syscalledge/agent/sensor`):
  - `config.go`, `loader_other.go` (non-Linux stub) build everywhere.
  - `loader_linux.go` (`//go:build linux`) loads the object, attaches the
    tracepoints, and runs the ring-buffer → `window.Manager` → `edge.Scorer` →
    `alert.Client` pipeline. It imports `github.com/cilium/ebpf`, which is **not**
    in the module's `go.mod` (so the macOS test build never needs it); add it on
    the Linux build host.

## Build & run (on Linux)

Prerequisites: clang/llvm, libbpf headers, `bpftool`, Go, kernel ≥ 5.8 with BTF
(`/sys/kernel/btf/vmlinux`).

```sh
# 1. Generate the CO-RE type header from the running kernel's BTF.
bpftool btf dump file /sys/kernel/btf/vmlinux format c > agent/bpf/vmlinux.h

# 2. Compile the eBPF program to a CO-RE object.
clang -O2 -g -target bpf -D__TARGET_ARCH_x86 \
      -I agent/bpf -c agent/bpf/syscall_sensor.bpf.c -o agent/bpf/syscall_sensor.bpf.o

# 3. Add the loader dependency and build the agent (Linux).
go -C agent get github.com/cilium/ebpf
go -C agent build ./...

# 4. Run (root / CAP_BPF + CAP_PERFMON), pointing at the exported edge model
#    (see notebooks/05_export.ipynb) and the backend confirmer.
sudo ./agent/agent \
     --object agent/bpf/syscall_sensor.bpf.o \
     --edge-model edge_model.json \
     --edge-threshold 0.30 \
     --window 50 \
     --cgroup-id "$(stat -c '%i' /sys/fs/cgroup/system.slice/my-service.service)" \
     --backend https://backend:8443
```

(The `main` wiring that parses these flags and calls `sensor.Run(cfg)` is a thin
`cmd/agent` shell to add on the Linux host; `sensor.Run` is the entry point.)

## Verifying it against the offline science

Runtime accuracy is bridged to the offline evaluation without a live dataset by
the replay harness (`replay/harness.py`) and the cross-language parity fixture
(`tests/fixtures/edge_export/`): the Go edge scorer reproduces the Python
reference scores bit-for-bit, so the deployed edge tier computes exactly what the
notebooks evaluate. The live eBPF path here adds only the capture/windowing
plumbing on top of that verified scorer.
