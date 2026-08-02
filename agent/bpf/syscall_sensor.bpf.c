// syscall_sensor.bpf.c -- CO-RE eBPF sensor for the two-tier runtime agent.
//
// Attaches to the raw_syscalls:sys_enter tracepoint to capture every syscall
// entry as (pid, tid, syscall_id, ts) and pushes it to a BPF ring buffer for the
// Go userspace agent. Also attaches to sched:sched_process_exit to signal thread
// termination (PRD REQ-02) so userspace can evict per-TID window state (REQ-05).
//
// Scope: tracing is filtered to a target cgroup id (set by userspace via the
// `config` map), an improvement over the PRD's untenable host-wide capture.
//
// LINUX-ONLY. Build with clang against a CO-RE toolchain (vmlinux.h from BTF);
// see agent/bpf/README.md. Not compiled or run in the macOS dev environment.

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

char LICENSE[] SEC("license") = "GPL";

// Event pushed to userspace for each captured syscall entry / thread exit.
struct sensor_event {
	__u32 pid;        // thread-group id (process)
	__u32 tid;        // thread id (per-TID windowing key)
	__u32 syscall_id; // syscall number (valid when is_exit == 0)
	__u8 is_exit;     // 1 => thread exit signal, 0 => syscall entry
	__u64 ts;         // ktime nanoseconds
};

// Ring buffer carrying sensor_event records to the Go agent.
struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 1 << 24); // 16 MiB
} events SEC(".maps");

// Single-entry config map: index 0 holds the target cgroup id (0 => trace all).
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, __u64);
} config SEC(".maps");

static __always_inline int in_target_cgroup(void)
{
	__u32 key = 0;
	__u64 *target = bpf_map_lookup_elem(&config, &key);
	if (!target || *target == 0)
		return 1; // unset => no cgroup filter (trace everything)
	return bpf_get_current_cgroup_id() == *target;
}

SEC("tp/raw_syscalls/sys_enter")
int handle_sys_enter(struct trace_event_raw_sys_enter *ctx)
{
	if (!in_target_cgroup())
		return 0;

	struct sensor_event *e =
		bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e)
		return 0; // ring buffer full: bounded, observable drop (REQ-03 reframed)

	__u64 pid_tgid = bpf_get_current_pid_tgid();
	e->pid = pid_tgid >> 32;
	e->tid = (__u32)pid_tgid;
	e->syscall_id = (__u32)ctx->id;
	e->is_exit = 0;
	e->ts = bpf_ktime_get_ns();

	bpf_ringbuf_submit(e, 0);
	return 0;
}

SEC("tp/sched/sched_process_exit")
int handle_process_exit(void *ctx)
{
	if (!in_target_cgroup())
		return 0;

	struct sensor_event *e =
		bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e)
		return 0;

	__u64 pid_tgid = bpf_get_current_pid_tgid();
	e->pid = pid_tgid >> 32;
	e->tid = (__u32)pid_tgid;
	e->syscall_id = 0;
	e->is_exit = 1; // signal userspace to evict this TID's window (REQ-05)
	e->ts = bpf_ktime_get_ns();

	bpf_ringbuf_submit(e, 0);
	return 0;
}
