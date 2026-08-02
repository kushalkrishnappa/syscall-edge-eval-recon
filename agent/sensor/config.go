// Package sensor loads the CO-RE eBPF syscall sensor (agent/bpf/) and drives the
// runtime pipeline: ring-buffer events -> per-TID windows -> edge scoring ->
// backend alerting.
//
// The sensor is Linux-only (see loader_linux.go). This file holds the
// platform-independent configuration and event types so the package builds on
// every platform; non-Linux builds get a stub Run (loader_other.go).
package sensor

// Config parameterizes the sensor + runtime pipeline.
type Config struct {
	ObjectPath     string  // compiled CO-RE object (agent/bpf/syscall_sensor.bpf.o)
	TargetCgroupID uint64  // cgroup id to scope tracing to (0 => trace all)
	WindowSize     int     // per-TID syscall window length (PRD default 50)
	EdgeModelPath  string  // exported edge-model JSON (ml.export) for the Go scorer
	EdgeThreshold  float64 // edge flag threshold (higher = more anomalous)
	BackendURL     string  // backend confirmer base URL (e.g. https://host:8443)
}

// Event mirrors `struct sensor_event` in agent/bpf/syscall_sensor.bpf.c (same
// field order and widths, so it can be binary-decoded from the ring buffer).
type Event struct {
	PID       uint32
	TID       uint32
	SyscallID uint32
	IsExit    uint8
	_         [3]uint8 // padding to match C struct alignment (u64 ts follows)
	TS        uint64
}
