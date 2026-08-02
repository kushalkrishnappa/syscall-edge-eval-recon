//go:build !linux

package sensor

import "errors"

// Run is unavailable off Linux: eBPF (CO-RE, ring buffer, tracepoints) requires
// a Linux kernel (>= 5.8). Build and run the sensor on a Linux host; see
// agent/bpf/README.md. The rest of the agent (edge scorer, window manager, alert
// client) is OS-independent and is tested on any platform.
func Run(cfg Config) error {
	return errors.New("eBPF sensor requires Linux (>= 5.8); see agent/bpf/README.md")
}
