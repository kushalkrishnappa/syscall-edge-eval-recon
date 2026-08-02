//go:build linux

package sensor

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"log"
	"os/signal"
	"syscall"

	"github.com/cilium/ebpf"
	"github.com/cilium/ebpf/link"
	"github.com/cilium/ebpf/ringbuf"
	"github.com/cilium/ebpf/rlimit"

	"syscalledge/agent/alert"
	"syscalledge/agent/edge"
	"syscalledge/agent/window"
)

// Run loads the CO-RE sensor object, attaches the tracepoints, and consumes the
// ring buffer: per-TID windows are scored by the edge tier and, when flagged,
// forwarded to the backend confirmer. Blocks until interrupted (SIGINT/SIGTERM).
//
// NOTE: reference implementation. It is compiled and exercised on Linux (kernel
// >= 5.8, with a compiled agent/bpf/syscall_sensor.bpf.o); it is not built in the
// macOS dev environment (see loader_other.go) and requires the cilium/ebpf
// dependency (`go get github.com/cilium/ebpf`). See agent/bpf/README.md.
func Run(cfg Config) error {
	// Edge scorer, alert client, and per-TID window state are the OS-independent,
	// unit-tested pieces of the agent (edge/, alert/, window/).
	scorer, err := edge.LoadScorer(cfg.EdgeModelPath)
	if err != nil {
		return fmt.Errorf("load edge model: %w", err)
	}
	client := alert.NewClient(cfg.BackendURL)
	mgr := window.NewManager(cfg.WindowSize)

	if err := rlimit.RemoveMemlock(); err != nil {
		return fmt.Errorf("remove memlock rlimit: %w", err)
	}

	spec, err := ebpf.LoadCollectionSpec(cfg.ObjectPath)
	if err != nil {
		return fmt.Errorf("load collection spec %q: %w", cfg.ObjectPath, err)
	}
	coll, err := ebpf.NewCollection(spec)
	if err != nil {
		return fmt.Errorf("load bpf collection: %w", err)
	}
	defer coll.Close()

	// Scope tracing to the target cgroup (0 => trace all, filter disabled).
	if cfg.TargetCgroupID != 0 {
		var key uint32
		if err := coll.Maps["config"].Put(key, cfg.TargetCgroupID); err != nil {
			return fmt.Errorf("set target cgroup: %w", err)
		}
	}

	tpEnter, err := link.Tracepoint("raw_syscalls", "sys_enter",
		coll.Programs["handle_sys_enter"], nil)
	if err != nil {
		return fmt.Errorf("attach sys_enter: %w", err)
	}
	defer tpEnter.Close()

	tpExit, err := link.Tracepoint("sched", "sched_process_exit",
		coll.Programs["handle_process_exit"], nil)
	if err != nil {
		return fmt.Errorf("attach sched_process_exit: %w", err)
	}
	defer tpExit.Close()

	rd, err := ringbuf.NewReader(coll.Maps["events"])
	if err != nil {
		return fmt.Errorf("open ring buffer: %w", err)
	}
	defer rd.Close()

	// Stop cleanly on signal: closing the reader unblocks rd.Read().
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		rd.Close()
	}()

	log.Printf("sensor running: window=%d edge_threshold=%.4f backend=%s",
		cfg.WindowSize, cfg.EdgeThreshold, cfg.BackendURL)

	var e Event
	for {
		rec, err := rd.Read()
		if err != nil {
			if errors.Is(err, ringbuf.ErrClosed) {
				return nil // clean shutdown
			}
			log.Printf("ringbuf read: %v", err)
			continue
		}
		if err := binary.Read(bytes.NewReader(rec.RawSample), binary.LittleEndian, &e); err != nil {
			log.Printf("decode event: %v", err)
			continue
		}

		// Thread exit -> evict per-TID window state (REQ-05).
		if e.IsExit == 1 {
			mgr.Evict(int(e.TID))
			continue
		}

		win, ready := mgr.Add(int(e.TID), int(e.SyscallID))
		if !ready {
			continue
		}
		// Edge tier: high-recall gate on the hot path.
		if scorer.ScoreTrace(win) <= cfg.EdgeThreshold {
			continue
		}
		// Off the hot path: forward the flagged window to the backend confirmer.
		flagged := alert.Alert{
			PID:      int(e.PID),
			Context:  fmt.Sprintf("pid=%d tid=%d", e.PID, e.TID),
			Sequence: win,
		}
		go func(a alert.Alert) {
			if _, err := client.Send(a); err != nil {
				log.Printf("alert send: %v", err)
			}
		}(flagged)
	}
}
