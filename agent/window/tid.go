// Package window maintains per-thread (TID) sliding syscall windows for the
// runtime agent. It is OS-independent: the eBPF consumer feeds it (tid, syscall)
// events and thread-exit signals; it buffers a fixed-size window per TID and
// emits a completed window for edge scoring. Threads are evicted on exit so
// per-TID state does not leak (PRD REQ-05).
//
// The window is "tumbling": once size syscalls have accumulated for a TID, the
// full window is emitted and that TID's buffer resets. This keeps windows
// non-overlapping and bounds per-TID memory to `size` ints.
package window

// Manager tracks a fixed-size syscall window per TID.
type Manager struct {
	size    int
	buffers map[int][]int
}

// NewManager creates a Manager emitting windows of `size` syscalls. Panics if
// size < 1.
func NewManager(size int) *Manager {
	if size < 1 {
		panic("window size must be >= 1")
	}
	return &Manager{size: size, buffers: make(map[int][]int)}
}

// Add records one syscall for a TID. When the TID's buffer reaches the window
// size, Add returns the completed window (a fresh copy) and true, and resets
// that TID's buffer; otherwise it returns nil, false.
func (m *Manager) Add(tid, syscallID int) ([]int, bool) {
	buf := append(m.buffers[tid], syscallID)
	if len(buf) >= m.size {
		window := make([]int, len(buf))
		copy(window, buf)
		delete(m.buffers, tid)
		return window, true
	}
	m.buffers[tid] = buf
	return nil, false
}

// Evict drops a TID's state on thread exit, returning any buffered partial
// window (which the caller may score or discard) and whether the TID was
// tracked.
func (m *Manager) Evict(tid int) ([]int, bool) {
	buf, ok := m.buffers[tid]
	if ok {
		delete(m.buffers, tid)
	}
	return buf, ok
}

// Active reports how many TIDs currently have a partial window buffered.
func (m *Manager) Active() int {
	return len(m.buffers)
}
