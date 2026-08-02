package window

import (
	"reflect"
	"testing"
)

func TestTumblingWindowEmitsOnFill(t *testing.T) {
	m := NewManager(3)
	if _, ready := m.Add(7, 10); ready {
		t.Fatal("window emitted before filling")
	}
	if _, ready := m.Add(7, 11); ready {
		t.Fatal("window emitted before filling")
	}
	win, ready := m.Add(7, 12)
	if !ready {
		t.Fatal("window not emitted on fill")
	}
	if want := []int{10, 11, 12}; !reflect.DeepEqual(win, want) {
		t.Fatalf("window = %v, want %v", win, want)
	}
	if m.Active() != 0 {
		t.Fatalf("buffer not reset after emit: Active = %d", m.Active())
	}
}

func TestInterleavedTidsAreSeparate(t *testing.T) {
	m := NewManager(2)
	m.Add(1, 100)
	m.Add(2, 200) // different TID -> independent buffer
	win, ready := m.Add(1, 101)
	if !ready {
		t.Fatal("TID 1 window not emitted on fill")
	}
	if want := []int{100, 101}; !reflect.DeepEqual(win, want) {
		t.Fatalf("TID 1 window = %v, want %v", win, want)
	}
	if m.Active() != 1 { // TID 2 still buffered
		t.Fatalf("Active = %d, want 1 (TID 2 still open)", m.Active())
	}
}

func TestEvictReturnsPartialAndRemovesTid(t *testing.T) {
	m := NewManager(5)
	m.Add(3, 1)
	m.Add(3, 2)
	buf, ok := m.Evict(3)
	if !ok {
		t.Fatal("evict reported TID 3 as absent")
	}
	if want := []int{1, 2}; !reflect.DeepEqual(buf, want) {
		t.Fatalf("evicted partial = %v, want %v", buf, want)
	}
	if m.Active() != 0 {
		t.Fatalf("Active = %d after evict, want 0", m.Active())
	}
	if _, ok := m.Evict(3); ok {
		t.Fatal("second evict of TID 3 should report absent")
	}
}

func TestEmittedWindowIsCopyNotAlias(t *testing.T) {
	m := NewManager(2)
	m.Add(9, 1)
	win, _ := m.Add(9, 2)
	// Refill the same TID; the previously emitted window must not change.
	m.Add(9, 3)
	m.Add(9, 4)
	if want := []int{1, 2}; !reflect.DeepEqual(win, want) {
		t.Fatalf("emitted window aliased internal buffer: %v, want %v", win, want)
	}
}

func TestNewManagerRejectsZeroSize(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic for size < 1")
		}
	}()
	NewManager(0)
}
