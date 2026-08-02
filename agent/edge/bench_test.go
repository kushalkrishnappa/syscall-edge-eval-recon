package edge

import (
	"os"
	"path/filepath"
	"testing"
)

// BenchmarkScoreTrace measures edge scoring latency (the <5ms/trace NFR) on the
// committed golden fixture (a small 15-tree model). Latency scales ~linearly in
// the tree count, so the production 200-tree model is ~13x this per trace.
// Run:  go -C agent test -bench=ScoreTrace -run=^$ ./edge
func BenchmarkScoreTrace(b *testing.B) {
	wd, _ := os.Getwd()
	path := filepath.Join(wd, "..", "..", "tests", "fixtures", "edge_export", "edge_model.json")
	scorer, err := LoadScorer(path)
	if err != nil {
		b.Fatalf("load scorer: %v", err)
	}
	trace := []int{6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3, 6, 174, 45, 3}

	b.ReportAllocs()
	for b.Loop() {
		_ = scorer.ScoreTrace(trace)
	}
}
