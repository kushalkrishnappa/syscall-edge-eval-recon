package edge

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// repoRoot returns the repository root relative to this package (agent/edge).
func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	return filepath.Join(wd, "..", "..")
}

func fixturePath(t *testing.T, name string) string {
	return filepath.Join(repoRoot(t), "tests", "fixtures", "edge_export", name)
}

// TestParityAgainstGoldenFixture pins the Go scorer to the frozen Python scores
// in tests/fixtures/edge_export/. This is the cross-language contract: the Go
// edge scorer must reproduce ml.export.edge_json's reference scorer exactly.
func TestParityAgainstGoldenFixture(t *testing.T) {
	scorer, err := LoadScorer(fixturePath(t, "edge_model.json"))
	if err != nil {
		t.Fatalf("load scorer: %v", err)
	}

	casesBytes, err := os.ReadFile(fixturePath(t, "parity_cases.json"))
	if err != nil {
		t.Fatalf("read cases: %v", err)
	}
	var parsed struct {
		Cases []struct {
			Trace    []int   `json:"trace"`
			Expected float64 `json:"expected_score"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(casesBytes, &parsed); err != nil {
		t.Fatalf("parse cases: %v", err)
	}
	if len(parsed.Cases) < 5 {
		t.Fatalf("expected >= 5 parity cases, got %d", len(parsed.Cases))
	}

	const tol = 1e-9
	for i, c := range parsed.Cases {
		got := scorer.ScoreTrace(c.Trace)
		if diff := math.Abs(got - c.Expected); diff > tol {
			t.Errorf("case %d: got %.12f, want %.12f (diff %.2e > %.0e)",
				i, got, c.Expected, diff, tol)
		}
	}
}

func TestScoreTracesBatchMatchesSingle(t *testing.T) {
	scorer, err := LoadScorer(fixturePath(t, "edge_model.json"))
	if err != nil {
		t.Fatalf("load scorer: %v", err)
	}
	traces := [][]int{{6, 174, 45, 3, 6, 174, 45, 3}, {999, 888, 777}}
	batch := scorer.ScoreTraces(traces)
	if len(batch) != len(traces) {
		t.Fatalf("batch len %d != %d", len(batch), len(traces))
	}
	for i, tr := range traces {
		if batch[i] != scorer.ScoreTrace(tr) {
			t.Errorf("case %d: batch score != single score", i)
		}
	}
}

func TestNgrams(t *testing.T) {
	got := ngrams([]int{6, 174, 45, 3}, 3)
	want := []string{"6_174_45", "174_45_3"}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("ngram %d: got %q, want %q", i, got[i], want[i])
		}
	}
	if ngrams([]int{1, 2}, 3) != nil {
		t.Error("expected nil for trace shorter than n")
	}
}
