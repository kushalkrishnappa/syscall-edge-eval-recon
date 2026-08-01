// Package edge is the runtime's lightweight edge-tier anomaly scorer. It loads
// the JSON edge model exported by ml.export.edge_json (TF-IDF n-gram featurizer
// + IsolationForest) and scores raw syscall-ID traces with pure Go and no ML
// runtime, so it can run inside the eBPF agent on the hot path.
//
// It is a straight port of ml.export.edge_json's Python reference scorer and is
// pinned to it by TestParityAgainstGoldenFixture, which checks Go output against
// the frozen expected scores in tests/fixtures/edge_export/. Convention: higher
// score = more anomalous.
package edge

import (
	"encoding/json"
	"math"
	"os"
	"strconv"
	"strings"
)

// eulerGamma matches numpy.euler_gamma, used by sklearn's IsolationForest
// average-path-length correction. Kept identical so scores match bit-for-bit.
const eulerGamma = 0.5772156649015329

// Tree is one isolation tree as parallel node arrays (sklearn tree_ layout).
type Tree struct {
	Feature       []int     `json:"feature"`
	Threshold     []float64 `json:"threshold"`
	ChildrenLeft  []int     `json:"children_left"`
	ChildrenRight []int     `json:"children_right"`
	NNodeSamples  []int     `json:"n_node_samples"`
}

// IForest is the exported IsolationForest.
type IForest struct {
	NEstimators int    `json:"n_estimators"`
	MaxSamples  int    `json:"max_samples"`
	NFeatures   int    `json:"n_features"`
	Trees       []Tree `json:"trees"`
}

// TFIDF is the exported TF-IDF n-gram featurizer.
type TFIDF struct {
	N           int            `json:"n"`
	Vocabulary  map[string]int `json:"vocabulary"`
	IDF         []float64      `json:"idf"`
	Norm        string         `json:"norm"`
	SublinearTF bool           `json:"sublinear_tf"`
}

// EdgeModel is the combined exported edge model.
type EdgeModel struct {
	FormatVersion int     `json:"format_version"`
	TFIDF         TFIDF   `json:"tfidf"`
	IForest       IForest `json:"isolation_forest"`
}

// Scorer is an EdgeModel with per-tree node depths and the max-samples
// average-path-length precomputed, ready to score traces.
type Scorer struct {
	model  *EdgeModel
	depths [][]float64 // node depths per tree
	aplMax float64     // c(max_samples)
}

// LoadEdgeModel reads and parses an edge-model JSON file.
func LoadEdgeModel(path string) (*EdgeModel, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m EdgeModel
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// LoadScorer loads an edge model from `path` and prepares it for scoring.
func LoadScorer(path string) (*Scorer, error) {
	m, err := LoadEdgeModel(path)
	if err != nil {
		return nil, err
	}
	return NewScorer(m), nil
}

// NewScorer precomputes the per-tree node depths and the max-samples path-length
// normalization from an already-loaded model.
func NewScorer(m *EdgeModel) *Scorer {
	depths := make([][]float64, len(m.IForest.Trees))
	for i := range m.IForest.Trees {
		depths[i] = nodeDepths(m.IForest.Trees[i])
	}
	return &Scorer{
		model:  m,
		depths: depths,
		aplMax: averagePathLength(float64(m.IForest.MaxSamples)),
	}
}

// ScoreTrace returns the anomaly score for one raw syscall-ID trace
// (higher = more anomalous), equal to the Python reference scorer.
func (s *Scorer) ScoreTrace(trace []int) float64 {
	x := s.vectorize(trace)
	var depth float64
	for i := range s.model.IForest.Trees {
		t := s.model.IForest.Trees[i]
		leaf := treeApply(t, x)
		depth += s.depths[i][leaf] + averagePathLength(float64(t.NNodeSamples[leaf]))
	}
	denom := float64(len(s.model.IForest.Trees)) * s.aplMax
	return math.Pow(2, -depth/denom)
}

// ScoreTraces scores a batch of traces.
func (s *Scorer) ScoreTraces(traces [][]int) []float64 {
	out := make([]float64, len(traces))
	for i, tr := range traces {
		out[i] = s.ScoreTrace(tr)
	}
	return out
}

// vectorize builds the dense L2-normalized tf*idf vector for a trace, matching
// TfidfVectorizer(norm="l2", sublinear_tf=False): tf is the raw n-gram count.
func (s *Scorer) vectorize(trace []int) []float64 {
	tf := s.model.TFIDF
	row := make([]float64, len(tf.IDF))
	counts := make(map[int]int)
	for _, tok := range ngrams(trace, tf.N) {
		if col, ok := tf.Vocabulary[tok]; ok {
			counts[col]++
		}
	}
	if len(counts) == 0 {
		return row // all-out-of-vocab -> zero vector (as sklearn leaves it)
	}
	var norm float64
	for col, c := range counts {
		w := float64(c) * tf.IDF[col]
		row[col] = w
		norm += w * w
	}
	norm = math.Sqrt(norm)
	if norm > 0 {
		for col := range counts {
			row[col] /= norm
		}
	}
	return row
}

// ngrams slides a size-n window (stride 1) over trace, emitting underscore-joined
// tokens (matches ml.data.ngrams.trace_to_ngrams). Empty if trace shorter than n.
func ngrams(trace []int, n int) []string {
	if n <= 0 || len(trace) < n {
		return nil
	}
	out := make([]string, 0, len(trace)-n+1)
	for i := 0; i+n <= len(trace); i++ {
		parts := make([]string, n)
		for j := range n {
			parts[j] = strconv.Itoa(trace[i+j])
		}
		out = append(out, strings.Join(parts, "_"))
	}
	return out
}

// averagePathLength is sklearn's c(n): expected unsuccessful-search path length.
func averagePathLength(n float64) float64 {
	if n <= 1 {
		return 0
	}
	if n == 2 {
		return 1
	}
	return 2*(math.Log(n-1)+eulerGamma) - 2*(n-1)/n
}

// nodeDepths returns the depth (edges from root) of every node in a tree.
func nodeDepths(t Tree) []float64 {
	depths := make([]float64, len(t.ChildrenLeft))
	type frame struct {
		node int
		d    float64
	}
	stack := []frame{{0, 0}}
	for len(stack) > 0 {
		top := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		depths[top.node] = top.d
		if t.ChildrenLeft[top.node] != -1 { // internal node
			stack = append(stack,
				frame{t.ChildrenLeft[top.node], top.d + 1},
				frame{t.ChildrenRight[top.node], top.d + 1},
			)
		}
	}
	return depths
}

// treeApply returns the leaf-node index reached by x (go left iff
// x[feature] <= threshold), matching sklearn tree_.apply.
func treeApply(t Tree, x []float64) int {
	node := 0
	for t.ChildrenLeft[node] != -1 {
		if x[t.Feature[node]] <= t.Threshold[node] {
			node = t.ChildrenLeft[node]
		} else {
			node = t.ChildrenRight[node]
		}
	}
	return node
}
