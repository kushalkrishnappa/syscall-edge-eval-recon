package alert

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
)

func TestSendPostsExpectedSchemaAndParsesResponse(t *testing.T) {
	var received Alert
	var gotPath string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		if err := json.NewDecoder(r.Body).Decode(&received); err != nil {
			t.Errorf("decode request: %v", err)
		}
		// Respond with the same schema the Python backend uses.
		resp := Response{
			Confirmed: true,
			Scores:    map[string]float64{"transformer_lm": 1.23},
			Primary:   "transformer_lm",
			Threshold: 0.5,
			PID:       received.PID,
			Context:   received.Context,
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	c := &Client{URL: ts.URL, HTTP: ts.Client()}
	resp, err := c.Send(Alert{PID: 99, Context: "svc-x", Sequence: []int{10, 11, 12}})
	if err != nil {
		t.Fatalf("Send: %v", err)
	}

	// The client posted the agreed schema to /confirm.
	if gotPath != "/confirm" {
		t.Errorf("path = %q, want /confirm", gotPath)
	}
	if received.PID != 99 || received.Context != "svc-x" {
		t.Errorf("received pid/context = %d/%q, want 99/svc-x", received.PID, received.Context)
	}
	if !reflect.DeepEqual(received.Sequence, []int{10, 11, 12}) {
		t.Errorf("received sequence = %v, want [10 11 12]", received.Sequence)
	}

	// The client parsed the backend's decision.
	if !resp.Confirmed {
		t.Error("expected confirmed = true")
	}
	if resp.Scores["transformer_lm"] != 1.23 {
		t.Errorf("score = %v, want 1.23", resp.Scores["transformer_lm"])
	}
	if resp.PID != 99 {
		t.Errorf("response pid = %d, want 99", resp.PID)
	}
}

func TestSendReturnsErrorOnNon200(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer ts.Close()

	c := &Client{URL: ts.URL, HTTP: ts.Client()}
	if _, err := c.Send(Alert{Sequence: []int{1, 2, 3}}); err == nil {
		t.Fatal("expected an error on non-200 response")
	}
}
