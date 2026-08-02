// Package alert is the Go agent's client for the Python backend confirmer. When
// the edge tier flags a window, the agent sends the flagged context to the
// backend over JSON/HTTP(S) and receives the confirm decision.
//
// The wire schema mirrors backend/service.py exactly:
//
//	POST /confirm  {"sequence": [int...], "pid": int, "context": string}
//	-> {"confirmed": bool, "scores": {model: float}, "primary": string,
//	    "threshold": float, "pid": int, "context": string}
//
// TLS (REQ-09) is configured via the injected *http.Client (set its Transport's
// TLSClientConfig); the client itself is transport-agnostic.
package alert

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
)

// Alert is an edge-flagged event sent to the backend confirmer.
type Alert struct {
	PID      int    `json:"pid"`
	Context  string `json:"context"`
	Sequence []int  `json:"sequence"`
}

// Response is the backend confirmer's decision.
type Response struct {
	Confirmed bool               `json:"confirmed"`
	Scores    map[string]float64 `json:"scores"`
	Primary   string             `json:"primary"`
	Threshold float64            `json:"threshold"`
	PID       int                `json:"pid"`
	Context   string             `json:"context"`
}

// Client posts alerts to the backend confirmer's /confirm endpoint.
type Client struct {
	URL  string       // base URL of the backend, e.g. https://host:8443
	HTTP *http.Client // set a TLS-configured client for HTTPS
}

// NewClient returns a Client using http.DefaultClient. For TLS, construct a
// Client with a custom *http.Client instead.
func NewClient(url string) *Client {
	return &Client{URL: url, HTTP: http.DefaultClient}
}

// Send posts one alert and returns the backend's decision.
func (c *Client) Send(a Alert) (*Response, error) {
	body, err := json.Marshal(a)
	if err != nil {
		return nil, fmt.Errorf("marshal alert: %w", err)
	}
	req, err := http.NewRequest(http.MethodPost, c.URL+"/confirm", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	httpClient := c.HTTP
	if httpClient == nil {
		httpClient = http.DefaultClient
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("post alert: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("backend returned status %d", resp.StatusCode)
	}
	var out Response
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}
	return &out, nil
}
