package native_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/duq-ecosystem/engine"
	"github.com/duq-ecosystem/engine/native"
)

func TestReadStreamMergesReasoningTextToolCallsAndUsage(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning_content":"step 1 "}}]}`,
		`data: {"choices":[{"delta":{"reasoning":"step 2"}}]}`,
		`data: {"choices":[{"delta":{"content":"hello "}}]}`,
		`data: {"choices":[{"delta":{"content":"world","tool_calls":[{"index":0,"id":"c1","function":{"name":"read","arguments":"{\"p\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a\"}"}}]},"finish_reason":"tool_calls"}]}`,
		`data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":60,"cache_write_tokens":10},"completion_tokens_details":{"reasoning_tokens":8}}}`,
		`data: [DONE]`,
		"",
	}, "\n")

	var reasons, texts strings.Builder
	got, err := native.ReadStream(strings.NewReader(sse), func(s string) { reasons.WriteString(s) }, func(s string) { texts.WriteString(s) })
	if err != nil {
		t.Fatalf("ReadStream error: %v", err)
	}
	if reasons.String() != "step 1 step 2" {
		t.Fatalf("reasoning = %q", reasons.String())
	}
	if texts.String() != "hello world" {
		t.Fatalf("text = %q", texts.String())
	}
	if len(got.Choices) != 1 || got.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("choices = %+v", got.Choices)
	}
	tcs := got.Choices[0].Delta.ToolCalls
	if len(tcs) != 1 || tcs[0].ID != "c1" || tcs[0].Function.Name != "read" || tcs[0].Function.Arguments != `{"p":"a"}` {
		t.Fatalf("tool_calls = %+v", tcs)
	}
	u := got.Usage.ToUsage()
	if u.InputTokens != 100 || u.OutputTokens != 20 || u.CacheReadTokens != 60 || u.CacheWriteTokens != 10 || u.ThoughtTokens != 8 {
		t.Fatalf("usage = %+v", u)
	}
}

func TestRunnerRunTurnAndErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("Authorization") {
		case "Bearer bad":
			w.WriteHeader(http.StatusUnauthorized)
			return
		case "Bearer broke":
			w.WriteHeader(http.StatusPaymentRequired)
			return
		}
		var req native.CompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n")
	}))
	defer srv.Close()

	runner := native.New(native.Config{BaseURL: srv.URL, APIKey: "good", DefaultModel: "m1"})
	var streamed strings.Builder
	res, err := runner.RunTurn(context.Background(), engine.TurnRequest{
		Prompt: "ping",
		OnProgress: func(p engine.Progress) {
			streamed.WriteString(p.TextDelta)
		},
	})
	if err != nil {
		t.Fatalf("RunTurn error: %v", err)
	}
	if res.Text != "OK" || streamed.String() != "OK" || res.Usage.InputTokens != 12 || res.Usage.OutputTokens != 3 {
		t.Fatalf("unexpected result: %+v streamed=%q", res, streamed.String())
	}

	if _, err := native.New(native.Config{BaseURL: srv.URL, APIKey: "bad"}).RunTurn(context.Background(), engine.TurnRequest{Prompt: "x"}); !errors.Is(err, native.ErrUnauthorized) {
		t.Fatalf("401 err = %v, want ErrUnauthorized", err)
	}
	if _, err := native.New(native.Config{BaseURL: srv.URL, APIKey: "broke"}).RunTurn(context.Background(), engine.TurnRequest{Prompt: "x"}); !errors.Is(err, native.ErrBalanceExhausted) {
		t.Fatalf("402 err = %v, want ErrBalanceExhausted", err)
	}
}
