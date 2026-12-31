package native

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/duq-ecosystem/engine"
)

// Config configures the native OpenAI-compatible Runner.
type Config struct {
	BaseURL      string
	APIKey       string
	DefaultModel string
	SystemPrompt string
	HTTPClient   *http.Client
}

// Runner executes single-turn completions against an OpenAI-compatible Chat Completions endpoint.
type Runner struct {
	cfg    Config
	client *http.Client
}

var _ engine.Runner = (*Runner)(nil)

// New constructs a native OpenAI-compatible engine runner.
func New(cfg Config) *Runner {
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{}
	}
	cfg.BaseURL = strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	return &Runner{cfg: cfg, client: client}
}

// Complete sends req to baseURL/chat/completions using client and key, streaming deltas to onReasoning and onText.
func Complete(
	ctx context.Context,
	client *http.Client,
	baseURL, key string,
	req CompletionRequest,
	onReasoning, onText func(string),
) (Chunk, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return Chunk{}, err
	}
	var resp Chunk
	url := strings.TrimRight(baseURL, "/") + "/chat/completions"
	err = Do(ctx, client, HTTPRequest{
		Method: http.MethodPost,
		URL:    url,
		Key:    key,
		Body:   bytes.NewReader(body),
	}, func(r io.Reader) error {
		var readErr error
		resp, readErr = ReadStream(r, onReasoning, onText)
		return readErr
	})
	if err != nil {
		var se StatusError
		if req.HasMedia() && errors.As(err, &se) && IsMediaRejectionStatus(se.Code) {
			return Chunk{Usage: resp.Usage}, MediaUnsupportedError{Err: se}
		}
		return Chunk{Usage: resp.Usage}, err
	}
	if resp.Usage == nil {
		return Chunk{}, ErrNoUsage
	}
	return resp, nil
}

// RunTurn sends req.Prompt as a single streaming chat completion and returns the accumulated text and usage.
func (r *Runner) RunTurn(ctx context.Context, req engine.TurnRequest) (engine.TurnResult, error) {
	phases := engine.NewPhaseTracker(nil)
	phases.MarkSessionInit(time.Now())
	phases.StartExec()

	model := engine.CleanFlagToken(req.Model)
	if model == "" {
		model = strings.TrimSpace(r.cfg.DefaultModel)
	}
	msgs := make([]Message, 0, 2)
	if sys := strings.TrimSpace(r.cfg.SystemPrompt); sys != "" {
		msgs = append(msgs, Message{Role: "system", Content: sys})
	}
	msgs = append(msgs, Message{Role: "user", Content: req.Prompt})

	cReq := CompletionRequest{
		Model:           model,
		ReasoningEffort: engine.CleanFlagToken(req.Effort),
		Messages:        msgs,
		Stream:          true,
		StreamOptions:   StreamOptions{IncludeUsage: true},
	}

	onReasoning := func(string) {
		phases.SetThinking(true)
		if req.OnProgress != nil {
			ph := phases.Snapshot()
			req.OnProgress(engine.Progress{Kind: "thinking", Status: "thinking", Phases: &ph})
		}
	}
	onText := func(delta string) {
		phases.ObserveOutput()
		if req.OnProgress != nil {
			ph := phases.Snapshot()
			req.OnProgress(engine.Progress{TextDelta: delta, Phases: &ph})
		}
	}

	resp, err := Complete(ctx, r.client, r.cfg.BaseURL, r.cfg.APIKey, cReq, onReasoning, onText)
	phases.FinishExec()

	usage := resp.Usage.ToUsage()
	res := engine.TurnResult{
		SessionStatus: "fresh",
		Usage:         usage,
		LeadUsage:     usage,
		Phases:        phases.Snapshot(),
	}
	if len(resp.Choices) > 0 {
		res.Text = resp.Choices[0].Delta.Content
	}
	if err != nil {
		return res, err
	}
	return res, nil
}
