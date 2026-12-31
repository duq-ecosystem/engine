// Package native implements an OpenAI-compatible Chat Completions SSE streaming client and engine.Runner.
package native

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/duq-ecosystem/engine"
)

var (
	// ErrUnauthorized is returned on HTTP 401 from the model provider.
	ErrUnauthorized = errors.New("the model provider rejected the API key (401).")
	// ErrBalanceExhausted is returned on HTTP 402 from the model provider.
	ErrBalanceExhausted = errors.New("the model provider's balance is used up.")
	// ErrStreamEnded is returned when an SSE stream terminates before [DONE] or without a finish_reason.
	ErrStreamEnded = errors.New("the model provider's stream ended early.")
	// ErrMediaUnsupported marks an HTTP 400/415/422 refusal on a request carrying image or file parts.
	ErrMediaUnsupported = errors.New("the model provider rejected media content.")
	// ErrNoUsage is returned when a streaming completion finishes without reporting token usage.
	ErrNoUsage = errors.New("the model provider reported no token usage.")
)

// ContentPart is one multimodal element of an OpenAI-compatible chat message's content array.
type ContentPart struct {
	Type     string    `json:"type"`
	Text     string    `json:"text,omitempty"`
	ImageURL *ImageURL `json:"image_url,omitempty"`
	File     *FilePart `json:"file,omitempty"`
}

// ImageURL carries a URL or data URI for an image_url content part.
type ImageURL struct {
	URL string `json:"url"`
}

// FilePart carries a filename and base64 data URI for a file content part.
type FilePart struct {
	Filename string `json:"filename,omitempty"`
	FileData string `json:"file_data"`
}

// Message is one message of the OpenAI-compatible chat completion protocol.
// When Parts is non-empty it marshals Content as an array of multimodal parts instead of a plain string.
type Message struct {
	Role             string        `json:"role"`
	Content          string        `json:"content"`
	Parts            []ContentPart `json:"-"`
	ReasoningContent string        `json:"reasoning_content,omitempty"`
	ToolCalls        []ToolCall    `json:"tool_calls,omitempty"`
	ToolCallID       string        `json:"tool_call_id,omitempty"`
}

// MarshalJSON encodes Message using Parts when non-empty, or plain string Content otherwise.
func (m Message) MarshalJSON() ([]byte, error) {
	if len(m.Parts) == 0 {
		type plain Message
		return json.Marshal(plain(m))
	}
	return json.Marshal(struct {
		Role             string        `json:"role"`
		Content          []ContentPart `json:"content"`
		ReasoningContent string        `json:"reasoning_content,omitempty"`
		ToolCalls        []ToolCall    `json:"tool_calls,omitempty"`
		ToolCallID       string        `json:"tool_call_id,omitempty"`
	}{
		Role:             m.Role,
		Content:          m.Parts,
		ReasoningContent: m.ReasoningContent,
		ToolCalls:        m.ToolCalls,
		ToolCallID:       m.ToolCallID,
	})
}

// ToolDefinition declares one callable function tool in a CompletionRequest.
type ToolDefinition struct {
	Type     string             `json:"type"`
	Function FunctionDefinition `json:"function"`
}

// FunctionDefinition describes a function tool's name, description, and JSON Schema parameters.
type FunctionDefinition struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
}

// ToolCall represents a single model-requested function invocation.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

// FunctionCall names the invoked function and its raw JSON arguments string.
type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolCallDelta is an indexed streaming delta for a ToolCall.
type ToolCallDelta struct {
	ToolCall
	Index int `json:"index"`
}

// StreamOptions configures optional streaming behavior such as usage reporting.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// CompletionRequest is the JSON body sent to POST /chat/completions.
type CompletionRequest struct {
	Model           string           `json:"model"`
	ReasoningEffort string           `json:"reasoning_effort,omitempty"`
	Messages        []Message        `json:"messages"`
	Tools           []ToolDefinition `json:"tools,omitempty"`
	Stream          bool             `json:"stream"`
	StreamOptions   StreamOptions    `json:"stream_options"`
}

// HasMedia reports whether any message in r contains an image or file part.
func (r CompletionRequest) HasMedia() bool {
	for _, m := range r.Messages {
		for _, p := range m.Parts {
			if p.ImageURL != nil || p.File != nil {
				return true
			}
		}
	}
	return false
}

// Choice is one choice entry in a streaming Chunk.
type Choice struct {
	Delta        Delta  `json:"delta"`
	FinishReason string `json:"finish_reason"`
}

// Chunk is one SSE event (or the merged result of an entire stream) from /chat/completions.
type Chunk struct {
	Choices []Choice  `json:"choices"`
	Usage   *APIUsage `json:"usage"`
}

// Delta holds incremental content, reasoning, and tool-call fragments.
type Delta struct {
	Content          string          `json:"content"`
	ReasoningContent string          `json:"reasoning_content"`
	Reasoning        string          `json:"reasoning"`
	ToolCalls        []ToolCallDelta `json:"tool_calls"`
}

// ReasoningText returns ReasoningContent when non-empty, else Reasoning.
func (d Delta) ReasoningText() string {
	if d.ReasoningContent != "" {
		return d.ReasoningContent
	}
	return d.Reasoning
}

// APIUsage holds token counts reported by OpenAI-compatible providers (including OpenRouter and Anthropic proxies).
type APIUsage struct {
	PromptTokens             int64 `json:"prompt_tokens"`
	CompletionTokens         int64 `json:"completion_tokens"`
	CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
	PromptTokensDetails      struct {
		CachedTokens             int64 `json:"cached_tokens"`
		CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
		CacheWriteTokens         int64 `json:"cache_write_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

// CacheWrite returns the cache write token count across standard and proxy field locations.
func (u *APIUsage) CacheWrite() int64 {
	if u == nil {
		return 0
	}
	if u.CacheCreationInputTokens != 0 {
		return u.CacheCreationInputTokens
	}
	if u.PromptTokensDetails.CacheCreationInputTokens != 0 {
		return u.PromptTokensDetails.CacheCreationInputTokens
	}
	return u.PromptTokensDetails.CacheWriteTokens
}

// ToUsage converts APIUsage into an engine.Usage value.
func (u *APIUsage) ToUsage() engine.Usage {
	if u == nil {
		return engine.Usage{}
	}
	cacheRead := u.PromptTokensDetails.CachedTokens
	cacheWrite := u.CacheWrite()
	input := max(u.PromptTokens, cacheRead+cacheWrite)
	return engine.Usage{
		InputTokens:      input,
		OutputTokens:     u.CompletionTokens,
		CacheReadTokens:  cacheRead,
		CacheWriteTokens: cacheWrite,
		ThoughtTokens:    u.CompletionTokensDetails.ReasoningTokens,
	}
}

// ProviderError is the standard JSON error envelope returned on non-200 responses.
type ProviderError struct {
	Error struct {
		Message string `json:"message"`
	} `json:"error"`
}

// StatusError is a non-200 HTTP refusal from the model provider other than 401 and 402.
type StatusError struct {
	Code    int
	Message string
}

// Error formats StatusError as a readable sentence.
func (e StatusError) Error() string {
	return fmt.Sprintf("the model provider answered %d: %s", e.Code, e.Message)
}

// MediaUnsupportedError wraps a StatusError on a media request so errors.Is matches ErrMediaUnsupported.
type MediaUnsupportedError struct {
	Err StatusError
}

// Error returns the underlying provider status message.
func (e MediaUnsupportedError) Error() string { return e.Err.Error() }

// Unwrap exposes both the underlying StatusError and ErrMediaUnsupported.
func (e MediaUnsupportedError) Unwrap() []error { return []error{e.Err, ErrMediaUnsupported} }

// IsMediaRejectionStatus reports whether HTTP status code is 400, 415, or 422.
func IsMediaRejectionStatus(code int) bool {
	return code == http.StatusBadRequest ||
		code == http.StatusUnsupportedMediaType ||
		code == http.StatusUnprocessableEntity
}

// HTTPRequest describes one authenticated HTTP request to an OpenAI-compatible provider.
type HTTPRequest struct {
	Method string
	URL    string
	Key    string
	Body   io.Reader
}

// Do sends r using client and passes the HTTP 200 body to read.
// HTTP 401 returns ErrUnauthorized, HTTP 402 returns ErrBalanceExhausted, and any other status returns StatusError.
func Do(ctx context.Context, client *http.Client, r HTTPRequest, read func(io.Reader) error) (err error) {
	if client == nil {
		client = http.DefaultClient
	}
	req, err := http.NewRequestWithContext(ctx, r.Method, r.URL, r.Body)
	if err != nil {
		return err
	}
	if r.Key != "" {
		req.Header.Set("Authorization", "Bearer "+r.Key)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, resp.Body.Close()) }()
	switch resp.StatusCode {
	case http.StatusOK:
		if read == nil {
			return nil
		}
		return read(resp.Body)
	case http.StatusUnauthorized:
		return ErrUnauthorized
	case http.StatusPaymentRequired:
		return ErrBalanceExhausted
	}
	var failure ProviderError
	if json.NewDecoder(resp.Body).Decode(&failure) != nil || failure.Error.Message == "" {
		failure.Error.Message = http.StatusText(resp.StatusCode)
	}
	return StatusError{Code: resp.StatusCode, Message: failure.Error.Message}
}
