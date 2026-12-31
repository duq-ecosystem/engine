package native

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// ReadStream reads OpenAI-compatible SSE events from body up to "data: [DONE]", merging chunks into one Chunk
// and invoking optional onReasoning and onText callbacks for each non-empty delta.
func ReadStream(body io.Reader, onReasoning, onText func(string)) (Chunk, error) {
	var got Chunk
	lines := bufio.NewReader(body)
	for {
		data, err := nextData(lines)
		switch {
		case err != nil:
			return Chunk{Usage: got.Usage}, err
		case data == "[DONE]" && (len(got.Choices) == 0 || got.Choices[0].FinishReason == ""):
			return Chunk{Usage: got.Usage}, ErrStreamEnded
		case data == "[DONE]":
			return got, nil
		}
		var c Chunk
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			return Chunk{Usage: got.Usage}, fmt.Errorf("the model provider sent %q: %w", data, err)
		}
		if err := got.add(c, onReasoning, onText); err != nil {
			return Chunk{Usage: got.Usage}, err
		}
	}
}

func (m *Chunk) add(c Chunk, onReasoning, onText func(string)) error {
	if c.Usage != nil {
		m.Usage = c.Usage
	}
	if len(c.Choices) == 0 {
		return nil
	}
	piece := c.Choices[0]
	if len(m.Choices) == 0 {
		m.Choices = c.Choices[:1:1]
		m.Choices[0].Delta = Delta{}
	}
	into := &m.Choices[0]
	think := piece.Delta.ReasoningText()
	into.Delta.Content += piece.Delta.Content
	into.Delta.ReasoningContent += think
	if piece.FinishReason != "" {
		into.FinishReason = piece.FinishReason
	}
	if think != "" && onReasoning != nil {
		onReasoning(think)
	}
	if piece.Delta.Content != "" && onText != nil {
		onText(piece.Delta.Content)
	}
	return MergeToolCalls(&into.Delta.ToolCalls, piece.Delta.ToolCalls)
}

// MergeToolCalls appends streaming tool-call deltas into dst, indexing each delta by its ToolCallDelta.Index.
func MergeToolCalls(dst *[]ToolCallDelta, deltas []ToolCallDelta) error {
	for _, d := range deltas {
		switch {
		case d.Index < 0 || d.Index > len(*dst):
			return fmt.Errorf("the model provider sent tool call index %d after %d calls", d.Index, len(*dst))
		case d.Index == len(*dst):
			*dst = append(*dst, ToolCallDelta{ToolCall: ToolCall{Type: "function"}, Index: d.Index})
		}
		tc := &(*dst)[d.Index]
		if d.ID != "" {
			tc.ID = d.ID
		}
		tc.Function.Name += d.Function.Name
		tc.Function.Arguments += d.Function.Arguments
	}
	return nil
}

func nextData(lines *bufio.Reader) (string, error) {
	for {
		line, err := lines.ReadString('\n')
		switch {
		case errors.Is(err, io.EOF) && line == "":
			return "", ErrStreamEnded
		case err != nil && !errors.Is(err, io.EOF):
			return "", err
		}
		if data, ok := strings.CutPrefix(strings.TrimRight(line, "\r\n"), "data:"); ok {
			return strings.TrimPrefix(data, " "), nil
		}
	}
}
