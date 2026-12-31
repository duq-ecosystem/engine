package claude

import (
	"encoding/json"
	"io"
	"os"
	"strings"

	"github.com/duq-ecosystem/engine"
)

// ContentBlock is one block of a user message in the Claude CLI stream-json protocol.
type ContentBlock struct {
	Type   string       `json:"type"`
	Text   string       `json:"text,omitempty"`
	Source *BlockSource `json:"source,omitempty"`
}

// BlockSource carries base64-encoded binary data for image or document content blocks.
type BlockSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

// UserLine is one line of Claude CLI stream-json input carrying a user message.
type UserLine struct {
	Type    string `json:"type"`
	Message struct {
		Role    string         `json:"role"`
		Content []ContentBlock `json:"content"`
	} `json:"message"`
	ParentToolUseID *string `json:"parent_tool_use_id"`
}

// WriteUserBlocks writes blocks as one stream-json user input line to w.
func WriteUserBlocks(w io.Writer, blocks []ContentBlock) error {
	var line UserLine
	line.Type = "user"
	line.Message.Role = "user"
	line.Message.Content = blocks
	raw, err := json.Marshal(line)
	if err != nil {
		return err
	}
	_, err = w.Write(append(raw, '\n'))
	return err
}

// WriteUserText writes a single text user message as one stream-json line to w.
func WriteUserText(w io.Writer, text string) error {
	return WriteUserBlocks(w, []ContentBlock{{Type: "text", Text: text}})
}

// OutputTokensDetails carries optional thinking token breakdown inside Claude stream usage.
type OutputTokensDetails struct {
	ThinkingTokens int64 `json:"thinking_tokens"`
}

// StreamUsage carries token counts reported on Claude stream-json assistant, stream_event, or result lines.
type StreamUsage struct {
	InputTokens              int64                `json:"input_tokens"`
	OutputTokens             int64                `json:"output_tokens"`
	CacheReadInputTokens     int64                `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int64                `json:"cache_creation_input_tokens"`
	OutputTokensDetails      *OutputTokensDetails `json:"output_tokens_details,omitempty"`
	ThinkingTokens           int64                `json:"thinking_tokens,omitempty"`
}

// Thinking returns the thinking token count from OutputTokensDetails when present, else ThinkingTokens.
func (u StreamUsage) Thinking() int64 {
	if u.OutputTokensDetails != nil {
		return u.OutputTokensDetails.ThinkingTokens
	}
	return u.ThinkingTokens
}

// ToUsage converts u into an engine.Usage value.
func (u StreamUsage) ToUsage() engine.Usage {
	return engine.Usage{
		InputTokens:      u.InputTokens,
		OutputTokens:     u.OutputTokens,
		CacheReadTokens:  u.CacheReadInputTokens,
		CacheWriteTokens: u.CacheCreationInputTokens,
		ThoughtTokens:    u.Thinking(),
	}
}

// MentionsLostSession reports whether s indicates a missing, unknown, or corrupt Claude CLI session.
func MentionsLostSession(s string) bool {
	return mentionsLostSession(s)
}

// WriteMCPConfig writes a Claude CLI --mcp-config JSON file for servers with mode 0600.
func WriteMCPConfig(path string, servers []engine.MCPServer) error {
	entries := make(map[string]any, len(servers))
	for _, s := range servers {
		name := strings.TrimSpace(s.Name)
		url := strings.TrimSpace(s.URL)
		if name == "" || url == "" {
			continue
		}
		headers := map[string]string{}
		if s.BearerToken != "" {
			headers["Authorization"] = "Bearer " + s.BearerToken
		}
		entries[name] = map[string]any{
			"type":    "http",
			"url":     url,
			"headers": headers,
		}
	}
	raw, err := json.Marshal(map[string]any{"mcpServers": entries})
	if err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o600)
}
