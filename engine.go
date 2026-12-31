// Package engine defines the turn-scoped execution port shared by the proprietary claude and antigravity CLI adapters.
package engine

import (
	"context"
	"strings"
)

// MCPServer describes one HTTP MCP server exposed to a CLI turn.
type MCPServer struct {
	Name        string
	URL         string
	BearerToken string
	Eager       bool
}

// Usage summarizes cumulative 5-dimensional token usage reported by a CLI turn.
type Usage struct {
	InputTokens      int64 `json:"input_tokens,omitempty"`
	OutputTokens     int64 `json:"output_tokens,omitempty"`
	CacheReadTokens  int64 `json:"cache_read_tokens,omitempty"`
	CacheWriteTokens int64 `json:"cache_write_tokens,omitempty"`
	ThoughtTokens    int64 `json:"thought_tokens,omitempty"`
}

// IsZero reports whether all token counters in u are zero or negative.
func (u Usage) IsZero() bool {
	return u.InputTokens <= 0 &&
		u.OutputTokens <= 0 &&
		u.CacheReadTokens <= 0 &&
		u.CacheWriteTokens <= 0 &&
		u.ThoughtTokens <= 0
}

// Add returns the component-wise sum of u and other.
func (u Usage) Add(other Usage) Usage {
	return Usage{
		InputTokens:      u.InputTokens + other.InputTokens,
		OutputTokens:     u.OutputTokens + other.OutputTokens,
		CacheReadTokens:  u.CacheReadTokens + other.CacheReadTokens,
		CacheWriteTokens: u.CacheWriteTokens + other.CacheWriteTokens,
		ThoughtTokens:    u.ThoughtTokens + other.ThoughtTokens,
	}
}

// Max returns the component-wise maximum of u and other.
func (u Usage) Max(other Usage) Usage {
	return Usage{
		InputTokens:      max(u.InputTokens, other.InputTokens),
		OutputTokens:     max(u.OutputTokens, other.OutputTokens),
		CacheReadTokens:  max(u.CacheReadTokens, other.CacheReadTokens),
		CacheWriteTokens: max(u.CacheWriteTokens, other.CacheWriteTokens),
		ThoughtTokens:    max(u.ThoughtTokens, other.ThoughtTokens),
	}
}

// WorkerUsage attributes token consumption and lifecycle state to one child subagent or swarm worker.
type WorkerUsage struct {
	ID     string `json:"id"`
	Label  string `json:"label,omitempty"`
	Status string `json:"status,omitempty"`
	Usage  Usage  `json:"usage"`
}

// TurnPhases breaks down wall-clock milliseconds spent inside a CLI turn.
type TurnPhases struct {
	SessionInitMs int64 `json:"session_init_ms,omitempty"`
	TTFTMs        int64 `json:"ttft_ms,omitempty"`
	HasTTFT       bool  `json:"-"`
	ThinkingMs    int64 `json:"thinking_ms,omitempty"`
	ToolExecMs    int64 `json:"tool_exec_ms,omitempty"`
	LLMMs         int64 `json:"llm_ms,omitempty"`
	ExecMs        int64 `json:"exec_ms,omitempty"`
}

// Progress describes an incremental live update emitted while a turn is running.
type Progress struct {
	// Kind classifies the progress event: thinking, tool, subagent, plan, compaction, or usage.
	Kind string
	// Status is a short human-readable activity description.
	Status string
	// Tool is the programmatic tool name when Kind is "tool".
	Tool string
	// ToolCallID uniquely identifies a tool invocation across pending/in_progress/completed updates.
	ToolCallID string
	// Subagent identifies the child subagent when the event comes from or announces a subagent.
	Subagent string
	// SubagentState reports the subagent lifecycle state (running, idle, awaiting_input, completed, failed).
	SubagentState string
	// CompactionID identifies a context compaction event for deduplication.
	CompactionID string
	// IsError is true when a tool or subagent update reports an error.
	IsError bool
	// TextDelta is an incremental chunk of lead assistant text output (never subagent chatter).
	TextDelta string
	// Usage carries updated cumulative total token counts across lead and child sessions.
	Usage *Usage
	// LeadUsage carries updated cumulative token counts for the lead session alone.
	LeadUsage *Usage
	// Workers carries updated per-worker token and status summaries.
	Workers []WorkerUsage
	// ContextUsed reports the latest lead context window token fill when reported by the runtime.
	ContextUsed int64
	// ContextSize reports the lead context window token capacity when reported by the runtime.
	ContextSize int64
	// Phases carries live mid-turn phase timings when updated.
	Phases *TurnPhases
}

// TurnRequest describes one turn executed inside a working directory with optional HTTP MCP servers.
type TurnRequest struct {
	WorkDir   string
	Prompt    string
	Model     string
	Effort    string
	SessionID string
	// Swarm allows the runtime's multi-agent team mode when explicitly granted by the caller.
	Swarm      bool
	MCPServers []MCPServer
	OnProgress func(Progress)
	Joining    <-chan string
}

// TurnResult holds the final text response, session metadata, token/worker breakdown, phase timings, and unconsumed joins.
type TurnResult struct {
	Text          string
	SessionID     string
	SessionStatus string
	Retries       int
	Usage         Usage
	LeadUsage     Usage
	Workers       []WorkerUsage
	ContextUsed   int64
	ContextSize   int64
	Phases        TurnPhases
	Unconsumed    []string
}

// Runner executes a single turn of a proprietary coding CLI and leaves zero idle subprocesses after returning.
type Runner interface {
	RunTurn(ctx context.Context, req TurnRequest) (TurnResult, error)
}

// CleanFlagToken validates a model or effort identifier so untrusted metadata cannot inject CLI flags.
func CleanFlagToken(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" || strings.HasPrefix(s, "-") || len(s) > 128 {
		return ""
	}
	for i := range len(s) {
		if !isFlagTokenByte(s[i]) {
			return ""
		}
	}
	return s
}

func isFlagTokenByte(c byte) bool {
	if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') {
		return true
	}
	switch c {
	case '-', '_', '.', ':', '/', '@':
		return true
	default:
		return false
	}
}
