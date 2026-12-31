package antigravity_test

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/coder/acp-go-sdk"

	"github.com/duq-ecosystem/engine"
	"github.com/duq-ecosystem/engine/antigravity"
)

type fakeACPAgent struct {
	acp.Agent
	conn *acp.AgentSideConnection

	mu      sync.Mutex
	caps    []acp.ClientCapabilities
	cwds    []string
	metas   []acp.Meta
	servers [][]acp.McpServer
	models  []string
	efforts []string
	prompts []string
	loaded  []string
}

func (*fakeACPAgent) Cancel(context.Context, acp.CancelNotification) error { return nil }

func (a *fakeACPAgent) Initialize(_ context.Context, req acp.InitializeRequest) (acp.InitializeResponse, error) {
	a.mu.Lock()
	a.caps = append(a.caps, req.ClientCapabilities)
	a.mu.Unlock()
	return acp.InitializeResponse{
		ProtocolVersion: acp.ProtocolVersionNumber,
		AuthMethods:     []acp.AuthMethod{},
		AgentInfo:       &acp.Implementation{Name: "agy", Version: "1.5.32"},
	}, nil
}

func (a *fakeACPAgent) NewSession(_ context.Context, req acp.NewSessionRequest) (acp.NewSessionResponse, error) {
	a.mu.Lock()
	a.cwds = append(a.cwds, req.Cwd)
	a.metas = append(a.metas, req.Meta)
	a.servers = append(a.servers, req.McpServers)
	a.mu.Unlock()
	return acp.NewSessionResponse{SessionId: "agy-s1"}, nil
}

func (a *fakeACPAgent) LoadSession(ctx context.Context, req acp.LoadSessionRequest) (acp.LoadSessionResponse, error) {
	switch string(req.SessionId) {
	case "missing-session":
		return acp.LoadSessionResponse{}, acp.NewRequestError(-32002, "session not found", nil)
	case "corrupt-session":
		return acp.LoadSessionResponse{}, acp.NewInternalError("corrupt transcript after SIGKILL")
	}
	// Simulate agy acp replaying prior-turn history during session/load before LoadSessionResponse returns.
	replayTool := "old_history_tool"
	_ = a.conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: req.SessionId,
		Update: acp.SessionUpdate{
			ToolCall: &acp.SessionUpdateToolCall{
				ToolCallId: "replayed-tc-1",
				Name:       &replayTool,
				Title:      "Replayed historical tool",
			},
		},
	})
	_ = emitTurnUsage(ctx, a.conn, req.SessionId, 80000, 99000, 8800, 77000)
	a.mu.Lock()
	a.loaded = append(a.loaded, string(req.SessionId))
	a.servers = append(a.servers, req.McpServers)
	a.mu.Unlock()
	return acp.LoadSessionResponse{}, nil
}

func (a *fakeACPAgent) SetSessionConfigOption(_ context.Context, req acp.SetSessionConfigOptionRequest) (acp.SetSessionConfigOptionResponse, error) {
	if req.ValueId != nil {
		a.mu.Lock()
		switch req.ValueId.ConfigId {
		case "model":
			a.models = append(a.models, string(req.ValueId.Value))
		case "thought_level":
			a.efforts = append(a.efforts, string(req.ValueId.Value))
		}
		a.mu.Unlock()
	}
	return acp.SetSessionConfigOptionResponse{}, nil
}

func (a *fakeACPAgent) Prompt(ctx context.Context, req acp.PromptRequest) (acp.PromptResponse, error) {
	var text string
	if len(req.Prompt) > 0 && req.Prompt[0].Text != nil {
		text = req.Prompt[0].Text.Text
	}
	a.mu.Lock()
	a.prompts = append(a.prompts, text)
	a.mu.Unlock()

	for _, toolName := range []string{"bash", "mcp_board-hub_card_get"} {
		perm, err := a.conn.RequestPermission(ctx, acp.RequestPermissionRequest{
			SessionId: req.SessionId,
			ToolCall:  acp.ToolCallUpdate{ToolCallId: acp.ToolCallId("tc-" + toolName)},
			Options: []acp.PermissionOption{
				{OptionId: "allow-once", Name: "Allow Once", Kind: acp.PermissionOptionKindAllowOnce},
				{OptionId: "reject-once", Name: "Reject", Kind: acp.PermissionOptionKindRejectOnce},
			},
		})
		if err != nil {
			return acp.PromptResponse{}, err
		}
		if perm.Outcome.Selected == nil || perm.Outcome.Selected.OptionId != "allow-once" {
			return acp.PromptResponse{}, acp.NewInternalError("tool permission denied for " + toolName)
		}
	}

	// Lead invoke_subagent ToolCall without SubagentUpdate must still populate Progress.Subagent with role + tier.
	invokeName := "invoke_subagent"
	if err := a.conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: req.SessionId,
		Update: acp.SessionUpdate{
			ToolCall: &acp.SessionUpdateToolCall{
				ToolCallId: "lead-invoke-1",
				Name:       &invokeName,
				Title:      "Run invoke_subagent",
				RawInput:   []byte(`{"Role":"Codebase Auditor","TypeName":"research","Model":"pro"}`),
			},
		},
	}); err != nil {
		return acp.PromptResponse{}, err
	}

	// Emit SubagentUpdate + child session tool call + child message (which must NOT pollute lead output) + lead plan + compaction.
	if err := a.conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: req.SessionId,
		Update: acp.SessionUpdate{
			SubagentUpdate: &acp.SessionSubagentUpdate{
				SessionId: "child-sub-1",
				Title:     acp.PatchSet("a2a-auditor"),
			},
		},
	}); err != nil {
		return acp.PromptResponse{}, err
	}
	subToolName := "read_file"
	if err := a.conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: "child-sub-1",
		Update: acp.SessionUpdate{
			ToolCall: &acp.SessionUpdateToolCall{
				ToolCallId: "child-tc-1",
				Name:       &subToolName,
				Title:      "Read internal/a2a/a2a.go",
			},
		},
	}); err != nil {
		return acp.PromptResponse{}, err
	}
	if err := a.conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: "child-sub-1",
		Update:    acp.UpdateAgentMessageText("CHILD_INTERNAL_TEXT_DO_NOT_LEAK"),
	}); err != nil {
		return acp.PromptResponse{}, err
	}
	if err := a.conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: req.SessionId,
		Update: acp.UpdatePlan(
			acp.PlanEntry{Content: "Audit a2a", Priority: acp.PlanEntryPriorityHigh, Status: acp.PlanEntryStatusInProgress},
			acp.PlanEntry{Content: "Run tests", Priority: acp.PlanEntryPriorityMedium, Status: acp.PlanEntryStatusPending},
		),
	}); err != nil {
		return acp.PromptResponse{}, err
	}
	if err := a.conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: req.SessionId,
		Update: acp.SessionUpdate{
			CompactionUpdate: &acp.SessionCompactionUpdate{},
		},
	}); err != nil {
		return acp.PromptResponse{}, err
	}

	for _, chunk := range []string{"part-1 ", "part-2"} {
		if err := a.conn.SessionUpdate(ctx, acp.SessionNotification{
			SessionId: req.SessionId,
			Update:    acp.UpdateAgentMessageText(chunk),
		}); err != nil {
			return acp.PromptResponse{}, err
		}
	}
	cached := int64(12300)
	return acp.PromptResponse{
		StopReason: acp.StopReasonEndTurn,
		Usage: &acp.Usage{
			InputTokens:      5100,
			OutputTokens:     640,
			CachedReadTokens: &cached,
		},
	}, nil
}

func TestAntigravityACPAdapterPermissionsResumeAndShutdown(t *testing.T) {
	t.Parallel()
	agent := &fakeACPAgent{}
	var closedCount atomic.Int32

	runner := antigravity.New(antigravity.Config{
		Starter: func(_ context.Context, _ string) (io.WriteCloser, io.ReadCloser, func() error, error) {
			c2aR, c2aW := io.Pipe()
			a2cR, a2cW := io.Pipe()
			agent.conn = acp.NewAgentSideConnection(agent, a2cW, c2aR)
			closeFn := func() error {
				closedCount.Add(1)
				_ = c2aW.Close()
				_ = a2cW.Close()
				_ = c2aR.Close()
				_ = a2cR.Close()
				return nil
			}
			return c2aW, a2cR, closeFn, nil
		},
	})

	workDir := t.TempDir()

	hubServers := []engine.MCPServer{{
		Name:        "board-hub",
		URL:         "https://hub.example/mcp",
		BearerToken: "hub-key-swarm",
		Eager:       true,
	}}

	var progressEvents []engine.Progress
	res1, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:    workDir,
		Prompt:     "implement TASK-44",
		Model:      "gemini-3-pro",
		MCPServers: hubServers,
		OnProgress: func(p engine.Progress) {
			if p.Status != "" {
				progressEvents = append(progressEvents, p)
			}
		},
	})
	if err != nil {
		t.Fatalf("RunTurn 1: %v", err)
	}
	if res1.Text != "part-1 part-2" || res1.SessionID != "agy-s1" || closedCount.Load() != 1 {
		t.Fatalf("RunTurn 1 = %+v closed=%d", res1, closedCount.Load())
	}
	if res1.Usage.InputTokens != 5100 || res1.Usage.OutputTokens != 640 || res1.Usage.CacheReadTokens != 12300 {
		t.Fatalf("RunTurn 1 Usage = %+v, want (5100, 640, 12300)", res1.Usage)
	}
	sawSub, sawInvokeSub, sawChildTool, sawPlan, sawCompact := false, false, false, false, false
	for _, ev := range progressEvents {
		switch ev.Kind {
		case "subagent":
			if ev.Subagent == "a2a-auditor" {
				sawSub = true
			}
		case "tool":
			if ev.Tool == "invoke_subagent" && ev.Subagent == "Codebase Auditor (pro)" {
				sawInvokeSub = true
			}
			if ev.Subagent == "a2a-auditor" && strings.Contains(ev.Status, "Read internal/a2a/a2a.go") {
				sawChildTool = true
			}
		case "plan":
			if strings.Contains(ev.Status, "Audit a2a") {
				sawPlan = true
			}
		case "compaction":
			sawCompact = true
		}
	}
	if !sawSub || !sawInvokeSub || !sawChildTool || !sawPlan || !sawCompact {
		t.Fatalf("missing ACP subagent/invoke_subagent/child-tool/plan/compaction progress: %+v", progressEvents)
	}

	var progressEvents2 []engine.Progress
	res2, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:    workDir,
		Prompt:     "fix lint",
		Model:      "gemini-4-neon-high",
		Effort:     "xhigh",
		SessionID:  res1.SessionID,
		MCPServers: hubServers,
		OnProgress: func(p engine.Progress) {
			if p.Status != "" {
				progressEvents2 = append(progressEvents2, p)
			}
		},
	})
	if err != nil || res2.SessionID != "agy-s1" || closedCount.Load() != 2 {
		t.Fatalf("RunTurn 2 = (%+v, %v) closed=%d", res2, err, closedCount.Load())
	}
	if res2.Usage.InputTokens != 5100 || res2.Usage.OutputTokens != 640 || res2.Usage.CacheReadTokens != 12300 {
		t.Fatalf("RunTurn 2 Usage polluted by LoadSession replay: %+v", res2.Usage)
	}
	for _, ev := range progressEvents2 {
		if strings.Contains(ev.Status, "Replayed historical tool") || ev.Subagent == "agy-s1" {
			t.Fatalf("LoadSession history replay leaked into RunTurn 2 progress: %+v", ev)
		}
	}

	res3, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:    workDir,
		Prompt:     "after restart",
		Model:      "gemini-3-pro",
		SessionID:  "missing-session",
		MCPServers: hubServers,
	})
	if err != nil || res3.SessionID != "agy-s1" || closedCount.Load() != 3 {
		t.Fatalf("RunTurn 3 = (%+v, %v) closed=%d", res3, err, closedCount.Load())
	}
	if res1.SessionStatus != "fresh" || res2.SessionStatus != "resumed" || res3.SessionStatus != "recreated" || res3.Retries != 1 {
		t.Fatalf("SessionStatus = (%q, %q, %q retries=%d), want (fresh, resumed, recreated retries=1)",
			res1.SessionStatus, res2.SessionStatus, res3.SessionStatus, res3.Retries)
	}

	agent.mu.Lock()
	defer agent.mu.Unlock()
	if len(agent.caps) == 0 || agent.caps[0].Subagents == nil || agent.caps[0].Session == nil || agent.caps[0].Session.Compaction == nil {
		t.Fatalf("ClientCapabilities missing Subagents/Compaction: %+v", agent.caps)
	}
	if len(agent.cwds) != 2 || agent.cwds[0] != workDir {
		t.Fatalf("cwds = %v, want [%s %s]", agent.cwds, workDir, workDir)
	}
	if len(agent.servers) != 3 || len(agent.servers[0]) != 1 || agent.servers[0][0].Http == nil ||
		agent.servers[0][0].Http.Name != "board-hub" || agent.servers[0][0].Http.Url != "https://hub.example/mcp" {
		t.Fatalf("unexpected MCP servers: %+v", agent.servers)
	}
	var eager struct {
		Eager []string `json:"eagerMcpServers"`
	}
	if err := agent.metas[0].Get("antigravity", &eager); err != nil || len(eager.Eager) != 1 || eager.Eager[0] != "board-hub" {
		t.Fatalf("unexpected _meta.antigravity: %+v (err=%v)", eager, err)
	}
	if len(agent.prompts) != 3 || agent.prompts[0] != "implement TASK-44" || agent.prompts[1] != "fix lint" || agent.prompts[2] != "after restart" {
		t.Fatalf("unexpected prompts (must be raw without role scaffolding): %q", agent.prompts)
	}
	if len(agent.models) != 3 || agent.models[0] != "gemini-3-pro" || agent.models[1] != "gemini-4-neon-high" || agent.models[2] != "gemini-3-pro" {
		t.Fatalf("configured ACP models = %v, want [gemini-3-pro gemini-4-neon-high gemini-3-pro]", agent.models)
	}
	if len(agent.efforts) != 1 || agent.efforts[0] != "xhigh" {
		t.Fatalf("configured ACP thought_level = %v, want [xhigh]", agent.efforts)
	}
}

type scriptedACPAgent struct {
	acp.Agent
	conn    *acp.AgentSideConnection
	version string

	mu       sync.Mutex
	prompts  []string
	promptFn func(ctx context.Context, n int, text string, req acp.PromptRequest) (acp.PromptResponse, error)
}

func (*scriptedACPAgent) Cancel(context.Context, acp.CancelNotification) error { return nil }

func (a *scriptedACPAgent) Initialize(context.Context, acp.InitializeRequest) (acp.InitializeResponse, error) {
	v := a.version
	if v == "" {
		v = "1.5.32"
	}
	return acp.InitializeResponse{
		ProtocolVersion: acp.ProtocolVersionNumber,
		AuthMethods:     []acp.AuthMethod{},
		AgentInfo:       &acp.Implementation{Name: "agy", Version: v},
	}, nil
}

func (*scriptedACPAgent) NewSession(context.Context, acp.NewSessionRequest) (acp.NewSessionResponse, error) {
	return acp.NewSessionResponse{SessionId: "agy-scripted"}, nil
}

func (*scriptedACPAgent) LoadSession(_ context.Context, req acp.LoadSessionRequest) (acp.LoadSessionResponse, error) {
	if string(req.SessionId) == "corrupt" {
		return acp.LoadSessionResponse{}, acp.NewInternalError("corrupted session state")
	}
	return acp.LoadSessionResponse{}, nil
}

func (*scriptedACPAgent) SetSessionConfigOption(context.Context, acp.SetSessionConfigOptionRequest) (acp.SetSessionConfigOptionResponse, error) {
	return acp.SetSessionConfigOptionResponse{}, nil
}

func (a *scriptedACPAgent) Prompt(ctx context.Context, req acp.PromptRequest) (acp.PromptResponse, error) {
	var text string
	if len(req.Prompt) > 0 && req.Prompt[0].Text != nil {
		text = req.Prompt[0].Text.Text
	}
	a.mu.Lock()
	idx := len(a.prompts)
	a.prompts = append(a.prompts, text)
	fn := a.promptFn
	a.mu.Unlock()
	return fn(ctx, idx, text, req)
}

func newScriptedRunner(agent *scriptedACPAgent) *antigravity.Runner {
	return antigravity.New(antigravity.Config{
		Starter: func(_ context.Context, _ string) (io.WriteCloser, io.ReadCloser, func() error, error) {
			c2aR, c2aW := io.Pipe()
			a2cR, a2cW := io.Pipe()
			agent.conn = acp.NewAgentSideConnection(agent, a2cW, c2aR)
			closeFn := func() error {
				_ = c2aW.Close()
				_ = a2cW.Close()
				_ = c2aR.Close()
				_ = a2cR.Close()
				return nil
			}
			return c2aW, a2cR, closeFn, nil
		},
	})
}

func TestAntigravityToolBreaksCorruptSessionJoiningAndFailureDetection(t *testing.T) {
	t.Parallel()

	// 1. Live mid-turn steering (agy >= 1.5.31), tool-call \n\n breaks, and any-error LoadSession recovery.
	steeredGate := make(chan struct{})
	var agent1 *scriptedACPAgent
	agent1 = &scriptedACPAgent{
		version: "1.5.32",
		promptFn: func(ctx context.Context, n int, text string, req acp.PromptRequest) (acp.PromptResponse, error) {
			if n == 0 {
				_ = agent1.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.UpdateAgentMessageText("Before tool."),
				})
				_ = agent1.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.SessionUpdate{ToolCall: &acp.SessionUpdateToolCall{ToolCallId: "tc-1", Title: "Bash"}},
				})
				_ = agent1.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.UpdateAgentMessageText("After tool."),
				})
				<-steeredGate
				return acp.PromptResponse{StopReason: acp.StopReasonEndTurn}, nil
			}
			close(steeredGate)
			_ = agent1.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("Joined:" + text),
			})
			return acp.PromptResponse{StopReason: acp.StopReasonEndTurn}, nil
		},
	}

	runner1 := newScriptedRunner(agent1)
	joining := make(chan string, 2)
	sentJoin := false
	res, err := runner1.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:   t.TempDir(),
		Prompt:    "start",
		SessionID: "corrupt",
		Joining:   joining,
		OnProgress: func(p engine.Progress) {
			if strings.Contains(p.TextDelta, "After tool.") && !sentJoin {
				sentJoin = true
				joining <- "steer-now"
			}
		},
	})
	if err != nil {
		t.Fatalf("steered RunTurn err: %v", err)
	}
	if res.Text != "Before tool.\n\nAfter tool.\n\nJoined:steer-now" || res.SessionID != "agy-scripted" {
		t.Fatalf("steered RunTurn = %+v", res)
	}

	// 2. Legacy ACP (< 1.5.31) drains buffered Joining messages sequentially before closing conn.
	var agentLegacy *scriptedACPAgent
	agentLegacy = &scriptedACPAgent{
		version: "1.5.30",
		promptFn: func(ctx context.Context, _ int, text string, req acp.PromptRequest) (acp.PromptResponse, error) {
			_ = agentLegacy.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("Reply:" + text),
			})
			return acp.PromptResponse{StopReason: acp.StopReasonEndTurn}, nil
		},
	}
	legacyJoining := make(chan string, 2)
	legacyJoining <- "queued-1"
	legacyJoining <- "queued-2"
	resLegacy, err := newScriptedRunner(agentLegacy).RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: t.TempDir(),
		Prompt:  "initial",
		Joining: legacyJoining,
	})
	if err != nil || resLegacy.Text != "Reply:initial\n\nReply:queued-1\n\nReply:queued-2" {
		t.Fatalf("legacy Joining drain = (%+v, %v)", resLegacy, err)
	}

	// 3. Model failure "⚠ ..." without Usage and StopReasonMaxTokens return errors instead of false success.
	var warnAgent *scriptedACPAgent
	warnAgent = &scriptedACPAgent{
		promptFn: func(ctx context.Context, _ int, text string, req acp.PromptRequest) (acp.PromptResponse, error) {
			if text == "max-tokens" {
				return acp.PromptResponse{StopReason: acp.StopReasonMaxTokens}, nil
			}
			_ = warnAgent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("⚠ Model quota exhausted"),
			})
			return acp.PromptResponse{StopReason: acp.StopReasonEndTurn, Usage: nil}, nil
		},
	}
	warnRunner := newScriptedRunner(warnAgent)
	if _, err := warnRunner.RunTurn(t.Context(), engine.TurnRequest{WorkDir: t.TempDir(), Prompt: "quota"}); err == nil ||
		!strings.Contains(err.Error(), "⚠ Model quota exhausted") {
		t.Fatalf("expected ⚠ model failure error, got %v", err)
	}
	if _, err := warnRunner.RunTurn(t.Context(), engine.TurnRequest{WorkDir: t.TempDir(), Prompt: "max-tokens"}); err == nil ||
		!strings.Contains(err.Error(), "max tokens") {
		t.Fatalf("expected max tokens error, got %v", err)
	}

	// 4. Multi-chunk "⚠" + " Quota exceeded" is caught, and Prompt 0 RPC failure is not masked by live steering.
	var splitWarnAgent *scriptedACPAgent
	splitWarnAgent = &scriptedACPAgent{
		promptFn: func(ctx context.Context, _ int, _ string, req acp.PromptRequest) (acp.PromptResponse, error) {
			_ = splitWarnAgent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("⚠"),
			})
			_ = splitWarnAgent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText(" Quota exceeded"),
			})
			return acp.PromptResponse{StopReason: acp.StopReasonEndTurn, Usage: nil}, nil
		},
	}
	if _, err := newScriptedRunner(splitWarnAgent).RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: t.TempDir(),
		Prompt:  "split-quota",
	}); err == nil || !strings.Contains(err.Error(), "⚠ Quota exceeded") {
		t.Fatalf("expected split-chunk ⚠ Quota exceeded error, got %v", err)
	}
}

func TestAntigravitySubprocessFlagsEnvAndStderrCapture(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	workDir := filepath.Join(dir, "wt")
	if err := os.MkdirAll(workDir, 0o750); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	envDump := filepath.Join(dir, "agy-env.txt")
	script := filepath.Join(dir, "fake-agy.sh")
	body := "#!/usr/bin/env bash\n" +
		"printf 'ARGS=%s\\nHOME=%s\\nNOUPD=%s\\nGIT=%s\\nGH=%s\\nSSH=%s\\n' \"$*\" \"$HOME\" \"$AGY_CLI_DISABLE_AUTO_UPDATE\" \"$GIT_TERMINAL_PROMPT\" \"$GH_PROMPT_DISABLED\" \"$GIT_SSH_COMMAND\" > " + envDump + "\n" +
		"echo 'fatal: agy token expired on host' >&2\n" +
		"exit 1\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	runner := antigravity.New(antigravity.Config{
		Binary: script,
		Env:    []string{"PATH=/usr/local/bin:/usr/bin:/bin", "HOME=" + os.TempDir(), "AGY_CLI_DISABLE_AUTO_UPDATE=0"},
	})
	_, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: workDir,
		Prompt:  "hello",
	})
	if err == nil || !strings.Contains(err.Error(), "fatal: agy token expired on host") {
		t.Fatalf("RunTurn err = %v, want stderr included", err)
	}
	raw, readErr := os.ReadFile(envDump)
	if readErr != nil {
		t.Fatalf("ReadFile(envDump): %v", readErr)
	}
	homePath := filepath.Join(workDir, "home")
	got := string(raw)
	for _, want := range []string{
		"ARGS=acp --cli_dir_name=engine",
		"HOME=" + homePath,
		"NOUPD=1",
		"GIT=0",
		"GH=1",
		"SSH=ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ForwardAgent=no",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("agy subprocess env/args = %q, missing %q", got, want)
		}
	}

	settingsRaw, err := os.ReadFile(filepath.Join(homePath, ".gemini", "antigravity-cli", "engine", "settings.json"))
	if err != nil {
		t.Fatalf("ReadFile(settings.json): %v", err)
	}
	var parsedSettings map[string]string
	if err := json.Unmarshal(settingsRaw, &parsedSettings); err != nil ||
		parsedSettings["toolPermission"] != "strict" ||
		parsedSettings["artifactReviewPolicy"] != "always-proceed" {
		t.Fatalf("settings.json = %q (err=%v), want strict + always-proceed", string(settingsRaw), err)
	}
	if _, statErr := os.Stat(filepath.Join(homePath, ".gemini", "config", "skills")); !os.IsNotExist(statErr) {
		t.Fatalf("adapter must not generate synthetic skills in HOME, got statErr=%v", statErr)
	}
}

func emitTurnUsage(ctx context.Context, conn *acp.AgentSideConnection, sid acp.SessionId, used, in, out, cache int64) error {
	u := acp.Usage{
		InputTokens:      in,
		OutputTokens:     out,
		CachedReadTokens: &cache,
	}
	meta, err := acp.NewMeta(map[string]any{
		"antigravity": map[string]any{
			"turnUsage": u,
		},
	})
	if err != nil {
		return err
	}
	return conn.SessionUpdate(ctx, acp.SessionNotification{
		SessionId: sid,
		Update: acp.SessionUpdate{
			UsageUpdate: &acp.SessionUsageUpdate{
				Used: used,
				Size: 1048576,
				Meta: meta,
			},
		},
	})
}

func TestAntigravityTurnUsageIgnoresContextFillAndSumsSteeredPrompts(t *testing.T) {
	t.Parallel()

	steeredGate := make(chan struct{})
	var agent *scriptedACPAgent
	agent = &scriptedACPAgent{
		version: "1.5.32",
		promptFn: func(ctx context.Context, n int, text string, req acp.PromptRequest) (acp.PromptResponse, error) {
			if n == 0 {
				// Step 1 on Prompt 0: context window fill Used=50077, but uncached InputTokens=2400.
				if err := emitTurnUsage(ctx, agent.conn, req.SessionId, 50077, 2400, 180, 47500); err != nil {
					return acp.PromptResponse{}, err
				}
				// Child subagent session emits its own turnUsage (plus inflated Used=31000).
				if err := emitTurnUsage(ctx, agent.conn, "agy-child-1", 31000, 900, 120, 30000); err != nil {
					return acp.PromptResponse{}, err
				}
				// Step 2 on Prompt 0: cumulative for Prompt 0 grows to (4600, 350, 95000) while Used=51200.
				if err := emitTurnUsage(ctx, agent.conn, req.SessionId, 51200, 4600, 350, 95000); err != nil {
					return acp.PromptResponse{}, err
				}
				_ = agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.UpdateAgentMessageText("First segment."),
				})
				<-steeredGate
				c0 := int64(95000)
				return acp.PromptResponse{
					StopReason: acp.StopReasonEndTurn,
					Usage: &acp.Usage{
						InputTokens:      4600,
						OutputTokens:     350,
						CachedReadTokens: &c0,
					},
				}, nil
			}
			close(steeredGate)
			// Prompt 1 resets agy acp turnUsage to 0 and runs a larger step (5000 > 4600, 400 > 350)
			// with inflated Used=445000 so naive max or Used assignment would both be wrong.
			if err := emitTurnUsage(ctx, agent.conn, req.SessionId, 445000, 5000, 400, 120000); err != nil {
				return acp.PromptResponse{}, err
			}
			_ = agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("Second:" + text),
			})
			c1 := int64(120000)
			return acp.PromptResponse{
				StopReason: acp.StopReasonEndTurn,
				Usage: &acp.Usage{
					InputTokens:      5000,
					OutputTokens:     400,
					CachedReadTokens: &c1,
				},
			}, nil
		},
	}

	joining := make(chan string, 1)
	var midUsages []engine.Usage
	var mu sync.Mutex
	sentJoin := false

	res, err := newScriptedRunner(agent).RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: t.TempDir(),
		Prompt:  "start",
		Joining: joining,
		OnProgress: func(p engine.Progress) {
			if p.Usage != nil {
				mu.Lock()
				midUsages = append(midUsages, *p.Usage)
				mu.Unlock()
			}
			if strings.Contains(p.TextDelta, "First segment.") && !sentJoin {
				sentJoin = true
				joining <- "amend"
			}
		},
	})
	if err != nil {
		t.Fatalf("RunTurn err: %v", err)
	}
	// Expected total = Prompt 0 (4600, 350, 95000) + Prompt 1 (5000, 400, 120000) + child (900, 120, 30000)
	// = (10500, 870, 245000) — never polluted by Used=445000!
	want := engine.Usage{
		InputTokens:     10500,
		OutputTokens:    870,
		CacheReadTokens: 245000,
	}
	if res.Usage != want {
		t.Fatalf("res.Usage = %+v, want %+v", res.Usage, want)
	}
	mu.Lock()
	defer mu.Unlock()
	sawMidOutput := false
	for _, u := range midUsages {
		if u.InputTokens >= 50000 {
			t.Fatalf("mid-turn Usage.InputTokens polluted by context-window Used: %+v", u)
		}
		if u.OutputTokens > 0 && u.CacheReadTokens > 0 {
			sawMidOutput = true
		}
	}
	if !sawMidOutput {
		t.Fatalf("expected live mid-turn OutputTokens and CacheReadTokens in OnProgress, got %+v", midUsages)
	}
}

func TestAntigravityPureACPChildToolStreamAndDeduplication(t *testing.T) {
	t.Parallel()

	const (
		flashSubUUID = "44a77963-95c6-4c4c-84b2-0e8ebfa2350a"
		proSubUUID   = "7b2e19a4-31d0-4f88-9c12-55aa88bbccdd"
	)

	var agent *scriptedACPAgent
	agent = &scriptedACPAgent{
		version: "1.6.6",
		promptFn: func(ctx context.Context, _ int, _ string, req acp.PromptRequest) (acp.PromptResponse, error) {
			readName := "read_file"
			// 1. Parallel lead tool calls A and B with interleaved pending/in_progress/completed updates + B failure.
			for _, tc := range []acp.SessionUpdateToolCall{
				{ToolCallId: "tc-a", Name: &readName, Title: "Read A", Status: acp.ToolCallStatusInProgress},
				{ToolCallId: "tc-b", Name: &readName, Title: "Read B", Status: acp.ToolCallStatusInProgress},
			} {
				cp := tc
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.SessionUpdate{ToolCall: &cp},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
			}
			for _, upd := range []acp.SessionToolCallUpdate{
				{ToolCallId: "tc-a", Title: acp.PatchSet("Read A"), Status: acp.PatchSet(acp.ToolCallStatusPending)},
				{ToolCallId: "tc-b", Title: acp.PatchSet("Read B"), Status: acp.PatchSet(acp.ToolCallStatusInProgress)},
				{ToolCallId: "tc-a", Title: acp.PatchSet("Read A"), Status: acp.PatchSet(acp.ToolCallStatusCompleted)},
				{ToolCallId: "tc-b", Title: acp.PatchSet("Read B"), Status: acp.PatchSet(acp.ToolCallStatusFailed)},
			} {
				cp := upd
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.SessionUpdate{ToolCallUpdate: &cp},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
			}

			// 2. Lead spawns two native invoke_subagent helpers ("Quick Checker (flash)" and "Diff Verifier (pro)").
			invokeName := "invoke_subagent"
			for _, spawn := range []acp.SessionUpdateToolCall{
				{
					ToolCallId: "call_lead_invoke_flash",
					Name:       &invokeName,
					Title:      "Run invoke_subagent",
					RawInput:   []byte(`{"Role":"Quick Checker","TypeName":"research","Model":"flash"}`),
					Status:     acp.ToolCallStatusInProgress,
				},
				{
					ToolCallId: "call_lead_invoke_pro",
					Name:       &invokeName,
					Title:      "Run invoke_subagent",
					RawInput:   []byte(`{"Role":"Diff Verifier","TypeName":"self","Model":"pro"}`),
					Status:     acp.ToolCallStatusInProgress,
				},
			} {
				cp := spawn
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.SessionUpdate{ToolCall: &cp},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
			}

			// 3. Lead begins writing text; mid-sentence child RequestPermission + <child_uuid>:<call_id> tool calls
			// arrive over ACP stdout on req.SessionId (exact agy 1.6.6 wire behavior under toolPermission:"strict").
			// Child tool calls MUST stream live under their bound labels AND MUST NOT insert \n\n breaks into lead text!
			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("All checks "),
			}); err != nil {
				return acp.PromptResponse{}, err
			}

			runCmd := "run_command"
			for _, childCall := range []struct {
				id    string
				tool  *string
				title string
			}{
				{id: flashSubUUID + ":call_c1", tool: &readName, title: "Read go.mod"},
				{id: proSubUUID + ":call_c2", tool: &runCmd, title: "go test -race ./..."},
			} {
				perm, err := agent.conn.RequestPermission(ctx, acp.RequestPermissionRequest{
					SessionId: req.SessionId,
					ToolCall:  acp.ToolCallUpdate{ToolCallId: acp.ToolCallId(childCall.id)},
					Options: []acp.PermissionOption{
						{OptionId: "allow_once", Name: "Allow", Kind: acp.PermissionOptionKindAllowOnce},
					},
				})
				if err != nil || perm.Outcome.Selected == nil || perm.Outcome.Selected.OptionId != "allow_once" {
					return acp.PromptResponse{}, acp.NewInternalError("child permission not approved")
				}
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update: acp.SessionUpdate{
						ToolCall: &acp.SessionUpdateToolCall{
							ToolCallId: acp.ToolCallId(childCall.id),
							Name:       childCall.tool,
							Title:      childCall.title,
							Status:     acp.ToolCallStatusInProgress,
						},
					},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update: acp.SessionUpdate{
						ToolCallUpdate: &acp.SessionToolCallUpdate{
							ToolCallId: acp.ToolCallId(childCall.id),
							Title:      acp.PatchSet(childCall.title),
							Status:     acp.PatchSet(acp.ToolCallStatusCompleted),
						},
					},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
			}

			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("passed."),
			}); err != nil {
				return acp.PromptResponse{}, err
			}

			leadCache := int64(40000)
			return acp.PromptResponse{
				StopReason: acp.StopReasonEndTurn,
				Usage: &acp.Usage{
					InputTokens:      3000,
					OutputTokens:     300,
					CachedReadTokens: &leadCache,
				},
			}, nil
		},
	}

	var mu sync.Mutex
	var events []engine.Progress
	res, err := newScriptedRunner(agent).RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: t.TempDir(),
		Prompt:  "verify pure acp child streaming",
		OnProgress: func(p engine.Progress) {
			mu.Lock()
			events = append(events, p)
			mu.Unlock()
		},
	})
	if err != nil {
		t.Fatalf("RunTurn err: %v", err)
	}
	if res.Text != "All checks passed." {
		t.Fatalf("res.Text = %q, want %q (no child tool \\n\\n break)", res.Text, "All checks passed.")
	}

	mu.Lock()
	defer mu.Unlock()
	readACount, readBCount, readBFailed := 0, 0, 0
	sawFlashChild, sawProChild := false, false
	for _, ev := range events {
		switch {
		case ev.Status == "tool: Read A":
			readACount++
		case ev.Status == "tool: Read B":
			readBCount++
		case ev.Status == "tool: Read B (failed)" && ev.IsError:
			readBFailed++
		case ev.Status == "subagent [Quick Checker (flash)]: tool: Read go.mod":
			sawFlashChild = true
		case ev.Status == "subagent [Diff Verifier (pro)]: tool: go test -race ./...":
			sawProChild = true
		}
	}
	if readACount != 1 || readBCount != 1 || readBFailed != 1 {
		t.Fatalf("parallel tool dedup counts = (ReadA=%d, ReadB=%d, ReadBFailed=%d), want (1, 1, 1); events=%+v",
			readACount, readBCount, readBFailed, events)
	}
	if !sawFlashChild || !sawProChild {
		t.Fatalf("missing pure ACP child events (flashChild=%t proChild=%t); events=%+v",
			sawFlashChild, sawProChild, events)
	}
}

func TestAntigravitySwarmAndWorkflowChildSessionLabeling(t *testing.T) {
	t.Parallel()

	const (
		shard1UUID   = "11111111-2222-3333-4444-555555555555"
		shard2UUID   = "22222222-3333-4444-5555-666666666666"
		workflowUUID = "33333333-4444-5555-6666-777777777777"
		coreUUID     = "be33d28f-e17e-40d0-89fc-b5684da8d81f"
		monitorUUID  = "52b9581c-e06f-472e-9c87-32e620c493eb"
	)

	var agent *scriptedACPAgent
	agent = &scriptedACPAgent{
		version: "1.6.6",
		promptFn: func(ctx context.Context, _ int, _ string, req acp.PromptRequest) (acp.PromptResponse, error) {
			swarmName := "swarm"
			wfName := "run_workflow"
			editName := "edit_file"
			runCmd := "run_command"

			// Non-spawning swarm(action:"status") MUST NOT push a pending subagent label!
			// Parallel swarm(action:"add") calls complete with conversation_id in rawOutput, and child tool calls arrive out-of-order (monitor before core-auditor).
			for _, tc := range []acp.SessionUpdateToolCall{
				{
					ToolCallId: "tc-swarm-status",
					Name:       &swarmName,
					Title:      "Swarm status",
					RawInput:   []byte(`{"action":"status"}`),
					Status:     acp.ToolCallStatusInProgress,
				},
				{
					ToolCallId: "tc-swarm-core",
					Name:       &swarmName,
					Title:      "Add core-auditor",
					RawInput:   []byte(`{"action":"add","name":"core-auditor"}`),
					Status:     acp.ToolCallStatusInProgress,
				},
				{
					ToolCallId: "tc-swarm-monitor",
					Name:       &swarmName,
					Title:      "Add monitor",
					RawInput:   []byte(`{"action":"add","name":"monitor"}`),
					Status:     acp.ToolCallStatusInProgress,
				},
				{
					ToolCallId: "tc-swarm-add",
					Name:       &swarmName,
					Title:      "Add sharded workers",
					RawInput:   []byte(`{"action":"add","name":"impl","model":"gemini-4-neon","tasks":["pkg-a","pkg-b"]}`),
					Status:     acp.ToolCallStatusInProgress,
				},
				{
					ToolCallId: "tc-workflow",
					Name:       &wfName,
					Title:      "Run workflow",
					RawInput:   []byte(`{"Description":"Parallel module audit","ScriptPath":"/tmp/audit.py"}`),
					Status:     acp.ToolCallStatusInProgress,
				},
			} {
				cp := tc
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.SessionUpdate{ToolCall: &cp},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
			}

			for _, outUpd := range []acp.SessionToolCallUpdate{
				{
					ToolCallId: "tc-swarm-core",
					Status:     acp.PatchSet(acp.ToolCallStatusCompleted),
					RawOutput:  acp.PatchSet(json.RawMessage(`"{\"status\":\"added\",\"name\":\"core-auditor\",\"conversation_id\":\"` + coreUUID + `\"}"`)),
				},
				{
					ToolCallId: "tc-swarm-monitor",
					Status:     acp.PatchSet(acp.ToolCallStatusCompleted),
					RawOutput:  acp.PatchSet(json.RawMessage(`"{\"status\":\"added\",\"name\":\"monitor\",\"conversation_id\":\"` + monitorUUID + `\"}"`)),
				},
			} {
				cp := outUpd
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update:    acp.SessionUpdate{ToolCallUpdate: &cp},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
			}

			// Out-of-order child notifications: monitor emits BEFORE core-auditor!
			for _, child := range []struct {
				id    string
				tool  *string
				title string
			}{
				{id: monitorUUID + ":m1", tool: &runCmd, title: "Read board"},
				{id: coreUUID + ":a1", tool: &runCmd, title: "Audit skills.go"},
				{id: shard1UUID + ":c1", tool: &editName, title: "Edit pkg-a"},
				{id: shard2UUID + ":c2", tool: &editName, title: "Edit pkg-b"},
				{id: workflowUUID + ":c3", tool: &runCmd, title: "Audit modules"},
			} {
				if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
					SessionId: req.SessionId,
					Update: acp.SessionUpdate{
						ToolCall: &acp.SessionUpdateToolCall{
							ToolCallId: acp.ToolCallId(child.id),
							Name:       child.tool,
							Title:      child.title,
							Status:     acp.ToolCallStatusInProgress,
						},
					},
				}); err != nil {
					return acp.PromptResponse{}, err
				}
			}
			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("Swarm and workflow finished."),
			}); err != nil {
				return acp.PromptResponse{}, err
			}
			return acp.PromptResponse{StopReason: acp.StopReasonEndTurn}, nil
		},
	}

	var events []engine.Progress
	res, err := newScriptedRunner(agent).RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: t.TempDir(),
		Prompt:  "/swarm implement both packages",
		OnProgress: func(p engine.Progress) {
			if p.Status != "" {
				events = append(events, p)
			}
		},
	})
	if err != nil || res.Text != "Swarm and workflow finished." {
		t.Fatalf("RunTurn = (%+v, %v)", res, err)
	}

	wantStatuses := map[string]bool{
		"tool: Swarm status":                                    false,
		"tool: Add core-auditor [core-auditor]":                 false,
		"tool: Add monitor [monitor]":                           false,
		"tool: Add sharded workers [impl x2 (gemini-4-neon)]":   false,
		"tool: Run workflow [Parallel module audit]":            false,
		"subagent [monitor]: tool: Read board":                  false,
		"subagent [core-auditor]: tool: Audit skills.go":        false,
		"subagent [impl-1 (gemini-4-neon)]: tool: Edit pkg-a":   false,
		"subagent [impl-2 (gemini-4-neon)]: tool: Edit pkg-b":   false,
		"subagent [Parallel module audit]: tool: Audit modules": false,
	}
	for _, ev := range events {
		if _, ok := wantStatuses[ev.Status]; ok {
			wantStatuses[ev.Status] = true
		}
	}
	for st, seen := range wantStatuses {
		if !seen {
			t.Fatalf("missing expected progress status %q; got events=%+v", st, events)
		}
	}
}

func TestAntigravityThoughtCacheWriteContextWindowWorkersPhasesAndErrorUsage(t *testing.T) {
	t.Parallel()

	const childUUID = "99999999-8888-7777-6666-555555555555"

	var agent *scriptedACPAgent
	agent = &scriptedACPAgent{
		version: "1.6.6",
		promptFn: func(ctx context.Context, _ int, text string, req acp.PromptRequest) (acp.PromptResponse, error) {
			// Bare UsageUpdate (as emitted in agy acp tool.jsonl line 16 BEFORE turnUsage) MUST populate ContextUsed/ContextSize
			// without polluting Usage.InputTokens!
			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update: acp.SessionUpdate{
					UsageUpdate: &acp.SessionUsageUpdate{
						Used: 49182,
						Size: 1048576,
					},
				},
			}); err != nil {
				return acp.PromptResponse{}, err
			}

			invokeName := "invoke_subagent"
			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update: acp.SessionUpdate{
					ToolCall: &acp.SessionUpdateToolCall{
						ToolCallId: "tc-invoke-w1",
						Name:       &invokeName,
						Title:      "Spawn verifier",
						RawInput:   []byte(`{"Role":"Security Verifier","TypeName":"research","Model":"pro"}`),
						Status:     acp.ToolCallStatusInProgress,
					},
				},
			}); err != nil {
				return acp.PromptResponse{}, err
			}

			// Child UsageUpdate arrives BEFORE any child ToolCall -> must lazily bind to Security Verifier (pro)!
			cRead, cWrite, cThought := int64(20000), int64(1500), int64(90)
			childMeta, _ := acp.NewMeta(map[string]any{
				"antigravity": map[string]any{
					"turnUsage": acp.Usage{
						InputTokens:       800,
						OutputTokens:      210,
						CachedReadTokens:  &cRead,
						CachedWriteTokens: &cWrite,
						ThoughtTokens:     &cThought,
					},
				},
			})
			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: childUUID,
				Update: acp.SessionUpdate{
					UsageUpdate: &acp.SessionUsageUpdate{
						Used: 25000,
						Size: 1048576,
						Meta: childMeta,
					},
				},
			}); err != nil {
				return acp.PromptResponse{}, err
			}

			readName := "read_file"
			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update: acp.SessionUpdate{
					ToolCall: &acp.SessionUpdateToolCall{
						ToolCallId: acp.ToolCallId(childUUID + ":c1"),
						Name:       &readName,
						Title:      "Read worktree.go",
						Status:     acp.ToolCallStatusFailed,
					},
				},
			}); err != nil {
				return acp.PromptResponse{}, err
			}

			// Lead UsageUpdate with full 5-field turnUsage.
			lRead, lWrite, lThought := int64(94284), int64(3200), int64(62)
			leadMeta, _ := acp.NewMeta(map[string]any{
				"antigravity": map[string]any{
					"turnUsage": acp.Usage{
						InputTokens:       4665,
						OutputTokens:      191,
						CachedReadTokens:  &lRead,
						CachedWriteTokens: &lWrite,
						ThoughtTokens:     &lThought,
					},
				},
			})
			if err := agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update: acp.SessionUpdate{
					UsageUpdate: &acp.SessionUsageUpdate{
						Used: 52100,
						Size: 1048576,
						Meta: leadMeta,
					},
				},
			}); err != nil {
				return acp.PromptResponse{}, err
			}

			if text == "fail-after-tokens" {
				return acp.PromptResponse{StopReason: acp.StopReasonMaxTokens}, nil
			}
			_ = agent.conn.SessionUpdate(ctx, acp.SessionNotification{
				SessionId: req.SessionId,
				Update:    acp.UpdateAgentMessageText("Audit done."),
			})
			return acp.PromptResponse{StopReason: acp.StopReasonEndTurn}, nil
		},
	}

	var firstBareProgress *engine.Progress
	res, err := newScriptedRunner(agent).RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: t.TempDir(),
		Prompt:  "check-5-fields",
		OnProgress: func(p engine.Progress) {
			if firstBareProgress == nil && p.ContextUsed == 49182 {
				cp := p
				firstBareProgress = &cp
			}
		},
	})
	if err != nil {
		t.Fatalf("RunTurn err: %v", err)
	}
	if firstBareProgress == nil || (firstBareProgress.Usage != nil && firstBareProgress.Usage.InputTokens != 0) {
		t.Fatalf("bare UsageUpdate polluted Usage.InputTokens: %+v", firstBareProgress)
	}
	if res.ContextUsed != 52100 || res.ContextSize != 1048576 {
		t.Fatalf("ContextUsed/ContextSize = (%d, %d), want (52100, 1048576)", res.ContextUsed, res.ContextSize)
	}
	wantTotal := engine.Usage{
		InputTokens:      4665 + 800,
		OutputTokens:     191 + 210,
		CacheReadTokens:  94284 + 20000,
		CacheWriteTokens: 3200 + 1500,
		ThoughtTokens:    62 + 90,
	}
	if res.Usage != wantTotal {
		t.Fatalf("res.Usage = %+v, want %+v", res.Usage, wantTotal)
	}
	if res.LeadUsage.InputTokens != 4665 || res.LeadUsage.ThoughtTokens != 62 || res.LeadUsage.CacheWriteTokens != 3200 {
		t.Fatalf("res.LeadUsage = %+v, want lead-only tokens", res.LeadUsage)
	}
	if len(res.Workers) != 1 || res.Workers[0].Label != "Security Verifier (pro)" ||
		res.Workers[0].Usage.InputTokens != 800 || res.Workers[0].Usage.ThoughtTokens != 90 {
		t.Fatalf("res.Workers = %+v, want Security Verifier (pro) with tokens", res.Workers)
	}

	// Partial TurnResult on error preserves accumulated Usage!
	partialRes, err := newScriptedRunner(agent).RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: t.TempDir(),
		Prompt:  "fail-after-tokens",
	})
	if err == nil || partialRes.Usage != wantTotal {
		t.Fatalf("partial TurnResult on error = (%+v, %v), want error with preserved Usage %+v", partialRes, err, wantTotal)
	}
}
