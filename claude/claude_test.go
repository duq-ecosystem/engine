package claude_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/duq-ecosystem/engine"
	"github.com/duq-ecosystem/engine/claude"
)

func TestClaudeRunnerFreshResumeLostSessionStreamJSONAndJoining(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	workDir := filepath.Join(dir, "worktree")
	homeDir := filepath.Join(dir, "persistent-home")
	cfgDir := filepath.Join(homeDir, ".claude")
	if err := os.MkdirAll(workDir, 0o750); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	logFile := filepath.Join(dir, "invocations.log")
	mcpDump := filepath.Join(dir, "mcp-captured.json")
	script := filepath.Join(dir, "fake-claude.py")

	scriptBody := `#!/usr/bin/env python3
import json, os, shutil, sys

args = sys.argv[1:]
for forbidden in ("--tools", "--append-system-prompt", "--system-prompt"):
    if forbidden in args:
        sys.stderr.write(f"forbidden {forbidden} flag passed\n")
        sys.exit(2)
if os.environ.get("CLAUDE_CODE_DISABLE_AUTO_MEMORY"):
    sys.stderr.write("forbidden CLAUDE_CODE_DISABLE_AUTO_MEMORY set\n")
    sys.exit(3)

for req_pair in (("--input-format", "stream-json"), ("--output-format", "stream-json")):
    if req_pair[0] not in args or args[args.index(req_pair[0]) + 1] != req_pair[1]:
        sys.stderr.write(f"missing {req_pair}\n")
        sys.exit(4)
for flag in ("--verbose", "--include-partial-messages", "--replay-user-messages", "--dangerously-skip-permissions"):
    if flag not in args:
        sys.stderr.write(f"missing {flag}\n")
        sys.exit(5)

resume_id = ""
model_arg = ""
effort_arg = ""
if "--model" in args:
    model_arg = args[args.index("--model") + 1]
if "--effort" in args:
    effort_arg = args[args.index("--effort") + 1]
if "--mcp-config" in args:
    shutil.copyfile(args[args.index("--mcp-config") + 1], ` + `"` + mcpDump + `"` + `)
if "--resume" in args:
    resume_id = args[args.index("--resume") + 1]

if resume_id == "lost-session":
    sys.stdout.write(json.dumps({
        "type": "result",
        "is_error": True,
        "startup_failure_reason": "resume_target_not_found",
        "errors": ["No conversation found"]
    }) + "\n")
    sys.stdout.flush()
    sys.exit(0)

if resume_id == "corrupt-after-sigkill":
    sys.stderr.write("SyntaxError: Unexpected end of JSON input in session transcript\n")
    sys.exit(1)

first_raw = sys.stdin.readline()
first_obj = json.loads(first_raw)
prompt = first_obj["message"]["content"][0]["text"]

with open(` + `"` + logFile + `"` + `, "a", encoding="utf-8") as lf:
    lf.write(
        f"PWD={os.getcwd()} HOME={os.environ.get('HOME','')} CFG={os.environ.get('CLAUDE_CONFIG_DIR','')} "
        f"MODEL={model_arg} EFFORT={effort_arg} FABLE={os.environ.get('ANTHROPIC_DEFAULT_FABLE_MODEL','')} "
        f"OPUS={os.environ.get('ANTHROPIC_DEFAULT_OPUS_MODEL','')} "
        f"SONNET={os.environ.get('ANTHROPIC_DEFAULT_SONNET_MODEL','')} HAIKU={os.environ.get('ANTHROPIC_DEFAULT_HAIKU_MODEL','')} "
        f"TOKEN={os.environ.get('CLAUDE_CODE_OAUTH_TOKEN','')} TEAMS={os.environ.get('CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS','')} "
        f"DIS_WF={os.environ.get('CLAUDE_CODE_DISABLE_WORKFLOWS','')} GIT_PROMPT={os.environ.get('GIT_TERMINAL_PROMPT','')} "
        f"GH_PROMPT={os.environ.get('GH_PROMPT_DISABLED','')} SSH={os.environ.get('GIT_SSH_COMMAND','')} PROMPT={prompt}\n"
    )

sid = resume_id if resume_id else "claude-s1"
prefix = "resumed:" if resume_id else "fresh:"

sys.stdout.write(json.dumps({
    "type": "user",
    "isReplay": True,
    "session_id": sid,
    "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}
}) + "\n")
sys.stdout.flush()

if "join-test" in prompt:
    sys.stdout.write(json.dumps({
        "type": "stream_event",
        "session_id": sid,
        "event": {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "Bash"}}
    }) + "\n")
    sys.stdout.write(json.dumps({
        "type": "stream_event",
        "session_id": sid,
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": prefix + prompt}}
    }) + "\n")
    sys.stdout.flush()

    second_raw = sys.stdin.readline()
    second_obj = json.loads(second_raw)
    joined_txt = second_obj["message"]["content"][0]["text"]
    sys.stdout.write(json.dumps({
        "type": "user",
        "isReplay": True,
        "session_id": sid,
        "message": {"role": "user", "content": [{"type": "text", "text": joined_txt}]}
    }) + "\n")
    sys.stdout.write(json.dumps({
        "type": "stream_event",
        "session_id": sid,
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "+" + joined_txt}}
    }) + "\n")
    final_txt = prefix + prompt + "+" + joined_txt
    sys.stdout.write(json.dumps({
        "type": "result",
        "is_error": False,
        "result": final_txt,
        "session_id": sid
    }) + "\n")
    sys.stdout.flush()
    sys.exit(0)

sys.stdout.write(json.dumps({
    "type": "stream_event",
    "session_id": sid,
    "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": prefix + prompt}}
}) + "\n")
sys.stdout.write(json.dumps({
    "type": "result",
    "is_error": False,
    "result": prefix + prompt,
    "session_id": sid
}) + "\n")
sys.stdout.flush()
`
	if err := os.WriteFile(script, []byte(scriptBody), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	runner := claude.New(claude.Config{
		Binary:       script,
		Token:        "oauth-token-1",
		HomeDir:      homeDir,
		ConfigDir:    cfgDir,
		StrongModel:  "claude-fable-5-2",
		DefaultModel: "claude-opus-5-6",
		CheapModel:   "claude-sonnet-5-6",
		Env:          []string{"PATH=/usr/local/bin:/usr/bin:/bin", "CLAUDE_CODE_DISABLE_WORKFLOWS=1"},
	})

	joining := make(chan string, 1)
	var mu sync.Mutex
	var statuses []string
	var deltas []string
	sentJoin := false

	hubServers := []engine.MCPServer{{
		Name:        "board-hub",
		URL:         "https://hub.example/mcp",
		BearerToken: "hub-key-swarm",
		Eager:       true,
	}}

	res1, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:    workDir,
		Prompt:     "join-test",
		Model:      "claude-fable-5-2",
		Swarm:      true,
		MCPServers: hubServers,
		Joining:    joining,
		OnProgress: func(p engine.Progress) {
			mu.Lock()
			defer mu.Unlock()
			if p.Status != "" {
				statuses = append(statuses, p.Status)
			}
			if p.TextDelta != "" {
				deltas = append(deltas, p.TextDelta)
				if !sentJoin {
					sentJoin = true
					joining <- "follow-up"
				}
			}
		},
	})
	if err != nil {
		t.Fatalf("RunTurn 1: %v", err)
	}
	if res1.Text != "fresh:join-test+follow-up" || res1.SessionID != "claude-s1" {
		t.Fatalf("RunTurn 1 = %+v", res1)
	}
	mu.Lock()
	gotText := strings.Join(deltas, "")
	gotStatuses := append([]string(nil), statuses...)
	mu.Unlock()
	if gotText != "fresh:join-test+follow-up" || len(gotStatuses) == 0 || !strings.Contains(gotStatuses[0], "Bash") {
		t.Fatalf("live progress deltas=%q statuses=%v", gotText, gotStatuses)
	}

	rawMCP, err := os.ReadFile(mcpDump)
	if err != nil {
		t.Fatalf("ReadFile(mcpDump): %v", err)
	}
	var mcpCfg struct {
		MCPServers map[string]struct {
			Type    string            `json:"type"`
			URL     string            `json:"url"`
			Headers map[string]string `json:"headers"`
		} `json:"mcpServers"`
	}
	if err := json.Unmarshal(rawMCP, &mcpCfg); err != nil {
		t.Fatalf("Unmarshal mcp.json: %v", err)
	}
	hubSrv := mcpCfg.MCPServers["board-hub"]
	if hubSrv.Type != "http" || hubSrv.URL != "https://hub.example/mcp" || hubSrv.Headers["Authorization"] != "Bearer hub-key-swarm" {
		t.Fatalf("unexpected mcp.json board-hub entry: %+v", hubSrv)
	}

	res2, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:    workDir,
		Prompt:     "review PR",
		Model:      "claude-opus-5-6",
		Effort:     "max",
		SessionID:  res1.SessionID,
		MCPServers: hubServers,
	})
	if err != nil {
		t.Fatalf("RunTurn 2: %v", err)
	}
	if res2.Text != "resumed:review PR" || res2.SessionID != "claude-s1" {
		t.Fatalf("RunTurn 2 = %+v", res2)
	}

	retryJoin := make(chan string, 1)
	sentRetryJoin := false
	res3, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:    workDir,
		Prompt:     "join-test-recover",
		SessionID:  "lost-session",
		MCPServers: hubServers,
		Joining:    retryJoin,
		OnProgress: func(p engine.Progress) {
			if p.TextDelta != "" && !sentRetryJoin {
				sentRetryJoin = true
				retryJoin <- "after-retry"
			}
		},
	})
	if err != nil {
		t.Fatalf("RunTurn 3: %v", err)
	}
	if res3.Text != "fresh:join-test-recover+after-retry" || res3.SessionID != "claude-s1" {
		t.Fatalf("RunTurn 3 = %+v", res3)
	}
	if res1.SessionStatus != "fresh" || res2.SessionStatus != "resumed" || res3.SessionStatus != "recreated" || res3.Retries != 1 {
		t.Fatalf("SessionStatus = (%q, %q, %q retries=%d), want (fresh, resumed, recreated retries=1)",
			res1.SessionStatus, res2.SessionStatus, res3.SessionStatus, res3.Retries)
	}

	rawLog, err := os.ReadFile(logFile)
	if err != nil {
		t.Fatalf("ReadFile(logFile): %v", err)
	}
	wantEnv := "PWD=" + workDir + " HOME=" + homeDir + " CFG=" + cfgDir +
		" MODEL=claude-fable-5-2 EFFORT= FABLE=claude-fable-5-2 OPUS=claude-opus-5-6 SONNET=claude-sonnet-5-6 HAIKU=claude-haiku-5-5" +
		" TOKEN=oauth-token-1 TEAMS=1 DIS_WF= GIT_PROMPT=0 GH_PROMPT=1 SSH=ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ForwardAgent=no"
	if !strings.Contains(string(rawLog), wantEnv) || !strings.Contains(string(rawLog), "MODEL=claude-opus-5-6 EFFORT=max") {
		t.Fatalf("invocations log missing persistent HOME/CFG/MODEL/EFFORT/TIERS/TOKEN/GIT:\ngot:\n%s\nwant substring:\n%s", rawLog, wantEnv)
	}
	for _, line := range strings.Split(string(rawLog), "\n") {
		if strings.Contains(line, "EFFORT=max") && !strings.Contains(line, " TEAMS= ") {
			t.Fatalf("a turn without Swarm enabled agent teams: %q", line)
		}
	}

	// Corrupt session crashing before any steps/tools falls back to a fresh session and defaults HOME=/tmp -> <workDir>/home.
	fallbackRunner := claude.New(claude.Config{
		Binary: script,
		Env:    []string{"PATH=/usr/local/bin:/usr/bin:/bin", "HOME=" + os.TempDir()},
	})
	res4, err := fallbackRunner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:   workDir,
		Prompt:    "recover-corrupt",
		SessionID: "corrupt-after-sigkill",
	})
	if err != nil || res4.Text != "fresh:recover-corrupt" {
		t.Fatalf("RunTurn 4 (corrupt session fallback) = (%+v, %v), want fresh:recover-corrupt", res4, err)
	}
	rawLog2, err := os.ReadFile(logFile)
	if err != nil {
		t.Fatalf("ReadFile(logFile 2): %v", err)
	}
	wantDefaultHome := "HOME=" + filepath.Join(workDir, "home") + " CFG=" + filepath.Join(workDir, "home", ".claude")
	if !strings.Contains(string(rawLog2), wantDefaultHome) {
		t.Fatalf("fallback runner did not use <workDir>/home:\n%s\nwant: %s", rawLog2, wantDefaultHome)
	}
}

func TestClaudeSubagentFilteringRecoveredErrorAndTransientResumeError(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	workDir := filepath.Join(dir, "wt")
	if err := os.MkdirAll(workDir, 0o750); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	script := filepath.Join(dir, "fake-claude-edge.py")
	body := `#!/usr/bin/env python3
import json, sys

args = sys.argv[1:]
resume_id = args[args.index("--resume") + 1] if "--resume" in args else ""
first = json.loads(sys.stdin.readline())
prompt = first["message"]["content"][0]["text"]

if prompt == "transient-529":
    if not resume_id:
        sys.stderr.write("BUG: retried transient 529 as fresh session!\n")
        sys.exit(9)
    sys.stdout.write(json.dumps({
        "type": "result",
        "is_error": True,
        "session_id": resume_id,
        "errors": ["API Error: 529 Overloaded"]
    }) + "\n")
    sys.stdout.flush()
    sys.exit(0)

sid = resume_id or "claude-edge-s1"
sys.stdout.write(json.dumps({
    "type": "user",
    "isReplay": True,
    "session_id": sid,
    "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}
}) + "\n")
# Subagent lifecycle + subagent tool_use must report progress while subagent text_delta stays excluded from lead TextDelta.
sys.stdout.write(json.dumps({
    "type": "system",
    "subtype": "task_started",
    "session_id": sid,
    "task_id": "sub_1",
    "description": "Audit store package"
}) + "\n")
sys.stdout.write(json.dumps({
    "type": "stream_event",
    "session_id": sid,
    "parent_tool_use_id": "toolu_sub_1",
    "event": {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "Read"}}
}) + "\n")
sys.stdout.write(json.dumps({
    "type": "stream_event",
    "session_id": sid,
    "parent_tool_use_id": "toolu_sub_1",
    "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "SUBAGENT_NOISE"}}
}) + "\n")
sys.stdout.write(json.dumps({
    "type": "assistant",
    "session_id": sid,
    "message": {
        "content": [{"type": "tool_use", "name": "Bash", "input": {"description": "Run race tests", "command": "go test -race ./..."}}],
        "usage": {"input_tokens": 1800, "output_tokens": 120, "cache_read_input_tokens": 4000}
    }
}) + "\n")
# Transient assistant error followed by non-error result must succeed.
sys.stdout.write(json.dumps({
    "type": "assistant",
    "session_id": sid,
    "error": "rate_limit"
}) + "\n")
sys.stdout.write(json.dumps({
    "type": "stream_event",
    "session_id": sid,
    "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "LEAD_FINAL"}}
}) + "\n")
sys.stdout.write(json.dumps({
    "type": "result",
    "is_error": False,
    "session_id": sid,
    "result": "LEAD_FINAL",
    "usage": {"input_tokens": 4200, "output_tokens": 310, "cache_read_input_tokens": 9800}
}) + "\n")
sys.stdout.flush()
`
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	runner := claude.New(claude.Config{
		Binary:    script,
		HomeDir:   filepath.Join(dir, "home"),
		ConfigDir: filepath.Join(dir, "home", ".claude"),
	})

	var streamed strings.Builder
	var progressEvents []engine.Progress
	var midTurnUsages []engine.Usage
	res, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: workDir,
		Prompt:  "run-with-subagent",
		OnProgress: func(p engine.Progress) {
			streamed.WriteString(p.TextDelta)
			if p.Status != "" {
				progressEvents = append(progressEvents, p)
			}
			if p.Usage != nil {
				midTurnUsages = append(midTurnUsages, *p.Usage)
			}
		},
	})
	if err != nil || res.Text != "LEAD_FINAL" || streamed.String() != "LEAD_FINAL" {
		t.Fatalf("RunTurn(subagent+recovered) = (res=%+v, streamed=%q, err=%v)", res, streamed.String(), err)
	}
	if res.Usage.InputTokens != 4200 || res.Usage.OutputTokens != 310 || res.Usage.CacheReadTokens != 9800 {
		t.Fatalf("RunTurn Usage = %+v, want (4200, 310, 9800)", res.Usage)
	}
	if len(midTurnUsages) < 2 || midTurnUsages[0].InputTokens != 1800 || midTurnUsages[0].CacheReadTokens != 4000 {
		t.Fatalf("midTurnUsages = %+v, want intermediate assistant usage (1800, 120, 4000) before final result", midTurnUsages)
	}
	sawSubagent, sawSubTool, sawRichBash := false, false, false
	for _, ev := range progressEvents {
		if ev.Kind == "subagent" && strings.Contains(ev.Status, "Audit store package") {
			sawSubagent = true
		}
		if ev.Kind == "tool" && ev.Subagent != "" && strings.Contains(ev.Status, "Read") {
			sawSubTool = true
		}
		if ev.Kind == "tool" && strings.Contains(ev.Status, "Run race tests") {
			sawRichBash = true
		}
	}
	if !sawSubagent || !sawSubTool || !sawRichBash {
		t.Fatalf("missing subagent/tool progress events: %+v", progressEvents)
	}

	// Transient 529 during --resume must surface the 529 error WITHOUT retrying without --resume.
	_, err = runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:   workDir,
		Prompt:    "transient-529",
		SessionID: "keep-this-session",
	})
	if err == nil || !strings.Contains(err.Error(), "529 Overloaded") || strings.Contains(err.Error(), "BUG:") {
		t.Fatalf("transient 529 err = %v, want 529 Overloaded without fresh-session retry", err)
	}
}

func TestClaudeMessageIDDeduplicationCacheWriteWorkersToolTimingAndNonDeadlockingExit(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	workDir := filepath.Join(dir, "wt")
	if err := os.MkdirAll(workDir, 0o750); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	script := filepath.Join(dir, "fake-claude-metrics.py")
	body := `#!/usr/bin/env python3
import json, sys

if "--resume" in sys.argv and sys.argv[sys.argv.index("--resume") + 1] == "die-immediately":
    # Exit without reading stdin at all -> turnJoiner MUST NOT deadlock!
    sys.stderr.write("fatal: broken binary\n")
    sys.exit(2)

first = json.loads(sys.stdin.readline())
sid = "claude-metrics-1"

# Duplicate assistant frames sharing message.id="msg_lead_1" must be counted once, not 2x!
for block in (
    {"type": "thinking", "thinking": "checking"},
    {"type": "tool_use", "id": "toolu_lead_1", "name": "Bash", "input": {"command": "false"}},
):
    sys.stdout.write(json.dumps({
        "type": "assistant",
        "session_id": sid,
        "message": {
            "id": "msg_lead_1",
            "content": [block],
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_input_tokens": 5000,
                "cache_creation_input_tokens": 400
            }
        }
    }) + "\n")

# Tool error result on toolu_lead_1
sys.stdout.write(json.dumps({
    "type": "user",
    "session_id": sid,
    "message": {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_lead_1", "is_error": True, "content": "exit status 1"}]
    }
}) + "\n")

# Subagent started + subagent assistant message with parent_tool_use_id
sys.stdout.write(json.dumps({
    "type": "system",
    "subtype": "task_started",
    "session_id": sid,
    "task_id": "sub_sec",
    "tool_use_id": "toolu_sub_sec",
    "description": "Security Scanner"
}) + "\n")
sys.stdout.write(json.dumps({
    "type": "assistant",
    "session_id": sid,
    "parent_tool_use_id": "toolu_sub_sec",
    "message": {
        "id": "msg_sub_1",
        "content": [{"type": "tool_use", "id": "toolu_sub_read", "name": "Read", "input": {"file_path": "a.go"}}],
        "usage": {
            "input_tokens": 300,
            "output_tokens": 80,
            "cache_read_input_tokens": 1200,
            "cache_creation_input_tokens": 100
        }
    }
}) + "\n")

sys.stdout.write(json.dumps({
    "type": "result",
    "is_error": False,
    "session_id": sid,
    "result": "done",
    "usage": {
        "input_tokens": 1300,
        "output_tokens": 280,
        "cache_read_input_tokens": 6200,
        "cache_creation_input_tokens": 500
    }
}) + "\n")
sys.stdout.flush()
`
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	runner := claude.New(claude.Config{
		Binary:    script,
		HomeDir:   filepath.Join(dir, "home"),
		ConfigDir: filepath.Join(dir, "home", ".claude"),
	})

	var sawToolErr bool
	res, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir: workDir,
		Prompt:  "audit metrics",
		OnProgress: func(p engine.Progress) {
			if p.ToolCallID == "toolu_lead_1" && p.IsError {
				sawToolErr = true
			}
		},
	})
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if !sawToolErr {
		t.Fatal("expected user tool_result with is_error=true to emit Progress{ToolCallID: toolu_lead_1, IsError: true}")
	}
	want := engine.Usage{
		InputTokens:      1300,
		OutputTokens:     280,
		CacheReadTokens:  6200,
		CacheWriteTokens: 500,
	}
	if res.Usage != want {
		t.Fatalf("res.Usage = %+v, want %+v (no 2x duplicate message.id inflation)", res.Usage, want)
	}
	if res.LeadUsage.InputTokens != 1000 || res.LeadUsage.CacheWriteTokens != 400 {
		t.Fatalf("res.LeadUsage = %+v, want (1000, 200, 5000, 400)", res.LeadUsage)
	}
	if len(res.Workers) != 1 || res.Workers[0].Usage.InputTokens != 300 || res.Workers[0].Usage.CacheWriteTokens != 100 {
		t.Fatalf("res.Workers = %+v, want 1 worker with (300, 80, 1200, 100)", res.Workers)
	}

	// Early exit without reading stdin while Joining holds a large message MUST NOT deadlock.
	joining := make(chan string, 2)
	joining <- strings.Repeat("large-queued-payload-", 4000)
	if _, err := runner.RunTurn(t.Context(), engine.TurnRequest{
		WorkDir:   workDir,
		Prompt:    strings.Repeat("large-initial-prompt-", 4000),
		SessionID: "die-immediately",
		Joining:   joining,
	}); err == nil {
		t.Fatal("expected die-immediately error")
	}
}
