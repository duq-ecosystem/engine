// Package antigravity implements engine.Runner over "agy acp" using github.com/coder/acp-go-sdk,
// keeping workspace, subagent, and workflow tools unlocked over pure ACP stdio and shutting down the runtime after each turn.
package antigravity

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/coder/acp-go-sdk"

	"github.com/duq-ecosystem/engine"
	"github.com/duq-ecosystem/engine/process"
)

const (
	defaultCLIDirName  = "engine"
	strictSettingsJSON = `{"toolPermission":"strict","artifactReviewPolicy":"always-proceed"}`
)

// Starter starts one turn-scoped ACP stdio stream (stdin, stdout, closeFn).
type Starter func(ctx context.Context, workDir string) (io.WriteCloser, io.ReadCloser, func() error, error)

// Config configures the Antigravity CLI ACP adapter.
type Config struct {
	Binary     string
	CLIDirName string
	HomeDir    string
	Env        []string
	Starter    Starter
}

// Runner runs one ACP turn per invocation and terminates the runtime process group on exit.
type Runner struct {
	cfg Config
}

var _ engine.Runner = (*Runner)(nil)

// New constructs an Antigravity ACP runner.
func New(cfg Config) *Runner {
	if strings.TrimSpace(cfg.Binary) == "" {
		cfg.Binary = "agy"
	}
	if strings.TrimSpace(cfg.CLIDirName) == "" {
		cfg.CLIDirName = defaultCLIDirName
	}
	return &Runner{cfg: cfg}
}

func (r *Runner) startRuntime(ctx context.Context, workDir string) (io.WriteCloser, io.ReadCloser, func() string, error) {
	if r.cfg.Starter != nil {
		if strings.TrimSpace(r.cfg.HomeDir) != "" {
			if _, err := r.prepareHomeDir(workDir); err != nil {
				return nil, nil, nil, err
			}
		}
		return r.startCustomRuntime(ctx, workDir)
	}
	homeDir, err := r.prepareHomeDir(workDir)
	if err != nil {
		return nil, nil, nil, err
	}
	proc, err := process.Start(ctx, process.Spec{
		Path: r.cfg.Binary,
		Args: []string{"acp", "--cli_dir_name=" + r.cfg.CLIDirName},
		Dir:  workDir,
		Env:  r.buildEnv(homeDir),
	})
	if err != nil {
		return nil, nil, nil, err
	}
	var once sync.Once
	var stderr string
	stop := func() string {
		once.Do(func() {
			proc.Kill()
			_ = proc.Wait()
			stderr = strings.TrimSpace(proc.Stderr())
		})
		return stderr
	}
	return proc.Stdin, proc.Stdout, stop, nil
}

func (r *Runner) startCustomRuntime(ctx context.Context, workDir string) (io.WriteCloser, io.ReadCloser, func() string, error) {
	stdin, stdout, closeFn, err := r.cfg.Starter(ctx, workDir)
	if err != nil {
		return nil, nil, nil, err
	}
	var once sync.Once
	var stderr string
	stop := func() string {
		once.Do(func() {
			if closeFn != nil {
				if closeErr := closeFn(); closeErr != nil {
					stderr = strings.TrimSpace(closeErr.Error())
				}
			}
		})
		return stderr
	}
	return stdin, stdout, stop, nil
}

func (r *Runner) resolvedHomeDir(workDir string) string {
	if homeDir := process.PersistentHome(r.cfg.HomeDir); homeDir != "" {
		return homeDir
	}
	if envHome := process.PersistentHome(process.LookupEnv(r.cfg.Env, "HOME")); envHome != "" {
		return envHome
	}
	if strings.TrimSpace(workDir) != "" {
		return filepath.Join(workDir, "home")
	}
	return ""
}

func (r *Runner) prepareHomeDir(workDir string) (string, error) {
	homeDir := r.resolvedHomeDir(workDir)
	if homeDir == "" {
		return "", nil
	}
	if err := os.MkdirAll(homeDir, 0o700); err != nil {
		return "", fmt.Errorf("mkdir agy home: %w", err)
	}
	settingsPath := filepath.Join(homeDir, ".gemini", "antigravity-cli", r.cfg.CLIDirName, "settings.json")
	if err := process.WriteAtomicIfChanged(settingsPath, []byte(strictSettingsJSON), 0o700, 0o600); err != nil {
		return "", fmt.Errorf("write agy settings: %w", err)
	}
	return homeDir, nil
}

func (r *Runner) buildEnv(homeDir string) []string {
	base := r.cfg.Env
	if len(base) == 0 {
		base = []string{"PATH=" + process.DefaultPath}
	}
	out := make([]string, 0, len(base)+7)
	hasPath := false
	hasSSH := false
	for _, kv := range base {
		key, val, _ := strings.Cut(kv, "=")
		switch key {
		case "PATH":
			if strings.TrimSpace(val) == "" {
				continue
			}
			hasPath = true
		case "HOME", "AGY_CLI_FORCE_FILE_TOKEN_STORAGE", "AGY_CLI_DISABLE_AUTO_UPDATE",
			"GIT_TERMINAL_PROMPT", "GH_PROMPT_DISABLED",
			"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN":
			continue
		case "GIT_SSH_COMMAND":
			if strings.TrimSpace(val) == "" {
				continue
			}
			hasSSH = true
		}
		out = append(out, kv)
	}
	if !hasPath {
		out = append(out, "PATH="+process.DefaultPath)
	}
	if homeDir != "" {
		out = append(out, "HOME="+homeDir)
	}
	out = append(out,
		"AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1",
		"AGY_CLI_DISABLE_AUTO_UPDATE=1",
		"GIT_TERMINAL_PROMPT=0",
		"GH_PROMPT_DISABLED=1",
	)
	if !hasSSH {
		out = append(out, "GIT_SSH_COMMAND="+process.DefaultGitSSHCommand)
	}
	return out
}

// RunTurn opens a fresh ACP runtime in req.WorkDir, resumes or creates the session, executes the prompt, and kills the runtime.
func (r *Runner) RunTurn(ctx context.Context, req engine.TurnRequest) (engine.TurnResult, error) {
	res, retryFresh, err := r.runOnce(ctx, req)
	if retryFresh && req.SessionID != "" && ctx.Err() == nil {
		firstInitMs := res.Phases.SessionInitMs
		req.SessionID = ""
		res2, _, err2 := r.runOnce(ctx, req)
		res2.Phases.SessionInitMs += firstInitMs
		res2.SessionStatus = "recreated"
		res2.Retries = res.Retries + res2.Retries + 1
		return res2, err2
	}
	return res, err
}

func (r *Runner) runOnce(ctx context.Context, req engine.TurnRequest) (engine.TurnResult, bool, error) {
	initStart := time.Now()
	phases := engine.NewPhaseTracker(nil)
	stdin, stdout, stop, err := r.startRuntime(ctx, req.WorkDir)
	if err != nil {
		phases.MarkSessionInit(initStart)
		return engine.TurnResult{Phases: phases.Snapshot()}, false, fmt.Errorf("start agy acp: %w", err)
	}
	defer func() { _ = stop() }()

	client := newTurnClient(req.OnProgress, phases)
	conn := acp.NewClientSideConnection(client, stdin, stdout)
	conn.SetLogger(slog.New(slog.DiscardHandler))
	initResp, err := conn.Initialize(ctx, acp.InitializeRequest{
		ProtocolVersion: acp.ProtocolVersionNumber,
		ClientCapabilities: acp.ClientCapabilities{
			Subagents: &acp.SubagentCapabilities{},
			Session: &acp.ClientSessionCapabilities{
				Compaction: &acp.CompactionCapabilities{},
			},
		},
	})
	if err != nil {
		phases.MarkSessionInit(initStart)
		return client.buildResult("", "", 0, nil), false, formatACPError("acp initialize", err, conn, stop())
	}

	sessionID, sessionStatus, retries, resumeCrashed, err := r.openSession(ctx, conn, req)
	phases.MarkSessionInit(initStart)
	if err != nil {
		return client.buildResult("", sessionStatus, retries, nil), resumeCrashed, formatACPError("acp session", err, conn, stop())
	}
	client.setSession(sessionID)

	phases.StartExec()
	unconsumed, promptErr := runPrompts(ctx, conn, client, sessionID, req, supportsLiveSteer(initResp.AgentInfo))
	phases.FinishExec()
	res := client.buildResult(sessionID, sessionStatus, retries, unconsumed)
	if promptErr != nil {
		return res, false, formatACPError("acp prompt", promptErr, conn, stop())
	}
	return res, false, nil
}

func (r *Runner) openSession(
	ctx context.Context,
	conn *acp.ClientSideConnection,
	req engine.TurnRequest,
) (string, string, int, bool, error) {
	servers := buildMCPServers(req.MCPServers)
	meta, err := buildSessionMeta(req.MCPServers)
	if err != nil {
		return "", "", 0, false, err
	}
	model := engine.CleanFlagToken(req.Model)
	effort := engine.CleanFlagToken(req.Effort)
	triedLoad := false
	if req.SessionID != "" {
		triedLoad = true
		_, loadErr := conn.LoadSession(ctx, acp.LoadSessionRequest{
			Meta:       meta,
			SessionId:  acp.SessionId(req.SessionID),
			Cwd:        req.WorkDir,
			McpServers: servers,
		})
		if loadErr == nil {
			configureSession(ctx, conn, req.SessionID, model, effort)
			return req.SessionID, "resumed", 0, false, nil
		}
		if ctx.Err() != nil {
			return "", "resumed", 0, false, ctx.Err()
		}
		if !connAlive(conn) {
			return "", "recreated", 0, true, loadErr
		}
	}
	resp, err := conn.NewSession(ctx, acp.NewSessionRequest{
		Meta:       meta,
		Cwd:        req.WorkDir,
		McpServers: servers,
	})
	if err != nil {
		return "", "fresh", 0, triedLoad && !connAlive(conn), err
	}
	sid := string(resp.SessionId)
	configureSession(ctx, conn, sid, model, effort)
	if triedLoad {
		return sid, "recreated", 1, false, nil
	}
	return sid, "fresh", 0, false, nil
}

func configureSession(ctx context.Context, conn *acp.ClientSideConnection, sessionID, model, effort string) {
	if model != "" {
		_, _ = conn.SetSessionConfigOption(ctx, acp.SetSessionConfigOptionRequest{
			ValueId: &acp.SetSessionConfigOptionValueId{
				SessionId: acp.SessionId(sessionID),
				ConfigId:  "model",
				Value:     acp.SessionConfigValueId(model),
			},
		})
	}
	if effort != "" {
		_, _ = conn.SetSessionConfigOption(ctx, acp.SetSessionConfigOptionRequest{
			ValueId: &acp.SetSessionConfigOptionValueId{
				SessionId: acp.SessionId(sessionID),
				ConfigId:  "thought_level",
				Value:     acp.SessionConfigValueId(effort),
			},
		})
	}
}

func buildMCPServers(servers []engine.MCPServer) []acp.McpServer {
	if len(servers) == 0 {
		return []acp.McpServer{}
	}
	out := make([]acp.McpServer, 0, len(servers))
	for _, s := range servers {
		if strings.TrimSpace(s.URL) == "" || strings.TrimSpace(s.Name) == "" {
			continue
		}
		var headers []acp.HttpHeader
		if s.BearerToken != "" {
			headers = []acp.HttpHeader{{Name: "Authorization", Value: "Bearer " + s.BearerToken}}
		}
		out = append(out, acp.McpServer{
			Http: &acp.McpServerHttpInline{
				Name:    s.Name,
				Type:    "http",
				Url:     s.URL,
				Headers: headers,
			},
		})
	}
	return out
}

func buildSessionMeta(servers []engine.MCPServer) (acp.Meta, error) {
	meta := acp.Meta{}
	var eager []string
	for _, s := range servers {
		if s.Eager && strings.TrimSpace(s.URL) != "" && strings.TrimSpace(s.Name) != "" {
			eager = append(eager, s.Name)
		}
	}
	if len(eager) == 0 {
		return meta, nil
	}
	if err := meta.Set("antigravity", map[string][]string{"eagerMcpServers": eager}); err != nil {
		return nil, err
	}
	return meta, nil
}
