// Package claude implements engine.Runner over the Claude Code CLI using bidirectional stream-json,
// persistent HOME and CLAUDE_CONFIG_DIR directories with auto-memory enabled, and turn-scoped process-group reaping.
package claude

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/duq-ecosystem/engine"
	"github.com/duq-ecosystem/engine/process"
)

const defaultHaikuModel = "claude-haiku-5-5"

// Config configures the Claude Code CLI engine adapter.
type Config struct {
	Binary       string
	Token        string
	HomeDir      string
	ConfigDir    string
	StrongModel  string
	DefaultModel string
	CheapModel   string
	Env          []string
}

// Runner executes turns by invoking one turn-scoped Claude Code CLI subprocess per turn.
type Runner struct {
	cfg Config
}

var _ engine.Runner = (*Runner)(nil)

// New constructs a Claude Code CLI engine runner.
func New(cfg Config) *Runner {
	if strings.TrimSpace(cfg.Binary) == "" {
		cfg.Binary = "claude"
	}
	return &Runner{cfg: cfg}
}

// RunTurn executes one turn of req in req.WorkDir and reaps the subprocess group before returning.
func (r *Runner) RunTurn(ctx context.Context, req engine.TurnRequest) (engine.TurnResult, error) {
	homeDir, cfgDir, err := r.prepareDirs(req.WorkDir)
	if err != nil {
		return engine.TurnResult{}, err
	}
	res, lost, err := r.runOnce(ctx, req, homeDir, cfgDir)
	if lost && req.SessionID != "" && ctx.Err() == nil {
		firstInitMs := res.Phases.SessionInitMs
		req.SessionID = ""
		res2, _, err2 := r.runOnce(ctx, req, homeDir, cfgDir)
		res2.Phases.SessionInitMs += firstInitMs
		res2.SessionStatus = "recreated"
		res2.Retries = 1
		return res2, err2
	}
	return res, err
}

func (r *Runner) prepareDirs(workDir string) (string, string, error) {
	homeDir := process.PersistentHome(r.cfg.HomeDir)
	if homeDir == "" {
		if envHome := process.PersistentHome(process.LookupEnv(r.cfg.Env, "HOME")); envHome != "" {
			homeDir = envHome
		} else if strings.TrimSpace(workDir) != "" {
			homeDir = filepath.Join(workDir, "home")
		}
	}
	cfgDir := strings.TrimSpace(r.cfg.ConfigDir)
	if cfgDir == "" {
		if envCfg := process.LookupEnv(r.cfg.Env, "CLAUDE_CONFIG_DIR"); envCfg != "" {
			cfgDir = envCfg
		} else if homeDir != "" {
			cfgDir = filepath.Join(homeDir, ".claude")
		}
	}
	if homeDir != "" {
		if err := os.MkdirAll(homeDir, 0o700); err != nil {
			return "", "", fmt.Errorf("mkdir claude home: %w", err)
		}
	}
	if cfgDir != "" {
		if err := os.MkdirAll(cfgDir, 0o700); err != nil {
			return "", "", fmt.Errorf("mkdir claude config: %w", err)
		}
	}
	return homeDir, cfgDir, nil
}

func (r *Runner) buildArgs(tmpDir string, req engine.TurnRequest) ([]string, error) {
	args := []string{
		"-p",
		"--input-format", "stream-json",
		"--output-format", "stream-json",
		"--verbose",
		"--include-partial-messages",
		"--replay-user-messages",
		"--dangerously-skip-permissions",
	}
	if model := engine.CleanFlagToken(req.Model); model != "" {
		args = append(args, "--model", model)
	}
	if effort := engine.CleanFlagToken(req.Effort); effort != "" {
		args = append(args, "--effort", effort)
	}
	if hasValidMCPServer(req.MCPServers) {
		mcpPath := filepath.Join(tmpDir, "mcp.json")
		if err := writeMCPConfig(mcpPath, req.MCPServers); err != nil {
			return nil, err
		}
		args = append(args, "--mcp-config", mcpPath)
	}
	if sessID := engine.CleanFlagToken(req.SessionID); sessID != "" {
		args = append(args, "--resume", sessID)
	}
	return args, nil
}

// buildEnv is the runtime's environment; agent teams, Claude Code's multi-agent mode, are on only for a swarm turn.
func (r *Runner) buildEnv(homeDir, cfgDir string, swarm bool) []string {
	base := r.cfg.Env
	if len(base) == 0 {
		base = []string{"PATH=" + process.DefaultPath}
	}
	env := make([]string, 0, len(base)+13)
	present := make(map[string]bool, len(base))
	for _, kv := range base {
		if shouldStripEnvKey(kv, r.cfg.Token != "") {
			continue
		}
		k, v, _ := strings.Cut(kv, "=")
		if strings.TrimSpace(v) == "" && k == "PATH" {
			continue
		}
		if strings.TrimSpace(v) != "" {
			present[k] = true
		}
		env = append(env, kv)
	}
	env = appendDefaultEnv(env, present, "PATH", process.DefaultPath)
	env = append(env,
		"DISABLE_AUTOUPDATER=1",
		"GIT_TERMINAL_PROMPT=0",
		"GH_PROMPT_DISABLED=1",
	)
	if swarm {
		env = append(env, "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1")
	}
	env = appendDefaultEnv(env, present, "GIT_SSH_COMMAND", process.DefaultGitSSHCommand)
	env = appendDefaultEnv(env, present, "ANTHROPIC_DEFAULT_FABLE_MODEL", r.cfg.StrongModel)
	env = appendDefaultEnv(env, present, "ANTHROPIC_DEFAULT_OPUS_MODEL", r.cfg.DefaultModel)
	env = appendDefaultEnv(env, present, "ANTHROPIC_DEFAULT_SONNET_MODEL", r.cfg.CheapModel)
	env = appendDefaultEnv(env, present, "ANTHROPIC_DEFAULT_HAIKU_MODEL", defaultHaikuModel)
	if homeDir != "" {
		env = append(env, "HOME="+homeDir)
	}
	if cfgDir != "" {
		env = append(env, "CLAUDE_CONFIG_DIR="+cfgDir)
	}
	if r.cfg.Token != "" {
		env = append(env, "CLAUDE_CODE_OAUTH_TOKEN="+r.cfg.Token)
	}
	return env
}

func appendDefaultEnv(env []string, present map[string]bool, key, val string) []string {
	val = strings.TrimSpace(val)
	if val == "" || present[key] {
		return env
	}
	return append(env, key+"="+val)
}

func shouldStripEnvKey(kv string, hasOAuthToken bool) bool {
	key, val, _ := strings.Cut(kv, "=")
	switch key {
	case "HOME", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_WORKFLOWS",
		"DISABLE_AUTOUPDATER", "GIT_TERMINAL_PROMPT", "GH_PROMPT_DISABLED", "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS":
		return true
	case "GIT_SSH_COMMAND":
		return strings.TrimSpace(val) == ""
	case "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN":
		return hasOAuthToken
	default:
		return false
	}
}

func hasValidMCPServer(servers []engine.MCPServer) bool {
	for _, s := range servers {
		if strings.TrimSpace(s.Name) != "" && strings.TrimSpace(s.URL) != "" {
			return true
		}
	}
	return false
}

func writeMCPConfig(path string, servers []engine.MCPServer) error {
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
