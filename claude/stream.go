package claude

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/duq-ecosystem/engine"
	"github.com/duq-ecosystem/engine/process"
)

type userContentBlock struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type userInputLine struct {
	Type    string `json:"type"`
	Message struct {
		Role    string             `json:"role"`
		Content []userContentBlock `json:"content"`
	} `json:"message"`
	ParentToolUseID *string `json:"parent_tool_use_id"`
}

type streamUsage struct {
	InputTokens              int64 `json:"input_tokens"`
	OutputTokens             int64 `json:"output_tokens"`
	CacheReadInputTokens     int64 `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
}

func (u streamUsage) toEngine() engine.Usage {
	return engine.Usage{
		InputTokens:      u.InputTokens,
		OutputTokens:     u.OutputTokens,
		CacheReadTokens:  u.CacheReadInputTokens,
		CacheWriteTokens: u.CacheCreationInputTokens,
	}
}

type streamLine struct {
	Type                 string      `json:"type"`
	Subtype              string      `json:"subtype"`
	IsReplay             bool        `json:"isReplay"`
	Error                string      `json:"error"`
	IsError              bool        `json:"is_error"`
	Result               string      `json:"result"`
	SessionID            string      `json:"session_id"`
	TaskID               string      `json:"task_id"`
	ToolUseID            string      `json:"tool_use_id"`
	Description          string      `json:"description"`
	Summary              string      `json:"summary"`
	StartupFailureReason string      `json:"startup_failure_reason"`
	Errors               []string    `json:"errors"`
	ParentToolUseID      *string     `json:"parent_tool_use_id"`
	Usage                streamUsage `json:"usage"`
	Message              struct {
		ID      string          `json:"id"`
		Content json.RawMessage `json:"content"`
		Usage   streamUsage     `json:"usage"`
	} `json:"message"`
	Event struct {
		Type         string `json:"type"`
		ContentBlock struct {
			ID   string `json:"id"`
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"content_block"`
		Delta struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"delta"`
	} `json:"event"`
}

type messageBlock struct {
	ID        string         `json:"id"`
	Type      string         `json:"type"`
	Name      string         `json:"name"`
	ToolUseID string         `json:"tool_use_id"`
	IsError   bool           `json:"is_error"`
	Input     map[string]any `json:"input"`
}

func (l streamLine) errorText(fallback string) string {
	for _, cand := range []string{l.Result, strings.Join(l.Errors, "; "), l.StartupFailureReason, l.Error, fallback} {
		if strings.TrimSpace(cand) != "" {
			return engine.Redact(strings.TrimSpace(cand), 512)
		}
	}
	return "unknown error"
}

func (l streamLine) replayedBlocks() int {
	if !l.IsReplay || l.ParentToolUseID != nil || len(l.Message.Content) == 0 {
		return 0
	}
	var blocks []json.RawMessage
	if err := json.Unmarshal(l.Message.Content, &blocks); err != nil {
		return 1
	}
	return len(blocks)
}

func (r *Runner) runOnce(ctx context.Context, req engine.TurnRequest, homeDir, cfgDir string) (engine.TurnResult, bool, error) {
	initStart := time.Now()
	phases := engine.NewPhaseTracker(nil)
	sessionStatus := "fresh"
	if strings.TrimSpace(req.SessionID) != "" {
		sessionStatus = "resumed"
	}

	tmpDir, err := os.MkdirTemp("", "engine-claude-*")
	if err != nil {
		return engine.TurnResult{}, false, fmt.Errorf("mkdir claude temp: %w", err)
	}
	defer func() { _ = os.RemoveAll(tmpDir) }()

	args, err := r.buildArgs(tmpDir, req)
	if err != nil {
		return engine.TurnResult{}, false, err
	}
	proc, err := process.Start(ctx, process.Spec{
		Path: r.cfg.Binary,
		Args: args,
		Dir:  req.WorkDir,
		Env:  r.buildEnv(homeDir, cfgDir, req.Swarm),
	})
	if err != nil {
		phases.MarkSessionInit(initStart)
		return engine.TurnResult{SessionStatus: sessionStatus, Phases: phases.Snapshot()}, false, err
	}
	defer func() {
		proc.Kill()
		_ = proc.Wait()
	}()

	joiner := newTurnJoiner(proc.Stdin, req.Joining)
	if err := joiner.writePrompt(req.Prompt); err != nil {
		proc.Kill()
		joiner.close()
		return engine.TurnResult{SessionStatus: sessionStatus, Phases: phases.Snapshot()}, false, fmt.Errorf("write claude prompt: %w", err)
	}

	res, lost, runErr := consumeStream(proc, req, joiner, phases, initStart, sessionStatus)
	// Kill subprocess before joiner.close() so a full stdin pipe never deadlocks forwardLoop.
	proc.Kill()
	joiner.close()
	res.Unconsumed = joiner.leftovers()
	return res, lost, runErr
}

type streamAccumulator struct {
	phases        *engine.PhaseTracker
	initStart     time.Time
	initRecorded  bool
	hasProgress   bool
	sessionStatus string
	results       []string
	sessionID     string
	assistantErr  string
	needBreak     bool
	committed     engine.Usage
	committedLead engine.Usage
	stepAnonLead  engine.Usage
	stepMsgLead   map[string]engine.Usage
	workerAnon    map[string]engine.Usage
	workerMsgs    map[string]map[string]engine.Usage
	workerLabels  map[string]string
	workerStates  map[string]string
	toolNames     map[string]string
	contextUsed   int64
}

func newStreamAccumulator(phases *engine.PhaseTracker, initStart time.Time, sessionStatus string) streamAccumulator {
	return streamAccumulator{
		phases:        phases,
		initStart:     initStart,
		sessionStatus: sessionStatus,
		stepMsgLead:   make(map[string]engine.Usage),
		workerAnon:    make(map[string]engine.Usage),
		workerMsgs:    make(map[string]map[string]engine.Usage),
		workerLabels:  make(map[string]string),
		workerStates:  make(map[string]string),
		toolNames:     make(map[string]string),
	}
}

func (a *streamAccumulator) markInitDone() {
	if !a.initRecorded {
		a.initRecorded = true
		a.phases.MarkSessionInit(a.initStart)
		a.phases.StartExec()
	}
}

func (a *streamAccumulator) currentUsage() (engine.Usage, engine.Usage, []engine.WorkerUsage) {
	stepLead := a.stepAnonLead
	for _, u := range a.stepMsgLead {
		stepLead = stepLead.Add(u)
	}
	lead := a.committedLead.Add(stepLead)

	var childTotal engine.Usage
	seen := make(map[string]struct{}, len(a.workerAnon)+len(a.workerMsgs)+len(a.workerLabels))
	for k := range a.workerAnon {
		seen[k] = struct{}{}
	}
	for k := range a.workerMsgs {
		seen[k] = struct{}{}
	}
	for k := range a.workerLabels {
		seen[k] = struct{}{}
	}
	workers := make([]engine.WorkerUsage, 0, len(seen))
	for k := range seen {
		wu := a.workerAnon[k]
		for _, mu := range a.workerMsgs[k] {
			wu = wu.Add(mu)
		}
		childTotal = childTotal.Add(wu)
		workers = append(workers, engine.WorkerUsage{
			ID:     k,
			Label:  cmp.Or(a.workerLabels[k], k),
			Status: cmp.Or(a.workerStates[k], "running"),
			Usage:  wu,
		})
	}
	slices.SortFunc(workers, func(x, y engine.WorkerUsage) int {
		return cmp.Or(cmp.Compare(x.Label, y.Label), cmp.Compare(x.ID, y.ID))
	})
	total := a.committed.Add(stepLead).Add(childTotal)
	if !a.committed.IsZero() && len(a.stepMsgLead) == 0 && a.stepAnonLead.IsZero() {
		total = a.committed
	}
	return total, lead, workers
}

func (a *streamAccumulator) buildResult() engine.TurnResult {
	a.phases.FinishExec()
	total, lead, workers := a.currentUsage()
	for i := range workers {
		if workers[i].Status == "running" {
			workers[i].Status = "completed"
		}
	}
	return engine.TurnResult{
		Text:          strings.Join(a.results, "\n\n"),
		SessionID:     a.sessionID,
		SessionStatus: a.sessionStatus,
		Usage:         total,
		LeadUsage:     lead,
		Workers:       workers,
		ContextUsed:   a.contextUsed,
		Phases:        a.phases.Snapshot(),
	}
}

func consumeStream(
	proc *process.Process,
	req engine.TurnRequest,
	joiner *turnJoiner,
	phases *engine.PhaseTracker,
	initStart time.Time,
	sessionStatus string,
) (engine.TurnResult, bool, error) {
	reader := bufio.NewReader(proc.Stdout)
	acc := newStreamAccumulator(phases, initStart, sessionStatus)

	for {
		raw, readErr := reader.ReadBytes('\n')
		raw = bytes.TrimSpace(raw)
		if len(raw) > 0 {
			res, lost, done, err := handleStreamLine(raw, req, joiner, &acc)
			if lost || err != nil || done {
				return res, lost, err
			}
		}
		if readErr != nil {
			return handleStreamEOF(proc, req, joiner, &acc, readErr)
		}
	}
}

func handleStreamLine(
	raw []byte,
	req engine.TurnRequest,
	joiner *turnJoiner,
	acc *streamAccumulator,
) (engine.TurnResult, bool, bool, error) {
	var line streamLine
	if err := json.Unmarshal(raw, &line); err != nil {
		if req.SessionID != "" && !acc.hasProgress && mentionsLostSession(string(raw)) {
			return acc.buildResult(), true, false, nil
		}
		preview := engine.Redact(string(raw), 200)
		return acc.buildResult(), false, false, fmt.Errorf("parse claude stream-json line %q: %w", preview, err)
	}
	acc.markInitDone()
	if line.SessionID != "" {
		acc.sessionID = line.SessionID
	}
	joiner.onReplay(line.replayedBlocks())
	reportLineProgress(line, req.OnProgress, acc)

	if line.Type == "assistant" {
		if line.ParentToolUseID == nil {
			acc.assistantErr = line.Error
		}
		recordAssistantUsage(line, req.OnProgress, acc)
	}
	if line.Type != "result" {
		return engine.TurnResult{}, false, false, nil
	}
	return handleResultLine(line, req, joiner, acc)
}

func recordAssistantUsage(line streamLine, onProgress func(engine.Progress), acc *streamAccumulator) {
	u := line.Message.Usage.toEngine()
	if u.IsZero() {
		return
	}
	msgID := strings.TrimSpace(line.Message.ID)
	if line.ParentToolUseID == nil {
		acc.contextUsed = u.InputTokens + u.CacheReadTokens + u.CacheWriteTokens
		if msgID == "" {
			acc.stepAnonLead = acc.stepAnonLead.Add(u)
		} else {
			acc.stepMsgLead[msgID] = acc.stepMsgLead[msgID].Max(u)
		}
	} else {
		wk := cmp.Or(strings.TrimSpace(*line.ParentToolUseID), "subagent")
		if msgID == "" {
			acc.workerAnon[wk] = acc.workerAnon[wk].Add(u)
		} else {
			m := acc.workerMsgs[wk]
			if m == nil {
				m = make(map[string]engine.Usage)
				acc.workerMsgs[wk] = m
			}
			m[msgID] = m[msgID].Max(u)
		}
	}
	if onProgress != nil {
		total, lead, workers := acc.currentUsage()
		ph := acc.phases.Snapshot()
		onProgress(engine.Progress{
			Kind:        "usage",
			Usage:       &total,
			LeadUsage:   &lead,
			Workers:     workers,
			ContextUsed: acc.contextUsed,
			Phases:      &ph,
		})
	}
}

func handleResultLine(
	line streamLine,
	req engine.TurnRequest,
	joiner *turnJoiner,
	acc *streamAccumulator,
) (engine.TurnResult, bool, bool, error) {
	if req.SessionID != "" && !acc.hasProgress && isLostSession(line) {
		return acc.buildResult(), true, false, nil
	}
	if line.IsError {
		return acc.buildResult(), false, false, fmt.Errorf("claude error: %s", line.errorText(acc.assistantErr))
	}
	acc.assistantErr = ""
	commitPromptUsage(line.Usage.toEngine(), acc)
	if req.OnProgress != nil {
		total, lead, workers := acc.currentUsage()
		if !total.IsZero() {
			ph := acc.phases.Snapshot()
			req.OnProgress(engine.Progress{
				Kind:      "usage",
				Usage:     &total,
				LeadUsage: &lead,
				Workers:   workers,
				Phases:    &ph,
			})
		}
	}
	if line.Result != "" || len(acc.results) == 0 {
		acc.results = append(acc.results, line.Result)
	}
	acc.needBreak = true
	if !joiner.canFinish() {
		return engine.TurnResult{}, false, false, nil
	}
	return acc.buildResult(), false, true, nil
}

func commitPromptUsage(resUsage engine.Usage, acc *streamAccumulator) {
	stepLead := acc.stepAnonLead
	for _, u := range acc.stepMsgLead {
		stepLead = stepLead.Add(u)
	}
	var childStep engine.Usage
	for _, u := range acc.workerAnon {
		childStep = childStep.Add(u)
	}
	for _, m := range acc.workerMsgs {
		for _, u := range m {
			childStep = childStep.Add(u)
		}
	}
	acc.stepAnonLead = engine.Usage{}
	clear(acc.stepMsgLead)

	observed := stepLead.Add(childStep)
	if resUsage.IsZero() {
		acc.committedLead = acc.committedLead.Add(stepLead)
		acc.committed = acc.committed.Add(observed)
		return
	}
	promptTotal := resUsage.Max(observed)
	leadShare := engine.Usage{
		InputTokens:      max(promptTotal.InputTokens-childStep.InputTokens, stepLead.InputTokens),
		OutputTokens:     max(promptTotal.OutputTokens-childStep.OutputTokens, stepLead.OutputTokens),
		CacheReadTokens:  max(promptTotal.CacheReadTokens-childStep.CacheReadTokens, stepLead.CacheReadTokens),
		CacheWriteTokens: max(promptTotal.CacheWriteTokens-childStep.CacheWriteTokens, stepLead.CacheWriteTokens),
	}
	acc.committedLead = acc.committedLead.Add(leadShare)
	acc.committed = acc.committed.Add(promptTotal)
}

func reportLineProgress(line streamLine, onProgress func(engine.Progress), acc *streamAccumulator) {
	sub := ""
	if line.ParentToolUseID != nil {
		sub = cmp.Or(strings.TrimSpace(*line.ParentToolUseID), "subagent")
	}
	switch line.Type {
	case "system":
		reportSystemProgress(line, sub, onProgress, acc)
	case "assistant":
		reportAssistantToolProgress(line, sub, onProgress, acc)
	case "user":
		reportUserToolResult(line, sub, onProgress, acc)
	case "stream_event":
		reportStreamEventProgress(line, sub, onProgress, acc)
	}
}

func emitClaudeProgress(onProgress func(engine.Progress), acc *streamAccumulator, p engine.Progress) {
	if p.Status != "" || p.TextDelta != "" {
		acc.hasProgress = true
	}
	if onProgress == nil {
		return
	}
	ph := acc.phases.Snapshot()
	p.Phases = &ph
	onProgress(p)
}

func reportSystemProgress(line streamLine, sub string, onProgress func(engine.Progress), acc *streamAccumulator) {
	switch line.Subtype {
	case "thinking_tokens":
		if sub == "" {
			acc.phases.SetThinking(true)
		}
		emitClaudeProgress(onProgress, acc, engine.Progress{Kind: "thinking", Subagent: sub, Status: prefixSubagent(sub, "thinking")})
	case "compact_boundary":
		if sub == "" {
			acc.phases.ObserveOutput()
		}
		emitClaudeProgress(onProgress, acc, engine.Progress{Kind: "compaction", Subagent: sub, Status: prefixSubagent(sub, "compacting context")})
	case "task_started", "task_progress", "task_notification":
		id := cmp.Or(strings.TrimSpace(line.ToolUseID), strings.TrimSpace(line.TaskID), sub, "subagent")
		label := engine.Redact(cmp.Or(strings.TrimSpace(line.Description), id), 80)
		acc.workerLabels[id] = label
		state := "running"
		if line.IsError {
			state = "failed"
		} else if line.Subtype == "task_notification" {
			state = "completed"
		}
		acc.workerStates[id] = state
		detail := engine.Redact(cmp.Or(strings.TrimSpace(line.Summary), strings.TrimSpace(line.Description), line.Subtype), 120)
		emitClaudeProgress(onProgress, acc, engine.Progress{
			Kind:          "subagent",
			Subagent:      label,
			SubagentState: state,
			IsError:       line.IsError,
			Status:        "subagent [" + label + "]: " + detail,
		})
	}
}

func reportAssistantToolProgress(line streamLine, sub string, onProgress func(engine.Progress), acc *streamAccumulator) {
	if len(line.Message.Content) == 0 {
		return
	}
	var blocks []messageBlock
	if err := json.Unmarshal(line.Message.Content, &blocks); err != nil {
		return
	}
	for _, b := range blocks {
		if b.Type != "tool_use" || strings.TrimSpace(b.Name) == "" {
			continue
		}
		callID := strings.TrimSpace(b.ID)
		if callID != "" {
			acc.toolNames[callID] = b.Name
		}
		if sub == "" {
			acc.phases.ToolStarted(cmp.Or(callID, b.Name))
		}
		detail := summarizeToolInput(b.Input)
		label := "tool: " + b.Name
		if detail != "" {
			label += " (" + detail + ")"
		}
		emitClaudeProgress(onProgress, acc, engine.Progress{
			Kind:       "tool",
			Tool:       b.Name,
			ToolCallID: callID,
			Subagent:   sub,
			Status:     prefixSubagent(sub, label),
		})
	}
}

func reportUserToolResult(line streamLine, sub string, onProgress func(engine.Progress), acc *streamAccumulator) {
	if line.IsReplay || len(line.Message.Content) == 0 {
		return
	}
	var blocks []messageBlock
	if err := json.Unmarshal(line.Message.Content, &blocks); err != nil {
		return
	}
	for _, b := range blocks {
		if b.Type != "tool_result" {
			continue
		}
		callID := strings.TrimSpace(b.ToolUseID)
		if sub == "" {
			acc.phases.ToolFinished(callID)
		}
		if !b.IsError {
			continue
		}
		toolName := cmp.Or(acc.toolNames[callID], "tool")
		emitClaudeProgress(onProgress, acc, engine.Progress{
			Kind:       "tool",
			Tool:       toolName,
			ToolCallID: callID,
			Subagent:   sub,
			IsError:    true,
			Status:     prefixSubagent(sub, "tool: "+toolName+" (failed)"),
		})
	}
}

func reportStreamEventProgress(line streamLine, sub string, onProgress func(engine.Progress), acc *streamAccumulator) {
	ev := line.Event
	switch {
	case ev.Type == "content_block_start" && ev.ContentBlock.Type == "thinking":
		if sub == "" {
			acc.phases.SetThinking(true)
		}
		emitClaudeProgress(onProgress, acc, engine.Progress{Kind: "thinking", Subagent: sub, Status: prefixSubagent(sub, "thinking")})
	case ev.Type == "content_block_stop" && sub == "":
		acc.phases.SetThinking(false)
	case ev.Type == "content_block_start" && ev.ContentBlock.Type == "tool_use":
		name := cmp.Or(strings.TrimSpace(ev.ContentBlock.Name), "tool")
		callID := strings.TrimSpace(ev.ContentBlock.ID)
		if callID != "" {
			acc.toolNames[callID] = name
		}
		if sub == "" {
			acc.phases.ObserveOutput()
		}
		emitClaudeProgress(onProgress, acc, engine.Progress{
			Kind:       "tool",
			Tool:       name,
			ToolCallID: callID,
			Subagent:   sub,
			Status:     prefixSubagent(sub, "tool: "+name),
		})
	case ev.Delta.Type == "text_delta" && ev.Delta.Text != "" && sub == "":
		acc.phases.ObserveOutput()
		text := ev.Delta.Text
		if acc.needBreak {
			text = "\n\n" + text
			acc.needBreak = false
		}
		emitClaudeProgress(onProgress, acc, engine.Progress{TextDelta: text})
	}
}

func summarizeToolInput(in map[string]any) string {
	for _, key := range []string{"description", "name", "to", "subagent_type", "file_path", "id", "project"} {
		if v, ok := in[key].(string); ok {
			if s := cleanDetail(v); s != "" {
				return s
			}
		}
	}
	return ""
}

func cleanDetail(raw string) string {
	s := strings.Join(strings.Fields(raw), " ")
	if s == "" {
		return ""
	}
	redacted := engine.Redact(s, 64)
	if strings.Contains(redacted, "[REDACTED]") {
		return ""
	}
	return redacted
}

func prefixSubagent(sub, status string) string {
	if sub == "" {
		return status
	}
	return "subagent [" + sub + "]: " + status
}

func handleStreamEOF(
	proc *process.Process,
	req engine.TurnRequest,
	joiner *turnJoiner,
	acc *streamAccumulator,
	readErr error,
) (engine.TurnResult, bool, error) {
	waitErr := proc.Wait()
	stderr := engine.Redact(strings.TrimSpace(proc.Stderr()), 1024)
	if req.SessionID != "" && !acc.hasProgress && mentionsLostSession(stderr) {
		return acc.buildResult(), true, nil
	}
	res := acc.buildResult()
	if len(acc.results) > 0 && errors.Is(readErr, io.EOF) && waitErr == nil && joiner.canFinish() {
		return res, false, nil
	}
	if waitErr != nil {
		if stderr != "" {
			return res, false, fmt.Errorf("claude exited: %w (%s)", waitErr, stderr)
		}
		return res, false, fmt.Errorf("claude exited: %w", waitErr)
	}
	if acc.assistantErr != "" {
		return res, false, fmt.Errorf("claude error: %s", engine.Redact(acc.assistantErr, 512))
	}
	if !errors.Is(readErr, io.EOF) {
		return res, false, readErr
	}
	if len(acc.results) > 0 {
		return res, false, nil
	}
	return res, false, errors.New("claude produced empty output")
}

func isLostSession(res streamLine) bool {
	if res.StartupFailureReason == "resume_target_not_found" {
		return true
	}
	return res.IsError && mentionsLostSession(res.errorText(""))
}

func mentionsLostSession(s string) bool {
	lower := strings.ToLower(s)
	return strings.Contains(lower, "resume_target_not_found") ||
		strings.Contains(lower, "no conversation found") ||
		strings.Contains(lower, "no such session") ||
		strings.Contains(lower, "session transcript") ||
		(strings.Contains(lower, "session") && strings.Contains(lower, "corrupt")) ||
		(strings.Contains(lower, "session") && strings.Contains(lower, "not found"))
}

type turnJoiner struct {
	stdin    io.WriteCloser
	messages <-chan string
	stop     chan struct{}
	stopOnce sync.Once
	wg       sync.WaitGroup
	writeMu  sync.Mutex

	mu            sync.Mutex
	begun         bool
	ended         bool
	writtenBlocks int
	readBlocks    int
	leftover      []string
}

func newTurnJoiner(stdin io.WriteCloser, messages <-chan string) *turnJoiner {
	return &turnJoiner{
		stdin:    stdin,
		messages: messages,
		stop:     make(chan struct{}),
	}
}

func (j *turnJoiner) writePrompt(text string) error {
	j.writeMu.Lock()
	defer j.writeMu.Unlock()
	return writeUserLine(j.stdin, text)
}

func (j *turnJoiner) onReplay(blocks int) {
	if blocks <= 0 {
		return
	}
	j.mu.Lock()
	defer j.mu.Unlock()
	if !j.begun {
		j.begun = true
		j.readBlocks += blocks - 1
		if j.messages != nil && !j.ended {
			j.wg.Add(1)
			go j.forwardLoop()
		}
		return
	}
	j.readBlocks += blocks
}

func (j *turnJoiner) forwardLoop() {
	defer j.wg.Done()
	for {
		select {
		case <-j.stop:
			return
		default:
		}
		select {
		case <-j.stop:
			return
		case msg, ok := <-j.messages:
			if !ok || !j.sendJoined(msg) {
				return
			}
		}
	}
}

func (j *turnJoiner) sendJoined(text string) bool {
	text = strings.TrimSpace(text)
	if text == "" {
		return true
	}
	j.mu.Lock()
	if j.ended {
		j.leftover = append(j.leftover, text)
		j.mu.Unlock()
		return false
	}
	j.mu.Unlock()

	j.writeMu.Lock()
	writeErr := writeUserLine(j.stdin, text)
	j.writeMu.Unlock()

	j.mu.Lock()
	defer j.mu.Unlock()
	if writeErr != nil || j.ended {
		if writeErr != nil {
			j.ended = true
			j.leftover = append(j.leftover, text)
		}
		return false
	}
	j.writtenBlocks++
	return true
}

func (j *turnJoiner) canFinish() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.readBlocks < j.writtenBlocks {
		return false
	}
	j.ended = true
	j.stopOnce.Do(func() { close(j.stop) })
	return true
}

func (j *turnJoiner) close() {
	j.mu.Lock()
	j.ended = true
	j.mu.Unlock()
	j.stopOnce.Do(func() { close(j.stop) })
	_ = j.stdin.Close()
	j.wg.Wait()
}

func (j *turnJoiner) leftovers() []string {
	j.mu.Lock()
	defer j.mu.Unlock()
	return append([]string(nil), j.leftover...)
}

func writeUserLine(w io.Writer, text string) error {
	var line userInputLine
	line.Type = "user"
	line.Message.Role = "user"
	line.Message.Content = []userContentBlock{{Type: "text", Text: text}}
	raw, err := json.Marshal(line)
	if err != nil {
		return err
	}
	_, err = w.Write(append(raw, '\n'))
	return err
}
