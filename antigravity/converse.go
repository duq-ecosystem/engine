package antigravity

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/coder/acp-go-sdk"

	"github.com/duq-ecosystem/engine"
)

const failureMark = "⚠"

func supportsLiveSteer(info *acp.Implementation) bool {
	if info == nil {
		return false
	}
	ver := strings.TrimPrefix(strings.TrimSpace(info.Version), "v")
	var major, minor, patch int
	if _, err := fmt.Sscanf(ver, "%d.%d.%d", &major, &minor, &patch); err != nil {
		return false
	}
	return slices.Compare([]int{major, minor, patch}, []int{1, 5, 31}) >= 0
}

func connAlive(conn *acp.ClientSideConnection) bool {
	if conn == nil {
		return false
	}
	select {
	case <-conn.Done():
		return false
	default:
		return true
	}
}

func formatACPError(prefix string, err error, conn *acp.ClientSideConnection, stderr string) error {
	base := unwrapACPError(err)
	msg := engine.Redact(base.Error(), 1024)
	if msg != base.Error() {
		base = errors.New(msg)
	}
	if !connAlive(conn) && !strings.Contains(strings.ToLower(base.Error()), "connection closed") {
		base = fmt.Errorf("connection closed: %w", base)
	}
	stderr = engine.Redact(strings.TrimSpace(stderr), 1024)
	if stderr != "" && !strings.Contains(base.Error(), stderr) {
		return fmt.Errorf("%s: %w (stderr: %s)", prefix, base, stderr)
	}
	return fmt.Errorf("%s: %w", prefix, base)
}

func unwrapACPError(err error) error {
	var reqErr *acp.RequestError
	if errors.As(err, &reqErr) {
		if len(reqErr.Data) > 0 {
			return fmt.Errorf("%s: %s", reqErr.Message, engine.Redact(string(reqErr.Data), 512))
		}
		return errors.New(engine.Redact(reqErr.Message, 512))
	}
	return err
}

func validatePromptResponse(resp acp.PromptResponse, lastChunk string) error {
	switch resp.StopReason {
	case acp.StopReasonRefusal:
		return errors.New("agy acp refused the prompt")
	case acp.StopReasonMaxTokens:
		return errors.New("agy acp stopped at max tokens")
	}
	trimmed := strings.TrimSpace(lastChunk)
	if resp.Usage == nil && strings.HasPrefix(trimmed, failureMark) {
		return fmt.Errorf("agy acp model failure: %s", engine.Redact(trimmed, 512))
	}
	return nil
}

func runPrompts(
	ctx context.Context,
	conn *acp.ClientSideConnection,
	client *turnClient,
	sessionID string,
	req engine.TurnRequest,
	steered bool,
) ([]string, error) {
	var deferred []string
	var err error
	if steered && req.Joining != nil {
		deferred, err = converseSteered(ctx, conn, client, sessionID, req.Prompt, req.Joining)
	} else {
		client.beginPromptSegment(0)
		resp, pErr := conn.Prompt(ctx, acp.PromptRequest{
			SessionId: acp.SessionId(sessionID),
			Prompt:    []acp.ContentBlock{acp.TextBlock(req.Prompt)},
		})
		if pErr != nil {
			return nil, pErr
		}
		client.recordPromptUsage(0, resp.Usage)
		err = validatePromptResponse(resp, client.takeSegmentText(0))
	}
	if err != nil {
		return deferred, err
	}
	return drainJoiningSequential(ctx, conn, client, sessionID, deferred, req.Joining)
}

type answeredPrompt struct {
	n    int
	text string
	resp acp.PromptResponse
	err  error
}

type steerState struct {
	open      int
	laterSent bool
	prev      *acp.PromptResponse
	early     *answeredPrompt
	deferred  []string
}

func converseSteered(
	ctx context.Context,
	conn *acp.ClientSideConnection,
	client *turnClient,
	sessionID, initialPrompt string,
	joining <-chan string,
) ([]string, error) {
	pCtx, cancel := context.WithCancel(ctx)
	var sending sync.WaitGroup
	defer sending.Wait()
	defer cancel()

	answers := make(chan answeredPrompt, 4)
	send := func(n int, text string) {
		client.beginPromptSegment(n)
		sending.Go(func() {
			resp, err := conn.Prompt(pCtx, acp.PromptRequest{
				SessionId: acp.SessionId(sessionID),
				Prompt:    []acp.ContentBlock{acp.TextBlock(text)},
			})
			answers <- answeredPrompt{n: n, text: text, resp: resp, err: err}
		})
	}

	clearWork(client.work)
	send(0, initialPrompt)

	var st steerState
	var work <-chan struct{} = client.work
	var next <-chan string

	for {
		select {
		case <-work:
			work, next = nil, joining
		case raw, ok := <-next:
			if !ok {
				joining, next = nil, nil
				continue
			}
			msg := strings.TrimSpace(raw)
			if msg == "" {
				continue
			}
			next = nil
			st.laterSent = true
			client.markBreak()
			clearWork(client.work)
			send(st.open+1, msg)
		case ans := <-answers:
			done, err := handleSteeredAnswer(conn, client, &st, ans, &joining, &work)
			if done || err != nil {
				return st.deferred, err
			}
		}
	}
}

func handleSteeredAnswer(
	conn *acp.ClientSideConnection,
	client *turnClient,
	st *steerState,
	ans answeredPrompt,
	joining *<-chan string,
	work *<-chan struct{},
) (bool, error) {
	if ans.n != st.open {
		if ans.err != nil {
			st.laterSent = false
			*joining = nil
			st.deferred = append(st.deferred, ans.text)
		} else {
			cp := ans
			st.early = &cp
		}
		return false, nil
	}
	if !st.laterSent {
		if ans.err != nil {
			return false, ans.err
		}
		client.recordPromptUsage(ans.n, ans.resp.Usage)
		return true, validatePromptResponse(ans.resp, client.takeSegmentText(ans.n))
	}
	if ans.err != nil {
		if st.prev == nil || !connAlive(conn) {
			return false, ans.err
		}
	} else {
		client.recordPromptUsage(ans.n, ans.resp.Usage)
		if vErr := validatePromptResponse(ans.resp, client.takeSegmentText(ans.n)); vErr != nil {
			return false, vErr
		}
		cpResp := ans.resp
		st.prev = &cpResp
	}
	if st.early != nil {
		early := st.early
		st.early = nil
		st.open++
		st.laterSent = false
		client.recordPromptUsage(early.n, early.resp.Usage)
		return true, validatePromptResponse(early.resp, client.takeSegmentText(early.n))
	}
	st.open++
	st.laterSent = false
	*work = client.work
	return false, nil
}

func drainJoiningSequential(
	ctx context.Context,
	conn *acp.ClientSideConnection,
	client *turnClient,
	sessionID string,
	deferred []string,
	joining <-chan string,
) ([]string, error) {
	for i, msg := range deferred {
		if err := sendSequentialJoined(ctx, conn, client, sessionID, msg); err != nil {
			return deferred[i:], err
		}
	}
	for joining != nil {
		select {
		case raw, ok := <-joining:
			if !ok {
				joining = nil
				continue
			}
			msg := strings.TrimSpace(raw)
			if msg == "" {
				continue
			}
			if err := sendSequentialJoined(ctx, conn, client, sessionID, msg); err != nil {
				return []string{msg}, err
			}
		default:
			return nil, nil
		}
	}
	return nil, nil
}

func sendSequentialJoined(
	ctx context.Context,
	conn *acp.ClientSideConnection,
	client *turnClient,
	sessionID, msg string,
) error {
	segIdx := client.nextPromptSegment()
	client.markBreak()
	resp, err := conn.Prompt(ctx, acp.PromptRequest{
		SessionId: acp.SessionId(sessionID),
		Prompt:    []acp.ContentBlock{acp.TextBlock(msg)},
	})
	if err != nil {
		return err
	}
	client.recordPromptUsage(segIdx, resp.Usage)
	return validatePromptResponse(resp, client.takeSegmentText(segIdx))
}

func clearWork(ch <-chan struct{}) {
	select {
	case <-ch:
	default:
	}
}

type turnClient struct {
	mu               sync.Mutex
	session          acp.SessionId
	phases           *engine.PhaseTracker
	activePrompt     int
	nextPrompt       int
	pendingSubLabels []string
	subagents        map[acp.SessionId]string
	subStates        map[acp.SessionId]string
	tools            map[acp.ToolCallId]string
	toolSubs         map[acp.ToolCallId]string
	toolPending      map[acp.ToolCallId][]string
	toolEmitted      map[acp.ToolCallId]string
	compactions      map[string]struct{}
	leadSegments     map[int]usageSegment
	childSegments    map[acp.SessionId]*usageSegment
	contextUsed      int64
	contextSize      int64
	text             strings.Builder
	segments         map[int]*strings.Builder
	needBreak        bool
	work             chan struct{}
	onProgress       func(engine.Progress)
}

func newTurnClient(onProgress func(engine.Progress), phases *engine.PhaseTracker) *turnClient {
	return &turnClient{
		phases:        phases,
		subagents:     make(map[acp.SessionId]string),
		subStates:     make(map[acp.SessionId]string),
		tools:         make(map[acp.ToolCallId]string),
		toolSubs:      make(map[acp.ToolCallId]string),
		toolPending:   make(map[acp.ToolCallId][]string),
		toolEmitted:   make(map[acp.ToolCallId]string),
		compactions:   make(map[string]struct{}),
		leadSegments:  make(map[int]usageSegment),
		childSegments: make(map[acp.SessionId]*usageSegment),
		segments:      make(map[int]*strings.Builder),
		work:          make(chan struct{}, 1),
		onProgress:    onProgress,
	}
}

func (c *turnClient) setSession(id string) {
	c.mu.Lock()
	c.session = acp.SessionId(id)
	c.mu.Unlock()
}

func (c *turnClient) beginPromptSegment(n int) {
	c.mu.Lock()
	c.activePrompt = n
	if n >= c.nextPrompt {
		c.nextPrompt = n + 1
	}
	c.mu.Unlock()
}

func (c *turnClient) nextPromptSegment() int {
	c.mu.Lock()
	n := c.nextPrompt
	c.activePrompt = n
	c.nextPrompt = n + 1
	c.mu.Unlock()
	return n
}

func (c *turnClient) markBreak() {
	c.mu.Lock()
	if c.text.Len() > 0 {
		c.needBreak = true
	}
	c.mu.Unlock()
}

func (c *turnClient) takeSegmentText(n int) string {
	c.mu.Lock()
	defer c.mu.Unlock()
	sb := c.segments[n]
	if sb == nil {
		return ""
	}
	seg := sb.String()
	delete(c.segments, n)
	return seg
}

func (c *turnClient) signalWorkLocked() {
	select {
	case c.work <- struct{}{}:
	default:
	}
}

func (c *turnClient) SessionUpdate(_ context.Context, params acp.SessionNotification) error {
	c.mu.Lock()
	if c.session == "" {
		c.mu.Unlock()
		return nil
	}
	isLead := params.SessionId == c.session
	c.signalWorkLocked()
	progress := c.applyUpdateLocked(params.SessionId, isLead, params.Update)
	if progress.TextDelta != "" || progress.Status != "" || progress.Usage != nil || progress.ContextUsed > 0 {
		ph := c.phases.Snapshot()
		progress.Phases = &ph
	}
	cb := c.onProgress
	c.mu.Unlock()
	if cb != nil && (progress.TextDelta != "" || progress.Status != "" || progress.Usage != nil || progress.ContextUsed > 0) {
		cb(progress)
	}
	return nil
}

func (c *turnClient) applyUpdateLocked(sid acp.SessionId, isLead bool, u acp.SessionUpdate) engine.Progress {
	if u.UsageUpdate != nil {
		return c.applyUsageUpdateLocked(sid, isLead, u.UsageUpdate)
	}
	sub := ""
	if !isLead {
		sub = c.bindSubagentLocked(sid)
	}
	switch {
	case u.AgentMessageChunk != nil && u.AgentMessageChunk.Content.Text != nil:
		if !isLead {
			return engine.Progress{}
		}
		c.phases.ObserveOutput()
		return c.appendTextLocked(u.AgentMessageChunk.Content.Text.Text)
	case u.AgentThoughtChunk != nil:
		if isLead {
			c.phases.SetThinking(true)
		}
		return engine.Progress{Kind: "thinking", Subagent: sub, Status: prefixACPSub(sub, "thinking")}
	case u.SubagentUpdate != nil:
		return c.applySubagentUpdateLocked(u.SubagentUpdate)
	case u.ToolCall != nil:
		isLeadTool, toolSub := c.resolveToolScopeLocked(isLead, sub, u.ToolCall.ToolCallId)
		return c.applyToolCallLocked(isLeadTool, toolSub, u.ToolCall)
	case u.ToolCallUpdate != nil:
		isLeadTool, toolSub := c.resolveToolScopeLocked(isLead, sub, u.ToolCallUpdate.ToolCallId)
		return c.applyToolCallUpdateLocked(isLeadTool, toolSub, u.ToolCallUpdate)
	default:
		return c.applyMetaUpdateLocked(sid, isLead, sub, u)
	}
}

func (c *turnClient) applyMetaUpdateLocked(sid acp.SessionId, isLead bool, sub string, u acp.SessionUpdate) engine.Progress {
	switch {
	case u.Plan != nil:
		if isLead {
			c.phases.ObserveOutput()
		}
		return applyPlanUpdate(sub, u.Plan)
	case u.CompactionUpdate != nil:
		if isLead {
			c.phases.ObserveOutput()
		}
		return c.applyCompactionLocked(sid, sub, u.CompactionUpdate)
	default:
		return engine.Progress{}
	}
}

func (c *turnClient) applyCompactionLocked(sid acp.SessionId, sub string, cu *acp.SessionCompactionUpdate) engine.Progress {
	cid := strings.TrimSpace(string(cu.CompactionId))
	st := strings.ToLower(strings.TrimSpace(string(cu.Status)))
	if cid != "" && st != "" && st != "completed" {
		return engine.Progress{}
	}
	key := string(sid) + ":" + cid
	if cid != "" {
		if _, dup := c.compactions[key]; dup {
			return engine.Progress{}
		}
		c.compactions[key] = struct{}{}
	}
	return engine.Progress{
		Kind:         "compaction",
		Subagent:     sub,
		CompactionID: key,
		Status:       prefixACPSub(sub, "compacting context"),
	}
}

func (c *turnClient) applyToolCallLocked(isLead bool, sub string, tc *acp.SessionUpdateToolCall) engine.Progress {
	if isLead {
		if c.text.Len() > 0 {
			c.needBreak = true
		}
		if tc.Status != acp.ToolCallStatusPending {
			c.phases.ToolStarted(string(tc.ToolCallId))
		} else {
			c.phases.ObserveOutput()
		}
	}
	toolName := ""
	if tc.Name != nil {
		toolName = strings.TrimSpace(*tc.Name)
	}
	title := engine.Redact(strings.TrimSpace(tc.Title), 160)
	label := cmp.Or(title, toolName, "tool")
	normTool := cmp.Or(toolName, "tool")
	c.tools[tc.ToolCallId] = normTool
	statusPrefix := sub
	if sub == "" {
		if spawned := c.recordSpawnedSubagentLocked(tc.ToolCallId, toolName, tc.RawInput); spawned != "" {
			sub = spawned
			label += " [" + spawned + "]"
		}
	}
	status := prefixACPSub(statusPrefix, "tool: "+label)
	c.toolEmitted[tc.ToolCallId] = status
	if tc.Status == acp.ToolCallStatusCompleted || tc.Status == acp.ToolCallStatusFailed {
		if isLead {
			c.phases.ToolFinished(string(tc.ToolCallId))
		}
	}
	return engine.Progress{
		Kind:       "tool",
		Tool:       normTool,
		ToolCallID: string(tc.ToolCallId),
		Subagent:   sub,
		IsError:    tc.Status == acp.ToolCallStatusFailed,
		Status:     status,
	}
}

func (c *turnClient) applyToolCallUpdateLocked(isLead bool, sub string, tcu *acp.SessionToolCallUpdate) engine.Progress {
	if isLead && c.text.Len() > 0 {
		c.needBreak = true
	}
	statusPrefix := sub
	toolName, sub := c.resolveToolUpdateMetaLocked(sub, tcu)

	st, hasStatus := tcu.Status.Value()
	isFailed := hasStatus && st == acp.ToolCallStatusFailed
	if isLead && hasStatus {
		switch st {
		case acp.ToolCallStatusInProgress:
			c.phases.ToolStarted(string(tcu.ToolCallId))
		case acp.ToolCallStatusCompleted, acp.ToolCallStatusFailed:
			c.phases.ToolFinished(string(tcu.ToolCallId))
		}
	}

	title, hasTitle := tcu.Title.Value()
	cleanTitle := engine.Redact(strings.TrimSpace(title), 160)
	if !isFailed && (!hasTitle || cleanTitle == "") {
		return engine.Progress{}
	}
	label := formatToolUpdateLabel(cleanTitle, toolName, statusPrefix, sub, isFailed)
	status := prefixACPSub(statusPrefix, "tool: "+label)
	if !isFailed && c.toolEmitted[tcu.ToolCallId] == status {
		return engine.Progress{}
	}
	c.toolEmitted[tcu.ToolCallId] = status
	return engine.Progress{
		Kind:       "tool",
		Tool:       cmp.Or(toolName, "tool"),
		ToolCallID: string(tcu.ToolCallId),
		Subagent:   sub,
		IsError:    isFailed,
		Status:     status,
	}
}

func applyPlanUpdate(sub string, plan *acp.SessionUpdatePlan) engine.Progress {
	if len(plan.Entries) == 0 {
		return engine.Progress{}
	}
	done := 0
	active := ""
	for _, e := range plan.Entries {
		if e.Status == acp.PlanEntryStatusCompleted {
			done++
		} else if active == "" && e.Status == acp.PlanEntryStatusInProgress {
			active = strings.TrimSpace(e.Content)
		}
	}
	if active == "" {
		active = strings.TrimSpace(plan.Entries[0].Content)
	}
	active = engine.Redact(active, 160)
	status := fmt.Sprintf("plan (%d/%d): %s", done, len(plan.Entries), active)
	return engine.Progress{Kind: "plan", Subagent: sub, Status: prefixACPSub(sub, status)}
}

func prefixACPSub(sub, status string) string {
	if sub == "" {
		return status
	}
	return "subagent [" + sub + "]: " + status
}

func (c *turnClient) appendTextLocked(delta string) engine.Progress {
	if delta == "" {
		return engine.Progress{}
	}
	sb := c.segments[c.activePrompt]
	if sb == nil {
		sb = &strings.Builder{}
		c.segments[c.activePrompt] = sb
	}
	if c.needBreak {
		sb.Reset()
		sb.WriteString(delta)
		delta = "\n\n" + delta
		c.needBreak = false
	} else {
		sb.WriteString(delta)
	}
	c.text.WriteString(delta)
	return engine.Progress{TextDelta: delta}
}

// RequestPermission automatically approves lead and subagent tool calls during the active turn.
func (c *turnClient) RequestPermission(_ context.Context, params acp.RequestPermissionRequest) (acp.RequestPermissionResponse, error) {
	c.mu.Lock()
	c.signalWorkLocked()
	_, isChildTool := splitChildToolCallID(params.ToolCall.ToolCallId)
	if params.SessionId == c.session && !isChildTool && c.text.Len() > 0 {
		c.needBreak = true
	}
	c.mu.Unlock()

	for _, want := range []acp.PermissionOptionKind{acp.PermissionOptionKindAllowOnce, acp.PermissionOptionKindAllowAlways} {
		for _, opt := range params.Options {
			if opt.Kind == want {
				return acp.RequestPermissionResponse{
					Outcome: acp.NewRequestPermissionOutcomeSelected(opt.OptionId),
				}, nil
			}
		}
	}
	if len(params.Options) > 0 {
		return acp.RequestPermissionResponse{
			Outcome: acp.NewRequestPermissionOutcomeSelected(params.Options[0].OptionId),
		}, nil
	}
	return acp.RequestPermissionResponse{}, acp.NewInvalidParams(map[string]any{"error": "no permission options offered"})
}

var errUnsupportedCapability = errors.New("client capability not supported")

func (*turnClient) ReadTextFile(context.Context, acp.ReadTextFileRequest) (acp.ReadTextFileResponse, error) {
	return acp.ReadTextFileResponse{}, errUnsupportedCapability
}

func (*turnClient) WriteTextFile(context.Context, acp.WriteTextFileRequest) (acp.WriteTextFileResponse, error) {
	return acp.WriteTextFileResponse{}, errUnsupportedCapability
}

func (*turnClient) CreateTerminal(context.Context, acp.CreateTerminalRequest) (acp.CreateTerminalResponse, error) {
	return acp.CreateTerminalResponse{}, errUnsupportedCapability
}

func (*turnClient) KillTerminal(context.Context, acp.KillTerminalRequest) (acp.KillTerminalResponse, error) {
	return acp.KillTerminalResponse{}, errUnsupportedCapability
}

func (*turnClient) TerminalOutput(context.Context, acp.TerminalOutputRequest) (acp.TerminalOutputResponse, error) {
	return acp.TerminalOutputResponse{}, errUnsupportedCapability
}

func (*turnClient) ReleaseTerminal(context.Context, acp.ReleaseTerminalRequest) (acp.ReleaseTerminalResponse, error) {
	return acp.ReleaseTerminalResponse{}, errUnsupportedCapability
}

func (*turnClient) WaitForTerminalExit(context.Context, acp.WaitForTerminalExitRequest) (acp.WaitForTerminalExitResponse, error) {
	return acp.WaitForTerminalExitResponse{}, errUnsupportedCapability
}

func (*turnClient) CreateElicitation(context.Context, acp.CreateElicitationRequest) (acp.CreateElicitationResponse, error) {
	return acp.CreateElicitationResponse{}, errUnsupportedCapability
}

func (*turnClient) CompleteElicitation(context.Context, acp.CompleteElicitationNotification) error {
	return errUnsupportedCapability
}
