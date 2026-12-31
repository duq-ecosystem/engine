package antigravity

import (
	"cmp"
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"github.com/coder/acp-go-sdk"

	"github.com/duq-ecosystem/engine"
)

const maxSpawnedWorkerLabels = 16

func (c *turnClient) bindSubagentLocked(childSID acp.SessionId) string {
	if label := c.subagents[childSID]; label != "" {
		return label
	}
	if len(c.pendingSubLabels) > 0 {
		label := c.pendingSubLabels[0]
		c.pendingSubLabels = c.pendingSubLabels[1:]
		c.subagents[childSID] = label
		return label
	}
	return cmp.Or(string(childSID), "subagent")
}

func (c *turnClient) resolveToolScopeLocked(isLead bool, sub string, id acp.ToolCallId) (bool, string) {
	if !isLead {
		return false, sub
	}
	if childSID, ok := splitChildToolCallID(id); ok {
		return false, c.bindSubagentLocked(childSID)
	}
	return true, ""
}

func splitChildToolCallID(id acp.ToolCallId) (acp.SessionId, bool) {
	prefix, rest, ok := strings.Cut(string(id), ":")
	if !ok || rest == "" || !engine.IsUUID(prefix) {
		return "", false
	}
	return acp.SessionId(prefix), true
}

func (c *turnClient) applySubagentUpdateLocked(su *acp.SessionSubagentUpdate) engine.Progress {
	title, _ := su.Title.Value()
	desc, _ := su.Description.Value()
	explicit := engine.Redact(cmp.Or(strings.TrimSpace(title), strings.TrimSpace(desc)), 96)
	var label string
	if explicit != "" {
		if idx := slices.Index(c.pendingSubLabels, explicit); idx >= 0 {
			c.pendingSubLabels = slices.Delete(c.pendingSubLabels, idx, idx+1)
		}
		c.subagents[su.SessionId] = explicit
		label = explicit
	} else {
		label = c.bindSubagentLocked(su.SessionId)
	}
	state := "active"
	if st, ok := su.State.Value(); ok {
		switch {
		case st.Idle != nil:
			state = "idle"
		case st.RequiresAction != nil:
			state = "awaiting input"
		case st.Running != nil:
			state = "running"
		}
	}
	c.subStates[su.SessionId] = state
	return engine.Progress{
		Kind:          "subagent",
		Subagent:      label,
		SubagentState: state,
		Status:        "subagent [" + label + "]: " + state,
	}
}

func (c *turnClient) resolveToolUpdateMetaLocked(sub string, tcu *acp.SessionToolCallUpdate) (string, string) {
	toolName := c.tools[tcu.ToolCallId]
	if name, ok := tcu.Name.Value(); ok && strings.TrimSpace(name) != "" {
		toolName = strings.TrimSpace(name)
		c.tools[tcu.ToolCallId] = toolName
	}
	if sub == "" {
		raw, _ := tcu.RawInput.Value()
		if spawned := c.recordSpawnedSubagentLocked(tcu.ToolCallId, toolName, raw); spawned != "" {
			sub = spawned
		}
		if sub == "" {
			sub = c.toolSubs[tcu.ToolCallId]
		}
	}
	c.bindSpawnedToolOutputLocked(tcu)
	return toolName, sub
}

func (c *turnClient) recordSpawnedSubagentLocked(id acp.ToolCallId, toolName string, raw json.RawMessage) string {
	if existing := c.toolSubs[id]; existing != "" {
		return existing
	}
	label, pending := parseSpawnedSubagents(toolName, raw)
	if label == "" {
		return ""
	}
	if len(pending) > 0 {
		c.toolSubs[id] = label
		c.toolPending[id] = slices.Clone(pending)
		c.pendingSubLabels = append(c.pendingSubLabels, pending...)
	}
	return label
}

type spawnedSessionID struct {
	name string
	sid  acp.SessionId
}

func (c *turnClient) bindSpawnedToolOutputLocked(tcu *acp.SessionToolCallUpdate) {
	labels := c.toolPending[tcu.ToolCallId]
	if len(labels) == 0 {
		return
	}
	found := extractSpawnedSessionIDs(tcu)
	if len(found) == 0 {
		return
	}
	for _, item := range found {
		if len(labels) == 0 {
			break
		}
		idx := matchWorkerLabelIndex(labels, item.name)
		if idx < 0 {
			continue
		}
		chosen := labels[idx]
		labels = slices.Delete(labels, idx, idx+1)
		if pIdx := slices.Index(c.pendingSubLabels, chosen); pIdx >= 0 {
			c.pendingSubLabels = slices.Delete(c.pendingSubLabels, pIdx, pIdx+1)
		}
		c.subagents[item.sid] = chosen
	}
	if len(labels) == 0 {
		delete(c.toolPending, tcu.ToolCallId)
	} else {
		c.toolPending[tcu.ToolCallId] = labels
	}
}

func matchWorkerLabelIndex(labels []string, workerName string) int {
	name := strings.TrimSpace(workerName)
	if name == "" {
		return 0
	}
	for i, lbl := range labels {
		if lbl == name || strings.HasPrefix(lbl, name+" (") {
			return i
		}
	}
	if len(labels) == 1 {
		return 0
	}
	return -1
}

func extractSpawnedSessionIDs(tcu *acp.SessionToolCallUpdate) []spawnedSessionID {
	var out []spawnedSessionID
	seen := make(map[acp.SessionId]struct{})
	add := func(list []spawnedSessionID) {
		for _, it := range list {
			if _, dup := seen[it.sid]; it.sid == "" || dup {
				continue
			}
			seen[it.sid] = struct{}{}
			out = append(out, it)
		}
	}
	if items, ok := tcu.Content.Value(); ok {
		for _, item := range items {
			if item.Session != nil && engine.IsUUID(string(item.Session.SessionId)) {
				add([]spawnedSessionID{{sid: item.Session.SessionId}})
			}
			if item.Content != nil && item.Content.Content.Text != nil {
				add(parseSpawnedOutputText(item.Content.Content.Text.Text))
			}
		}
	}
	if rawOut, ok := tcu.RawOutput.Value(); ok && len(rawOut) > 0 {
		var unquoted string
		if json.Unmarshal(rawOut, &unquoted) == nil {
			add(parseSpawnedOutputText(unquoted))
		} else {
			add(parseSpawnedOutputText(string(rawOut)))
		}
	}
	return out
}

func parseSpawnedOutputText(txt string) []spawnedSessionID {
	trimmed := strings.TrimSpace(txt)
	if trimmed == "" {
		return nil
	}
	var parsed struct {
		Name        string `json:"name"`
		ConvID      string `json:"conversation_id"`
		ConvIDCamel string `json:"conversationId"`
		Workers     []struct {
			Name        string `json:"name"`
			ConvID      string `json:"conversation_id"`
			ConvIDCamel string `json:"conversationId"`
		} `json:"workers"`
	}
	if json.Unmarshal([]byte(trimmed), &parsed) == nil {
		var out []spawnedSessionID
		for _, w := range parsed.Workers {
			if cid := cmp.Or(strings.TrimSpace(w.ConvID), strings.TrimSpace(w.ConvIDCamel)); engine.IsUUID(cid) {
				out = append(out, spawnedSessionID{name: w.Name, sid: acp.SessionId(cid)})
			}
		}
		if cid := cmp.Or(strings.TrimSpace(parsed.ConvID), strings.TrimSpace(parsed.ConvIDCamel)); engine.IsUUID(cid) {
			out = append(out, spawnedSessionID{name: parsed.Name, sid: acp.SessionId(cid)})
		}
		if len(out) > 0 {
			return out
		}
	}
	if cid := findConversationUUID(trimmed); cid != "" {
		return []spawnedSessionID{{sid: acp.SessionId(cid)}}
	}
	return nil
}

func findConversationUUID(txt string) string {
	for _, key := range []string{"conversationId", "conversation_id"} {
		idx := strings.Index(txt, key)
		if idx < 0 {
			continue
		}
		rest := txt[idx+len(key):]
		limit := min(len(rest), 80)
		for i := 0; i+36 <= limit; i++ {
			if engine.IsUUID(rest[i : i+36]) {
				return rest[i : i+36]
			}
		}
	}
	return ""
}

func parseSpawnedSubagents(toolName string, raw json.RawMessage) (string, []string) {
	switch toolName {
	case "invoke_subagent":
		if len(raw) == 0 {
			return "subagent", nil
		}
		label := invokeSubagentLabel(raw)
		return label, []string{label}
	case "swarm":
		return swarmSpawnLabels(raw)
	case "run_workflow":
		if len(raw) == 0 {
			return "workflow", nil
		}
		label := workflowSpawnLabel(raw)
		return label, []string{label}
	default:
		return "", nil
	}
}

func swarmSpawnLabels(raw json.RawMessage) (string, []string) {
	if len(raw) == 0 {
		return "", nil
	}
	var in struct {
		Action string   `json:"action"`
		Name   string   `json:"name"`
		Model  string   `json:"model"`
		N      int      `json:"n"`
		Tasks  []string `json:"tasks"`
	}
	if err := json.Unmarshal(raw, &in); err != nil || !strings.EqualFold(strings.TrimSpace(in.Action), "add") {
		return "", nil
	}
	base := engine.Redact(cmp.Or(strings.TrimSpace(in.Name), "worker"), 48)
	suffix := formatSubagentModelSuffix(in.Model)
	count := max(len(in.Tasks), in.N)
	if count <= 1 {
		label := base + suffix
		return label, []string{label}
	}
	capped := min(count, maxSpawnedWorkerLabels)
	pending := make([]string, 0, capped)
	for i := range capped {
		pending = append(pending, fmt.Sprintf("%s-%d%s", base, i+1, suffix))
	}
	return fmt.Sprintf("%s x%d%s", base, count, suffix), pending
}

func workflowSpawnLabel(raw json.RawMessage) string {
	var in struct {
		Description string `json:"Description"`
		DescAlt     string `json:"description"`
		ScriptPath  string `json:"ScriptPath"`
		ScriptAlt   string `json:"script_path"`
	}
	_ = json.Unmarshal(raw, &in)
	desc := strings.TrimSpace(cmp.Or(in.Description, in.DescAlt))
	if desc != "" {
		return engine.Redact(desc, 48)
	}
	if sp := strings.TrimSpace(cmp.Or(in.ScriptPath, in.ScriptAlt)); sp != "" {
		base := filepath.Base(sp)
		if base != "." && base != "/" {
			return engine.Redact(base, 48)
		}
	}
	return "workflow"
}

func formatSubagentModelSuffix(rawModel string) string {
	model := engine.CleanFlagToken(rawModel)
	if model == "" || strings.EqualFold(model, "inherit") {
		return ""
	}
	return " (" + model + ")"
}

func formatToolUpdateLabel(title, toolName, statusPrefix, sub string, isFailed bool) string {
	label := cmp.Or(title, toolName, "tool")
	if statusPrefix == "" && sub != "" {
		label += " [" + sub + "]"
	}
	if isFailed {
		label += " (failed)"
	}
	return label
}

func invokeSubagentLabel(raw json.RawMessage) string {
	var in struct {
		Role     string `json:"Role"`
		RoleAlt  string `json:"role"`
		TypeName string `json:"TypeName"`
		TypeAlt  string `json:"type_name"`
		Model    string `json:"Model"`
		ModelAlt string `json:"model"`
	}
	if len(raw) > 0 {
		_ = json.Unmarshal(raw, &in)
	}
	label := cmp.Or(
		strings.TrimSpace(in.Role),
		strings.TrimSpace(in.RoleAlt),
		strings.TrimSpace(in.TypeName),
		strings.TrimSpace(in.TypeAlt),
		"subagent",
	)
	return engine.Redact(label, 64) + formatSubagentModelSuffix(cmp.Or(in.Model, in.ModelAlt))
}
