package antigravity

import (
	"cmp"
	"slices"

	"github.com/coder/acp-go-sdk"

	"github.com/duq-ecosystem/engine"
)

type usageSegment struct {
	committed engine.Usage
	active    engine.Usage
}

func (s *usageSegment) observe(u engine.Usage) {
	if u.InputTokens < s.active.InputTokens || u.OutputTokens < s.active.OutputTokens || u.CacheReadTokens < s.active.CacheReadTokens {
		s.committed = s.committed.Add(s.active)
		s.active = u
		return
	}
	s.active = s.active.Max(u)
}

func (s *usageSegment) reconcileFinal(u engine.Usage) {
	s.active = s.active.Max(u)
}

func (s usageSegment) total() engine.Usage {
	return s.committed.Add(s.active)
}

func acpToUsage(u *acp.Usage) engine.Usage {
	if u == nil {
		return engine.Usage{}
	}
	var cacheRead, cacheWrite, thought int64
	if u.CachedReadTokens != nil {
		cacheRead = *u.CachedReadTokens
	}
	if u.CachedWriteTokens != nil {
		cacheWrite = *u.CachedWriteTokens
	}
	if u.ThoughtTokens != nil {
		thought = *u.ThoughtTokens
	}
	return engine.Usage{
		InputTokens:      u.InputTokens,
		OutputTokens:     u.OutputTokens,
		CacheReadTokens:  cacheRead,
		CacheWriteTokens: cacheWrite,
		ThoughtTokens:    thought,
	}
}

func (c *turnClient) recordPromptUsage(promptIdx int, u *acp.Usage) {
	if u == nil {
		return
	}
	c.mu.Lock()
	seg := c.leadSegments[promptIdx]
	seg.reconcileFinal(acpToUsage(u))
	c.leadSegments[promptIdx] = seg
	total, lead, workers := c.usageBreakdownLocked()
	ctxUsed, ctxSize := c.contextUsed, c.contextSize
	ph := c.phases.Snapshot()
	cb := c.onProgress
	c.mu.Unlock()
	if cb != nil && !total.IsZero() {
		cb(engine.Progress{
			Kind:        "usage",
			Usage:       &total,
			LeadUsage:   &lead,
			Workers:     workers,
			ContextUsed: ctxUsed,
			ContextSize: ctxSize,
			Phases:      &ph,
		})
	}
}

func (c *turnClient) applyUsageUpdateLocked(sid acp.SessionId, isLead bool, uu *acp.SessionUsageUpdate) engine.Progress {
	if isLead {
		if uu.Used > 0 {
			c.contextUsed = uu.Used
		}
		if uu.Size > 0 {
			c.contextSize = uu.Size
		}
	}
	if uu.Meta["antigravity"] != nil {
		var reported struct {
			TurnUsage *acp.Usage `json:"turnUsage"`
		}
		if err := uu.Meta.Get("antigravity", &reported); err == nil && reported.TurnUsage != nil {
			tu := acpToUsage(reported.TurnUsage)
			if isLead {
				seg := c.leadSegments[c.activePrompt]
				seg.observe(tu)
				c.leadSegments[c.activePrompt] = seg
			} else {
				seg := c.childSegments[sid]
				if seg == nil {
					seg = &usageSegment{}
					c.childSegments[sid] = seg
				}
				seg.observe(tu)
			}
			total, lead, workers := c.usageBreakdownLocked()
			return engine.Progress{
				Kind:        "usage",
				Usage:       &total,
				LeadUsage:   &lead,
				Workers:     workers,
				ContextUsed: c.contextUsed,
				ContextSize: c.contextSize,
			}
		}
		return engine.Progress{}
	}
	if isLead && (c.contextUsed > 0 || c.contextSize > 0) {
		return engine.Progress{
			Kind:        "usage",
			ContextUsed: c.contextUsed,
			ContextSize: c.contextSize,
		}
	}
	return engine.Progress{}
}

func (c *turnClient) usageBreakdownLocked() (engine.Usage, engine.Usage, []engine.WorkerUsage) {
	var lead engine.Usage
	for _, seg := range c.leadSegments {
		lead = lead.Add(seg.total())
	}
	total := lead
	seen := make(map[acp.SessionId]struct{}, len(c.childSegments)+len(c.subagents))
	for sid := range c.childSegments {
		seen[sid] = struct{}{}
	}
	for sid := range c.subagents {
		seen[sid] = struct{}{}
	}
	workers := make([]engine.WorkerUsage, 0, len(seen))
	for sid := range seen {
		var wu engine.Usage
		if seg := c.childSegments[sid]; seg != nil {
			wu = seg.total()
			total = total.Add(wu)
		}
		label := cmp.Or(c.subagents[sid], string(sid))
		status := cmp.Or(c.subStates[sid], "running")
		workers = append(workers, engine.WorkerUsage{
			ID:     string(sid),
			Label:  label,
			Status: status,
			Usage:  wu,
		})
	}
	slices.SortFunc(workers, func(a, b engine.WorkerUsage) int {
		return cmp.Or(cmp.Compare(a.Label, b.Label), cmp.Compare(a.ID, b.ID))
	})
	return total, lead, workers
}

func (c *turnClient) buildResult(sessionID, sessionStatus string, retries int, unconsumed []string) engine.TurnResult {
	c.mu.Lock()
	defer c.mu.Unlock()
	total, lead, workers := c.usageBreakdownLocked()
	for i := range workers {
		if workers[i].Status == "running" || workers[i].Status == "active" {
			workers[i].Status = "completed"
		}
	}
	return engine.TurnResult{
		Text:          c.text.String(),
		SessionID:     sessionID,
		SessionStatus: sessionStatus,
		Retries:       retries,
		Usage:         total,
		LeadUsage:     lead,
		Workers:       workers,
		ContextUsed:   c.contextUsed,
		ContextSize:   c.contextSize,
		Phases:        c.phases.Snapshot(),
		Unconsumed:    unconsumed,
	}
}
