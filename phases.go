package engine

import (
	"sync"
	"time"
)

// PhaseTracker accumulates O(1) disjoint wall-clock phase durations inside a CLI turn:
// SessionInitMs, TTFTMs, ThinkingMs, ToolExecMs, LLMMs, and ExecMs (ThinkingMs + ToolExecMs + LLMMs == ExecMs).
type PhaseTracker struct {
	now func() time.Time

	mu            sync.Mutex
	sessionInitMs int64
	execStart     time.Time
	lastAt        time.Time
	ttftMs        int64
	hasTTFT       bool
	thinking      bool
	openTools     map[string]struct{}
	thinkingDur   time.Duration
	toolDur       time.Duration
	closedExecDur time.Duration
}

// NewPhaseTracker creates a PhaseTracker using nowFn (defaulting to time.Now).
func NewPhaseTracker(nowFn func() time.Time) *PhaseTracker {
	if nowFn == nil {
		nowFn = time.Now
	}
	return &PhaseTracker{
		now:       nowFn,
		openTools: make(map[string]struct{}),
	}
}

// MarkSessionInit records the startup/session initialization duration from start until now.
func (p *PhaseTracker) MarkSessionInit(start time.Time) {
	if p == nil {
		return
	}
	now := p.now()
	p.mu.Lock()
	p.sessionInitMs += max(now.Sub(start).Milliseconds(), 0)
	p.mu.Unlock()
}

// StartExec begins tracking prompt execution time.
func (p *PhaseTracker) StartExec() {
	if p == nil {
		return
	}
	now := p.now()
	p.mu.Lock()
	if p.execStart.IsZero() {
		p.execStart = now
		p.lastAt = now
	}
	p.mu.Unlock()
}

// FinishExec flushes open execution intervals and stops the execution clock.
func (p *PhaseTracker) FinishExec() TurnPhases {
	if p == nil {
		return TurnPhases{}
	}
	now := p.now()
	p.mu.Lock()
	defer p.mu.Unlock()
	p.advanceLocked(now)
	if !p.execStart.IsZero() {
		p.closedExecDur += max(now.Sub(p.execStart), 0)
		p.execStart = time.Time{}
	}
	p.thinking = false
	clear(p.openTools)
	return p.snapshotLocked(now)
}

// SetThinking transitions lead thinking state and records TTFT on first output.
func (p *PhaseTracker) SetThinking(active bool) {
	if p == nil {
		return
	}
	now := p.now()
	p.mu.Lock()
	p.advanceLocked(now)
	if active {
		p.observeTTFTLocked(now)
	}
	p.thinking = active
	p.mu.Unlock()
}

// ToolStarted records the start of an active tool execution (clearing thinking state and recording TTFT).
func (p *PhaseTracker) ToolStarted(callID string) {
	if p == nil {
		return
	}
	now := p.now()
	p.mu.Lock()
	p.advanceLocked(now)
	p.observeTTFTLocked(now)
	p.thinking = false
	if callID != "" {
		p.openTools[callID] = struct{}{}
	}
	p.mu.Unlock()
}

// ToolFinished closes an active tool execution interval by callID (or clears all if callID is empty).
func (p *PhaseTracker) ToolFinished(callID string) {
	if p == nil {
		return
	}
	now := p.now()
	p.mu.Lock()
	p.advanceLocked(now)
	if callID == "" {
		clear(p.openTools)
	} else {
		delete(p.openTools, callID)
	}
	p.mu.Unlock()
}

// ObserveOutput records lead text or plan output, clearing thinking state and latching TTFT.
func (p *PhaseTracker) ObserveOutput() {
	if p == nil {
		return
	}
	now := p.now()
	p.mu.Lock()
	p.advanceLocked(now)
	p.observeTTFTLocked(now)
	p.thinking = false
	p.mu.Unlock()
}

// Snapshot returns a thread-safe copy of the current TurnPhases.
func (p *PhaseTracker) Snapshot() TurnPhases {
	if p == nil {
		return TurnPhases{}
	}
	now := p.now()
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.snapshotLocked(now)
}

func (p *PhaseTracker) observeTTFTLocked(now time.Time) {
	if !p.hasTTFT && !p.execStart.IsZero() {
		p.ttftMs = max(now.Sub(p.execStart).Milliseconds(), 0)
		p.hasTTFT = true
	}
}

func (p *PhaseTracker) advanceLocked(now time.Time) {
	if p.execStart.IsZero() || p.lastAt.IsZero() {
		return
	}
	delta := now.Sub(p.lastAt)
	if delta <= 0 {
		p.lastAt = now
		return
	}
	switch {
	case p.thinking:
		p.thinkingDur += delta
	case len(p.openTools) > 0:
		p.toolDur += delta
	}
	p.lastAt = now
}

func (p *PhaseTracker) snapshotLocked(now time.Time) TurnPhases {
	execDur := p.closedExecDur
	thinkDur := p.thinkingDur
	toolDur := p.toolDur
	if !p.execStart.IsZero() {
		execDur += max(now.Sub(p.execStart), 0)
		if !p.lastAt.IsZero() {
			if delta := now.Sub(p.lastAt); delta > 0 {
				switch {
				case p.thinking:
					thinkDur += delta
				case len(p.openTools) > 0:
					toolDur += delta
				}
			}
		}
	}
	execMs := max(execDur.Milliseconds(), 0)
	thinkMs := min(max(thinkDur.Milliseconds(), 0), execMs)
	toolMs := min(max(toolDur.Milliseconds(), 0), max(execMs-thinkMs, 0))
	llmMs := max(execMs-thinkMs-toolMs, 0)
	return TurnPhases{
		SessionInitMs: p.sessionInitMs,
		TTFTMs:        p.ttftMs,
		HasTTFT:       p.hasTTFT,
		ThinkingMs:    thinkMs,
		ToolExecMs:    toolMs,
		LLMMs:         llmMs,
		ExecMs:        execMs,
	}
}
