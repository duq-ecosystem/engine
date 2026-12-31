package engine_test

import (
	"testing"
	"time"

	"github.com/duq-ecosystem/engine"
)

func TestUsageHelpers(t *testing.T) {
	var zero engine.Usage
	if !zero.IsZero() {
		t.Fatal("zero usage should report IsZero")
	}
	a := engine.Usage{InputTokens: 10, OutputTokens: 5, CacheReadTokens: 20, ThoughtTokens: 3}
	b := engine.Usage{InputTokens: 4, OutputTokens: 8, CacheWriteTokens: 7}
	sum := a.Add(b)
	if sum.InputTokens != 14 || sum.OutputTokens != 13 || sum.CacheReadTokens != 20 || sum.CacheWriteTokens != 7 || sum.ThoughtTokens != 3 {
		t.Fatalf("Add = %+v", sum)
	}
	mx := a.Max(b)
	if mx.InputTokens != 10 || mx.OutputTokens != 8 || mx.CacheWriteTokens != 7 {
		t.Fatalf("Max = %+v", mx)
	}
}

func TestCleanFlagTokenRedactAndUUID(t *testing.T) {
	if got := engine.CleanFlagToken("gemini-4-neon-high"); got != "gemini-4-neon-high" {
		t.Fatalf("CleanFlagToken = %q", got)
	}
	if got := engine.CleanFlagToken("--evil"); got != "" {
		t.Fatalf("flag injection not rejected: %q", got)
	}
	redacted := engine.Redact("Authorization: Bearer supersecret123456 token=abc123456789", 0)
	if redacted == "" || redacted == "Authorization: Bearer supersecret123456 token=abc123456789" {
		t.Fatalf("Redact did not strip secrets: %q", redacted)
	}
	if !engine.IsUUID("01a2cae2-b928-7bcd-adb4-13037a667435") {
		t.Fatal("expected valid UUID")
	}
	if engine.IsUUID("not-a-uuid") {
		t.Fatal("expected invalid UUID")
	}
}

func TestPhaseTracker(t *testing.T) {
	now := time.Unix(1000, 0)
	pt := engine.NewPhaseTracker(func() time.Time { return now })
	pt.MarkSessionInit(now.Add(-50 * time.Millisecond))
	pt.StartExec()
	now = now.Add(20 * time.Millisecond)
	pt.SetThinking(true)
	now = now.Add(30 * time.Millisecond)
	pt.ToolStarted("c1")
	now = now.Add(40 * time.Millisecond)
	pt.ToolFinished("c1")
	now = now.Add(10 * time.Millisecond)
	ph := pt.FinishExec()
	if ph.SessionInitMs != 50 || ph.TTFTMs != 20 || ph.ThinkingMs != 30 || ph.ToolExecMs != 40 || ph.LLMMs != 30 || ph.ExecMs != 100 {
		t.Fatalf("phases = %+v", ph)
	}
}
