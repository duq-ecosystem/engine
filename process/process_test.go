package process_test

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/duq-ecosystem/engine/process"
)

func TestRunCapturesIOAndReapsGrandchildGroupOnExit(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	fifo := filepath.Join(dir, "grandchild.fifo")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Fatalf("Mkfifo: %v", err)
	}
	fifoR, err := os.OpenFile(fifo, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		t.Fatalf("OpenFile(fifoR): %v", err)
	}
	t.Cleanup(func() { _ = fifoR.Close() })
	if err := syscall.SetNonblock(int(fifoR.Fd()), false); err != nil {
		t.Fatalf("SetNonblock: %v", err)
	}

	script := filepath.Join(dir, "job.sh")
	// The background sleep inherits stdout AND holds fifo open for writing;
	// if process.Run did not kill the process group on leader exit, io.Copy(stdout) and fifoR would hang for 30s.
	body := "#!/usr/bin/env bash\nset -euo pipefail\nsleep 30 >" + fifo + " &\ncat\necho err-line >&2\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	res, err := process.Run(t.Context(), process.Spec{
		Path:  "bash",
		Args:  []string{script},
		Dir:   dir,
		Stdin: "hello-swarm",
	})
	if err != nil {
		t.Fatalf("process.Run: %v", err)
	}
	if strings.TrimSpace(res.Stdout) != "hello-swarm" {
		t.Fatalf("Stdout = %q, want hello-swarm", res.Stdout)
	}
	if strings.TrimSpace(res.Stderr) != "err-line" {
		t.Fatalf("Stderr = %q, want err-line", res.Stderr)
	}
	if data, err := io.ReadAll(fifoR); err != nil || len(data) != 0 {
		t.Fatalf("fifo read = (%q, %v), want immediate EOF after grandchild group kill", data, err)
	}
}

func TestStartKillsEntireProcessGroupOnContextCancel(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	fifo := filepath.Join(dir, "hang.fifo")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Fatalf("Mkfifo: %v", err)
	}
	fifoR, err := os.OpenFile(fifo, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		t.Fatalf("OpenFile(fifoR): %v", err)
	}
	t.Cleanup(func() { _ = fifoR.Close() })
	if err := syscall.SetNonblock(int(fifoR.Fd()), false); err != nil {
		t.Fatalf("SetNonblock: %v", err)
	}

	script := filepath.Join(dir, "hang.sh")
	body := "#!/usr/bin/env bash\nsleep 60 >" + fifo + " &\necho ready\nwait\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	proc, err := process.Start(ctx, process.Spec{Path: "bash", Args: []string{script}, Dir: dir})
	if err != nil {
		t.Fatalf("process.Start: %v", err)
	}
	buf := make([]byte, 16)
	if _, err := proc.Stdout.Read(buf); err != nil {
		t.Fatalf("Read ready: %v", err)
	}

	cancel()
	_ = proc.Wait()

	if data, err := io.ReadAll(fifoR); err != nil || len(data) != 0 {
		t.Fatalf("fifo read = (%q, %v), want immediate EOF after context cancel", data, err)
	}
}

func TestStartReapsSeparateProcessGroupAndSessionDescendantsOnCancel(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	fifo := filepath.Join(dir, "escaped.fifo")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Fatalf("Mkfifo: %v", err)
	}
	fifoR, err := os.OpenFile(fifo, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		t.Fatalf("OpenFile(fifoR): %v", err)
	}
	t.Cleanup(func() { _ = fifoR.Close() })
	if err := syscall.SetNonblock(int(fifoR.Fd()), false); err != nil {
		t.Fatalf("SetNonblock: %v", err)
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("Executable: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	proc, err := process.Start(ctx, process.Spec{
		Path: exe,
		Args: []string{"-test.run=^TestChildHelperProcess$", "--", "spawn-escaped", fifo},
		Dir:  dir,
	})
	if err != nil {
		t.Fatalf("process.Start: %v", err)
	}
	buf := make([]byte, 16)
	if _, err := proc.Stdout.Read(buf); err != nil {
		t.Fatalf("Read ready: %v", err)
	}

	cancel()
	_ = proc.Wait()

	if data, err := io.ReadAll(fifoR); err != nil || len(data) != 0 {
		t.Fatalf("fifo read = (%q, %v), want immediate EOF after reaping escaped descendants", data, err)
	}
}

func TestChildHelperProcess(t *testing.T) {
	t.Parallel()
	var args []string
	for i, a := range os.Args {
		if a == "--" {
			args = os.Args[i+1:]
			break
		}
	}
	if len(args) < 2 {
		return
	}
	mode, fifo := args[0], args[1]
	switch mode {
	case "hold-fifo":
		f, err := os.OpenFile(fifo, os.O_WRONLY, 0)
		if err != nil {
			return
		}
		defer func() { _ = f.Close() }()
		_, _ = io.WriteString(os.Stdout, "ok\n")
		pr, pw, err := os.Pipe()
		if err != nil {
			return
		}
		defer func() { _ = pr.Close() }()
		defer func() { _ = pw.Close() }()
		var b [1]byte
		_, _ = pr.Read(b[:])
	case "double-fork-pgid":
		exe, err := os.Executable()
		if err != nil {
			return
		}
		ar, aw, err := os.Pipe()
		if err != nil {
			return
		}
		defer func() { _ = ar.Close() }()
		_, err = os.StartProcess(
			exe,
			[]string{exe, "-test.run=^TestChildHelperProcess$", "--", "hold-fifo", fifo},
			&os.ProcAttr{
				Files: []*os.File{os.Stdin, aw, os.Stderr},
				Sys:   &syscall.SysProcAttr{Setpgid: true},
			},
		)
		_ = aw.Close()
		if err != nil {
			return
		}
		var ack [2]byte
		_, _ = io.ReadFull(ar, ack[:])
		_, _ = io.WriteString(os.Stdout, "ok\n")
	case "spawn-escaped":
		exe, err := os.Executable()
		if err != nil {
			return
		}
		spawn := func(submode string, attr *syscall.SysProcAttr) (*os.Process, error) {
			ar, aw, pErr := os.Pipe()
			if pErr != nil {
				return nil, pErr
			}
			defer func() { _ = ar.Close() }()
			proc, sErr := os.StartProcess(
				exe,
				[]string{exe, "-test.run=^TestChildHelperProcess$", "--", submode, fifo},
				&os.ProcAttr{
					Files: []*os.File{os.Stdin, aw, os.Stderr},
					Sys:   attr,
				},
			)
			_ = aw.Close()
			if sErr != nil {
				return nil, sErr
			}
			var ack [2]byte
			_, _ = io.ReadFull(ar, ack[:])
			return proc, nil
		}
		p1, err := spawn("hold-fifo", &syscall.SysProcAttr{Setpgid: true})
		if err != nil {
			return
		}
		defer func() { _ = p1.Kill() }()
		p2, err := spawn("hold-fifo", &syscall.SysProcAttr{Setsid: true})
		if err != nil {
			return
		}
		defer func() { _ = p2.Kill() }()
		p3, err := spawn("double-fork-pgid", nil)
		if err != nil {
			return
		}
		_, _ = p3.Wait()

		_, _ = io.WriteString(os.Stdout, "ready\n")
		pr, pw, err := os.Pipe()
		if err != nil {
			return
		}
		defer func() { _ = pr.Close() }()
		defer func() { _ = pw.Close() }()
		var b [1]byte
		_, _ = pr.Read(b[:])
	}
}

func TestStderrTruncationAndPostWaitKillSafety(t *testing.T) {
	t.Parallel()
	proc, err := process.Start(t.Context(), process.Spec{
		Path: "python3",
		Args: []string{"-c", "import sys; sys.stderr.write('e' * 400000); sys.stdout.write('ok\\n')"},
		Dir:  t.TempDir(),
	})
	if err != nil {
		t.Fatalf("process.Start: %v", err)
	}
	out, readErr := io.ReadAll(proc.Stdout)
	if readErr != nil || strings.TrimSpace(string(out)) != "ok" {
		t.Fatalf("Stdout = (%q, %v), want ok", out, readErr)
	}
	if waitErr := proc.Wait(); waitErr != nil {
		t.Fatalf("Wait: %v", waitErr)
	}
	// Calling Kill after Wait must be a safe no-op and never signal a reaped PID.
	proc.Kill()

	stderr := proc.Stderr()
	if !strings.HasSuffix(stderr, "...[stderr truncated]") || len(stderr) > 270*1024 {
		t.Fatalf("Stderr len=%d suffix=%q, want capped with ...[stderr truncated]", len(stderr), stderr[max(0, len(stderr)-24):])
	}
}
