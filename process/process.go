// Package process executes turn-scoped subprocesses as session leaders and reaps the entire session and descendant tree on exit or cancellation.
package process

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"runtime"
	"sync"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

const (
	maxStderrBytes = 256 << 10
	maxStdoutBytes = 4 << 20
	pipeDrainGrace = 50 * time.Millisecond
)

type limitedBuffer struct {
	buf       bytes.Buffer
	limit     int
	suffix    string
	truncated bool
}

func newLimitedBuffer(limit int, suffix string) *limitedBuffer {
	return &limitedBuffer{limit: limit, suffix: suffix}
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	rem := b.limit - b.buf.Len()
	if rem > 0 {
		if len(p) <= rem {
			_, _ = b.buf.Write(p)
		} else {
			_, _ = b.buf.Write(p[:rem])
			b.truncated = true
		}
	} else if len(p) > 0 {
		b.truncated = true
	}
	return len(p), nil
}

func (b *limitedBuffer) String() string {
	if !b.truncated {
		return b.buf.String()
	}
	return b.buf.String() + b.suffix
}

// Spec describes one child command execution.
type Spec struct {
	Path  string
	Args  []string
	Dir   string
	Env   []string
	Stdin string
}

// Result holds collected stdout and stderr from a completed child process.
type Result struct {
	Stdout string
	Stderr string
}

// Process is an active child process leader running in its own session and process group.
type Process struct {
	Stdin      io.WriteCloser
	Stdout     io.ReadCloser
	stdoutFile *os.File
	stderr     *limitedBuffer
	stop       func()
	exited     chan struct{}
	waitErr    error
}

// Start launches spec as a dedicated session leader (Setsid: true), kills the whole session and descendant tree
// when the leader exits or ctx cancels without post-reap PID reuse, and drains bounded stderr asynchronously.
func Start(ctx context.Context, spec Spec) (*Process, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	stdoutR, stdoutW, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	stderrR, stderrW, err := os.Pipe()
	if err != nil {
		return nil, errors.Join(err, stdoutR.Close(), stdoutW.Close())
	}

	stdin, cmd, startErr := startCmd(ctx, spec, stdoutW, stderrW)
	closeErr := errors.Join(stdoutW.Close(), stderrW.Close())
	if err := errors.Join(startErr, closeErr); err != nil {
		if startErr == nil && cmd != nil && cmd.Process != nil {
			killTree(cmd.Process.Pid)
			_ = cmd.Wait()
		}
		if stdin != nil {
			_ = stdin.Close()
		}
		return nil, errors.Join(err, stdoutR.Close(), stderrR.Close())
	}
	return monitorProcess(ctx, cmd, stdin, stdoutR, stderrR), nil
}

func monitorProcess(ctx context.Context, cmd *exec.Cmd, stdin io.WriteCloser, stdoutR, stderrR *os.File) *Process {
	pid := cmd.Process.Pid
	var killMu sync.Mutex
	reaped := false
	killIfAlive := func() {
		killMu.Lock()
		defer killMu.Unlock()
		if !reaped {
			killTree(pid)
		}
	}
	stopCancel := context.AfterFunc(ctx, killIfAlive)

	stderrBuf := newLimitedBuffer(maxStderrBytes, "\n...[stderr truncated]")
	errDone := make(chan error, 1)
	go func() {
		_, copyErr := io.Copy(stderrBuf, stderrR)
		if errors.Is(copyErr, os.ErrDeadlineExceeded) {
			copyErr = nil
		}
		errDone <- errors.Join(copyErr, stderrR.Close())
	}()

	proc := &Process{
		Stdin:      stdin,
		Stdout:     stdoutR,
		stdoutFile: stdoutR,
		stderr:     stderrBuf,
		stop:       killIfAlive,
		exited:     make(chan struct{}),
	}
	go func() {
		defer stopCancel()
		wErr := waitLeader(pid)
		killIfAlive()
		killMu.Lock()
		cErr := cmd.Wait()
		reaped = true
		killMu.Unlock()
		_ = stderrR.SetReadDeadline(time.Now().Add(pipeDrainGrace))
		rErr := <-errDone
		proc.waitErr = errors.Join(wErr, cErr, rErr)
		close(proc.exited)
	}()
	return proc
}

// Kill sends SIGKILL to the entire child session and descendant tree if the leader has not yet been reaped.
func (p *Process) Kill() {
	p.stop()
}

// Wait blocks until the leader and its process tree have terminated and closes the pipes.
func (p *Process) Wait() error {
	<-p.exited
	_ = p.Stdout.Close()
	_ = p.Stdin.Close()
	return p.waitErr
}

// Stderr returns collected stderr output after Wait completes.
func (p *Process) Stderr() string {
	<-p.exited
	return p.stderr.String()
}

// Run executes spec to completion, feeds spec.Stdin, reaps the entire process tree, and returns bounded stdout/stderr.
func Run(ctx context.Context, spec Spec) (Result, error) {
	proc, err := Start(ctx, spec)
	if err != nil {
		return Result{}, err
	}
	writeDone := make(chan struct{})
	go func() {
		if spec.Stdin != "" {
			_, _ = io.WriteString(proc.Stdin, spec.Stdin)
		}
		_ = proc.Stdin.Close()
		close(writeDone)
	}()
	go func() {
		<-proc.exited
		if proc.stdoutFile != nil {
			_ = proc.stdoutFile.SetReadDeadline(time.Now().Add(pipeDrainGrace))
		}
	}()

	outBuf := newLimitedBuffer(maxStdoutBytes, "\n...[stdout truncated]")
	_, readErr := io.Copy(outBuf, proc.Stdout)
	if errors.Is(readErr, os.ErrDeadlineExceeded) {
		readErr = nil
	}
	waitErr := proc.Wait()
	<-writeDone
	res := Result{Stdout: outBuf.String(), Stderr: proc.Stderr()}
	if err := errors.Join(readErr, waitErr); err != nil {
		return res, err
	}
	return res, nil
}

func startCmd(ctx context.Context, spec Spec, stdoutW, stderrW *os.File) (io.WriteCloser, *exec.Cmd, error) {
	var cmd *exec.Cmd
	var stdin io.WriteCloser
	var err error
	for attempt := range 256 {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, nil, ctxErr
		}
		cmd = exec.Command(spec.Path, spec.Args...) //nolint:gosec,noctx // session lifecycle and ctx cancellation are managed explicitly via Setsid + AfterFunc
		cmd.Dir = spec.Dir
		if len(spec.Env) > 0 {
			cmd.Env = spec.Env
		}
		cmd.Stdout = stdoutW
		cmd.Stderr = stderrW
		cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		stdin, err = cmd.StdinPipe()
		if err == nil {
			err = cmd.Start()
		}
		if err == nil || !errors.Is(err, syscall.ETXTBSY) || attempt == 255 {
			return stdin, cmd, err
		}
		if stdin != nil {
			_ = stdin.Close()
		}
		runtime.Gosched()
	}
	return stdin, cmd, err
}

func waitLeader(pid int) error {
	for {
		var info unix.Siginfo
		err := unix.Waitid(unix.P_PID, pid, &info, unix.WEXITED|unix.WNOWAIT, nil)
		if errors.Is(err, unix.EINTR) {
			continue
		}
		if errors.Is(err, unix.ECHILD) {
			return nil
		}
		return err
	}
}
