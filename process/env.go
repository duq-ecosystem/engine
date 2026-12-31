package process

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
)

const (
	// DefaultGitSSHCommand disables interactive SSH prompts and agent forwarding for unattended git subprocesses.
	DefaultGitSSHCommand = "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ForwardAgent=no"
	// DefaultPath is the fallback PATH used when a child environment slice omits PATH.
	DefaultPath = "/usr/local/bin:/usr/bin:/bin"
)

// PersistentHome returns cand trimmed if it is non-empty and not the system temporary directory.
func PersistentHome(cand string) string {
	cand = strings.TrimSpace(cand)
	if cand == "" || filepath.Clean(cand) == filepath.Clean(os.TempDir()) {
		return ""
	}
	return cand
}

// LookupEnv returns the value of want in env using POSIX last-wins precedence.
func LookupEnv(env []string, want string) string {
	prefix := want + "="
	for i := len(env) - 1; i >= 0; i-- {
		if strings.HasPrefix(env[i], prefix) {
			return strings.TrimSpace(strings.TrimPrefix(env[i], prefix))
		}
	}
	return ""
}

// WriteAtomicIfChanged atomically writes data to path with fileMode inside dirMode, enforcing fileMode even when unchanged.
func WriteAtomicIfChanged(path string, data []byte, dirMode, fileMode os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, dirMode); err != nil {
		return err
	}
	existing, err := os.ReadFile(path) //nolint:gosec // caller-managed configuration path
	if err == nil && bytes.Equal(existing, data) {
		return os.Chmod(path, fileMode)
	}
	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if writeErr := writeAndSyncTemp(tmp, data, fileMode); writeErr != nil {
		_ = os.Remove(tmpName)
		return writeErr
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

func writeAndSyncTemp(tmp *os.File, data []byte, fileMode os.FileMode) error {
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(fileMode); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	return tmp.Close()
}
