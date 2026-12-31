package process

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

type procStat struct {
	pid  int
	ppid int
	pgid int
	sid  int
}

func killTree(rootPID int) {
	if rootPID <= 0 {
		return
	}
	self := os.Getpid()
	selfPGID := syscall.Getpgrp()
	stopTarget(rootPID, rootPID, self, selfPGID)

	targets := map[int]int{rootPID: rootPID}
	for range 16 {
		if discoverAndFreeze(rootPID, self, selfPGID, targets) == 0 {
			break
		}
	}
	for pid, pgid := range targets {
		if pgid > 1 && pgid != self && pgid != selfPGID {
			_ = syscall.Kill(-pgid, syscall.SIGKILL)
		}
		if pid > 1 && pid != self {
			_ = syscall.Kill(pid, syscall.SIGKILL)
		}
	}
	if rootPID != self && rootPID != selfPGID {
		_ = syscall.Kill(-rootPID, syscall.SIGKILL)
	}
}

func stopTarget(pid, pgid, self, selfPGID int) {
	if pgid > 1 && pgid != self && pgid != selfPGID {
		_ = syscall.Kill(-pgid, syscall.SIGSTOP)
	}
	if pid > 1 && pid != self {
		_ = syscall.Kill(pid, syscall.SIGSTOP)
	}
}

func discoverAndFreeze(rootPID, self, selfPGID int, targets map[int]int) int {
	stats := readProcStats()
	if len(stats) == 0 {
		return 0
	}
	children := make(map[int][]procStat, len(stats))
	var queue []procStat
	added := 0
	enqueue := func(st procStat) {
		if st.pid <= 1 || st.pid == self {
			return
		}
		if _, exists := targets[st.pid]; exists {
			return
		}
		targets[st.pid] = st.pgid
		stopTarget(st.pid, st.pgid, self, selfPGID)
		queue = append(queue, st)
		added++
	}
	for _, st := range stats {
		children[st.ppid] = append(children[st.ppid], st)
		_, parentMatched := targets[st.ppid]
		if st.pid == rootPID || st.pgid == rootPID || st.sid == rootPID || parentMatched {
			enqueue(st)
		}
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, ch := range children[cur.pid] {
			enqueue(ch)
		}
	}
	return added
}

func readProcStats() []procStat {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil
	}
	out := make([]procStat, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(e.Name())
		if err != nil || pid <= 0 {
			continue
		}
		raw, err := os.ReadFile(filepath.Join("/proc", e.Name(), "stat"))
		if err != nil {
			continue
		}
		if st, ok := parseProcStat(pid, string(raw)); ok {
			out = append(out, st)
		}
	}
	return out
}

func parseProcStat(pid int, raw string) (procStat, bool) {
	idx := strings.LastIndexByte(raw, ')')
	if idx < 0 || idx+2 >= len(raw) {
		return procStat{}, false
	}
	fields := strings.Fields(raw[idx+1:])
	if len(fields) < 4 {
		return procStat{}, false
	}
	ppid, err1 := strconv.Atoi(fields[1])
	pgid, err2 := strconv.Atoi(fields[2])
	sid, err3 := strconv.Atoi(fields[3])
	if err1 != nil || err2 != nil || err3 != nil {
		return procStat{}, false
	}
	return procStat{pid: pid, ppid: ppid, pgid: pgid, sid: sid}, true
}
