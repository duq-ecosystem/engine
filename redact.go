package engine

import (
	"strings"
	"unicode/utf8"
)

const redactedPlaceholder = "[REDACTED]"

// Redact removes credentials, Bearer tokens, URL userinfo, and secret assignments from raw
// and optionally truncates the result to maxRunes valid UTF-8 runes.
func Redact(raw string, maxRunes int) string {
	if raw == "" {
		return ""
	}
	s := redactURLUserinfo(raw)
	s = redactBearerTokens(s)
	s = redactTokenPrefixes(s)
	s = redactSecretAssignments(s)
	if maxRunes > 0 {
		s = Truncate(s, maxRunes)
	}
	return s
}

// Truncate truncates s to at most maxRunes Unicode code points, appending "..." when shortened.
func Truncate(s string, maxRunes int) string {
	if maxRunes <= 0 || utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	count := 0
	for idx := range s {
		if count == maxRunes {
			return strings.TrimSpace(s[:idx]) + "..."
		}
		count++
	}
	return s
}

// IsUUID reports whether s is a standard 36-character hyphenated hexadecimal UUID.
func IsUUID(s string) bool {
	if len(s) != 36 {
		return false
	}
	for i := range 36 {
		c := s[i]
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if c != '-' {
				return false
			}
			continue
		}
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') && (c < 'A' || c > 'F') {
			return false
		}
	}
	return true
}

func redactURLUserinfo(s string) string {
	var b strings.Builder
	rem := s
	for {
		idx := strings.Index(rem, "://")
		if idx < 0 {
			b.WriteString(rem)
			return b.String()
		}
		b.WriteString(rem[:idx+3])
		rem = rem[idx+3:]
		end := findAuthorityEnd(rem)
		auth := rem[:end]
		if at := strings.LastIndexByte(auth, '@'); at >= 0 {
			b.WriteString(redactedPlaceholder)
			b.WriteByte('@')
			b.WriteString(auth[at+1:])
		} else {
			b.WriteString(auth)
		}
		rem = rem[end:]
	}
}

func findAuthorityEnd(s string) int {
	for i := range len(s) {
		switch s[i] {
		case '/', '?', '#', ' ', '\t', '\n', '\r', '"', '\'', ')', ']':
			return i
		}
	}
	return len(s)
}

func redactBearerTokens(s string) string {
	lower := strings.ToLower(s)
	const needle = "bearer "
	if !strings.Contains(lower, needle) {
		return s
	}
	var b strings.Builder
	pos := 0
	for pos < len(s) {
		rel := strings.Index(strings.ToLower(s[pos:]), needle)
		if rel < 0 {
			b.WriteString(s[pos:])
			break
		}
		start := pos + rel
		b.WriteString(s[pos : start+len(needle)])
		tokStart := start + len(needle)
		for tokStart < len(s) && s[tokStart] == ' ' {
			tokStart++
		}
		tokEnd := scanTokenEnd(s, tokStart)
		if tokEnd > tokStart {
			b.WriteString(redactedPlaceholder)
			pos = tokEnd
		} else {
			pos = tokStart
		}
	}
	return b.String()
}

func redactTokenPrefixes(s string) string {
	for _, prefix := range []string{"sk-ant-", "sk-", "ghp_", "gho_", "ghs_", "ghu_", "github_pat_", "xoxb-", "xoxp-", "AIza"} {
		s = redactOnePrefix(s, prefix)
	}
	return s
}

func redactOnePrefix(s, prefix string) string {
	if !strings.Contains(s, prefix) {
		return s
	}
	var b strings.Builder
	pos := 0
	for pos < len(s) {
		rel := strings.Index(s[pos:], prefix)
		if rel < 0 {
			b.WriteString(s[pos:])
			break
		}
		start := pos + rel
		end := scanTokenEnd(s, start)
		if end-start >= len(prefix)+6 {
			b.WriteString(s[pos:start])
			b.WriteString(redactedPlaceholder)
		} else {
			b.WriteString(s[pos:end])
		}
		pos = end
	}
	return b.String()
}

func redactSecretAssignments(s string) string {
	for _, key := range []string{
		"claude_code_oauth_token", "anthropic_api_key", "anthropic_auth_token",
		"oauth_token", "auth_token", "access_token", "api_key", "apikey",
		"password", "passwd", "secret", "token",
	} {
		s = redactAssignmentKey(s, key)
	}
	return s
}

func redactAssignmentKey(s, key string) string {
	if !strings.Contains(strings.ToLower(s), key) {
		return s
	}
	var b strings.Builder
	pos := 0
	for pos < len(s) {
		rel := strings.Index(strings.ToLower(s[pos:]), key)
		if rel < 0 {
			b.WriteString(s[pos:])
			break
		}
		kStart := pos + rel
		kEnd := kStart + len(key)
		if kEnd >= len(s) || (s[kEnd] != '=' && s[kEnd] != ':') {
			b.WriteString(s[pos:kEnd])
			pos = kEnd
			continue
		}
		sep := kEnd + 1
		for sep < len(s) && (s[sep] == ' ' || s[sep] == '"' || s[sep] == '\'') {
			sep++
		}
		vEnd := scanTokenEnd(s, sep)
		if vEnd > sep && s[sep:vEnd] != redactedPlaceholder {
			b.WriteString(s[pos : kEnd+1])
			b.WriteString(redactedPlaceholder)
			pos = vEnd
		} else {
			b.WriteString(s[pos : kEnd+1])
			pos = kEnd + 1
		}
	}
	return b.String()
}

func scanTokenEnd(s string, start int) int {
	i := start
	for i < len(s) {
		switch s[i] {
		case ' ', '\t', '\n', '\r', '"', '\'', ',', ';', ')', ']', '}':
			return i
		default:
			i++
		}
	}
	return i
}
