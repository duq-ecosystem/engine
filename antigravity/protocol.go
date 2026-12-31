package antigravity

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/coder/acp-go-sdk"

	"github.com/duq-ecosystem/engine"
)

const (
	// FailureMark begins, after whitespace, the message chunk in which the ACP runtime reports a model request failure.
	FailureMark = "⚠"
	// SessionNotFoundCode is the JSON-RPC error code returned when a session does not exist in the runtime.
	SessionNotFoundCode = -32002
	// AuthRequiredCode is the JSON-RPC error code returned when the runtime is signed out.
	AuthRequiredCode = -32000
)

// SteeredVersion reports whether a runtime version string (major.minor.patch) supports live prompt steering (>= 1.5.31).
func SteeredVersion(version string) bool {
	ver := strings.TrimPrefix(strings.TrimSpace(version), "v")
	var major, minor, patch int
	if _, err := fmt.Sscanf(ver, "%d.%d.%d", &major, &minor, &patch); err != nil {
		return false
	}
	return slices.Compare([]int{major, minor, patch}, []int{1, 5, 31}) >= 0
}

// SupportsLiveSteer reports whether the ACP runtime described by info supports live prompt steering.
func SupportsLiveSteer(info *acp.Implementation) bool {
	if info == nil {
		return false
	}
	return SteeredVersion(info.Version)
}

// ConnAlive reports whether conn is non-nil and has not been closed.
func ConnAlive(conn *acp.ClientSideConnection) bool {
	return connAlive(conn)
}

// HasErrorCode reports whether err is an ACP RequestError with JSON-RPC code.
func HasErrorCode(err error, code int) bool {
	var reqErr *acp.RequestError
	return errors.As(err, &reqErr) && reqErr.Code == code
}

// UnwrapError extracts a readable error from an ACP RequestError when present.
func UnwrapError(err error) error {
	return unwrapACPError(err)
}

// ValidatePromptResponse validates an ACP PromptResponse stop reason and failure-marked output chunk.
func ValidatePromptResponse(resp acp.PromptResponse, lastChunk string) error {
	return validatePromptResponse(resp, lastChunk)
}

// BuildMCPServers converts engine.MCPServer entries into ACP HTTP MCP server descriptors.
func BuildMCPServers(servers []engine.MCPServer) []acp.McpServer {
	return buildMCPServers(servers)
}

// BuildSessionMeta constructs ACP session _meta declaring eager MCP servers.
func BuildSessionMeta(servers []engine.MCPServer) (acp.Meta, error) {
	return buildSessionMeta(servers)
}

// ConfigureSession sets optional model and thought_level config options on an open ACP session.
func ConfigureSession(ctx context.Context, conn *acp.ClientSideConnection, sessionID, model, effort string) error {
	if model != "" {
		if _, err := conn.SetSessionConfigOption(ctx, acp.SetSessionConfigOptionRequest{
			ValueId: &acp.SetSessionConfigOptionValueId{
				SessionId: acp.SessionId(sessionID),
				ConfigId:  "model",
				Value:     acp.SessionConfigValueId(model),
			},
		}); err != nil {
			return err
		}
	}
	if effort != "" {
		if _, err := conn.SetSessionConfigOption(ctx, acp.SetSessionConfigOptionRequest{
			ValueId: &acp.SetSessionConfigOptionValueId{
				SessionId: acp.SessionId(sessionID),
				ConfigId:  "thought_level",
				Value:     acp.SessionConfigValueId(effort),
			},
		}); err != nil {
			return err
		}
	}
	return nil
}

// ParseUsage converts an ACP Usage struct into an engine.Usage value.
func ParseUsage(u *acp.Usage) engine.Usage {
	return acpToUsage(u)
}

// ParseTurnUsage extracts the antigravity turnUsage payload from a SessionUsageUpdate, if present.
func ParseTurnUsage(uu *acp.SessionUsageUpdate) (engine.Usage, bool) {
	if uu == nil || uu.Meta["antigravity"] == nil {
		return engine.Usage{}, false
	}
	var reported struct {
		TurnUsage *acp.Usage `json:"turnUsage"`
	}
	if err := uu.Meta.Get("antigravity", &reported); err != nil || reported.TurnUsage == nil {
		return engine.Usage{}, false
	}
	return acpToUsage(reported.TurnUsage), true
}
