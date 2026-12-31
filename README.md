# engine

Shared pure-Go (`CGO_ENABLED=0`) engine library for AI coding runtimes and OpenAI-compatible LLM APIs.

## Packages

- `github.com/duq-ecosystem/engine` — shared turn-scoped execution port (`Runner`, `TurnRequest`, `TurnResult`, `Usage`, `WorkerUsage`, `Progress`, `PhaseTracker`, `MCPServer`, `CleanFlagToken`, `Redact`).
- `github.com/duq-ecosystem/engine/process` — session-leader subprocess execution with full descendant-tree reaping (`Setsid` + `/proc` tree kill on Linux).
- `github.com/duq-ecosystem/engine/antigravity` — Antigravity CLI ACP protocol helpers and turn-scoped `Runner`.
- `github.com/duq-ecosystem/engine/claude` — Claude Code CLI bidirectional `stream-json` protocol codec and turn-scoped `Runner`.
- `github.com/duq-ecosystem/engine/native` — OpenAI-compatible Chat Completions SSE streaming client and `Runner`.

## License

Apache-2.0. See [LICENSE](LICENSE).
