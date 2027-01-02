# pi-adaptive-compact

**Adaptive context compaction for Pi.** Use the best available strategy for the active model: provider-side remote compaction for compatible Responses APIs, or staged, soft, and background compaction for native providers.

This is a community fork of [`@narumitw/pi-codex-compact`](https://www.npmjs.com/package/@narumitw/pi-codex-compact), expanded with progressive native compaction and cache-aware background preparation.

## Why this extension?

Pi decides *when* to compact. `pi-adaptive-compact` handles *how*:

- **Responses/Codex models** use remote compaction with opaque server-side checkpoints when the backend supports it.
- **Native models** — routes not using Responses compaction, including OpenAI-compatible, Anthropic, Google, and local providers — use staged chunked summarization.
- **Configured native models** can use **soft compaction** first: compress bulky reasoning and tool outputs, optionally compress whole middle conversation chunks, and fall back to full compaction when needed.
- **Background soft compaction** prepares drafts before Pi reaches its compaction threshold so the agent can keep working while old context is summarized. Ready drafts are committed in one batch to avoid repeated prompt-cache invalidation.
- **Checkpoint recovery** helps carry a checkpoint or summary across failures and supported model switches.

Soft compaction is off by default. Enable it separately for each exact `provider/modelId` in the settings file.

## Compaction modes

| Mode | Used for | What it does |
| --- | --- | --- |
| **Remote V2** | OpenAI Codex Responses | Provider-generated opaque checkpoint; supports checkpoint replay and optional async preparation. |
| **Responses Compact** | Eligible `openai-responses` / Azure Responses routes | Provider-side compaction endpoint with compatible replay. |
| **Context Management** *(experimental)* | Responses backends that support server-side compaction | Server-side checkpoint plus continuation handoff. Automatic compaction can trigger an extra inference request that may use tools without another user message. |
| **Staged native** | All Pi-native routes | Chunked incremental summarization that fits the active model's context budget. |
| **Soft compaction** | Explicit `softCompaction.models` entries on native routes | In-place `context_edit` replacements for eligible blocks, or for whole selected middle conversation spans when middle compaction is enabled. |
| **Background soft compaction** | Opt-in on native routes | Starts at a configurable occupancy percentage, summarizes old blocks off the critical path, and commits drafts together. |

## Installation

After publication on npm:

```bash
pi install npm:pi-adaptive-compact
```

From a local checkout (repository root):

```bash
npm ci
npm --workspace pi-adaptive-compact run build
pi -e ./packages/pi-adaptive-compact
```

Do not load a global npm installation and the local workspace at the same time.

Pi extensions run with your user permissions. Review third-party extension source before installing it.

## Quick start

1. Configure your provider credentials in Pi.
2. Select any supported model and work normally.
3. Pi invokes the extension at its normal compaction points; manual compaction still uses Pi's `/compact`.
4. Run `/adaptive-compact` in the TUI to inspect the active route, choose **Compact now**, or open **Settings**.
   - **Compact now** opens a submenu with **Soft compaction** and **Full compaction**. Soft compaction is disabled with a reason when the active route/model has no soft policy or budget left.
   - **Full compaction** runs the route's regular compaction path.
   - Closing the menu does not compact the session or undo saved settings.

For Responses models, if the backend rejects compaction with an OAuth/hardened-boundary error, see [ChatGPT OAuth rejection](#chatgpt-oauth-rejection) below.

## Configuration

Most native soft-compaction and background settings are **JSON-only**; the TUI menu covers the Responses/checkpoint settings listed in [docs/settings.md](./docs/settings.md). Edit:

```text
<getAgentDir()>/pi-adaptive-compact.json
```

Normally that is `~/.pi/agent/pi-adaptive-compact.json`. Run `/reload` after manual edits.

**Privacy note before configuring summarizers:** soft compaction sends selected blocks or conversation chunks to the configured summarizer model. If the summarizer is external (for example, a different provider from the active model), that provider sees the selected text, including tool output and reasoning content. Use `"summarizer": "self"` to keep summaries on the active model.

A small soft-compaction example using the active model as summarizer:

```json
{
  "softCompaction": {
    "minBlockTokens": 1024,
    "minSavingPercent": 20,
    "reasoningSummary": "structured",
    "concurrency": 4,
    "background": {
      "enabled": true,
      "startPercent": 50,
      "concurrency": 2,
      "maxPasses": 3,
      "minBlockTokens": 2048,
      "minBlockTokensFloor": 1024,
      "idleTriggerMinutes": 5
    },
    "summarizer": "self",
    "models": {
      "<provider>/<modelId>": {
        "compress": ["reasoning", "toolResults"]
      }
    }
  }
}
```

Replace `<provider>/<modelId>` with the **Active model** shown in `/adaptive-compact`. For an external summarizer, replace `"self"` with `{"provider": "...", "model": "..."}`.

Main soft-compaction controls:

- **`minBlockTokens`** (default `1024`) — skip reasoning/tool blocks below this estimated size before making summary requests.
- **`minSavingPercent`** (default `20`) — discard summaries that save less than this percentage of the original block/chunk.
- **`reasoningSummary`** (default `structured`) — `structured` stores branches/evidence/confidence in an assistant text block; `prose` uses a plain text summary; `drop` removes old thinking blocks without a summarizer call; `thinking` is the legacy opt-in inside the reasoning channel (may cause format mimicry).
- **`concurrency`** — parallel summary requests for foreground/manual soft passes.
- **`background.enabled`** (default `false`) — prepare soft drafts when occupancy reaches `background.startPercent` (default `50`).
- **`background.concurrency`** — separate parallel request budget for background summaries. Keep headroom for the main agent if your provider limits concurrent requests.
- **`background.minBlockTokens`** — initial block-size threshold for background passes (default `2048` vs foreground `1024`), so slower background work skips smaller blocks.
- **`background.minBlockTokensFloor`** — lower bound (default `1024`, range `0–10,000,000`, effectively capped at `background.minBlockTokens`) for dynamically lowering the background threshold on later rounds by the estimated context growth since the latest same-model background pass after the last full compaction; previously skipped blocks become eligible, and block-edited targets stay excluded (whole middle spans may still include their summaries; an empty/over-budget round does not permanently disable retries).
- **`background.idleTriggerMinutes`** — when idle, start a background soft pass near prompt-cache expiry (about 90% of the model's `promptCache` lifetime, or this fallback in minutes, default `5`, `0` disables). If you return earlier, interactive/RPC input cancels the pending timer; if the drafts already completed while idle, they are applied before your next request. Extension-generated input and background tools (e.g. `bash-tmux`) do not cancel or postpone the idle timer.
- **Deterministic tool-output deduplication** — before summarization, overlapping `read` tool outputs for the same file keep identical overlapping lines only in the earlier result (the later result gets a compact marker referencing it), and repeated identical tool-call outputs are replaced with a reference to the earlier result.
- **`maxPasses`** — foreground/blocking soft-pass budget. Background passes use the separate `background.maxPasses` budget.
- **`middleCompaction.enabled`** (default `true`) — allow whole middle conversation chunks to be summarized on intermediate passes.

Background drafts stay in memory and are committed together at a later `turn_end`. If Pi's threshold is reached first, the extension waits for the background job, merges it with newly eligible old blocks, and commits one combined batch; if the result still cannot reach the threshold, regular full compaction takes over. This reduces repeated cache invalidation and can hide summarization latency, but it does not guarantee a cache hit or provider capacity. Disabling settings, switching model/tree, or running manual compaction cancels pending background work.

Separately, **Remote V2 async compaction** (also off by default) prepares remote checkpoints early; it is configured with `asyncCompaction` and `modelAsyncCompactThresholdPercent`, not `softCompaction.background`.

See [docs/settings.md](./docs/settings.md) for every option, validation bounds, timeout behavior, recovery modes, and custom API profiles.

## Async compaction

Remote V2 async compaction is **off by default**. It sends conversation history early to reduce the wait at Pi's automatic compaction threshold. Even discarded requests can consume quota; a later foreground request can incur extra cost. Use `/adaptive-compact` → **Settings** or set `"asyncCompaction": true` in JSON. Turning off **Async compaction** stops Remote V2 background preparation while leaving Remote compaction enabled for replay. See [docs/settings.md](./docs/settings.md#async-compaction) for thresholds and decision codes.

## Experimental Context Management

For backends supporting server-side compaction, choose **Context Management (experimental)** in `/adaptive-compact` → **Settings**. It consumes the active route's quota or API usage. If automatic compaction succeeds during a user run and Pi has no retry or queued input, the extension may start one extra inference request to continue work. Unlike the maintenance request, that request can **use tools and execute actions**; budget quota and check for repeated work. See [docs/architecture.md](./docs/architecture.md#context-management-continuation).

## Checkpoint recovery

**Default (`checkpointRecovery: "summarize"`)** allows compatible Responses routes to recover through the issuing provider, which can store plaintext in the session and send it to another provider. Native-model recovery requires explicitly choosing **Summarize** in `/adaptive-compact` → **Settings** → **Checkpoint recovery**. Choosing **Cancel** prevents new recovery requests. A failed same-provider recovery can fall back to Pi-native compaction and lose older context if not handled carefully; **Cancel** keeps the checkpoint instead. On a verified native model with explicit recovery enabled, the first request or compaction may recover automatically.

Recovery costs an extra inference request and the summary can omit facts. If recovery is cancelled, compaction stops, or a visible-only summary was already saved, switch back to the issuing provider or use `/tree` to branch before the blocked point; keep backups if the transcript is missing. RPC/JSON/print modes never prompt and cancel instead. See [docs/architecture.md](./docs/architecture.md#native-handoff) and [docs/settings.md](./docs/settings.md#checkpoint-recovery).

### Local checkpoint repack

For sessions that get stuck after switching away from an opaque remote checkpoint, enable local repacking:

```json
{
  "checkpointRepack": {
    "enabled": true,
    "model": { "provider": "opencode-go", "model": "deepseek-v4.1-flash" }
  }
}
```

**When it runs:** after an incompatible model switch in a session with an active remote checkpoint, the normal warning appears; the next request attempts to reconstruct the hidden local history and replace the opaque boundary with a standard local compaction boundary. This happens independently of `checkpointRecovery` and permanently replaces the remote boundary (recovery through the original issuer is no longer needed for that boundary).

**What is sent:** repacking first estimates the restored context. If it already fits below Pi's compaction threshold, no summarization model is called. Otherwise only middle soft compaction is used (no thinking/tool block compression) with `checkpointRepack.model`, or with the selected model when the setting is omitted. Middle compaction is used for repack even if `softCompaction.middleCompaction.enabled` is false; this is the Claude/Anthropic tool-result-only exception. Middle selection sends candidate-chunk excerpts from all eligible restored chunks to the repack model, and the summarizer then receives the selected chunks. This applies both to an explicitly configured `checkpointRepack.model` and to the default selected model, whose provider may be external. If the incoming request contains request-time system injections or transformations that cannot be safely preserved, repacking is skipped and normal recovery is attempted.

**Failure behavior:** if the restored context still cannot fit the threshold, the model fails, or the session changes during repacking, no boundary is committed (or a partial commit is rolled back on the active branch) and normal checkpoint recovery/transfer logic runs as fallback.

## Migrating from `pi-codex-compact`

This fork was previously developed as `pi-codex-compact`:

1. Remove the upstream `pi-codex-compact` installation before loading this package.
2. Rename the command from `/codex-compact` to `/adaptive-compact`.
3. Move your settings file from `pi-codex-compact.json` to `pi-adaptive-compact.json`.
4. Back up active sessions. Opaque checkpoint IDs/replay payloads remain provider-defined, but custom session markers such as soft-pass markers and plaintext checkpoint entries use `adaptive-compact` identifiers and are not automatically recognized in older sessions.

## ChatGPT OAuth rejection

Pi's **OpenAI → Sign in with ChatGPT** route at `api.openai.com` is distinct from the legacy **OpenAI Codex** route at `chatgpt.com/backend-api/codex`. Permission on one does not establish permission on the other.

A backend may answer compaction with:

```text
code=hardened_oauth_rule_missing
type=rejected_by_hardened_oauth_boundary
message=This ChatPass credential is not authorized for the requested operation.
```

Rejections can pause that operation for the current session route without blocking compatible checkpoint replay. `/reload` or a new session clears the pause, not the underlying entitlement. Turning Remote compaction off also disables opaque checkpoint replay; if you have an existing checkpoint, leave the extension enabled and use recovery instead.

## Security, privacy, and model caveats

- **Remote compaction** sends conversation context and system configuration to the selected provider. Opaque checkpoints can only be decoded/replayed by a compatible provider and API/profile.
- **Soft compaction** sends selected blocks or chunks to the configured summarizer provider. Background and manual summary requests consume tokens/quota even if their drafts are later discarded or cancelled.
- **Claude/Anthropic models:** signed/opaque thinking blocks are never rewritten by individual block compression; the supported soft policy there is `["toolResults"]`. However, **middle compaction is enabled by default** and can summarize entire conversation chunks, including text derived from earlier reasoning and tool exchanges. For tool-result-only compression on Claude, set `middleCompaction.enabled: false` (and configure the model with `compress: ["toolResults"]`). Editing old tool results still causes a prompt-cache miss from that point when the batch is committed.
- **Summaries and checkpoints are lossy.** Keep backups of important sessions and do not rely on compaction as the only copy of critical information.
- **Manual `/compact`** always uses Pi's regular full compaction path; the menu's **Soft compaction** action is the explicit soft-only path.

## Development

From the repository root:

```bash
npm ci
npm run typecheck
npm run build
npm test
```

The runtime entry `packages/pi-adaptive-compact/dist/index.ts` is generated by `scripts/build-runtime.mjs`. See [docs/architecture.md](./docs/architecture.md) for compaction routes, checkpoint replay, ownership/cancellation rules, and provider verification. The benchmark directory contains historical upstream tooling and protocols; its archived IDs and commands may refer to the upstream package.

## License

[MIT](./LICENSE) · forked from [narumiruna/pi-codex-compact](https://github.com/narumiruna/pi-extensions/tree/main/packages/pi-codex-compact).
