# Adaptive Compact settings reference

Choose one way to change settings:

1. **TUI:** Run `/adaptive-compact` and select **Settings**.
2. **JSON:** Edit the global file `<getAgentDir()>/pi-adaptive-compact.json` (normally `~/.pi/agent/pi-adaptive-compact.json`), then run `/reload`.

A valid global file overrides the defaults below. There are no project overrides. Menu saves take effect immediately. Pi reads the file at session start and on `/reload`. Keep credentials with Pi and the selected provider.

**If a setting has an invalid value, the extension ignores the entire file and uses the defaults.** For example, `"requestTimeoutMs": 29999` is below the minimum. The extension then uses `"summarize"` for Responses even if you set `"checkpointRecovery": "cancel"`. An invalid file never authorizes native recovery. The extension does not overwrite it.

## Fields and persistence

Use JSON booleans for switches and integers for numeric settings. The ranges below are inclusive.

| Setting | Default | When to change it |
| --- | --- | --- |
| `enabled` | `true` | Keep enabled for checkpoint replay. To stop only Remote V2 background preparation, turn off `asyncCompaction`. |
| `protocol` | `"auto"` | Force `"remote-v2"`, `"responses-compact"` or experimental `"context-management"` only if the backend supports it. |
| `apiProfiles` | `{}` | Map [custom API IDs](#custom-apis) to `"codex-responses-v1"`. |
| `asyncCompaction` | `false` | Opt in to [background preparation](#async-compaction) for Remote V2. |
| `modelAsyncCompactThresholdPercent` | `65` | Choose 1–100% of the full context window. |
| `asyncCompactionRootOnly` | `false` | Exclude detected subagents from background preparation. |
| `requestTimeoutMs` | `300000` | [Timeout per stage](#timeouts), in milliseconds (30,000–600,000). |
| `maxRetries` | `2` | Choose 0–2 retries. Use zero to diagnose the first transport failure. |
| `replacementTokenBudget` | `64000` | Allow 8,000–128,000 tokens. Context Management needs room for the entire output after the checkpoint. |
| `notifyOnFallback` | `true` | Keep warnings on so fallback does not hide protocol or permission problems. |
| `checkpointRecovery` | `"summarize"` (Responses only) | Explicitly select `"summarize"` to also allow [native recovery](#checkpoint-recovery), or `"cancel"` to prevent new recovery requests. |
| `checkpointRepack.enabled` | `false` | On an incompatible model switch in a session with an active remote checkpoint, repack the hidden local history into a new local compaction boundary on the next request. |
| `checkpointRepack.model` | selected model | Optional `"self"` or `{ "provider": "...", "model": "..." }` model used for middle soft compaction during checkpoint repack. Omitted means the currently selected model. |

If you cannot save settings:

- **Read-only menu:** Repair the settings file and run `/reload`.
- **Conflicting edit:** Reopen Settings before retrying the save. [Separate processes do not share a write lock](./architecture.md#ownership-and-cancellation).

## Checkpoint recovery

Keep **Remote compaction** on. In **Settings** → **Checkpoint recovery**:

- **Default (Responses only)** means the file or key is missing. Responses routes still use `"summarize"`. Pi-native models do not get a recovered summary, even if one is saved.
- **Summarize** also permits recovery on verified Pi-native models. From the default, press Enter once to save this choice. It applies in all modes, without a first-use prompt.
- **Cancel** prevents new recovery requests. On a native route it also blocks use of a saved summary and cancels compaction to keep the checkpoint.

The equivalent JSON for **Summarize** is:

```json
{
  "checkpointRecovery": "summarize"
}
```

Remove the key and run `/reload` to restore the default. In RPC, `/adaptive-compact` only reports the settings path. JSON and print modes have no menu.

Choosing a model does not start inference. On first use, recovery can cost an extra request to the issuing provider, store plaintext in the session and send it to another provider. Native summarization can also consume quota. See [Responses fallback risks](../README.md#checkpoint-recovery).

Recovery permission does not authorize dropping the checkpoint's history. Only a confirmed issuer outage (HTTP 503) during [native compaction](./architecture.md#native-handoff) can prompt in the TUI. Keep the checkpoint (first option), or accept visible-only compaction for this attempt. Missing history will not return automatically. RPC, JSON and print modes never prompt and cancel instead. Authentication errors, unknown failures and oversized summaries do not offer this choice.

## Checkpoint repack

When `checkpointRepack.enabled` is true and the active remote checkpoint cannot replay on the newly selected model, the next model request attempts to repack the checkpoint locally instead of leaving the session stuck on the opaque boundary. This runs independently of `checkpointRecovery`, permanently replaces the remote checkpoint boundary with a standard local compaction boundary, and validates that the incoming request matches the session projection before writing anything. Request-time transformations (for example redaction or injected messages) cause repacking to be skipped in favor of normal recovery.

The extension reconstructs the latest local history (preserving prior local compaction summaries and branch summaries), estimates the complete restored context including system prompt and active tool declarations, and only commits if the final projected context fits Pi's threshold. If the restored history already fits, repack skips summarization entirely. Otherwise it runs **middle compaction only** with `checkpointRepack.model` (or the selected model when omitted), even if `softCompaction.middleCompaction.enabled` is false: thinking/tool block compression is skipped for speed, and the middle pass targets only enough reduction to reach the threshold. The repack model — whether explicitly configured or the default selected model — receives **candidate-chunk excerpts from all eligible restored chunks** during middle selection, and selected chunk contents during summarization, so configure privacy expectations accordingly. `checkpointRepack.model` requests are recorded under `adaptive-compact:soft` usage. Request-time system injections or transformations are validated before repacking; unsupported layouts skip repack and fall back to normal recovery. If repacking cannot reach the threshold or fails, active-branch writes are rolled back by restoring the original persisted session-file snapshot and reloading it. Normal checkpoint recovery/transfer then runs as fallback.

## Soft compaction

Soft compaction is opt-in per exact `provider/modelId` key in `softCompaction.models`. It runs before Pi's full native compaction on the automatic threshold and tracks foreground and background passes separately on the active branch.

- **Block compression** handles reasoning according to `reasoningSummary`. `structured` (default) asks the summarizer for goal, constraints, hypotheses with rejected/chosen branches and evidence, chosen path, and open questions, and stores it in an assistant text block (`[Earlier reasoning summary]`) so the model does not imitate compressed reasoning in its thinking channel. `prose` stores a plain text summary; `drop` removes eligible thinking blocks deterministically without any summarizer call; `thinking` is the legacy opt-in that stores the summary back in the thinking channel and may cause format mimicry. For Claude/Anthropic signed reasoning, individual reasoning blocks are still never rewritten. Block compression also removes deterministic duplicates from tool results: overlapping `read` ranges of the same normalized file path keep identical lines only in the earlier result (the later result gets a marker with line range and earlier result id), and repeated identical tool-call outputs point to the earlier result. Then it replaces eligible `thinking` blocks and/or tool results above `minBlockTokens` with append-only `context_edit` entries. It runs on pass 1 when eligible blocks fill at least `minCompressiblePercent` of projected context, and as a fallback when other strategies do not apply. User messages, assistant text, tool calls, system/tool state, and the recent tail remain intact. Signed/opaque reasoning on APIs such as Anthropic Messages is never rewritten individually.
- **Background preparation and idle trigger** — background passes start at `background.minBlockTokens` (default `2048`) instead of the foreground threshold; later background rounds lower it dynamically toward `background.minBlockTokensFloor` (default `1024`, range 0–10,000,000, capped at `background.minBlockTokens`) according to estimated context added since the latest background pass marker for the same model and since the last full compaction. Previously skipped smaller blocks become eligible (not guaranteed to be compressed), while already block-edited targets remain excluded; middle compaction can still span them because their projected summaries are part of the chunk. When `background.enabled` is true, an idle timer also starts a background soft pass shortly before the prompt-cache lifetime expires (or after `background.idleTriggerMinutes`, default `5`, if the model has no advertised cache TTL). If the user returns before the timer fires, interactive/RPC input cancels it; if they return after the background drafts complete, the drafts are applied before the next request so the cold-cache miss sees the smaller repacked context. Extension-originated input (`source: "extension"`) and background tools such as `bash-tmux` do not cancel or postpone the idle timer; manual compaction, model/tree changes, settings changes, and extension shutdown still cancel it.
- **Middle compaction** (enabled by default) selects complete user-to-assistant conversation spans outside the protected leading/recent tails and collapses each span into a user marker plus an assistant summary, omitting its middle entries. It can run on pass 1 when block share is below `minCompressiblePercent`, and on later passes. Selection uses model guidance and may skip spans containing images, incomplete tool exchanges, or pending edits; existing middle-compressed spans are not recompressed. Chunks may include previously block-compressed entries (their projected summaries), and middle summarizers receive the full chunk text, including reasoning and complete tool outputs, so external summarizers see that content.

| Setting | Default | Meaning |
| --- | --- | --- |
| `softCompaction.minCompressiblePercent` | `50` | Minimum percent of projected context in eligible blocks before a soft pass starts. |
| `softCompaction.minSavingPercent` | `20` | Minimum percentage reduction required for a block or middle-chunk summary to be applied. Set `0` to accept any positive saving. |
| `softCompaction.minBlockTokens` | `1024` | Skip reasoning/tool-result blocks estimated below this size before any summary request. `0` disables the prefilter. |
| `softCompaction.reasoningSummary` | `structured` | How compressed reasoning is kept: `structured` (branches/evidence/confidence in an assistant text block), `prose` (plain text summary), `drop` (remove reasoning blocks without calling the summarizer), or `thinking` (legacy opt-in inside `thinking`/`reasoning_content`, with format-mimicry risk). |
| `softCompaction.minFreePercent` | `30` | Target free context after a soft pass (of the model context window). If a soft pass leaves less and soft-pass budget remains, the next pass runs immediately in the same turn. |
| `softCompaction.maxPasses` | `3` | Maximum foreground/blocking soft passes per branch since the last full compaction (pass 1 block pass, passes 2..`maxPasses` middle passes). Background passes use `background.maxPasses` and do not consume this budget. After this, the full compaction path runs. |
| `softCompaction.keepRecentTokens` | `20000` | Most recent projected tokens left untouched; a message that crosses the boundary is kept whole. |
| `softCompaction.concurrency` | `4` | Maximum parallel summary requests for foreground/manual passes (1–16). Up to 8 blocks are batched into one request; multiple batches and oversized blocks run concurrently up to this limit. |
| `softCompaction.summarizer` | `"self"` | Default summary model: `"self"` or `{ "provider": "...", "model": "..." }`. |
| `softCompaction.fallbackSummarizer` | none | Optional fallback model tried when the primary summarizer fails. |
| `softCompaction.models` | `{}` | Exact `provider/modelId` policies. Only listed models use soft compaction. |
| `models[...].compress` | required | Non-empty list of `"reasoning"`, `"toolResults"`. `reasoning` is applied only to same-model `openai-completions` messages with a plain reasoning field signature; other APIs and opaque/signed reasoning keep reasoning intact. Compressed reasoning is stored as an assistant text block, not in the thinking channel, so the model does not imitate summary annotations in later reasoning. |
| `models[...].summarizer` / `fallbackSummarizer` | inherit | Optional per-model overrides for the global summary models. |
| `models[...].minCompressiblePercent` / `minSavingPercent` / `minBlockTokens` / `minFreePercent` / `maxPasses` / `keepRecentTokens` | inherit | Optional numeric overrides. |
| `models[...].reasoningSummary` | inherit | Optional per-model override for `reasoningSummary`. |
| `softCompaction.middleCompaction.enabled` | `true` | Allow whole middle conversation spans to be selected for summarization. Can run on pass 1 if block share is below `minCompressiblePercent`, and on later passes; it sends full chunk text (including reasoning/tool outputs) to the summarizer and is more lossy than block compression. Set `false` for tool-result-only strategies such as Claude. |
| `softCompaction.middleCompaction.keepLeadingTokens` | `4000` | Leading tokens kept intact (a message crossing the boundary is kept whole). |
| `softCompaction.middleCompaction.minChunkTokens` | `1000` | Minimum token size of a complete user-message span to be offered for selection. |
| `softCompaction.middleCompaction.maxSelectionRounds` | `3` | Maximum select-and-summarize rounds per middle pass while trying to reach the context target. |
| `softCompaction.background.enabled` | `false` | Start preparing soft-compaction drafts in the background once occupancy reaches `startPercent`, without blocking the agent. |
| `softCompaction.background.startPercent` | `50` | Context-window occupancy percentage (1–99) that starts a background soft pass. Must stay below Pi's compaction threshold to be useful. |
| `softCompaction.background.concurrency` | `2` | Separate parallel request budget for background summaries (1–16). Keep a free slot for the main agent when the summarizer and agent share a provider limit. |
| `softCompaction.background.maxPasses` | `3` | Maximum background soft passes per branch since the last full compaction; separate from foreground `maxPasses`. |
| `softCompaction.background.minBlockTokens` | `2048` | Initial minimum block size for a background soft pass (0–10,000,000). Background concurrency is lower, so it skips more small blocks than foreground passes. |
| `softCompaction.background.minBlockTokensFloor` | `1024` | Lower bound (0–10,000,000, capped at `minBlockTokens`) for the dynamic background threshold. On later background rounds after a same-model background marker since the last full compaction, threshold is `clamp(minBlockTokens - growth, minBlockTokensFloor, minBlockTokens)`, where `growth` is estimated context added since that marker's `tokensAfter`. Previously skipped blocks become eligible; already block-edited targets stay excluded, while whole middle spans may include their projected summaries. |
| `softCompaction.background.idleTriggerMinutes` | `5` | Idle delay before starting background soft compaction (0–1440; `0` disables idle triggering). If the active model advertises a `promptCache` lifetime, the timer fires at ~90% of that lifetime; otherwise it uses this fallback (default 5 minutes). |

Example:

```json
{
  "softCompaction": {
    "minCompressiblePercent": 50,
    "minSavingPercent": 20,
    "minBlockTokens": 1024,
    "reasoningSummary": "structured",
    "minFreePercent": 30,
    "maxPasses": 3,
    "keepRecentTokens": 20000,
    "concurrency": 4,
    "summarizer": { "provider": "opencode-go", "model": "deepseek-v4.1-flash" },
    "middleCompaction": {
      "enabled": true,
      "keepLeadingTokens": 4000,
      "minChunkTokens": 1000,
      "maxSelectionRounds": 3
    },
    "background": {
      "enabled": true,
      "startPercent": 50,
      "concurrency": 2,
      "maxPasses": 3,
      "minBlockTokens": 2048,
      "minBlockTokensFloor": 1024,
      "idleTriggerMinutes": 5
    },
    "fallbackSummarizer": { "provider": "llama-swap", "model": "qwen4-35b-a3b-q4_k_xl" },
    "models": {
      "deepinfra/zai-org/GLM-5.3": { "compress": ["reasoning", "toolResults"] },
      "llama-swap/qwen4-35b-a3b-q4_k_xl": { "compress": ["reasoning", "toolResults"] },
      "claude-bridge/claude-sonnet-5-6": { "compress": ["toolResults"] }
    }
  }
}
```

Soft summarization batches respect the smallest context window and request byte limit among the usable configured primary and fallback models and leave room for the clamped summary output. Summarizers that cannot fit even a minimal framed request for the selected blocks are ignored. Blocks whose estimated original size is below `minBlockTokens` are skipped before batching, avoiding wasted summary requests for tiny outputs. A summary that saves less than `minSavingPercent` of its original block/chunk is discarded rather than applied, avoiding tiny rewrites such as a 100-token block compressed to 90 tokens. Summary requests do not inherit the active model's thinking level and do not impose a custom output-token cap, so hidden reasoning cannot consume the answer budget and Pi uses the model's default limit clamped to the remaining context window. If a summarizer still returns an incomplete or truncated summary, that same model is retried once before trying the next summarizer. Usage is recorded as `adaptive-compact:soft` with the actual summarizer provider/model. Proposed edits are committed only when the resulting projected context fits below Pi's compaction threshold; otherwise, after trying an unused fallback model, the edits are discarded and the existing full compaction path runs on the original context. Pending boundary edits are never overwritten, and the soft pass is skipped for incomplete assistant responses such as `length` stops. Settings validation rejects unknown fields in `softCompaction` and invalid model keys or bounds.

In the TUI, `/adaptive-compact` → **Compact now** lets you choose **Soft compaction** or **Full compaction**. **Soft compaction** runs the same soft pass budget on demand, even below the automatic threshold (or when automatic compaction is disabled): it requires a Pi-native route, a `softCompaction.models` entry for the active model, no active checkpoint claim, and remaining `maxPasses` budget, and appends its `context_edit`/marker entries directly. On a middle pass with no need to reach the automatic target, the first selection round still selects at least one eligible middle chunk. If no edits are produced, the menu reports that nothing changed; if soft compaction cannot apply, it reports the reason and leaves **Full compaction** available. **Full compaction** always invokes Pi's regular manual compaction path.

## Timeouts

On Responses routes, **Request timeout** limits each of these waits, not the entire Pi session:

1. At the automatic threshold, Pi waits for the remaining time on a pending background request, including its final account check. If the result was ready before the threshold, the account check gets one full timeout starting at the threshold. A timeout here discards the result and allows foreground compaction.
2. Foreground compaction gets one timeout for authentication, the remote request and retries. Manual compaction starts here. If a dispatched request times out, **Summarize** can still recover a compatible checkpoint through the same provider. Otherwise, a foreground timeout cancels compaction and preserves history.
3. Same-provider checkpoint recovery gets a separate timeout for authentication, setup and the summary request together. If this timeout expires before the summary request starts, the extension preserves history. If the summary request fails or times out, [Pi-native compaction](../README.md#checkpoint-recovery) can take over.

If all three stages are needed, the extension can wait up to three timeout periods at the automatic threshold (15 minutes by default). Transferring a checkpoint through its issuer uses a single timeout for authentication and transfer.

After a switch to Pi native, the issuer request and authentication share one timeout. The native summary gets a separate timeout. A timeout does not qualify as an outage. The TUI choice stays open until you respond or the operation is cancelled. These limits assume a responsive event loop. They do not cover ordinary Pi-native compaction or other extensions.

Cancelling stops the extension from waiting. It cannot guarantee that an underlying credential read or provider request stops, or prevent charges for a dispatched request.

## Custom APIs

Use `apiProfiles` only if the provider documents Codex Responses compatibility. Use the exact non-built-in API ID. See the [validation rules](../src/settings.ts) for ID restrictions. This example maps the API name `custom-responses` to its profile:

```json
{
  "apiProfiles": {
    "custom-responses": "codex-responses-v1"
  }
}
```

## Async compaction

Enable background requests only if you accept [sending history early and paying for unused work](../README.md#async-compaction). Navigating the session tree can cancel a pending or ready job. If Pi has not claimed it, a later eligible turn can start another billable request.

- **Async threshold:** Choose a percentage of the **full** context window, before subtracting Pi's reserve. Leave time before Pi's own threshold. Use JSON for a value outside the menu presets.
- **Async root only:** Limit background costs with `pi-subagents`. Without `PI_SUBAGENT_DEPTH` from the launcher, the extension cannot distinguish a subagent from the main agent. A normal session fork is not a subagent.

This example sets the threshold to 75% and excludes detected subagents without changing the default protocol:

```json
{
  "asyncCompaction": true,
  "modelAsyncCompactThresholdPercent": 75,
  "asyncCompactionRootOnly": true
}
```

**To stop background requests without losing replay**, set `asyncCompaction` to `false` and keep `enabled` set to `true`. Run `/reload` after manual edits.

### Async decisions

With async enabled, look for `details.asyncDecision` on the session's committed Remote V2 automatic threshold compaction. It records the final decision, not each attempt. If the field is absent, do not infer adoption from usage or checkpoint version alone.

| Code | Meaning |
| --- | --- |
| `ready` | Pi used a background result that was ready at the threshold. |
| `waited` | Pi waited for a pending background result and used it. |
| `foreground_tree` | Tree navigation cancelled an unclaimed job. Further navigation before a replacement starts keeps this reason. |
| `foreground_image` | Compressed Codex tool images blocked preparation and still required WebSocket at the threshold. |
| `foreground_budget` | The [estimated context](./architecture.md#background-preparation) did not fit below Pi's reserve boundary. |
| `foreground_pairing` | The snapshot or later messages had an unsuccessful assistant turn or incomplete tool exchange. |
| `foreground_invalid` | The request identity, branch, route or replay checks failed. |
| `foreground_failed` | Preparation or a required check failed or timed out. |
| `foreground_no_job` | No usable job or more specific reason was available. |

## Relationship to Codex configuration

The names below are for comparison. This extension does **not** read `~/.codex/config.toml`.

| Codex setting | Extension behavior |
| --- | --- |
| `features.async_compaction.enabled` | `asyncCompaction` |
| `features.async_compaction.model_async_compact_threshold_percent` | `modelAsyncCompactThresholdPercent` |
| `features.async_compaction_root_only` | `asyncCompactionRootOnly` |
| `model_auto_compact_token_limit` | Not duplicated. Pi's own compaction threshold remains authoritative. |
| `model_auto_compact_token_limit_scope` | Not supported; Pi extensions do not own Codex's compact-window lineage. |
| `compact_prompt` / `experimental_compact_prompt_file` | Not imported; opaque checkpoints are generated by the server. |
| `features.token_budget` | Not supported; token-budget context reset is a different experimental strategy. |

### Remote V2 routing

In the examined Codex CLI source, Remote V2 uses the resolved Responses route. ChatGPT/Codex OAuth defaults to the Codex backend. API keys default to the OpenAI API. For the same request format on a compatible API-key backend in Pi, set `protocol` to `"remote-v2"`.

Pi's OpenAI ChatGPT token-sharing OAuth is a different grant. Neither an API label nor the Codex CLI source establishes compaction permission for that grant. See [ChatGPT OAuth rejection](../README.md#chatgpt-oauth-rejection).
