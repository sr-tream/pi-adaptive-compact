import assert from "node:assert/strict";
import {
  type Api,
  type AssistantMessage,
  createAssistantMessageEventStream,
  type Model,
  type ToolResultMessage,
  type Usage,
} from "@earendil-works/pi-ai";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { test, vi } from "vitest";
import { createMockContext, createMockPi } from "../../../test/support.js";
import { createCheckpointDetails, fallbackSummary } from "../src/checkpoint.js";
import { repackRemoteCheckpoint } from "../src/checkpoint-repack.js";
import { DEFAULT_ADAPTIVE_COMPACT_SETTINGS, DEFAULT_SOFT_COMPACTION_SETTINGS } from "../src/settings.js";

const USAGE: Usage = {
  input: 1,
  output: 1,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 2,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function modelOf(overrides: Partial<Model<Api>> = {}): Model<Api> {
  return {
    id: "target-model",
    name: "Target model",
    provider: "target",
    api: "openai-completions",
    baseUrl: "https://target.invalid",
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 6_000,
    maxTokens: 2_000,
    ...overrides,
  };
}

function doneMessage(model: Model<Api>, text: string): AssistantMessage {
  return {
    role: "assistant",
    api: model.api,
    provider: model.provider,
    model: model.id,
    content: [{ type: "text", text }],
    usage: USAGE,
    stopReason: "stop",
    timestamp: 1,
  };
}

function streamFor(model: Model<Api>, text: string) {
  const stream = createAssistantMessageEventStream();
  stream.push({ type: "done", reason: "stop", message: doneMessage(model, text) });
  return stream;
}

function fixture(options: { contextWindow?: number; enabled?: boolean } = {}) {
  const target = modelOf({ contextWindow: options.contextWindow ?? 6_000 });
  const summarizer = modelOf({
    provider: "opencode-go",
    id: "deepseek-v4.1-flash",
    contextWindow: 100_000,
    maxTokens: 100_000,
  });
  const manager = SessionManager.inMemory("/tmp");
  for (let index = 0; index < 4; index++) {
    manager.appendMessage({ role: "user", content: `question-${index}-` + "u".repeat(8_000), timestamp: index * 4 + 1 });
    manager.appendMessage({
      role: "assistant",
      api: "openai-completions",
      provider: "target",
      model: "target-model",
      content: [{ type: "text", text: "a".repeat(8_000) }],
      usage: USAGE,
      stopReason: "stop",
      timestamp: index * 4 + 2,
    });
  }
  const kept = { role: "user" as const, content: "recent visible request", timestamp: 100 };
  const keptId = manager.appendMessage(kept);
  const details = createCheckpointDetails({
    provider: "issuer",
    api: "openai-responses",
    profile: "openai-responses-v1",
    modelId: "issuer-model",
    protocol: "remote-v2",
    replacementHistory: [{ type: "compaction", encrypted_content: "opaque" }],
    keptMessages: [kept],
    checkpointId: "checkpoint-repack-fixture",
  });
  manager.appendCompaction(fallbackSummary(details.checkpointId), keptId, 50_000, details, true);
  manager.appendMessage({ role: "user", content: "continue", timestamp: 101 });

  const calls: Array<{ model: Model<Api>; prompt: string }> = [];
  const streamSimple = vi.fn((model: Model<Api>, context: any) => {
    const prompt = context.messages
      .flatMap((message: any) =>
        typeof message.content === "string"
          ? [message.content]
          : message.content.flatMap((block: any) => (block.type === "text" ? [block.text] : [])),
      )
      .join("\n");
    calls.push({ model, prompt });
    let text: string;
    if (prompt.includes("Select whole conversation chunks")) {
      const ids = prompt
        .split("\n")
        .filter((part) => part.startsWith("{"))
        .map((line) => (JSON.parse(line) as { id?: string }).id)
        .filter((id): id is string => typeof id === "string");
      text = `<selection>\n${ids.map((id) => `<chunk id="${id}"/>`).join("\n")}\n</selection>`;
    } else {
      const ids = [...prompt.matchAll(/<block[^>]*\bid="([^"]+)"/g)].map((match) => match[1]!);
      text = ids.map((id) => `<summary id="${id}">short middle summary</summary>`).join("\n");
    }
    return streamFor(model, text);
  });
  const ctxInfo = createMockContext({
    model: target,
    sessionManager: manager,
    getContextUsage: () => ({ tokens: 10_000, contextWindow: target.contextWindow, percent: 100 }),
    getSystemPrompt: () => "system",
    modelRegistry: {
      streamSimple,
      find: (provider: string, modelId: string) =>
        provider === summarizer.provider && modelId === summarizer.id ? summarizer : target,
    },
  });
  const mock = createMockPi({ activeTools: [], allTools: [] });
  Object.assign(mock.rawPi, {
    getSettings: () => ({
      retry: { enabled: false, maxRetries: 0, baseDelayMs: 0 },
      httpIdleTimeoutMs: 10_000,
      compaction: { enabled: true, reserveTokens: 100, keepRecentTokens: 0 },
    }),
    appendUsage: vi.fn(),
  });
  const settings = {
    ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
    enabled: true,
    checkpointRepack: {
      enabled: options.enabled ?? true,
      model: { provider: summarizer.provider, model: summarizer.id },
    },
    softCompaction: {
      ...DEFAULT_SOFT_COMPACTION_SETTINGS,
      keepRecentTokens: 0,
      minChunkTokens: 100,
      minBlockTokens: 10_000,
      middleCompaction: {
        ...DEFAULT_SOFT_COMPACTION_SETTINGS.middleCompaction,
        enabled: false,
        keepLeadingTokens: 0,
        minChunkTokens: 100,
        maxSelectionRounds: 1,
      },
    },
  };
  return { target, summarizer, manager, ctxInfo, mock, settings, calls, streamSimple };
}

test("checkpoint repack skips soft compaction when restored context fits the threshold", async () => {
  const h = fixture({ contextWindow: 1_000_000 });
  const result = await repackRemoteCheckpoint(
    h.mock.pi,
    h.ctxInfo.ctx,
    h.settings,
    new AbortController().signal,
    () => true,
  );
  assert.ok(result);
  assert.equal(result.edits.length, 0);
  assert.equal(result.usedMiddleCompaction, false);
  assert.equal(h.calls.length, 0);
  assert.match(result.summary, /repacked into local history/);
  assert.equal(result.details.kind, "adaptive-compact:repack-v1");
});

test("checkpoint repack uses middle-only soft compaction with the dedicated model above threshold", async () => {
  const h = fixture({ contextWindow: 6_000 });
  const result = await repackRemoteCheckpoint(
    h.mock.pi,
    h.ctxInfo.ctx,
    h.settings,
    new AbortController().signal,
    () => true,
  );
  assert.ok(result);
  assert.ok(result.edits.length > 0);
  assert.equal(result.usedMiddleCompaction, true);
  assert.ok(h.calls.length > 0);
  assert.ok(h.calls.every((call) => call.model.provider === h.summarizer.provider));
  assert.ok(h.calls.every((call) => call.model.id === h.summarizer.id));
  assert.ok(h.calls.some((call) => call.prompt.includes("Select whole conversation chunks")));
  assert.ok(
    h.calls.every(
      (call) => !call.prompt.includes('kind="reasoning"') && !call.prompt.includes('kind="toolResult"'),
    ),
  );
});
