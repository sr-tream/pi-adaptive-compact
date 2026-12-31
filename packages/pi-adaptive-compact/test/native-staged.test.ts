import assert from "node:assert/strict";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
  type Api,
  type AssistantMessage,
  createAssistantMessageEventStream,
  type Model,
  type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext, SessionBeforeCompactEvent } from "@earendil-works/pi-coding-agent";
import { test, vi } from "vitest";
import { createMockContext, createMockPi } from "../../../test/support.js";
import { createAdaptiveCompactExtension } from "../src/adaptive-compact.js";
import { stagedNativeCompaction } from "../src/native-staged.js";
import {
  type AdaptiveCompactSettingsRuntime,
  type AdaptiveCompactSettingsState,
  DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
} from "../src/settings.js";

const API = "anthropic-messages";
const USAGE: Usage = {
  input: 10,
  output: 5,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 15,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function fixtureModel(overrides: Partial<Model<Api>> = {}): Model<Api> {
  return {
    id: "fixture-native",
    name: "Fixture native",
    provider: "fixture",
    api: API,
    baseUrl: "https://fixture.invalid",
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 8000,
    maxTokens: 1000,
    ...overrides,
  };
}

function user(text: string): AgentMessage {
  return { role: "user", content: text, timestamp: 1 };
}

function doneMessage(model: Model<Api>, text: string, overrides: Partial<AssistantMessage> = {}): AssistantMessage {
  return {
    role: "assistant",
    api: model.api,
    provider: model.provider,
    model: model.id,
    content: [{ type: "text", text }],
    usage: USAGE,
    stopReason: "stop",
    timestamp: 1,
    ...overrides,
  };
}

function streamForMessage(model: Model<Api>, message: AssistantMessage) {
  const stream = createAssistantMessageEventStream();
  if (message.stopReason === "error" || message.stopReason === "aborted") {
    stream.push({ type: "error", reason: "error", error: message });
  } else {
    stream.push({ type: "done", reason: message.stopReason === "length" ? "length" : "stop", message });
  }
  return stream;
}

function promptTextOf(context: { messages: Array<{ role: string; content: unknown }> }): string {
  for (const message of context.messages) {
    if (message.role !== "user") continue;
    if (typeof message.content === "string") return message.content;
    if (Array.isArray(message.content)) {
      return message.content
        .flatMap((part) => (part && typeof part === "object" && "text" in part ? [String(part.text)] : []))
        .join("\n");
    }
  }
  return "";
}

function fixture(options: {
  model?: Model<Api>;
  textLength?: number;
  messageCount?: number;
  split?: boolean;
  previousSummary?: string;
  customInstructions?: string;
  onResponse?: (
    call: number,
    model: Model<Api>,
    context: { messages: Array<{ role: string; content: unknown }> },
  ) => AssistantMessage | undefined;
  settings?: Partial<typeof DEFAULT_ADAPTIVE_COMPACT_SETTINGS>;
  storedFileOps?: { readFiles: string[]; modifiedFiles: string[] };
  retry?: { enabled: boolean; maxRetries: number; baseDelayMs: number };
  rawMessages?: AgentMessage[];
} = {}) {
  const model = options.model ?? fixtureModel();
  const messages =
    options.rawMessages ??
    Array.from({ length: options.messageCount ?? 12 }, (_, index) =>
      user(`marker-${index} ${"x".repeat(options.textLength ?? 1200)}`),
    );
  const turnPrefixMessages = options.split
    ? [user(`turn-prefix-0 ${"t".repeat(options.textLength ?? 1200)}`), user(`turn-prefix-1 ${"t".repeat(1200)}`)]
    : [];
  const keptTail = messages.at(-1)!;
  const keptEntryId = `m${messages.length - 1}`;
  const messagesToSummarize = messages.slice(0, -1);
  const calls: Array<{
    model: Model<Api>;
    context: any;
    options: any;
    prompt: string;
    response?: AssistantMessage;
  }> = [];
  const streamSimple = vi.fn((target: Model<Api>, context: any, streamOptions: any) => {
    const prompt = promptTextOf(context);
    const call: (typeof calls)[number] = { model: target, context, options: streamOptions, prompt };
    calls.push(call);
    const custom = options.onResponse?.(calls.length, target, context);
    if (custom) {
      call.response = custom;
      return streamForMessage(target, custom);
    }
    const kind = prompt.startsWith("# Conversation") ? "turn" : "history";
    call.response = doneMessage(target, `${kind}-summary-${calls.length}`);
    return streamForMessage(target, call.response);
  });
  const provider = { id: model.provider, streamSimple };
  const mock = createMockPi({ activeTools: [], allTools: [] });
  Object.assign(mock.rawPi, {
    getSettings: () => ({
      retry: options.retry ?? { enabled: false, maxRetries: 0, baseDelayMs: 0 },
    }),
  });
  const messageEntries = messages.map((message, index) => ({
    type: "message" as const,
    id: `m${index}`,
    parentId: index === 0 ? (options.storedFileOps ? "c0" : null) : `m${index - 1}`,
    timestamp: new Date(index + 1).toISOString(),
    message,
  }));
  const branchEntries = [
    ...(options.storedFileOps
      ? [
          {
            type: "compaction" as const,
            id: "c0",
            parentId: null,
            timestamp: new Date(0).toISOString(),
            summary: "prior summary",
            firstKeptEntryId: "m0",
            tokensBefore: 100,
            details: options.storedFileOps,
            fromHook: true,
          },
        ]
      : []),
    ...messageEntries,
  ];
  const ctx = {
    model,
    thinkingLevel: "off",
    hasUI: false,
    cwd: "/tmp",
    modelRegistry: { streamSimple, getProvider: () => provider },
    getContextUsage: () => ({ tokens: null, percent: null, contextWindow: model.contextWindow }),
    getSystemPrompt: () => "system prompt",
    ui: { setStatus: vi.fn(), notify: vi.fn() },
    sessionManager: {
      getSessionId: () => "session",
      getBranch: () => branchEntries,
    },
  } as unknown as ExtensionContext;
  const event: SessionBeforeCompactEvent = {
    type: "session_before_compact",
    reason: "manual",
    willRetry: false,
    branchEntries,
    customInstructions: options.customInstructions,
    signal: new AbortController().signal,
    preparation: {
      firstKeptEntryId: keptEntryId,
      messagesToSummarize,
      turnPrefixMessages,
      isSplitTurn: !!options.split,
      tokensBefore: 12345,
      previousSummary: options.previousSummary,
      fileOps: { read: new Set(["read.ts"]), written: new Set(["written.ts"]), edited: new Set(["edit.ts"]) },
      settings: { enabled: true, reserveTokens: 1600, keepRecentTokens: 100 },
    },
  };
  const settings: AdaptiveCompactSettingsState = {
    kind: "loaded",
    path: "/tmp/unused-adaptive-compact.json",
    document: {},
    settings: { ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS, ...options.settings },
  };
  const settingsRuntime: AdaptiveCompactSettingsRuntime = {
    get: () => structuredClone(settings),
    reload: async () => structuredClone(settings),
    update: async (patch) => {
      settings.settings = { ...settings.settings, ...patch };
      return structuredClone(settings);
    },
    flush: async () => {},
  };
  return {
    model,
    messages,
    messagesToSummarize,
    keptTail,
    turnPrefixMessages,
    event,
    ctx,
    mock,
    provider,
    streamSimple,
    calls,
    settings,
    settingsRuntime,
    run: () => stagedNativeCompaction(mock.pi, event, ctx, event.signal, () => true),
  };
}

test("staged native compaction summarizes large history in multiple budgeted chunks", async () => {
  const h = fixture();
  const result = await h.run();
  assert.ok(h.calls.length > 1, `expected multiple chunks, got ${h.calls.length}`);
  const budget = h.model.contextWindow - h.event.preparation.settings.reserveTokens - 4096;
  for (const call of h.calls) {
    assert.ok(Buffer.byteLength(call.prompt) <= budget * 3, "prompt exceeds derived token budget");
  }
  assert.match(h.calls[0]!.prompt, /<conversation>/);
  assert.doesNotMatch(h.calls[0]!.prompt, /<previous-summary>/);
  for (const call of h.calls.slice(1)) {
    assert.match(call.prompt, /<previous-summary>/);
    assert.match(call.prompt, /history-summary-/);
  }
  assert.equal(
    result.summary,
    `history-summary-${h.calls.length}\n\n<read-files>\nread.ts\n</read-files>\n\n<modified-files>\nedit.ts\nwritten.ts\n</modified-files>`,
  );
  assert.equal(result.firstKeptEntryId, "m11");
  assert.equal(result.tokensBefore, 12345);
  assert.deepEqual(result.details, { readFiles: ["read.ts"], modifiedFiles: ["edit.ts", "written.ts"] });
  assert.equal(result.usage?.input, USAGE.input * h.calls.length);
  assert.equal(result.usage?.output, USAGE.output * h.calls.length);
  const combined = h.calls.map((call) => call.prompt).join("\n");
  for (let index = 0; index < h.messagesToSummarize.length; index++) {
    assert.match(combined, new RegExp(`marker-${index} `));
  }
});

test("staged native compaction continues from previous summary and carries a split-turn prefix", async () => {
  const h = fixture({
    split: true,
    previousSummary: "prior-summary",
    customInstructions: "Focus on tests",
    messageCount: 10,
  });
  const result = await h.run();
  assert.match(h.calls[0]!.prompt, /<previous-summary>\nprior-summary\n<\/previous-summary>/);
  assert.match(h.calls[0]!.prompt, /Additional focus: Focus on tests/);
  const turnCalls = h.calls.filter((call) => call.prompt.startsWith("# Conversation"));
  assert.ok(turnCalls.length >= 1);
  assert.match(turnCalls[0]!.prompt, /# Instructions/);
  assert.match(turnCalls[0]!.prompt, /turn-prefix-0/);
  assert.match(result.summary, /history-summary-/);
  assert.match(result.summary, /\n\n---\n\n\*\*Turn Context \(split turn\):\*\*\n\n/);
  assert.match(result.summary, /turn-summary-/);
});

test("staged native compaction splits an oversized chunk after a provider context overflow", async () => {
  let overflowed = false;
  const h = fixture({
    messageCount: 4,
    textLength: 1200,
    onResponse(call, model, context) {
      const prompt = promptTextOf(context);
      if (!overflowed && prompt.includes("marker-0") && prompt.includes("marker-2")) {
        overflowed = true;
        return doneMessage(model, "", {
          content: [],
          stopReason: "error",
          errorMessage: "prompt is too long: 999999 tokens > 100000 maximum",
        });
      }
      return undefined;
    },
  });
  const result = await h.run();
  assert.equal(overflowed, true);
  assert.ok(h.calls.length >= 2);
  assert.match(result.summary, /history-summary-/);
  const successfulPrompts = h.calls
    .filter((call) => call.response?.stopReason === "stop")
    .map((call) => call.prompt)
    .join("\n");
  for (let index = 0; index < 3; index++) assert.match(successfulPrompts, new RegExp(`marker-${index}`));
});

test("session_before_compact replaces native compaction for non-Responses providers", async () => {
  const h = fixture();
  createAdaptiveCompactExtension({ settingsRuntime: h.settingsRuntime })(h.mock.pi);
  const handler = h.mock.events.get("session_before_compact")?.[0];
  const context = createMockContext({
    model: h.model,
    hasUI: true,
    getSystemPrompt: () => "system prompt",
    getContextUsage: () => ({ tokens: null, percent: null, contextWindow: h.model.contextWindow }),
    modelRegistry: {
      streamSimple: h.streamSimple,
      getProvider: () => h.provider,
    },
    sessionManager: {
      getSessionId: () => "session",
      getBranch: () => h.event.branchEntries,
    },
  });
  const result = (await handler?.(h.event, context.ctx)) as { compaction?: { summary?: string; details?: unknown } };
  assert.ok(result?.compaction);
  assert.match(result.compaction.summary ?? "", /history-summary-/);
  assert.deepEqual(result.compaction.details, {
    readFiles: ["read.ts"],
    modifiedFiles: ["edit.ts", "written.ts"],
  });
  assert.deepEqual(context.notifications, []);
  assert.equal(context.statuses.get("adaptive-compact"), undefined);
});

test("session_before_compact falls back to Pi compaction when staged compaction fails", async () => {
  const h = fixture({
    onResponse(call, model) {
      if (call === 1) {
        return doneMessage(model, "", { content: [], stopReason: "error", errorMessage: "provider unavailable" });
      }
      return undefined;
    },
  });
  createAdaptiveCompactExtension({ settingsRuntime: h.settingsRuntime })(h.mock.pi);
  const handler = h.mock.events.get("session_before_compact")?.[0];
  const context = createMockContext({
    model: h.model,
    hasUI: true,
    getSystemPrompt: () => "system prompt",
    getContextUsage: () => ({ tokens: null, percent: null, contextWindow: h.model.contextWindow }),
    modelRegistry: {
      streamSimple: h.streamSimple,
      getProvider: () => h.provider,
    },
    sessionManager: {
      getSessionId: () => "session",
      getBranch: () => h.event.branchEntries,
    },
  });
  const result = await handler?.(h.event, context.ctx);
  assert.equal(result, undefined);
  assert.match(context.notifications.at(-1)?.message ?? "", /Staged compaction failed; using Pi compaction\./);
  assert.equal(context.statuses.get("adaptive-compact"), undefined);
});

test("persistent provider context overflow stops after bounded retries", async () => {
  const h = fixture({
    messageCount: 4,
    textLength: 1200,
    onResponse(_call, model) {
      return doneMessage(model, "", {
        content: [],
        stopReason: "error",
        errorMessage: "prompt is too long: 999999 tokens > 100000 maximum",
      });
    },
  });
  await assert.rejects(h.run(), /too long|overflow/i);
  assert.ok(h.calls.length >= 2);
  assert.ok(h.calls.length <= 18, `expected bounded retries, got ${h.calls.length}`);
});

test("staged compaction preserves file operations stored by earlier compactions", async () => {
  const h = fixture({
    messageCount: 4,
    storedFileOps: { readFiles: ["old-read.ts"], modifiedFiles: ["old-edit.ts"] },
  });
  const result = await h.run();
  assert.deepEqual(result.details, {
    readFiles: ["old-read.ts", "read.ts"],
    modifiedFiles: ["edit.ts", "old-edit.ts", "written.ts"],
  });
});

test("staged compaction accounts completed stage usage before failing final budget validation", async () => {
  const h = fixture({ messageCount: 4, textLength: 120 });
  const appendUsage = vi.fn();
  Object.assign(h.mock.rawPi, { appendUsage });
  const tail = h.event.branchEntries.at(-1);
  assert.ok(tail && tail.type === "message" && tail.message.role === "user");
  tail.message.content = "k".repeat(16_000);
  await assert.rejects(h.run(), /budget/);
  assert.ok(h.calls.length >= 1);
  assert.equal(appendUsage.mock.calls.length, 1);
  assert.equal(appendUsage.mock.calls[0]![0].kind, "adaptive-compact:staged");
  assert.equal(appendUsage.mock.calls[0]![0].usage.input, USAGE.input * h.calls.length);
});

test("chunk splitting preserves surrogate pairs and full content", async () => {
  const emoji = "😀";
  const text = `start ${emoji.repeat(4000)} end`;
  const h = fixture({ rawMessages: [user(text), user("tail")] });
  await h.run();
  assert.ok(h.calls.length > 1);
  const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
  let totalEmoji = 0;
  for (const call of h.calls) {
    assert.equal(loneSurrogate.test(call.prompt), false);
    totalEmoji += call.prompt.match(new RegExp(emoji, "g"))?.length ?? 0;
  }
  assert.equal(totalEmoji, 4000);
});

test("retry error usage is accumulated alongside the successful retry", async () => {
  const h = fixture({
    messageCount: 3,
    retry: { enabled: true, maxRetries: 1, baseDelayMs: 0 },
    onResponse(call, model) {
      if (call === 1) {
        return doneMessage(model, "", {
          content: [],
          stopReason: "error",
          errorMessage: "terminated",
        });
      }
      return undefined;
    },
  });
  const result = await h.run();
  assert.equal(h.calls.length, 2);
  assert.equal(result.usage?.input, USAGE.input * 2);
  assert.equal(result.usage?.output, USAGE.output * 2);
});
