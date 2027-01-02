import assert from "node:assert/strict";
import {
  type Api,
  type AssistantMessage,
  createAssistantMessageEventStream,
  type Model,
  type ToolResultMessage,
  type Usage,
} from "@earendil-works/pi-ai";
import { convertMessages } from "@earendil-works/pi-ai/api/openai-completions";
import { SessionManager, type SessionEntry, type TurnEndEvent } from "@earendil-works/pi-coding-agent";
import { test, vi } from "vitest";
import { createMockContext, createMockPi } from "../../../test/support.js";
import { createAdaptiveCompactExtension } from "../src/adaptive-compact.js";
import {
  MIDDLE_CHUNK_SUMMARY_PREFIX,
  MIDDLE_CHUNK_USER_PREFIX,
  SOFT_PASS_TYPE,
  SOFT_REASONING_PREFIX,
  backgroundNativeSoftCompaction,
  softNativeCompactionNow,
  softPassCount,
} from "../src/native-soft.js";
import {
  type AdaptiveCompactSettingsRuntime,
  type AdaptiveCompactSettingsState,
  DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
  DEFAULT_SOFT_COMPACTION_SETTINGS,
  type SoftBackgroundCompactionSettings,
  type SoftMiddleCompactionSettings,
} from "../src/settings.js";

const USAGE: Usage = {
  input: 10,
  output: 5,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 15,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function modelOf(overrides: Partial<Model<Api>> = {}): Model<Api> {
  return {
    id: "glm-test",
    name: "GLM test",
    provider: "test",
    api: "openai-completions",
    baseUrl: "https://fixture.invalid",
    reasoning: true,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 10_000,
    maxTokens: 2_000,
    ...overrides,
  };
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
    stream.push({ type: "done", reason: "stop", message });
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

function blockIds(prompt: string): string[] {
  return [...prompt.matchAll(/<block[^>]*\bid="([^"]+)"/g)].map((match) => match[1]!);
}

function defaultSummaries(prompt: string): string {
  return blockIds(prompt)
    .map((id) => `<summary id="${id}">\nshort summary\n</summary>`)
    .join("\n");
}

type PolicyOverride = {
  compress?: Array<"reasoning" | "toolResults">;
  summarizer?: "self" | { provider: string; model: string };
  fallbackSummarizer?: "self" | { provider: string; model: string };
  minCompressiblePercent?: number;
  minFreePercent?: number;
  maxPasses?: number;
  keepRecentTokens?: number;
};

function fixture(options: {
  model?: Model<Api>;
  policy?: PolicyOverride;
  tokens?: number | (() => number);
  background?: Partial<SoftBackgroundCompactionSettings>;
  usageContextWindow?: number;
  reserveTokens?: number;
  assistantApi?: Api;
  assistantProvider?: string;
  assistantModel?: string;
  thinkingSignature?: string | null;
  reasoningText?: string;
  userText?: string;
  toolText?: string;
  includeToolImage?: boolean;
  assistantStopReason?: AssistantMessage["stopReason"];
  finalAssistantStopReason?: AssistantMessage["stopReason"];
  select?: (title: string, options: string[]) => Promise<string | undefined>;
  thinkingLevel?: string;
  registryModels?: Model<Api>[];
  middleCompaction?: Partial<SoftMiddleCompactionSettings>;
  finalAssistantText?: string;
  afterMessages?: (
    manager: SessionManager,
    ids: { userId: string; assistantId: string; toolResultId: string; finalAssistantId?: string },
  ) => void;
  onResponse?: (
    call: number,
    model: Model<Api>,
    prompt: string,
    context: unknown,
  ) => AssistantMessage | undefined;
} = {}) {
  const model = options.model ?? modelOf();
  const manager = SessionManager.inMemory("/tmp");
  const userMessage = { role: "user" as const, content: options.userText ?? "keep my request exactly", timestamp: 1 };
  const assistantApi = options.assistantApi ?? model.api;
  const thinkingSignature =
    options.thinkingSignature === null
      ? undefined
      : (options.thinkingSignature ?? (assistantApi === "openai-completions" ? "reasoning_content" : undefined));
  const assistantMessage: AssistantMessage = {
    role: "assistant",
    api: assistantApi,
    provider: options.assistantProvider ?? model.provider,
    model: options.assistantModel ?? model.id,
    content: [
      {
        type: "thinking",
        thinking: options.reasoningText ?? "reasoning-".repeat(1000),
        ...(thinkingSignature ? { thinkingSignature } : {}),
      },
      { type: "text", text: "assistant decision" },
      { type: "toolCall", id: "call-1", name: "bash", arguments: { command: "ls" } },
    ],
    usage: USAGE,
    stopReason: options.assistantStopReason ?? "toolUse",
    timestamp: 2,
  };
  const toolResultMessage: ToolResultMessage = {
    role: "toolResult",
    toolCallId: "call-1",
    toolName: "bash",
    content: [
      { type: "text", text: options.toolText ?? "tool-output-".repeat(1500) },
      ...(options.includeToolImage
        ? [{ type: "image" as const, data: "AQ==", mimeType: "image/png" }]
        : []),
    ],
    isError: false,
    timestamp: 3,
  };
  const userId = manager.appendMessage(userMessage);
  const assistantId = manager.appendMessage(assistantMessage);
  const toolResultId = manager.appendMessage(toolResultMessage);
  let eventAssistantMessage: AssistantMessage = assistantMessage;
  let eventAssistantId = assistantId;
  let eventToolResults: ToolResultMessage[] = [toolResultMessage];
  let eventToolResultIds: string[] = [toolResultId];
  let finalAssistantId: string | undefined;
  if (options.finalAssistantText !== undefined) {
    const finalAssistant: AssistantMessage = {
      role: "assistant",
      api: assistantApi,
      provider: options.assistantProvider ?? model.provider,
      model: options.assistantModel ?? model.id,
      content: [{ type: "text", text: options.finalAssistantText }],
      usage: USAGE,
      stopReason: options.finalAssistantStopReason ?? "stop",
      timestamp: 4,
    };
    finalAssistantId = manager.appendMessage(finalAssistant);
    eventAssistantMessage = finalAssistant;
    eventAssistantId = finalAssistantId;
    eventToolResults = [];
    eventToolResultIds = [];
  }
  options.afterMessages?.(manager, { userId, assistantId, toolResultId, finalAssistantId });

  const registry = new Map<string, Model<Api>>();
  for (const entry of options.registryModels ?? []) registry.set(`${entry.provider}/${entry.id}`, entry);
  registry.set(`${model.provider}/${model.id}`, model);

  const calls: Array<{ model: Model<Api>; prompt: string; context: unknown; options: unknown }> = [];
  const streamSimple = vi.fn((target: Model<Api>, context: any, streamOptions: any) => {
    const prompt = promptTextOf(context);
    calls.push({ model: target, prompt, context, options: streamOptions });
    const custom = options.onResponse?.(calls.length, target, prompt, context);
    const message =
      custom ??
      doneMessage(target, defaultSummaries(prompt));
    return streamForMessage(target, message);
  });

  const ctxInfo = createMockContext({
    model,
    select: options.select,
    thinkingLevel: options.thinkingLevel,
    sessionManager: manager,
    hasUI: true,
    signal: new AbortController().signal,
    getSystemPrompt: () => "system prompt",
    getContextUsage: () => {
      const tokens = typeof options.tokens === "function" ? options.tokens() : (options.tokens ?? 9_950);
      return {
        tokens,
        contextWindow: options.usageContextWindow ?? model.contextWindow,
        percent: (tokens * 100) / (options.usageContextWindow ?? model.contextWindow),
      };
    },
    modelRegistry: {
      streamSimple,
      find: (provider: string, modelId: string) => registry.get(`${provider}/${modelId}`),
      getProvider: () => undefined,
    },
  });

  const mock = createMockPi({ activeTools: [], allTools: [] });
  const appendUsage = vi.fn();
  Object.assign(mock.rawPi, {
    appendUsage,
    getSettings: () => ({
      retry: { enabled: false, maxRetries: 0, baseDelayMs: 0 },
      httpIdleTimeoutMs: 10_000,
      compaction: {
        enabled: true,
        reserveTokens: options.reserveTokens ?? 100,
        keepRecentTokens: 0,
      },
    }),
  });

  const settingsState: AdaptiveCompactSettingsState = {
    kind: "loaded",
    path: "/tmp/soft-test.json",
    document: {},
    settings: {
      ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
      softCompaction: {
        ...DEFAULT_SOFT_COMPACTION_SETTINGS,
        ...(options.policy?.minCompressiblePercent !== undefined
          ? { minCompressiblePercent: options.policy.minCompressiblePercent }
          : {}),
        ...(options.policy?.minFreePercent !== undefined
          ? { minFreePercent: options.policy.minFreePercent }
          : {}),
        ...(options.policy?.maxPasses !== undefined ? { maxPasses: options.policy.maxPasses } : {}),
        ...(options.policy?.keepRecentTokens !== undefined
          ? { keepRecentTokens: options.policy.keepRecentTokens }
          : { keepRecentTokens: 0 }),
        middleCompaction: {
          ...DEFAULT_SOFT_COMPACTION_SETTINGS.middleCompaction,
          ...(options.middleCompaction ?? {}),
        },
        background: {
          ...DEFAULT_SOFT_COMPACTION_SETTINGS.background,
          ...(options.background ?? {}),
        },
        models: {
          [`${model.provider}/${model.id}`]: {
            compress: options.policy?.compress ?? ["reasoning", "toolResults"],
            summarizer: options.policy?.summarizer ?? "self",
            ...(options.policy?.fallbackSummarizer
              ? { fallbackSummarizer: options.policy.fallbackSummarizer }
              : {}),
            ...(options.policy?.minCompressiblePercent !== undefined
              ? { minCompressiblePercent: options.policy.minCompressiblePercent }
              : {}),
            ...(options.policy?.minSavingPercent !== undefined
              ? { minSavingPercent: options.policy.minSavingPercent }
              : {}),
            ...(options.policy?.minBlockTokens !== undefined
              ? { minBlockTokens: options.policy.minBlockTokens }
              : {}),
            ...(options.policy?.reasoningSummary !== undefined
              ? { reasoningSummary: options.policy.reasoningSummary }
              : {}),
            ...(options.policy?.minFreePercent !== undefined
              ? { minFreePercent: options.policy.minFreePercent }
              : {}),
            ...(options.policy?.maxPasses !== undefined ? { maxPasses: options.policy.maxPasses } : {}),
            ...(options.policy?.keepRecentTokens !== undefined
              ? { keepRecentTokens: options.policy.keepRecentTokens }
              : {}),
          },
        },
      },
    },
  };
  const settingsRuntime: AdaptiveCompactSettingsRuntime = {
    get: () => structuredClone(settingsState),
    reload: async () => structuredClone(settingsState),
    update: async (patch) => {
      settingsState.settings = { ...settingsState.settings, ...patch };
      return structuredClone(settingsState);
    },
    flush: async () => {},
  };
  createAdaptiveCompactExtension({ settingsRuntime })(mock.pi);
  const previewContext = () =>
    ({
      contextEntries: manager.buildSessionProjection().entries,
      contextMessages: manager.buildSessionProjection().messages,
      llmMessages: [],
      pendingMessages: [],
      canContinue: false,
    }) as never;
  const turnEvent = (): TurnEndEvent =>
    ({
      type: "turn_end",
      turnIndex: 0,
      message: eventAssistantMessage,
      toolResults: eventToolResults,
      messageEntryId: eventAssistantId,
      toolResultEntryIds: eventToolResultIds,
      outcome: "completed",
      entries: [],
      continue: false,
      context: previewContext(),
    }) as TurnEndEvent;
  const runTurn = async (event = turnEvent()) => {
    const handler = mock.events.get("turn_end")?.[0];
    assert.ok(handler, "turn_end handler should be registered");
    return (await handler(event, ctxInfo.ctx)) as
      | { entries?: Array<Record<string, any>> }
      | undefined;
  };
  const applyEntries = (entries: Array<Record<string, any>> | undefined) => {
    for (const entry of entries ?? []) {
      if (entry.type === "context_edit") {
        manager.appendContextEdit(entry.targetId, entry.replacement);
      } else if (entry.type === "custom") {
        manager.appendCustomEntry(entry.customType, entry.data);
      }
    }
  };
  return {
    model,
    manager,
    userId,
    assistantId,
    toolResultId,
    assistantMessage,
    toolResultMessage,
    ctxInfo,
    mock,
    appendUsage,
    streamSimple,
    calls,
    settingsState,
    finalAssistantId,
    previewContext,
    turnEventForTest: (overrides: Partial<TurnEndEvent> = {}) => ({ ...turnEvent(), ...overrides }),
    assistantMessage,
    userId,
    runTurn,
    applyEntries,
  };
}

test("soft compaction compresses reasoning and tool results in place while preserving user text and tool calls", async () => {
  const h = fixture();
  const result = await h.runTurn();
  const entries = result?.entries ?? [];
  const edits = entries.filter((entry) => entry.type === "context_edit");
  const markers = entries.filter((entry) => entry.type === "custom");
  assert.equal(edits.length, 2);
  assert.deepEqual(
    edits.map((entry) => entry.targetId).sort(),
    [h.assistantId, h.toolResultId].sort(),
  );
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.customType, SOFT_PASS_TYPE);
  assert.equal(markers[0]!.data.pass, 1);
  assert.equal(markers[0]!.data.model, "test/glm-test");
  assert.ok(h.calls.length >= 1);
  for (const call of h.calls) {
    assert.match(call.prompt, /<block /);
    assert.equal(call.options.maxTokens, undefined);
  }

  h.applyEntries(entries);
  const projection = h.manager.buildSessionProjection();
  const messages = projection.messages;
  const user = messages.find((message) => message.role === "user");
  assert.equal(user?.content, "keep my request exactly");
  assert.equal(h.calls[0]!.options.maxTokens, undefined);
  const assistant = messages.find((message) => message.role === "assistant");
  assert.ok(assistant && assistant.role === "assistant");
  assert.equal(assistant.content.some((block) => block.type === "thinking"), false);
  assert.ok(
    assistant.content.some(
      (block) => block.type === "text" && block.text.startsWith(SOFT_REASONING_PREFIX),
    ),
  );
  assert.ok(assistant.content.some((block) => block.type === "text" && block.text === "assistant decision"));
  assert.ok(
    assistant.content.some(
      (block) => block.type === "toolCall" && block.id === "call-1" && block.name === "bash",
    ),
  );
  const compat = {
    supportsStore: false,
    supportsDeveloperRole: false,
    supportsReasoningEffort: true,
    supportsUsageInStreaming: true,
    supportsFinishReason: true,
    maxTokensField: "max_tokens",
    requiresToolResultName: false,
    requiresAssistantAfterToolResult: false,
    requiresNonNullAssistantContent: false,
    requiresToolsWithToolHistory: false,
    requiresThinkingAsText: false,
    requiresReasoningContentOnAssistantMessages: true,
    thinkingFormat: "deepseek",
    openRouterRouting: {},
    vercelGatewayRouting: {},
    chatTemplateKwargs: {},
    chatTemplateArgs: {},
    zaiToolStream: false,
    supportsThinkingTokenBudget: false,
    supportsStrictMode: false,
    supportsOpenAIGrammarTools: false,
    supportsMidConvoSystemMessages: false,
    supportsMidConvoToolAdditions: false,
    sendSessionAffinityHeaders: false,
    sessionAffinityFormat: "openai",
    supportsLongCacheRetention: false,
  };
  const converted = convertMessages(
    h.model as never,
    { systemPrompt: "system prompt", messages: messages as never },
    compat as never,
  ) as Array<Record<string, any>>;
  const convertedAssistant = converted.find((message) => message.role === "assistant" && message.tool_calls);
  assert.equal(convertedAssistant?.reasoning_content, "");
  assert.match(
    String(convertedAssistant?.content ?? ""),
    new RegExp(`^${SOFT_REASONING_PREFIX.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}short summary`),
  );
  assert.match(String(convertedAssistant?.content ?? ""), /assistant decision/);
  const toolResult = messages.find((message) => message.role === "toolResult");
  assert.ok(toolResult && toolResult.role === "toolResult");
  const resultText = toolResult.content
    .filter((block): block is { type: "text"; text: string } => block.type === "text")
    .map((block) => block.text)
    .join("\n");
  assert.match(resultText, /^\[Compressed bash result\]/);
  assert.equal(h.appendUsage.mock.calls.length, 1);
  assert.equal(h.appendUsage.mock.calls[0]![0].kind, "adaptive-compact:soft");
  assert.equal(h.appendUsage.mock.calls[0]![0].provider, "test");
  assert.equal(h.appendUsage.mock.calls[0]![0].model, "glm-test");
  assert.equal(h.appendUsage.mock.calls[0]![0].usage.input, USAGE.input * h.calls.length);
  assert.equal(h.ctxInfo.statuses.get("adaptive-compact"), undefined);
  assert.deepEqual(h.ctxInfo.notifications, []);
  assert.equal(softPassCount(h.manager.getBranch()), 1);
});

test("soft compaction still compresses blocks when the compressible share is below the minimum", async () => {
  const h = fixture({ policy: { minCompressiblePercent: 80 } });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  const markers = (result?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.data.mode, "blocks");
  assert.ok(h.calls.length > 0);
  assert.equal(h.ctxInfo.statuses.get("adaptive-compact"), undefined);
});

test("soft compaction stops after maxPasses and lets the full compaction path take over", async () => {
  const h = fixture({ policy: { maxPasses: 1 } });
  const first = await h.runTurn();
  assert.ok(first?.entries?.some((entry) => entry.type === "context_edit"));
  h.applyEntries(first.entries);
  assert.equal(softPassCount(h.manager.getBranch()), 1);
  const callCount = h.calls.length;

  const secondAssistant: AssistantMessage = {
    ...h.assistantMessage,
    content: [
      { type: "thinking", thinking: "second-reasoning-".repeat(1000) },
      { type: "text", text: "second decision" },
    ],
    timestamp: 10,
  };
  const secondTool: ToolResultMessage = {
    ...h.toolResultMessage,
    content: [{ type: "text", text: "second-tool-output-".repeat(1500) }],
    timestamp: 11,
  };
  const secondAssistantId = h.manager.appendMessage(secondAssistant);
  const secondToolId = h.manager.appendMessage(secondTool);
  const event = {
    type: "turn_end",
    turnIndex: 1,
    message: secondAssistant,
    toolResults: [secondTool],
    messageEntryId: secondAssistantId,
    toolResultEntryIds: [secondToolId],
    outcome: "completed",
    entries: [],
    continue: false,
    context: h.previewContext(),
  } as TurnEndEvent;
  const result = await h.runTurn(event);
  assert.equal(result, undefined);
  assert.equal(h.calls.length, callCount);
});

test("soft compaction uses an external summarizer and falls back when the primary model fails", async () => {
  const primary = modelOf({
    id: "deepseek-summarizer",
    provider: "cheap",
    api: "openai-completions",
    contextWindow: 100_000,
  });
  const fallback = modelOf({
    id: "qwen4-summarizer",
    provider: "llama-swap",
    api: "openai-completions",
    contextWindow: 100_000,
  });
  const h = fixture({
    policy: {
      summarizer: { provider: "cheap", model: "deepseek-summarizer" },
      fallbackSummarizer: { provider: "llama-swap", model: "qwen4-summarizer" },
    },
    registryModels: [primary, fallback],
    onResponse(_call, target) {
      if (target.id === "deepseek-summarizer") {
        return doneMessage(target, "", {
          content: [],
          stopReason: "error",
          errorMessage: "primary unavailable",
        });
      }
      return undefined;
    },
  });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[0]!.model.id, "deepseek-summarizer");
  assert.equal(h.calls[1]!.model.id, "qwen4-summarizer");
  assert.equal(h.appendUsage.mock.calls.length, 2);
  assert.deepEqual(
    h.appendUsage.mock.calls.map((call) => [call[0].provider, call[0].model]).sort(),
    [
      ["cheap", "deepseek-summarizer"],
      ["llama-swap", "qwen4-summarizer"],
    ],
  );
});

test("soft compaction never replaces signed reasoning blocks on Anthropic models", async () => {
  const anthropic = modelOf({
    provider: "claude-bridge",
    id: "claude-sonnet-5-6",
    api: "anthropic-messages",
  });
  const h = fixture({
    model: anthropic,
    assistantApi: "anthropic-messages",
    reasoningText: "secret-reasoning-".repeat(700),
    toolText: "visible-tool-output-".repeat(1300),
    policy: { compress: ["reasoning", "toolResults"] },
  });
  const result = await h.runTurn();
  assert.ok(h.calls.length >= 1);
  assert.ok(h.calls.every((call) => !call.prompt.includes("secret-reasoning-")));
  assert.ok(h.calls.every((call) => call.prompt.includes("visible-tool-output-")));
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  assert.equal(edits.length, 1);
  assert.equal(edits[0]!.targetId, h.toolResultId);
});

test("soft compaction protects the recent tail from keepRecentTokens", async () => {
  const h = fixture({ policy: { keepRecentTokens: 100_000 } });
  const result = await h.runTurn();
  assert.equal(result, undefined);
  assert.equal(h.calls.length, 0);
});

test("soft compaction warning and fallback path when all summarizers fail", async () => {
  const h = fixture({
    onResponse(_call, target) {
      return doneMessage(target, "", {
        content: [],
        stopReason: "error",
        errorMessage: "summarizer down",
      });
    },
  });
  const result = await h.runTurn();
  assert.equal(result, undefined);
  assert.ok(h.calls.length >= 1);
  assert.equal(h.appendUsage.mock.calls.length, 1);
  assert.match(h.ctxInfo.notifications.at(-1)?.message ?? "", /Soft compaction failed; using Pi compaction\./);
  assert.equal(h.ctxInfo.statuses.get("adaptive-compact"), undefined);
});


test("soft compaction ignores pending boundary edits and compaction drafts", async () => {
  const h = fixture();
  const omitted = h.turnEventForTest();
  omitted.entries = [{ type: "context_edit", targetId: h.toolResultId, replacement: null }];
  omitted.context = {
    contextEntries: h.manager
      .buildSessionProjection()
      .entries.filter((entry) => entry.sourceEntry.id !== h.toolResultId),
    contextMessages: [],
    llmMessages: [],
    pendingMessages: [],
    canContinue: false,
  } as never;
  const omittedResult = await h.runTurn(omitted);
  assert.equal(omittedResult, undefined);
  assert.equal(h.calls.length, 0);

  const pendingCompaction = h.turnEventForTest();
  pendingCompaction.entries = [{ type: "compaction", summary: "x", firstKeptEntryId: null }];
  const compactionResult = await h.runTurn(pendingCompaction);
  assert.equal(compactionResult, undefined);
  assert.equal(h.calls.length, 0);
});

test("soft compaction only compresses same-model plain reasoning with a replayable signature", async () => {
  for (const options of [
    { assistantModel: "other-model" },
    { thinkingSignature: null },
    { thinkingSignature: '{"reasoning_opaque":"opaque"}' },
  ]) {
    const h = fixture({
      ...options,
      policy: { compress: ["reasoning"], minCompressiblePercent: 20 },
    });
    const result = await h.runTurn();
    assert.equal(result, undefined);
    assert.equal(h.calls.length, 0);
  }
});

test("soft compaction protects the message that crosses keepRecentTokens", async () => {
  const h = fixture({ policy: { keepRecentTokens: 5_000 } });
  const finalAssistant: AssistantMessage = {
    role: "assistant",
    api: h.model.api,
    provider: h.model.provider,
    model: h.model.id,
    content: [{ type: "text", text: "done" }],
    usage: USAGE,
    stopReason: "stop",
    timestamp: 12,
  };
  const finalId = h.manager.appendMessage(finalAssistant);
  const event = {
    type: "turn_end",
    turnIndex: 1,
    message: finalAssistant,
    toolResults: [],
    messageEntryId: finalId,
    toolResultEntryIds: [],
    outcome: "completed",
    entries: [],
    continue: false,
    context: h.previewContext(),
  } as TurnEndEvent;
  const result = await h.runTurn(event);
  assert.equal(result, undefined);
  assert.equal(h.calls.length, 0);
});

test("soft compaction rejects a summarizer whose context window cannot leave useful output room", async () => {
  const h = fixture({
    model: modelOf({ contextWindow: 5_000, maxTokens: 2_000 }),
    tokens: 4_950,
    toolText: "tool-output-".repeat(1500),
    reasoningText: "reasoning-".repeat(1000),
  });
  const result = await h.runTurn();
  assert.equal(result, undefined);
  assert.equal(h.calls.length, 0);
  assert.match(h.ctxInfo.notifications.at(-1)?.message ?? "", /Soft compaction failed; using Pi compaction\./);
});

test("soft compaction skips length stops before overflow recovery", async () => {
  const h = fixture();
  const event = h.turnEventForTest({ message: { ...h.assistantMessage, stopReason: "length" } });
  const result = await h.runTurn(event);
  assert.equal(result, undefined);
  assert.equal(h.calls.length, 0);
});

test("soft compaction retries with the fallback when the primary summary is not shrinking", async () => {
  const primary = modelOf({
    id: "deepseek-summarizer",
    provider: "cheap",
    api: "openai-completions",
    contextWindow: 100_000,
  });
  const fallback = modelOf({
    id: "qwen4-summarizer",
    provider: "llama-swap",
    api: "openai-completions",
    contextWindow: 100_000,
  });
  const oversized = (prompt: string) =>
    blockIds(prompt)
      .map((id) => {
        const block = prompt.match(new RegExp(`<block id="${id}" kind="([^"]+)"`));
        const kind = block?.[1];
        const text = kind === "reasoning" ? "r".repeat(10_000) : "t".repeat(18_000);
        return `<summary id="${id}">${text}</summary>`;
      })
      .join("\n");
  const h = fixture({
    policy: {
      summarizer: { provider: "cheap", model: "deepseek-summarizer" },
      fallbackSummarizer: { provider: "llama-swap", model: "qwen4-summarizer" },
    },
    registryModels: [primary, fallback],
    onResponse(call, target, prompt) {
      if (target.id === "deepseek-summarizer") return doneMessage(target, oversized(prompt));
      return undefined;
    },
  });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[0]!.model.id, "deepseek-summarizer");
  assert.equal(h.calls[1]!.model.id, "qwen4-summarizer");
});

test("soft compaction discards edits when the final projection still exceeds the threshold", async () => {
  const h = fixture({
    model: modelOf({ contextWindow: 12_000, maxTokens: 1_000 }),
    tokens: 11_950,
    userText: "u".repeat(20_000),
    onResponse(_call, target, prompt) {
      const text = blockIds(prompt)
        .map((id) => {
          const block = prompt.match(new RegExp(`<block id="${id}" kind="([^"]+)"`));
          const kind = block?.[1];
          const summary = kind === "reasoning" ? "r".repeat(9_950) : "t".repeat(17_960);
          return `<summary id="${id}">${summary}</summary>`;
        })
        .join("\n");
      return doneMessage(target, text);
    },
  });
  const result = await h.runTurn();
  assert.equal(result, undefined);
  assert.ok(h.calls.length >= 1);
  assert.equal(h.ctxInfo.statuses.get("adaptive-compact"), undefined);
});

test("soft compaction strips nested summary tags and rejects empty nested summaries", async () => {
  const sanitized = fixture({
    onResponse(_call, target, prompt) {
      const text = blockIds(prompt)
        .map((id) => `<summary id="${id}"><summary id="bad">nested</summary></summary>`)
        .join("\n");
      return doneMessage(target, text);
    },
  });
  const sanitizedResult = await sanitized.runTurn();
  assert.ok(sanitizedResult?.entries?.some((entry) => entry.type === "context_edit"));
  assert.ok(sanitized.calls.length >= 1);

  const empty = fixture({
    onResponse(_call, target, prompt) {
      const text = blockIds(prompt)
        .map((id) => `<summary id="${id}"><summary/></summary>`)
        .join("\n");
      return doneMessage(target, text);
    },
  });
  const emptyResult = await empty.runTurn();
  assert.equal(emptyResult, undefined);
  assert.ok(empty.calls.length >= 1);
  assert.match(empty.ctxInfo.notifications.at(-1)?.message ?? "", /Soft compaction failed; using Pi compaction\./);
});


test("soft compaction uses pending boundary edits for threshold and share accounting", async () => {
  const h = fixture({ userText: "u".repeat(20_000), tokens: 9_950 });
  const event = h.turnEventForTest();
  event.entries = [{ type: "context_edit", targetId: h.userId, replacement: { content: "short" } }];
  event.context = {
    contextEntries: h.manager.buildSessionProjection().entries.map((entry) => {
      if (entry.sourceEntry.id !== h.userId) return entry;
      return {
        ...entry,
        messages: entry.messages.map((message) =>
          message.role === "user" ? { ...message, content: "short" } : message,
        ),
      };
    }),
    contextMessages: [],
    llmMessages: [],
    pendingMessages: [],
    canContinue: false,
  } as never;
  const result = await h.runTurn(event);
  assert.equal(result, undefined);
  assert.equal(h.calls.length, 0);
});

test("soft compaction protects the tail across retained historical compaction entries", async () => {
  const h = fixture({
    policy: { keepRecentTokens: 5_000 },
    afterMessages(manager, ids) {
      manager.appendCompaction("older summary", null, 100, undefined, true);
      manager.appendCompaction("latest summary", ids.userId, 200, undefined, true);
    },
  });
  const result = await h.runTurn();
  assert.equal(result, undefined);
  assert.equal(h.calls.length, 0);
});

test("an unusable fallback summarizer does not disable a usable primary", async () => {
  for (const fallback of [
    modelOf({
      id: "tiny-fallback",
      provider: "local",
      api: "openai-completions",
      contextWindow: 6_144,
      maxTokens: 2_000,
    }),
    modelOf({
      id: "tiny-fallback",
      provider: "local",
      api: "openai-completions",
      contextWindow: 6_528,
      maxTokens: 2_048,
    }),
    modelOf({
      id: "tiny-fallback",
      provider: "local",
      api: "openai-completions",
      contextWindow: 6_656,
      maxTokens: 2_048,
    }),
    modelOf({
      id: "tiny-fallback",
      provider: "local",
      api: "openai-completions",
      contextWindow: 100_000,
      maxTokens: 2_000,
      inputLimits: { maxRequestBytes: 5_300 },
    }),
  ]) {
    const primary = modelOf({
      id: "deepseek-summarizer",
      provider: "cheap",
      api: "openai-completions",
      contextWindow: 100_000,
    });
    const h = fixture({
      policy: {
        summarizer: { provider: "cheap", model: "deepseek-summarizer" },
        fallbackSummarizer: { provider: "local", model: "tiny-fallback" },
      },
      registryModels: [primary, fallback],
    });
    const result = await h.runTurn();
    assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
    assert.equal(h.calls.length, 1);
    assert.equal(h.calls[0]!.model.id, "deepseek-summarizer");
    const marker = result.entries.find((entry) => entry.type === "custom");
    assert.deepEqual(marker?.data?.summarizers, ["cheap/deepseek-summarizer"]);
  }
});


test("intermediate soft pass selects whole middle chunks", async () => {
  const h = fixture({
    tokens: 8_650,
    reserveTokens: 3_000,
    finalAssistantText: `final answer ${"detail ".repeat(800)}`,
    toolText: `${"tool-output-".repeat(1500)}TAIL_MARKER_UNIQUE`,
    middleCompaction: { keepLeadingTokens: 0 },
    policy: { maxPasses: 3 },
    afterMessages(manager) {
      manager.appendCustomEntry(SOFT_PASS_TYPE, { pass: 1, mode: "blocks" });
    },
    onResponse(_call, target, prompt) {
      if (prompt.startsWith("Select whole conversation chunks")) {
        const line = prompt.split("\n").find((part) => part.startsWith("{"));
        const chunk = JSON.parse(line ?? "{}") as { id?: string };
        return doneMessage(target, `<selection>\n<chunk id="${chunk.id ?? ""}"/>\n</selection>`);
      }
      return undefined;
    },
  });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  const markers = (result?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.data.mode, "middle");
  assert.equal(markers[0]!.data.pass, 2);
  assert.deepEqual(markers[0]!.data.chunks, [h.userId]);
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  const byTarget = new Map(edits.map((entry) => [entry.targetId, entry.replacement]));
  const firstUserEdit = byTarget.get(h.userId);
  assert.ok(firstUserEdit);
  const firstText = firstUserEdit.content
    .filter((block: any) => block.type === "text")
    .map((block: any) => block.text)
    .join("\n");
  assert.ok(firstText.startsWith(MIDDLE_CHUNK_USER_PREFIX));
  assert.equal(byTarget.get(h.assistantId), null);
  assert.equal(byTarget.get(h.toolResultId), null);
  const lastEdit = byTarget.get(h.finalAssistantId!);
  assert.ok(lastEdit);
  const lastText = lastEdit.content
    .filter((block: any) => block.type === "text")
    .map((block: any) => block.text)
    .join("\n");
  assert.ok(lastText.startsWith(MIDDLE_CHUNK_SUMMARY_PREFIX));
  assert.match(lastText, /short summary/);
  const selectionCall = h.calls.find((call) => call.prompt.startsWith("Select whole conversation chunks"));
  assert.ok(selectionCall);
  const summaryPrompts = h.calls
    .filter((call) => call.prompt.includes("<block "))
    .map((call) => call.prompt)
    .join("\n");
  assert.match(summaryPrompts, /TAIL_MARKER_UNIQUE/);
  h.applyEntries(result.entries);
  assert.equal(softPassCount(h.manager.getBranch()), 2);
  assert.equal(h.appendUsage.mock.calls.length, 1);
  assert.ok((h.appendUsage.mock.calls[0]![0].usage.input ?? 0) >= 20);
  assert.equal(h.ctxInfo.statuses.get("adaptive-compact"), undefined);
});

test("intermediate soft pass falls back to the block pass when middle compaction is disabled", async () => {
  const h = fixture({
    middleCompaction: { enabled: false },
    policy: { maxPasses: 3 },
    afterMessages(manager) {
      manager.appendCustomEntry(SOFT_PASS_TYPE, { pass: 1, mode: "blocks" });
    },
  });
  const result = await h.runTurn();
  const markers = (result?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.data.mode, "blocks");
  assert.equal(markers[0]!.data.pass, 2);
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  assert.equal(edits.length, 2);
});


test("middle compaction uses the triggering usage for the initial deficit", async () => {
  const h = fixture({
    finalAssistantText: "final answer",
    middleCompaction: { keepLeadingTokens: 0 },
    policy: { maxPasses: 3 },
    afterMessages(manager) {
      manager.appendCustomEntry(SOFT_PASS_TYPE, { pass: 1, mode: "blocks" });
    },
    onResponse(_call, target, prompt) {
      if (prompt.startsWith("Select whole conversation chunks")) {
        return doneMessage(target, `<selection>\n<chunk id="${h.userId}"/>\n</selection>`);
      }
      return undefined;
    },
  });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "custom" && entry.data.mode === "middle"));
  assert.ok(h.calls.some((call) => call.prompt.startsWith("Select whole conversation chunks")));
});

test("middle compaction malformed selection falls through to the block pass", async () => {
  const h = fixture({
    tokens: 8_650,
    reserveTokens: 3_000,
    finalAssistantText: `final answer ${"detail ".repeat(800)}`,
    middleCompaction: { keepLeadingTokens: 0 },
    policy: { maxPasses: 3 },
    afterMessages(manager) {
      manager.appendCustomEntry(SOFT_PASS_TYPE, { pass: 1, mode: "blocks" });
    },
    onResponse(_call, target, prompt) {
      if (prompt.startsWith("Select whole conversation chunks")) {
        return doneMessage(target, "not a valid selection");
      }
      return undefined;
    },
  });
  const result = await h.runTurn();
  const markers = (result?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.data.mode, "blocks");
  assert.equal(markers[0]!.data.pass, 2);
  assert.equal(h.ctxInfo.notifications.length, 0);
});

test("middle compaction rejects historical incomplete assistant stops and falls back to blocks", async () => {
  const h = fixture({
    finalAssistantText: "final answer",
    assistantStopReason: "length",
    middleCompaction: { keepLeadingTokens: 0 },
    policy: { maxPasses: 3, minCompressiblePercent: 99 },
    afterMessages(manager) {
      manager.appendCustomEntry(SOFT_PASS_TYPE, { pass: 1, mode: "blocks" });
    },
  });
  const result = await h.runTurn();
  const markers = (result?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.data.mode, "blocks");
  assert.equal(h.calls.some((call) => call.prompt.startsWith("Select whole conversation chunks")), false);
});

test("middle compaction excludes chunks containing images and falls back to blocks", async () => {
  const h = fixture({
    finalAssistantText: "final answer",
    includeToolImage: true,
    middleCompaction: { keepLeadingTokens: 0 },
    policy: { maxPasses: 3, minCompressiblePercent: 99 },
    afterMessages(manager) {
      manager.appendCustomEntry(SOFT_PASS_TYPE, { pass: 1, mode: "blocks" });
    },
  });
  const result = await h.runTurn();
  const markers = (result?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.data.mode, "blocks");
  assert.equal(h.calls.some((call) => call.prompt.startsWith("Select whole conversation chunks")), false);
});


test("soft compaction chains a middle pass immediately when free context is below minFreePercent", async () => {
  let selectedId = "";
  const make = (maxPasses: number) =>
    fixture({
      model: modelOf({ contextWindow: 20_000, maxTokens: 2_000 }),
      tokens: 19_050,
      reserveTokens: 1_000,
      userText: "u".repeat(40_000),
      finalAssistantText: "final answer",
      middleCompaction: { keepLeadingTokens: 0 },
      policy: { minCompressiblePercent: 20, minFreePercent: 50, maxPasses },
      onResponse(_call, target, prompt) {
        if (prompt.startsWith("Select whole conversation chunks")) {
          return doneMessage(target, `<selection>\n<chunk id="${selectedId}"/>\n</selection>`);
        }
        return undefined;
      },
    });

  const chained = make(3);
  selectedId = chained.userId;
  const chainedResult = await chained.runTurn();
  const chainedMarkers = (chainedResult?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.deepEqual(
    chainedMarkers.map((entry) => [entry.data.mode, entry.data.pass]),
    [
      ["blocks", 1],
      ["middle", 2],
    ],
  );
  assert.ok(chained.calls.some((call) => call.prompt.startsWith("Select whole conversation chunks")));
  chained.applyEntries(chainedResult?.entries);
  assert.equal(softPassCount(chained.manager.getBranch()), 2);
  const projected = chained.manager.buildSessionProjection().messages;
  assert.equal(projected.length, 2);
  const first = projected[0]!;
  const firstText =
    first.role === "user" && Array.isArray(first.content)
      ? first.content
          .filter((block): block is { type: "text"; text: string } => block.type === "text")
          .map((block) => block.text)
          .join("\n")
      : "";
  assert.match(firstText, /Earlier conversation chunk compressed/);

  const capped = make(1);
  selectedId = capped.userId;
  const cappedResult = await capped.runTurn();
  const cappedMarkers = (cappedResult?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.deepEqual(
    cappedMarkers.map((entry) => [entry.data.mode, entry.data.pass]),
    [["blocks", 1]],
  );
  assert.equal(capped.calls.some((call) => call.prompt.startsWith("Select whole conversation chunks")), false);
});


test("low block share runs middle summarization plus blocks on remaining chunks", async () => {
  let selectedId = "";
  let secondAssistantId = "";
  let secondToolId = "";
  const h = fixture({
    model: modelOf({ contextWindow: 40_000, maxTokens: 2_000 }),
    tokens: 39_500,
    reserveTokens: 1_000,
    finalAssistantText: "answer one",
    middleCompaction: { keepLeadingTokens: 0 },
    policy: { minCompressiblePercent: 80, minFreePercent: 30, maxPasses: 3 },
    afterMessages(manager) {
      manager.appendMessage({ role: "user", content: "second question", timestamp: 5 });
      secondAssistantId = manager.appendMessage({
        role: "assistant",
        api: "openai-completions",
        provider: "test",
        model: "glm-test",
        content: [
          { type: "thinking", thinking: "second-reasoning-".repeat(1000), thinkingSignature: "reasoning_content" },
          { type: "text", text: "second decision" },
          { type: "toolCall", id: "call-2", name: "bash", arguments: { command: "pwd" } },
        ],
        usage: USAGE,
        stopReason: "toolUse",
        timestamp: 6,
      } as AssistantMessage);
      secondToolId = manager.appendMessage({
        role: "toolResult",
        toolCallId: "call-2",
        toolName: "bash",
        content: [{ type: "text", text: "second-tool-output-".repeat(1500) }],
        isError: false,
        timestamp: 7,
      } as ToolResultMessage);
      manager.appendMessage({
        role: "assistant",
        api: "openai-completions",
        provider: "test",
        model: "glm-test",
        content: [{ type: "text", text: "answer two" }],
        usage: USAGE,
        stopReason: "stop",
        timestamp: 8,
      } as AssistantMessage);
    },
    onResponse(_call, target, prompt) {
      if (prompt.startsWith("Select whole conversation chunks")) {
        return doneMessage(target, `<selection>\n<chunk id="${selectedId}"/>\n</selection>`);
      }
      return undefined;
    },
  });
  selectedId = h.userId;
  const result = await h.runTurn();
  const markers = (result?.entries ?? []).filter((entry) => entry.type === "custom");
  assert.equal(markers.length, 1);
  assert.equal(markers[0]!.data.mode, "middle+blocks");
  assert.equal(markers[0]!.data.pass, 1);
  assert.deepEqual(markers[0]!.data.chunks, [h.userId]);
  assert.ok(markers[0]!.data.blockTargets.includes(secondAssistantId));
  assert.ok(markers[0]!.data.blockTargets.includes(secondToolId));
  assert.ok(h.calls.some((call) => call.prompt.startsWith("Select whole conversation chunks")));
  h.applyEntries(result?.entries);
  const projected = h.manager.buildSessionProjection().messages;
  const lastAssistant = projected.at(-1);
  assert.equal(lastAssistant?.role, "assistant");
  assert.equal(lastAssistant?.role === "assistant" ? lastAssistant.content.some((block) => block.type === "thinking") : false, false);
});


test("manual soft compaction bypasses the automatic threshold and can be applied directly", async () => {
  const h = fixture({ tokens: 4_000 });
  const drafts = await softNativeCompactionNow(
    h.mock.pi,
    h.ctxInfo.ctx,
    h.settingsState.settings,
    new AbortController().signal,
    () => true,
  );
  assert.ok(drafts);
  const edits = drafts.filter((entry) => entry.type === "context_edit");
  assert.equal(edits.length, 2);
  h.applyEntries(drafts);
  assert.equal(h.manager.getBranch().filter((entry) => entry.type === "context_edit").length, 2);
});

test("manual soft compaction reports the pass limit instead of silently doing nothing", async () => {
  const h = fixture({ policy: { maxPasses: 1 } });
  const result = await h.runTurn();
  h.applyEntries(result?.entries);
  await assert.rejects(
    softNativeCompactionNow(
      h.mock.pi,
      h.ctxInfo.ctx,
      h.settingsState.settings,
      new AbortController().signal,
      () => true,
    ),
    /pass limit reached; use Full compaction/,
  );
});

test("Compact now menu choice runs soft compaction and appends edits without full compaction", async () => {
  let compactCalls = 0;
  const h = fixture({
    tokens: 4_000,
    select: async (_title, options) => {
      const primary = options.find((option) => option.startsWith("Compact now"));
      if (primary) return primary;
      return options.find((option) => option.startsWith("Soft compaction"));
    },
  });
  Object.assign(h.ctxInfo.ctx, {
    compact: () => {
      compactCalls += 1;
    },
  });
  const command = h.mock.commands.get("adaptive-compact");
  assert.ok(command);
  await command.handler("", h.ctxInfo.ctx);
  assert.equal(compactCalls, 0);
  const branch = h.manager.getBranch();
  assert.equal(branch.filter((entry) => entry.type === "context_edit").length, 2);
  assert.equal(branch.filter((entry) => entry.type === "custom" && entry.customType === SOFT_PASS_TYPE).length, 1);
  assert.equal(h.ctxInfo.notifications.at(-1)?.message, "Soft compaction applied.");
  assert.equal(h.ctxInfo.notifications.at(-1)?.level, "info");
});


test("soft summarizer requests do not inherit the active model thinking level", async () => {
  const model = modelOf({
    provider: "opencode-go",
    id: "deepseek-v4.1-flash",
    contextWindow: 100_000,
    maxTokens: 100_000,
  });
  const h = fixture({
    model,
    tokens: 99_950,
    thinkingLevel: "high",
    policy: { summarizer: "self" },
  });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  assert.ok(h.calls.length >= 1);
  assert.equal(h.calls[0]!.options.reasoning, undefined);
  assert.equal(h.calls[0]!.options.maxTokens, undefined);
});

test("soft compaction retries an incomplete summary once without capping output", async () => {
  const model = modelOf({
    provider: "opencode-go",
    id: "deepseek-v4.1-flash",
    contextWindow: 100_000,
    maxTokens: 100_000,
  });
  const h = fixture({
    model,
    tokens: 99_950,
    policy: { summarizer: "self" },
    onResponse(call, target) {
      if (call === 1) {
        return doneMessage(target, "", { content: [], stopReason: "length" });
      }
      return undefined;
    },
  });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[0]!.options.maxTokens, undefined);
  assert.equal(h.calls[1]!.options.maxTokens, undefined);
});


test("soft compaction batches blocks up to eight and runs batches concurrently", async () => {
  const h = fixture({
    model: modelOf({ contextWindow: 100_000, maxTokens: 100_000 }),
    tokens: 99_950,
    policy: { minCompressiblePercent: 1, minFreePercent: 0, maxPasses: 1 },
    afterMessages(manager) {
      for (let index = 0; index < 12; index++) {
        manager.appendMessage({
          role: "assistant",
          api: "openai-completions",
          provider: "test",
          model: "glm-test",
          content: [
            {
              type: "thinking",
              thinking: `block-${index}-` + "r".repeat(5000),
              thinkingSignature: "reasoning_content",
            },
            { type: "toolCall", id: `extra-call-${index}`, name: "bash", arguments: {} },
          ],
          usage: USAGE,
          stopReason: "toolUse",
          timestamp: 10 + index,
        } as AssistantMessage);
        manager.appendMessage({
          role: "toolResult",
          toolCallId: `extra-call-${index}`,
          toolName: "bash",
          content: [{ type: "text", text: `result-${index}-` + "t".repeat(5000) }],
          isError: false,
          timestamp: 30 + index,
        } as ToolResultMessage);
      }
    },
  });
  h.settingsState.settings.softCompaction.concurrency = 2;
  const ctx = h.ctxInfo.ctx as unknown as {
    modelRegistry: {
      streamSimple: (...args: any[]) => { result: (...args: any[]) => Promise<AssistantMessage> };
    };
  };
  const statusHistory: string[] = [];
  const ui = (h.ctxInfo.ctx as unknown as { ui: { setStatus: (key: string, value: string | undefined) => void } }).ui;
  const originalSetStatus = ui.setStatus.bind(ui);
  ui.setStatus = (key, value) => {
    if (key === "adaptive-compact" && value) statusHistory.push(value);
    originalSetStatus(key, value);
  };
  const originalStreamSimple = ctx.modelRegistry.streamSimple;
  let active = 0;
  let maxActive = 0;
  ctx.modelRegistry.streamSimple = (...args: any[]) => {
    const stream = originalStreamSimple(...args);
    return {
      ...stream,
      async result(...resultArgs: any[]) {
        active += 1;
        maxActive = Math.max(maxActive, active);
        try {
          await new Promise((resolve) => setTimeout(resolve, 15));
          return await stream.result(...resultArgs);
        } finally {
          active -= 1;
        }
      },
    };
  };
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "custom"));
  assert.equal(result?.entries?.filter((entry) => entry.type === "context_edit").length, 26);
  assert.equal(h.calls.length, 4);
  assert.equal(maxActive, 2);
  assert.ok(statusHistory.includes("Soft compaction 4/4…"));
});


test("soft compaction skips summaries that save less than minSavingPercent", async () => {
  const h = fixture({
    policy: { minSavingPercent: 20 },
    onResponse(_call, target, prompt) {
      const text = blockIds(prompt)
        .map((id) => {
          const block = prompt.match(new RegExp(`<block id="${id}" kind="([^"]+)"`));
          const summary = block?.[1] === "reasoning" ? "r".repeat(9_000) : "short summary";
          return `<summary id="${id}">${summary}</summary>`;
        })
        .join("\n");
      return doneMessage(target, text);
    },
  });
  const result = await h.runTurn();
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  assert.equal(edits.length, 1);
  assert.equal(edits[0]!.targetId, h.toolResultId);
});


test("soft compaction skips blocks below minBlockTokens before calling the summarizer", async () => {
  const h = fixture({
    reasoningText: "tiny-reasoning-".repeat(20),
    policy: { minBlockTokens: 256 },
  });
  const result = await h.runTurn();
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  assert.equal(edits.length, 1);
  assert.equal(edits[0]!.targetId, h.toolResultId);
  assert.ok(h.calls.length >= 1);
  assert.ok(h.calls.every((call) => !call.prompt.includes("tiny-reasoning-")));
});


test("soft compaction counts background and foreground passes separately", async () => {
  const h = fixture({ policy: { maxPasses: 1 } });
  const first = await h.runTurn();
  h.applyEntries(first?.entries);
  const afterForeground = h.manager.getBranch();
  assert.equal(softPassCount(afterForeground, "foreground"), 1);
  assert.equal(softPassCount(afterForeground, "background"), 0);
  h.manager.appendCustomEntry(SOFT_PASS_TYPE, {
    pass: 2,
    mode: "blocks",
    background: true,
    tokensBefore: 100,
    tokensAfter: 50,
    reductionTokens: 50,
  });
  const mixed = h.manager.getBranch();
  assert.equal(softPassCount(mixed, "all"), 2);
  assert.equal(softPassCount(mixed, "foreground"), 1);
  assert.equal(softPassCount(mixed, "background"), 1);
});

test("background soft compaction prepares drafts early and commits them once at the next boundary", async () => {
  const h = fixture({
    tokens: 6_000,
    background: { enabled: true, startPercent: 50, concurrency: 2, maxPasses: 3 },
  });
  const first = await h.runTurn();
  assert.equal(first, undefined);
  await new Promise((resolve) => setTimeout(resolve, 10));
  const second = await h.runTurn();
  assert.ok(second?.entries?.some((entry) => entry.type === "context_edit"));
  const marker = second?.entries?.find(
    (entry) => entry.type === "custom" && entry.customType === SOFT_PASS_TYPE,
  );
  assert.equal(marker?.data?.background, true);
  assert.ok(typeof marker?.data?.reductionTokens === "number" && marker.data.reductionTokens > 0);
  h.applyEntries(second?.entries);
  assert.equal(softPassCount(h.manager.getBranch(), "background"), 1);
  assert.equal(softPassCount(h.manager.getBranch(), "foreground"), 0);
});

test("threshold waits for the background job and merges it with a single foreground batch", async () => {
  let currentTokens = 6_000;
  const h = fixture({
    tokens: () => currentTokens,
    background: { enabled: true, startPercent: 50, concurrency: 2, maxPasses: 3 },
  });
  const ctx = h.ctxInfo.ctx as unknown as {
    modelRegistry: { streamSimple: (...args: any[]) => { result: (...args: any[]) => Promise<AssistantMessage> } };
  };
  const originalStreamSimple = ctx.modelRegistry.streamSimple;
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let gateFirst = true;
  ctx.modelRegistry.streamSimple = (...args: any[]) => {
    const stream = originalStreamSimple(...args);
    if (!gateFirst) return stream;
    gateFirst = false;
    return {
      ...stream,
      async result(...resultArgs: any[]) {
        await gate;
        return stream.result(...resultArgs);
      },
    };
  };
  const first = await h.runTurn();
  assert.equal(first, undefined);
  currentTokens = 9_950;
  const pending = h.runTurn();
  await new Promise((resolve) => setTimeout(resolve, 5));
  release();
  const merged = await pending;
  assert.ok(merged?.entries?.some((entry) => entry.type === "context_edit"));
  const marker = merged?.entries?.find(
    (entry) => entry.type === "custom" && entry.customType === SOFT_PASS_TYPE,
  );
  assert.equal(marker?.data?.background, true);
});


test("soft compaction retries omitted block summaries by splitting the batch", async () => {
  const h = fixture({
    model: modelOf({ contextWindow: 100_000, maxTokens: 100_000 }),
    tokens: 99_950,
    policy: { minCompressiblePercent: 1, minFreePercent: 0, maxPasses: 1 },
    onResponse(call, target, prompt) {
      const ids = blockIds(prompt);
      const selected = call === 1 ? ids.slice(0, 1) : ids;
      const text = selected.map((id) => `<summary id="${id}">short summary</summary>`).join("\n");
      return doneMessage(target, text);
    },
  });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  assert.equal(edits.length, 2);
  assert.equal(h.calls.length, 3);
});


test("soft compaction keeps successful summaries when another block keeps failing", async () => {
  const h = fixture({
    model: modelOf({ contextWindow: 100_000, maxTokens: 100_000 }),
    tokens: 99_950,
    policy: { minCompressiblePercent: 1, minFreePercent: 0, maxPasses: 1 },
    onResponse(_call, target, prompt) {
      const ids = blockIds(prompt);
      if (ids.length !== 1) {
        // Simulate a batch-level response omitting one of the blocks.
        const text = ids.slice(0, 1).map((id) => `<summary id="${id}">short summary</summary>`).join("\n");
        return doneMessage(target, text);
      }
      const [id] = ids;
      if (id === h.toolResultId) {
        return doneMessage(target, `<summary id="${id}"><summary/></summary>`);
      }
      return doneMessage(target, `<summary id="${id}">short summary</summary>`);
    },
  });
  const result = await h.runTurn();
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  assert.equal(edits.length, 1);
  assert.equal(edits[0]!.targetId, h.assistantId);
  assert.ok(h.calls.length >= 4);
});


test("soft compaction removes overlapping read tool output deterministically", async () => {
  const lines = Array.from({ length: 30 }, (_, index) => `line-${index + 1}-${"x".repeat(90)}`);
  let firstResultId = "";
  let secondResultId = "";
  const h = fixture({
    model: modelOf({ contextWindow: 100_000, maxTokens: 100_000 }),
    tokens: 99_950,
    policy: { minBlockTokens: 1024, minCompressiblePercent: 1, minFreePercent: 0, maxPasses: 1 },
    afterMessages(manager) {
      manager.appendMessage({
        role: "assistant",
        api: "openai-completions",
        provider: "test",
        model: "glm-test",
        content: [{ type: "toolCall", id: "read-1", name: "read", arguments: { path: "/tmp/demo.txt", offset: 1, limit: 20 } }],
        usage: USAGE,
        stopReason: "toolUse",
        timestamp: 20,
      } as AssistantMessage);
      firstResultId = manager.appendMessage({
        role: "toolResult",
        toolCallId: "read-1",
        toolName: "read",
        content: [{ type: "text", text: lines.slice(0, 20).join("\n") }],
        isError: false,
        timestamp: 21,
      } as ToolResultMessage);
      manager.appendMessage({
        role: "assistant",
        api: "openai-completions",
        provider: "test",
        model: "glm-test",
        content: [{ type: "toolCall", id: "read-2", name: "read", arguments: { path: "/tmp/demo.txt", offset: 11, limit: 20 } }],
        usage: USAGE,
        stopReason: "toolUse",
        timestamp: 22,
      } as AssistantMessage);
      secondResultId = manager.appendMessage({
        role: "toolResult",
        toolCallId: "read-2",
        toolName: "read",
        content: [{ type: "text", text: lines.slice(10, 30).join("\n") }],
        isError: false,
        timestamp: 23,
      } as ToolResultMessage);
    },
  });
  const result = await h.runTurn();
  const edits = (result?.entries ?? []).filter((entry) => entry.type === "context_edit");
  const second = edits.find((entry) => entry.targetId === secondResultId);
  assert.ok(second);
  const text = (second.replacement.content as Array<{ type: string; text?: string }>)
    .map((block) => block.text ?? "")
    .join("");
  assert.match(text, /Duplicate read output for \/tmp\/demo\.txt lines 11-20 omitted/);
  assert.ok(text.includes(firstResultId.slice(0, 8)));
  assert.ok(text.includes(lines[29]!));
  assert.equal(edits.some((entry) => entry.targetId === firstResultId), false);
  // The duplicated range itself is gone from the later result.
  assert.equal(text.includes(lines[12]!), false);
});

test("background soft compaction uses its own minBlockTokens threshold", async () => {
  const h = fixture({
    model: modelOf({ contextWindow: 10_000, maxTokens: 2_000 }),
    tokens: 6_000,
    reasoningText: "r".repeat(6_000),
    toolText: "t".repeat(6_000),
    background: { enabled: true, startPercent: 50, concurrency: 2, maxPasses: 3, minBlockTokens: 2_048 },
  });
  const result = await backgroundNativeSoftCompaction(
    h.mock.pi,
    h.ctxInfo.ctx,
    h.settingsState.settings,
    h.manager.buildSessionProjection().entries,
    6_000,
    9_900,
    7_000,
    h.manager.getBranch(),
    new AbortController().signal,
    () => true,
  );
  assert.equal(result, undefined);
  assert.equal(h.calls.length, 0);
});


test("structured reasoning summary prompts include branches, rejection evidence and confidence", async () => {
  const h = fixture({ policy: { reasoningSummary: "structured" } });
  const result = await h.runTurn();
  assert.ok(result?.entries?.some((entry) => entry.type === "context_edit"));
  assert.ok(h.calls.length >= 1);
  const prompt = h.calls[0]!.prompt;
  assert.match(prompt, /Required summary format:/);
  assert.match(prompt, /Hypotheses:/);
  assert.match(prompt, /rejected\|chosen/);
  assert.match(prompt, /confidence: verified\|unverified/);
  assert.match(prompt, /Do not invent verification/);
});

test("reasoningSummary drop removes thinking blocks without sending them to the summarizer", async () => {
  const h = fixture({ policy: { reasoningSummary: "drop" } });
  const result = await h.runTurn();
  const edit = (result?.entries ?? []).find(
    (entry) => entry.type === "context_edit" && entry.targetId === h.assistantId,
  );
  assert.ok(edit && edit.type === "context_edit" && edit.replacement);
  const blocks = (edit.replacement.content as Array<{ type: string }>) ?? [];
  assert.equal(blocks.some((block) => block.type === "thinking"), false);
  assert.ok(blocks.some((block) => block.type === "toolCall"));
  assert.ok(h.calls.every((call) => !call.prompt.includes("reasoning-")));
});

test("reasoningSummary thinking opt-in keeps compressed reasoning in the thinking channel", async () => {
  const h = fixture({ policy: { reasoningSummary: "thinking" } });
  const result = await h.runTurn();
  const edit = (result?.entries ?? []).find(
    (entry) => entry.type === "context_edit" && entry.targetId === h.assistantId,
  );
  assert.ok(edit && edit.type === "context_edit" && edit.replacement);
  const blocks = (edit.replacement.content as Array<{ type: string; thinking?: string; thinkingSignature?: string }>) ?? [];
  const thinking = blocks.find((block) => block.type === "thinking");
  assert.ok(thinking);
  assert.ok(thinking.thinking?.startsWith(SOFT_REASONING_PREFIX));
  assert.equal(thinking.thinkingSignature, "reasoning_content");
});

test("idle background soft compaction starts after the idle delay and applies drafts before the next request", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  try {
    const h = fixture({
      tokens: 3_000,
      background: { enabled: true, startPercent: 50, concurrency: 2, maxPasses: 3 },
    });
    assert.equal(await h.runTurn(), undefined);
    const settled = h.mock.events.get("agent_settled")?.[0];
    assert.ok(settled);
    await settled({ type: "agent_settled", aborted: false }, h.ctxInfo.ctx);
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    for (let i = 0; i < 20; i++) await Promise.resolve();
    assert.ok(h.calls.length >= 1);
    const contextHandler = h.mock.events.get("context_with_system")?.[0];
    assert.ok(contextHandler);
    const response = (await contextHandler(
      { type: "context_with_system", messages: h.manager.buildSessionProjection().messages },
      h.ctxInfo.ctx,
    )) as { messages?: Array<{ role: string; content?: unknown }> } | undefined;
    assert.ok(response?.messages);
    const branch = h.manager.getBranch();
    assert.ok(branch.some((entry) => entry.type === "context_edit"));
    const marker = branch.find((entry) => entry.type === "custom" && entry.customType === SOFT_PASS_TYPE);
    assert.equal(marker?.data?.background, true);
    assert.ok(
      response.messages.some(
        (message) =>
          message.role === "assistant" &&
          Array.isArray(message.content) &&
          message.content.some(
            (block: { type?: string; text?: string }) =>
              block.type === "text" && typeof block.text === "string" && block.text.startsWith(SOFT_REASONING_PREFIX),
          ),
      ),
    );
  } finally {
    vi.useRealTimers();
  }
});

test("user activity cancels the pending idle background soft compaction timer", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  try {
    const h = fixture({
      tokens: 3_000,
      background: { enabled: true, startPercent: 50, concurrency: 2, maxPasses: 3 },
    });
    assert.equal(await h.runTurn(), undefined);
    const settled = h.mock.events.get("agent_settled")?.[0];
    const input = h.mock.events.get("input")?.[0];
    assert.ok(settled && input);
    await settled({ type: "agent_settled", aborted: false }, h.ctxInfo.ctx);
    await input({ type: "input", text: "hello", source: "interactive" }, h.ctxInfo.ctx);
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    for (let i = 0; i < 10; i++) await Promise.resolve();
    assert.equal(h.calls.length, 0);
  } finally {
    vi.useRealTimers();
  }
});

test("extension and background activity does not cancel or postpone the idle timer", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  try {
    const h = fixture({
      tokens: 3_000,
      background: { enabled: true, startPercent: 50, concurrency: 2, maxPasses: 3 },
    });
    assert.equal(await h.runTurn(), undefined);
    const settled = h.mock.events.get("agent_settled")?.[0];
    const input = h.mock.events.get("input")?.[0];
    assert.ok(settled && input);
    await settled({ type: "agent_settled", aborted: false }, h.ctxInfo.ctx);
    await input({ type: "input", text: "background task update", source: "extension" }, h.ctxInfo.ctx);
    await vi.advanceTimersByTimeAsync(3 * 60_000);
    await settled({ type: "agent_settled", aborted: false }, h.ctxInfo.ctx);
    await vi.advanceTimersByTimeAsync(2 * 60_000);
    for (let i = 0; i < 20; i++) await Promise.resolve();
    assert.ok(h.calls.length >= 1);
  } finally {
    vi.useRealTimers();
  }
});

test("background soft compaction lowers minBlockTokens on later rounds based on added context", async () => {
  let mediumId = "";
  const h = fixture({
    tokens: 6_000,
    background: {
      enabled: true,
      startPercent: 50,
      concurrency: 2,
      maxPasses: 3,
      minBlockTokens: 1_536,
      minBlockTokensFloor: 1_024,
    },
    middleCompaction: { enabled: false },
    afterMessages(manager) {
      manager.appendMessage({
        role: "assistant",
        api: "openai-completions",
        provider: "test",
        model: "glm-test",
        content: [{ type: "toolCall", id: "medium-call", name: "bash", arguments: { command: "cat medium" } }],
        usage: USAGE,
        stopReason: "toolUse",
        timestamp: 10,
      } as AssistantMessage);
      mediumId = manager.appendMessage({
        role: "toolResult",
        toolCallId: "medium-call",
        toolName: "bash",
        content: [{ type: "text", text: "m".repeat(5_000) }],
        isError: false,
        timestamp: 11,
      } as ToolResultMessage);
    },
  });
  const signal = new AbortController().signal;
  const first = await backgroundNativeSoftCompaction(
    h.mock.pi,
    h.ctxInfo.ctx,
    h.settingsState.settings,
    h.manager.buildSessionProjection().entries,
    6_000,
    9_900,
    7_000,
    h.manager.getBranch(),
    signal,
    () => true,
  );
  assert.ok(first);
  const marker1 = first.find((entry) => entry.type === "custom" && entry.customType === SOFT_PASS_TYPE);
  assert.ok(marker1 && marker1.type === "custom");
  assert.equal(marker1.data?.minBlockTokens, 1_536);
  assert.equal(
    first.some((entry) => entry.type === "context_edit" && entry.targetId === mediumId),
    false,
  );
  h.applyEntries(first);
  h.manager.appendMessage({
    role: "user",
    content: [{ type: "text", text: "g".repeat(3_000) }],
    timestamp: 100,
  });
  const second = await backgroundNativeSoftCompaction(
    h.mock.pi,
    h.ctxInfo.ctx,
    h.settingsState.settings,
    h.manager.buildSessionProjection().entries,
    6_500,
    9_900,
    7_000,
    h.manager.getBranch(),
    signal,
    () => true,
  );
  assert.ok(second);
  const marker2 = second.find((entry) => entry.type === "custom" && entry.customType === SOFT_PASS_TYPE);
  assert.ok(marker2 && marker2.type === "custom");
  assert.equal(marker2.data?.minBlockTokens, 1_024);
  assert.ok(second.some((entry) => entry.type === "context_edit" && entry.targetId === mediumId));
  const previousTargets = new Set(marker1.data?.targets as string[]);
  const currentTargets = marker2.data?.targets as string[];
  assert.ok(currentTargets.every((target) => !previousTargets.has(target)));
});

test("an empty background round does not permanently block later stronger rounds", async () => {
  let mediumId = "";
  const h = fixture({
    tokens: 6_000,
    background: {
      enabled: true,
      startPercent: 50,
      concurrency: 2,
      maxPasses: 3,
      minBlockTokens: 1_536,
      minBlockTokensFloor: 1_024,
    },
    middleCompaction: { enabled: false },
    afterMessages(manager) {
      manager.appendMessage({
        role: "assistant",
        api: "openai-completions",
        provider: "test",
        model: "glm-test",
        content: [{ type: "toolCall", id: "medium-call", name: "bash", arguments: { command: "cat medium" } }],
        usage: USAGE,
        stopReason: "toolUse",
        timestamp: 10,
      } as AssistantMessage);
      mediumId = manager.appendMessage({
        role: "toolResult",
        toolCallId: "medium-call",
        toolName: "bash",
        content: [{ type: "text", text: "m".repeat(5_000) }],
        isError: false,
        timestamp: 11,
      } as ToolResultMessage);
    },
  });
  const flush = () => new Promise((resolve) => setTimeout(resolve, 10));
  // First background round compresses the larger blocks and skips the 1250-token medium block.
  assert.equal(await h.runTurn(), undefined);
  await flush();
  const first = await h.runTurn();
  h.applyEntries(first?.entries);
  const firstMarker = h.manager
    .getBranch()
    .find((entry) => entry.type === "custom" && entry.customType === SOFT_PASS_TYPE);
  assert.ok(firstMarker && firstMarker.type === "custom");
  assert.equal(
    h.manager.getBranch().some((entry) => entry.type === "context_edit" && entry.targetId === mediumId),
    false,
  );
  const callsAfterFirst = h.calls.length;

  // Small growth (~100 tokens) lowers threshold only to ~1436, still skipping the medium block.
  h.manager.appendMessage({ role: "user", content: [{ type: "text", text: "s".repeat(400) }], timestamp: 100 });
  assert.equal(await h.runTurn(), undefined);
  await flush();
  assert.equal(h.calls.length, callsAfterFirst);
  // Consume the empty completed job.
  assert.equal(await h.runTurn(), undefined);
  await flush();

  // Further growth brings total since the last marker above 512 tokens -> floor 1024.
  h.manager.appendMessage({ role: "user", content: [{ type: "text", text: "g".repeat(2_500) }], timestamp: 101 });
  assert.equal(await h.runTurn(), undefined);
  await flush();
  assert.ok(h.calls.length > callsAfterFirst);
  const committed = await h.runTurn();
  assert.ok(
    committed?.entries?.some((entry) => entry.type === "context_edit" && entry.targetId === mediumId),
  );
});
