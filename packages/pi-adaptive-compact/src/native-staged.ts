import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
  type AssistantMessage,
  contentText,
  getCurrentSystemMessage,
  getSystemMessageText,
  getToolStateChanges,
  isContextOverflow,
  type Message,
  normalizeContext,
  PI_ATTRIBUTION,
  retryAssistantCall,
  type TranscriptContext,
  type Usage,
  uuidv7,
} from "@earendil-works/pi-ai";
import {
  buildSessionProjection,
  type CompactionResult,
  convertToLlm,
  type ExtensionAPI,
  type ExtensionContext,
  estimateTokens,
  type FileOperations,
  type SessionBeforeCompactEvent,
  type SessionEntry,
  serializeConversation,
  SettingsManager,
  VERSION,
} from "@earendil-works/pi-coding-agent";
import { projectedKeptMessages } from "./checkpoint-projection.js";
import { activeTools } from "./compaction-request.js";
import { MAX_COMPACTION_ITEM_BYTES } from "./protocol.js";

const CONTEXT_HEADROOM_TOKENS = 4096;
const REQUEST_OVERHEAD_BYTES = 4096;

const SUMMARIZATION_SYSTEM_PROMPT = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.`;

const SUMMARIZATION_PROMPT = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

const UPDATE_SUMMARIZATION_INSTRUCTIONS = `Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

const UPDATE_SUMMARIZATION_PROMPT = `The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

${UPDATE_SUMMARIZATION_INSTRUCTIONS}`;

const TURN_PREFIX_SUMMARIZATION_PROMPT = `The messages above are earlier context from an ongoing conversation. Later messages are stored separately and do not need to be reconstructed.

Create a concise checkpoint of the user's request and the progress shown above. This checkpoint will be placed before the later messages so the conversation can continue with the necessary context.

## Original Request
[What did the user ask for?]

## Progress So Far
- [Key decisions and work completed in these messages]

## Context Needed to Continue
- [Information from these messages needed to understand the later work]

Only summarize information explicitly present above. Do not infer or recreate later messages.`;

const TURN_PREFIX_UPDATE_PROMPT = `The messages above are NEW earlier messages from the same ongoing conversation to incorporate into the existing checkpoint provided in <previous-summary> tags.

RULES:
- PRESERVE all existing information from the previous checkpoint
- ADD new progress, decisions, and context from the new messages
- PRESERVE exact file paths, function names, and error messages

Use this EXACT format:

## Original Request
[Preserve the original request]

## Progress So Far
- [Preserve existing progress and add new work completed in these messages]

## Context Needed to Continue
- [Preserve existing context and add new information needed for later work]

Only summarize information explicitly present above. Do not infer or recreate later messages.`;

function truncateForSummary(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, maxChars)}\n\n[... ${text.length - maxChars} more characters truncated]`;
}

function requestSize(messages: Message[]) {
  let imageBytes = 0;
  let imageTokens = 0;
  const visible = messages.map((message) => {
    if (message.role === "toolResult" || message.role === "user") {
      if (Array.isArray(message.content)) {
        for (const block of message.content) {
          if (block.type !== "image") continue;
          imageBytes += Buffer.byteLength(block.data);
          imageTokens += estimateTokens({ role: "user", content: [block], timestamp: 0 });
        }
      }
      if (message.role === "toolResult")
        return { ...message, details: undefined, nestedCalls: undefined, usage: undefined };
    }
    return message;
  });
  const bytes = Buffer.byteLength(JSON.stringify(visible));
  const tokens = Math.max(
    Math.ceil((bytes - imageBytes) / 3) + imageTokens,
    messages.reduce((sum, message) => sum + estimateTokens(message), 0),
  );
  return { bytes, tokens };
}

function hasUsage(usage: Usage | undefined): usage is Usage {
  if (!usage) return false;
  return Boolean(
    usage.totalTokens ||
      usage.input ||
      usage.output ||
      usage.cacheRead ||
      usage.cacheWrite ||
      usage.cost?.total,
  );
}

function combineUsage(first: Usage, second: Usage): Usage {
  const left = first as Usage & {
    cacheWrite1h?: number;
    reasoning?: number;
    imageOutput?: number;
  };
  const right = second as Usage & {
    cacheWrite1h?: number;
    reasoning?: number;
    imageOutput?: number;
  };
  return {
    input: left.input + right.input,
    output: left.output + right.output,
    cacheRead: left.cacheRead + right.cacheRead,
    cacheWrite: left.cacheWrite + right.cacheWrite,
    ...(left.cacheWrite1h !== undefined || right.cacheWrite1h !== undefined
      ? { cacheWrite1h: (left.cacheWrite1h ?? 0) + (right.cacheWrite1h ?? 0) }
      : {}),
    ...(left.reasoning !== undefined || right.reasoning !== undefined
      ? { reasoning: (left.reasoning ?? 0) + (right.reasoning ?? 0) }
      : {}),
    ...(left.imageOutput !== undefined || right.imageOutput !== undefined
      ? { imageOutput: (left.imageOutput ?? 0) + (right.imageOutput ?? 0) }
      : {}),
    totalTokens: left.totalTokens + right.totalTokens,
    cost: {
      input: left.cost.input + right.cost.input,
      output: left.cost.output + right.cost.output,
      cacheRead: left.cost.cacheRead + right.cost.cacheRead,
      cacheWrite: left.cost.cacheWrite + right.cost.cacheWrite,
      total: left.cost.total + right.cost.total,
      totalFromProvider: left.cost.totalFromProvider === true && right.cost.totalFromProvider === true,
    },
  } as Usage;
}

function computeFileLists(fileOps: FileOperations) {
  const modified = new Set<string>([...fileOps.edited, ...fileOps.written]);
  const readFiles = [...fileOps.read].filter((file) => !modified.has(file)).sort();
  const modifiedFiles = [...modified].sort();
  return { readFiles, modifiedFiles };
}

function formatFileOperations(readFiles: string[], modifiedFiles: string[]): string {
  const sections: string[] = [];
  if (readFiles.length > 0) sections.push(`<read-files>\n${readFiles.join("\n")}\n</read-files>`);
  if (modifiedFiles.length > 0) sections.push(`<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>`);
  return sections.length > 0 ? `\n\n${sections.join("\n\n")}` : "";
}

function buildSummaryContext(promptText: string): TranscriptContext {
  return normalizeContext({
    systemPrompt: SUMMARIZATION_SYSTEM_PROMPT,
    messages: [
      {
        role: "user",
        content: [{ type: "text", text: promptText }],
        timestamp: 0,
      },
    ],
  });
}

function standardPrompt(conversationText: string, previousSummary: string | undefined, customInstructions?: string) {
  let prompt = `<conversation>\n${conversationText}\n</conversation>\n\n`;
  if (previousSummary) {
    prompt += `<previous-summary>\n${previousSummary}\n</previous-summary>\n\n`;
  }
  let base = previousSummary ? UPDATE_SUMMARIZATION_PROMPT : SUMMARIZATION_PROMPT;
  if (customInstructions) base = `${base}\n\nAdditional focus: ${customInstructions}`;
  return prompt + base;
}

function turnPrefixPrompt(conversationText: string, previousSummary: string | undefined, customInstructions?: string) {
  let prompt = `# Conversation\n${conversationText}\n\n`;
  if (previousSummary) {
    prompt += `<previous-summary>\n${previousSummary}\n</previous-summary>\n\n`;
  }
  let base = previousSummary ? TURN_PREFIX_UPDATE_PROMPT : TURN_PREFIX_SUMMARIZATION_PROMPT;
  if (customInstructions) base = `${base}\n\nAdditional focus: ${customInstructions}`;
  return `${prompt}# Instructions\n${base}`;
}

function serializeBlocks(messages: AgentMessage[]): string[] {
  const llm = convertToLlm(messages);
  const blocks: string[] = [];
  for (const message of llm) {
    const text = serializeConversation([message]);
    if (text.trim().length > 0) blocks.push(text);
  }
  return blocks;
}

class ContextOverflowSummaryError extends Error {
  constructor(message?: string) {
    super(message ?? "Summarization request exceeded the model context window");
    this.name = "ContextOverflowSummaryError";
  }
}

function safeCutIndex(text: string, index: number): number {
  let cut = Math.max(0, Math.min(text.length, index));
  if (cut > 0 && cut < text.length) {
    const previous = text.charCodeAt(cut - 1);
    if (previous >= 0xd800 && previous <= 0xdbff) cut -= 1;
  }
  return cut;
}

interface SummaryEnvironment {
  ctx: ExtensionContext;
  model: NonNullable<ExtensionContext["model"]>;
  signal: AbortSignal;
  isCurrent: () => boolean;
  budget: number;
  maxBytes: number | undefined;
  checkCurrent: () => void;
  checkSize: (messages: Message[]) => void;
  settings: SettingsManager;
  providerRetrySettings: ReturnType<SettingsManager["getProviderRetrySettings"]>;
  summarize: (promptText: string, step: number) => Promise<{ text: string; usage: Usage }>;
  getUsage: () => Usage | undefined;
  onProgress?: (step: number) => void;
}

function contextOverflowMessage(message: AssistantMessage, contextWindow: number): boolean {
  return isContextOverflow(message, contextWindow);
}

function createSummaryEnvironment(
  ctx: ExtensionContext,
  pi: ExtensionAPI,
  event: SessionBeforeCompactEvent,
  signal: AbortSignal,
  isCurrent: () => boolean,
): SummaryEnvironment {
  const model = ctx.model;
  if (!model) throw new Error("Staged compaction requires an active model");
  const window = ctx.getContextUsage()?.contextWindow ?? model.contextWindow;
  const reserveTokens = event.preparation.settings.reserveTokens;
  const maxBytes = model.inputLimits?.maxRequestBytes;
  if (
    ![model.contextWindow, window, model.maxTokens].every((n) => Number.isSafeInteger(n) && n > 0) ||
    !Number.isSafeInteger(reserveTokens) ||
    reserveTokens < 0 ||
    (maxBytes !== undefined && (!Number.isSafeInteger(maxBytes) || maxBytes <= 0))
  ) {
    throw new Error("Staged compaction budget is invalid");
  }
  const budget = Math.min(model.contextWindow, window) - reserveTokens - CONTEXT_HEADROOM_TOKENS;
  if (!(budget > 0)) throw new Error("Staged compaction budget is invalid");

  const rawSettings = pi.getSettings();
  const settings = SettingsManager.inMemory({
    retry: rawSettings.retry,
    httpIdleTimeoutMs: rawSettings.httpIdleTimeoutMs,
    websocketConnectTimeoutMs: rawSettings.websocketConnectTimeoutMs,
  });
  const providerRetrySettings = settings.getProviderRetrySettings();

  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Staged compaction ownership changed");
  };

  const checkSize = (messages: Message[]) => {
    const { bytes, tokens } = requestSize(messages);
    if (tokens > budget || (maxBytes !== undefined && bytes + REQUEST_OVERHEAD_BYTES > maxBytes)) {
      throw new Error("Staged compaction request exceeds the target context budget");
    }
  };

  let accumulatedUsage: Usage | undefined;
  const recordUsage = (usage: Usage | undefined) => {
    if (!hasUsage(usage)) return;
    accumulatedUsage = accumulatedUsage ? combineUsage(accumulatedUsage, usage) : usage;
  };

  const summarize = async (promptText: string, step: number): Promise<{ text: string; usage: Usage }> => {
    checkCurrent();
    const context = buildSummaryContext(promptText);
    checkSize(context.messages);
    const completionOptions = {
      signal,
      cacheRetention: "none" as const,
      sessionId: uuidv7(),
      ...(model.reasoning && ctx.thinkingLevel && ctx.thinkingLevel !== "off"
        ? { reasoning: ctx.thinkingLevel }
        : {}),
    };
    const produce = async (): Promise<AssistantMessage> => {
      checkCurrent();
      const response = ctx.modelRegistry.streamSimple(model, context, {
        ...completionOptions,
        ...providerRetrySettings,
        identity: {
          userAgent: "detailed",
          version: VERSION,
          client: "pi-coding-agent",
          attribution: PI_ATTRIBUTION,
        },
        timeoutMs:
          providerRetrySettings.timeoutMs ?? (settings.getHttpIdleTimeoutMs() || 2_147_483_647),
        websocketConnectTimeoutMs: settings.getWebSocketConnectTimeoutMs(),
        transformHeaders(headers) {
          checkCurrent();
          return headers;
        },
      });
      const message = await response.result();
      recordUsage(message.usage);
      return message;
    };
    environment.onProgress?.(step);
    const message = await retryAssistantCall(produce, settings.getRetrySettings(), signal);
    checkCurrent();
    if (contextOverflowMessage(message, model.contextWindow)) {
      throw new ContextOverflowSummaryError(
        message.stopReason === "error" ? message.errorMessage : "Summarization exceeded the context window",
      );
    }
    if (message.stopReason === "error") {
      throw new Error(`Summarization failed: ${message.errorMessage || "Unknown error"}`);
    }
    if (
      message.stopReason !== "stop" ||
      message.content.some((block) => block.type !== "text" && block.type !== "thinking") ||
      !contentText(message.content).trim()
    ) {
      throw new Error("Summarization returned an incomplete summary");
    }
    const text = contentText(message.content);
    if (Buffer.byteLength(text) > MAX_COMPACTION_ITEM_BYTES) {
      throw new Error("Staged summary exceeds the size limit");
    }
    return { text, usage: message.usage };
  };

  const environment: SummaryEnvironment = {
    ctx,
    model,
    signal,
    isCurrent,
    budget,
    maxBytes,
    checkCurrent,
    checkSize,
    settings,
    providerRetrySettings,
    summarize,
    getUsage: () => accumulatedUsage,
  };
  return environment;
}

function splitChunkText(text: string): [string, string] | undefined {
  const middle = Math.floor(text.length / 2);
  const newline = text.lastIndexOf("\n", middle);
  const space = text.lastIndexOf(" ", middle);
  let cut = Math.max(newline, space);
  if (cut < Math.max(1, Math.floor(text.length * 0.25))) cut = middle;
  cut = safeCutIndex(text, cut);
  if (cut <= 0 || cut >= text.length) return undefined;
  return [text.slice(0, cut), text.slice(cut)];
}

interface ChunkPromptOptions {
  buildPrompt: (conversationText: string, previousSummary: string | undefined) => string;
}

async function summarizeBlocks(
  env: SummaryEnvironment,
  blocks: string[],
  initialPreviousSummary: string | undefined,
  options: ChunkPromptOptions,
): Promise<{ text: string; usage?: Usage; chunks: number }> {
  let remaining = blocks.filter((block) => block.length > 0);
  let runningSummary = initialPreviousSummary;
  let usage: Usage | undefined;
  let chunks = 0;
  let maxChunkChars = Number.POSITIVE_INFINITY;
  let overflowRetries = 0;
  const maxOverflowRetries = 16;

  const fits = (conversationText: string): boolean => {
    const prompt = options.buildPrompt(conversationText, runningSummary);
    const context = buildSummaryContext(prompt);
    const size = requestSize(context.messages);
    return (
      size.tokens <= env.budget &&
      (env.maxBytes === undefined || size.bytes + REQUEST_OVERHEAD_BYTES <= env.maxBytes)
    );
  };

  while (remaining.length > 0) {
    env.checkCurrent();
    if (!fits("")) throw new Error("Staged compaction prompt does not fit the target context budget");

    let count = 0;
    const allText = remaining.join("\n\n");
    if (allText.length <= maxChunkChars && fits(allText)) {
      count = remaining.length;
    } else if (remaining[0]!.length <= maxChunkChars && fits(remaining[0]!)) {
      let low = 1;
      let high = remaining.length - 1;
      while (low <= high) {
        const mid = Math.floor((low + high) / 2);
        const candidate = remaining.slice(0, mid).join("\n\n");
        if (candidate.length <= maxChunkChars && fits(candidate)) {
          count = mid;
          low = mid + 1;
        } else {
          high = mid - 1;
        }
      }
      if (count === 0) count = 1;
    }

    let chunkText: string;
    if (count > 0) {
      chunkText = remaining.slice(0, count).join("\n\n");
      remaining = remaining.slice(count);
    } else {
      const block = remaining[0]!;
      const maxPossible = Math.min(block.length, maxChunkChars);
      let low = 1;
      let high = maxPossible;
      let maxLength = 0;
      while (low <= high) {
        const mid = Math.floor((low + high) / 2);
        const end = safeCutIndex(block, mid);
        if (end > 0 && fits(block.slice(0, end))) {
          maxLength = mid;
          low = mid + 1;
        } else {
          high = mid - 1;
        }
      }
      if (maxLength <= 0) throw new Error("Staged compaction prompt does not fit the target context budget");
      let cut = safeCutIndex(block, maxLength);
      if (cut < block.length) {
        const floor = Math.max(1, Math.floor(maxLength * 0.65));
        const newline = block.lastIndexOf("\n", cut);
        const space = block.lastIndexOf(" ", cut);
        const boundary = Math.max(newline, space);
        if (boundary >= floor) cut = safeCutIndex(block, boundary);
      }
      if (cut <= 0) throw new Error("Staged compaction prompt does not fit the target context budget");
      chunkText = block.slice(0, cut);
      const rest = block.slice(cut);
      remaining = rest.length > 0 ? [rest, ...remaining.slice(1)] : remaining.slice(1);
    }

    try {
      const result = await env.summarize(options.buildPrompt(chunkText, runningSummary), chunks + 1);
      runningSummary = result.text;
      usage = usage ? combineUsage(usage, result.usage) : result.usage;
      chunks++;
      env.checkCurrent();
    } catch (error) {
      if (error instanceof ContextOverflowSummaryError && chunkText.length > 1) {
        overflowRetries += 1;
        if (overflowRetries > maxOverflowRetries) throw error;
        const halves = splitChunkText(chunkText);
        if (!halves) throw error;
        maxChunkChars = Math.min(maxChunkChars, Math.max(1, Math.floor(chunkText.length / 2)));
        remaining = [...halves, ...remaining];
        continue;
      }
      throw error;
    }
  }

  return { text: runningSummary ?? "", usage, chunks };
}

function mergeStoredFileOps(entries: readonly SessionEntry[] | undefined, fileOps: FileOperations): FileOperations {
  const merged: FileOperations = {
    read: new Set(fileOps?.read ?? []),
    written: new Set(fileOps?.written ?? []),
    edited: new Set(fileOps?.edited ?? []),
  };
  for (const entry of entries ?? []) {
    if (entry.type !== "compaction") continue;
    const details = entry.details as
      | { readFiles?: unknown; modifiedFiles?: unknown }
      | undefined;
    if (!details || typeof details !== "object") continue;
    if (Array.isArray(details.readFiles)) {
      for (const file of details.readFiles) if (typeof file === "string") merged.read.add(file);
    }
    if (Array.isArray(details.modifiedFiles)) {
      for (const file of details.modifiedFiles) if (typeof file === "string") merged.written.add(file);
    }
  }
  return merged;
}

function checkCompactedBudget(
  env: SummaryEnvironment,
  pi: ExtensionAPI,
  event: SessionBeforeCompactEvent,
  summary: string,
) {
  const { branchEntries, preparation } = event;
  const kept = projectedKeptMessages(branchEntries, branchEntries.at(-1)?.id ?? null, preparation.firstKeptEntryId);
  const saved = getCurrentSystemMessage(buildSessionProjection(branchEntries).messages);
  const prompt = env.ctx.getSystemPrompt();
  const changes = getToolStateChanges(saved?.toolsAdded ?? [], activeTools(pi));
  const projected = convertToLlm([
    ...(saved ? [saved] : []),
    {
      role: "system" as const,
      content: saved && getSystemMessageText(saved) === prompt ? "" : prompt,
      ...changes,
      timestamp: 0,
    },
    {
      role: "compactionSummary" as const,
      summary,
      tokensBefore: preparation.tokensBefore,
      timestamp: 0,
    },
    ...kept,
  ]);
  env.checkSize(projected);
}

export async function stagedNativeCompaction(
  pi: ExtensionAPI,
  event: SessionBeforeCompactEvent,
  ctx: ExtensionContext,
  signal: AbortSignal,
  isCurrent: () => boolean,
  onProgress?: (step: number) => void,
): Promise<CompactionResult> {
  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Staged compaction ownership changed");
  };
  checkCurrent();
  const sessionId = ctx.sessionManager.getSessionId();
  const env = createSummaryEnvironment(ctx, pi, event, signal, isCurrent);
  env.onProgress = onProgress;
  try {
    const preparation = event.preparation;
    const historyBlocks = serializeBlocks(preparation.messagesToSummarize);
    const turnBlocks = preparation.isSplitTurn ? serializeBlocks(preparation.turnPrefixMessages) : [];
    const hasHistory = historyBlocks.length > 0;
    const hasTurn = turnBlocks.length > 0;
    if (!hasHistory && !hasTurn) throw new Error("Nothing to summarize");

    let historyText = preparation.previousSummary ?? "No prior history.";
    let usage: Usage | undefined;
    if (hasHistory) {
      const result = await summarizeBlocks(env, historyBlocks, preparation.previousSummary, {
        buildPrompt: (text, previous) => standardPrompt(text, previous, event.customInstructions),
      });
      historyText = result.text;
      usage = result.usage;
    }

    let summary = historyText;
    if (hasTurn) {
      const result = await summarizeBlocks(env, turnBlocks, undefined, {
        buildPrompt: (text, previous) => turnPrefixPrompt(text, previous, event.customInstructions),
      });
      usage = usage && result.usage ? combineUsage(usage, result.usage) : usage ?? result.usage;
      summary = `${historyText}\n\n---\n\n**Turn Context (split turn):**\n\n${result.text}`;
    }

    const fileOps: FileOperations = mergeStoredFileOps(event.branchEntries, preparation.fileOps ?? {
      read: new Set(),
      written: new Set(),
      edited: new Set(),
    });
    const { readFiles, modifiedFiles } = computeFileLists(fileOps);
    summary += formatFileOperations(readFiles, modifiedFiles);
    if (Buffer.byteLength(summary) > MAX_COMPACTION_ITEM_BYTES) {
      throw new Error("Staged summary exceeds the size limit");
    }
    if (!preparation.firstKeptEntryId) {
      throw new Error("First kept entry has no UUID - session may need migration");
    }
    checkCompactedBudget(env, pi, event, summary);
    checkCurrent();
    return {
      summary,
      firstKeptEntryId: preparation.firstKeptEntryId,
      tokensBefore: preparation.tokensBefore,
      usage: env.getUsage() ?? usage,
      details: { readFiles, modifiedFiles },
    };
  } catch (error) {
    const accumulatedUsage = env.getUsage();
    if (
      hasUsage(accumulatedUsage) &&
      typeof pi.appendUsage === "function" &&
      ctx.sessionManager.getSessionId() === sessionId
    ) {
      pi.appendUsage({
        kind: "adaptive-compact:staged",
        provider: env.model.provider,
        model: env.model.id,
        usage: accumulatedUsage,
      });
    }
    throw error;
  }
}

