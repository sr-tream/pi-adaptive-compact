import { resolve as resolvePath } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
  type Api,
  type AssistantMessage,
  contentText,
  getCurrentSystemMessage,
  type ImageContent,
  type Message,
  type Model,
  normalizeContext,
  PI_ATTRIBUTION,
  retryAssistantCall,
  type ThinkingContent,
  type ToolResultMessage,
  type TranscriptContext,
  type Usage,
  uuidv7,
} from "@earendil-works/pi-ai";
import {
  type ContextEditEntryDraft,
  type CustomEntryDraft,
  DEFAULT_COMPACTION_SETTINGS,
  type ExtensionAPI,
  type ExtensionContext,
  estimateTokens,
  type ProjectedSessionEntry,
  type SessionBoundaryDraft,
  type SessionEntry,
  SettingsManager,
  shouldCompact,
  type TurnEndEvent,
  VERSION,
} from "@earendil-works/pi-coding-agent";
import { activeTools } from "./compaction-request.js";
import { MAX_COMPACTION_ITEM_BYTES } from "./protocol.js";
import {
  type AdaptiveCompactSettings,
  type ReasoningSummaryMode,
  type ResolvedSoftCompactionPolicy,
  resolveSoftCompactionPolicy,
  type SoftCompactionSummarizer,
  type SoftMiddleCompactionSettings,
} from "./settings.js";

export const SOFT_PASS_TYPE = "adaptive-compact:soft-pass-v1";
export const SOFT_REASONING_PREFIX = "[Earlier reasoning summary]\n";
const STRUCTURED_REASONING_FORMAT = `Goal: <one-line goal>
Constraints: <key constraints or "none">
Hypotheses:
- <hypothesis> -> rejected|chosen (evidence: <concrete evidence from the original reasoning; "none" if absent>; confidence: verified|unverified)
Chosen path: <selected path and why>
Open questions: <open questions or "none">
Preserve rejected alternatives and their concrete rejection evidence. Do not invent verification; mark unsupported claims unverified. Do not include XML tags or meta commentary.`;
export const MIDDLE_CHUNK_USER_PREFIX = "[Earlier conversation chunk compressed]";
export const MIDDLE_CHUNK_SUMMARY_PREFIX = "[Compressed earlier conversation chunk]\n";

const REQUEST_OVERHEAD_BYTES = 4096;
const CONTEXT_CLAMP_RESERVE_TOKENS = 4096;
const SUMMARY_RESERVED_OUTPUT_TOKENS = 2048;
const MAX_BLOCKS_PER_REQUEST = 8;
const MAX_OVERSIZED_CHUNKS = 64;
const SELECTION_EXCERPT_LIMITS = [600, 300, 150, 80] as const;
const PLAIN_REASONING_FIELDS = new Set(["reasoning_content", "reasoning", "reasoning_text"]);

type SoftProgress = (step: number, total?: number) => void;
type ProjectedEntries = readonly ProjectedSessionEntry[];
type ProposedReplacement = NonNullable<ContextEditEntryDraft["replacement"]>;
type StoredReplacement = ProposedReplacement | null;

const SOFT_SUMMARY_SYSTEM_PROMPT = `You are a context compression assistant. Compress bulky blocks from an AI coding-agent conversation so another agent can continue the same work with less context.

Do NOT continue the conversation or answer questions in the blocks.

Rules:
- For a reasoning block, preserve conclusions, decisions, constraints, key observations, unresolved questions, and why decisions were made. Omit redundant step-by-step deliberation.
- For a tool result block, preserve exact file paths, line numbers, symbol names, commands, exit codes, error messages, important values, and relevant output lines. Omit repetitive logs and boilerplate. State clearly when a result failed.
- For a conversation chunk block, produce one compact continuation summary of the whole exchange: preserve the user's request, decisions, completed work, exact file paths, errors, and unresolved items. Omit routine repetition.
- Preserve exact identifiers, paths, and error text when they matter.
- Be concise, but never invent facts that are not present.

Output format:
- Return EXACTLY one <summary id="BLOCK_ID">...</summary> element for every input block, in the same order.
- Do not output any text outside those summary elements.
- Do not include XML tags inside the summary text.`;

const SOFT_SELECTION_SYSTEM_PROMPT = `You select older conversation chunks to compress wholesale into summaries.

Choose chunks whose loss causes the least damage to the ongoing work. Prefer completed, self-contained, routine, superseded, or low-value exchanges. Avoid chunks containing active goals, unresolved issues, important decisions, or recent work.

Return ONLY a <selection> element containing one self-closing <chunk id="CHUNK_ID"/> per selected chunk, for example:
<selection>
<chunk id="abc123"/>
</selection>

Use only IDs from the provided candidate list. Do not add explanations or any other text.`;

type SummarizerModel = { model: Model<Api>; key: string };

type ReplacementContent = NonNullable<ContextEditEntryDraft["replacement"]>["content"];

interface SoftCandidate {
  entryId: string;
  kind: "reasoning" | "toolResult" | "conversationChunk";
  tokens: number;
  text: string;
  summaryPrefix: string;
  note?: string;
  buildReplacement(summary: string): ProposedReplacement;
}

interface SummaryUsage {
  model: Model<Api>;
  usage: Usage;
}

interface SummaryRuntime {
  pi: ExtensionAPI;
  ctx: ExtensionContext;
  signal: AbortSignal;
  isCurrent: () => boolean;
  models: SummarizerModel[];
  concurrency: number;
  safeTokens: number;
  safeMaxBytes: number | undefined;
  settingsManager: SettingsManager;
  providerRetrySettings: ReturnType<SettingsManager["getProviderRetrySettings"]>;
  usageByModel: Map<string, SummaryUsage>;
  usedModels: Set<string>;
  sessionId: string;
  checkCurrent: () => void;
  recordUsage: (model: Model<Api>, usage: Usage | undefined) => void;
  fits: (prompt: string, systemPrompt?: string) => boolean;
  generate: <T>(
    prompt: string,
    parse: (text: string) => T,
    onStep?: () => void,
    systemPrompt?: string,
  ) => Promise<{ value: T; model: SummarizerModel }>;
  summarize: (
    prompt: string,
    expectedIds: readonly string[],
    onStep?: () => void,
  ) => Promise<{ summaries: Map<string, string>; model: SummarizerModel }>;
  flushUsage: () => void;
}

function truncateForSummary(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, maxChars)}\n[... ${text.length - maxChars} more characters truncated]`;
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
  const left = first as Usage & { cacheWrite1h?: number; reasoning?: number; imageOutput?: number };
  const right = second as Usage & { cacheWrite1h?: number; reasoning?: number; imageOutput?: number };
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

function buildSummaryContext(
  promptText: string,
  systemPrompt: string = SOFT_SUMMARY_SYSTEM_PROMPT,
): TranscriptContext {
  return normalizeContext({
    systemPrompt,
    messages: [
      {
        role: "user",
        content: [{ type: "text", text: promptText }],
        timestamp: 0,
      },
    ],
  });
}

function supportsReasoningCompression(model: Model<Api>): boolean {
  return model.api === "openai-completions";
}

function isAbortLike(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

function modelSummaryBudget(model: Model<Api>): {
  tokens: number;
  maxBytes: number | undefined;
} {
  const contextWindow = model.contextWindow;
  if (!Number.isSafeInteger(contextWindow) || contextWindow <= 0) {
    throw new Error(`Soft compaction summarizer has an invalid context window: ${model.provider}/${model.id}`);
  }
  // Pi clamps the model's default output limit to the context window with a
  // 4,096-token safety reserve. Keep input below that reserve minus a minimum
  // answer allowance; the request itself does not impose a smaller output cap.
  const tokens = contextWindow - CONTEXT_CLAMP_RESERVE_TOKENS - SUMMARY_RESERVED_OUTPUT_TOKENS;
  if (!Number.isSafeInteger(tokens) || tokens <= 0) {
    throw new Error(`Soft compaction summarizer context window is too small: ${model.provider}/${model.id}`);
  }
  const maxBytes = model.inputLimits?.maxRequestBytes;
  if (maxBytes !== undefined && (!Number.isSafeInteger(maxBytes) || maxBytes <= 0)) {
    throw new Error(`Soft compaction summarizer has invalid request byte limits: ${model.provider}/${model.id}`);
  }
  return { tokens, maxBytes };
}

function modelFitsPrompt(
  model: Model<Api>,
  prompt: string,
  systemPrompt: string = SOFT_SUMMARY_SYSTEM_PROMPT,
): boolean {
  let budget: ReturnType<typeof modelSummaryBudget>;
  try {
    budget = modelSummaryBudget(model);
  } catch {
    return false;
  }
  const context = buildSummaryContext(prompt, systemPrompt);
  const { bytes, tokens } = requestSize(context.messages);
  return (
    tokens <= budget.tokens &&
    (budget.maxBytes === undefined || bytes + REQUEST_OVERHEAD_BYTES <= budget.maxBytes)
  );
}

function modelCanSummarizeCandidates(model: Model<Api>, candidates: readonly SoftCandidate[]): boolean {
  const maxPreviousSummary = "x".repeat(SUMMARY_RESERVED_OUTPUT_TOKENS * 4);
  return candidates.every(
    (candidate) =>
      modelFitsPrompt(model, buildOversizedPrompt(candidate, "", undefined)) &&
      modelFitsPrompt(model, buildOversizedPrompt(candidate, "x", maxPreviousSummary)),
  );
}

function resolveSummarizer(
  ctx: ExtensionContext,
  targetModel: Model<Api>,
  spec: SoftCompactionSummarizer,
): SummarizerModel | undefined {
  if (spec === "self" || (spec.provider === targetModel.provider && spec.model === targetModel.id)) {
    return { model: targetModel, key: `${targetModel.provider}/${targetModel.id}` };
  }
  const find = (ctx.modelRegistry as { find?: (provider: string, modelId: string) => Model<Api> | undefined }).find;
  const found = typeof find === "function" ? find.call(ctx.modelRegistry, spec.provider, spec.model) : undefined;
  if (!found) return undefined;
  return { model: found, key: `${found.provider}/${found.id}` };
}

function resolveSummarizerModels(
  ctx: ExtensionContext,
  targetModel: Model<Api>,
  policy: ResolvedSoftCompactionPolicy,
  candidates: readonly SoftCandidate[],
): SummarizerModel[] {
  const specs: SoftCompactionSummarizer[] = [
    policy.summarizer,
    ...(policy.fallbackSummarizer ? [policy.fallbackSummarizer] : []),
  ];
  const result: SummarizerModel[] = [];
  for (const spec of specs) {
    const resolved = resolveSummarizer(ctx, targetModel, spec);
    if (!resolved || result.some((entry) => entry.key === resolved.key)) continue;
    if (!modelCanSummarizeCandidates(resolved.model, candidates)) continue;
    result.push(resolved);
  }
  return result;
}

function generatePromptWithRuntime<T>(
  runtime: SummaryRuntime,
  prompt: string,
  parse: (text: string) => T,
  onStep?: () => void,
  systemPrompt: string = SOFT_SUMMARY_SYSTEM_PROMPT,
): Promise<{ value: T; model: SummarizerModel }> {
  const { checkCurrent, models } = runtime;
  return (async () => {
    let lastError: unknown;
    onStep?.();
    for (const entry of models) {
      checkCurrent();
      try {
        if (!modelFitsPrompt(entry.model, prompt, systemPrompt)) {
          throw new Error(`Soft compaction prompt does not fit ${entry.key}`);
        }
        const context = buildSummaryContext(prompt, systemPrompt);
        const completionOptions = {
          signal: runtime.signal,
          cacheRetention: "none" as const,
          sessionId: uuidv7(),
          // Summaries need the answer budget, not hidden reasoning tokens. Inheriting the
          // active model's thinking level can exhaust the output budget (especially on
          // DeepSeek) and return an empty or truncated "incomplete summary" response.
          // Do not pass maxTokens either: Pi uses the model's default output limit,
          // clamped to the remaining context window.
        };
        const produce = async (): Promise<AssistantMessage> => {
          checkCurrent();
          const response = runtime.ctx.modelRegistry.streamSimple(entry.model, context, {
            ...completionOptions,
            ...runtime.providerRetrySettings,
            identity: {
              userAgent: "detailed",
              version: VERSION,
              client: "pi-coding-agent",
              attribution: PI_ATTRIBUTION,
            },
            timeoutMs:
              runtime.providerRetrySettings.timeoutMs ??
              (runtime.settingsManager.getHttpIdleTimeoutMs() || 2_147_483_647),
            websocketConnectTimeoutMs: runtime.settingsManager.getWebSocketConnectTimeoutMs(),
            transformHeaders(headers) {
              checkCurrent();
              return headers;
            },
          });
          const message = await response.result();
          runtime.recordUsage(entry.model, message.usage);
          return message;
        };
        const attempt = () =>
          retryAssistantCall(produce, runtime.settingsManager.getRetrySettings(), runtime.signal);
        const isIncomplete = (message: AssistantMessage): boolean =>
          message.stopReason !== "stop" ||
          message.content.some((block) => block.type !== "text" && block.type !== "thinking") ||
          !contentText(message.content).trim();
        let message = await attempt();
        checkCurrent();
        if (message.stopReason === "error") {
          throw new Error(`Soft compaction summarization failed: ${message.errorMessage || "Unknown error"}`);
        }
        if (isIncomplete(message) && message.stopReason !== "aborted") {
          checkCurrent();
          message = await attempt();
          if (message.stopReason === "error") {
            throw new Error(
              `Soft compaction summarization failed: ${message.errorMessage || "Unknown error"}`,
            );
          }
        }
        if (isIncomplete(message)) {
          throw new Error("Soft compaction summarizer returned an incomplete summary");
        }
        const text = contentText(message.content);
        if (Buffer.byteLength(text) > MAX_COMPACTION_ITEM_BYTES) {
          throw new Error("Soft compaction summary exceeds the size limit");
        }
        const value = parse(text);
        runtime.usedModels.add(entry.key);
        return { value, model: entry };
      } catch (error) {
        if (runtime.signal.aborted || !runtime.isCurrent()) throw error;
        if (isAbortLike(error)) throw error;
        lastError = error;
      }
    }
    throw lastError ?? new Error("Soft compaction summarizer model is unavailable");
  })();
}

function createSummaryRuntime(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  signal: AbortSignal,
  isCurrent: () => boolean,
  models: SummarizerModel[],
  concurrency: number,
): SummaryRuntime {
  const budgets = models.map((entry) => modelSummaryBudget(entry.model));
  const safeTokens = Math.min(...budgets.map((budget) => budget.tokens));
  const byteLimits = budgets.map((budget) => budget.maxBytes).filter((value): value is number => value !== undefined);
  const safeMaxBytes = byteLimits.length > 0 ? Math.min(...byteLimits) : undefined;
  const rawSettings = pi.getSettings();
  const settingsManager = SettingsManager.inMemory({
    retry: rawSettings.retry,
    httpIdleTimeoutMs: rawSettings.httpIdleTimeoutMs,
    websocketConnectTimeoutMs: rawSettings.websocketConnectTimeoutMs,
  });
  const providerRetrySettings = settingsManager.getProviderRetrySettings();
  const sessionId = ctx.sessionManager.getSessionId();
  const usageByModel = new Map<string, SummaryUsage>();
  const usedModels = new Set<string>();
  let flushed = false;
  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Soft compaction ownership changed");
  };
  const fits = (prompt: string, systemPrompt: string = SOFT_SUMMARY_SYSTEM_PROMPT): boolean => {
    const context = buildSummaryContext(prompt, systemPrompt);
    const { bytes, tokens } = requestSize(context.messages);
    return (
      tokens <= safeTokens &&
      (safeMaxBytes === undefined || bytes + REQUEST_OVERHEAD_BYTES <= safeMaxBytes)
    );
  };
  const recordUsage = (model: Model<Api>, usage: Usage | undefined) => {
    if (!hasUsage(usage)) return;
    const key = `${model.provider}/${model.id}`;
    const existing = usageByModel.get(key);
    if (!existing) usageByModel.set(key, { model, usage });
    else existing.usage = combineUsage(existing.usage, usage);
  };
  const flushUsage = () => {
    if (flushed) return;
    flushed = true;
    if (typeof pi.appendUsage !== "function") return;
    if (ctx.sessionManager.getSessionId() !== sessionId) return;
    for (const entry of usageByModel.values()) {
      if (!hasUsage(entry.usage)) continue;
      pi.appendUsage({
        kind: "adaptive-compact:soft",
        provider: entry.model.provider,
        model: entry.model.id,
        usage: entry.usage,
      });
    }
  };
  const runtime: SummaryRuntime = {
    pi,
    ctx,
    signal,
    isCurrent,
    models,
    concurrency: Math.max(1, Math.floor(concurrency)),
    safeTokens,
    safeMaxBytes,
    settingsManager,
    providerRetrySettings,
    usageByModel,
    usedModels,
    sessionId,
    checkCurrent,
    recordUsage,
    fits,
    generate: (prompt, parse, onStep, systemPrompt) => generatePromptWithRuntime(runtime, prompt, parse, onStep, systemPrompt),
    summarize: (prompt, expectedIds, onStep) => {
      return generatePromptWithRuntime(runtime, prompt, (text) => parseSummaryBlocks(text, expectedIds), onStep).then(
        ({ value, model }) => ({ summaries: value, model }),
      );
    },
    flushUsage,
  };
  return runtime;
}

function parseSummaryBlocks(text: string, expectedIds: readonly string[]): Map<string, string> {
  const expected = new Set(expectedIds);
  const summaries = new Map<string, string>();
  const tagRegex = /<\/?summary(?=[\s/>])[^>]*>/gi;
  let position = 0;
  let depth = 0;
  let currentId: string | undefined;
  let contentStart = 0;
  let match: RegExpExecArray | null;
  while ((match = tagRegex.exec(text))) {
    const tag = match[0];
    if (depth === 0) {
      if (text.slice(position, match.index).trim()) {
        throw new Error("Soft compaction summarizer returned malformed output");
      }
      if (/^<\/summary/i.test(tag)) {
        throw new Error("Soft compaction summarizer returned malformed output");
      }
      const idMatch = /^<summary\s+id="([^"]+)"\s*>$/i.exec(tag);
      if (!idMatch) throw new Error("Soft compaction summarizer returned malformed output");
      const id = idMatch[1]!;
      if (!expected.has(id)) throw new Error(`Soft compaction summarizer returned an unexpected block ${id}`);
      if (summaries.has(id)) throw new Error(`Soft compaction summarizer returned duplicate block ${id}`);
      currentId = id;
      contentStart = match.index + tag.length;
      position = contentStart;
      depth = 1;
      continue;
    }
    if (/^<\/summary\s*>$/i.test(tag)) {
      depth -= 1;
      if (depth === 0) {
        const value = text
          .slice(contentStart, match.index)
          .replace(/<\/?summary(?=[\s/>])[^>]*>/gi, "")
          .trim();
        if (!value) throw new Error(`Soft compaction summarizer returned an empty summary for ${currentId}`);
        if (Buffer.byteLength(value) > MAX_COMPACTION_ITEM_BYTES) {
          throw new Error("Soft compaction summary exceeds the size limit");
        }
        summaries.set(currentId!, value);
        currentId = undefined;
        position = match.index + tag.length;
      }
      continue;
    }
    // Nested self-closing tags are stripped as part of the outer summary text.
    if (!/^<summary[^>]*\/>$/i.test(tag)) depth += 1;
  }
  if (depth !== 0) throw new Error("Soft compaction summarizer returned malformed output");
  if (text.slice(position).trim()) throw new Error("Soft compaction summarizer returned malformed output");
  for (const id of expectedIds) {
    if (!summaries.has(id)) throw new Error(`Soft compaction summarizer omitted block ${id}`);
  }
  return summaries;
}

function parseChunkSelection(text: string, validIds: ReadonlySet<string>): string[] {
  const trimmed = text.trim();
  if (!trimmed.startsWith("<selection>") || !trimmed.endsWith("</selection>")) {
    throw new Error("Soft compaction selector returned malformed output");
  }
  const inner = trimmed.slice("<selection>".length, -"</selection>".length);
  const ids: string[] = [];
  const remainder = inner.replace(/<chunk\s+id="([^"]+)"\s*\/>/g, (_match, id: string) => {
    if (!validIds.has(id)) throw new Error(`Soft compaction selector chose an unknown chunk ${id}`);
    if (ids.includes(id)) throw new Error(`Soft compaction selector chose duplicate chunk ${id}`);
    ids.push(id);
    return "";
  });
  if (remainder.trim().length > 0) throw new Error("Soft compaction selector returned malformed output");
  if (ids.length === 0) throw new Error("Soft compaction selector chose no chunks");
  return ids;
}

function escapeAttribute(value: string): string {
  return value.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
}

function renderBlock(candidate: SoftCandidate, text: string): string {
  const attrs = [`id="${escapeAttribute(candidate.entryId)}"`, `kind="${candidate.kind}"`];
  if (candidate.kind === "toolResult") attrs.push("toolResult=\"true\"");
  let rendered = `<block ${attrs.join(" ")}>\n`;
  if (candidate.note) rendered += `metadata:\n${candidate.note}\n`;
  rendered += `content:\n${text}\n</block>`;
  return rendered;
}

function buildBatchPrompt(blocks: Array<{ candidate: SoftCandidate; text: string }>): string {
  return `Compress the following blocks:\n\n${blocks
    .map(({ candidate, text }) => renderBlock(candidate, text))
    .join("\n\n")}`;
}

function buildOversizedPrompt(candidate: SoftCandidate, text: string, previousSummary: string | undefined): string {
  let prompt = `Compress this part of a block:\n\n${renderBlock(candidate, text)}`;
  if (previousSummary) {
    prompt += `\n\n<previous-summary>\n${previousSummary}\n</previous-summary>\n\nUpdate the previous summary with this part. Preserve all still-relevant information and keep the exact <summary id="${escapeAttribute(candidate.entryId)}">...</summary> output format.`;
  } else {
    prompt += `\n\nReturn only <summary id="${escapeAttribute(candidate.entryId)}">...</summary>.`;
  }
  return prompt;
}

function safeCutIndex(text: string, index: number): number {
  const cut = Math.max(0, Math.min(text.length, index));
  if (cut > 0 && cut < text.length) {
    const previous = text.charCodeAt(cut - 1);
    if (previous >= 0xd800 && previous <= 0xdbff) return cut - 1;
  }
  return cut;
}

function splitTextForPrompt(
  candidate: SoftCandidate,
  remaining: string,
  previousSummary: string | undefined,
  fits: (prompt: string) => boolean,
): { chunk: string; rest: string } | undefined {
  if (fits(buildOversizedPrompt(candidate, remaining, previousSummary))) {
    return { chunk: remaining, rest: "" };
  }
  let low = 1;
  let high = remaining.length;
  let maxLength = 0;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    const cut = safeCutIndex(remaining, mid);
    if (cut > 0 && fits(buildOversizedPrompt(candidate, remaining.slice(0, cut), previousSummary))) {
      maxLength = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  if (maxLength <= 0) return undefined;
  let cut = safeCutIndex(remaining, maxLength);
  if (cut < remaining.length) {
    const floor = Math.max(1, Math.floor(maxLength * 0.65));
    const newline = remaining.lastIndexOf("\n", cut);
    const space = remaining.lastIndexOf(" ", cut);
    const boundary = Math.max(newline, space);
    if (boundary >= floor) cut = safeCutIndex(remaining, boundary);
  }
  if (cut <= 0) return undefined;
  return { chunk: remaining.slice(0, cut), rest: remaining.slice(cut) };
}

type SummaryJob =
  | { kind: "batch"; candidates: SoftCandidate[] }
  | { kind: "oversized"; candidate: SoftCandidate };

async function summarizeCandidates(
  runtime: SummaryRuntime,
  candidates: readonly SoftCandidate[],
  onProgress?: SoftProgress,
): Promise<Map<string, string>> {
  const summaries = new Map<string, string>();
  let step = 0;
  let total = 0;
  const jobs: SummaryJob[] = [];
  let batch: SoftCandidate[] = [];

  const beginStep = () => {
    step += 1;
    onProgress?.(step, total);
  };

  const flushBatch = () => {
    if (batch.length === 0) return;
    jobs.push({ kind: "batch", candidates: batch });
    batch = [];
  };

  for (const candidate of candidates) {
    runtime.checkCurrent();
    const singlePrompt = buildBatchPrompt([{ candidate, text: candidate.text }]);
    if (!runtime.fits(singlePrompt)) {
      flushBatch();
      jobs.push({ kind: "oversized", candidate });
      continue;
    }
    if (batch.length >= MAX_BLOCKS_PER_REQUEST) flushBatch();
    if (batch.length > 0) {
      const combined = buildBatchPrompt([...batch, candidate].map((item) => ({ candidate: item, text: item.text })));
      if (!runtime.fits(combined)) flushBatch();
    }
    batch.push(candidate);
  }
  flushBatch();
  total = jobs.length;

  const isRecoverableBatchError = (error: unknown): boolean => {
    if (!(error instanceof Error)) return false;
    const message = error.message;
    return (
      message.includes("omitted block") ||
      message.includes("malformed output") ||
      message.includes("unexpected block") ||
      message.includes("duplicate block") ||
      message.includes("empty summary") ||
      message.includes("nested summary tags") ||
      message.includes("returned an incomplete summary") ||
      message.includes("summary exceeds the size limit")
    );
  };
  let lastError: unknown;
  let failureCount = 0;
  const recordFailure = (error: unknown) => {
    failureCount += 1;
    lastError = error;
  };
  const checkNotFatal = (error: unknown) => {
    try {
      runtime.checkCurrent();
    } catch (fatal) {
      throw fatal;
    }
    if (isAbortLike(error)) throw error;
  };

  const runJob = async (job: SummaryJob): Promise<Map<string, string>> => {
    runtime.checkCurrent();
    if (job.kind === "batch") {
      const summarizeBatch = async (
        items: SoftCandidate[],
        alreadyRetried = false,
      ): Promise<Map<string, string>> => {
        try {
          const prompt = buildBatchPrompt(items.map((candidate) => ({ candidate, text: candidate.text })));
          if (!runtime.fits(prompt)) {
            throw new Error("Soft compaction prompt does not fit the summarizer context budget");
          }
          const { summaries: batchSummaries } = await runtime.summarize(
            prompt,
            items.map((candidate) => candidate.entryId),
            beginStep,
          );
          const result = new Map<string, string>();
          for (const candidate of items) {
            const summary = batchSummaries.get(candidate.entryId);
            if (summary) result.set(candidate.entryId, summary);
          }
          return result;
        } catch (error) {
          checkNotFatal(error);
          if (isRecoverableBatchError(error) && items.length > 1) {
            // A model sometimes omits or malforms one block in a multi-block
            // batch. Split the batch and retry each piece so one bad block does
            // not discard all successful summaries.
            total += 1;
            const middle = Math.ceil(items.length / 2);
            const left = await summarizeBatch(items.slice(0, middle), alreadyRetried);
            const right = await summarizeBatch(items.slice(middle), alreadyRetried);
            return new Map([...left, ...right]);
          }
          if (isRecoverableBatchError(error) && items.length === 1 && !alreadyRetried) {
            total += 1;
            return summarizeBatch(items, true);
          }
          recordFailure(error);
          return new Map();
        }
      };
      return summarizeBatch(job.candidates);
    }
    const candidate = job.candidate;
    let remaining = candidate.text;
    let previousSummary: string | undefined;
    let guard = 0;
    try {
      while (remaining.length > 0) {
        runtime.checkCurrent();
        if (++guard > MAX_OVERSIZED_CHUNKS) {
          throw new Error("Soft compaction exceeded the oversized block chunk limit");
        }
        const split = splitTextForPrompt(candidate, remaining, previousSummary, runtime.fits);
        if (!split) throw new Error("Soft compaction prompt does not fit the summarizer context budget");
        if (guard > 1) total += 1;
        const prompt = buildOversizedPrompt(candidate, split.chunk, previousSummary);
        const { summaries: part } = await runtime.summarize(prompt, [candidate.entryId], beginStep);
        previousSummary = part.get(candidate.entryId) ?? "";
        remaining = split.rest;
      }
    } catch (error) {
      checkNotFatal(error);
      recordFailure(error);
      return new Map();
    }
    if (!previousSummary) return new Map();
    return new Map([[candidate.entryId, previousSummary]]);
  };

  const concurrency = Math.max(1, Math.min(runtime.concurrency, jobs.length));
  let nextJob = 0;
  let fatal: { error: unknown } | undefined;
  const worker = async () => {
    while (!fatal) {
      const index = nextJob;
      nextJob += 1;
      if (index >= jobs.length) return;
      const job = jobs[index]!;
      try {
        const result = await runJob(job);
        for (const [id, summary] of result) summaries.set(id, summary);
      } catch (error) {
        fatal ??= { error };
        return;
      }
    }
  };
  await Promise.all(Array.from({ length: concurrency }, () => worker()));
  if (fatal) throw fatal.error;
  if (summaries.size === 0 && failureCount > 0) throw lastError;
  return summaries;
}

function computeProtectedIds(
  entries: ProjectedEntries,
  keepRecentTokens: number,
): Set<string> {
  const protectedIds = new Set<string>();
  if (keepRecentTokens <= 0) return protectedIds;
  let kept = 0;
  for (let index = entries.length - 1; index >= 0; index--) {
    const entry = entries[index]!;
    // Only the active compaction boundary (index 0) terminates the protected
    // range; older retained compaction entries project to empty messages.
    if (entry.sourceEntry.type === "compaction" && index === 0) break;
    const tokens = entry.messages.reduce((sum, message) => sum + estimateTokens(message), 0);
    if (tokens === 0) continue;
    protectedIds.add(entry.sourceEntry.id);
    kept += tokens;
    if (kept >= keepRecentTokens) break;
  }
  return protectedIds;
}

function editedTargets(branch: readonly SessionEntry[]): Set<string> {
  const targets = new Set<string>();
  for (const entry of branch) {
    if (entry.type === "context_edit") targets.add(entry.targetId);
  }
  return targets;
}

export function softPassCount(
  branch: readonly SessionEntry[],
  scope: "all" | "foreground" | "background" = "all",
): number {
  let start = 0;
  for (let index = branch.length - 1; index >= 0; index--) {
    if (branch[index]!.type === "compaction") {
      start = index + 1;
      break;
    }
  }
  let count = 0;
  for (let index = start; index < branch.length; index++) {
    const entry = branch[index]!;
    if (entry.type !== "custom" || entry.customType !== SOFT_PASS_TYPE) continue;
    const background =
      typeof entry.data === "object" && entry.data !== null && (entry.data as { background?: unknown }).background === true;
    if (scope === "all" || (scope === "background" && background) || (scope === "foreground" && !background)) {
      count += 1;
    }
  }
  return count;
}

function plainReasoningSignature(message: AssistantMessage): string | undefined {
  let signature: string | undefined;
  for (const block of message.content) {
    if (block.type === "thinking") {
      if (block.redacted) return undefined;
      if (block.thinkingSignature && !PLAIN_REASONING_FIELDS.has(block.thinkingSignature)) return undefined;
      if (!block.thinking.trim()) continue;
      if (!block.thinkingSignature) return undefined;
      signature ??= block.thinkingSignature;
    } else if (block.type === "toolCall" && block.thoughtSignature) {
      return undefined;
    }
  }
  return signature;
}

function buildReasoningTextReplacement(
  message: AssistantMessage,
  summary: string,
): ProposedReplacement {
  const content: AssistantMessage["content"] = [];
  let inserted = false;
  for (const block of message.content) {
    if (block.type === "thinking" && !block.redacted) {
      if (!inserted) {
        // Keep compressed reasoning out of the model's thinking channel so
        // prior summaries are not imitated as the model's own reasoning.
        content.push({
          type: "text",
          text: `${SOFT_REASONING_PREFIX}${summary}`,
        });
        inserted = true;
      }
      continue;
    }
    content.push(block);
  }
  if (!inserted) {
    content.push({
      type: "text",
      text: `${SOFT_REASONING_PREFIX}${summary}`,
    });
  }
  return { content };
}

function buildReasoningThinkingReplacement(
  message: AssistantMessage,
  summary: string,
  thinkingSignature: string,
): ProposedReplacement {
  const content: AssistantMessage["content"] = [];
  let inserted = false;
  for (const block of message.content) {
    if (block.type === "thinking" && !block.redacted) {
      if (!inserted) {
        content.push({
          type: "thinking",
          thinking: `${SOFT_REASONING_PREFIX}${summary}`,
          thinkingSignature,
        });
        inserted = true;
      }
      continue;
    }
    content.push(block);
  }
  if (!inserted) {
    content.push({
      type: "thinking",
      thinking: `${SOFT_REASONING_PREFIX}${summary}`,
      thinkingSignature,
    });
  }
  return { content };
}

function buildToolResultReplacement(
  message: ToolResultMessage,
  summary: string,
): ProposedReplacement {
  const content: ToolResultMessage["content"] = [
    { type: "text", text: `[Compressed ${message.toolName} result]\n${summary}` },
    ...message.content.filter((block): block is ImageContent => block.type === "image"),
  ];
  return { content };
}

interface ToolResultDedupResult {
  edits: ContextEditEntryDraft[];
  replacements: Map<string, StoredReplacement>;
  effectiveEntries: ProjectedEntries;
  savedTokens: number;
}

function splitReadNotice(text: string): { body: string; suffix: string } {
  const separator = text.lastIndexOf("\n\n");
  if (separator < 0) return { body: text, suffix: "" };
  const suffix = text.slice(separator + 2);
  if (/^\[(?:Showing lines \d+-\d+ of \d+|Line \d+ is |\d+ more lines in file)/.test(suffix)) {
    return { body: text.slice(0, separator), suffix: text.slice(separator) };
  }
  return { body: text, suffix: "" };
}

function parseReadCallArgs(args: string): { path: string; startLine: number } | undefined {
  try {
    const value = JSON.parse(args) as { path?: unknown; offset?: unknown };
    if (typeof value.path !== "string" || !value.path.trim()) return undefined;
    const offset = value.offset;
    if (offset !== undefined && (typeof offset !== "number" || !Number.isFinite(offset) || offset < 1)) {
      return undefined;
    }
    return { path: value.path, startLine: offset === undefined ? 1 : Math.floor(offset) };
  } catch {
    return undefined;
  }
}

function buildToolResultDedupEdits(
  entries: ProjectedEntries,
  compress: readonly ("reasoning" | "toolResults")[],
  excludedTargets: ReadonlySet<string>,
  protectedIds: ReadonlySet<string>,
  cwd: string,
): ToolResultDedupResult {
  const edits: ContextEditEntryDraft[] = [];
  const replacements = new Map<string, StoredReplacement>();
  if (!compress.includes("toolResults")) {
    return { edits, replacements, effectiveEntries: entries, savedTokens: 0 };
  }
  const toolCalls = new Map<string, string>();
  for (const entry of entries) {
    for (const message of entry.messages) {
      if (message.role !== "assistant") continue;
      for (const block of message.content) {
        if (block.type !== "toolCall") continue;
        try {
          toolCalls.set(block.id, JSON.stringify(block.arguments ?? {}));
        } catch {
          toolCalls.set(block.id, "{}");
        }
      }
    }
  }
  const seenReadLines = new Map<string, Map<string, string>>();
  const seenCalls = new Map<string, { entryId: string; text: string }>();
  for (const entry of entries) {
    const source = entry.sourceEntry;
    if (source.type !== "message") continue;
    const message = source.message;
    if (message.role !== "toolResult") continue;
    const text = message.content
      .filter((block): block is { type: "text"; text: string } => block.type === "text")
      .map((block) => block.text)
      .filter((value) => value.trim().length > 0)
      .join("\n\n");
    if (!text) continue;
    const editable = !excludedTargets.has(source.id) && !protectedIds.has(source.id);
    if (excludedTargets.has(source.id)) continue;
    const images = message.content.filter((block): block is ImageContent => block.type === "image");
    let replacementText: string | undefined;

    if (message.toolName === "read" && typeof message.toolCallId === "string") {
      const args = toolCalls.get(message.toolCallId);
      const parsed = args ? parseReadCallArgs(args) : undefined;
      if (parsed) {
        const normalizedPath = resolvePath(cwd, parsed.path);
        const { body, suffix } = splitReadNotice(text);
        const lines = body.split("\n");
        let readMap = seenReadLines.get(normalizedPath);
        if (!readMap) {
          readMap = new Map();
          seenReadLines.set(normalizedPath, readMap);
        }
        const output: string[] = [];
        let index = 0;
        while (index < lines.length) {
          const line = lines[index]!;
          const lineNumber = parsed.startLine + index;
          const key = `${lineNumber}\u0000${line}`;
          const existing = readMap.get(key);
          if (existing !== undefined) {
            let end = index + 1;
            while (end < lines.length) {
              const nextKey = `${parsed.startLine + end}\u0000${lines[end]!}`;
              if (readMap.get(nextKey) !== existing) break;
              end += 1;
            }
            const endLine = parsed.startLine + end - 1;
            output.push(
              `[Duplicate read output for ${parsed.path} lines ${parsed.startLine + index}-${endLine} omitted; identical to earlier read result ${existing}]`,
            );
            index = end;
            continue;
          }
          output.push(line);
          readMap.set(key, source.id.slice(0, 8));
          index += 1;
        }
        const dedupedText = `${output.join("\n")}${suffix}`;
        if (editable && Math.ceil(dedupedText.length / 4) < Math.ceil(text.length / 4)) {
          replacementText = dedupedText;
        }
      }
    }

    if (!replacementText && editable && message.toolName !== "read") {
      const args = message.toolCallId ? (toolCalls.get(message.toolCallId) ?? "{}") : "{}";
      const callKey = `${message.toolName}\u0000${args}`;
      const previous = seenCalls.get(callKey);
      if (previous && previous.text === text) {
        const pointer = `[Duplicate ${message.toolName} result omitted; identical output is in earlier result ${previous.entryId.slice(0, 8)}]`;
        if (Math.ceil(pointer.length / 4) < Math.ceil(text.length / 4)) replacementText = pointer;
      } else if (!previous) {
        seenCalls.set(callKey, { entryId: source.id, text });
      }
    }

    if (replacementText && replacementText !== text) {
      const replacement: StoredReplacement = {
        content: [{ type: "text", text: replacementText }, ...images],
      };
      replacements.set(source.id, replacement);
      edits.push({ type: "context_edit", targetId: source.id, replacement });
    }
  }
  const effectiveEntries =
    replacements.size > 0 ? applyStoredReplacements(entries, replacements) : entries;
  const savedTokens =
    replacements.size > 0
      ? Math.max(
          0,
          estimateProjectedEntriesTokens(entries, new Map()) -
            estimateProjectedEntriesTokens(entries, replacements),
        )
      : 0;
  return { edits, replacements, effectiveEntries, savedTokens };
}

function buildDeterministicBlockEdits(
  entries: ProjectedEntries,
  model: Model<Api>,
  compress: readonly ("reasoning" | "toolResults")[],
  policy: ResolvedSoftCompactionPolicy,
  excludedTargets: ReadonlySet<string>,
  protectedIds: ReadonlySet<string>,
  cwd: string,
): ToolResultDedupResult {
  const tool = buildToolResultDedupEdits(entries, compress, excludedTargets, protectedIds, cwd);
  const edits = [...tool.edits];
  const replacements = new Map(tool.replacements);
  if (compress.includes("reasoning") && policy.reasoningSummary === "drop") {
    for (const entry of tool.effectiveEntries) {
      const source = entry.sourceEntry;
      if (source.type !== "message") continue;
      if (excludedTargets.has(source.id) || protectedIds.has(source.id)) continue;
      const message = source.message;
      if (
        message.role !== "assistant" ||
        message.api !== "openai-completions" ||
        message.provider !== model.provider ||
        message.model !== model.id
      ) {
        continue;
      }
      if (!plainReasoningSignature(message)) continue;
      const thinkingParts: string[] = [];
      for (const block of message.content) {
        if (block.type === "thinking" && !block.redacted && block.thinking.trim()) {
          thinkingParts.push(block.thinking);
        }
      }
      if (thinkingParts.length === 0) continue;
      const tokens = Math.ceil(thinkingParts.join("\n\n").length / 4);
      if (tokens < policy.minBlockTokens) continue;
      const content = message.content.filter(
        (block) => !(block.type === "thinking" && !block.redacted),
      );
      const replacement: StoredReplacement =
        content.length > 0
          ? { content: content as AssistantMessage["content"] & ProposedReplacement["content"] }
          : null;
      replacements.set(source.id, replacement);
      edits.push({ type: "context_edit", targetId: source.id, replacement });
    }
  }
  const effectiveEntries =
    replacements.size > 0 ? applyStoredReplacements(entries, replacements) : entries;
  const savedTokens =
    replacements.size > 0
      ? Math.max(
          0,
          estimateProjectedEntriesTokens(entries, new Map()) -
            estimateProjectedEntriesTokens(entries, replacements),
        )
      : 0;
  return { edits, replacements, effectiveEntries, savedTokens };
}

function collectCandidates(
  projectionEntries: ProjectedEntries,
  targetModel: Model<Api>,
  compress: readonly ("reasoning" | "toolResults")[],
  edited: ReadonlySet<string>,
  protectedIds: ReadonlySet<string>,
  minBlockTokens: number,
  reasoningSummary: ReasoningSummaryMode,
): SoftCandidate[] {
  const toolCalls = new Map<string, { name: string; args: string }>();
  for (const entry of projectionEntries) {
    for (const message of entry.messages) {
      if (message.role !== "assistant") continue;
      for (const block of message.content) {
        if (block.type === "toolCall") {
          toolCalls.set(block.id, {
            name: block.name,
            args: (() => {
              try {
                return JSON.stringify(block.arguments);
              } catch {
                return "{}";
              }
            })(),
          });
        }
      }
    }
  }
  const candidates: SoftCandidate[] = [];
  for (const entry of projectionEntries) {
    const source = entry.sourceEntry;
    if (source.type !== "message") continue;
    if (edited.has(source.id) || protectedIds.has(source.id)) continue;
    const message = source.message;
    if (
      message.role === "assistant" &&
      compress.includes("reasoning") &&
      message.api === "openai-completions" &&
      message.provider === targetModel.provider &&
      message.model === targetModel.id
    ) {
      const thinkingSignature = plainReasoningSignature(message);
      if (!thinkingSignature) continue;
      const thinkingParts: string[] = [];
      for (const block of message.content) {
        if (block.type === "thinking" && !block.redacted && block.thinking.trim()) {
          thinkingParts.push(block.thinking);
        }
      }
      if (thinkingParts.length === 0) continue;
      const text = thinkingParts.join("\n\n");
      const visible: string[] = [];
      for (const block of message.content) {
        if (block.type === "text" && block.text.trim()) visible.push(block.text);
        else if (block.type === "toolCall") {
          visible.push(
            `Called ${block.name}(${truncateForSummary(
              (() => {
                try {
                  return JSON.stringify(block.arguments);
                } catch {
                  return "{}";
                }
              })(),
              1200,
            )})`,
          );
        }
      }
      const tokens = Math.ceil(text.length / 4);
      if (tokens < minBlockTokens) continue;
      if (reasoningSummary === "drop") continue;
      const baseNote =
        visible.length > 0 ? truncateForSummary(`Assistant outcome:\n${visible.join("\n")}`, 2000) : "";
      const formatNote = reasoningSummary === "structured" ? `Required summary format:\n${STRUCTURED_REASONING_FORMAT}` : "";
      const note = [baseNote, formatNote].filter(Boolean).join("\n\n") || undefined;
      candidates.push({
        entryId: source.id,
        kind: "reasoning",
        tokens,
        text,
        summaryPrefix: SOFT_REASONING_PREFIX,
        ...(note ? { note } : {}),
        buildReplacement: (summary) =>
          reasoningSummary === "thinking"
            ? buildReasoningThinkingReplacement(message, summary, thinkingSignature)
            : buildReasoningTextReplacement(message, summary),
      });
    } else if (message.role === "toolResult" && compress.includes("toolResults")) {
      const text = message.content
        .filter((block): block is { type: "text"; text: string } => block.type === "text")
        .map((block) => block.text)
        .filter((value) => value.trim().length > 0)
        .join("\n\n");
      if (!text) continue;
      const tokens = Math.ceil(text.length / 4);
      if (tokens < minBlockTokens) continue;
      const call = toolCalls.get(message.toolCallId);
      const meta: string[] = [`Tool: ${message.toolName}${message.isError ? " (error)" : ""}`];
      if (call?.args) meta.push(`Arguments: ${truncateForSummary(call.args, 2000)}`);
      candidates.push({
        entryId: source.id,
        kind: "toolResult",
        tokens,
        text,
        summaryPrefix: `[Compressed ${message.toolName} result]\n`,
        note: meta.join("\n"),
        buildReplacement: (summary) => buildToolResultReplacement(message, summary),
      });
    }
  }
  return candidates;
}

function estimateProjectedEntriesTokens(
  entries: ProjectedEntries,
  replacements: ReadonlyMap<string, StoredReplacement>,
): number {
  const messages: AgentMessage[] = entries.flatMap((entry) => {
    const id = entry.sourceEntry.id;
    if (!replacements.has(id)) return entry.messages;
    const replacement = replacements.get(id);
    if (replacement === null || replacement === undefined) return [];
    return entry.messages.map((message) => {
      if (
        message.role !== "user" &&
        message.role !== "assistant" &&
        message.role !== "toolResult" &&
        message.role !== "custom"
      ) {
        return message;
      }
      const content =
        (message.role === "assistant" || message.role === "toolResult") && typeof replacement.content === "string"
          ? [{ type: "text" as const, text: replacement.content }]
          : replacement.content;
      return { ...message, content } as AgentMessage;
    });
  });
  const currentSystem = getCurrentSystemMessage(messages);
  let tokens = currentSystem ? estimateTokens(currentSystem) : 0;
  for (const message of messages) {
    if (message.role !== "system") tokens += estimateTokens(message);
  }
  return tokens;
}

function proposeEdits(
  candidates: readonly SoftCandidate[],
  summaries: ReadonlyMap<string, string>,
  entries: ProjectedEntries,
  minSavingPercent: number,
): { edits: ContextEditEntryDraft[]; finalTokens: number } {
  const edits: ContextEditEntryDraft[] = [];
  const replacements = new Map<string, StoredReplacement>();
  for (const candidate of candidates) {
    const summary = summaries.get(candidate.entryId);
    if (!summary) continue;
    const summaryTokens = Math.ceil((summary.length + candidate.summaryPrefix.length) / 4);
    if (summaryTokens >= candidate.tokens) continue;
    if ((candidate.tokens - summaryTokens) * 100 < candidate.tokens * minSavingPercent) continue;
    const replacement = candidate.buildReplacement(summary);
    if (!replacement) continue;
    edits.push({
      type: "context_edit",
      targetId: candidate.entryId,
      replacement,
    });
    replacements.set(candidate.entryId, replacement);
  }
  return { edits, finalTokens: estimateProjectedEntriesTokens(entries, replacements) };
}

interface MiddleChunk {
  id: string;
  tokens: number;
  entries: ProjectedSessionEntry[];
  first: ProjectedSessionEntry;
  last: ProjectedSessionEntry;
}

function agentMessageText(message: AgentMessage | undefined): string {
  if (!message) return "";
  const content = (message as { content?: unknown }).content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .flatMap((block) =>
      block &&
      typeof block === "object" &&
      "type" in block &&
      block.type === "text" &&
      "text" in block &&
      typeof block.text === "string"
        ? [block.text]
        : [],
    )
    .join("\n");
}

function computeLeadingProtectedIds(entries: ProjectedEntries, keepLeadingTokens: number): Set<string> {
  const protectedIds = new Set<string>();
  if (keepLeadingTokens <= 0) return protectedIds;
  let kept = 0;
  for (let index = 0; index < entries.length; index++) {
    const entry = entries[index]!;
    if (entry.sourceEntry.type === "compaction" && index === 0) continue;
    const tokens = entry.messages.reduce(
      (sum, message) => (message.role === "system" ? sum : sum + estimateTokens(message)),
      0,
    );
    if (tokens === 0) continue;
    protectedIds.add(entry.sourceEntry.id);
    kept += tokens;
    if (kept >= keepLeadingTokens) break;
  }
  return protectedIds;
}

function editableMessageRole(role: string): boolean {
  return role === "user" || role === "assistant" || role === "toolResult";
}

function chunkExchangeValid(entries: readonly ProjectedSessionEntry[]): boolean {
  const pending = new Set<string>();
  for (const entry of entries) {
    const message = entry.messages[0];
    if (!message) return false;
    if (message.role === "assistant") {
      if (message.stopReason !== "stop" && message.stopReason !== "toolUse") return false;
      for (const block of message.content) {
        if (block.type !== "toolCall") continue;
        if (pending.has(block.id)) return false;
        pending.add(block.id);
      }
    } else if (message.role === "toolResult") {
      if (!pending.has(message.toolCallId)) return false;
      pending.delete(message.toolCallId);
    }
  }
  return pending.size === 0;
}

function collectMiddleChunks(
  entries: ProjectedEntries,
  policy: ResolvedSoftCompactionPolicy,
  middle: SoftMiddleCompactionSettings,
  excludedTargets: ReadonlySet<string>,
): MiddleChunk[] {
  const protectedRecent = computeProtectedIds(entries, policy.keepRecentTokens);
  const protectedLeading = computeLeadingProtectedIds(entries, middle.keepLeadingTokens);
  const chunks: MiddleChunk[] = [];
  let span: ProjectedSessionEntry[] = [];
  const finalize = () => {
    if (span.length >= 2) {
      const first = span[0]!;
      const last = span[span.length - 1]!;
      const firstMessage = first.messages[0];
      const lastMessage = last.messages[0];
      if (
        firstMessage?.role === "user" &&
        lastMessage?.role === "assistant" &&
        lastMessage.stopReason === "stop" &&
        !lastMessage.content.some((block) => block.type === "toolCall") &&
        !agentMessageText(firstMessage).startsWith(MIDDLE_CHUNK_USER_PREFIX) &&
        chunkExchangeValid(span) &&
        span.every(
          (entry) =>
            entry.sourceEntry.type === "message" &&
            entry.messages.length === 1 &&
            editableMessageRole(entry.messages[0]!.role) &&
            !protectedRecent.has(entry.sourceEntry.id) &&
            !protectedLeading.has(entry.sourceEntry.id) &&
            !excludedTargets.has(entry.sourceEntry.id) &&
            !messageContainsImage(entry.messages[0]!),
        )
      ) {
        const tokens = span.reduce(
          (sum, entry) => sum + entry.messages.reduce((entrySum, message) => entrySum + estimateTokens(message), 0),
          0,
        );
        if (tokens >= middle.minChunkTokens) {
          chunks.push({ id: first.sourceEntry.id, tokens, entries: [...span], first, last });
        }
      }
    }
    span = [];
  };
  for (const entry of entries) {
    const source = entry.sourceEntry;
    if (source.type === "compaction") {
      if (entry.messages.length > 0) finalize();
      continue;
    }
    if (source.type === "branch_summary" || source.type === "custom_message") {
      finalize();
      continue;
    }
    if (source.type !== "message") continue;
    if (entry.messages.length === 0) {
      finalize();
      continue;
    }
    const message = entry.messages[0];
    if (!message || !editableMessageRole(message.role) || message.role === "system") {
      finalize();
      continue;
    }
    if (message.role === "user") {
      finalize();
      span = [entry];
    } else if (span.length > 0) {
      span.push(entry);
    }
  }
  finalize();
  return chunks;
}

function middleChunkCandidate(chunk: MiddleChunk): SoftCandidate {
  const text = serializeChunkMessages(chunk.entries.flatMap((entry) => entry.messages));
  return {
    entryId: chunk.id,
    kind: "conversationChunk",
    tokens: chunk.tokens,
    text,
    summaryPrefix: MIDDLE_CHUNK_SUMMARY_PREFIX,
    note: `Conversation chunk: ${chunk.entries.length} messages, ${chunk.tokens} tokens`,
    buildReplacement: () => ({ content: [{ type: "text", text: "" }] }),
  };
}

function messageContainsImage(message: AgentMessage): boolean {
  const content = (message as { content?: unknown }).content;
  return (
    Array.isArray(content) &&
    content.some(
      (block) => block && typeof block === "object" && "type" in block && block.type === "image",
    )
  );
}

function serializeChunkMessages(messages: readonly AgentMessage[]): string {
  const blocks: string[] = [];
  for (const message of messages) {
    if (message.role === "user") {
      blocks.push(`[User]: ${agentMessageText(message)}`);
    } else if (message.role === "assistant") {
      const reasoning = message.content
        .filter((block) => block.type === "thinking")
        .map((block) => (block.redacted ? "[redacted thinking]" : block.thinking))
        .join("\n\n");
      if (reasoning.trim()) blocks.push(`[Assistant reasoning]: ${reasoning}`);
      const text = message.content
        .filter((block) => block.type === "text")
        .map((block) => block.text)
        .join("\n");
      if (text.trim()) blocks.push(`[Assistant]: ${text}`);
      const calls = message.content
        .filter((block) => block.type === "toolCall")
        .map((block) => `${block.name}(${JSON.stringify(block.arguments)})`);
      if (calls.length > 0) blocks.push(`[Assistant tool calls]: ${calls.join("; ")}`);
    } else if (message.role === "toolResult") {
      const text = message.content
        .filter((block) => block.type === "text")
        .map((block) => block.text)
        .join("\n");
      blocks.push(`[Tool result ${message.toolName}${message.isError ? " (error)" : ""}]: ${text}`);
    }
  }
  return blocks.join("\n\n");
}

function sampledPreview(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const budget = Math.max(0, maxChars - 48);
  const part = Math.max(1, Math.floor(budget / 3));
  const middleStart = Math.max(part, Math.floor((text.length - part) / 2));
  return `${text.slice(0, part)}\n[...middle sample...]\n${text.slice(middleStart, middleStart + part)}\n[...tail sample...]\n${text.slice(-part)}`;
}

function chunkCatalogLine(chunk: MiddleChunk, excerptLimit: number): string {
  const messages = chunk.entries.flatMap((entry) => entry.messages);
  const tools = new Set<string>();
  for (const message of messages) {
    if (message.role === "assistant") {
      for (const block of message.content) {
        if (block.type === "toolCall") tools.add(block.name);
      }
    } else if (message.role === "toolResult") {
      tools.add(message.toolName);
    }
  }
  return JSON.stringify({
    id: chunk.id,
    tokens: chunk.tokens,
    messages: messages.length,
    tools: [...tools].slice(0, 8),
    preview: sampledPreview(serializeChunkMessages(messages), excerptLimit * 3),
  });
}

function buildSelectionPrompt(chunks: readonly MiddleChunk[], minimumTokens: number, excerptLimit: number): string {
  return `Select whole conversation chunks to compress into summaries.

Choose chunks whose loss causes the least damage to the work while selecting enough chunks that their combined token count is at least ${minimumTokens} tokens. Candidate chunks are JSON lines:
${chunks.map((chunk) => chunkCatalogLine(chunk, excerptLimit)).join("\n")}

Return only the <selection> element as instructed.`;
}

function buildMiddleChunkEdits(
  chunk: MiddleChunk,
  summary: string,
): { edits: ContextEditEntryDraft[]; replacements: Map<string, StoredReplacement> } {
  const edits: ContextEditEntryDraft[] = [];
  const replacements = new Map<string, StoredReplacement>();
  const firstId = chunk.first.sourceEntry.id;
  const lastId = chunk.last.sourceEntry.id;
  const userReplacement: ProposedReplacement = {
    content: [
      {
        type: "text",
        text: `${MIDDLE_CHUNK_USER_PREFIX}\nThis earlier conversation segment was compressed into the assistant summary that follows.`,
      },
    ],
  };
  edits.push({ type: "context_edit", targetId: firstId, replacement: userReplacement });
  replacements.set(firstId, userReplacement);
  for (const entry of chunk.entries.slice(1, -1)) {
    const id = entry.sourceEntry.id;
    if (id === lastId) continue;
    edits.push({ type: "context_edit", targetId: id, replacement: null });
    replacements.set(id, null);
  }
  const assistantReplacement: ProposedReplacement = {
    content: [{ type: "text", text: `${MIDDLE_CHUNK_SUMMARY_PREFIX}${summary}` }],
  };
  edits.push({ type: "context_edit", targetId: lastId, replacement: assistantReplacement });
  replacements.set(lastId, assistantReplacement);
  return { edits, replacements };
}

async function middleNativeSoftCompaction(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  model: Model<Api>,
  policy: ResolvedSoftCompactionPolicy,
  middle: SoftMiddleCompactionSettings,
  passNumber: number,
  contextEntries: ProjectedEntries,
  projectedTokens: number,
  targetTokens: number,
  acceptLimitTokens: number,
  signal: AbortSignal,
  isCurrent: () => boolean,
  excludedTargets: ReadonlySet<string>,
  forceFirstRoundSelection: boolean,
  onProgress?: SoftProgress,
): Promise<{ entries: SessionBoundaryDraft[]; finalTokens: number } | undefined> {
  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Soft compaction ownership changed");
  };
  const chunks = collectMiddleChunks(contextEntries, policy, middle, excludedTargets);
  if (chunks.length === 0) return undefined;
  const chunkMap = new Map(chunks.map((chunk) => [chunk.id, chunk]));
  const pseudoById = new Map(chunks.map((chunk) => [chunk.id, middleChunkCandidate(chunk)]));
  const pseudoCandidates = [...pseudoById.values()];
  const summarizers = resolveSummarizerModels(ctx, model, policy, pseudoCandidates);
  if (summarizers.length === 0) {
    throw new Error(`Soft compaction summarizer model is unavailable: ${JSON.stringify(policy.summarizer)}`);
  }
  const runtime = createSummaryRuntime(pi, ctx, signal, isCurrent, summarizers, policy.concurrency);
  const replacements = new Map<string, StoredReplacement>();
  const edits: ContextEditEntryDraft[] = [];
  const acceptedChunkIds: string[] = [];
  const attempted = new Set<string>();
  let step = 0;
  const selectionProgress = () => {
    step += 1;
    onProgress?.(step);
  };
  const summarizeSelected = (selectedCandidates: readonly SoftCandidate[]) => {
    const base = step;
    return summarizeCandidates(runtime, selectedCandidates, (_localStep, localTotal) => {
      step += 1;
      onProgress?.(step, localTotal !== undefined ? base + localTotal : undefined);
    });
  };
  onProgress?.(0);
  try {
    let rounds = 0;
    let currentTokens = projectedTokens;
    while (rounds < middle.maxSelectionRounds) {
      checkCurrent();
      const roundTarget =
        rounds === 0 && forceFirstRoundSelection
          ? Math.min(targetTokens, Math.max(0, currentTokens - 1))
          : targetTokens;
      if ((rounds > 0 || !forceFirstRoundSelection) && currentTokens <= targetTokens) break;
      const remaining = chunks.filter((chunk) => !attempted.has(chunk.id));
      if (remaining.length === 0) break;
      const remainingTokens = remaining.reduce((sum, chunk) => sum + chunk.tokens, 0);
      const needed = Math.max(1, currentTokens - roundTarget);
      const minimumSelectedTokens = Math.min(remainingTokens, Math.max(1, Math.ceil(needed * 1.5)));
      let selectionPrompt: string | undefined;
      for (const excerptLimit of SELECTION_EXCERPT_LIMITS) {
        const candidatePrompt = buildSelectionPrompt(remaining, minimumSelectedTokens, excerptLimit);
        if (runtime.fits(candidatePrompt, SOFT_SELECTION_SYSTEM_PROMPT)) {
          selectionPrompt = candidatePrompt;
          break;
        }
      }
      if (!selectionPrompt) return undefined;
      const validIds = new Set(remaining.map((chunk) => chunk.id));
      const { value: selectedIds } = await runtime.generate(
        selectionPrompt,
        (text) => parseChunkSelection(text, validIds),
        selectionProgress,
        SOFT_SELECTION_SYSTEM_PROMPT,
      );
      for (const id of selectedIds) attempted.add(id);
      const selectedChunks = selectedIds.map((id) => chunkMap.get(id)).filter((chunk): chunk is MiddleChunk => !!chunk);
      if (selectedChunks.length === 0) break;
      const selectedCandidates = selectedChunks.map((chunk) => pseudoById.get(chunk.id)!);
      const summaries = await summarizeSelected(selectedCandidates);
      let simulatedTokens = estimateProjectedEntriesTokens(contextEntries, replacements);
      for (const chunk of selectedChunks) {
        const summary = summaries.get(chunk.id);
        if (!summary) continue;
        const chunkEdits = buildMiddleChunkEdits(chunk, summary);
        const trial = new Map(replacements);
        for (const [id, replacement] of chunkEdits.replacements) trial.set(id, replacement);
        const trialTokens = estimateProjectedEntriesTokens(contextEntries, trial);
        if (trialTokens >= simulatedTokens) continue;
        if ((simulatedTokens - trialTokens) * 100 < chunk.tokens * policy.minSavingPercent) continue;
        for (const [id, replacement] of chunkEdits.replacements) replacements.set(id, replacement);
        edits.push(...chunkEdits.edits);
        acceptedChunkIds.push(chunk.id);
        simulatedTokens = trialTokens;
      }
      currentTokens = estimateProjectedEntriesTokens(contextEntries, replacements);
      rounds += 1;
    }
  } finally {
    runtime.flushUsage();
  }
  checkCurrent();
  const finalTokens = estimateProjectedEntriesTokens(contextEntries, replacements);
  if (edits.length === 0 || finalTokens > acceptLimitTokens) return undefined;
  const marker: CustomEntryDraft = {
    type: "custom",
    customType: SOFT_PASS_TYPE,
    data: {
      pass: passNumber,
      mode: "middle",
      model: `${model.provider}/${model.id}`,
      summarizers: summarizers.map((entry) => entry.key),
      targets: edits.map((edit) => edit.targetId),
      chunks: acceptedChunkIds,
    },
  };
  return { entries: [...edits, marker], finalTokens };
}

function applyStoredReplacements(
  entries: ProjectedEntries,
  replacements: ReadonlyMap<string, StoredReplacement>,
): ProjectedSessionEntry[] {
  return entries.map((entry) => {
    const id = entry.sourceEntry.id;
    if (!replacements.has(id)) return entry;
    const replacement = replacements.get(id);
    if (replacement === null || replacement === undefined) return { ...entry, messages: [] };
    const messages = entry.messages.map((message) => {
      if (
        message.role !== "user" &&
        message.role !== "assistant" &&
        message.role !== "toolResult" &&
        message.role !== "custom"
      ) {
        return message;
      }
      const content =
        (message.role === "assistant" || message.role === "toolResult") && typeof replacement.content === "string"
          ? [{ type: "text" as const, text: replacement.content }]
          : replacement.content;
      return { ...message, content } as AgentMessage;
    });
    return { ...entry, messages };
  });
}

function blockShareMeetsThreshold(
  entries: ProjectedEntries,
  model: Model<Api>,
  compress: readonly ("reasoning" | "toolResults")[],
  policy: ResolvedSoftCompactionPolicy,
  projectedTokens: number,
  excludedTargets: ReadonlySet<string>,
  cwd: string,
): boolean {
  const protectedIds = computeProtectedIds(entries, policy.keepRecentTokens);
  const dedup = buildDeterministicBlockEdits(entries, model, compress, policy, excludedTargets, protectedIds, cwd);
  const candidates = collectCandidates(
    dedup.effectiveEntries,
    model,
    compress,
    excludedTargets,
    protectedIds,
    policy.minBlockTokens,
    policy.reasoningSummary,
  );
  const eligibleTokens =
    candidates.reduce((sum, candidate) => sum + candidate.tokens, 0) + dedup.savedTokens;
  if (eligibleTokens <= 0) return false;
  return eligibleTokens * 100 >= projectedTokens * policy.minCompressiblePercent;
}

async function blockNativeSoftCompaction(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  model: Model<Api>,
  policy: ResolvedSoftCompactionPolicy,
  compress: readonly ("reasoning" | "toolResults")[],
  contextEntries: ProjectedEntries,
  projectedTokens: number,
  acceptLimitTokens: number,
  passNumber: number,
  signal: AbortSignal,
  isCurrent: () => boolean,
  excludedTargets: ReadonlySet<string>,
  enforceShareThreshold: boolean,
  onProgress?: SoftProgress,
): Promise<{ entries: SessionBoundaryDraft[]; finalTokens: number } | undefined> {
  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Soft compaction ownership changed");
  };
  const protectedIds = computeProtectedIds(contextEntries, policy.keepRecentTokens);
  const dedup = buildDeterministicBlockEdits(
    contextEntries,
    model,
    compress,
    policy,
    excludedTargets,
    protectedIds,
    ctx.cwd,
  );
  const effectiveEntries = dedup.effectiveEntries;
  const candidates = collectCandidates(
    effectiveEntries,
    model,
    compress,
    excludedTargets,
    protectedIds,
    policy.minBlockTokens,
    policy.reasoningSummary,
  );
  const eligibleTokens =
    candidates.reduce((sum, candidate) => sum + candidate.tokens, 0) + dedup.savedTokens;
  if (
    enforceShareThreshold &&
    (eligibleTokens <= 0 || eligibleTokens * 100 < projectedTokens * policy.minCompressiblePercent)
  ) {
    return undefined;
  }
  const currentEstimate = estimateProjectedEntriesTokens(contextEntries, dedup.replacements);
  // Even removing every eligible block must be able to reach the acceptance limit;
  // otherwise let the regular full compaction run instead of wasting a pass.
  if (currentEstimate - candidates.reduce((sum, candidate) => sum + candidate.tokens, 0) > acceptLimitTokens) {
    return undefined;
  }
  const dedupEditsByTarget = new Map(dedup.edits.map((edit) => [edit.targetId, edit]));
  if (candidates.length === 0) {
    const finalTokens = estimateProjectedEntriesTokens(contextEntries, dedup.replacements);
    if (dedup.edits.length === 0 || finalTokens > acceptLimitTokens) return undefined;
    const marker: CustomEntryDraft = {
      type: "custom",
      customType: SOFT_PASS_TYPE,
      data: {
        pass: passNumber,
        mode: "blocks",
        model: `${model.provider}/${model.id}`,
        summarizers: [],
        targets: dedup.edits.map((edit) => edit.targetId),
      },
    };
    return { entries: [...dedup.edits, marker], finalTokens };
  }
  const summarizers = resolveSummarizerModels(ctx, model, policy, candidates);
  if (summarizers.length === 0) {
    throw new Error(
      `Soft compaction summarizer model is unavailable: ${JSON.stringify(policy.summarizer)}`,
    );
  }
  let runtime = createSummaryRuntime(pi, ctx, signal, isCurrent, summarizers, policy.concurrency);
  onProgress?.(0);
  let summaries: Map<string, string>;
  try {
    summaries = await summarizeCandidates(runtime, candidates, onProgress);
  } finally {
    runtime.flushUsage();
  }
  checkCurrent();
  let proposal = proposeEdits(candidates, summaries, effectiveEntries, policy.minSavingPercent);
  const combinedReplacements = new Map(dedup.replacements);
  for (const edit of proposal.edits) combinedReplacements.set(edit.targetId, edit.replacement);
  const combinedEdits = new Map(dedupEditsByTarget);
  for (const edit of proposal.edits) combinedEdits.set(edit.targetId, edit);
  let finalTokens =
    combinedEdits.size > 0
      ? estimateProjectedEntriesTokens(contextEntries, combinedReplacements)
      : proposal.finalTokens;
  if (
    (proposal.edits.length === 0 || finalTokens > acceptLimitTokens) &&
    dedup.edits.length === 0
  ) {
    const fallbackModels = summarizers.filter(
      (entry) => entry.key !== summarizers[0]?.key && !runtime.usedModels.has(entry.key),
    );
    if (fallbackModels.length === 0) return undefined;
    runtime = createSummaryRuntime(pi, ctx, signal, isCurrent, fallbackModels, policy.concurrency);
    onProgress?.(0);
    let fallbackSummaries: Map<string, string>;
    try {
      fallbackSummaries = await summarizeCandidates(runtime, candidates, onProgress);
    } finally {
      runtime.flushUsage();
    }
    checkCurrent();
    const fallbackProposal = proposeEdits(candidates, fallbackSummaries, effectiveEntries, policy.minSavingPercent);
    combinedReplacements.clear();
    for (const [id, replacement] of dedup.replacements) combinedReplacements.set(id, replacement);
    for (const edit of fallbackProposal.edits) combinedReplacements.set(edit.targetId, edit.replacement);
    combinedEdits.clear();
    for (const [id, edit] of dedupEditsByTarget) combinedEdits.set(id, edit);
    for (const edit of fallbackProposal.edits) combinedEdits.set(edit.targetId, edit);
    proposal = fallbackProposal;
    finalTokens =
      combinedEdits.size > 0
        ? estimateProjectedEntriesTokens(contextEntries, combinedReplacements)
        : fallbackProposal.finalTokens;
  }
  if (combinedEdits.size === 0 || finalTokens > acceptLimitTokens) return undefined;
  const marker: CustomEntryDraft = {
    type: "custom",
    customType: SOFT_PASS_TYPE,
    data: {
      pass: passNumber,
      mode: "blocks",
      model: `${model.provider}/${model.id}`,
      summarizers: summarizers.map((entry) => entry.key),
      targets: [...combinedEdits.keys()],
    },
  };
  return { entries: [...combinedEdits.values(), marker], finalTokens };
}

function compactionSettingsForModel(pi: ExtensionAPI, model: Model<Api>): {
  enabled: boolean;
  reserveTokens: number;
  keepRecentTokens: number;
} {
  const raw = pi.getSettings() as {
    compaction?: {
      enabled?: boolean;
      reserveTokens?: number;
      keepRecentTokens?: number;
      modelOverrides?: Record<string, { reserveTokens?: number; keepRecentTokens?: number }>;
    };
  };
  const compaction = raw.compaction;
  const override = compaction?.modelOverrides?.[`${model.provider}/${model.id}`];
  return {
    enabled: compaction?.enabled !== false,
    reserveTokens:
      override?.reserveTokens ?? compaction?.reserveTokens ?? DEFAULT_COMPACTION_SETTINGS.reserveTokens,
    keepRecentTokens:
      override?.keepRecentTokens ?? compaction?.keepRecentTokens ?? DEFAULT_COMPACTION_SETTINGS.keepRecentTokens,
  };
}

async function runSoftPasses(params: {
  pi: ExtensionAPI;
  ctx: ExtensionContext;
  model: Model<Api>;
  policy: ResolvedSoftCompactionPolicy;
  compress: readonly ("reasoning" | "toolResults")[];
  settings: Readonly<AdaptiveCompactSettings>;
  contextEntries: ProjectedEntries;
  projectedTokens: number;
  thresholdTokens: number;
  goalTokens: number;
  passCount: number;
  passBudgetUsed: number;
  passBudgetLimit: number;
  background?: boolean;
  branch: readonly SessionEntry[];
  pendingTargets: ReadonlySet<string>;
  signal: AbortSignal;
  isCurrent: () => boolean;
  forceMiddleSelection?: boolean;
  onProgress?: SoftProgress;
}): Promise<SessionBoundaryDraft[] | undefined> {
  const {
    pi,
    ctx,
    model,
    policy,
    compress,
    settings,
    contextEntries,
    projectedTokens,
    thresholdTokens,
    goalTokens,
    passCount,
    passBudgetUsed,
    passBudgetLimit,
    background = false,
    branch,
    pendingTargets,
    signal,
    isCurrent,
    forceMiddleSelection = false,
    onProgress,
  } = params;
  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Soft compaction ownership changed");
  };
  checkCurrent();
  const baseBlockExcluded = editedTargets(branch);
  for (const target of pendingTargets) baseBlockExcluded.add(target);
  const replacements = new Map<string, StoredReplacement>();
  const accumulated: SessionBoundaryDraft[] = [];
  let simulatedEntries: ProjectedEntries = contextEntries;
  let currentTokens = projectedTokens;
  let passesCompleted = 0;

  const markerSummarizers = (entry: SessionBoundaryDraft): string[] => {
    if (entry.type !== "custom") return [];
    const data = entry.data as { summarizers?: unknown } | undefined;
    return Array.isArray(data?.summarizers)
      ? data.summarizers.filter((value): value is string => typeof value === "string")
      : [];
  };
  const markerChunks = (entry: SessionBoundaryDraft): string[] => {
    if (entry.type !== "custom") return [];
    const data = entry.data as { chunks?: unknown } | undefined;
    return Array.isArray(data?.chunks)
      ? data.chunks.filter((value): value is string => typeof value === "string")
      : [];
  };

  while (passBudgetUsed + passesCompleted < passBudgetLimit) {
    checkCurrent();
    const passNumber = passCount + passesCompleted + 1;
    const passIndex = passCount + passesCompleted;
    let accepted: { entries: SessionBoundaryDraft[]; finalTokens: number } | undefined;
    let lastError: unknown;

    const tryMiddle = async () => {
      if (!settings.softCompaction.middleCompaction.enabled) return undefined;
      try {
        return await middleNativeSoftCompaction(
          pi,
          ctx,
          model,
          policy,
          settings.softCompaction.middleCompaction,
          passNumber,
          simulatedEntries,
          currentTokens,
          goalTokens,
          thresholdTokens,
          signal,
          isCurrent,
          pendingTargets,
          forceMiddleSelection,
          onProgress,
        );
      } catch (error) {
        checkCurrent();
        if (isAbortLike(error)) throw error;
        lastError = error;
        return undefined;
      }
    };

    const tryBlock = async (entries: ProjectedEntries, enforceShare: boolean) => {
      const blockExcluded = new Set(baseBlockExcluded);
      for (const target of replacements.keys()) blockExcluded.add(target);
      try {
        return await blockNativeSoftCompaction(
          pi,
          ctx,
          model,
          policy,
          compress,
          entries,
          currentTokens,
          thresholdTokens,
          passNumber,
          signal,
          isCurrent,
          blockExcluded,
          enforceShare,
          onProgress,
        );
      } catch (error) {
        checkCurrent();
        if (isAbortLike(error)) throw error;
        if (accumulated.length === 0) throw error;
        lastError = error;
        return undefined;
      }
    };

    const supplementBlocksAfterMiddle = async (
      middleResult: { entries: SessionBoundaryDraft[]; finalTokens: number },
    ): Promise<{ entries: SessionBoundaryDraft[]; finalTokens: number }> => {
      const middleEdits = middleResult.entries.filter(
        (entry): entry is ContextEditEntryDraft => entry.type === "context_edit",
      );
      if (middleEdits.length === 0) return middleResult;
      const middleTargets = new Set(middleEdits.map((edit) => edit.targetId));
      const middleReplacements = new Map<string, StoredReplacement>();
      for (const edit of middleEdits) middleReplacements.set(edit.targetId, edit.replacement);
      const afterMiddle = applyStoredReplacements(simulatedEntries, middleReplacements);
      let blockResult: { entries: SessionBoundaryDraft[]; finalTokens: number } | undefined;
      try {
        const blockExcluded = new Set(baseBlockExcluded);
        for (const target of replacements.keys()) blockExcluded.add(target);
        for (const target of middleTargets) blockExcluded.add(target);
        blockResult = await blockNativeSoftCompaction(
          pi,
          ctx,
          model,
          policy,
          compress,
          afterMiddle,
          middleResult.finalTokens,
          thresholdTokens,
          passNumber,
          signal,
          isCurrent,
          blockExcluded,
          false,
          onProgress,
        );
      } catch (error) {
        checkCurrent();
        if (isAbortLike(error)) throw error;
        return middleResult;
      }
      if (!blockResult) return middleResult;
      const middleMarker = middleResult.entries.find((entry) => entry.type === "custom");
      const blockMarker = blockResult.entries.find((entry) => entry.type === "custom");
      const blockEdits = blockResult.entries.filter(
        (entry): entry is ContextEditEntryDraft => entry.type === "context_edit",
      );
      const allEdits = [...middleEdits, ...blockEdits];
      const combinedMarker: CustomEntryDraft = {
        type: "custom",
        customType: SOFT_PASS_TYPE,
        data: {
          pass: passNumber,
          mode: "middle+blocks",
          model: `${model.provider}/${model.id}`,
          summarizers: [
            ...new Set([
              ...(middleMarker ? markerSummarizers(middleMarker) : []),
              ...(blockMarker ? markerSummarizers(blockMarker) : []),
            ]),
          ],
          targets: allEdits.map((edit) => edit.targetId),
          chunks: middleMarker ? markerChunks(middleMarker) : [],
          blockTargets: blockEdits.map((edit) => edit.targetId),
        },
      };
      return { entries: [...allEdits, combinedMarker], finalTokens: blockResult.finalTokens };
    };

    const currentBlockExcluded = new Set(baseBlockExcluded);
    for (const target of replacements.keys()) currentBlockExcluded.add(target);

    if (passIndex === 0) {
      const shareMet = blockShareMeetsThreshold(
        simulatedEntries,
        model,
        compress,
        policy,
        currentTokens,
        currentBlockExcluded,
        ctx.cwd,
      );
      if (shareMet) {
        const blockResult = await tryBlock(simulatedEntries, true);
        if (blockResult) accepted = blockResult;
      }
      if (!accepted) {
        const middleResult = await tryMiddle();
        if (middleResult) {
          accepted = await supplementBlocksAfterMiddle(middleResult);
        } else {
          const fallbackBlock = await tryBlock(simulatedEntries, false);
          if (fallbackBlock) accepted = fallbackBlock;
        }
      }
    } else if (settings.softCompaction.middleCompaction.enabled) {
      const shareMet = blockShareMeetsThreshold(
        simulatedEntries,
        model,
        compress,
        policy,
        currentTokens,
        currentBlockExcluded,
        ctx.cwd,
      );
      const middleResult = await tryMiddle();
      if (middleResult) {
        accepted = shareMet ? middleResult : await supplementBlocksAfterMiddle(middleResult);
      } else {
        const fallbackBlock = await tryBlock(simulatedEntries, false);
        if (fallbackBlock) accepted = fallbackBlock;
      }
    } else {
      const fallbackBlock = await tryBlock(simulatedEntries, false);
      if (fallbackBlock) accepted = fallbackBlock;
    }

    if (!accepted) {
      if (accumulated.length > 0) break;
      if (lastError) throw lastError;
      break;
    }
    for (const draft of accepted.entries) {
      if (draft.type === "custom" && draft.customType === SOFT_PASS_TYPE) {
        const data =
          typeof draft.data === "object" && draft.data !== null ? (draft.data as Record<string, unknown>) : {};
        draft.data = {
          ...data,
          ...(background ? { background: true, minBlockTokens: policy.minBlockTokens } : {}),
          tokensBefore: currentTokens,
          tokensAfter: accepted.finalTokens,
          reductionTokens: Math.max(0, currentTokens - accepted.finalTokens),
        };
      }
      accumulated.push(draft);
      if (draft.type === "context_edit") replacements.set(draft.targetId, draft.replacement);
    }
    passesCompleted += 1;
    currentTokens = accepted.finalTokens;
    simulatedEntries = applyStoredReplacements(contextEntries, replacements);
    if (currentTokens <= goalTokens) break;
  }
  if (accumulated.length === 0) return undefined;
  checkCurrent();
  return accumulated;
}

function compactableParts(model: Model<Api>, policy: ResolvedSoftCompactionPolicy) {
  return policy.compress.filter((part) => part === "toolResults" || supportsReasoningCompression(model));
}

export async function softNativeCompaction(
  pi: ExtensionAPI,
  event: TurnEndEvent,
  ctx: ExtensionContext,
  settings: Readonly<AdaptiveCompactSettings>,
  signal: AbortSignal,
  isCurrent: () => boolean,
  onProgress?: SoftProgress,
  pendingDrafts: readonly SessionBoundaryDraft[] = [],
): Promise<SessionBoundaryDraft[] | undefined> {
  if (!settings.enabled || event.outcome !== "completed") return undefined;
  if (event.entries.some((entry) => entry.type === "compaction")) return undefined;
  if (event.message.role !== "assistant") return undefined;
  if (event.message.stopReason !== "stop" && event.message.stopReason !== "toolUse") return undefined;
  const model = ctx.model;
  if (!model) return undefined;
  const policy = resolveSoftCompactionPolicy(settings, model);
  if (!policy) return undefined;
  const compress = compactableParts(model, policy);

  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Soft compaction ownership changed");
  };
  checkCurrent();

  const usage = ctx.getContextUsage();
  if (
    !usage ||
    usage.tokens === null ||
    !Number.isFinite(usage.tokens) ||
    !Number.isSafeInteger(usage.contextWindow) ||
    usage.contextWindow <= 0
  ) {
    return undefined;
  }
  const compactionSettings = compactionSettingsForModel(pi, model);
  if (
    !compactionSettings.enabled ||
    !Number.isSafeInteger(compactionSettings.reserveTokens) ||
    compactionSettings.reserveTokens < 0
  ) {
    return undefined;
  }
  const contextEntries = event.context?.contextEntries ?? ctx.sessionManager.buildSessionProjection().entries;
  const pendingContextEdits = event.entries.some((entry) => entry.type === "context_edit");
  const projectedTokens = pendingContextEdits
    ? estimateProjectedEntriesTokens(contextEntries, new Map())
    : usage.tokens;
  if (
    !shouldCompact(projectedTokens, usage.contextWindow, {
      enabled: true,
      reserveTokens: compactionSettings.reserveTokens,
      keepRecentTokens: compactionSettings.keepRecentTokens,
    })
  ) {
    return undefined;
  }
  const branch = ctx.sessionManager.getBranch();
  const thresholdTokens = usage.contextWindow - compactionSettings.reserveTokens;
  const goalTokens = Math.min(
    thresholdTokens,
    Math.floor((usage.contextWindow * (100 - policy.minFreePercent)) / 100),
  );
  const pendingReplacements = new Map<string, StoredReplacement>();
  const pendingMarkerCount = pendingDrafts.filter(
    (draft) => draft.type === "custom" && draft.customType === SOFT_PASS_TYPE,
  ).length;
  for (const draft of pendingDrafts) {
    if (draft.type === "context_edit") pendingReplacements.set(draft.targetId, draft.replacement);
  }
  const pendingTargets = new Set<string>(
    event.entries.flatMap((entry) => (entry.type === "context_edit" ? [entry.targetId] : [])),
  );
  for (const target of pendingReplacements.keys()) pendingTargets.add(target);
  const estimatedBase = estimateProjectedEntriesTokens(contextEntries, new Map());
  const effectiveEntries =
    pendingReplacements.size > 0 ? applyStoredReplacements(contextEntries, pendingReplacements) : contextEntries;
  const effectiveTokens =
    pendingReplacements.size > 0
      ? Math.max(
          0,
          projectedTokens -
            Math.max(
              0,
              estimatedBase - estimateProjectedEntriesTokens(contextEntries, pendingReplacements),
            ),
        )
      : projectedTokens;
  const totalPassCount = softPassCount(branch, "all") + pendingMarkerCount;
  const foregroundPasses = softPassCount(branch, "foreground");
  let extra: SessionBoundaryDraft[] | undefined;
  if (foregroundPasses < policy.maxPasses) {
    extra = await runSoftPasses({
      pi,
      ctx,
      model,
      policy,
      compress,
      settings,
      contextEntries: effectiveEntries,
      projectedTokens: effectiveTokens,
      thresholdTokens,
      goalTokens,
      passCount: totalPassCount,
      passBudgetUsed: foregroundPasses,
      passBudgetLimit: policy.maxPasses,
      branch,
      pendingTargets,
      signal,
      isCurrent,
      onProgress,
    });
  }
  if (pendingDrafts.length === 0) {
    if (!extra) return undefined;
    const finalReplacements = new Map<string, StoredReplacement>();
    for (const draft of extra) {
      if (draft.type === "context_edit") finalReplacements.set(draft.targetId, draft.replacement);
    }
    if (estimateProjectedEntriesTokens(contextEntries, finalReplacements) > thresholdTokens) return undefined;
    return extra;
  }
  const combined = [...pendingDrafts, ...(extra ?? [])];
  const finalReplacements = new Map<string, StoredReplacement>();
  for (const draft of combined) {
    if (draft.type === "context_edit") finalReplacements.set(draft.targetId, draft.replacement);
  }
  if (estimateProjectedEntriesTokens(contextEntries, finalReplacements) > thresholdTokens) return undefined;
  return combined;
}

export async function softNativeCompactionNow(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  settings: Readonly<AdaptiveCompactSettings>,
  signal: AbortSignal,
  isCurrent: () => boolean,
  onProgress?: SoftProgress,
): Promise<SessionBoundaryDraft[] | undefined> {
  if (!settings.enabled) throw new Error("Soft compaction is disabled in pi-adaptive-compact settings.");
  const model = ctx.model;
  if (!model) throw new Error("Soft compaction requires an active model.");
  const policy = resolveSoftCompactionPolicy(settings, model);
  if (!policy) {
    throw new Error(`Soft compaction is not configured for ${model.provider}/${model.id}.`);
  }
  const compress = compactableParts(model, policy);
  const checkCurrent = () => {
    signal.throwIfAborted();
    if (!isCurrent()) throw new Error("Soft compaction ownership changed");
  };
  checkCurrent();
  const compactionSettings = compactionSettingsForModel(pi, model);
  if (
    !Number.isSafeInteger(compactionSettings.reserveTokens) ||
    compactionSettings.reserveTokens < 0
  ) {
    throw new Error("Pi compaction reserveTokens is invalid.");
  }
  const usage = ctx.getContextUsage();
  const contextWindow =
    usage && Number.isSafeInteger(usage.contextWindow) && usage.contextWindow > 0
      ? usage.contextWindow
      : model.contextWindow;
  if (!Number.isSafeInteger(contextWindow) || contextWindow <= 0) {
    throw new Error("The active model has an invalid context window.");
  }
  const contextEntries = ctx.sessionManager.buildSessionProjection().entries;
  const estimatedTokens = estimateProjectedEntriesTokens(contextEntries, new Map());
  const projectedTokens =
    usage && usage.tokens !== null && Number.isFinite(usage.tokens) ? usage.tokens : estimatedTokens;
  const thresholdTokens = contextWindow - compactionSettings.reserveTokens;
  const goalTokens = Math.min(
    thresholdTokens,
    Math.floor((contextWindow * (100 - policy.minFreePercent)) / 100),
  );
  const branch = ctx.sessionManager.getBranch();
  const passCount = softPassCount(branch, "all");
  const foregroundPasses = softPassCount(branch, "foreground");
  if (foregroundPasses >= policy.maxPasses) {
    throw new Error("Soft compaction pass limit reached; use Full compaction.");
  }
  return runSoftPasses({
    pi,
    ctx,
    model,
    policy,
    compress,
    settings,
    contextEntries,
    projectedTokens,
    thresholdTokens,
    goalTokens,
    passCount,
    passBudgetUsed: foregroundPasses,
    passBudgetLimit: policy.maxPasses,
    branch,
    pendingTargets: new Set(),
    signal,
    isCurrent,
    forceMiddleSelection: true,
    onProgress,
  });
}


function lastBackgroundTokensAfter(branch: readonly SessionEntry[], modelKey: string): number | undefined {
  let start = 0;
  for (let index = branch.length - 1; index >= 0; index--) {
    if (branch[index]!.type === "compaction") {
      start = index + 1;
      break;
    }
  }
  for (let index = branch.length - 1; index >= start; index--) {
    const entry = branch[index]!;
    if (entry.type !== "custom" || entry.customType !== SOFT_PASS_TYPE) continue;
    const data =
      typeof entry.data === "object" && entry.data !== null ? (entry.data as Record<string, unknown>) : undefined;
    if (data?.background !== true || data.model !== modelKey) continue;
    if (typeof data.tokensAfter === "number" && Number.isFinite(data.tokensAfter)) return data.tokensAfter;
  }
  return undefined;
}

function backgroundMinBlockTokens(
  contextEntries: ProjectedEntries,
  branch: readonly SessionEntry[],
  modelKey: string,
  high: number,
  floorSetting: number,
): number {
  const previous = lastBackgroundTokensAfter(branch, modelKey);
  if (previous === undefined) return high;
  const currentEstimate = estimateProjectedEntriesTokens(contextEntries, new Map());
  const growth = Math.max(0, currentEstimate - previous);
  const floor = Math.min(high, Math.max(0, floorSetting));
  return Math.min(high, Math.max(floor, high - Math.floor(growth)));
}

export async function backgroundNativeSoftCompaction(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  settings: Readonly<AdaptiveCompactSettings>,
  contextEntries: ProjectedEntries,
  projectedTokens: number,
  thresholdTokens: number,
  goalTokens: number,
  branch: readonly SessionEntry[],
  signal: AbortSignal,
  isCurrent: () => boolean,
  onProgress?: SoftProgress,
): Promise<SessionBoundaryDraft[] | undefined> {
  if (!settings.enabled) return undefined;
  const model = ctx.model;
  if (!model) return undefined;
  const policy = resolveSoftCompactionPolicy(settings, model);
  if (!policy || !policy.background.enabled) return undefined;
  const backgroundPasses = softPassCount(branch, "background");
  if (backgroundPasses >= policy.background.maxPasses) return undefined;
  const totalPassCount = softPassCount(branch, "all");
  const compress = compactableParts(model, policy);
  const backgroundPolicy: ResolvedSoftCompactionPolicy = {
    ...policy,
    concurrency: policy.background.concurrency,
    minBlockTokens: backgroundMinBlockTokens(
      contextEntries,
      branch,
      `${model.provider}/${model.id}`,
      policy.background.minBlockTokens,
      policy.background.minBlockTokensFloor,
    ),
  };
  return runSoftPasses({
    pi,
    ctx,
    model,
    policy: backgroundPolicy,
    compress,
    settings,
    contextEntries,
    projectedTokens,
    thresholdTokens,
    goalTokens,
    passCount: totalPassCount,
    passBudgetUsed: backgroundPasses,
    passBudgetLimit: policy.background.maxPasses,
    background: true,
    branch,
    pendingTargets: new Set(),
    signal,
    isCurrent,
    onProgress,
  });
}

export async function softRepackMiddleCompaction(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  settings: Readonly<AdaptiveCompactSettings>,
  policy: ResolvedSoftCompactionPolicy,
  contextEntries: ProjectedEntries,
  projectedTokens: number,
  thresholdTokens: number,
  signal: AbortSignal,
  isCurrent: () => boolean,
  onProgress?: SoftProgress,
): Promise<ContextEditEntryDraft[] | undefined> {
  const model = ctx.model;
  if (!model) return undefined;
  const repackSettings: AdaptiveCompactSettings = {
    ...settings,
    softCompaction: {
      ...settings.softCompaction,
      middleCompaction: { ...settings.softCompaction.middleCompaction, enabled: true },
    },
  };
  const drafts = await runSoftPasses({
    pi,
    ctx,
    model,
    policy,
    compress: [],
    settings: repackSettings,
    contextEntries,
    projectedTokens,
    thresholdTokens,
    goalTokens: thresholdTokens,
    passCount: 0,
    passBudgetUsed: 0,
    passBudgetLimit: 1,
    background: false,
    branch: ctx.sessionManager.getBranch(),
    pendingTargets: new Set(),
    signal,
    isCurrent,
    onProgress,
  });
  if (!drafts) return undefined;
  return drafts.filter((draft): draft is ContextEditEntryDraft => draft.type === "context_edit");
}
