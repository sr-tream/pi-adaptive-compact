import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
  buildSessionProjection,
  type ContextEditEntryDraft,
  DEFAULT_COMPACTION_SETTINGS,
  estimateTokens,
  type ExtensionAPI,
  type ExtensionContext,
  type SessionEntry,
} from "@earendil-works/pi-coding-agent";
import { CHECKPOINT_KIND, latestCheckpoint } from "./checkpoint.js";
import { softRepackMiddleCompaction } from "./native-soft.js";
import type { AdaptiveCompactSettings, ResolvedSoftCompactionPolicy } from "./settings.js";

export const REPACK_DETAILS_KIND = "adaptive-compact:repack-v1";

export interface CheckpointRepackResult {
  edits: ContextEditEntryDraft[];
  summary: string;
  firstKeptEntryId: string;
  tokensBefore: number;
  details: { kind: typeof REPACK_DETAILS_KIND; checkpointId: string; sourceCompactionId: string; rawTokens: number };
  rawTokens: number;
  usedMiddleCompaction: boolean;
}

function compactionReserveTokens(pi: ExtensionAPI, model: NonNullable<ExtensionContext["model"]>): number {
  const raw = pi.getSettings() as {
    compaction?: { reserveTokens?: number; modelOverrides?: Record<string, { reserveTokens?: number }> };
  };
  const compaction = raw.compaction;
  return (
    compaction?.modelOverrides?.[`${model.provider}/${model.id}`]?.reserveTokens ??
    compaction?.reserveTokens ??
    DEFAULT_COMPACTION_SETTINGS.reserveTokens
  );
}

function previousLocalCut(branch: readonly SessionEntry[], checkpointIndex: number): SessionEntry | undefined {
  for (let index = checkpointIndex - 1; index >= 0; index--) {
    const entry = branch[index]!;
    if (entry.type !== "compaction") continue;
    const details = entry.details as { kind?: unknown } | undefined;
    if (details?.kind === CHECKPOINT_KIND) continue;
    if (entry.firstKeptEntryId && branch.some((candidate) => candidate.id === entry.firstKeptEntryId)) return entry;
  }
  return undefined;
}

function estimateFullContext(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  messages: readonly AgentMessage[],
  requestSystemMessages?: readonly AgentMessage[],
): number {
  let tokens = 0;
  if (requestSystemMessages) {
    for (const message of requestSystemMessages) tokens += estimateTokens(message);
  } else {
    const prompt = ctx.getSystemPrompt?.();
    if (prompt) tokens += estimateTokens({ role: "system", content: prompt, timestamp: 0 });
  }
  const rawPi = pi as unknown as {
    getActiveTools?: () => string[];
    getAllTools?: () => Array<{ name?: string; description?: string; parameters?: unknown }>;
  };
  const active = new Set(rawPi.getActiveTools?.() ?? []);
  const tools = (rawPi.getAllTools?.() ?? []).filter((tool) => typeof tool.name === "string" && active.has(tool.name));
  if (tools.length > 0) {
    tokens += estimateTokens({
      role: "system",
      content: JSON.stringify(tools.map((tool) => ({ name: tool.name, description: tool.description, parameters: tool.parameters }))),
      timestamp: 0,
    });
  }
  for (const message of messages) tokens += estimateTokens(message);
  return tokens;
}

export async function repackRemoteCheckpoint(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  settings: AdaptiveCompactSettings,
  signal: AbortSignal,
  isCurrent: () => boolean,
  onProgress?: (step: number, total?: number) => void,
  requestSystemMessages?: readonly AgentMessage[],
): Promise<CheckpointRepackResult | undefined> {
  if (!settings.checkpointRepack.enabled) return undefined;
  const model = ctx.model;
  if (!model) return undefined;
  const branch = ctx.sessionManager.getBranch();
  const checkpoint = latestCheckpoint(branch);
  if (!checkpoint) return undefined;
  const checkpointIndex = branch.findIndex((entry) => entry.id === checkpoint.entry.id);
  if (checkpointIndex < 0) return undefined;

  const priorLocal = previousLocalCut(branch, checkpointIndex);
  const hasContextBefore = branch
    .slice(0, checkpointIndex)
    .some((entry) => entry.type === "message" || entry.type === "custom_message" || entry.type === "branch_summary");
  if (!hasContextBefore) return undefined;
  const firstKeptEntryId = priorLocal?.type === "compaction" ? priorLocal.firstKeptEntryId : branch[0]?.id;
  if (!firstKeptEntryId) return undefined;

  const summary =
    priorLocal?.type === "compaction" && priorLocal.summary.trim()
      ? `${priorLocal.summary}\n\nRemote compaction checkpoint ${checkpoint.details.checkpointId} was repacked into local history.`
      : `Remote compaction checkpoint ${checkpoint.details.checkpointId} was repacked into local history.`;

  const previewId = "__adaptive_compact_repack_preview__";
  const previewBoundary = {
    type: "compaction" as const,
    id: previewId,
    parentId: branch.at(-1)?.id ?? null,
    timestamp: new Date().toISOString(),
    summary,
    firstKeptEntryId,
    tokensBefore: 0,
    details: { kind: REPACK_DETAILS_KIND },
  } satisfies SessionEntry;
  const previewEntries = [...branch, previewBoundary];
  const projection = buildSessionProjection(previewEntries, previewId);
  const rawTokens = estimateFullContext(pi, ctx, projection.messages, requestSystemMessages);
  const rawEntries = projection.entries.filter((entry) => entry.sourceEntry.id !== previewId);

  const contextWindow = ctx.getContextUsage()?.contextWindow ?? model.contextWindow;
  const reserveTokens = compactionReserveTokens(pi, model);
  if (
    !Number.isSafeInteger(contextWindow) ||
    contextWindow <= 0 ||
    !Number.isSafeInteger(reserveTokens) ||
    reserveTokens < 0
  )
    return undefined;
  const thresholdTokens = contextWindow - reserveTokens;
  if (thresholdTokens <= 0) return undefined;

  let edits: ContextEditEntryDraft[] = [];
  if (rawTokens > thresholdTokens) {
    const policy: ResolvedSoftCompactionPolicy = {
      compress: [],
      summarizer: settings.checkpointRepack.model ?? "self",
      minCompressiblePercent: settings.softCompaction.minCompressiblePercent,
      minSavingPercent: settings.softCompaction.minSavingPercent,
      minBlockTokens: settings.softCompaction.minBlockTokens,
      minFreePercent: settings.softCompaction.minFreePercent,
      maxPasses: 1,
      keepRecentTokens: settings.softCompaction.keepRecentTokens,
      concurrency: settings.softCompaction.concurrency,
      reasoningSummary: settings.softCompaction.reasoningSummary,
      background: settings.softCompaction.background,
    };
    edits =
      (await softRepackMiddleCompaction(
        pi,
        ctx,
        settings,
        policy,
        rawEntries,
        rawTokens,
        thresholdTokens,
        signal,
        isCurrent,
        onProgress,
      )) ?? [];
  }

  // Validate the complete projected context before committing anything, including
  // synthetic boundary summary, system prompt and tool declarations.
  let parentId = branch.at(-1)?.id ?? null;
  const syntheticEdits = edits.map((edit, index) => {
    const id = `__adaptive_compact_repack_edit_${index}__`;
    const entry = {
      type: "context_edit" as const,
      id,
      parentId,
      timestamp: new Date().toISOString(),
      targetId: edit.targetId,
      replacement: edit.replacement,
    };
    parentId = id;
    return entry;
  });
  const finalBoundary = { ...previewBoundary, id: "__adaptive_compact_repack_final__", parentId };
  const finalProjection = buildSessionProjection(
    [...branch, ...syntheticEdits, finalBoundary as SessionEntry],
    finalBoundary.id,
  );
  const finalTokens = estimateFullContext(pi, ctx, finalProjection.messages, requestSystemMessages);
  if (finalTokens > thresholdTokens) return undefined;

  return {
    edits,
    summary,
    firstKeptEntryId,
    tokensBefore: rawTokens,
    details: {
      kind: REPACK_DETAILS_KIND,
      checkpointId: checkpoint.details.checkpointId,
      sourceCompactionId: checkpoint.entry.id,
      rawTokens,
    },
    rawTokens,
    usedMiddleCompaction: edits.length > 0,
  };
}

export function mergedRepackMessages(
  requestMessages: readonly AgentMessage[],
  projected: readonly AgentMessage[],
): AgentMessage[] {
  const systemsByGap = new Map<number, AgentMessage[]>();
  let nonSystemBefore = 0;
  for (const message of requestMessages) {
    if (message.role === "system") {
      const list = systemsByGap.get(nonSystemBefore) ?? [];
      list.push(message);
      systemsByGap.set(nonSystemBefore, list);
    } else {
      nonSystemBefore += 1;
    }
  }
  const projectedNonSystem = projected.filter((message) => message.role !== "system");
  const merged: AgentMessage[] = [];
  for (let index = 0; index <= projectedNonSystem.length; index++) {
    const systems = systemsByGap.get(index);
    if (systems) merged.push(...systems);
    if (index < projectedNonSystem.length) merged.push(projectedNonSystem[index]!);
  }
  for (const [gap, systems] of systemsByGap) {
    if (gap > projectedNonSystem.length) merged.push(...systems);
  }
  return merged;
}
