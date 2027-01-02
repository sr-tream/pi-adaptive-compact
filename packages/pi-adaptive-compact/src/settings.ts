import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { mkdir, open, rename, rm, writeFile } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import type { RemoteCompactionProtocolSetting } from "./model-api.js";

export const ADAPTIVE_COMPACT_SETTINGS_FILE = "pi-adaptive-compact.json";
export const MAX_SETTINGS_BYTES = 64 * 1024;

export type SoftCompactionPart = "reasoning" | "toolResults";
export type SoftCompactionSummarizer = "self" | { provider: string; model: string };

export type ReasoningSummaryMode = "structured" | "prose" | "drop" | "thinking";
const REASONING_SUMMARY_MODES = new Set<ReasoningSummaryMode>(["structured", "prose", "drop", "thinking"]);

export interface CheckpointRepackSettings {
  enabled: boolean;
  model?: SoftCompactionSummarizer;
}

export interface SoftCompactionModelPolicy {
  compress: SoftCompactionPart[];
  reasoningSummary?: ReasoningSummaryMode;
  summarizer?: SoftCompactionSummarizer;
  fallbackSummarizer?: SoftCompactionSummarizer;
  minCompressiblePercent?: number;
  minSavingPercent?: number;
  minBlockTokens?: number;
  minFreePercent?: number;
  maxPasses?: number;
  keepRecentTokens?: number;
}

export interface SoftMiddleCompactionSettings {
  enabled: boolean;
  keepLeadingTokens: number;
  minChunkTokens: number;
  maxSelectionRounds: number;
}

export interface SoftBackgroundCompactionSettings {
  enabled: boolean;
  startPercent: number;
  concurrency: number;
  maxPasses: number;
  minBlockTokens: number;
  minBlockTokensFloor: number;
  idleTriggerMinutes: number;
}

export interface SoftCompactionSettings {
  minCompressiblePercent: number;
  minSavingPercent: number;
  minBlockTokens: number;
  minFreePercent: number;
  maxPasses: number;
  keepRecentTokens: number;
  concurrency: number;
  reasoningSummary: ReasoningSummaryMode;
  summarizer: SoftCompactionSummarizer;
  fallbackSummarizer?: SoftCompactionSummarizer;
  middleCompaction: SoftMiddleCompactionSettings;
  background: SoftBackgroundCompactionSettings;
  models: Record<string, SoftCompactionModelPolicy>;
}

export interface ResolvedSoftCompactionPolicy {
  compress: SoftCompactionPart[];
  summarizer: SoftCompactionSummarizer;
  fallbackSummarizer?: SoftCompactionSummarizer;
  minCompressiblePercent: number;
  minSavingPercent: number;
  minBlockTokens: number;
  minFreePercent: number;
  maxPasses: number;
  keepRecentTokens: number;
  concurrency: number;
  reasoningSummary: ReasoningSummaryMode;
  background: SoftBackgroundCompactionSettings;
}

export interface AdaptiveCompactSettings {
  enabled: boolean;
  protocol: RemoteCompactionProtocolSetting;
  asyncCompaction: boolean;
  modelAsyncCompactThresholdPercent: number;
  asyncCompactionRootOnly: boolean;
  apiProfiles: Record<string, "codex-responses-v1">;
  requestTimeoutMs: number;
  maxRetries: number;
  replacementTokenBudget: number;
  notifyOnFallback: boolean;
  checkpointRecovery: "summarize" | "cancel";
  checkpointRepack: CheckpointRepackSettings;
  softCompaction: SoftCompactionSettings;
}

export const DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS: Readonly<SoftMiddleCompactionSettings> = Object.freeze({
  enabled: true,
  keepLeadingTokens: 4_000,
  minChunkTokens: 1_000,
  maxSelectionRounds: 3,
});

export const DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS: Readonly<SoftBackgroundCompactionSettings> = Object.freeze({
  enabled: false,
  startPercent: 50,
  concurrency: 2,
  maxPasses: 3,
  minBlockTokens: 2048,
  minBlockTokensFloor: 1024,
  idleTriggerMinutes: 5,
});

export const DEFAULT_SOFT_COMPACTION_SETTINGS: Readonly<SoftCompactionSettings> = Object.freeze({
  minCompressiblePercent: 50,
  minSavingPercent: 20,
  minBlockTokens: 1024,
  minFreePercent: 30,
  maxPasses: 3,
  keepRecentTokens: 20_000,
  concurrency: 4,
  reasoningSummary: "structured",
  summarizer: "self",
  middleCompaction: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS,
  background: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS,
  models: {},
});

export const DEFAULT_ADAPTIVE_COMPACT_SETTINGS: Readonly<AdaptiveCompactSettings> = Object.freeze({
  enabled: true,
  protocol: "auto",
  asyncCompaction: false,
  modelAsyncCompactThresholdPercent: 65,
  asyncCompactionRootOnly: false,
  apiProfiles: {},
  requestTimeoutMs: 300_000,
  maxRetries: 2,
  replacementTokenBudget: 64_000,
  notifyOnFallback: true,
  checkpointRecovery: "summarize",
  checkpointRepack: Object.freeze({ enabled: false }),
  softCompaction: DEFAULT_SOFT_COMPACTION_SETTINGS,
});

const TOP_LEVEL_LIMITS = Object.freeze({
  modelAsyncCompactThresholdPercent: { minimum: 1, maximum: 100 },
  requestTimeoutMs: { minimum: 30_000, maximum: 600_000 },
  maxRetries: { minimum: 0, maximum: 2 },
  replacementTokenBudget: { minimum: 8_000, maximum: 128_000 },
});

const SOFT_LIMITS = Object.freeze({
  minCompressiblePercent: { minimum: 1, maximum: 100 },
  minSavingPercent: { minimum: 0, maximum: 100 },
  minBlockTokens: { minimum: 0, maximum: 10_000_000 },
  minFreePercent: { minimum: 0, maximum: 90 },
  maxPasses: { minimum: 1, maximum: 10 },
  keepRecentTokens: { minimum: 0, maximum: 10_000_000 },
  concurrency: { minimum: 1, maximum: 16 },
  keepLeadingTokens: { minimum: 0, maximum: 10_000_000 },
  minChunkTokens: { minimum: 1, maximum: 10_000_000 },
  maxSelectionRounds: { minimum: 1, maximum: 10 },
  startPercent: { minimum: 1, maximum: 99 },
});

const SOFT_COMPACTION_KEYS = new Set([
  "minCompressiblePercent",
  "minSavingPercent",
  "minBlockTokens",
  "minFreePercent",
  "maxPasses",
  "keepRecentTokens",
  "concurrency",
  "reasoningSummary",
  "summarizer",
  "fallbackSummarizer",
  "middleCompaction",
  "background",
  "models",
]);
const SOFT_MIDDLE_KEYS = new Set([
  "enabled",
  "keepLeadingTokens",
  "minChunkTokens",
  "maxSelectionRounds",
]);
const SOFT_BACKGROUND_KEYS = new Set(["enabled", "startPercent", "concurrency", "maxPasses", "minBlockTokens", "minBlockTokensFloor", "idleTriggerMinutes"]);
const SOFT_MODEL_KEYS = new Set([
  "compress",
  "reasoningSummary",
  "summarizer",
  "fallbackSummarizer",
  "minCompressiblePercent",
  "minSavingPercent",
  "minBlockTokens",
  "minFreePercent",
  "maxPasses",
  "keepRecentTokens",
]);
const SOFT_PARTS: readonly SoftCompactionPart[] = ["reasoning", "toolResults"];
const MAX_IDENTIFIER_LENGTH = 512;

const BUILT_IN_APIS = new Set([
  "openai-completions",
  "mistral-conversations",
  "openai-codex-responses",
  "openai-responses",
  "azure-openai-responses",
  "anthropic-messages",
  "bedrock-converse-stream",
  "google-generative-ai",
  "google-vertex",
  "pi-messages",
]);
const MAX_API_PROFILE_ID_LENGTH = 256;

export interface AdaptiveCompactSettingsState {
  kind: "missing" | "loaded" | "invalid";
  path: string;
  settings: AdaptiveCompactSettings;
  document?: Record<string, unknown>;
  issue?: string;
}

export interface AdaptiveCompactSettingsRuntime {
  get(): Readonly<AdaptiveCompactSettingsState>;
  reload(signal?: AbortSignal): Promise<Readonly<AdaptiveCompactSettingsState>>;
  update(patch: Partial<AdaptiveCompactSettings>, signal?: AbortSignal): Promise<Readonly<AdaptiveCompactSettingsState>>;
  flush(): Promise<void>;
}

export function savedCheckpointRecovery(state: Readonly<AdaptiveCompactSettingsState>) {
  const { document, settings } = state;
  if (state.kind !== "loaded" || !document || !Object.hasOwn(document, "checkpointRecovery")) return undefined;
  return document.checkpointRecovery === settings.checkpointRecovery ? settings.checkpointRecovery : undefined;
}

export function allowsNativeRecovery(state: Readonly<AdaptiveCompactSettingsState>): boolean {
  return state.settings.enabled && savedCheckpointRecovery(state) === "summarize";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function validInteger(value: unknown, minimum: number, maximum: number): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= minimum && value <= maximum;
}

function hasWhitespaceOrControl(value: string): boolean {
  return [...value].some((character) => {
    const code = character.codePointAt(0) ?? 0;
    return code <= 0x20 || code === 0x7f;
  });
}

function validIdentifier(value: unknown): value is string {
  return (
    typeof value === "string" &&
    value.length > 0 &&
    value.length <= MAX_IDENTIFIER_LENGTH &&
    value.trim() === value &&
    !hasWhitespaceOrControl(value)
  );
}

function validModelKey(value: string): boolean {
  const slash = value.indexOf("/");
  return (
    slash > 0 &&
    slash < value.length - 1 &&
    !["__proto__", "constructor", "prototype"].includes(value) &&
    validIdentifier(value.slice(0, slash)) &&
    validIdentifier(value.slice(slash + 1))
  );
}

function normalizeSoftSummarizer(value: unknown): SoftCompactionSummarizer | undefined {
  if (value === "self") return "self";
  if (!isRecord(value)) return undefined;
  const keys = Object.keys(value);
  if (keys.length !== 2 || !keys.includes("provider") || !keys.includes("model")) return undefined;
  if (!validIdentifier(value.provider) || !validIdentifier(value.model)) return undefined;
  return { provider: value.provider, model: value.model };
}

function normalizeSoftCompactionModelPolicy(value: unknown): SoftCompactionModelPolicy | undefined {
  if (!isRecord(value)) return undefined;
  if (!Object.keys(value).every((key) => SOFT_MODEL_KEYS.has(key))) return undefined;
  const rawCompress = value.compress;
  if (!Array.isArray(rawCompress) || rawCompress.length === 0) return undefined;
  if (
    !rawCompress.every(
      (part): part is SoftCompactionPart => typeof part === "string" && SOFT_PARTS.includes(part as SoftCompactionPart),
    ) ||
    new Set(rawCompress).size !== rawCompress.length
  )
    return undefined;
  const compress = SOFT_PARTS.filter((part) => rawCompress.includes(part));
  const policy: SoftCompactionModelPolicy = { compress };
  if (Object.hasOwn(value, "summarizer")) {
    const summarizer = normalizeSoftSummarizer(value.summarizer);
    if (!summarizer) return undefined;
    policy.summarizer = summarizer;
  }
  if (Object.hasOwn(value, "fallbackSummarizer")) {
    const fallbackSummarizer = normalizeSoftSummarizer(value.fallbackSummarizer);
    if (!fallbackSummarizer) return undefined;
    policy.fallbackSummarizer = fallbackSummarizer;
  }
  if (Object.hasOwn(value, "reasoningSummary")) {
    if (!REASONING_SUMMARY_MODES.has(value.reasoningSummary as ReasoningSummaryMode)) return undefined;
    policy.reasoningSummary = value.reasoningSummary as ReasoningSummaryMode;
  }
  for (const field of [
    "minCompressiblePercent",
    "minSavingPercent",
    "minBlockTokens",
    "minFreePercent",
    "maxPasses",
    "keepRecentTokens",
  ] as const) {
    if (!Object.hasOwn(value, field)) continue;
    const limits = SOFT_LIMITS[field];
    const candidate = value[field];
    if (!validInteger(candidate, limits.minimum, limits.maximum)) return undefined;
    policy[field] = candidate;
  }
  return policy;
}

function normalizeSoftMiddleCompactionSettings(value: unknown): SoftMiddleCompactionSettings | undefined {
  if (value === undefined) {
    return {
      enabled: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.enabled,
      keepLeadingTokens: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.keepLeadingTokens,
      minChunkTokens: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.minChunkTokens,
      maxSelectionRounds: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.maxSelectionRounds,
    };
  }
  if (!isRecord(value) || !Object.keys(value).every((key) => SOFT_MIDDLE_KEYS.has(key))) return undefined;
  if (Object.hasOwn(value, "enabled") && typeof value.enabled !== "boolean") return undefined;
  const settings: SoftMiddleCompactionSettings = {
    enabled: typeof value.enabled === "boolean" ? value.enabled : DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.enabled,
    keepLeadingTokens: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.keepLeadingTokens,
    minChunkTokens: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.minChunkTokens,
    maxSelectionRounds: DEFAULT_SOFT_MIDDLE_COMPACTION_SETTINGS.maxSelectionRounds,
  };
  for (const field of ["keepLeadingTokens", "minChunkTokens", "maxSelectionRounds"] as const) {
    if (!Object.hasOwn(value, field)) continue;
    const limits = SOFT_LIMITS[field];
    const candidate = value[field];
    if (!validInteger(candidate, limits.minimum, limits.maximum)) return undefined;
    settings[field] = candidate;
  }
  return settings;
}

function normalizeSoftBackgroundCompactionSettings(
  value: unknown,
): SoftBackgroundCompactionSettings | undefined {
  if (value === undefined) {
    return {
      enabled: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.enabled,
      startPercent: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.startPercent,
      concurrency: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.concurrency,
      maxPasses: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.maxPasses,
      minBlockTokens: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.minBlockTokens,
      minBlockTokensFloor: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.minBlockTokensFloor,
      idleTriggerMinutes: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.idleTriggerMinutes,
    };
  }
  if (!isRecord(value) || !Object.keys(value).every((key) => SOFT_BACKGROUND_KEYS.has(key))) return undefined;
  if (Object.hasOwn(value, "enabled") && typeof value.enabled !== "boolean") return undefined;
  const settings: SoftBackgroundCompactionSettings = {
    enabled: typeof value.enabled === "boolean" ? value.enabled : DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.enabled,
    startPercent: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.startPercent,
    concurrency: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.concurrency,
    maxPasses: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.maxPasses,
    minBlockTokens: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.minBlockTokens,
    minBlockTokensFloor: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.minBlockTokensFloor,
    idleTriggerMinutes: DEFAULT_SOFT_BACKGROUND_COMPACTION_SETTINGS.idleTriggerMinutes,
  };
  if (Object.hasOwn(value, "startPercent")) {
    const startPercent = value.startPercent;
    if (!validInteger(startPercent, SOFT_LIMITS.startPercent.minimum, SOFT_LIMITS.startPercent.maximum)) {
      return undefined;
    }
    settings.startPercent = startPercent;
  }
  if (Object.hasOwn(value, "concurrency")) {
    const concurrency = value.concurrency;
    if (!validInteger(concurrency, 1, 16)) return undefined;
    settings.concurrency = concurrency;
  }
  if (Object.hasOwn(value, "maxPasses")) {
    const maxPasses = value.maxPasses;
    if (!validInteger(maxPasses, 1, 10)) return undefined;
    settings.maxPasses = maxPasses;
  }
  if (Object.hasOwn(value, "minBlockTokens")) {
    const minBlockTokens = value.minBlockTokens;
    if (!validInteger(minBlockTokens, 0, 10_000_000)) return undefined;
    settings.minBlockTokens = minBlockTokens;
  }
  if (Object.hasOwn(value, "minBlockTokensFloor")) {
    const floor = value.minBlockTokensFloor;
    if (!validInteger(floor, 0, 10_000_000)) return undefined;
    settings.minBlockTokensFloor = floor;
  }
  if (Object.hasOwn(value, "idleTriggerMinutes")) {
    const idleTriggerMinutes = value.idleTriggerMinutes;
    if (!validInteger(idleTriggerMinutes, 0, 1440)) return undefined;
    settings.idleTriggerMinutes = idleTriggerMinutes;
  }
  return settings;
}

function normalizeSoftCompactionSettings(value: unknown): SoftCompactionSettings | undefined {
  const defaults = DEFAULT_SOFT_COMPACTION_SETTINGS;
  if (value === undefined) {
    return {
      minCompressiblePercent: defaults.minCompressiblePercent,
      minSavingPercent: defaults.minSavingPercent,
      minBlockTokens: defaults.minBlockTokens,
      minFreePercent: defaults.minFreePercent,
      maxPasses: defaults.maxPasses,
      keepRecentTokens: defaults.keepRecentTokens,
      concurrency: defaults.concurrency,
      reasoningSummary: defaults.reasoningSummary,
      summarizer: "self",
      middleCompaction: normalizeSoftMiddleCompactionSettings(undefined)!,
      background: normalizeSoftBackgroundCompactionSettings(undefined)!,
      models: {},
    };
  }
  if (!isRecord(value)) return undefined;
  if (!Object.keys(value).every((key) => SOFT_COMPACTION_KEYS.has(key))) return undefined;
  const middleCompaction = normalizeSoftMiddleCompactionSettings(
    Object.hasOwn(value, "middleCompaction") ? value.middleCompaction : undefined,
  );
  if (!middleCompaction) return undefined;
  const background = normalizeSoftBackgroundCompactionSettings(
    Object.hasOwn(value, "background") ? value.background : undefined,
  );
  if (!background) return undefined;
  const settings: SoftCompactionSettings = {
    minCompressiblePercent: defaults.minCompressiblePercent,
    minSavingPercent: defaults.minSavingPercent,
    minBlockTokens: defaults.minBlockTokens,
    minFreePercent: defaults.minFreePercent,
    maxPasses: defaults.maxPasses,
    keepRecentTokens: defaults.keepRecentTokens,
    concurrency: defaults.concurrency,
    reasoningSummary: defaults.reasoningSummary,
    summarizer: "self",
    middleCompaction,
    background,
    models: {},
  };
  if (Object.hasOwn(value, "summarizer")) {
    const summarizer = normalizeSoftSummarizer(value.summarizer);
    if (!summarizer) return undefined;
    settings.summarizer = summarizer;
  }
  if (Object.hasOwn(value, "fallbackSummarizer")) {
    const fallbackSummarizer = normalizeSoftSummarizer(value.fallbackSummarizer);
    if (!fallbackSummarizer) return undefined;
    settings.fallbackSummarizer = fallbackSummarizer;
  }
  if (Object.hasOwn(value, "reasoningSummary")) {
    if (!REASONING_SUMMARY_MODES.has(value.reasoningSummary as ReasoningSummaryMode)) return undefined;
    settings.reasoningSummary = value.reasoningSummary as ReasoningSummaryMode;
  }
  for (const field of [
    "minCompressiblePercent",
    "minSavingPercent",
    "minBlockTokens",
    "minFreePercent",
    "maxPasses",
    "keepRecentTokens",
    "concurrency",
  ] as const) {
    if (!Object.hasOwn(value, field)) continue;
    const limits = SOFT_LIMITS[field];
    const candidate = value[field];
    if (!validInteger(candidate, limits.minimum, limits.maximum)) return undefined;
    settings[field] = candidate;
  }
  if (Object.hasOwn(value, "models")) {
    if (!isRecord(value.models)) return undefined;
    const models: Record<string, SoftCompactionModelPolicy> = {};
    for (const [key, rawPolicy] of Object.entries(value.models)) {
      if (!validModelKey(key) || !isRecord(value.models) || !Object.hasOwn(value.models, key)) return undefined;
      const policy = normalizeSoftCompactionModelPolicy(rawPolicy);
      if (!policy) return undefined;
      models[key] = policy;
    }
    settings.models = models;
  }
  return settings;
}

function normalizeApiProfiles(value: unknown): Record<string, "codex-responses-v1"> | undefined {
  if (
    !isRecord(value) ||
    (Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null)
  ) {
    return undefined;
  }
  const profiles: Record<string, "codex-responses-v1"> = {};
  for (const [api, profile] of Object.entries(value)) {
    if (
      api.length === 0 ||
      api.length > MAX_API_PROFILE_ID_LENGTH ||
      api.trim() !== api ||
      hasWhitespaceOrControl(api) ||
      BUILT_IN_APIS.has(api) ||
      api === "__proto__" ||
      api === "constructor" ||
      api === "prototype" ||
      profile !== "codex-responses-v1"
    ) {
      return undefined;
    }
    profiles[api] = profile;
  }
  return profiles;
}

function normalizeCheckpointRepackSettings(value: unknown): CheckpointRepackSettings | undefined {
  if (value === undefined) return { enabled: DEFAULT_ADAPTIVE_COMPACT_SETTINGS.checkpointRepack.enabled };
  if (!isRecord(value) || !Object.keys(value).every((key) => key === "enabled" || key === "model")) return undefined;
  if (Object.hasOwn(value, "enabled") && typeof value.enabled !== "boolean") return undefined;
  const settings: CheckpointRepackSettings = {
    enabled: typeof value.enabled === "boolean" ? value.enabled : false,
  };
  if (Object.hasOwn(value, "model")) {
    const model = normalizeSoftSummarizer(value.model);
    if (!model) return undefined;
    settings.model = model;
  }
  return settings;
}

export function normalizeAdaptiveCompactSettings(value: unknown): AdaptiveCompactSettings | undefined {
  if (!isRecord(value)) return undefined;
  for (const field of ["enabled", "asyncCompaction", "asyncCompactionRootOnly", "notifyOnFallback"]) {
    if (Object.hasOwn(value, field) && typeof value[field] !== "boolean") return undefined;
  }
  if (
    Object.hasOwn(value, "protocol") &&
    value.protocol !== "auto" &&
    value.protocol !== "remote-v2" &&
    value.protocol !== "responses-compact" &&
    value.protocol !== "context-management"
  ) {
    return undefined;
  }
  if (
    Object.hasOwn(value, "checkpointRecovery") &&
    value.checkpointRecovery !== "summarize" &&
    value.checkpointRecovery !== "cancel"
  )
    return undefined;
  if (Object.hasOwn(value, "apiProfiles") && normalizeApiProfiles(value.apiProfiles) === undefined) return undefined;
  for (const [field, limits] of Object.entries(TOP_LEVEL_LIMITS) as [
    keyof typeof TOP_LEVEL_LIMITS,
    { minimum: number; maximum: number },
  ][]) {
    if (Object.hasOwn(value, field) && !validInteger(value[field], limits.minimum, limits.maximum)) {
      return undefined;
    }
  }
  const softCompaction = normalizeSoftCompactionSettings(
    Object.hasOwn(value, "softCompaction") ? value.softCompaction : undefined,
  );
  if (!softCompaction) return undefined;
  const checkpointRepack = normalizeCheckpointRepackSettings(
    Object.hasOwn(value, "checkpointRepack") ? value.checkpointRepack : undefined,
  );
  if (!checkpointRepack) return undefined;
  return {
    checkpointRecovery: value.checkpointRecovery === "cancel" ? "cancel" : "summarize",
    checkpointRepack,
    enabled: typeof value.enabled === "boolean" ? value.enabled : DEFAULT_ADAPTIVE_COMPACT_SETTINGS.enabled,
    protocol:
      value.protocol === "remote-v2" ||
      value.protocol === "responses-compact" ||
      value.protocol === "context-management"
        ? value.protocol
        : DEFAULT_ADAPTIVE_COMPACT_SETTINGS.protocol,
    asyncCompaction: Object.hasOwn(value, "asyncCompaction") && value.asyncCompaction === true,
    modelAsyncCompactThresholdPercent:
      Object.hasOwn(value, "modelAsyncCompactThresholdPercent") &&
      typeof value.modelAsyncCompactThresholdPercent === "number"
        ? value.modelAsyncCompactThresholdPercent
        : DEFAULT_ADAPTIVE_COMPACT_SETTINGS.modelAsyncCompactThresholdPercent,
    asyncCompactionRootOnly: Object.hasOwn(value, "asyncCompactionRootOnly") && value.asyncCompactionRootOnly === true,
    apiProfiles: normalizeApiProfiles(value.apiProfiles) ?? structuredClone(DEFAULT_ADAPTIVE_COMPACT_SETTINGS.apiProfiles),
    requestTimeoutMs:
      typeof value.requestTimeoutMs === "number"
        ? value.requestTimeoutMs
        : DEFAULT_ADAPTIVE_COMPACT_SETTINGS.requestTimeoutMs,
    maxRetries: typeof value.maxRetries === "number" ? value.maxRetries : DEFAULT_ADAPTIVE_COMPACT_SETTINGS.maxRetries,
    replacementTokenBudget:
      typeof value.replacementTokenBudget === "number"
        ? value.replacementTokenBudget
        : DEFAULT_ADAPTIVE_COMPACT_SETTINGS.replacementTokenBudget,
    notifyOnFallback:
      typeof value.notifyOnFallback === "boolean"
        ? value.notifyOnFallback
        : DEFAULT_ADAPTIVE_COMPACT_SETTINGS.notifyOnFallback,
    softCompaction,
  };
}

export function hasSoftCompactionModels(settings: Readonly<AdaptiveCompactSettings>): boolean {
  return Object.keys(settings.softCompaction.models).length > 0;
}

export function resolveSoftCompactionPolicy(
  settings: Readonly<AdaptiveCompactSettings>,
  model: { provider: string; id: string },
): ResolvedSoftCompactionPolicy | undefined {
  const key = `${model.provider}/${model.id}`;
  if (!Object.hasOwn(settings.softCompaction.models, key)) return undefined;
  const policy = settings.softCompaction.models[key]!;
  const fallbackSummarizer = policy.fallbackSummarizer ?? settings.softCompaction.fallbackSummarizer;
  return {
    compress: [...policy.compress],
    summarizer: policy.summarizer ?? settings.softCompaction.summarizer,
    ...(fallbackSummarizer ? { fallbackSummarizer } : {}),
    minCompressiblePercent: policy.minCompressiblePercent ?? settings.softCompaction.minCompressiblePercent,
    minSavingPercent: policy.minSavingPercent ?? settings.softCompaction.minSavingPercent,
    minBlockTokens: policy.minBlockTokens ?? settings.softCompaction.minBlockTokens,
    minFreePercent: policy.minFreePercent ?? settings.softCompaction.minFreePercent,
    maxPasses: policy.maxPasses ?? settings.softCompaction.maxPasses,
    keepRecentTokens: policy.keepRecentTokens ?? settings.softCompaction.keepRecentTokens,
    concurrency: settings.softCompaction.concurrency,
    reasoningSummary: policy.reasoningSummary ?? settings.softCompaction.reasoningSummary,
    background: settings.softCompaction.background,
  };
}

export function adaptiveCompactSettingsPath(): string {
  return join(getAgentDir(), ADAPTIVE_COMPACT_SETTINGS_FILE);
}

function aborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw new DOMException("Settings operation aborted", "AbortError");
}

export async function loadAdaptiveCompactSettings(
  path = adaptiveCompactSettingsPath(),
  signal?: AbortSignal,
): Promise<AdaptiveCompactSettingsState> {
  aborted(signal);
  try {
    const handle = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW);
    let text: string;
    try {
      const stats = await handle.stat();
      aborted(signal);
      if (!stats.isFile()) throw new Error("settings path is not a regular file");
      if (stats.size > MAX_SETTINGS_BYTES) throw new Error("settings file exceeds 64 KiB");
      text = await handle.readFile("utf8");
    } finally {
      await handle.close();
    }
    aborted(signal);
    const document = JSON.parse(text) as unknown;
    const settings = normalizeAdaptiveCompactSettings(document);
    if (!settings || !isRecord(document)) throw new Error("invalid settings shape or bounds");
    return { kind: "loaded", path, settings, document };
  } catch (error) {
    if (signal?.aborted) throw error;
    if (isNodeError(error) && error.code === "ENOENT") {
      return {
        kind: "missing",
        path,
        settings: { ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS },
        document: {},
      };
    }
    return {
      kind: "invalid",
      path,
      settings: { ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS },
      issue:
        isNodeError(error) && error.code === "ELOOP"
          ? "symbolic links are not accepted"
          : error instanceof Error
            ? error.message
            : String(error),
    };
  }
}

async function savePatch(
  path: string,
  patch: Partial<AdaptiveCompactSettings>,
  signal?: AbortSignal,
): Promise<AdaptiveCompactSettingsState> {
  const latest = await loadAdaptiveCompactSettings(path, signal);
  if (latest.kind === "invalid") {
    throw new Error("Cannot overwrite an invalid pi-adaptive-compact.json; repair it and reload first");
  }
  const document = { ...latest.document, ...patch };
  const settings = normalizeAdaptiveCompactSettings(document);
  if (!settings) throw new Error("Refusing to save invalid Codex compaction settings");
  const temporaryPath = join(dirname(path), `.${basename(path)}.${randomUUID()}.tmp`);
  await mkdir(dirname(path), { recursive: true });
  aborted(signal);
  try {
    await writeFile(temporaryPath, `${JSON.stringify(document, null, 2)}\n`, {
      encoding: "utf8",
      flag: "wx",
      mode: 0o600,
    });
    aborted(signal);
    const current = await loadAdaptiveCompactSettings(path, signal);
    if (
      current.kind === "invalid" ||
      current.kind !== latest.kind ||
      JSON.stringify(current.document) !== JSON.stringify(latest.document)
    ) {
      throw new Error("pi-adaptive-compact.json changed while saving; reopen settings and retry");
    }
    await rename(temporaryPath, path);
  } finally {
    await rm(temporaryPath, { force: true }).catch(() => undefined);
  }
  return { kind: "loaded", path, settings, document };
}

export function createAdaptiveCompactSettingsRuntime(path = adaptiveCompactSettingsPath()): AdaptiveCompactSettingsRuntime {
  let state: AdaptiveCompactSettingsState = {
    kind: "missing",
    path,
    settings: { ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS },
    document: {},
  };
  let queue = Promise.resolve();
  const enqueue = <T>(operation: () => Promise<T>): Promise<T> => {
    const result = queue.then(operation, operation);
    queue = result.then(
      () => undefined,
      () => undefined,
    );
    return result;
  };
  return {
    get: () => structuredClone(state),
    reload: (signal) =>
      enqueue(async () => {
        state = await loadAdaptiveCompactSettings(path, signal);
        return structuredClone(state);
      }),
    update: (patch, signal) =>
      enqueue(async () => {
        state = await savePatch(path, patch, signal);
        return structuredClone(state);
      }),
    flush: () => queue,
  };
}

function isNodeError(error: unknown): error is NodeJS.ErrnoException {
  return error instanceof Error && "code" in error;
}
