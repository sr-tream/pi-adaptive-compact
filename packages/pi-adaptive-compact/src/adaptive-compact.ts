import { readFileSync, writeFileSync } from "node:fs";
import { isDeepStrictEqual } from "node:util";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { type Api, getSystemMessageText, type Model } from "@earendil-works/pi-ai";
import {
  type BeforeAgentStartEvent,
  type CompactionResult,
  convertToLlm,
  DEFAULT_COMPACTION_SETTINGS,
  type ExtensionAPI,
  type ExtensionContext,
  type SessionBeforeCompactEvent,
  type SessionBoundaryDraft,
  type SessionEntry,
  shouldCompact,
  type TurnEndEvent,
} from "@earendil-works/pi-coding-agent";
import { AsyncCompaction } from "./async-compaction.js";
import {
  type AsyncDecision,
  type CodexCheckpointDetails,
  checkpointMarker,
  createCheckpointDetails,
  fallbackSummary,
  fingerprintMessage,
  hasActiveCheckpointClaim,
  latestCheckpoint,
  parseCheckpointDetails,
} from "./checkpoint.js";
import {
  checkpointIssuerRequest,
  PLAINTEXT_CHECKPOINT_TYPE,
  plaintextCheckpointMessages,
  savedPlaintextCheckpoint,
} from "./checkpoint-portability.js";
import { projectedKeptMessages, projectSessionCheckpointContext } from "./checkpoint-projection.js";
import { recoverCheckpoint, summarizeCheckpoint, summaryPrefix } from "./checkpoint-recovery.js";
import { mergedRepackMessages, repackRemoteCheckpoint } from "./checkpoint-repack.js";
import { compactionFailureDetail, compactionFailureMessage } from "./compaction-failure.js";
import { captureCompactionBranch, waitForCompaction } from "./compaction-ownership.js";
import {
  type Attempt,
  activeTools,
  type CodexRequestState,
  type ProjectedHead,
  projectedCurrentMessages,
  requestCheckpoint,
  resolveCompactionAuth,
} from "./compaction-request.js";
import { sanitizeResponsesMediaPayload } from "./media-payload.js";
import { resolveCompactionRoute } from "./model-api.js";
import { NativeHandoff, type NativeHandoffOwner, stopNativeCacheWarm } from "./native-handoff.js";
import {
  backgroundNativeSoftCompaction,
  softNativeCompaction,
  softNativeCompactionNow,
  softPassCount,
} from "./native-soft.js";
import { stagedNativeCompaction } from "./native-staged.js";
import { hasCheckpointMarker, rewriteCheckpointMarker } from "./protocol.js";
import { RejectedRoutes, rejectionRouteKey } from "./rejection-state.js";
import { isJsonObject } from "./remote-types.js";
import {
  allowsNativeRecovery,
  type AdaptiveCompactSettings,
  type AdaptiveCompactSettingsRuntime,
  type AdaptiveCompactSettingsState,
  createAdaptiveCompactSettingsRuntime,
  hasSoftCompactionModels,
  resolveSoftCompactionPolicy,
} from "./settings.js";
import { terminalText } from "./terminal.js";

const STATUS_KEY = "adaptive-compact";
const CONTINUATION_TYPE = "adaptive-compact:continue-v1";
const CONTINUATION_MESSAGE =
  "Conversation compaction is complete. Continue unfinished work under the original conversation instructions, " +
  "using tools when needed. If the work is already complete, provide the final result without repeating completed actions.";

interface SoftBackgroundJob {
  controller: AbortController;
  snapshotBranch: SessionEntry[];
  snapshotLength: number;
  modelKey: string;
  settingsKey: string;
  sessionId: string;
  done: boolean;
  idle: boolean;
  drafts?: SessionBoundaryDraft[];
  error?: unknown;
  promise: Promise<SessionBoundaryDraft[] | undefined>;
}

function activeCheckpoint(ctx: ExtensionContext) {
  return latestCheckpoint(ctx.sessionManager.getBranch());
}

function isCheckpointCompatible(
  details: CodexCheckpointDetails,
  model: Model<Api> | undefined,
  settings: AdaptiveCompactSettings,
): boolean {
  const route = resolveCompactionRoute(model, settings);
  return (
    route.kind === "remote" &&
    model !== undefined &&
    model.provider === details.provider &&
    route.api === details.api &&
    route.profile === details.profile
  );
}

function keptMessages(event: SessionBeforeCompactEvent): AgentMessage[] {
  const leafId = event.branchEntries.at(-1)?.id ?? null;
  return projectedKeptMessages(event.branchEntries, leafId, event.preparation.firstKeptEntryId);
}

function notifyFailure(
  ctx: ExtensionContext,
  error: unknown,
  settings: AdaptiveCompactSettings,
  requestValues: readonly string[],
  checkpointPresent = false,
  routePaused = true,
): void {
  if (!ctx.hasUI || !settings.notifyOnFallback) return;
  const diagnosis = compactionFailureMessage(error, requestValues);
  const message = routePaused
    ? diagnosis
    : diagnosis.replace(
        "This route is paused for this session; /reload retries it. ",
        "This failure did not pause the route. ",
      );
  ctx.ui.notify(
    checkpointPresent
      ? message.replace(
          "Responses compaction failed; using Pi compaction. ",
          "Responses compaction failed; applying checkpoint recovery (summary or safe cancellation). ",
        )
      : message,
    "warning",
  );
}

function sessionStillOwned(ctx: ExtensionContext, sessionId: string, signal: AbortSignal): boolean {
  return !signal.aborted && ctx.sessionManager.getSessionId() === sessionId;
}

function observedPromptLayout(payload: unknown, text: string, model: Model<Api> | undefined): ProjectedHead["layout"] {
  if (!isJsonObject(payload) || !Array.isArray(payload.input)) return;
  const input: unknown[] = payload.input;
  const index = input.findIndex((item) => isJsonObject(item) && item.type !== "additional_tools");
  const first = input[index];
  if (!isJsonObject(first) || first.role !== "developer" || first.content !== text) return;
  const compat = model?.compat;
  if (compat && "supportsMidConvoSystemMessages" in compat && compat.supportsMidConvoSystemMessages) {
    const inline = input.some(
      (item, i) => i > index && isJsonObject(item) && item.type !== "additional_tools" && item.role === "developer",
    );
    if (inline) return "inline";
  }
  return "head-only";
}

async function compactRemotely(
  pi: ExtensionAPI,
  event: SessionBeforeCompactEvent,
  ctx: ExtensionContext,
  settings: AdaptiveCompactSettings,
  ownerSignal: AbortSignal,
  rejected: RejectedRoutes,
  isCurrent: () => boolean,
  ownsStatus: () => boolean,
  state: CodexRequestState,
  background?: AsyncCompaction,
  fetch?: typeof globalThis.fetch,
) {
  const model = ctx.model;
  const route = resolveCompactionRoute(model, settings);
  const ownership = AbortSignal.any([event.signal, ownerSignal]);
  const deadline = new AbortController();
  const signal = AbortSignal.any([ownership, deadline.signal]);
  let timer: ReturnType<typeof setTimeout> | undefined;
  if (signal.aborted || route.kind === "native" || !model) {
    background?.cancel();
    return { cancel: true };
  }
  const attempt: Attempt = {};
  const sessionId = ctx.sessionManager.getSessionId();
  const checkpoint = latestCheckpoint(event.branchEntries);
  const checkpointPresent = hasActiveCheckpointClaim(event.branchEntries);
  const branchIsCurrent = captureCompactionBranch(event.branchEntries);
  const systemPrompt = ctx.getSystemPrompt?.();
  const tools = JSON.stringify([pi.getActiveTools(), activeTools(pi)]);
  const stillOwned = () =>
    sessionStillOwned(ctx, sessionId, ownership) &&
    isCurrent() &&
    ctx.getSystemPrompt?.() === systemPrompt &&
    JSON.stringify([pi.getActiveTools(), activeTools(pi)]) === tools &&
    branchIsCurrent(ctx.sessionManager.getBranch());
  const stillCurrent = () => !deadline.signal.aborted && stillOwned();
  const cancelOnTimeout = () => {
    if (ctx.hasUI && settings.notifyOnFallback)
      ctx.ui.notify("Responses compaction timed out; compaction cancelled and history preserved.", "warning");
    return { cancel: true };
  };
  let requestValues: string[] = [];
  ctx.ui.setStatus(
    STATUS_KEY,
    route.protocol === "context-management"
      ? "Responses Context Management…"
      : route.protocol === "remote-v2"
        ? "Responses Remote V2…"
        : "Responses Compact API…",
  );
  try {
    if (checkpointPresent && !checkpoint)
      throw new Error("The active opaque checkpoint is invalid or unsupported; history preserved");
    let asyncDecision: AsyncDecision | undefined;
    if (
      settings.asyncCompaction &&
      route.protocol === "remote-v2" &&
      event.reason === "threshold" &&
      !event.willRetry &&
      event.preparation.settings.enabled &&
      event.customInstructions === undefined
    ) {
      const result = await background?.take(event, ctx, signal).catch(() => "foreground_failed" as const);
      if (!stillCurrent()) return { cancel: true };
      if (result && typeof result !== "string") return { compaction: result };
      asyncDecision = result ?? "foreground_no_job";
    } else {
      background?.cancel();
    }
    timer = setTimeout(() => deadline.abort(new Error("Responses compaction timed out")), settings.requestTimeoutMs);
    const auth = await waitForCompaction(resolveCompactionAuth(ctx, model), signal);
    if (!stillCurrent()) return { cancel: true };
    requestValues = [auth.apiKey, ...Object.values(auth.headers ?? {}), ...Object.values(auth.env ?? {})].filter(
      (value): value is string => typeof value === "string" && value.length > 0,
    );
    const provider = ctx.modelRegistry.getProvider(model.provider);
    if (!provider) throw new Error("The active Responses provider is unavailable");
    const current = projectedCurrentMessages(event.branchEntries, route);
    if (checkpoint && current.prior && checkpoint.details.provider !== model.provider) {
      if (settings.checkpointRecovery === "cancel") return { cancel: true };
      ctx.ui.setStatus(STATUS_KEY, "Transferring checkpoint through its issuing provider…");
      const messages = summaryPrefix(current.messages, keptMessages(event), fingerprintMessage);
      const request = await checkpointIssuerRequest(ctx, checkpoint, messages, settings, signal, stillCurrent, fetch);
      if (!stillCurrent()) return { cancel: true };
      const compaction = await recoverCheckpoint(request, event).catch(() => {
        throw new Error("Checkpoint transfer through its issuing provider failed; history preserved");
      });
      if (!stillCurrent()) return { cancel: true };
      return { compaction };
    }
    const { replacementHistory, usage, transport } = await requestCheckpoint({
      pi,
      entries: event.branchEntries,
      sessionId,
      provider,
      auth,
      model,
      route,
      current,
      systemPrompt,
      thinkingLevel: ctx.thinkingLevel,
      state,
      settings,
      rejected,
      signal,
      stillCurrent,
      attempt,
      fetch,
    });
    if (!stillCurrent()) return { cancel: true };
    if (asyncDecision === "foreground_image" && transport !== "websocket") asyncDecision = "foreground_no_job";
    const details = createCheckpointDetails({
      provider: model.provider,
      api: route.api,
      profile: route.profile,
      modelId: model.id,
      protocol: route.protocol,
      replacementHistory,
      keptMessages: keptMessages(event),
      asyncDecision,
    });
    return {
      compaction: {
        summary: fallbackSummary(details.checkpointId),
        firstKeptEntryId: event.preparation.firstKeptEntryId,
        tokensBefore: event.preparation.tokensBefore,
        usage,
        details,
      },
    };
  } catch (error) {
    clearTimeout(timer);
    if (!stillOwned()) return { cancel: true };
    const canRecover = checkpoint?.details.provider === model.provider && settings.checkpointRecovery === "summarize";
    if (deadline.signal.aborted && (!attempt.sent || !canRecover)) return cancelOnTimeout();

    if (!attempt.paused || attempt.sent)
      notifyFailure(
        ctx,
        attempt.rejection ?? error,
        settings,
        requestValues,
        checkpointPresent,
        rejected.has(attempt.endpointKey ?? rejectionRouteKey(model, route)),
      );
    if (!checkpointPresent) return undefined;
    if (!canRecover) return { cancel: true };
    const recoveryAuth = new AbortController();
    let nativeFallbackAllowed = false;
    try {
      const current = projectedCurrentMessages(event.branchEntries, route);
      if (!current.prior) throw new Error("Checkpoint recovery lost its checkpoint");
      const messages = summaryPrefix(current.messages, keptMessages(event), fingerprintMessage);
      nativeFallbackAllowed = true;
      const started = performance.now();
      timer = setTimeout(() => recoveryAuth.abort(), settings.requestTimeoutMs);
      const auth = await waitForCompaction(
        resolveCompactionAuth(ctx, model),
        AbortSignal.any([ownership, recoveryAuth.signal]),
      );
      clearTimeout(timer);
      if (!stillOwned()) return { cancel: true };
      requestValues = [
        ...requestValues,
        auth.apiKey,
        ...Object.values(auth.headers ?? {}),
        ...Object.values(auth.env ?? {}),
      ].filter((value): value is string => typeof value === "string" && value.length > 0);
      const provider = ctx.modelRegistry.getProvider(model.provider);
      if (!provider) throw new Error("The active Responses provider is unavailable");
      const context = { systemPrompt: ctx.getSystemPrompt(), messages: convertToLlm(messages), tools: [] };
      ctx.ui.setStatus(STATUS_KEY, "Checkpoint recovery summary…");
      const remaining = settings.requestTimeoutMs - Math.floor(performance.now() - started);
      if (remaining <= 0) return cancelOnTimeout();
      const compaction = await recoverCheckpoint(
        {
          provider,
          model,
          context,
          profile: route.profile,
          protocol: route.protocol,
          thinkingLevel: ctx.thinkingLevel,
          apiKey: auth.apiKey,
          headers: auth.headers,
          env: auth.env,
          signal: ownership,
          priorCheckpoint: {
            marker: checkpointMarker(current.prior.checkpointId),
            replacementHistory: current.prior.replacementHistory,
          },
          requestTimeoutMs: remaining,
          maxRetries: settings.maxRetries,
          fetch: async (input, init) => {
            if (!stillOwned()) throw new Error("Checkpoint recovery ownership changed before dispatch");
            const endpoint = new URL(input instanceof Request ? input.url : String(input));
            if (route.protocol === "responses-compact") endpoint.pathname += "/compact";
            if (attempt.endpointKey && rejectionRouteKey(model, route, endpoint.toString()) !== attempt.endpointKey) {
              nativeFallbackAllowed = false;
              return Response.json(
                { error: { message: "Checkpoint recovery backend changed before dispatch" } },
                { status: 400, headers: { "x-should-retry": "false" } },
              );
            }
            return (fetch ?? globalThis.fetch)(input, init);
          },
        },
        event,
      );
      if (!stillOwned()) return { cancel: true };
      return { compaction };
    } catch (recoveryError) {
      if (!stillOwned()) return { cancel: true };
      if (recoveryAuth.signal.aborted) return cancelOnTimeout();
      if (ctx.hasUI && settings.notifyOnFallback) {
        const outcome = nativeFallbackAllowed
          ? "using Pi native compaction. Older context stored only in the opaque checkpoint may be lost."
          : "compaction cancelled and history preserved.";
        ctx.ui.notify(
          `Checkpoint recovery could not complete; ${outcome} ${compactionFailureDetail(recoveryError, requestValues)}`,
          "warning",
        );
      }
      return nativeFallbackAllowed ? undefined : { cancel: true };
    }
  } finally {
    clearTimeout(timer);
    if (!ownerSignal.aborted && ctx.sessionManager.getSessionId() === sessionId && ownsStatus())
      ctx.ui.setStatus(STATUS_KEY, undefined);
  }
}

export function createAdaptiveCompactExtension(
  options: { fetch?: typeof globalThis.fetch; settingsRuntime?: AdaptiveCompactSettingsRuntime } = {},
): (pi: ExtensionAPI) => void {
  return (pi) => {
    const providerWarnings = new Set<string>();
    const settingsRuntime = options.settingsRuntime ?? createAdaptiveCompactSettingsRuntime();
    type ContinuationRun = {
      used: boolean;
      pending?: {
        checkpointId: string;
        routeKey: string;
        settingsKey: string;
        entryId?: string;
      };
    };
    type Owner = CodexRequestState &
      NativeHandoffOwner & {
        rejected: RejectedRoutes;
        sessionId: string;
        pendingPrompt?: WeakRef<BeforeAgentStartEvent["systemPromptOptions"]>;
        operation?: AbortController;
        background?: AsyncCompaction;
        native?: NativeHandoff;
        turnModel?: Model<Api>;
        run?: ContinuationRun;
        softBackground?: SoftBackgroundJob;
        softBackgroundFailed?: boolean;
        idleSoftTimer?: ReturnType<typeof setTimeout>;
        runHadUserInput?: boolean;
      };
    const nativeCompactionSettings = (model: Model<Api>) => {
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
    };
    const softBackgroundSnapshotValid = (
      job: SoftBackgroundJob,
      owner: Owner,
      ctx: ExtensionContext,
      settings: Readonly<AdaptiveCompactSettings>,
    ): boolean => {
      if (owner.controller.signal.aborted) return false;
      if (owners.get(ctx.sessionManager) !== owner) return false;
      if (ctx.sessionManager.getSessionId() !== owner.sessionId || owner.sessionId !== job.sessionId) return false;
      const model = ctx.model;
      if (!model || `${model.provider}/${model.id}/${model.api}` !== job.modelKey) return false;
      if (JSON.stringify(settings) !== job.settingsKey) return false;
      const branch = ctx.sessionManager.getBranch();
      if (branch.length < job.snapshotLength) return false;
      for (let index = 0; index < job.snapshotLength; index++) {
        if (branch[index]?.id !== job.snapshotBranch[index]?.id) return false;
      }
      for (let index = job.snapshotLength; index < branch.length; index++) {
        const entry = branch[index]!;
        if (
          entry.type === "compaction" ||
          entry.type === "context_edit" ||
          entry.type === "branch_summary" ||
          entry.type === "model_change"
        ) {
          return false;
        }
      }
      return !hasActiveCheckpointClaim(branch);
    };
    const clearIdleSoftTimer = (owner: Owner) => {
      if (owner.idleSoftTimer === undefined) return;
      clearTimeout(owner.idleSoftTimer);
      owner.idleSoftTimer = undefined;
    };
    const cancelSoftBackground = (owner: Owner, ctx?: ExtensionContext) => {
      clearIdleSoftTimer(owner);
      const job = owner.softBackground;
      owner.softBackground = undefined;
      if (job && !job.done) job.controller.abort();
      if (
        ctx &&
        owners.get(ctx.sessionManager) === owner &&
        !owner.operation &&
        !owner.controller.signal.aborted
      ) {
        ctx.ui.setStatus(STATUS_KEY, undefined);
      }
    };
    const formatSoftStatus = (step: number, total: number | undefined, background: boolean) => {
      const prefix = background ? "Soft compaction (background)" : "Soft compaction";
      if (step === 0) return `${prefix}…`;
      return total !== undefined && total > 0 ? `${prefix} ${step}/${total}…` : `${prefix} ${step}…`;
    };

    const handoff = (owner: Owner) => {
      owner.native ??= new NativeHandoff(pi, settingsRuntime, owner, options.fetch);
      return owner.native;
    };
    const cancelHandoff = (owner: Owner) => {
      owner.native?.cancel();
      owner.native = undefined;
    };
    const clearRun = (owner: Owner) => {
      cancelHandoff(owner);
      owner.nativeLossOffered = false;
      owner.turnModel = undefined;
      owner.run = undefined;
      owner.pendingPrompt = undefined;
      owner.forcePrompt = undefined;
      owner.projectedHead = undefined;
    };
    const owners = new WeakMap<object, Owner>();
    const ownerFor = (ctx: ExtensionContext): Owner => {
      let owner = owners.get(ctx.sessionManager);
      const sessionId = ctx.sessionManager.getSessionId();
      if (owner?.controller.signal.aborted) return owner;
      if (!owner || owner.sessionId !== sessionId) {
        owner?.controller.abort();
        if (owner) ctx.ui.setStatus(STATUS_KEY, undefined);
        owner = { controller: new AbortController(), rejected: new RejectedRoutes(), sessionId };
        owners.set(ctx.sessionManager, owner);
      }
      return owner;
    };

    const cancelOperation = (ctx: ExtensionContext) => {
      const owner = owners.get(ctx.sessionManager);
      if (owner) cancelHandoff(owner);
      const operation = owner?.operation;
      if (!owner || !operation) return;
      operation.abort();
      if (owners.get(ctx.sessionManager) === owner && owner.operation === operation) {
        owner.operation = undefined;
        ctx.ui.setStatus(STATUS_KEY, undefined);
      }
    };

    const onTurnEnd = (event: TurnEndEvent, ctx: ExtensionContext) => {
      if (!settingsRuntime.get().settings.asyncCompaction) return;
      const owner = ownerFor(ctx);
      if (owner.operation || owner.controller.signal.aborted) return;
      owner.background ??= new AsyncCompaction(pi, settingsRuntime, owner, options.fetch);
      try {
        owner.background.start(event, ctx);
      } catch {
        owner.background.cancel();
      }
    };
    const startSoftBackground = (
      owner: Owner,
      ctx: ExtensionContext,
      settings: Readonly<AdaptiveCompactSettings>,
      model: Model<Api>,
      policy: NonNullable<ReturnType<typeof resolveSoftCompactionPolicy>>,
      projectedTokens: number,
      thresholdTokens: number,
      goalTokens: number,
      idle: boolean,
    ) => {
      if (!policy.background.enabled || owner.softBackground || owner.softBackgroundFailed) return;
      if (softPassCount(ctx.sessionManager.getBranch(), "background") >= policy.background.maxPasses) return;
      clearIdleSoftTimer(owner);
      const branch = ctx.sessionManager.getBranch();
      const snapshotBranch = branch.slice();
      const contextEntries = ctx.sessionManager.buildSessionProjection().entries;
      const snapshotLength = snapshotBranch.length;
      const modelKey = `${model.provider}/${model.id}/${model.api}`;
      const settingsKey = JSON.stringify(settings);
      const controller = new AbortController();
      const signal = AbortSignal.any([owner.controller.signal, controller.signal]);
      let job: SoftBackgroundJob;
      const isCurrent = () => {
        if (owner.softBackground !== job) return false;
        if (!softBackgroundSnapshotValid(job, owner, ctx, settings)) return false;
        return true;
      };
      const onProgress = (step: number, total?: number) => {
        if (
          owner.softBackground === job &&
          !controller.signal.aborted &&
          !owner.operation &&
          !owner.controller.signal.aborted &&
          owners.get(ctx.sessionManager) === owner
        ) {
          ctx.ui.setStatus(STATUS_KEY, formatSoftStatus(step, total, true));
        }
      };
      job = {
        controller,
        snapshotBranch,
        snapshotLength,
        modelKey,
        settingsKey,
        sessionId: owner.sessionId,
        done: false,
        idle,
        promise: Promise.resolve(undefined),
      };
      owner.softBackground = job;
      job.promise = backgroundNativeSoftCompaction(
        pi,
        ctx,
        settings,
        contextEntries,
        projectedTokens,
        thresholdTokens,
        goalTokens,
        snapshotBranch,
        signal,
        isCurrent,
        onProgress,
      ).then(
        (drafts) => {
          job.done = true;
          job.drafts = drafts;
          if (owner.softBackground === job) {
            if (
              !owner.operation &&
              owners.get(ctx.sessionManager) === owner &&
              !owner.controller.signal.aborted
            ) {
              ctx.ui.setStatus(STATUS_KEY, undefined);
            }
          }
          return drafts;
        },
        (error) => {
          job.done = true;
          job.error = error;
          if (owner.softBackground === job) {
            owner.softBackground = undefined;
            owner.softBackgroundFailed = true;
            if (owners.get(ctx.sessionManager) === owner && !owner.operation && !owner.controller.signal.aborted) {
              ctx.ui.setStatus(STATUS_KEY, undefined);
            }
          }
          return undefined;
        },
      );
    };

    const idleSoftDelayMs = (
      ctx: ExtensionContext,
      settings: Readonly<AdaptiveCompactSettings>,
    ): number | undefined => {
      const minutes = settings.softCompaction.background.idleTriggerMinutes;
      if (!(minutes > 0)) return undefined;
      const promptCache = ctx.model?.promptCache;
      const ttlSeconds =
        process.env.PI_CACHE_RETENTION === "long"
          ? (promptCache?.long ?? promptCache?.short)
          : (promptCache?.short ?? promptCache?.long);
      if (typeof ttlSeconds === "number" && Number.isFinite(ttlSeconds) && ttlSeconds > 0) {
        return Math.max(1000, Math.floor(ttlSeconds * 1000 * 0.9));
      }
      return minutes * 60_000;
    };

    const runIdleSoftBackground = (owner: Owner, ctx: ExtensionContext) => {
      if (
        owners.get(ctx.sessionManager) !== owner ||
        owner.controller.signal.aborted ||
        ctx.signal?.aborted ||
        owner.operation ||
        owner.softBackground ||
        owner.softBackgroundFailed
      ) {
        return;
      }
      const state = settingsRuntime.get();
      const settings = state.settings;
      if (!settings.enabled) return;
      const model = ctx.model;
      if (!model) return;
      if (resolveCompactionRoute(model, settings).kind !== "native") return;
      if (hasActiveCheckpointClaim(ctx.sessionManager.getBranch())) return;
      const policy = resolveSoftCompactionPolicy(settings, model);
      if (!policy || !policy.background.enabled || policy.background.idleTriggerMinutes <= 0) return;
      const usage = ctx.getContextUsage();
      const contextTokens =
        usage && usage.tokens !== null && Number.isFinite(usage.tokens) ? usage.tokens : undefined;
      const contextWindow =
        usage && Number.isSafeInteger(usage.contextWindow) && usage.contextWindow > 0
          ? usage.contextWindow
          : undefined;
      if (contextTokens === undefined || contextWindow === undefined) return;
      const compactionSettings = nativeCompactionSettings(model);
      if (
        !compactionSettings.enabled ||
        !Number.isSafeInteger(compactionSettings.reserveTokens) ||
        compactionSettings.reserveTokens < 0
      ) {
        return;
      }
      const thresholdTokens = contextWindow - compactionSettings.reserveTokens;
      if (thresholdTokens <= 0) return;
      const goalTokens = Math.min(
        thresholdTokens,
        Math.floor((contextWindow * (100 - policy.minFreePercent)) / 100),
      );
      startSoftBackground(owner, ctx, settings, model, policy, contextTokens, thresholdTokens, goalTokens, true);
    };

    const scheduleIdleSoftBackground = (owner: Owner, ctx: ExtensionContext) => {
      clearIdleSoftTimer(owner);
      const settings = settingsRuntime.get().settings;
      if (
        !settings.enabled ||
        !settings.softCompaction.background.enabled ||
        settings.softCompaction.background.idleTriggerMinutes <= 0
      ) {
        return;
      }
      const model = ctx.model;
      if (!model || !resolveSoftCompactionPolicy(settings, model)) return;
      const delay = idleSoftDelayMs(ctx, settings);
      if (delay === undefined) return;
      const timer = setTimeout(() => {
        if (owner.idleSoftTimer !== timer) return;
        owner.idleSoftTimer = undefined;
        runIdleSoftBackground(owner, ctx);
      }, delay);
      timer.unref?.();
      owner.idleSoftTimer = timer;
    };

    const onSoftTurnEnd = async (event: TurnEndEvent, ctx: ExtensionContext) => {
      const state = settingsRuntime.get();
      const settings = state.settings;
      if (!settings.enabled || event.outcome !== "completed") return;
      const owner = ownerFor(ctx);
      if (owner.operation || owner.controller.signal.aborted) return;
      const model = ctx.model;
      if (!model) return;
      const route = resolveCompactionRoute(model, settings);
      if (route.kind !== "native") return;
      if (hasActiveCheckpointClaim(ctx.sessionManager.getBranch())) {
        cancelSoftBackground(owner, ctx);
        return;
      }
      if (ctx.signal?.aborted) return;
      const policy = resolveSoftCompactionPolicy(settings, model);
      if (!policy) {
        cancelSoftBackground(owner, ctx);
        return;
      }
      const usage = ctx.getContextUsage();
      const contextTokens =
        usage && usage.tokens !== null && Number.isFinite(usage.tokens) ? usage.tokens : undefined;
      const contextWindow =
        usage && Number.isSafeInteger(usage.contextWindow) && usage.contextWindow > 0
          ? usage.contextWindow
          : undefined;
      const compactionSettings = nativeCompactionSettings(model);
      const compactionReady =
        contextTokens !== undefined &&
        contextWindow !== undefined &&
        compactionSettings.enabled &&
        Number.isSafeInteger(compactionSettings.reserveTokens) &&
        compactionSettings.reserveTokens >= 0;
      const thresholdTokens =
        compactionReady && contextWindow !== undefined
          ? contextWindow - compactionSettings.reserveTokens
          : 0;
      const goalTokens =
        compactionReady && contextWindow !== undefined
          ? Math.min(
              thresholdTokens,
              Math.floor((contextWindow * (100 - policy.minFreePercent)) / 100),
            )
          : 0;
      const eventSoftEligible =
        !event.entries.some((entry) => entry.type === "compaction") &&
        event.message.role === "assistant" &&
        (event.message.stopReason === "stop" || event.message.stopReason === "toolUse");
      const thresholdReached =
        compactionReady &&
        contextTokens !== undefined &&
        contextWindow !== undefined &&
        eventSoftEligible &&
        shouldCompact(contextTokens, contextWindow, {
          enabled: true,
          reserveTokens: compactionSettings.reserveTokens,
          keepRecentTokens: compactionSettings.keepRecentTokens,
        });

      if (!thresholdReached) {
        if (
          contextTokens !== undefined &&
          contextWindow !== undefined &&
          contextTokens * 100 < contextWindow * policy.background.startPercent
        ) {
          owner.softBackgroundFailed = false;
        }
        if (!policy.background.enabled) {
          cancelSoftBackground(owner, ctx);
          return;
        }
        const background = owner.softBackground;
        if (background) {
          if (!background.done) return;
          const drafts = background.drafts;
          const valid =
            !!drafts?.length && softBackgroundSnapshotValid(background, owner, ctx, settings);
          owner.softBackground = undefined;
          if (!valid || event.entries.length > 0) return;
          return { entries: [...event.entries, ...drafts] };
        }
        if (
          compactionReady &&
          contextTokens !== undefined &&
          contextWindow !== undefined &&
          eventSoftEligible &&
          !owner.softBackgroundFailed &&
          event.entries.length === 0 &&
          contextTokens * 100 >= contextWindow * policy.background.startPercent
        ) {
          startSoftBackground(
            owner,
            ctx,
            settings,
            model,
            policy,
            contextTokens,
            thresholdTokens,
            goalTokens,
            false,
          );
        }
        return;
      }

      const operation = new AbortController();
      owner.operation = operation;
      const ownership = AbortSignal.any([
        owner.controller.signal,
        operation.signal,
        ...(ctx.signal ? [ctx.signal] : []),
      ]);
      const sessionId = ctx.sessionManager.getSessionId();
      const branchIsCurrent = captureCompactionBranch(ctx.sessionManager.getBranch());
      const systemPrompt = ctx.getSystemPrompt?.();
      const tools = JSON.stringify([pi.getActiveTools(), activeTools(pi)]);
      const settingsSnapshot = JSON.stringify(settings);
      const stillOwned = () =>
        owners.get(ctx.sessionManager) === owner &&
        owner.operation === operation &&
        !ownership.aborted &&
        sessionStillOwned(ctx, sessionId, ownership) &&
        ctx.model === model &&
        ctx.getSystemPrompt?.() === systemPrompt &&
        JSON.stringify([pi.getActiveTools(), activeTools(pi)]) === tools &&
        JSON.stringify(settingsRuntime.get().settings) === settingsSnapshot &&
        branchIsCurrent(ctx.sessionManager.getBranch());
      const ownsStatus = () => owners.get(ctx.sessionManager) === owner && owner.operation === operation;
      let pendingBackground: SoftBackgroundJob | undefined;
      try {
        let pendingDrafts: SessionBoundaryDraft[] = [];
        const background = owner.softBackground;
        if (background) {
          pendingBackground = background;
          try {
            const result = await waitForCompaction(background.promise, ownership);
            if (
              result?.length &&
              softBackgroundSnapshotValid(background, owner, ctx, settings)
            ) {
              pendingDrafts = result;
            }
          } catch (error) {
            if (ownership.aborted) throw error;
          }
          if (owner.softBackground === background) owner.softBackground = undefined;
        }
        const entries = await waitForCompaction(
          softNativeCompaction(
            pi,
            event,
            ctx,
            settings,
            ownership,
            stillOwned,
            (step, total) => {
              if (ownsStatus() && !ownership.aborted) {
                ctx.ui.setStatus(STATUS_KEY, formatSoftStatus(step, total, false));
              }
            },
            pendingDrafts,
          ),
          ownership,
        );
        if (!stillOwned() || !entries?.length) return;
        return { entries: [...event.entries, ...entries] };
      } catch (error) {
        if (!stillOwned() || ownership.aborted) return;
        if (ctx.hasUI && settings.notifyOnFallback) {
          ctx.ui.notify(
            `Soft compaction failed; using Pi compaction. ${terminalText(error instanceof Error ? error.message : String(error))}`,
            "warning",
          );
        }
        return;
      } finally {
        if (pendingBackground) {
          if (!pendingBackground.done) pendingBackground.controller.abort();
          if (owner.softBackground === pendingBackground) owner.softBackground = undefined;
        }
        const ownsOperation = owner.operation === operation;
        if (ownsOperation) owner.operation = undefined;
        if (ownsOperation && owners.get(ctx.sessionManager) === owner && !owner.controller.signal.aborted) {
          ctx.ui.setStatus(STATUS_KEY, undefined);
        }
        operation.abort();
      }
    };
    const applySoftDrafts = (ctx: ExtensionContext, drafts: readonly SessionBoundaryDraft[]) => {
      const manager = ctx.sessionManager as unknown as {
        appendContextEdit?: (targetId: string, replacement: unknown) => string;
        appendCustomEntry?: (customType: string, data?: unknown) => string;
      };
      if (typeof manager.appendContextEdit !== "function" || typeof manager.appendCustomEntry !== "function") {
        throw new Error("The active session manager cannot apply context edits.");
      }
      for (const draft of drafts) {
        if (draft.type === "context_edit") {
          manager.appendContextEdit(draft.targetId, draft.replacement);
        } else if (draft.type === "custom") {
          manager.appendCustomEntry(draft.customType, draft.data);
        } else {
          throw new Error("Unexpected draft type from soft compaction.");
        }
      }
    };
    const runSoftCompactionNow = async (ctx: ExtensionContext): Promise<boolean> => {
      const owner = ownerFor(ctx);
      cancelSoftBackground(owner, ctx);
      owner.softBackgroundFailed = false;
      const settings = settingsRuntime.get().settings;
      const model = ctx.model;
      if (!settings.enabled) throw new Error("Soft compaction is disabled in pi-adaptive-compact settings.");
      if (!model) throw new Error("Soft compaction requires an active model.");
      if (resolveCompactionRoute(model, settings).kind !== "native") {
        throw new Error("Soft compaction is only available on Pi-native routes; use Full compaction.");
      }
      if (hasActiveCheckpointClaim(ctx.sessionManager.getBranch())) {
        throw new Error("Soft compaction is unavailable with an active checkpoint; use Full compaction.");
      }
      owner.background?.cancel();
      cancelHandoff(owner);
      if (owner.operation) cancelOperation(ctx);
      const operation = new AbortController();
      owner.operation = operation;
      const ownership = AbortSignal.any([
        owner.controller.signal,
        operation.signal,
        ...(ctx.signal ? [ctx.signal] : []),
      ]);
      const sessionId = ctx.sessionManager.getSessionId();
      const branchIsCurrent = captureCompactionBranch(ctx.sessionManager.getBranch());
      const systemPrompt = ctx.getSystemPrompt?.();
      const tools = JSON.stringify([pi.getActiveTools(), activeTools(pi)]);
      const settingsSnapshot = JSON.stringify(settings);
      const modelAtStart = model;
      const stillOwned = () =>
        owners.get(ctx.sessionManager) === owner &&
        owner.operation === operation &&
        !ownership.aborted &&
        sessionStillOwned(ctx, sessionId, ownership) &&
        ctx.model === modelAtStart &&
        ctx.getSystemPrompt?.() === systemPrompt &&
        JSON.stringify([pi.getActiveTools(), activeTools(pi)]) === tools &&
        JSON.stringify(settingsRuntime.get().settings) === settingsSnapshot &&
        branchIsCurrent(ctx.sessionManager.getBranch());
      const ownsStatus = () => owners.get(ctx.sessionManager) === owner && owner.operation === operation;
      if (ownsStatus() && !ownership.aborted) ctx.ui.setStatus(STATUS_KEY, "Soft compaction…");
      try {
        const drafts = await waitForCompaction(
          softNativeCompactionNow(pi, ctx, settings, ownership, stillOwned, (step, total) => {
            if (ownsStatus() && !ownership.aborted) {
              ctx.ui.setStatus(
                STATUS_KEY,
                step === 0
                  ? "Soft compaction…"
                  : total !== undefined && total > 0
                    ? `Soft compaction ${step}/${total}…`
                    : `Soft compaction ${step}…`,
              );
            }
          }),
          ownership,
        );
        if (!stillOwned() || !drafts?.length) return false;
        applySoftDrafts(ctx, drafts);
        return true;
      } finally {
        const ownsOperation = owner.operation === operation;
        if (ownsOperation) owner.operation = undefined;
        if (ownsOperation && owners.get(ctx.sessionManager) === owner && !owner.controller.signal.aborted) {
          ctx.ui.setStatus(STATUS_KEY, undefined);
        }
        operation.abort();
      }
    };

    let unsubscribeTurnEnd: (() => void) | undefined;
    let unsubscribeSoftTurnEnd: (() => void) | undefined;
    const syncTurnEnd = () => {
      const settings = settingsRuntime.get().settings;
      const { enabled, asyncCompaction } = settings;
      if (enabled && asyncCompaction) {
        unsubscribeTurnEnd ??= pi.on("turn_end", onTurnEnd);
      } else {
        unsubscribeTurnEnd?.();
        unsubscribeTurnEnd = undefined;
      }
      if (enabled && hasSoftCompactionModels(settings)) {
        unsubscribeSoftTurnEnd ??= pi.on("turn_end", onSoftTurnEnd);
      } else {
        unsubscribeSoftTurnEnd?.();
        unsubscribeSoftTurnEnd = undefined;
      }
    };
    syncTurnEnd();

    pi.registerCommand("adaptive-compact", {
      description: "Configure adaptive compaction or choose soft/full compaction",
      handler: async (args, ctx) => {
        if (args.trim()) throw new Error("Usage: /adaptive-compact");
        const owner = ownerFor(ctx);
        clearIdleSoftTimer(owner);
        const controller = owner.controller;
        const { showAdaptiveCompactMenu } = await import("./settings-menu.js");
        if (owners.get(ctx.sessionManager) !== owner || controller.signal.aborted) return;
        await showAdaptiveCompactMenu(settingsRuntime, ctx, {
          signal: controller.signal,
          onSettingsChanged: () => {
            cancelHandoff(owner);
            owner.background?.cancel();
            cancelSoftBackground(owner, ctx);
            owner.softBackgroundFailed = false;
            if (!owner.controller.signal.aborted) {
              syncTurnEnd();
              scheduleIdleSoftBackground(owner, ctx);
            }
          },
          isCurrent: () =>
            owners.get(ctx.sessionManager) === owner &&
            !controller.signal.aborted &&
            ctx.sessionManager.getSessionId() === owner.sessionId,
          isPaused: () => {
            const route = resolveCompactionRoute(ctx.model, settingsRuntime.get().settings);
            return (
              !!ctx.model && route.kind === "remote" && owner.rejected.isPaused(rejectionRouteKey(ctx.model, route))
            );
          },
          hasCheckpoint: () => hasActiveCheckpointClaim(ctx.sessionManager.getBranch()),
          canReplayCheckpoint: () => {
            const checkpoint = activeCheckpoint(ctx);
            return (
              !!checkpoint && isCheckpointCompatible(checkpoint.details, ctx.model, settingsRuntime.get().settings)
            );
          },
          softCompactionStatus: () => {
            const settings = settingsRuntime.get().settings;
            const model = ctx.model;
            if (!settings.enabled) return { available: false, reason: "extension disabled" };
            if (!model) return { available: false, reason: "no active model" };
            if (resolveCompactionRoute(model, settings).kind !== "native") {
              return { available: false, reason: "only available on Pi-native routes" };
            }
            if (hasActiveCheckpointClaim(ctx.sessionManager.getBranch())) {
              return { available: false, reason: "active checkpoint; use Full compaction" };
            }
            const policy = resolveSoftCompactionPolicy(settings, model);
            if (!policy) return { available: false, reason: `no policy for ${model.provider}/${model.id}` };
            if (softPassCount(ctx.sessionManager.getBranch(), "foreground") >= policy.maxPasses) {
              return { available: false, reason: "soft pass limit reached; use Full compaction" };
            }
            return { available: true };
          },
          onSoftCompact: () => runSoftCompactionNow(ctx),
        });
        if (
          owners.get(ctx.sessionManager) === owner &&
          !controller.signal.aborted &&
          !ctx.signal?.aborted
        ) {
          scheduleIdleSoftBackground(owner, ctx);
        }
      },
    });

    pi.on("session_start", async (_event, ctx) => {
      owners.get(ctx.sessionManager)?.controller.abort();
      const owner: Owner = {
        controller: new AbortController(),
        rejected: new RejectedRoutes(),
        sessionId: ctx.sessionManager.getSessionId(),
      };
      owners.set(ctx.sessionManager, owner);
      ctx.ui.setStatus(STATUS_KEY, undefined);
      const sessionId = ctx.sessionManager.getSessionId();
      providerWarnings.clear();
      let state: Readonly<AdaptiveCompactSettingsState>;
      try {
        state = await settingsRuntime.reload(owner.controller.signal);
      } catch (error) {
        if (
          owner.controller.signal.aborted ||
          owners.get(ctx.sessionManager) !== owner ||
          ctx.sessionManager.getSessionId() !== sessionId
        )
          return;
        if (ctx.hasUI) {
          ctx.ui.notify(
            `Could not load pi-adaptive-compact.json; using defaults. ${terminalText(error instanceof Error ? error.message : String(error))}`,
            "warning",
          );
        }
        return;
      }
      if (
        owner.controller.signal.aborted ||
        owners.get(ctx.sessionManager) !== owner ||
        ctx.sessionManager.getSessionId() !== sessionId
      ) {
        return;
      }
      syncTurnEnd();
      scheduleIdleSoftBackground(owner, ctx);
      if (ctx.hasUI && state.kind === "invalid") {
        ctx.ui.notify(
          `Invalid pi-adaptive-compact.json; using defaults without overwriting it. ${terminalText(state.issue ?? "unknown validation error")}`,
          "warning",
        );
      }
    });

    pi.on("input", (event, ctx) => {
      const owner = ownerFor(ctx);
      if (event.source === "extension") {
        if (owner.runHadUserInput !== true) owner.runHadUserInput = false;
        return;
      }
      owner.runHadUserInput = true;
      clearIdleSoftTimer(owner);
    });

    pi.on("before_agent_start", (event, ctx) => {
      const owner = ownerFor(ctx);
      if (owner.controller.signal.aborted) return;
      owner.run = { used: false };
      owner.projectedHead = undefined;
      owner.pendingPrompt = event.systemPromptOptions && new WeakRef(event.systemPromptOptions);
      owner.forcePrompt = false;
    });

    pi.on("agent_start", (_event, ctx) => {
      const owner = owners.get(ctx.sessionManager);
      if (!owner?.pendingPrompt) return;
      owner.forcePrompt = owner.pendingPrompt.deref()?.forceSystemPrompt !== undefined;
      owner.pendingPrompt = undefined;
    });

    pi.on("turn_start", (_event, ctx) => {
      ownerFor(ctx).turnModel = ctx.model;
    });

    pi.on("provider_stream_event", (event, ctx) => {
      if (event.provider !== "openai-codex" || event.api !== "openai-codex-responses") return;
      const data = event.data;
      if (!isJsonObject(data) || (data.type !== "response.completed" && data.type !== "response.done")) return;
      const image = isJsonObject(data.response) ? data.response.image : undefined;
      ownerFor(ctx).compressedImageModel =
        isJsonObject(image) && image.context_compression === "enabled" ? event.model : undefined;
    });

    pi.on("session_before_compact", (event, ctx) => {
      const owner = ownerFor(ctx);
      clearIdleSoftTimer(owner);
      cancelSoftBackground(owner, ctx);
      const run = owner.run;
      const forcePrompt = owner.forcePrompt;
      const projectedHead =
        event.reason === "threshold" && owner.projectedHead?.layout ? owner.projectedHead : undefined;
      owner.projectedHead = undefined;
      if (run) run.pending = undefined;
      const settings = settingsRuntime.get().settings;
      const model = ctx.model;
      const route = resolveCompactionRoute(model, settings);
      if (route.kind === "native") {
        owner.background?.cancel();
        if (owner.operation) cancelOperation(ctx);
        if (owner.controller.signal.aborted || event.signal.aborted) return { cancel: true };
        if (!settings.enabled) return;
        const checkpointClaim =
          hasActiveCheckpointClaim(event.branchEntries) || hasActiveCheckpointClaim(ctx.sessionManager.getBranch());
        if (checkpointClaim) {
          if (owner.turnModel && owner.turnModel !== model) return { cancel: true };
          return handoff(owner)
            .compact(ctx, event)
            .catch(() => ({ cancel: true }));
        }
        if (!model) return;
        const operation = new AbortController();
        owner.operation = operation;
        const ownership = AbortSignal.any([owner.controller.signal, operation.signal, event.signal]);
        const sessionId = ctx.sessionManager.getSessionId();
        const branchIsCurrent = captureCompactionBranch(event.branchEntries);
        const systemPrompt = ctx.getSystemPrompt?.();
        const tools = JSON.stringify([pi.getActiveTools(), activeTools(pi)]);
        const modelAtStart = ctx.model;
        const settingsSnapshot = JSON.stringify(settings);
        const stillOwned = () =>
          owners.get(ctx.sessionManager) === owner &&
          owner.operation === operation &&
          !ownership.aborted &&
          sessionStillOwned(ctx, sessionId, ownership) &&
          ctx.model === modelAtStart &&
          ctx.getSystemPrompt?.() === systemPrompt &&
          JSON.stringify([pi.getActiveTools(), activeTools(pi)]) === tools &&
          JSON.stringify(settingsRuntime.get().settings) === settingsSnapshot &&
          branchIsCurrent(ctx.sessionManager.getBranch());
        const ownsStatus = () => owners.get(ctx.sessionManager) === owner && owner.operation === operation;
        const accountUsage = (usage: CompactionResult["usage"]) => {
          if (!usage || !modelAtStart || typeof pi.appendUsage !== "function") return;
          if (
            !usage.totalTokens &&
            !usage.input &&
            !usage.output &&
            !usage.cacheRead &&
            !usage.cacheWrite &&
            !usage.cost?.total
          )
            return;
          if (ctx.sessionManager.getSessionId() !== sessionId) return;
          pi.appendUsage({ kind: "adaptive-compact:staged", provider: modelAtStart.provider, model: modelAtStart.id, usage });
        };
        ctx.ui.setStatus(STATUS_KEY, "Staged compaction…");
        return waitForCompaction(
          stagedNativeCompaction(pi, event, ctx, ownership, stillOwned, (step) => {
            if (ownsStatus() && !ownership.aborted) ctx.ui.setStatus(STATUS_KEY, `Staged compaction ${step}…`);
          }),
          ownership,
        )
          .then((compaction) => {
            if (stillOwned()) return { compaction };
            accountUsage(compaction.usage);
            return { cancel: true };
          })
          .catch((error) => {
            if (!stillOwned() || ownership.aborted) return { cancel: true };
            if (ctx.hasUI && settings.notifyOnFallback) {
              ctx.ui.notify(
                `Staged compaction failed; using Pi compaction. ${terminalText(error instanceof Error ? error.message : String(error))}`,
                "warning",
              );
            }
            return undefined;
          })
          .finally(() => {
            const ownsOperation = owner.operation === operation;
            if (ownsOperation) owner.operation = undefined;
            if (ownsOperation && owners.get(ctx.sessionManager) === owner && !owner.controller.signal.aborted) {
              ctx.ui.setStatus(STATUS_KEY, undefined);
            }
            operation.abort();
          });
      }
      cancelOperation(ctx);
      const operation = new AbortController();
      owner.operation = operation;
      const key = model && rejectionRouteKey(model, route);
      const isCurrent = () => {
        if (owners.get(ctx.sessionManager) !== owner || owner.operation !== operation || operation.signal.aborted)
          return false;
        const currentSettings = settingsRuntime.get().settings;
        const currentRoute = resolveCompactionRoute(ctx.model, currentSettings);
        return (
          owner.forcePrompt === forcePrompt &&
          JSON.stringify(currentSettings) === JSON.stringify(settings) &&
          (key === undefined ||
            (!!ctx.model && currentRoute.kind === "remote" && rejectionRouteKey(ctx.model, currentRoute) === key))
        );
      };
      return compactRemotely(
        pi,
        event,
        ctx,
        settings,
        AbortSignal.any([owner.controller.signal, operation.signal]),
        owner.rejected,
        isCurrent,
        () => owners.get(ctx.sessionManager) === owner && owner.operation === operation,
        { compressedImageModel: owner.compressedImageModel, forcePrompt, projectedHead },
        owner.background,
        options.fetch,
      )
        .then((result) => {
          const details =
            result && "compaction" in result ? parseCheckpointDetails(result.compaction?.details) : undefined;
          if (
            run &&
            owner.run === run &&
            !run.used &&
            isCurrent() &&
            !owner.controller.signal.aborted &&
            event.reason !== "manual" &&
            !event.willRetry &&
            route.kind === "remote" &&
            route.protocol === "context-management" &&
            key &&
            details?.protocol === "context-management"
          ) {
            run.pending = { checkpointId: details.checkpointId, routeKey: key, settingsKey: JSON.stringify(settings) };
          }
          return result;
        })
        .finally(() => {
          if (owner.operation === operation) owner.operation = undefined;
          operation.abort();
        });
    });

    pi.on("session_compact", (event, ctx) => {
      const owner = owners.get(ctx.sessionManager);
      if (owner) cancelHandoff(owner);
      if (owner) {
        cancelSoftBackground(owner, ctx);
        owner.softBackgroundFailed = false;
      }
      owner?.background?.cancel();
      const run = owner?.run;
      const pending = run?.pending;
      if (!owner || !run || !pending || pending.entryId) return;
      const checkpoint = activeCheckpoint(ctx);
      if (
        !owner.controller.signal.aborted &&
        owner.sessionId === ctx.sessionManager.getSessionId() &&
        event.fromExtension &&
        event.reason !== "manual" &&
        !event.willRetry &&
        checkpoint?.entry.id === event.compactionEntry.id &&
        checkpoint.details.checkpointId === pending.checkpointId
      ) {
        pending.entryId = checkpoint.entry.id;
      } else {
        run.pending = undefined;
      }
    });

    pi.on("agent_before_settle", (event, ctx) => {
      const owner = owners.get(ctx.sessionManager);
      const run = owner?.run;
      const pending = run?.pending;
      if (!owner || !run || !pending?.entryId) return;
      run.pending = undefined;
      const settings = settingsRuntime.get().settings;
      const route = resolveCompactionRoute(ctx.model, settings);
      const checkpoint = activeCheckpoint(ctx);
      if (
        run.used ||
        owner.controller.signal.aborted ||
        ctx.signal?.aborted ||
        owner.sessionId !== ctx.sessionManager.getSessionId() ||
        event.outcome !== "completed" ||
        route.kind !== "remote" ||
        route.protocol !== "context-management" ||
        !ctx.model ||
        rejectionRouteKey(ctx.model, route) !== pending.routeKey ||
        JSON.stringify(settings) !== pending.settingsKey ||
        checkpoint?.entry.id !== pending.entryId ||
        checkpoint.details.checkpointId !== pending.checkpointId ||
        !isCheckpointCompatible(checkpoint.details, ctx.model, settings) ||
        (event.continue && event.context.canContinue) ||
        (ctx.hasPendingMessages() && event.context.canContinue) ||
        !projectSessionCheckpointContext(event.context.contextMessages, ctx.sessionManager.getBranch(), checkpoint)
      ) {
        return;
      }
      run.used = true;
      return {
        entries: [
          ...event.entries,
          {
            type: "custom_message" as const,
            customType: CONTINUATION_TYPE,
            content: CONTINUATION_MESSAGE,
            display: false,
            details: { checkpointId: pending.checkpointId },
          },
        ],
        continue: true,
      };
    });

    pi.on("session_compact_failed", (_event, ctx) => {
      const owner = owners.get(ctx.sessionManager);
      owner?.background?.cancel();
      const run = owner?.run;
      if (run) run.pending = undefined;
    });

    pi.on("agent_settled", (event, ctx) => {
      const owner = owners.get(ctx.sessionManager);
      if (!owner) return;
      clearRun(owner);
      const userActive = owner.runHadUserInput !== false;
      owner.runHadUserInput = undefined;
      if (!event.aborted && userActive) scheduleIdleSoftBackground(owner, ctx);
    });

    pi.on("cache_warming_decision", (_event, ctx) => {
      const state = settingsRuntime.get();
      if (resolveCompactionRoute(ctx.model, state.settings).kind !== "native") return;
      try {
        if (stopNativeCacheWarm(ctx, owners.get(ctx.sessionManager), allowsNativeRecovery(state)))
          return { action: "stop" };
      } catch {
        return { action: "stop" };
      }
    });

    pi.on("context_with_system", async (event, ctx) => {
      const settings = settingsRuntime.get().settings;
      const state = owners.get(ctx.sessionManager);
      if (state?.forcePrompt === false) {
        state.projectedHead = undefined;
        const head = event.messages[0];
        const model = ctx.model;
        const route = resolveCompactionRoute(model, settings);
        if (
          model?.api === "openai-codex-responses" &&
          route.kind === "remote" &&
          route.protocol === "remote-v2" &&
          head?.role === "system"
        ) {
          const leafId = ctx.sessionManager.getLeafId?.();
          if (leafId)
            state.projectedHead = {
              route: rejectionRouteKey(model, route),
              leafId,
              text: getSystemMessageText(head),
            };
        }
      }
      if (!settings.enabled) return undefined;
      const idleOwner = state;
      const idleJob = idleOwner?.softBackground;
      if (
        idleOwner &&
        idleJob?.idle &&
        idleJob.done &&
        idleJob.drafts?.length &&
        !idleOwner.operation &&
        softBackgroundSnapshotValid(idleJob, idleOwner, ctx, settings)
      ) {
        idleOwner.softBackground = undefined;
        idleOwner.softBackgroundFailed = false;
        ctx.ui.setStatus(STATUS_KEY, undefined);
        applySoftDrafts(ctx, idleJob.drafts);
        const projection = ctx.sessionManager.buildSessionProjection();
        return { messages: mergedRepackMessages(event.messages, projection.messages) };
      }
      const repackCheckpoint = activeCheckpoint(ctx);
      if (
        repackCheckpoint &&
        settings.checkpointRepack.enabled &&
        !isCheckpointCompatible(repackCheckpoint.details, ctx.model, settings) &&
        !ctx.signal?.aborted &&
        typeof (ctx.sessionManager as unknown as { buildSessionProjection?: unknown }).buildSessionProjection ===
          "function"
      ) {
        const repackSession = ctx.sessionManager as unknown as {
          getBranch(): SessionEntry[];
          buildSessionProjection(): { messages: AgentMessage[] };
        };
        const repackBranch = repackSession.getBranch();
        const repackProjection = repackSession.buildSessionProjection().messages;
        const requestSystemMessages = event.messages.filter((message) => message.role === "system");
        const incomingNonSystem = event.messages.filter((message) => message.role !== "system");
        const projectionNonSystem = repackProjection.filter((message) => message.role !== "system");
        if (isDeepStrictEqual(incomingNonSystem, projectionNonSystem)) {
        const repackOwner = ownerFor(ctx);
        if (!repackOwner.controller.signal.aborted) {
          cancelOperation(ctx);
          const operation = new AbortController();
          repackOwner.operation = operation;
          const signal = AbortSignal.any([
            repackOwner.controller.signal,
            operation.signal,
            ...(ctx.signal ? [ctx.signal] : []),
          ]);
          const model = ctx.model;
          const branchPrefix = JSON.stringify(repackBranch);
          const branchLength = repackBranch.length;
          const systemPrompt = ctx.getSystemPrompt();
          const settingsSnapshot = JSON.stringify(settings);
          const branchUnchangedExceptUsage = () => {
            const current = ctx.sessionManager.getBranch();
            if (current.length < branchLength) return false;
            if (JSON.stringify(current.slice(0, branchLength)) !== branchPrefix) return false;
            return current.slice(branchLength).every((entry) => entry.type === "usage");
          };
          const stillCurrent = () =>
            !signal.aborted &&
            owners.get(ctx.sessionManager) === repackOwner &&
            repackOwner.operation === operation &&
            repackOwner.sessionId === ctx.sessionManager.getSessionId() &&
            ctx.model === model &&
            JSON.stringify(settingsRuntime.get().settings) === settingsSnapshot &&
            ctx.getSystemPrompt() === systemPrompt &&
            branchUnchangedExceptUsage();
          const ownsRepackStatus = () =>
            owners.get(ctx.sessionManager) === repackOwner && repackOwner.operation === operation;
          let cancelled = false;
          const configuredRepackModel = settings.checkpointRepack.model;
          const selectedRepackModel = ctx.model;
          const repackModelLabel =
            !configuredRepackModel || configuredRepackModel === "self"
              ? selectedRepackModel
                ? `${selectedRepackModel.provider}/${selectedRepackModel.id}`
                : "selected model"
              : `${configuredRepackModel.provider}/${configuredRepackModel.model}`;
          try {
            ctx.ui.setStatus(STATUS_KEY, `Repacking remote compaction via ${repackModelLabel}…`);
            if (ctx.hasUI) {
              ctx.ui.notify(
                `Repacking remote compaction checkpoint locally via ${repackModelLabel}…`,
                "info",
              );
            }
            const result = await waitForCompaction(
              repackRemoteCheckpoint(pi, ctx, settings, signal, stillCurrent, (step, total) => {
                if (ownsRepackStatus() && !signal.aborted) {
                  ctx.ui.setStatus(
                    STATUS_KEY,
                    step === 0
                      ? `Repacking remote compaction via ${repackModelLabel}…`
                      : total !== undefined && total > 0
                        ? `Repacking remote compaction ${step}/${total} via ${repackModelLabel}…`
                        : `Repacking remote compaction ${step} via ${repackModelLabel}…`,
                  );
                }
              }, requestSystemMessages),
              signal,
            );
            if (result) {
              if (!stillCurrent()) {
                cancelled = true;
                return undefined;
              }
              const manager = ctx.sessionManager as unknown as {
                appendContextEdit?: (targetId: string, replacement: unknown) => string;
                appendCompaction?: (
                  summary: string,
                  firstKeptEntryId: string,
                  tokensBefore: number,
                  details?: unknown,
                  fromHook?: boolean,
                ) => string;
                branch?: (id: string) => void;
                resetLeaf?: () => void;
                setSessionFile?: (file: string) => void;
                getSessionFile?: () => string | undefined;
              };
              const commitBranch = ctx.sessionManager.getBranch();
              const previousLeafId = commitBranch.at(-1)?.id ?? null;
              const sessionFile = manager.getSessionFile?.();
              let originalSessionBytes: Buffer | undefined;
              if (sessionFile) {
                if (typeof manager.setSessionFile !== "function") {
                  throw new Error("The active session manager cannot safely roll back persisted repack writes");
                }
                originalSessionBytes = readFileSync(sessionFile);
              }
              if (
                typeof manager.appendContextEdit !== "function" ||
                typeof manager.appendCompaction !== "function" ||
                (!sessionFile && previousLeafId !== null && typeof manager.branch !== "function") ||
                (!sessionFile && previousLeafId === null && typeof manager.resetLeaf !== "function")
              ) {
                throw new Error("The active session manager cannot safely store repacked context");
              }
              const targetIds = new Set(repackBranch.map((entry) => entry.id));
              for (const edit of result.edits) {
                if (!targetIds.has(edit.targetId)) throw new Error("Repack target is not on the active branch");
                if (edit.replacement !== null && typeof edit.replacement !== "object") {
                  throw new Error("Repack edit replacement is invalid");
                }
              }
              let attemptedWrite = false;
              try {
                for (const edit of result.edits) {
                  attemptedWrite = true;
                  manager.appendContextEdit(edit.targetId, edit.replacement);
                }
                attemptedWrite = true;
                manager.appendCompaction(
                  result.summary,
                  result.firstKeptEntryId,
                  result.tokensBefore,
                  result.details,
                  true,
                );
              } catch (error) {
                if (attemptedWrite) {
                  try {
                    if (sessionFile && originalSessionBytes) {
                      writeFileSync(sessionFile, originalSessionBytes);
                      manager.setSessionFile?.(sessionFile);
                    } else if (previousLeafId === null) {
                      manager.resetLeaf?.();
                    } else {
                      manager.branch?.(previousLeafId);
                    }
                  } catch {
                    // Keep the original write error; repo state is already compromised.
                  }
                }
                throw error;
              }
              if (ctx.hasUI) {
                ctx.ui.notify(
                  `Remote compaction checkpoint repacked locally via ${repackModelLabel}${result.usedMiddleCompaction ? " (middle soft compaction)" : ""}.`,
                  "info",
                );
              }
              const projection = ctx.sessionManager.buildSessionProjection();
              return { messages: mergedRepackMessages(event.messages, projection.messages) };
            }
          } catch (error) {
            if (stillCurrent() && ctx.hasUI) {
              ctx.ui.notify(
                `Checkpoint repack failed; trying normal checkpoint recovery. ${terminalText(error instanceof Error ? error.message : String(error))}`,
                "warning",
              );
            }
            if (!stillCurrent()) cancelled = true;
          } finally {
            const owned = owners.get(ctx.sessionManager) === repackOwner && repackOwner.operation === operation;
            if (owned) {
              repackOwner.operation = undefined;
              if (!repackOwner.controller.signal.aborted) ctx.ui.setStatus(STATUS_KEY, undefined);
            }
            operation.abort();
          }
          if (cancelled) return undefined;
        }
        }
      }
      const route = resolveCompactionRoute(ctx.model, settings);
      if (route.kind === "native") {
        if (state?.turnModel && state.turnModel !== ctx.model) return;
        if (hasActiveCheckpointClaim(ctx.sessionManager.getBranch()))
          return handoff(ownerFor(ctx)).context(ctx, event.messages);
        return;
      }
      const checkpoint = activeCheckpoint(ctx);
      if (!checkpoint) return undefined;
      if (route.api !== checkpoint.details.api || route.profile !== checkpoint.details.profile) return undefined;
      const messages = projectSessionCheckpointContext(event.messages, ctx.sessionManager.getBranch(), checkpoint);
      if (!messages) return undefined;
      if (isCheckpointCompatible(checkpoint.details, ctx.model, settings)) return { messages };
      let summary = savedPlaintextCheckpoint(ctx.sessionManager.getBranch(), checkpoint);
      if (summary) return { messages: plaintextCheckpointMessages(messages, checkpoint, summary) };
      const owner = ownerFor(ctx);
      if (owner.controller.signal.aborted || ctx.signal?.aborted) return undefined;
      cancelOperation(ctx);
      const operation = new AbortController();
      owner.operation = operation;
      const signal = AbortSignal.any([owner.controller.signal, operation.signal, ...(ctx.signal ? [ctx.signal] : [])]);
      const model = ctx.model;
      const branchIsCurrent = captureCompactionBranch(ctx.sessionManager.getBranch());
      const systemPrompt = ctx.getSystemPrompt();
      const stillCurrent = () =>
        !signal.aborted &&
        owners.get(ctx.sessionManager) === owner &&
        owner.operation === operation &&
        owner.sessionId === ctx.sessionManager.getSessionId() &&
        ctx.model === model &&
        JSON.stringify(settingsRuntime.get().settings) === JSON.stringify(settings) &&
        ctx.getSystemPrompt() === systemPrompt &&
        branchIsCurrent(ctx.sessionManager.getBranch());
      let transferred = false;
      ctx.ui.setStatus(STATUS_KEY, "Transferring checkpoint through its issuing provider…");
      const deadline = new AbortController();
      const timer = setTimeout(() => deadline.abort(), settings.requestTimeoutMs);
      try {
        if (settings.checkpointRecovery === "cancel") throw new Error("Checkpoint recovery is disabled");
        const marker = messages.find(
          (message) =>
            message.role === "user" &&
            Array.isArray(message.content) &&
            message.content.some(
              (part) => part.type === "text" && part.text === checkpointMarker(checkpoint.details.checkpointId),
            ),
        );
        if (!marker) throw new Error("The checkpoint marker is unavailable");
        const request = await checkpointIssuerRequest(
          ctx,
          checkpoint,
          [marker],
          settings,
          AbortSignal.any([signal, deadline.signal]),
          stillCurrent,
          options.fetch,
        );
        if (!stillCurrent()) return undefined;
        const result = await summarizeCheckpoint(request, {
          maxTokens: Math.min(request.model.maxTokens, settings.replacementTokenBudget),
        });
        if (!stillCurrent()) return undefined;
        summary = result.summary;
        pi.appendEntry(PLAINTEXT_CHECKPOINT_TYPE, {
          entryId: checkpoint.entry.id,
          checkpointId: checkpoint.details.checkpointId,
          summary,
        });
        transferred = true;
        if (ctx.hasUI)
          ctx.ui.notify(
            "Checkpoint transferred as a plaintext summary through its issuing provider. Encrypted state was not sent to the selected provider.",
            "info",
          );
        return { messages: plaintextCheckpointMessages(messages, checkpoint, summary) };
      } catch {
        if (stillCurrent()) {
          if (ctx.hasUI)
            ctx.ui.notify(
              "Checkpoint transfer could not complete; request stopped and history preserved. Switch back to the checkpoint's issuing provider and verify its authentication, or enable checkpoint summary recovery.",
              "warning",
            );
        }
        return undefined;
      } finally {
        clearTimeout(timer);
        if (
          !transferred &&
          owners.get(ctx.sessionManager) === owner &&
          owner.sessionId === ctx.sessionManager.getSessionId() &&
          (owner.operation === operation || owner.operation === undefined)
        )
          ctx.abort();
        if (owner.operation === operation) {
          owner.operation = undefined;
          ctx.ui.setStatus(STATUS_KEY, undefined);
        }
        operation.abort();
      }
    });

    pi.on("before_provider_request", (event, ctx) => {
      const owner = owners.get(ctx.sessionManager);
      if (owner?.run?.pending?.entryId) owner.run.pending = undefined;
      if (owner?.projectedHead && !owner.projectedHead.layout) {
        const head = owner.projectedHead;
        head.layout = observedPromptLayout(event.payload, head.text, ctx.model);
        if (!head.layout) owner.projectedHead = undefined;
      }
      let payload = event.payload;
      let changed = sanitizeResponsesMediaPayload(payload, ctx.model) !== undefined;
      const finish = () => {
        const sanitized = sanitizeResponsesMediaPayload(payload, ctx.model);
        if (sanitized) {
          payload = sanitized;
          changed = true;
        }
        return changed ? payload : undefined;
      };
      if (!settingsRuntime.get().settings.enabled) return finish();
      const settings = settingsRuntime.get().settings;
      const checkpoint = activeCheckpoint(ctx);
      if (!checkpoint) return finish();
      const marker = checkpointMarker(checkpoint.details.checkpointId);
      if (!isCheckpointCompatible(checkpoint.details, ctx.model, settings)) {
        if (hasCheckpointMarker(payload, marker)) ctx.abort();
        return finish();
      }
      if (!hasCheckpointMarker(payload, marker)) return finish();
      payload = rewriteCheckpointMarker(payload, marker, checkpoint.details.replacementHistory);
      changed = true;
      return finish();
    });

    pi.on("session_tree", (_event, ctx) => {
      owners.get(ctx.sessionManager)?.background?.onTree();
      cancelOperation(ctx);
      const owner = owners.get(ctx.sessionManager);
      if (owner) {
        cancelSoftBackground(owner, ctx);
        owner.softBackgroundFailed = false;
        clearRun(owner);
        owner.compressedImageModel = undefined;
        scheduleIdleSoftBackground(owner, ctx);
      }
    });

    pi.on("model_select", (event, ctx) => {
      owners.get(ctx.sessionManager)?.background?.cancel();
      cancelOperation(ctx);
      const owner = owners.get(ctx.sessionManager);
      if (owner) {
        cancelSoftBackground(owner, ctx);
        owner.softBackgroundFailed = false;
        owner.run = undefined;
        owner.projectedHead = undefined;
        owner.compressedImageModel = undefined;
      }
      if (!settingsRuntime.get().settings.enabled) return;
      const settings = settingsRuntime.get().settings;
      const checkpoint = activeCheckpoint(ctx);
      if (!checkpoint || isCheckpointCompatible(checkpoint.details, event.model, settings)) return;
      const key = `${ctx.sessionManager.getSessionId()}:${event.model.provider}:${event.model.id}`;
      if (providerWarnings.has(key)) return;
      providerWarnings.add(key);
      if (ctx.hasUI) {
        const native = resolveCompactionRoute(event.model, settings).kind === "native";
        const repack = settings.checkpointRepack;
        const repackModel = repack.model;
        const repackLabel =
          !repackModel || repackModel === "self"
            ? "the selected model (candidate chunk excerpts from all eligible restored chunks may be sent to the selected model's provider)"
            : `${repackModel.provider}/${repackModel.model} (candidate chunk excerpts from all eligible restored chunks may be sent to that provider)`;
        const guidance =
          repack.enabled && native
            ? `The active Responses checkpoint cannot replay directly on this model. The next request will attempt to repack the hidden local history into a local compaction boundary using ${repackLabel}.`
            : allowsNativeRecovery(settingsRuntime.get())
              ? "On a verified native model, the next request or compaction uses a plaintext summary. Recovery may call the issuer and store the summary in the session."
              : "Only recent messages are available. To compact, explicitly select Summarize in /adaptive-compact, switch back to the issuer, or use /tree before the checkpoint.";
        const remoteGuidance =
          repack.enabled && !native
            ? `The active Responses checkpoint cannot replay directly on this provider/API. The next request will attempt local repack using ${repackLabel} instead of issuer transfer.`
            : "The active Responses checkpoint cannot replay directly on this provider/API. For a compatible API/profile, the next request transfers it through its issuing provider as a plaintext summary; otherwise only the fallback marker and recent messages remain available.";
        ctx.ui.notify(native ? guidance : remoteGuidance, "warning");
      }
      const idleOwner = owners.get(ctx.sessionManager);
      if (idleOwner) scheduleIdleSoftBackground(idleOwner, ctx);
    });

    pi.on("session_shutdown", async (_event, ctx) => {
      const owner = owners.get(ctx.sessionManager) ?? ownerFor(ctx);
      cancelSoftBackground(owner, ctx);
      owner.controller.abort();
      owner.background?.cancel();
      owner.rejected = new RejectedRoutes();
      owner.operation = undefined;
      clearRun(owner);
      providerWarnings.clear();
      ctx.ui.setStatus(STATUS_KEY, undefined);
      await settingsRuntime.flush();
    });
  };
}

export default createAdaptiveCompactExtension();
