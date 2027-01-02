import assert from "node:assert/strict";
import { mkdtemp, readdir, readFile, rm, stat, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, test } from "vitest";
import {
  allowsNativeRecovery,
  createAdaptiveCompactSettingsRuntime,
  DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
  loadAdaptiveCompactSettings,
  normalizeAdaptiveCompactSettings,
} from "../src/settings.js";

const temporaryDirectories: string[] = [];

async function tempSettingsPath(): Promise<string> {
  const directory = await mkdtemp(join(tmpdir(), "pi-adaptive-compact-test-"));
  temporaryDirectories.push(directory);
  return join(directory, "pi-adaptive-compact.json");
}

afterEach(async () => {
  await Promise.all(temporaryDirectories.splice(0).map((path) => rm(path, { recursive: true, force: true })));
});

test("normalizes defaults and bounded user settings", () => {
  assert.deepEqual(normalizeAdaptiveCompactSettings({}), DEFAULT_ADAPTIVE_COMPACT_SETTINGS);
  assert.deepEqual(
    normalizeAdaptiveCompactSettings({
      enabled: false,
      protocol: "responses-compact",
      apiProfiles: { "custom-responses": "codex-responses-v1" },
      maxRetries: 0,
    }),
    {
      ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
      enabled: false,
      protocol: "responses-compact",
      apiProfiles: { "custom-responses": "codex-responses-v1" },
      maxRetries: 0,
    },
  );
  assert.equal(normalizeAdaptiveCompactSettings({ protocol: "unknown" }), undefined);
  assert.equal(
    normalizeAdaptiveCompactSettings({ apiProfiles: { "openai-codex-responses": "codex-responses-v1" } }),
    undefined,
  );
  assert.equal(
    normalizeAdaptiveCompactSettings({ apiProfiles: { "anthropic-messages": "codex-responses-v1" } }),
    undefined,
  );
  assert.equal(normalizeAdaptiveCompactSettings({ apiProfiles: { "custom-responses": "unknown" } }), undefined);
  assert.equal(normalizeAdaptiveCompactSettings({ apiProfiles: { "custom responses": "codex-responses-v1" } }), undefined);
  assert.equal(normalizeAdaptiveCompactSettings({ apiProfiles: [] }), undefined);
  assert.equal(normalizeAdaptiveCompactSettings({ maxRetries: 3 }), undefined);
  assert.equal(normalizeAdaptiveCompactSettings({ requestTimeoutMs: 10 }), undefined);
  assert.equal(normalizeAdaptiveCompactSettings({ replacementTokenBudget: 1_000_000 }), undefined);
});

test("loads missing and valid files without consulting real user settings", async () => {
  const path = await tempSettingsPath();
  assert.equal((await loadAdaptiveCompactSettings(path)).kind, "missing");
  await writeFile(path, '{"enabled":false,"futureField":"kept"}\n');
  const loaded = await loadAdaptiveCompactSettings(path);
  assert.equal(loaded.kind, "loaded");
  assert.equal(loaded.settings.enabled, false);
  assert.equal(loaded.document?.futureField, "kept");
});

test("async compaction requires an explicit opt-in, independent of the threshold and root restriction", () => {
  assert.equal(DEFAULT_ADAPTIVE_COMPACT_SETTINGS.asyncCompaction, false);
  assert.equal(DEFAULT_ADAPTIVE_COMPACT_SETTINGS.modelAsyncCompactThresholdPercent, 65);
  assert.equal(DEFAULT_ADAPTIVE_COMPACT_SETTINGS.asyncCompactionRootOnly, false);
  for (const modelAsyncCompactThresholdPercent of [1, 65, 100]) {
    assert.deepEqual(normalizeAdaptiveCompactSettings({ modelAsyncCompactThresholdPercent }), {
      ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
      modelAsyncCompactThresholdPercent,
    });
  }
  assert.equal(normalizeAdaptiveCompactSettings({ asyncCompactionRootOnly: true })?.asyncCompaction, false);
  assert.equal(normalizeAdaptiveCompactSettings(Object.create({ asyncCompaction: true }))?.asyncCompaction, false);
  for (const field of ["asyncCompaction", "asyncCompactionRootOnly"]) {
    for (const value of [null, 0, 1, "true", {}, []]) {
      assert.equal(normalizeAdaptiveCompactSettings({ [field]: value }), undefined);
    }
  }
  for (const asyncCompaction of [false, true]) {
    for (const modelAsyncCompactThresholdPercent of [0, 101, 65.5, "65", true, null, {}, []]) {
      assert.equal(normalizeAdaptiveCompactSettings({ asyncCompaction, modelAsyncCompactThresholdPercent }), undefined);
    }
  }
});

test("async settings persist independently across reloads and invalid files never enable them", async () => {
  const path = await tempSettingsPath();
  const runtime = createAdaptiveCompactSettingsRuntime(path);
  assert.deepEqual((await runtime.reload()).settings, DEFAULT_ADAPTIVE_COMPACT_SETTINGS);
  const legacy = { protocol: "auto", future: { keep: true } };
  await writeFile(path, JSON.stringify(legacy));
  assert.deepEqual((await runtime.reload()).settings, DEFAULT_ADAPTIVE_COMPACT_SETTINGS);
  await runtime.update({ modelAsyncCompactThresholdPercent: 73 });
  assert.deepEqual(JSON.parse(await readFile(path, "utf8")), { ...legacy, modelAsyncCompactThresholdPercent: 73 });
  assert.equal((await runtime.reload()).settings.asyncCompaction, false);
  await runtime.update({ asyncCompactionRootOnly: true });
  await runtime.update({ asyncCompaction: true });
  const fields = { asyncCompaction: true, modelAsyncCompactThresholdPercent: 73, asyncCompactionRootOnly: true };
  assert.deepEqual(JSON.parse(await readFile(path, "utf8")), { ...legacy, ...fields });
  assert.deepEqual((await runtime.reload()).settings, { ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS, ...fields });
  await runtime.update({ asyncCompaction: false, asyncCompactionRootOnly: false });
  await assert.rejects(runtime.update({ asyncCompaction: true, modelAsyncCompactThresholdPercent: 0 }), /invalid/);
  assert.deepEqual((await runtime.reload()).settings, {
    ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
    modelAsyncCompactThresholdPercent: 73,
  });
  await writeFile(path, '{"asyncCompaction":true,"modelAsyncCompactThresholdPercent":101}');
  const invalid = await runtime.reload();
  assert.equal(invalid.kind, "invalid");
  assert.equal(invalid.settings.asyncCompaction, false);
});

test("rejects invalid, oversized, and symbolic-link settings without overwriting", async () => {
  const path = await tempSettingsPath();
  await writeFile(path, "{invalid");
  assert.equal((await loadAdaptiveCompactSettings(path)).kind, "invalid");
  const runtime = createAdaptiveCompactSettingsRuntime(path);
  await runtime.reload();
  await assert.rejects(runtime.update({ enabled: false }), /Cannot overwrite an invalid/);
  assert.equal(await readFile(path, "utf8"), "{invalid");

  const oversized = await tempSettingsPath();
  await writeFile(oversized, JSON.stringify({ padding: "x".repeat(70 * 1024) }));
  assert.match((await loadAdaptiveCompactSettings(oversized)).issue ?? "", /64 KiB/);

  const target = await tempSettingsPath();
  const link = await tempSettingsPath();
  await writeFile(target, "{}");
  await symlink(target, link);
  assert.match((await loadAdaptiveCompactSettings(link)).issue ?? "", /symbolic links/);
});

test("first explicit save creates a private settings file", async () => {
  const path = await tempSettingsPath();
  const runtime = createAdaptiveCompactSettingsRuntime(path);
  await runtime.update({ enabled: false });
  assert.equal(JSON.parse(await readFile(path, "utf8")).enabled, false);
  if (process.platform !== "win32") assert.equal((await stat(path)).mode & 0o777, 0o600);
});

test("serialized updates reread latest content, preserve unknown fields, and publish atomically", async () => {
  const path = await tempSettingsPath();
  await writeFile(path, '{"enabled":true,"external":"first"}\n');
  const runtime = createAdaptiveCompactSettingsRuntime(path);
  await runtime.reload();
  await writeFile(path, '{"enabled":true,"external":"newer"}\n');
  await Promise.all([
    runtime.update({ enabled: false }),
    runtime.update({ maxRetries: 0 }),
    runtime.update({ protocol: "context-management" }),
  ]);
  await runtime.flush();
  const document = JSON.parse(await readFile(path, "utf8"));
  assert.equal(document.enabled, false);
  assert.equal(document.maxRetries, 0);
  assert.equal(document.external, "newer");
  assert.equal(document.protocol, "context-management");
  assert.equal((await runtime.reload()).settings.protocol, "context-management");
  assert.deepEqual(
    (await readdir(join(path, ".."))).filter((name) => name.endsWith(".tmp")),
    [],
  );
});

test("aborted settings operations do not publish", async () => {
  const path = await tempSettingsPath();
  const runtime = createAdaptiveCompactSettingsRuntime(path);
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(runtime.update({ enabled: false }, controller.signal), /aborted/i);
  assert.equal((await loadAdaptiveCompactSettings(path)).kind, "missing");
});

test("native recovery requires a valid, explicit and effective Summarize policy", async () => {
  const path = await tempSettingsPath();
  const runtime = createAdaptiveCompactSettingsRuntime(path);
  assert.equal(allowsNativeRecovery(await runtime.reload()), false);
  assert.equal(allowsNativeRecovery(await runtime.update({ maxRetries: 0 })), false);

  const allowed = await runtime.update({ checkpointRecovery: "summarize" });
  assert.equal(allowsNativeRecovery(allowed), true);
  assert.equal(allowsNativeRecovery({ ...allowed, kind: "invalid" }), false);
  const inherited = Object.create({ checkpointRecovery: "summarize" });
  assert.equal(allowsNativeRecovery({ ...allowed, document: inherited }), false);
  const cancelled = { ...allowed.settings, checkpointRecovery: "cancel" as const };
  assert.equal(allowsNativeRecovery({ ...allowed, settings: cancelled }), false);
  assert.equal(allowsNativeRecovery(await runtime.update({ enabled: false })), false);
  assert.equal(allowsNativeRecovery(await runtime.update({ enabled: true, checkpointRecovery: "cancel" })), false);

  for (const contents of ["{}", '{"checkpointRecovery":"summarize","maxRetries":3}']) {
    await writeFile(path, contents);
    const state = await runtime.reload();
    assert.equal(state.settings.checkpointRecovery, "summarize");
    assert.equal(allowsNativeRecovery(state), false);
  }
});

test("checkpoint recovery defaults, validation, queued persistence and failed writes", async () => {
  assert.equal(normalizeAdaptiveCompactSettings({})?.checkpointRecovery, "summarize");
  for (const value of ["cancel", "summarize"] as const)
    assert.equal(normalizeAdaptiveCompactSettings({ checkpointRecovery: value })?.checkpointRecovery, value);
  for (const value of [null, false, 0, "native", {}, []])
    assert.equal(normalizeAdaptiveCompactSettings({ checkpointRecovery: value }), undefined);
  const path = await tempSettingsPath();
  await writeFile(path, '{"future":{"keep":true}}');
  const runtime = createAdaptiveCompactSettingsRuntime(path);
  await runtime.reload();
  await Promise.all([
    runtime.update({ checkpointRecovery: "cancel" }),
    runtime.update({ checkpointRecovery: "summarize" }),
  ]);
  await runtime.flush();
  assert.equal((await runtime.reload()).settings.checkpointRecovery, "summarize");
  assert.deepEqual(JSON.parse(await readFile(path, "utf8")).future, { keep: true });
  await assert.rejects(runtime.update({ checkpointRecovery: "invalid" as "cancel" }));
  assert.equal(runtime.get().settings.checkpointRecovery, "summarize");
  await runtime.update({ checkpointRecovery: "cancel" });
  assert.equal((await runtime.reload()).settings.checkpointRecovery, "cancel");
  await writeFile(path, '{"checkpointRecovery":"unknown"}');
  await runtime.reload();
  await assert.rejects(runtime.update({ checkpointRecovery: "cancel" }), /Cannot overwrite/);
  assert.equal(await readFile(path, "utf8"), '{"checkpointRecovery":"unknown"}');
});

test("soft compaction defaults and model policies validate strictly", () => {
  assert.deepEqual(normalizeAdaptiveCompactSettings({})?.softCompaction, {
    minCompressiblePercent: 50,
    minSavingPercent: 20,
    minBlockTokens: 1024,
    minFreePercent: 30,
    maxPasses: 3,
    keepRecentTokens: 20_000,
    concurrency: 4,
    reasoningSummary: "structured",
    summarizer: "self",
    middleCompaction: {
      enabled: true,
      keepLeadingTokens: 4_000,
      minChunkTokens: 1_000,
      maxSelectionRounds: 3,
    },
    background: {
      enabled: false,
      startPercent: 50,
      concurrency: 2,
      maxPasses: 3,
      minBlockTokens: 2048,
      minBlockTokensFloor: 1024,
      idleTriggerMinutes: 5,
    },
    models: {},
  });
  assert.deepEqual(
    normalizeAdaptiveCompactSettings({
      softCompaction: {
        minCompressiblePercent: 55,
        minSavingPercent: 30,
        minBlockTokens: 512,
        minFreePercent: 25,
        maxPasses: 2,
        keepRecentTokens: 12000,
        concurrency: 2,
        reasoningSummary: "thinking",
        summarizer: { provider: "opencode-go", model: "deepseek-v4.1-flash" },
        fallbackSummarizer: { provider: "llama-swap", model: "qwen4-35b-a3b-q4_k_xl" },
        middleCompaction: {
          enabled: true,
          keepLeadingTokens: 8000,
          minChunkTokens: 2000,
          maxSelectionRounds: 2,
        },
        background: {
          enabled: true,
          startPercent: 60,
          concurrency: 3,
          maxPasses: 5,
          minBlockTokens: 4096,
          minBlockTokensFloor: 2048,
          idleTriggerMinutes: 15,
        },
        models: {
          "llama-swap/glm-5.3": {
            compress: ["toolResults", "reasoning"],
            reasoningSummary: "drop",
            summarizer: { provider: "opencode-go", model: "deepseek-v4.1-flash" },
            fallbackSummarizer: { provider: "llama-swap", model: "qwen4-35b-a3b-q4_k_xl" },
            minSavingPercent: 35,
            minBlockTokens: 384,
            minFreePercent: 40,
            maxPasses: 4,
          },
          "claude-bridge/claude-sonnet-5-6": {
            compress: ["toolResults"],
          },
        },
      },
    })?.softCompaction,
    {
      minCompressiblePercent: 55,
      minSavingPercent: 30,
      minBlockTokens: 512,
      minFreePercent: 25,
      maxPasses: 2,
      keepRecentTokens: 12000,
      concurrency: 2,
      reasoningSummary: "thinking",
      summarizer: { provider: "opencode-go", model: "deepseek-v4.1-flash" },
      fallbackSummarizer: { provider: "llama-swap", model: "qwen4-35b-a3b-q4_k_xl" },
      middleCompaction: {
        enabled: true,
        keepLeadingTokens: 8000,
        minChunkTokens: 2000,
        maxSelectionRounds: 2,
      },
      background: {
        enabled: true,
        startPercent: 60,
        concurrency: 3,
        maxPasses: 5,
        minBlockTokens: 4096,
        minBlockTokensFloor: 2048,
        idleTriggerMinutes: 15,
      },
      models: {
        "llama-swap/glm-5.3": {
          compress: ["reasoning", "toolResults"],
          reasoningSummary: "drop",
          summarizer: { provider: "opencode-go", model: "deepseek-v4.1-flash" },
          fallbackSummarizer: { provider: "llama-swap", model: "qwen4-35b-a3b-q4_k_xl" },
          minSavingPercent: 35,
          minBlockTokens: 384,
          minFreePercent: 40,
          maxPasses: 4,
        },
        "claude-bridge/claude-sonnet-5-6": {
          compress: ["toolResults"],
        },
      },
    },
  );
  const ignoredTopLevel = normalizeAdaptiveCompactSettings({
    enabled: false,
    maxPasses: 11,
    keepRecentTokens: -1,
    minCompressiblePercent: 0,
  });
  assert.equal(ignoredTopLevel?.enabled, false);
  assert.equal(ignoredTopLevel?.softCompaction.maxPasses, 3);
  assert.equal(ignoredTopLevel?.softCompaction.keepRecentTokens, 20_000);
  assert.equal(ignoredTopLevel?.softCompaction.minCompressiblePercent, 50);
  for (const softCompaction of [
    null,
    [],
    { unknown: true },
    { minCompressiblePercent: 0 },
    { minCompressiblePercent: 101 },
    { minSavingPercent: -1 },
    { minSavingPercent: 101 },
    { minBlockTokens: -1 },
    { maxPasses: 0 },
    { maxPasses: 11 },
    { keepRecentTokens: -1 },
    { concurrency: 0 },
    { concurrency: 17 },
    { concurrency: 1.5 },
    { minFreePercent: -1 },
    { minFreePercent: 91 },
    { minFreePercent: 30.5 },
    { middleCompaction: null },
    { middleCompaction: [] },
    { middleCompaction: { unknown: true } },
    { middleCompaction: { enabled: "yes" } },
    { middleCompaction: { keepLeadingTokens: -1 } },
    { middleCompaction: { minChunkTokens: 0 } },
    { middleCompaction: { maxSelectionRounds: 0 } },
    { middleCompaction: { maxSelectionRounds: 11 } },
    { background: null },
    { background: [] },
    { background: { unknown: true } },
    { background: { enabled: "yes" } },
    { background: { startPercent: 0 } },
    { background: { startPercent: 100 } },
    { background: { concurrency: 0 } },
    { background: { concurrency: 17 } },
    { background: { maxPasses: 0 } },
    { background: { maxPasses: 11 } },
    { background: { minBlockTokens: -1 } },
    { background: { minBlockTokensFloor: -1 } },
    { background: { idleTriggerMinutes: -1 } },
    { background: { idleTriggerMinutes: 1441 } },
    { models: [] },
    { models: { "bad-key": { compress: ["toolResults"] } } },
    { models: { "provider/": { compress: ["toolResults"] } } },
    { models: { "provider/model": { compress: [] } } },
    { models: { "provider/model": { compress: ["toolResults", "toolResults"] } } },
    { models: { "provider/model": { compress: ["unknown"] } } },
    { models: { "provider/model": { compress: ["toolResults"], unknown: true } } },
    { models: { "provider/model": { compress: ["toolResults"], summarizer: { provider: "a" } } } },
    { models: { "provider/model": { compress: ["toolResults"], summarizer: "other" } } },
    { models: { "provider/model": { compress: ["toolResults"], fallbackSummarizer: null } } },
    { models: { "provider/model": { compress: ["toolResults"], maxPasses: 0 } } },
    { models: { "provider/model": { compress: ["toolResults"], minFreePercent: 95 } } },
  ]) {
    assert.equal(normalizeAdaptiveCompactSettings({ softCompaction }), undefined);
  }
});

test("checkpoint repack settings validate model and defaults", () => {
  assert.deepEqual(normalizeAdaptiveCompactSettings({})?.checkpointRepack, { enabled: false });
  assert.deepEqual(
    normalizeAdaptiveCompactSettings({
      checkpointRepack: {
        enabled: true,
        model: { provider: "opencode-go", model: "deepseek-v4.1-flash" },
      },
    })?.checkpointRepack,
    { enabled: true, model: { provider: "opencode-go", model: "deepseek-v4.1-flash" } },
  );
  for (const checkpointRepack of [
    null,
    [],
    { unknown: true },
    { enabled: "yes" },
    { enabled: true, model: null },
    { enabled: true, model: "other" },
  ]) {
    assert.equal(normalizeAdaptiveCompactSettings({ checkpointRepack }), undefined);
  }
});
