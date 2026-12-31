import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Api, Model, Provider } from "@earendil-works/pi-ai";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { test } from "vitest";
import { createMockContext, createMockPi } from "../../../test/support.js";
import { checkpointMarker, createCheckpointDetails, fallbackSummary } from "../src/checkpoint.js";
import { createAdaptiveCompactExtension } from "../src/adaptive-compact.js";
import { requestRemoteCompaction } from "../src/remote.js";
import {
  type AdaptiveCompactSettingsRuntime,
  type AdaptiveCompactSettingsState,
  DEFAULT_ADAPTIVE_COMPACT_SETTINGS,
} from "../src/settings.js";

async function openaiProvider(): Promise<Provider> {
  const module = (await import("@earendil-works/pi-ai/providers/openai")) as { openaiProvider(): Provider };
  return module.openaiProvider();
}

function compactResponse(output?: unknown[]) {
  return Response.json({
    id: "resp_compact_fixture",
    object: "response.compaction",
    created_at: 1,
    output: output ?? [{ id: "cmp_1", type: "compaction", encrypted_content: "opaque" }],
    usage: { input_tokens: 10, output_tokens: 2, total_tokens: 12 },
  });
}

test("Responses compaction rewrites audio image blocks before building the compact body", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-adaptive-compact-media-"));
  const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
  process.env.PI_CODING_AGENT_DIR = directory;
  try {
    await writeFile(
      join(directory, "media-models.json"),
      JSON.stringify({
        models: {
          "openai/audio-fixture": { audio: ["wav"] },
        },
      }),
    );
    const model: Model<Api> = {
      id: "audio-fixture",
      name: "Audio fixture",
      api: "openai-responses",
      provider: "openai",
      baseUrl: "https://api.openai.com/v1",
      reasoning: false,
      input: ["text", "image"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 100_000,
      maxTokens: 10_000,
    };
    const provider = await openaiProvider();
    let requestBody: Record<string, unknown> | undefined;
    const audioUrl = "data:audio/wav;base64,UklGRg==";
    await requestRemoteCompaction({
      provider,
      model,
      context: {
        systemPrompt: "system",
        messages: [
          {
            role: "toolResult",
            toolCallId: "call_audio",
            toolName: "read",
            content: [
              { type: "text", text: "Read audio file" },
              { type: "image", data: "UklGRg==", mimeType: "audio/wav" },
            ],
            isError: false,
            timestamp: 1,
          },
        ],
        tools: [],
      },
      protocol: "responses-compact",
      profile: "openai-responses-v1",
      apiKey: "fixture-key",
      signal: new AbortController().signal,
      maxRetries: 0,
      fetch: async (_input, init) => {
        requestBody = JSON.parse(String(init?.body));
        return compactResponse();
      },
    });
    const input = requestBody?.input as Array<Record<string, unknown>>;
    const serialized = JSON.stringify(input);
    assert.match(serialized, /"type":"input_audio"/);
    assert.match(serialized, /"audio_url":"data:audio\/wav;base64,UklGRg=="/);
    assert.equal(serialized.includes(`"type":"input_image","detail":"auto","image_url":"${audioUrl}"`), false);
  } finally {
    if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
    await rm(directory, { recursive: true, force: true });
  }
});

test("Responses Compact accepts retained input_audio content and keeps it in compacted output", async () => {
  const model: Model<Api> = {
    id: "audio-fixture",
    name: "Audio fixture",
    api: "openai-responses",
    provider: "openai",
    baseUrl: "https://api.openai.com/v1",
    reasoning: false,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 100_000,
    maxTokens: 10_000,
  };
  const provider = await openaiProvider();
  const retainedAudio = {
    role: "user",
    content: [
      { type: "input_text", text: "keep" },
      { type: "input_audio", audio_url: "data:audio/wav;base64,UklGRg==" },
    ],
  };
  const result = await requestRemoteCompaction({
    provider,
    model,
    context: {
      systemPrompt: "system",
      messages: [{ role: "user", content: [{ type: "text", text: "current" }], timestamp: 1 }],
      tools: [],
    },
    protocol: "responses-compact",
    profile: "openai-responses-v1",
    apiKey: "fixture-key",
    signal: new AbortController().signal,
    maxRetries: 0,
    fetch: async () =>
      compactResponse([retainedAudio, { id: "cmp_1", type: "compaction", encrypted_content: "opaque" }]),
  });
  assert.deepEqual(result.compactedOutput?.[0], retainedAudio);
});

test("ordinary Responses replay sanitizes audio from a legacy checkpoint replacement history", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-adaptive-compact-replay-"));
  const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
  process.env.PI_CODING_AGENT_DIR = directory;
  try {
    await writeFile(
      join(directory, "media-models.json"),
      JSON.stringify({ models: { "openai/audio-fixture": { audio: ["wav"] } } }),
    );
    const model: Model<Api> = {
      id: "audio-fixture",
      name: "Audio fixture",
      api: "openai-responses",
      provider: "openai",
      baseUrl: "https://api.openai.com/v1",
      reasoning: false,
      input: ["text", "image"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 100_000,
      maxTokens: 10_000,
    };
    const manager = SessionManager.inMemory();
    const oldId = manager.appendMessage({ role: "user", content: "Earlier", timestamp: 1 });
    const kept = { role: "user" as const, content: "Kept tail", timestamp: 2 };
    const keptId = manager.appendMessage(kept);
    const details = createCheckpointDetails({
      provider: model.provider,
      api: model.api,
      profile: "openai-responses-v1",
      modelId: model.id,
      protocol: "responses-compact",
      replacementHistory: [
        {
          role: "user",
          content: [
            { type: "input_text", text: "Retained legacy media" },
            { type: "input_image", image_url: "data:audio/wav;base64,UklGRg==" },
          ],
        },
        { type: "compaction", encrypted_content: "opaque" },
      ],
      keptMessages: [kept],
    });
    manager.appendCompaction(fallbackSummary(details.checkpointId), keptId, 100, details, true);
    assert.ok(oldId);
    const state: AdaptiveCompactSettingsState = {
      kind: "loaded",
      path: join(directory, "pi-adaptive-compact.json"),
      document: {},
      settings: { ...DEFAULT_ADAPTIVE_COMPACT_SETTINGS, protocol: "responses-compact" },
    };
    const settingsRuntime: AdaptiveCompactSettingsRuntime = {
      get: () => structuredClone(state),
      reload: async () => structuredClone(state),
      update: async () => structuredClone(state),
      flush: async () => {},
    };
    const mock = createMockPi();
    createAdaptiveCompactExtension({ settingsRuntime })(mock.pi);
    const context = createMockContext({ model, sessionManager: manager, hasUI: false });
    const marker = checkpointMarker(details.checkpointId);
    const payload = {
      model: model.id,
      input: [{ role: "user", content: [{ type: "input_text", text: marker }] }],
    };
    const replayed = (await mock.events.get("before_provider_request")?.[0](
      { type: "before_provider_request", payload },
      context.ctx,
    )) as { input: Array<{ content?: Array<Record<string, unknown>> }> };
    const serialized = JSON.stringify(replayed);
    assert.match(serialized, /"type":"input_audio"/);
    assert.match(serialized, /"audio_url":"data:audio\/wav;base64,UklGRg=="/);
    assert.equal(serialized.includes('"type":"input_image","image_url":"data:audio/wav;base64,UklGRg=="'), false);
  } finally {
    if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
    await rm(directory, { recursive: true, force: true });
  }
});
