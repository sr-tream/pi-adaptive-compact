import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Api, Model } from "@earendil-works/pi-ai";
import { test } from "vitest";
import {
  loadMediaModelsConfig,
  mediaCapsFor,
  sanitizeResponsesMediaPayload,
  type MediaModelsConfig,
} from "../src/media-payload.js";

function fixtureModel(overrides: Partial<Model<Api>> = {}): Model<Api> {
  return {
    id: "model",
    name: "Fixture model",
    provider: "fixture",
    api: "openai-responses",
    baseUrl: "https://fixture.invalid/v1",
    reasoning: false,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 100_000,
    maxTokens: 10_000,
    ...overrides,
  };
}

const config = { models: { "fixture/model": { audio: ["wav", "mp3"] } } };

test("rewrites audio input_image parts to native input_audio in content and output arrays", () => {
  const audioUrl = "data:audio/wav;base64,UklGRg==";
  const payload: any = {
    input: [
      {
        role: "user",
        content: [
          { type: "input_text", text: "listen" },
          { type: "input_image", detail: "auto", image_url: audioUrl },
        ],
      },
      {
        type: "function_call_output",
        call_id: "call",
        output: [{ type: "input_image", image_url: "data:audio/mpeg;base64,SUQz" }],
      },
    ],
  };
  const rewritten = sanitizeResponsesMediaPayload(payload, fixtureModel(), config);
  assert.equal(rewritten, payload);
  assert.deepEqual(payload.input[0]!.content[1], { type: "input_audio", audio_url: audioUrl });
  assert.deepEqual(payload.input[1]!.output[0], {
    type: "input_audio",
    audio_url: "data:audio/mpeg;base64,SUQz",
  });
  assert.equal(sanitizeResponsesMediaPayload(payload, fixtureModel(), config), undefined);
});

test("omits disallowed audio and video with placeholders, leaves images untouched", () => {
  const audioOgg = { type: "input_image", image_url: "data:audio/ogg;base64,T2dn" };
  const audioUnlisted = { type: "input_image", image_url: "data:audio/flac;base64,ZmxhYw==" };
  const video = { type: "input_image", image_url: "data:video/mp4;base64,AAAA" };
  const image = { type: "input_image", image_url: "data:image/png;base64,iVBORw==" };
  const payload: any = { input: [{ role: "user", content: [audioOgg, audioUnlisted, video, image] }] };
  sanitizeResponsesMediaPayload(payload, fixtureModel(), config);
  assert.equal(payload.input[0]!.content[0]!.type, "input_text");
  assert.match(payload.input[0]!.content[0]!.text, /format \.ogg not accepted/);
  assert.equal(payload.input[0]!.content[1]!.type, "input_text");
  assert.match(payload.input[0]!.content[1]!.text, /format \.flac not accepted/);
  assert.match(payload.input[0]!.content[2]!.text, /Video attachment omitted/);
  assert.deepEqual(payload.input[0]!.content[3], image);

  const unconfigured: any = {
    input: [{ role: "user", content: [{ type: "input_image", image_url: "data:audio/wav;base64,UklGRg==" }] }],
  };
  sanitizeResponsesMediaPayload(unconfigured, fixtureModel(), {});
  assert.match(unconfigured.input[0]!.content[0]!.text, /cannot process audio input/);

  const nonImageModel: any = {
    input: [{ role: "user", content: [{ type: "input_image", image_url: "data:audio/wav;base64,UklGRg==" }] }],
  };
  sanitizeResponsesMediaPayload(nonImageModel, fixtureModel({ input: ["text"] }), config);
  assert.match(nonImageModel.input[0]!.content[0]!.text, /cannot process audio input/);
});

test("loads line-comment media model config and resolves image-gated capabilities", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-media-config-"));
  try {
    const path = join(directory, "media-models.json");
    await writeFile(
      path,
      `${JSON.stringify({ models: { "fixture/model": { audio: ["wav"], video: ["mp4"] } } }, null, 2)
        .split("\n")
        .join("\n// comment\n")}\n// trailing comment\n`,
    );
    const loaded = loadMediaModelsConfig(path);
    assert.deepEqual(loaded.models?.["fixture/model"], { audio: ["wav"], video: ["mp4"] });
    assert.deepEqual(mediaCapsFor(fixtureModel(), loaded), {
      image: true,
      video: ["mp4"],
      audio: ["wav"],
      maxBytes: 4 * 1024 * 1024,
      key: "fixture/model",
    });
    assert.deepEqual(mediaCapsFor(fixtureModel({ input: ["text"] }), loaded), {
      image: false,
      video: [],
      audio: [],
      maxBytes: 4 * 1024 * 1024,
      key: "fixture/model",
    });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("revalidates existing input_audio parts against the active model and config", () => {
  const audioPart = { type: "input_audio", audio_url: "data:audio/wav;base64,UklGRg==" };
  const allowed: any = { input: [{ role: "user", content: [{ ...audioPart }] }] };
  assert.equal(sanitizeResponsesMediaPayload(allowed, fixtureModel(), config), undefined);
  assert.deepEqual(allowed.input[0]!.content[0], audioPart);

  const noImage: any = { input: [{ role: "user", content: [{ ...audioPart }] }] };
  sanitizeResponsesMediaPayload(noImage, fixtureModel({ input: ["text"] }), config);
  assert.equal(noImage.input[0]!.content[0]!.type, "input_text");
  assert.match(noImage.input[0]!.content[0]!.text, /cannot process audio input/);

  const unconfigured: any = { input: [{ role: "user", content: [{ ...audioPart }] }] };
  sanitizeResponsesMediaPayload(unconfigured, fixtureModel(), {});
  assert.match(unconfigured.input[0]!.content[0]!.text, /cannot process audio input/);

  const invalid: any = { input: [{ role: "user", content: [{ type: "input_audio", audio_url: "not-a-data-url" }] }] };
  sanitizeResponsesMediaPayload(invalid, fixtureModel(), config);
  assert.match(invalid.input[0]!.content[0]!.text, /invalid audio payload/);
});

test("malformed media config entries fail closed without throwing", () => {
  for (const badConfig of [
    { models: { "fixture/model": { audio: "mp3", video: 123 } } },
    { models: { "fixture/model": { audio: ["wav", 1] } } },
  ] as unknown as MediaModelsConfig[]) {
    const caps = mediaCapsFor(fixtureModel(), badConfig);
    assert.deepEqual(caps.audio, []);
    assert.deepEqual(caps.video, []);
    const payload: any = {
      input: [{ role: "user", content: [{ type: "input_image", image_url: "data:audio/wav;base64,UklGRg==" }] }],
    };
    assert.doesNotThrow(() => sanitizeResponsesMediaPayload(payload, fixtureModel(), badConfig));
    assert.equal(payload.input[0]!.content[0]!.type, "input_text");
    assert.match(payload.input[0]!.content[0]!.text, /cannot process audio input/);
  }
  const invalidMaxBytes = mediaCapsFor(fixtureModel(), {
    maxBytes: "huge",
    models: { "fixture/model": { audio: ["wav"] } },
  } as unknown as MediaModelsConfig);
  assert.equal(invalidMaxBytes.maxBytes, 4 * 1024 * 1024);
  assert.deepEqual(invalidMaxBytes.audio, ["wav"]);
});

test("enforces configured media size limit and normalizes input_audio_omitted", () => {
  const tooLarge: any = {
    input: [{ role: "user", content: [{ type: "input_image", image_url: "data:audio/wav;base64,UklGRg==" }] }],
  };
  sanitizeResponsesMediaPayload(tooLarge, fixtureModel(), { maxBytes: 1, models: { "fixture/model": { audio: ["wav"] } } });
  assert.equal(tooLarge.input[0]!.content[0]!.type, "input_text");
  assert.match(tooLarge.input[0]!.content[0]!.text, /exceeds the 1 byte media limit/);

  const omitted: any = { input: [{ role: "user", content: [{ type: "input_audio_omitted" }] }] };
  sanitizeResponsesMediaPayload(omitted, fixtureModel(), config);
  assert.equal(omitted.input[0]!.content[0]!.type, "input_text");
  assert.match(omitted.input[0]!.content[0]!.text, /cannot process audio input/);
});
