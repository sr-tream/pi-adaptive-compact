import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Api, Model } from "@earendil-works/pi-ai";
import { getAgentDir } from "@earendil-works/pi-coding-agent";

export interface MediaModelEntry {
  video?: string[];
  audio?: string[];
  vfr?: boolean;
}

export interface MediaModelsConfig {
  maxBytes?: number;
  models?: Record<string, MediaModelEntry>;
}

export interface MediaCaps {
  image: boolean;
  video: string[];
  audio: string[];
  maxBytes: number;
  key: string;
}

const DEFAULT_MAX_BYTES = 4 * 1024 * 1024;

const AUDIO_MIME_EXT: Record<string, string> = {
  "audio/wav": "wav",
  "audio/x-wav": "wav",
  "audio/mpeg": "mp3",
  "audio/mp3": "mp3",
  "audio/ogg": "ogg",
  "audio/flac": "flac",
  "audio/mp4": "m4a",
  "audio/aac": "aac",
  "audio/opus": "opus",
};

export function loadMediaModelsConfig(
  path = join(getAgentDir(), "media-models.json"),
): MediaModelsConfig {
  try {
    const text = readFileSync(path, "utf8");
    const stripped = text
      .split("\n")
      .filter((line) => !/^\s*\/\//.test(line))
      .join("\n");
    const parsed = JSON.parse(stripped) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as MediaModelsConfig) : {};
  } catch {
    return {};
  }
}

function stringList(value: unknown): string[] {
  if (!Array.isArray(value) || !value.every((item): item is string => typeof item === "string")) return [];
  return [...value];
}

export function mediaCapsFor(model: Pick<Model<Api>, "provider" | "id" | "input"> | undefined, config: MediaModelsConfig): MediaCaps {
  const maxBytes =
    typeof config.maxBytes === "number" && Number.isSafeInteger(config.maxBytes) && config.maxBytes > 0
      ? config.maxBytes
      : DEFAULT_MAX_BYTES;
  if (!model) return { image: false, video: [], audio: [], maxBytes, key: "<no model>" };
  const image = model.input?.includes("image") ?? false;
  const models = config.models && typeof config.models === "object" ? config.models : undefined;
  const rawEntry = models?.[`${model.provider}/${model.id}`];
  const entry = rawEntry && typeof rawEntry === "object" ? rawEntry : undefined;
  return {
    image,
    video: image ? stringList(entry?.video) : [],
    audio: image ? stringList(entry?.audio) : [],
    maxBytes,
    key: `${model.provider}/${model.id}`,
  };
}

function parseDataUrlMime(url: string): string | undefined {
  if (!url.startsWith("data:")) return undefined;
  const end = url.indexOf(";");
  return end > 5 ? url.slice(5, end).toLowerCase() : undefined;
}

function omittedText(kind: string, reason: string): string {
  return `[${kind} attachment omitted: ${reason}]`;
}

function omittedAudioText(mime: string | undefined, caps: MediaCaps): string {
  const ext = mime ? AUDIO_MIME_EXT[mime] : undefined;
  return omittedText(
    "Audio",
    mime?.startsWith("audio/")
      ? caps.audio.length
        ? `format .${ext ?? "?"} not accepted by this model (accepted: ${caps.audio.join(", ")}); convert with ffmpeg`
        : "the active model cannot process audio input"
      : "invalid audio payload",
  );
}

function audioAllowed(mime: string | undefined, caps: MediaCaps): boolean {
  const ext = mime ? AUDIO_MIME_EXT[mime] : undefined;
  return !!mime?.startsWith("audio/") && caps.audio.length > 0 && !!ext && caps.audio.includes(ext);
}

function dataUrlSize(url: string): number {
  const comma = url.indexOf(",");
  if (comma < 0) return Number.POSITIVE_INFINITY;
  const data = url.slice(comma + 1);
  let bytes = Math.floor((data.length * 3) / 4);
  if (data.endsWith("==")) bytes -= 2;
  else if (data.endsWith("=")) bytes -= 1;
  return Math.max(0, bytes);
}

function audioWithinLimit(url: string, caps: MediaCaps): boolean {
  return dataUrlSize(url) <= caps.maxBytes;
}

function rewritePart(part: unknown, caps: MediaCaps): unknown {
  if (typeof part !== "object" || part === null) return part;
  const value = part as { type?: unknown; image_url?: unknown; audio_url?: unknown };
  if (value.type === "input_audio_omitted") {
    return { type: "input_text", text: omittedText("Audio", "the active model cannot process audio input") };
  }
  if (value.type === "input_audio") {
    const url = value.audio_url;
    if (typeof url !== "string") return { type: "input_text", text: omittedAudioText(undefined, caps) };
    const mime = parseDataUrlMime(url);
    if (audioAllowed(mime, caps) && audioWithinLimit(url, caps)) return part;
    if (audioAllowed(mime, caps)) {
      return {
        type: "input_text",
        text: omittedText("Audio", `attachment exceeds the ${caps.maxBytes} byte media limit`),
      };
    }
    return { type: "input_text", text: omittedAudioText(mime, caps) };
  }
  if (value.type !== "input_image" || typeof value.image_url !== "string") return part;
  const url = value.image_url;
  const mime = parseDataUrlMime(url);
  if (!mime) return part;

  if (mime.startsWith("audio/")) {
    if (audioAllowed(mime, caps) && audioWithinLimit(url, caps)) {
      return { type: "input_audio", audio_url: url };
    }
    if (audioAllowed(mime, caps)) {
      return {
        type: "input_text",
        text: omittedText("Audio", `attachment exceeds the ${caps.maxBytes} byte media limit`),
      };
    }
    return { type: "input_text", text: omittedAudioText(mime, caps) };
  }
  if (mime.startsWith("video/")) {
    return {
      type: "input_text",
      text: omittedText("Video", "the active provider does not accept video input"),
    };
  }
  return part;
}

function rewriteParts(parts: unknown[], caps: MediaCaps): { parts: unknown[]; changed: boolean } {
  let changed = false;
  const next = parts.map((part) => {
    const rewritten = rewritePart(part, caps);
    if (rewritten !== part) changed = true;
    return rewritten;
  });
  return { parts: changed ? next : parts, changed };
}

export function sanitizeResponsesMediaPayload<T>(
  payload: T,
  model: Pick<Model<Api>, "provider" | "id" | "input"> | undefined,
  config: MediaModelsConfig = loadMediaModelsConfig(),
): T | undefined {
  if (typeof payload !== "object" || payload === null) return undefined;
  const root = payload as Record<string, unknown>;
  if (!Array.isArray(root.input)) return undefined;
  const caps = mediaCapsFor(model, config);
  let changed = false;
  const input = root.input.map((item) => {
    if (typeof item !== "object" || item === null) return item;
    const entry = item as Record<string, unknown>;
    let nextEntry = entry;
    if (Array.isArray(entry.content)) {
      const result = rewriteParts(entry.content, caps);
      if (result.changed) {
        nextEntry = { ...nextEntry, content: result.parts };
        changed = true;
      }
    }
    if (Array.isArray(entry.output)) {
      const result = rewriteParts(entry.output, caps);
      if (result.changed) {
        nextEntry = nextEntry === entry ? { ...entry, output: result.parts } : { ...nextEntry, output: result.parts };
        changed = true;
      }
    }
    return nextEntry;
  });
  if (!changed) return undefined;
  root.input = input;
  return payload;
}
