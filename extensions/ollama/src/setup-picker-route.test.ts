import { applyProviderAuthConfigPatch } from "openclaw/plugin-sdk/provider-auth";
import { requestBodyText, requestUrl } from "openclaw/plugin-sdk/test-env";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ensureOllamaModelPulled } from "./setup.js";
import { createLocalPrompter, createOllamaFetchMock } from "./setup.test-support.js";

afterEach(() => vi.unstubAllGlobals());

describe("Ollama picker routes", () => {
  it.each(["provider", "model"])(
    "downloads from the same daemon for a %s /v1 transport without copying native metadata",
    async (routeOwner) => {
      const baseUrl = "http://127.0.0.1:11434";
      const route = { api: "openai-completions" as const, baseUrl: `${baseUrl}/v1/` };
      const cfg = applyProviderAuthConfigPatch(
        {},
        {
          models: {
            providers: {
              ollama: {
                baseUrl,
                ...(routeOwner === "provider" ? route : {}),
                models: [{ id: "gemma4:latest", ...(routeOwner === "model" ? route : {}) }],
              },
            },
          },
        },
      );
      const before = structuredClone(cfg);
      const fetchMock = createOllamaFetchMock({ tags: [] });
      vi.stubGlobal("fetch", fetchMock);
      const prompter = createLocalPrompter({
        progress: () => ({ update: vi.fn(), stop: vi.fn() }),
      });
      await ensureOllamaModelPulled({ config: cfg, model: "ollama/gemma4", prompter });
      const pull = fetchMock.mock.calls.find(([url]) => requestUrl(url) === `${baseUrl}/api/pull`);
      expect(pull).toBeDefined();
      expect(JSON.parse(requestBodyText(pull?.[1]?.body))).toEqual({ model: "gemma4" });
      expect(cfg).toEqual(before);
    },
  );

  it("does not attempt a native download on a completions-only proxy", async () => {
    const baseUrl = "http://127.0.0.1:11434";
    const fetchMock = vi.fn<typeof fetch>(async () => new Response(null, { status: 404 }));
    vi.stubGlobal("fetch", fetchMock);
    await ensureOllamaModelPulled({
      config: {
        models: {
          providers: {
            ollama: { api: "openai-completions", baseUrl: `${baseUrl}/v1`, models: [] },
          },
        },
      },
      model: "ollama/gemma4",
      prompter: createLocalPrompter(),
    });
    expect(fetchMock.mock.calls.map(([url]) => requestUrl(url))).toEqual([`${baseUrl}/api/tags`]);
  });

  it.each([
    { provider: { api: "openai-completions" }, rows: [] },
    { provider: { api: "openai-completions" }, rows: [{ id: "gemma4:latest" }] },
    { provider: {}, rows: [{ id: "gemma4:latest", api: "openai-completions" }] },
    { provider: {}, rows: [{ id: "gemma4:latest", baseUrl: "http://127.0.0.1:11435" }] },
    {
      provider: { api: "openai-completions", baseUrl: "http://127.0.0.1:11434/v1" },
      rows: [{ id: "gemma4:latest", baseUrl: "http://127.0.0.1:11434/other/v1" }],
    },
  ])("does not contact the picker daemon for a different route: %j", async ({ provider, rows }) => {
    const cfg = applyProviderAuthConfigPatch(
      {},
      {
        models: {
          providers: {
            ollama: { baseUrl: "http://127.0.0.1:11434", ...provider, models: rows },
          },
        },
      },
    );
    const fetchMock = createOllamaFetchMock({ tags: [] });
    vi.stubGlobal("fetch", fetchMock);
    const prompter = createLocalPrompter({
      progress: () => ({ update: vi.fn(), stop: vi.fn() }),
    });
    await ensureOllamaModelPulled({ config: cfg, model: "ollama/gemma4", prompter });
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
