import { createDeferred } from "openclaw/plugin-sdk/extension-shared";
import { applyProviderAuthConfigPatch } from "openclaw/plugin-sdk/provider-auth";
import type { WizardPrompter } from "openclaw/plugin-sdk/setup";
import { jsonResponse, requestBodyText, requestUrl } from "openclaw/plugin-sdk/test-env";
import { oversizedJsonResponse } from "openclaw/plugin-sdk/test-fixtures";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { buildOllamaModelDefinition } from "./provider-models.js";
import { ensureOllamaModelPulled, promptAndConfigureOllama } from "./setup.js";
import { checkOllamaCloudAuth, validateOllamaNonInteractive } from "./setup.runtime.js";
import {
  configureInteractive,
  createLocalPrompter,
  createOllamaFetchMock,
  startNonInteractive,
} from "./setup.test-support.js";

const fetchWithSsrFGuardMock = vi.hoisted(() =>
  vi.fn(async (params: { url: string; init?: RequestInit; signal?: AbortSignal }) => ({
    response: await globalThis.fetch(params.url, {
      ...params.init,
      ...(params.signal ? { signal: params.signal } : {}),
    }),
    finalUrl: params.url,
    release: async () => {},
  })),
);

vi.mock("openclaw/plugin-sdk/ssrf-runtime", async (importOriginal) => {
  const actual = await importOriginal<typeof import("openclaw/plugin-sdk/ssrf-runtime")>();
  return {
    ...actual,
    fetchWithSsrFGuard: (...args: Parameters<typeof actual.fetchWithSsrFGuard>) =>
      fetchWithSsrFGuardMock(...args),
  };
});

function mockCallArg(mock: { mock: { calls: unknown[][] } }, index = 0, argIndex = 0) {
  return mock.mock.calls.at(index)?.at(argIndex);
}

function abortReasonAsError(signal: AbortSignal): Error {
  return signal.reason instanceof Error
    ? signal.reason
    : new Error("Request aborted", { cause: signal.reason });
}

function createDefaultOllamaConfig(primary: string) {
  return {
    agents: { defaults: { model: { primary } } },
    models: { providers: { ollama: { baseUrl: "http://127.0.0.1:11434", models: [] } } },
  };
}

function ensurePulled(model: string, prompter: WizardPrompter) {
  return ensureOllamaModelPulled({ config: createDefaultOllamaConfig(model), model, prompter });
}

function pendingResponse(signal: AbortSignal | null | undefined, message: string) {
  return new Promise<Response>((_resolve, reject) => {
    if (!signal) {
      reject(new Error(message));
      return;
    }
    signal.addEventListener("abort", () => reject(abortReasonAsError(signal)), { once: true });
  });
}

describe("ollama setup", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
    fetchWithSsrFGuardMock.mockClear();
  });

  it("Docker setup hints the host Ollama endpoint and uses it for blank input", async () => {
    vi.stubEnv("OPENCLAW_DOCKER_SETUP", "1");
    const text = vi.fn().mockResolvedValueOnce("");
    const { result, fetchMock } = await configureInteractive({ tags: ["llama3:8b"] }, { text });

    const baseUrlPrompt = mockCallArg(text) as {
      initialValue?: string;
      placeholder?: string;
      validate: (value: string) => string | undefined;
    };
    expect(baseUrlPrompt.initialValue).toBeUndefined();
    expect(baseUrlPrompt).toMatchObject({
      message: "Ollama base URL",
      placeholder: "http://host.docker.internal:11434",
    });
    expect(baseUrlPrompt.validate("https://ollama.com")).toContain("--auth-choice ollama-cloud");
    expect(mockCallArg(fetchMock)).toBe("http://host.docker.internal:11434/api/tags");
    expect(result.config.models?.providers?.ollama?.baseUrl).toBe(
      "http://host.docker.internal:11434",
    );
  });

  it("reports the configured host when the retry is still unreachable", async () => {
    const prompter = createLocalPrompter();
    prompter.confirm = vi.fn().mockResolvedValueOnce(true);
    const fetchMock = createOllamaFetchMock({ tagsError: new Error("down") });
    vi.stubGlobal("fetch", fetchMock);

    await expect(promptAndConfigureOllama({ cfg: {}, prompter })).rejects.toThrow(
      "Ollama is still not reachable at http://127.0.0.1:11434",
    );

    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it.each([
    { alias: "team-alias", ids: ["gemma4", "llama3:8b"] },
    { alias: "gemma4:latest", ids: ["llama3:8b"] },
  ])("excludes $alias when the host is signed out", async ({ alias, ids }) => {
    const { result, prompter } = await configureInteractive(
      {
        tagModels: [
          { name: "llama3:8b", size: 4_000_000_000 },
          { name: "gpt-oss:120b-cloud", size: 307 },
          { name: alias, remote_model: "gpt-oss:120b", size: 307 },
        ],
        showResponse: () =>
          Response.json({
            capabilities: ["tools"],
            model_info: { "llama.context_length": 32_768 },
          }),
        meResponse: new Response(JSON.stringify({ signin_url: "https://ollama.com/signin" }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        }),
      },
      { select: vi.fn().mockResolvedValueOnce("cloud-local") },
    );

    expect(result.config.models?.providers?.ollama?.models?.map((m) => m.id)).toEqual(ids);
    expect(result.defaultModel).toBe("ollama/llama3:8b");
    expect(prompter.note).toHaveBeenCalledWith(
      expect.stringContaining("https://ollama.com/signin"),
      "Ollama Cloud + Local",
    );
  });

  it.each(["HTTP 503", "connection error"])(
    "keeps listed models without adding cloud suggestions after a %s account check",
    async (failure) => {
      const { result, prompter } = await configureInteractive(
        {
          tagModels: [
            { name: "gpt-oss:120b-cloud", size: 307 },
            { name: "qwen3:0.6b", size: 522_653_767 },
          ],
          show: { "gpt-oss:120b-cloud": 131_072, "qwen3:0.6b": 40_960 },
          fallbackResponse: () => {
            if (failure === "connection error") {
              throw new Error("connection reset");
            }
            return Response.json({ error: "account unavailable" }, { status: 503 });
          },
        },
        { select: vi.fn().mockResolvedValueOnce("cloud-local") },
      );

      expect(result.config.models?.providers?.ollama?.models?.map(({ id }) => id)).toEqual([
        "gemma4",
        "gpt-oss:120b-cloud",
        "qwen3:0.6b",
      ]);
      expect(result.defaultModel).toBe("ollama/gpt-oss:120b-cloud");
      expect(prompter.note).not.toHaveBeenCalledWith(
        expect.stringContaining("ollama signin"),
        expect.anything(),
      );
    },
  );

  it("offers and streams a recommended pull when no installed model supports tools", async () => {
    const progress = { update: vi.fn(), stop: vi.fn() };
    const { result, prompter, fetchMock } = await configureInteractive(
      {
        tags: ["llama3:8b"],
        show: { "gemma4:e4b": 131072 },
        capabilities: {
          "llama3:8b": ["generate"],
          "gemma4:e4b": ["tools"],
        },
        pullResponse: new Response(
          [
            '{"status":"pulling sha256:12345678","total":100,"completed":50}',
            '{"status":"pulling sha256:12345678","total":100,"completed":100}',
            '{"status":"success"}',
            "",
          ].join("\n"),
          { status: 200 },
        ),
      },
      {
        confirm: vi.fn().mockResolvedValueOnce(true),
        progress: vi.fn(() => progress),
      },
    );

    expect(prompter.confirm).toHaveBeenCalledOnce();
    expect(prompter.confirm).toHaveBeenCalledWith(expect.objectContaining({ initialValue: false }));
    const pullCall = fetchMock.mock.calls.find((call) => requestUrl(call[0]).endsWith("/api/pull"));
    expect(pullCall).toBeDefined();
    expect(JSON.parse(requestBodyText(pullCall?.[1]?.body))).toEqual({ model: "gemma4:e4b" });
    expect(progress.update).toHaveBeenCalledWith("Downloading gemma4:e4b - pulling part - 50%");
    expect(progress.stop).toHaveBeenCalledWith("Downloaded gemma4:e4b");
    expect(
      result.config.models?.providers?.ollama?.models?.find((model) => model.id === "gemma4:e4b"),
    ).toMatchObject({
      contextWindow: 131072,
      compat: { supportsTools: true },
    });
    expect(result.defaultModel).toBe("ollama/gemma4:e4b");
  });

  it("saves image input for a picker download after declining the recommended model", async () => {
    const { result, prompter, fetchMock } = await configureInteractive(
      {
        tags: ["llama3:8b"],
        show: { gemma4: 131072 },
        capabilities: { "llama3:8b": ["generate"], gemma4: ["completion", "vision", "thinking"] },
      },
      {
        confirm: vi.fn().mockResolvedValueOnce(false),
        progress: () => ({ update: vi.fn(), stop: vi.fn() }),
      },
    );

    expect(prompter.confirm).toHaveBeenCalledOnce();
    expect(fetchMock.mock.calls.map((call) => requestUrl(call[0]))).not.toContain(
      "http://127.0.0.1:11434/api/pull",
    );
    const draft = applyProviderAuthConfigPatch({}, result.config);
    const row = draft.models?.providers?.ollama?.models.find((model) => model.id === "gemma4");
    expect(row).toEqual({ id: "gemma4", name: "gemma4" });
    if (!row) {
      throw new Error("missing picker model");
    }
    row.contextTokens = 8192;
    await ensureOllamaModelPulled({
      config: draft,
      model: "ollama/gemma4",
      prompter,
    });
    expect(row).toMatchObject({
      input: ["text", "image"],
      reasoning: true,
      contextWindow: 131072,
      contextTokens: 8192,
      compat: { supportsTools: false },
    });
  });

  it.each(["provider setup", "picker"])(
    "fills omitted metadata without replacing authored fields during %s",
    async (flow) => {
      const id = "gemma4:latest";
      const authored = {
        id,
        name: "My Gemma",
        input: ["text"] as ["text"],
        cost: {
          input: 2,
          output: 0,
          tieredPricing: [{ range: [0], input: 4, output: 0, cacheRead: 1, cacheWrite: 0 }],
        },
        compat: { supportsUsageInStreaming: false },
      };
      const cfg = applyProviderAuthConfigPatch(
        {},
        {
          models: {
            providers: {
              ollama: { baseUrl: "http://127.0.0.1:11434", maxTokens: 937, models: [authored] },
            },
          },
        },
      );
      vi.stubGlobal(
        "fetch",
        createOllamaFetchMock({
          tags: [id],
          showResponse: () =>
            jsonResponse({
              model_info: { "gemma.context_length": 32768, "general.parameter_count": 4000000000 },
              capabilities: [
                "completion",
                "vision",
                "thinking",
                ...(flow === "picker" ? [] : ["tools"]),
              ],
              thinking: { values: [false, true] },
            }),
        }),
      );
      const prompter = createLocalPrompter();
      const draft =
        flow === "provider setup"
          ? applyProviderAuthConfigPatch(
              cfg,
              (await promptAndConfigureOllama({ cfg, prompter })).config,
            )
          : cfg;
      if (flow === "picker") {
        await ensureOllamaModelPulled({ config: draft, model: "ollama/gemma4", prompter });
      }
      const rows = draft.models?.providers?.ollama?.models;
      expect(rows).toMatchObject([
        {
          ...authored,
          reasoning: true,
          contextWindow: 32768,
          contextTokens: 32768,
          cost: { ...authored.cost, cacheRead: 0, cacheWrite: 0 },
          compat: { supportsTools: flow !== "picker", supportsUsageInStreaming: false },
          thinkingLevelMap: { off: "false", low: "true" },
        },
      ]);
      expect(rows?.[0]).not.toHaveProperty("parameterCount");
      expect(rows?.[0]).not.toHaveProperty("maxTokens");
    },
  );

  it("caps local context from the authored window when the daemon omits it", async () => {
    const id = "gemma4";
    const row = { id, name: id, contextWindow: 65536 };
    const cfg = applyProviderAuthConfigPatch(
      {},
      { models: { providers: { ollama: { baseUrl: "http://127.0.0.1:11434", models: [row] } } } },
    );
    vi.stubGlobal("fetch", createOllamaFetchMock({ tags: [id] }));
    const { config } = await promptAndConfigureOllama({ cfg, prompter: createLocalPrompter() });
    expect(config.models.providers.ollama.models).toMatchObject([{ ...row, contextTokens: 32768 }]);
  });

  it("fills missing cloud metadata from a catalog entry, not a tag suffix", async () => {
    const unknown = "custom:cloud";
    const { result } = await configureInteractive(
      { tags: [unknown], capabilities: {} },
      { select: vi.fn().mockResolvedValueOnce("cloud-local"), confirm: async () => false },
    );
    const rows = result.config.models.providers.ollama.models;
    const uncurated = rows.find((row) => row.id === unknown);
    expect(uncurated).toBeDefined();
    for (const field of ["reasoning", "input", "contextWindow", "maxTokens", "compat"]) {
      expect(uncurated).not.toHaveProperty(field);
    }
    expect(rows.find((row) => row.id === "minimax-m3:cloud")).toMatchObject({
      reasoning: true,
      input: ["text", "image"],
      contextWindow: 524288,
      maxTokens: 131072,
      compat: { supportsTools: true },
    });
  });

  it.each([false, true])(
    "preserves a pinned image row after a picker download (rerun setup: %s)",
    async (rerunSetup) => {
      const pinned = {
        ...buildOllamaModelDefinition("gemma4:latest", 8192, ["completion", "vision"]),
        name: "My model",
        contextTokens: 4096,
      };
      const config = {
        models: {
          providers: {
            ollama: { baseUrl: "http://127.0.0.1:11434", models: [structuredClone(pinned)] },
          },
        },
      };
      const prompter = createLocalPrompter({
        confirm: async () => false,
        progress: () => ({ update: vi.fn(), stop: vi.fn() }),
      });
      const fetchMock = createOllamaFetchMock({
        tags: [],
        capabilities: { [pinned.id]: ["completion"] },
      });
      vi.stubGlobal("fetch", fetchMock);
      const draft = rerunSetup
        ? applyProviderAuthConfigPatch(
            config,
            (await promptAndConfigureOllama({ cfg: config, prompter })).config,
          )
        : config;
      await ensureOllamaModelPulled({
        config: draft,
        model: `ollama/${pinned.id}`,
        prompter,
      });
      expect(fetchMock.mock.calls.map((call) => requestUrl(call[0]))).toContain(
        "http://127.0.0.1:11434/api/pull",
      );
      expect(draft.models?.providers?.ollama?.models).toEqual([pinned]);
    },
  );

  it("enriches the selected row on a new host, not a retained alias from the old host", async () => {
    const oldHost = "http://127.0.0.1:11436";
    const oldRow = buildOllamaModelDefinition("gemma4:latest", 8192, ["completion"]);
    const cfg = { models: { providers: { Ollama: { baseUrl: oldHost, models: [oldRow] } } } };
    const prompter = createLocalPrompter({
      confirm: async () => false,
      progress: () => ({ update: vi.fn(), stop: vi.fn() }),
    });
    vi.stubGlobal(
      "fetch",
      createOllamaFetchMock({ tags: [], capabilities: { gemma4: ["completion", "vision"] } }),
    );
    const { config } = await promptAndConfigureOllama({ cfg, prompter });
    const draft = applyProviderAuthConfigPatch(cfg, config);
    await ensureOllamaModelPulled({
      config: draft,
      model: "ollama/gemma4",
      prompter,
    });
    expect(
      draft.models?.providers?.ollama?.models?.find((row) => row.id === "gemma4")?.input,
    ).toEqual(["text", "image"]);
    expect(
      draft.models?.providers?.ollama?.models?.find((row) => row.id === oldRow.id)?.input,
    ).toEqual(["text"]);
  });

  it.each<{ id: string; input: Array<"text" | "image">; capabilities: string[] }>([
    { id: "smollm2:135m", input: ["text", "image"], capabilities: ["completion"] },
    { id: "qwen2.5vl:3b", input: ["text"], capabilities: ["completion", "vision"] },
  ])(
    "keeps the authored input of a retained $id after switching hosts and pulling",
    async (test) => {
      const baseUrl = "http://127.0.0.1:11436";
      const pinned = { id: test.id, name: "My chat model", contextTokens: 4096, input: test.input };
      const cfg = applyProviderAuthConfigPatch(
        {},
        { models: { providers: { ollama: { baseUrl, models: [pinned] } } } },
      );
      const prompter = createLocalPrompter({
        confirm: async () => false,
        progress: () => ({ update: vi.fn(), stop: vi.fn() }),
      });
      vi.stubGlobal(
        "fetch",
        createOllamaFetchMock({ tags: [], capabilities: { [test.id]: test.capabilities } }),
      );
      const setup = await promptAndConfigureOllama({ cfg, prompter });
      expect(setup.config.models?.providers?.ollama?.models.map((row) => row.id)).toEqual([
        "gemma4",
      ]);
      const draft = applyProviderAuthConfigPatch(cfg, setup.config);
      await ensureOllamaModelPulled({
        config: draft,
        model: `ollama/${test.id}`,
        prompter,
      });
      expect(
        draft.models?.providers?.ollama?.models.find((row) => row.id === test.id),
      ).toMatchObject(pinned);
    },
  );

  it.each([
    { installed: true, configureProvider: true },
    { installed: false, configureProvider: true },
    { installed: true, configureProvider: false },
    { installed: false, configureProvider: false },
  ])(
    "inherits vision for a configured row without input (installed: $installed, provider setup: $configureProvider)",
    async ({ installed, configureProvider }) => {
      const baseUrl = "http://127.0.0.1:11434";
      const id = "gemma4:latest";
      const row = { id, name: "My Gemma", contextTokens: 4096 };
      const cfg = applyProviderAuthConfigPatch(
        {},
        { models: { providers: { ollama: { baseUrl, models: [row] } } } },
      );
      const prompter = createLocalPrompter({
        confirm: async () => false,
        progress: () => ({ update: vi.fn(), stop: vi.fn() }),
      });
      vi.stubGlobal(
        "fetch",
        createOllamaFetchMock({
          tags: installed ? [id] : [],
          capabilities: { [id]: ["completion", "vision", "tools"] },
        }),
      );
      const draft = configureProvider
        ? applyProviderAuthConfigPatch(
            cfg,
            (await promptAndConfigureOllama({ cfg, prompter })).config,
          )
        : cfg;
      await ensureOllamaModelPulled({
        config: draft,
        model: `ollama/${id}`,
        prompter,
      });
      expect(draft.models?.providers?.ollama?.models).toMatchObject([
        { ...row, input: ["text", "image"] },
      ]);
    },
  );

  it("does not fill an override from a different Ollama endpoint", async () => {
    const id = "gemma4:latest";
    const row = { id, name: "Other host", baseUrl: "http://127.0.0.1:11435" };
    const cfg = applyProviderAuthConfigPatch(
      {},
      {
        models: { providers: { ollama: { baseUrl: "http://127.0.0.1:11434", models: [row] } } },
      },
    );
    vi.stubGlobal(
      "fetch",
      createOllamaFetchMock({
        tags: [id],
        show: { [id]: 32768 },
        capabilities: { [id]: ["completion", "tools", "thinking", "vision"] },
      }),
    );
    const prompter = createLocalPrompter();
    const draft = applyProviderAuthConfigPatch(
      cfg,
      (await promptAndConfigureOllama({ cfg, prompter })).config,
    );
    await ensureOllamaModelPulled({ config: draft, model: `ollama/${id}`, prompter });
    expect(draft.models?.providers?.ollama?.models).toEqual([row]);
  });

  it("recommends the configured spelling of a discovered latest tag", async () => {
    const cfg = {
      models: {
        providers: {
          ollama: {
            baseUrl: "http://127.0.0.1:11434",
            models: [buildOllamaModelDefinition("gemma4", 32768, ["completion"])],
          },
        },
      },
    };
    vi.stubGlobal(
      "fetch",
      createOllamaFetchMock({
        tags: ["gemma4:latest"],
        show: { "gemma4:latest": 65536 },
        capabilities: { "gemma4:latest": ["tools", "completion", "vision"] },
      }),
    );
    const result = await promptAndConfigureOllama({ cfg, prompter: createLocalPrompter() });
    expect(result.defaultModel).toBe("ollama/gemma4");
    expect(
      applyProviderAuthConfigPatch(cfg, result.config).models?.providers?.ollama?.models,
    ).toEqual([{ ...cfg.models.providers.ollama.models[0], contextTokens: 32768 }]);
  });

  it("skips a broken model and continues setup when one inspection fails", async () => {
    const prompter = createLocalPrompter({ confirm: vi.fn() });
    const baseFetch = createOllamaFetchMock({
      tags: ["broken:20b", "gemma4:e4b"],
      capabilities: { "gemma4:e4b": ["tools"] },
    });
    const fetchMock = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      if (requestUrl(input).endsWith("/api/show")) {
        const body = typeof init?.body === "string" ? JSON.parse(init.body) : {};
        if (body.model === "broken:20b") {
          return new Response("boom", { status: 500 });
        }
      }
      return await baseFetch(input, init);
    });
    vi.stubGlobal("fetch", fetchMock);

    const result = await promptAndConfigureOllama({ cfg: {}, prompter });

    expect(prompter.confirm).not.toHaveBeenCalled();
    expect(prompter.note).toHaveBeenCalledWith(expect.stringContaining("broken:20b"), "Ollama");
    expect(
      result.config.models?.providers?.ollama?.models?.find((model) => model.id === "gemma4:e4b"),
    ).toMatchObject({ compat: { supportsTools: true } });
    expect(
      result.config.models?.providers?.ollama?.models?.find((model) => model.id === "broken:20b"),
    ).toMatchObject({ compat: { supportsTools: false } });
  });

  it("checks all installed Ollama models before offering a recommended pull", async () => {
    const tags = Array.from({ length: 201 }, (_, index) => `model-${index}`);
    const capabilities = Object.fromEntries(
      tags.map((name, index) => [name, index === 200 ? ["tools"] : ["generate"]]),
    );
    const { result, prompter } = await configureInteractive(
      { tags, capabilities },
      { confirm: vi.fn() },
    );

    expect(prompter.confirm).not.toHaveBeenCalled();
    expect(
      result.config.models?.providers?.ollama?.models?.find((model) => model.id === "model-200"),
    ).toMatchObject({ compat: { supportsTools: true } });
  });

  it("aborts the exhaustive tools-capability scan with the setup session", async () => {
    const controller = new AbortController();
    const prompter = createLocalPrompter({ confirm: vi.fn() });
    const tags = Array.from({ length: 201 }, (_, index) => `model-${index}`);
    const capabilities = Object.fromEntries(tags.map((name) => [name, ["generate"]]));
    const baseFetch = createOllamaFetchMock({ tags, capabilities });
    const scanStarted = createDeferred<void>();
    const fetchMock = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const body = init?.body ? (JSON.parse(requestBodyText(init.body)) as { model?: string }) : {};
      if (!requestUrl(input).endsWith("/api/show") || body.model !== "model-200") {
        return await baseFetch(input, init);
      }
      scanStarted.resolve();
      return await pendingResponse(init?.signal, "expected tools scan abort signal");
    });
    vi.stubGlobal("fetch", fetchMock);

    const setup = promptAndConfigureOllama({ cfg: {}, prompter, signal: controller.signal });
    await scanStarted.promise;
    controller.abort();

    await expect(setup).rejects.toMatchObject({ name: "AbortError" });
    expect(prompter.confirm).not.toHaveBeenCalled();
  });

  it("aborts a recommended Ollama pull when the setup session is cancelled", async () => {
    const controller = new AbortController();
    const progress = { update: vi.fn(), stop: vi.fn() };
    const prompter = createLocalPrompter({
      confirm: vi.fn().mockResolvedValueOnce(true),
      progress: vi.fn(() => progress),
    });
    const baseFetch = createOllamaFetchMock({
      tags: ["llama3:8b"],
      capabilities: { "llama3:8b": ["generate"] },
    });
    const pullStarted = createDeferred<void>();
    const fetchMock = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      if (!requestUrl(input).endsWith("/api/pull")) {
        return await baseFetch(input, init);
      }
      pullStarted.resolve();
      return await pendingResponse(init?.signal, "expected pull abort signal");
    });
    vi.stubGlobal("fetch", fetchMock);

    const setup = promptAndConfigureOllama({ cfg: {}, prompter, signal: controller.signal });
    await pullStarted.promise;
    controller.abort();

    await expect(setup).rejects.toThrow("Failed to download recommended Ollama model");
    expect(progress.stop).toHaveBeenCalledWith(expect.stringContaining("Failed to download"));
  });

  describe("ensureOllamaModelPulled", () => {
    it.each([
      { provider: { api: "openai-completions" }, rows: [] },
      { provider: { api: "openai-completions" }, rows: [{ id: "gemma4:latest" }] },
      { provider: {}, rows: [{ id: "gemma4:latest", api: "openai-completions" }] },
      { provider: {}, rows: [{ id: "gemma4:latest", baseUrl: "http://127.0.0.1:11435" }] },
    ])(
      "does not contact the picker daemon for a different route: %j",
      async ({ provider, rows }) => {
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
      },
    );

    describe("pull timers", () => {
      beforeEach(() => {
        vi.useFakeTimers();
      });
      afterEach(() => {
        vi.useRealTimers();
      });

      function startPull(fetchMock: ReturnType<typeof createOllamaFetchMock>) {
        const progress = { update: vi.fn(), stop: vi.fn() };
        const prompter = { progress: vi.fn(() => progress) } as unknown as WizardPrompter;
        vi.stubGlobal("fetch", fetchMock);
        return { progress, fetchMock, run: () => ensurePulled("ollama/gemma4", prompter) };
      }

      it("pulls model when not available locally", async () => {
        const { fetchMock, run } = startPull(
          createOllamaFetchMock({
            tags: ["llama3:8b"],
            pullResponse: new Response('{"status":"success"}\n', { status: 200 }),
          }),
        );
        await run();
        expect(fetchMock).toHaveBeenCalledTimes(3);
        expect(mockCallArg(fetchMock, 1)).toContain("/api/pull");
        const pullInit = mockCallArg(fetchMock, 1, 1) as RequestInit | undefined;
        expect(pullInit?.signal).toBeInstanceOf(AbortSignal);
        expect(pullInit?.signal?.aborted).toBe(false);
        await vi.advanceTimersByTimeAsync(30_000);
        expect(pullInit?.signal?.aborted).toBe(false);
      });

      it("fails stalled model pull streams after an idle timeout", async () => {
        const { progress, fetchMock, run } = startPull(
          vi.fn(async (input: string | URL | Request) => {
            const url = requestUrl(input);
            if (url.endsWith("/api/tags")) {
              return jsonResponse({ models: [] });
            }
            if (url.endsWith("/api/pull")) {
              return new Response(new ReadableStream<Uint8Array>(), { status: 200 });
            }
            throw new Error(`Unexpected fetch: ${url}`);
          }),
        );
        const pullPromise = run().catch((err: unknown) => err);
        await vi.waitFor(() => expect(mockCallArg(fetchMock, 1)).toContain("/api/pull"));
        await vi.advanceTimersByTimeAsync(300_000);
        const pullError = await pullPromise;
        expect(pullError).toBeInstanceOf(Error);
        expect((pullError as Error).name).toBe("WizardCancelledError");
        expect((pullError as Error).message).toBe("Failed to download selected Ollama model");
        expect(progress.stop).toHaveBeenCalledWith(
          "Failed to download gemma4: Ollama pull stalled: no data received for 300s",
        );
      });
    });

    it("skips pull when an untagged model is available as latest", async () => {
      const prompter = {} as unknown as WizardPrompter;

      const fetchMock = createOllamaFetchMock({ tags: ["gemma4:latest"] });
      vi.stubGlobal("fetch", fetchMock);

      await ensureOllamaModelPulled({
        config: createDefaultOllamaConfig("ollama/gemma4"),
        model: "ollama/Gemma4",
        prompter,
      });

      expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it("skips pull for cloud models", async () => {
      const prompter = {} as unknown as WizardPrompter;
      const fetchMock = vi.fn();
      vi.stubGlobal("fetch", fetchMock);

      await ensurePulled("ollama/kimi-k2.5:cloud", prompter);

      expect(fetchMock).not.toHaveBeenCalled();
    });

    it("skips when model is not an ollama model", async () => {
      const prompter = {} as unknown as WizardPrompter;
      const fetchMock = vi.fn();
      vi.stubGlobal("fetch", fetchMock);

      await ensureOllamaModelPulled({
        config: {
          agents: { defaults: { model: { primary: "openai/gpt-4o" } } },
        },
        model: "openai/gpt-4o",
        prompter,
      });

      expect(fetchMock).not.toHaveBeenCalled();
    });
  });

  it("keeps ollama.com out of the local provider in non-interactive setup", async () => {
    const { fetchMock, configure } = startNonInteractive({ tags: ["kimi-k3"] });

    await expect(
      configure({ customBaseUrl: "https://ollama.com", customModelId: "kimi-k3" }),
    ).rejects.toThrow("--auth-choice ollama-cloud");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("normalizes ollama/ prefix in non-interactive custom model download", async () => {
    const { fetchMock, configure } = startNonInteractive({
      tags: [],
      show: { "llama3.2:latest": 16_384 },
      capabilities: { "llama3.2:latest": ["completion", "tools", "vision", "thinking"] },
      pullResponse: new Response('{"status":"success"}\n', { status: 200 }),
    });
    const result = await configure({ customModelId: "  OLLAMA/llama3.2:latest  " });

    const pullRequest = mockCallArg(fetchMock, 1, 1) as RequestInit | undefined;
    expect(JSON.parse(requestBodyText(pullRequest?.body))).toEqual({ model: "llama3.2:latest" });
    expect(result.agents?.defaults?.model).toEqual({ primary: "ollama/llama3.2:latest" });
    expect(result.models?.providers?.ollama?.models).toEqual([
      expect.objectContaining({
        id: "llama3.2:latest",
        input: ["text", "image"],
        reasoning: true,
        contextWindow: 16_384,
        contextTokens: 16_384,
        compat: expect.objectContaining({ supportsTools: true }),
      }),
    ]);
  });

  it.each([
    { modelId: "gemma4:cloud", capabilities: ["vision", "tools"], input: ["text", "image"] },
    { modelId: "kimi-k3:cloud", capabilities: ["tools"], input: ["text"] },
    { modelId: "kimi-k3:cloud", capabilities: undefined, input: ["text", "image"] },
    { modelId: "uncatalogued:cloud", capabilities: undefined, input: ["text"] },
  ])(
    "uses advertised or fallback input for unlisted $modelId ($capabilities)",
    async ({ modelId, capabilities, input }) => {
      const { fetchMock, configure } = startNonInteractive({
        tags: [],
        showResponse: (name) =>
          name === modelId && capabilities
            ? jsonResponse({ capabilities })
            : new Response(null, { status: 404 }),
      });
      const result = await configure({ customModelId: modelId });

      expect(result.models?.providers?.ollama?.models).toContainEqual(
        expect.objectContaining({
          id: modelId,
          input,
          compat: expect.objectContaining({ supportsTools: true }),
        }),
      );
      expect(result.agents?.defaults?.model).toEqual({ primary: `ollama/${modelId}` });
      expect(fetchMock.mock.calls.map(([url]) => new URL(requestUrl(url)).pathname)).toEqual([
        "/api/tags",
        "/api/show",
      ]);
    },
  );

  it("propagates unreachable guidance to the caller without exiting", async () => {
    const { configure, runtime, nextConfig } = startNonInteractive({
      tagsError: new Error("connect ECONNREFUSED"),
    });

    await expect(
      configure({ customBaseUrl: "http://127.0.0.1:11435", customModelId: "llama3.2:latest" }),
    ).rejects.toThrow(
      [
        "Ollama could not be reached at http://127.0.0.1:11435.",
        "Start or restart the Ollama server for this address.",
        "If Ollama is not installed on that machine, download it at https://ollama.com/download",
      ].join("\n"),
    );
    expect(runtime.error).not.toHaveBeenCalled();
    expect(runtime.exit).not.toHaveBeenCalled();
    expect(nextConfig).toEqual({});
  });
});

describe("checkOllamaCloudAuth", () => {
  afterEach(() => {
    fetchWithSsrFGuardMock.mockClear();
  });

  it("bounds oversized 401 body and cancels the stream", async () => {
    const oversized = oversizedJsonResponse({ chunkCount: 64, chunkSize: 1024 * 1024 });

    fetchWithSsrFGuardMock.mockResolvedValueOnce({
      response: new Response(oversized.response.body, {
        status: 401,
        headers: { "Content-Type": "application/json" },
      }),
      finalUrl: "https://ollama.com/api/me",
      release: async () => {},
    });

    await expect(checkOllamaCloudAuth("https://ollama.com")).resolves.toEqual({
      status: "signed-out",
      signinUrl: undefined,
    });

    expect(oversized.getReadCount()).toBeLessThan(64);
    expect(oversized.wasCanceled()).toBe(true);
  });
});

describe("Ollama non-interactive onboarding", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("requires verified cloud access before reset without telling an unverified host to sign in", async () => {
    const { runtime } = startNonInteractive({
      tags: ["kimi-k2.5:cloud"],
      meResponse: new Response(null, { status: 503 }),
    });
    await expect(
      validateOllamaNonInteractive({
        authChoice: "ollama",
        config: {},
        baseConfig: {},
        opts: { customModelId: "kimi-k2.5:cloud" },
        runtime,
        resolveApiKey: async () => null,
      }),
    ).rejects.toThrow("Ollama could not verify cloud sign-in. Try again later.");
  });

  it("rejects an explicitly selected embedding-only model despite advertised tools", async () => {
    const { configure, runtime, nextConfig } = startNonInteractive(
      {
        tags: ["embedding-model"],
        capabilities: { "embedding-model": ["embedding", "tools"] },
        fallbackCapabilities: true,
      },
      { agents: { defaults: { model: { primary: "ollama/qwen3:1.7b" } } } },
    );
    await expect(configure({ customModelId: "embedding-model" })).rejects.toThrow(
      "Ollama model embedding-model only supports embeddings. Choose a chat model instead.",
    );
    expect(nextConfig).toEqual({
      agents: { defaults: { model: { primary: "ollama/qwen3:1.7b" } } },
    });
    expect(runtime.exit).not.toHaveBeenCalled();
  });

  it("does not persist unavailable local models when the model pull ends before success", async () => {
    const { body, error } = {
      body: '{"status":"pulling manifest"}\n',
      error: "Failed to download missing-model: pull stream ended before success",
    };

    const { configure, runtime, nextConfig } = startNonInteractive({
      tags: [],
      pullResponse: new Response(body, { status: 200 }),
      fallbackCapabilities: true,
    });

    await expect(configure({ customModelId: "missing-model" })).rejects.toThrow(
      [
        "No Ollama chat models are available at http://127.0.0.1:11434.",
        "Pull a chat model first, then re-run setup.",
      ].join("\n"),
    );
    expect(runtime.error).toHaveBeenCalledWith(error);
    expect(runtime.log).not.toHaveBeenCalledWith("Downloaded missing-model");
    expect(runtime.exit).not.toHaveBeenCalled();
    expect(nextConfig).toEqual({});
  });

  it("handles embedding models before chat when a requested download fails", async () => {
    const embeddingNames = Array.from({ length: 201 }, (_, index) => `embedding-${index}`);
    const { configure, runtime } = startNonInteractive(
      {
        fallbackCapabilities: true,
        tags: [...embeddingNames, "qwen2.5-coder:7b"],
        capabilities: {
          ...Object.fromEntries(embeddingNames.map((name) => [name, ["embedding", "tools"]])),
          "qwen2.5-coder:7b": ["tools"],
        },
        pullResponse: new Response('{"error":"disk full"}\n', { status: 200 }),
      },
      {
        agents: {
          defaults: {
            model: {
              primary: "openai/gpt-5.6-luna",
              fallbacks: ["anthropic/claude-sonnet-4-6"],
            },
          },
        },
      },
    );
    const result = await configure({ customModelId: "missing-model" });
    expect(runtime.error).toHaveBeenCalledWith("Download failed: disk full");
    expect(result.agents?.defaults?.model).toEqual({
      primary: "ollama/qwen2.5-coder:7b",
      fallbacks: ["anthropic/claude-sonnet-4-6"],
    });
    expect(result.models?.providers?.ollama?.apiKey).toBe("ollama-local");
  });

  it("uses the smallest capable discovered model as the non-interactive default", async () => {
    const { fetchMock, configure } = startNonInteractive({
      fallbackCapabilities: true,
      tags: [],
      tagModels: [
        { name: "qwen3:4b-instruct", size: 2_497_293_803 },
        { name: "gemma4:latest", size: 9_608_350_718 },
        { name: "llama3.2:latest", size: 2_019_393_189 },
      ],
      show: {
        "qwen3:4b-instruct": 262_144,
        "gemma4:latest": 131_072,
        "llama3.2:latest": 131_072,
      },
      capabilities: {
        "qwen3:4b-instruct": ["completion", "tools", "thinking"],
        "gemma4:latest": ["completion", "tools", "thinking"],
        "llama3.2:latest": ["completion", "tools"],
      },
    });
    const result = await configure();

    expect(fetchMock.mock.calls.map((call) => requestUrl(call[0]))).not.toContain(
      "http://127.0.0.1:11434/api/pull",
    );
    expect(result.agents?.defaults?.model).toEqual({ primary: "ollama/llama3.2:latest" });
  });

  it("preserves the capabilities of an explicitly selected model beyond the discovery limit", async () => {
    const modelId = "gemma4:e2b";
    const { configure } = startNonInteractive({
      fallbackCapabilities: true,
      tags: [...Array.from({ length: 200 }, (_, index) => `other-${index}`), modelId],
      show: { [modelId]: 131_072 },
      capabilities: { [modelId]: ["completion", "tools", "vision", "thinking"] },
    });
    const result = await configure({ customModelId: modelId });

    expect(result.agents?.defaults?.model).toEqual({ primary: `ollama/${modelId}` });
    expect(
      result.models?.providers?.ollama?.models?.find((model) => model.id === modelId),
    ).toMatchObject({
      id: modelId,
      input: ["text", "image"],
      reasoning: true,
      contextWindow: 131_072,
      contextTokens: 32_768,
      compat: { supportsTools: true },
    });
  });
});
