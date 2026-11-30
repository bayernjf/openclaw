import { expectDefined } from "openclaw/plugin-sdk/expect-runtime";
import type { ProviderAuthMethod, ProviderPlugin } from "openclaw/plugin-sdk/plugin-entry";
import {
  findNormalizedProviderValue,
  type OpenClawConfig,
} from "openclaw/plugin-sdk/provider-auth";
import { readProviderJsonObjectResponse } from "openclaw/plugin-sdk/provider-http";
import type { ModelDefinitionConfig } from "openclaw/plugin-sdk/provider-model-shared";
import { applyAgentDefaultModelPrimary } from "openclaw/plugin-sdk/provider-onboard";
import type { RuntimeEnv } from "openclaw/plugin-sdk/runtime";
import { WizardCancelledError, type WizardPrompter } from "openclaw/plugin-sdk/setup";
import { fetchWithSsrFGuard } from "openclaw/plugin-sdk/ssrf-runtime";
import {
  isHostedOllamaCloud,
  OLLAMA_CLOUD_DEFAULT_MODELS,
  OLLAMA_DEFAULT_BASE_URL,
  OLLAMA_DEFAULT_MODEL,
  resolveOllamaCloudDefaultModel,
  resolveOllamaSetupDefaultBaseUrl,
} from "./defaults.js";
import { OLLAMA_DEFAULT_API_KEY } from "./discovery-shared.js";
import { getOllamaLatestDedupeKey } from "./model-id.js";
import { readProviderBaseUrl } from "./provider-base-url.js";
import {
  buildOllamaBaseUrlSsrFPolicy,
  buildOllamaProvider,
  buildOllamaModelDefinition,
  capLocalOllamaModelContext,
  capLocalOllamaProviderContext,
  enrichOllamaModelsWithContext,
  fetchOllamaModels,
  isOllamaCloudModel,
  isOllamaEmbeddingOnlyModel,
  isOllamaRemoteModel,
  mergeOllamaModelShowInfo,
  queryOllamaModelShowInfo,
  resolveOllamaApiBase,
  type OllamaModelWithContext,
  type OllamaTagModel,
} from "./provider-models.js";
import {
  buildOllamaModelsConfig,
  findAvailableOllamaModelName,
  inspectOllamaModelsForSetup,
  mergeUniqueModelNames,
  normalizeOllamaModelName,
  scanOllamaModelsForSetup,
  selectAppGuidedOllamaModelFromDiscovery,
} from "./setup-model-selection.js";
import { pullOllamaModel, pullOllamaModelNonInteractive } from "./setup-pull.js";

export { buildOllamaProvider, resolveOllamaSetupDefaultBaseUrl };

const OLLAMA_SUGGESTED_MODELS_LOCAL = [OLLAMA_DEFAULT_MODEL];
const OLLAMA_SUGGESTED_MODELS_LOCAL_CLOUD = OLLAMA_CLOUD_DEFAULT_MODELS.map(
  (model) => `${model.id}:cloud`,
);
const OLLAMA_RECOMMENDED_TOOLS_MODEL = "gemma4:e4b";
const OLLAMA_RECOMMENDED_TOOLS_MODEL_SIZE = "about 9.6 GB";
const OLLAMA_HOSTED_BASE_URL_MESSAGE =
  "ollama.com is served by the Ollama Cloud provider. Choose Ollama Cloud during setup, or run `openclaw onboard --auth-choice ollama-cloud`.";

type OllamaSetupOptions = {
  customBaseUrl?: string;
  customModelId?: string;
};

// Hosted ollama.com access is the separate `ollama-cloud` auth choice.
type OllamaInteractiveMode = "cloud-local" | "local-only";

function buildOllamaUnreachableLines(baseUrl: string, retry: boolean): string[] {
  return [
    `Ollama could not be reached at ${baseUrl}.`,
    "Start or restart the Ollama server for this address.",
    "If Ollama is not installed on that machine, download it at https://ollama.com/download",
    ...(retry ? ["", "Continue when it is running. OpenClaw will retry this address."] : []),
  ];
}

function buildOllamaCloudSigninLines(signinUrl?: string): string[] {
  return [
    "Cloud models on this Ollama host need `ollama signin`.",
    signinUrl ?? "Run `ollama signin` on the configured Ollama host.",
    "",
    "Continuing with local models only for now.",
  ];
}

export const OLLAMA_CLOUD_AUTH_UNAVAILABLE =
  "Ollama could not verify cloud sign-in. Try again later.";

type OllamaCloudAuth =
  | { status: "signed-in" | "unavailable" }
  | { status: "signed-out"; signinUrl?: string };

export async function checkOllamaCloudAuth(
  baseUrl: string,
  signal?: AbortSignal,
): Promise<OllamaCloudAuth> {
  try {
    const apiBase = resolveOllamaApiBase(baseUrl);
    const { response, release } = await fetchWithSsrFGuard({
      url: `${apiBase}/api/me`,
      init: {
        method: "POST",
      },
      // Guard-owned timeoutMs also bounds DNS/proxy preflight; init.signal does not.
      timeoutMs: 5000,
      policy: buildOllamaBaseUrlSsrFPolicy(apiBase),
      auditContext: "ollama-setup.me",
      signal,
    });
    try {
      if (response.status === 401) {
        // The status confirms sign-out even when the optional sign-in URL cannot be read.
        const data = await readProviderJsonObjectResponse(response, "ollama.cloud-auth").catch(
          () => undefined,
        );
        return {
          status: "signed-out",
          signinUrl: typeof data?.signin_url === "string" ? data.signin_url : undefined,
        };
      }
      return { status: response.ok ? "signed-in" : "unavailable" };
    } finally {
      // Capture can retain a cloned tee branch, so cancellation must not delay
      // the guard's bounded dispatcher release.
      void response.body?.cancel().catch(() => undefined);
      await release();
    }
  } catch {
    signal?.throwIfAborted();
    return { status: "unavailable" };
  }
}

function configuredOllamaProvider(config: OpenClawConfig) {
  const providers = config.models?.providers;
  return providers?.ollama ?? findNormalizedProviderValue(providers, "ollama");
}

type SetupModel = Pick<ModelDefinitionConfig, "id" | "name"> & Partial<ModelDefinitionConfig>;

function resolveOllamaSetupRoute(
  row: SetupModel | undefined,
  baseUrl: string,
  providerApi: SetupModel["api"] = "ollama",
) {
  const routeUrl = row?.baseUrl ?? baseUrl;
  if (resolveOllamaApiBase(routeUrl) !== resolveOllamaApiBase(baseUrl)) {
    return undefined;
  }
  const api = row?.api ?? providerApi;
  return api === "ollama" || (api === "openai-completions" && /\/v1\/*$/i.test(routeUrl))
    ? api
    : undefined;
}

/** A suggestion is just a name. Only the selected route's metadata can fill its source row. */
function fillOllamaSetupModel(
  row: SetupModel,
  baseUrl: string,
  discovered: OllamaModelWithContext | undefined,
  providerMaxTokens?: number,
): SetupModel {
  const id = discovered?.name ?? row.id;
  const remote = isOllamaRemoteModel(discovered ?? { name: id });
  const cloud = remote ? resolveOllamaCloudDefaultModel(id) : undefined;
  if (!discovered && !cloud) {
    return row;
  }
  const contextWindow = row.contextWindow ?? discovered?.contextWindow ?? cloud?.contextWindow;
  const { contextTokens, maxTokens, cost, compat, input, reasoning, thinkingLevelMap } =
    capLocalOllamaModelContext(
      buildOllamaModelDefinition(id, contextWindow, discovered?.capabilities, {
        ...discovered,
        remote,
      }),
      baseUrl,
    );
  const knownCapabilities = discovered?.capabilities !== undefined || cloud !== undefined;
  return {
    ...(contextWindow !== undefined
      ? {
          contextWindow,
          ...(contextTokens !== undefined ? { contextTokens } : {}),
          ...(providerMaxTokens === undefined && (row.contextTokens === undefined || cloud)
            ? { maxTokens }
            : {}),
        }
      : {}),
    ...(knownCapabilities ? { input } : {}),
    ...(knownCapabilities || thinkingLevelMap || reasoning ? { reasoning } : {}),
    ...(thinkingLevelMap ? { thinkingLevelMap } : {}),
    ...row,
    cost: { ...cost, ...row.cost },
    ...(compat && (knownCapabilities || discovered?.showInspectionFailed)
      ? { compat: { ...compat, ...row.compat } }
      : {}),
  };
}

function buildSetupOllamaProvider(
  baseUrl: string,
  modelNames: string[],
  discoveredModelsByName: Map<string, OllamaModelWithContext>,
) {
  return capLocalOllamaProviderContext({
    baseUrl,
    api: "ollama",
    apiKey: OLLAMA_DEFAULT_API_KEY,
    models: buildOllamaModelsConfig(modelNames, discoveredModelsByName),
  });
}

async function promptForOllamaBaseUrl(
  prompter: WizardPrompter,
  env: NodeJS.ProcessEnv = process.env,
): Promise<string> {
  const defaultBaseUrl = resolveOllamaSetupDefaultBaseUrl(env);
  const baseUrlRaw = await prompter.text({
    message: "Ollama base URL",
    // Prefilling the default makes typed input append to it; hint it and use it for blank input.
    placeholder: defaultBaseUrl,
    validate: (value) =>
      isHostedOllamaCloud(value.trim()) ? OLLAMA_HOSTED_BASE_URL_MESSAGE : undefined,
  });
  return resolveOllamaApiBase((baseUrlRaw.trim() || defaultBaseUrl).replace(/\/+$/, ""));
}

async function inspectPulledOllamaModel(baseUrl: string, name: string, signal?: AbortSignal) {
  const { inspected, inspectionFailures } = await inspectOllamaModelsForSetup(
    baseUrl,
    [{ name }],
    signal,
  );
  if (inspectionFailures.length) {
    throw new WizardCancelledError(
      `Failed to verify pulled Ollama model: ${inspectionFailures[0]}`,
    );
  }
  return expectDefined(inspected[0], "pulled Ollama setup model");
}

export async function promptAndConfigureOllama(params: {
  cfg: OpenClawConfig;
  env?: NodeJS.ProcessEnv;
  prompter: WizardPrompter;
  signal?: AbortSignal;
}) {
  const mode = (await params.prompter.select({
    message: "Ollama mode",
    options: [
      {
        value: "cloud-local",
        label: "Cloud + Local",
        hint: "Route cloud and local models through your Ollama host",
      },
      { value: "local-only", label: "Local only", hint: "Local models only" },
    ],
  })) as OllamaInteractiveMode;
  const { cfg, prompter, env, signal } = params;
  const baseUrl = await promptForOllamaBaseUrl(prompter, env);
  let listing = await fetchOllamaModels(baseUrl, { signal });
  if (!listing.reachable) {
    await prompter.note(buildOllamaUnreachableLines(baseUrl, true).join("\n"), "Ollama");
    const shouldRetry = await prompter.confirm({
      message: "Retry this Ollama address now?",
      initialValue: true,
    });
    if (!shouldRetry) {
      throw new WizardCancelledError("Ollama setup cancelled");
    }
    signal?.throwIfAborted();
    listing = await fetchOllamaModels(baseUrl, { signal });
    if (!listing.reachable) {
      throw new WizardCancelledError(`Ollama is still not reachable at ${baseUrl}`);
    }
  }

  const cloudAuth =
    mode === "cloud-local" ? await checkOllamaCloudAuth(baseUrl, signal) : undefined;
  signal?.throwIfAborted();
  if (cloudAuth?.status === "signed-out") {
    await prompter.note(
      buildOllamaCloudSigninLines(cloudAuth.signinUrl).join("\n"),
      "Ollama Cloud + Local",
    );
  }
  const localOnly = mode === "local-only" || cloudAuth?.status === "signed-out";
  const models: OllamaTagModel[] = [];
  // Keep excluded names so suggestions cannot reintroduce a remote tag via its :latest alias.
  const excludedRemoteNames: string[] = [];
  for (const model of listing.models) {
    if (localOnly && isOllamaRemoteModel(model)) {
      excludedRemoteNames.push(model.name);
    } else {
      models.push(model);
    }
  }
  const { inspectedModels, discoveredModelsByName, inspectionFailures, hasToolsCapableModel } =
    await scanOllamaModelsForSetup({ baseUrl, models, inspectTools: true, signal });

  if (inspectionFailures.length > 0) {
    await prompter.note(
      [
        "Some installed models could not be inspected and were skipped:",
        ...inspectionFailures.slice(0, 5).map((line) => `- ${line}`),
        ...(inspectionFailures.length > 5 ? [`…and ${inspectionFailures.length - 5} more`] : []),
      ].join("\n"),
      "Ollama",
    );
  }
  let discoveredModelNames = models.map((model) => model.name);
  // A pull offer is only meaningful when inspection actually worked: if every
  // scan failed we cannot know what is installed, so recommending a multi-GB
  // download would be guesswork against a misbehaving server.
  const inspectionUsable =
    inspectedModels.length === 0 || inspectionFailures.length < inspectedModels.length;
  if (!hasToolsCapableModel && inspectionUsable) {
    const shouldPullRecommended = await prompter.confirm({
      message: `No tools-capable Ollama model is installed. Pull ${OLLAMA_RECOMMENDED_TOOLS_MODEL} (${OLLAMA_RECOMMENDED_TOOLS_MODEL_SIZE})?`,
      initialValue: false,
    });
    if (shouldPullRecommended) {
      if (!(await pullOllamaModel(baseUrl, OLLAMA_RECOMMENDED_TOOLS_MODEL, prompter, signal))) {
        throw new WizardCancelledError("Failed to download recommended Ollama model");
      }
      signal?.throwIfAborted();
      const recommendedModel = await inspectPulledOllamaModel(
        baseUrl,
        OLLAMA_RECOMMENDED_TOOLS_MODEL,
        signal,
      );
      discoveredModelsByName.set(recommendedModel.name, recommendedModel);
      discoveredModelNames = mergeUniqueModelNames(discoveredModelNames, [
        OLLAMA_RECOMMENDED_TOOLS_MODEL,
      ]);
    }
  }
  const suggestedModelNames =
    cloudAuth?.status === "signed-in"
      ? mergeUniqueModelNames(OLLAMA_SUGGESTED_MODELS_LOCAL, OLLAMA_SUGGESTED_MODELS_LOCAL_CLOUD)
      : OLLAMA_SUGGESTED_MODELS_LOCAL.filter(
          (name) => !findAvailableOllamaModelName(name, excludedRemoteNames),
        );
  const cloudDefaultModelId = suggestedModelNames.find(isOllamaCloudModel);
  const defaultModelId =
    selectAppGuidedOllamaModelFromDiscovery(discoveredModelsByName.values()) ?? cloudDefaultModelId;

  const previous = configuredOllamaProvider(cfg);
  const byId = new Map(previous?.models?.map((row) => [row.id, row]));
  // Reuse an authored spelling on the same host. Across hosts the auth merge retains
  // distinct literal IDs, so a :latest pin must not migrate onto a newly generated row.
  const byAlias = new Map(
    resolveOllamaApiBase(readProviderBaseUrl(previous)) === baseUrl
      ? previous?.models?.map((row) => [getOllamaLatestDedupeKey(row.id), row])
      : [],
  );
  const modelRows = mergeUniqueModelNames(suggestedModelNames, discoveredModelNames).flatMap(
    (id) => {
      const discovered = discoveredModelsByName.get(id);
      if (discovered && isOllamaEmbeddingOnlyModel(discovered)) {
        return [];
      }
      const row = byId.get(id) ?? byAlias.get(getOllamaLatestDedupeKey(id)) ?? { id, name: id };
      return [
        resolveOllamaSetupRoute(row, baseUrl) === "ollama"
          ? fillOllamaSetupModel(row, baseUrl, discovered, previous?.maxTokens)
          : row,
      ];
    },
  );
  const config = {
    models: {
      mode: cfg.models?.mode ?? ("merge" as const),
      providers: {
        ollama: {
          api: "ollama" as const,
          apiKey: OLLAMA_DEFAULT_API_KEY,
          baseUrl,
          models: modelRows,
        },
      },
    },
  };
  const defaultRow =
    defaultModelId &&
    findAvailableOllamaModelName(
      defaultModelId,
      modelRows.map((row) => row.id),
    );
  return {
    ...(defaultRow ? { defaultModel: `ollama/${defaultRow}` } : {}),
    config,
  };
}

/** Checks existing host models without pulling or mutating state before reset. */
export async function validateOllamaNonInteractive(
  ctx: Parameters<NonNullable<ProviderAuthMethod["validateNonInteractive"]>>[0],
): Promise<boolean> {
  const configuredBaseUrl =
    typeof ctx.opts.customBaseUrl === "string" ? ctx.opts.customBaseUrl.trim() : undefined;
  const baseUrl = resolveOllamaApiBase(configuredBaseUrl || resolveOllamaSetupDefaultBaseUrl());
  if (isHostedOllamaCloud(baseUrl)) {
    throw new Error(OLLAMA_HOSTED_BASE_URL_MESSAGE);
  }
  const discovery = await fetchOllamaModels(baseUrl);
  if (!discovery.reachable) {
    throw new Error(
      `Ollama could not be reached at ${baseUrl}.\nDownload it at https://ollama.com/download`,
    );
  }

  const requestedModel = normalizeOllamaModelName(
    typeof ctx.opts.customModelId === "string" ? ctx.opts.customModelId : undefined,
  );
  const availableModelNames = discovery.models.map((model) => model.name);
  if (requestedModel && isOllamaCloudModel(requestedModel)) {
    const cloudAuth = await checkOllamaCloudAuth(baseUrl);
    if (cloudAuth.status === "unavailable") {
      throw new Error(OLLAMA_CLOUD_AUTH_UNAVAILABLE);
    }
    if (cloudAuth.status === "signed-out") {
      throw new Error(
        `Cloud models on this Ollama host need \`ollama signin\`.\n${
          cloudAuth.signinUrl ?? "Run `ollama signin` on the configured Ollama host."
        }`,
      );
    }
    // A catalog row alone does not prove a cloud model still exists.
    const showInfo = await queryOllamaModelShowInfo(baseUrl, requestedModel);
    if (typeof showInfo.contextWindow !== "number" && (showInfo.capabilities?.length ?? 0) === 0) {
      throw new Error(
        `Ollama model ${requestedModel} was not found at ${baseUrl}.\nAvailable models: ${
          availableModelNames.join(", ") || "(none)"
        }`,
      );
    }
    return true;
  }
  if (availableModelNames.length === 0) {
    throw new Error(
      `No Ollama models are available at ${baseUrl}.\nPull a model first, then re-run setup.`,
    );
  }
  if (requestedModel) {
    const availableName = findAvailableOllamaModelName(requestedModel, availableModelNames);
    if (!availableName) {
      throw new Error(
        `Ollama model ${requestedModel} was not found at ${baseUrl}.\nAvailable models: ${availableModelNames.join(", ")}`,
      );
    }
    const listedModel = discovery.models.find((model) => model.name === availableName);
    const inspectedModel = await queryOllamaModelShowInfo(baseUrl, availableName);
    if (
      isOllamaEmbeddingOnlyModel({
        name: availableName,
        capabilities: inspectedModel.capabilities ?? listedModel?.capabilities,
      })
    ) {
      throw new Error(
        `Ollama model ${availableName} only supports embeddings. Choose a chat model instead.`,
      );
    }
  } else if (discovery.models.every(isOllamaEmbeddingOnlyModel)) {
    throw new Error(
      `No Ollama chat models are available at ${baseUrl}.\nPull a chat model first, then re-run setup.`,
    );
  }
  return true;
}

export async function configureOllamaNonInteractive(params: {
  nextConfig: OpenClawConfig;
  opts: OllamaSetupOptions;
  runtime: RuntimeEnv;
  agentDir?: string;
}): Promise<OpenClawConfig> {
  const baseUrl = resolveOllamaApiBase(
    (params.opts.customBaseUrl?.trim() || resolveOllamaSetupDefaultBaseUrl()).replace(/\/+$/, ""),
  );
  if (isHostedOllamaCloud(baseUrl)) {
    throw new Error(OLLAMA_HOSTED_BASE_URL_MESSAGE);
  }
  const { reachable, models } = await fetchOllamaModels(baseUrl);
  if (!reachable) {
    throw new Error(buildOllamaUnreachableLines(baseUrl, false).join("\n"));
  }

  const { discoveredModelsByName } = await scanOllamaModelsForSetup({ baseUrl, models });
  const explicitModel = normalizeOllamaModelName(params.opts.customModelId);
  const modelNames = models.map((model) => model.name);
  // Configured local models are advertised as available, so suggested models
  // belong in the inventory only when Ollama actually reports them as installed.
  const orderedModelNames = mergeUniqueModelNames(
    OLLAMA_SUGGESTED_MODELS_LOCAL.filter(
      (modelName) => findAvailableOllamaModelName(modelName, modelNames) !== undefined,
    ),
    modelNames,
  );

  const requestedDefaultModelId =
    explicitModel ??
    selectAppGuidedOllamaModelFromDiscovery(discoveredModelsByName.values()) ??
    expectDefined(OLLAMA_SUGGESTED_MODELS_LOCAL[0], "default suggested Ollama model");
  const availableModelNames = new Set(modelNames);
  const availableDefaultModelId = findAvailableOllamaModelName(
    requestedDefaultModelId,
    availableModelNames,
  );
  const requestedCloudModel = isOllamaCloudModel(requestedDefaultModelId);
  let pulledRequestedModel = false;

  if (requestedCloudModel) {
    availableModelNames.add(requestedDefaultModelId);
  } else if (!availableDefaultModelId) {
    pulledRequestedModel = await pullOllamaModelNonInteractive(
      baseUrl,
      requestedDefaultModelId,
      params.runtime,
    );
    if (pulledRequestedModel) {
      availableModelNames.add(requestedDefaultModelId);
    }
  }

  let allModelNames = orderedModelNames;
  let defaultModelId = availableDefaultModelId ?? requestedDefaultModelId;
  if (
    (pulledRequestedModel || requestedCloudModel) &&
    !allModelNames.includes(requestedDefaultModelId)
  ) {
    allModelNames = [...allModelNames, requestedDefaultModelId];
  }

  const inspectAvailableModel = async (name: string): Promise<OllamaModelWithContext> => {
    const model =
      discoveredModelsByName.get(name) ??
      expectDefined(
        (
          await enrichOllamaModelsWithContext(baseUrl, [
            models.find((candidate) => candidate.name === name) ?? { name },
          ])
        )[0],
        "selected Ollama setup model",
      );
    // Older daemons may not know an unlisted Cloud tag. Keep its setup defaults on failure.
    if (!model.showInspectionFailed || !requestedCloudModel || availableDefaultModelId) {
      discoveredModelsByName.set(name, model);
    }
    return model;
  };

  if (!findAvailableOllamaModelName(defaultModelId, availableModelNames)) {
    let fallbackModelId: string | undefined;
    for (const name of allModelNames) {
      const availableName = findAvailableOllamaModelName(name, availableModelNames);
      // Fallbacks beyond the initial scan must be inspected before becoming the chat default.
      if (
        availableName &&
        !isOllamaEmbeddingOnlyModel(await inspectAvailableModel(availableName))
      ) {
        fallbackModelId = availableName;
        break;
      }
    }
    if (!fallbackModelId) {
      throw new Error(
        [
          `No Ollama chat models are available at ${baseUrl}.`,
          "Pull a chat model first, then re-run setup.",
        ].join("\n"),
      );
    }

    defaultModelId = fallbackModelId;
    params.runtime.log(
      `Ollama model ${requestedDefaultModelId} was not available; using ${defaultModelId} instead.`,
    );
  }

  if (isOllamaEmbeddingOnlyModel(await inspectAvailableModel(defaultModelId))) {
    throw new Error(
      `Ollama model ${defaultModelId} only supports embeddings. Choose a chat model instead.`,
    );
  }

  const cfg = params.nextConfig;
  const config: OpenClawConfig = {
    ...cfg,
    models: {
      ...cfg.models,
      mode: cfg.models?.mode ?? "merge",
      providers: {
        ...cfg.models?.providers,
        ollama: buildSetupOllamaProvider(baseUrl, allModelNames, discoveredModelsByName),
      },
    },
  };
  params.runtime.log(`Default Ollama model: ${defaultModelId}`);
  return applyAgentDefaultModelPrimary(config, `ollama/${defaultModelId}`);
}

export async function ensureOllamaModelPulled(
  params: Parameters<NonNullable<ProviderPlugin["onModelSelected"]>>[0],
): Promise<void> {
  if (!params.model.startsWith("ollama/")) {
    return;
  }
  const provider = configuredOllamaProvider(params.config);
  const baseUrl = readProviderBaseUrl(provider) ?? OLLAMA_DEFAULT_BASE_URL;
  const modelName = params.model.slice("ollama/".length);
  if (isOllamaCloudModel(modelName)) {
    return;
  }
  const modelKey = getOllamaLatestDedupeKey(modelName);
  const rows = provider?.models ?? [];
  const row =
    rows.find((entry) => entry.id === modelName) ??
    rows.find((entry) => getOllamaLatestDedupeKey(entry.id) === modelKey);
  const route = resolveOllamaSetupRoute(row, baseUrl, provider?.api);
  if (!route) {
    return;
  }
  // A completions-only proxy may not expose Ollama's management API. Only pull after a valid inventory.
  const inventory =
    route === "openai-completions"
      ? await fetchOllamaModels(baseUrl, { discoveryMode: "strict" }).catch(() => undefined)
      : await fetchOllamaModels(baseUrl);
  if (!inventory) {
    return;
  }
  const installed = inventory.models.find(
    (entry) => getOllamaLatestDedupeKey(entry.name) === modelKey,
  );
  if (installed && (!row || route === "openai-completions")) {
    return;
  }
  if (!installed && !(await pullOllamaModel(baseUrl, modelName, params.prompter))) {
    throw new WizardCancelledError("Failed to download selected Ollama model");
  }
  if (route === "openai-completions") {
    return;
  }
  const model = installed
    ? mergeOllamaModelShowInfo(installed, await queryOllamaModelShowInfo(baseUrl, installed.name))
    : await inspectPulledOllamaModel(baseUrl, modelName);
  if (isOllamaEmbeddingOnlyModel(model)) {
    throw new WizardCancelledError(
      `Ollama model ${modelName} only supports embeddings. Choose a chat model instead.`,
    );
  }
  if (row) {
    Object.assign(row, fillOllamaSetupModel(row, baseUrl, model, provider?.maxTokens));
  }
}
