// Copyright NEXTGGTECH. Elastic License 2.0.

import { getJson, isTransientRequestError, postJson } from './api.js';
import { t } from './i18n.js';
import { confirmDialog, textDialog } from '../ui/dialogs.js';
import { LLM_PARAMETER_OPTION_SETS } from './constants.js';
import { getEngineAdapter, getModelEndpoint, normalizeEngineValue } from '../engines/engine-registry.js';
import { isLocalHostname, normalizeAddressForParsing } from './utils.js';

// Engine manager.
// Create the runtime controller for engine selection, model loading, and presets.
export function createEngineManager(context, dependencies) {
  const { attachmentsUi, parametersUi } = dependencies;
  const { dom, state } = context;
  const LAST_MODEL_STORAGE_KEY = 'aslm.lastModelByEngine';
  let pendingPresetSync = null;
  let presetSyncRequest = Promise.resolve();
  let settingsWrites = Promise.resolve();
  let settingsWriteCount = 0;
  let settingsRead = null;
  let settingsRetryTimer = null;
  let modelInfoRetryTimer = null;
  let modelInfoRefreshTimer = null;
  let modelInfoRefreshedAt = 0;
  const MODEL_INFO_REFRESH_INTERVAL_MS = 24 * 60 * 60 * 1000;
  const LOCAL_MODEL_METADATA_KEYS = [
    'context_length',
    'output_token_limit',
    'supports_vision',
    'supports_audio_input',
    'supports_video_input',
    'supports_tool_calling',
    'supports_thinking',
    'supports_think_level',
    'think_param_name',
    'think_level_param_name',
    'think_level_options'
  ];
  let ollamaListRetryStartedAt = null;
  const ollamaStartupGraceMs = 15000;

  // Last-model persistence helpers.
  // Read the serialized map of last selected models by engine.
  function readLastModelMap() {
    try {
      const raw = window.localStorage.getItem(LAST_MODEL_STORAGE_KEY);
      if (!raw) {
        return {};
      }
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch (_error) {
      return {};
    }
  }

  // Persist one model as the latest selection for one engine.
  function rememberLastModel(engine, modelName) {
    const normalizedEngine = normalizeEngineValue(engine);
    const normalizedModel = String(modelName || '').trim();
    if (!normalizedEngine || !normalizedModel) {
      return;
    }

    const nextMap = readLastModelMap();
    nextMap[normalizedEngine] = normalizedModel;
    try {
      window.localStorage.setItem(LAST_MODEL_STORAGE_KEY, JSON.stringify(nextMap));
    } catch (_error) {
      // Ignore storage failures in privacy-restricted contexts.
    }
  }

  // Read the latest remembered model for one engine.
  function getRememberedLastModel(engine) {
    const normalizedEngine = normalizeEngineValue(engine);
    const modelMap = readLastModelMap();
    return String(modelMap[normalizedEngine] || '').trim();
  }

  // Active selection helpers.
  // Read the active engine in canonical form.
  function getActiveEngine() {
    return normalizeEngineValue(state.activeEngine);
  }

  // Read the currently selected model name.
  function getSelectedModelName() {
    return String(dom.$modelSelector.val() || '').trim();
  }

  // Resolve the active preset record from the preset state.
  function getActivePreset() {
    return (state.presetState.presets || []).find(function findPreset(preset) {
      return preset.id === state.presetState.activePresetId;
    }) || null;
  }


  // Capability state helpers.
  // Reset the thinking state to the default unsupported values.
  function resetThinkState() {
    state.thinkState.supported = false;
    state.thinkState.paramName = 'think';
    state.thinkState.toggleSupported = false;
    state.thinkState.enabled = true;
    state.thinkState.levelSupported = false;
    state.thinkState.levelParamName = 'think_level';
    state.thinkState.levelOptions = [];
    state.thinkState.level = '';
  }

  // Reset the preset UI and in-memory preset metadata.
  function resetPresetUi() {
    state.presetState = {
      engine: '',
      model: '',
      activePresetId: '',
      presets: []
    };
    dom.$presetSelector.empty().append('<option value="">Default</option>');
    dom.$presetGroup.detach();
    dom.$presetRenameBtn.prop('disabled', true);
    dom.$presetDeleteBtn.prop('disabled', true);
  }

  // Apply preset payload data to the preset selector controls.
  function applyPresetState(payload) {
    const activeEngine = getActiveEngine();
    if (!payload || !getEngineAdapter(activeEngine).supportsPresets || !getSelectedModelName()) {
      resetPresetUi();
      return;
    }

    state.presetState = {
      engine: activeEngine,
      model: payload.model || getSelectedModelName(),
      activePresetId: payload.active_preset_id || '',
      presets: Array.isArray(payload.presets) ? payload.presets : []
    };

    dom.$presetSelector.empty();
    state.presetState.presets.forEach(function appendPreset(preset) {
      const label = preset.is_default ? `${preset.name} (Default)` : preset.name;
      const $option = $('<option>').val(preset.id).text(label);
      if (preset.id === state.presetState.activePresetId) {
        $option.prop('selected', true);
      }
      dom.$presetSelector.append($option);
    });

    const activePreset = getActivePreset();
    const isDefaultPreset = !activePreset || !!activePreset.is_default;
    dom.$presetRenameBtn.prop('disabled', isDefaultPreset);
    dom.$presetDeleteBtn.prop('disabled', isDefaultPreset);
    if (!dom.$presetGroup.get(0).isConnected) {
      dom.$modelSettingsGroup.after(dom.$presetGroup);
    }
  }


  // Endpoint helpers.
  // Resolve the runtime setting key used for an engine address.
  function getEngineAddressKey(engine) {
    return getEngineAdapter(engine).addressKey || null;
  }

  // Read the saved engine address from runtime settings.
  function getEngineAddress(engine) {
    const key = getEngineAddressKey(engine);
    return key ? (state.runtimeSettings[key] || '') : '';
  }

  // Resolve the runtime setting key used for an engine API key.
  function getEngineApiKeyKey(engine) {
    const canonicalEngine = normalizeEngineValue(engine);
    const runtimeKeys = state.runtimeSettings.engine_api_key_keys || {};
    return runtimeKeys[canonicalEngine] || getEngineAdapter(canonicalEngine).apiKeyKey || null;
  }

  // Report whether the selected engine already has a stored API key.
  function hasStoredEngineApiKey(engine) {
    const canonicalEngine = normalizeEngineValue(engine);
    const engineApiKeys = state.runtimeSettings.engine_api_keys || {};
    if (typeof engineApiKeys[canonicalEngine] === 'boolean') {
      return engineApiKeys[canonicalEngine];
    }

    const legacyFlag = `has_${canonicalEngine.replace(/-/g, '_')}_api_key`;
    return !!state.runtimeSettings[legacyFlag];
  }

  // Report whether the configured LM Studio address points to a local host.
  function isLocalLmsAddress() {
    const address = normalizeAddressForParsing(getEngineAddress('lms'));
    if (!address) {
      return true;
    }

    try {
      return isLocalHostname(new URL(address).hostname);
    } catch (_error) {
      return true;
    }
  }

  // Update the address status badge text and state.
  function setEngineAddressStatus(text, status) {
    dom.$engineAddressStatus.text(text || '');
    dom.$engineAddressStatus.removeClass('is-pending is-error');

    if (status) {
      dom.$engineAddressStatus.addClass(`is-${status}`);
    }
  }

  // Update the API key status badge text and state.
  function setEngineApiKeyStatus(text, status) {
    dom.$engineApiKeyStatus.text(text || '');
    dom.$engineApiKeyStatus.removeClass('is-pending is-error');

    if (status) {
      dom.$engineApiKeyStatus.addClass(`is-${status}`);
    }
  }

  // Mount the password input only while an API key can be entered or replaced.
  function updateApiKeyInput(active) {
    if (active) {
      if (!dom.$engineApiKeyInput.parent().length) {
        dom.$engineApiKeyHint.before(dom.$engineApiKeyInput);
      }
    } else {
      dom.$engineApiKeyInput.val('').detach();
    }
  }

  // Mount the connection fields supported by the active engine with their effective values.
  function updateEngineAddressUi() {
    const adapter = getEngineAdapter(getActiveEngine());
    if (adapter.addressKey) {
      dom.$engineAddressInput.val(getEngineAddress(adapter.id));
      dom.$engineAddressHint.text(adapter.addressHint || t('settings.engineAddressHint'));
      setEngineAddressStatus('Saved', null);
      if (!dom.$engineAddressGroup.get(0).isConnected) {
        dom.$engineSettingsGroup.after(dom.$engineAddressGroup);
      }
    } else {
      dom.$engineAddressGroup.detach();
    }

    if (!getEngineApiKeyKey(adapter.id)) {
      dom.$engineApiKeyGroup.detach();
      dom.$engineApiKeyInput.val('');
      return;
    }

    // Engines that always need a key (e.g. Gemini) skip the on/off toggle and
    // keep the key field visible so it can always be entered or replaced.
    const hasStoredApiKey = hasStoredEngineApiKey(adapter.id);
    if (adapter.apiKeyRequired) {
      dom.$engineApiKeyToggleRow.detach();
    } else if (!dom.$engineApiKeyToggleRow.parent().length) {
      dom.$engineApiKeyLabel.after(dom.$engineApiKeyToggleRow);
    }
    const keyFieldActive = adapter.apiKeyRequired || hasStoredApiKey;
    dom.$engineApiKeyEnabled.prop('checked', keyFieldActive);
    dom.$engineApiKeyInput.val('');
    dom.$engineApiKeyInput.attr(
      'placeholder',
      hasStoredApiKey ? 'Stored API key. Enter a new one to replace it' : 'Enter a new API key'
    );
    updateApiKeyInput(keyFieldActive);
    setEngineApiKeyStatus(hasStoredApiKey ? 'On' : 'Off', null);
    if (!dom.$engineApiKeyGroup.get(0).isConnected) {
      dom.$modelSettingsGroup.before(dom.$engineApiKeyGroup);
    }
  }

  // Show the metadata editor button and manual-entry notice for the selected model.
  function updateModelMetadataButton() {
    const hasModel = Boolean(getSelectedModelName());
    const info = state.currentModelInfo;
    const contextLength = Number(info && info.context_length);
    const missingMetadata = Boolean(info) && (
      info.metadata_complete === false
      || !Number.isFinite(contextLength)
      || contextLength <= 0
    );
    dom.$modelMetadataBtn.toggle(hasModel);
    dom.$modelMetadataBtn.parent('.preset-actions').toggle(hasModel);
    dom.$modelMetadataNotice.toggle(hasModel && missingMetadata);
  }

  // Apply saved metadata overrides locally so the notice reacts before the model info reloads.
  function applyLocalModelMetadata(metadata) {
    const info = state.currentModelInfo;
    if (!info) {
      return;
    }
    const overrides = metadata && typeof metadata === 'object' ? metadata : {};
    const hasOverrides = Object.keys(overrides).length > 0;
    const baseline = info.engine_metadata && typeof info.engine_metadata === 'object'
      ? info.engine_metadata
      : {
          ...LOCAL_MODEL_METADATA_KEYS.reduce(function captureValue(result, key) {
            if (Object.prototype.hasOwnProperty.call(info, key)) {
              result[key] = info[key];
            }
            return result;
          }, {}),
          metadata_complete: info.metadata_complete,
          metadata_fallback: info.metadata_fallback
        };
    if (hasOverrides && !info.engine_metadata) {
      info.engine_metadata = baseline;
    }
    LOCAL_MODEL_METADATA_KEYS.forEach(function applyMetadataValue(key) {
      info[key] = Object.prototype.hasOwnProperty.call(overrides, key) ? overrides[key] : baseline[key];
    });
    if (!info.supports_thinking) {
      info.supports_think_level = false;
    }
    info.metadata_complete = hasOverrides ? true : baseline.metadata_complete !== false;
    info.metadata_fallback = hasOverrides ? false : baseline.metadata_fallback === true;
    info.metadata_override = hasOverrides;
    updateModelMetadataButton();
  }

  // Clear the selected model's details and hide the manual-metadata notice.
  function clearModelDetails() {
    state.currentModelInfo = null;
    state.currentModelInfoEndpoint = null;
    resetPresetUi();
    parametersUi.resetDynamicPanels();
    parametersUi.updateVisibleDividers();
    state.visionState.supported = false;
    state.fileState.supported = false;
    resetThinkState();
    state.toolState.supported = false;
    parametersUi.clearToolCatalog();
    attachmentsUi.updateAttachmentControls();
    parametersUi.updateThinkControls();
    updateModelMetadataButton();
  }

  // Reset all model-dependent UI state to a neutral placeholder.
  function resetModelUiState(message) {
    window.clearTimeout(modelInfoRetryTimer);
    clearModelInfoRefreshTimer();
    modelInfoRefreshedAt = 0;
    state.modelInfoRequestVersion += 1;
    dom.$ollamaModelsHint.detach();
    parametersUi.showModelPlaceholder(message || 'Models load on demand');
    updateModelMetadataButton();
    clearModelDetails();
  }

  // Model cache helpers.
  // Drop the cached model list for one engine.
  function clearModelCache(engine) {
    delete state.modelsCache[normalizeEngineValue(engine)];
  }

  // Normalize and de-duplicate a raw model list.
  function normalizeModelNames(models) {
    return Array.from(new Set(
      (Array.isArray(models) ? models : []).map(function normalizeName(modelName) {
        return String(modelName || '').trim();
      }).filter(Boolean)
    ));
  }

  // Compare two model lists after normalization.
  function areModelListsEqual(left, right) {
    const first = normalizeModelNames(left);
    const second = normalizeModelNames(right);
    if (first.length !== second.length) {
      return false;
    }

    return first.every(function compare(modelName, index) {
      return modelName === second[index];
    });
  }

  // Read the best available model list for one engine.
  function getAvailableModelsForEngine(engine) {
    const canonicalEngine = normalizeEngineValue(engine);
    if (Array.isArray(state.modelsCache[canonicalEngine]) && state.modelsCache[canonicalEngine].length > 0) {
      return state.modelsCache[canonicalEngine].slice();
    }

    return dom.$modelSelector.find('option').map(function readOption() {
      return $(this).val();
    }).get().filter(Boolean);
  }


  // Model list refresh helpers (all engines).
  // Clear the scheduled model refresh timer.
  function clearModelsRefreshTimer() {
    if (state.modelsRefreshTimer !== null) {
      window.clearTimeout(state.modelsRefreshTimer);
      state.modelsRefreshTimer = null;
    }
  }

  // Compute the steady LM Studio model refresh interval.
  function getLmsSteadyRefreshInterval() {
    const adapter = getEngineAdapter('lms');
    if (typeof adapter.getModelRefreshInterval === 'function') {
      return adapter.getModelRefreshInterval(isLocalLmsAddress());
    }
    return isLocalLmsAddress() ? 3000 : 15000;
  }

  // Resolve the next refresh interval for one engine, or 0 to stop polling.
  function getModelsRefreshInterval(engine) {
    const canonicalEngine = normalizeEngineValue(engine);

    // Recover fast for every engine while the model list is empty / not found.
    if (!getSelectedModelName() || getAvailableModelsForEngine(canonicalEngine).length === 0) {
      if (canonicalEngine === 'ollama-service' && ollamaListRetryStartedAt !== null) {
        const elapsed = performance.now() - ollamaListRetryStartedAt;
        if (elapsed < ollamaStartupGraceMs) {
          return elapsed < 2000 ? 250 : 1000;
        }
      }
      return 2000;
    }

    // Keep a steady background refresh for the locally managed engines.
    if (canonicalEngine === 'ollama-service') {
      return 5000;
    }
    if (canonicalEngine === 'lms') {
      return getLmsSteadyRefreshInterval();
    }

    // Cloud engines (OpenAI, Gemini) stop polling once a list is available.
    return 0;
  }

  // Schedule the next model refresh for the active engine.
  function scheduleModelsRefresh(delayMs) {
    clearModelsRefreshTimer();

    const intervalMs = typeof delayMs === 'number' ? delayMs : getModelsRefreshInterval(getActiveEngine());
    if (!intervalMs || intervalMs <= 0) {
      return;
    }

    state.modelsRefreshTimer = window.setTimeout(function triggerRefresh() {
      refreshActiveEngineModelList().catch(function onRefreshError(error) {
        console.error('Failed to refresh models:', error);
      });
    }, intervalMs);
  }

  // Restart polling for the active engine.
  function syncModelsRefresh() {
    scheduleModelsRefresh();
  }


  // Model list rendering.
  // Explain a failed Ollama probe while keeping the generic placeholder for other engines.
  function modelListErrorMessage(engine) {
    return engine === 'ollama-service'
      ? t('settings.ollamaUnavailable', null, 'Could not load Ollama models')
      : 'No models available';
  }

  // Keep the loading placeholder during a short Ollama outage and retain any usable model list.
  function showOllamaModelListFailure(error, hasModels) {
    dom.$ollamaModelsHint.detach();
    if (hasModels) {
      return;
    }
    const transient = isTransientRequestError(error);
    if (transient) {
      ollamaListRetryStartedAt ??= performance.now();
    }
    const warmingUp = transient && ollamaListRetryStartedAt !== null
      && performance.now() - ollamaListRetryStartedAt < ollamaStartupGraceMs;
    const message = warmingUp ? 'Loading models...' : modelListErrorMessage('ollama-service');
    if (dom.$modelSelector.children('option').text() !== message) {
      parametersUi.showModelPlaceholder(message);
      updateModelMetadataButton();
    }
  }

  // Rebuild the model selector from a successful model list and return the chosen value.
  function renderModelOptions(models, preferredModel) {
    ollamaListRetryStartedAt = null;
    const uniqueModels = normalizeModelNames(models);
    const fallbackModel = uniqueModels[0] || '';
    const rememberedModel = getRememberedLastModel(getActiveEngine());
    const selectedModel = uniqueModels.includes(preferredModel)
      ? preferredModel
      : (uniqueModels.includes(rememberedModel) ? rememberedModel : fallbackModel);

    const showHint = getActiveEngine() === 'ollama-service' && uniqueModels.length === 0;
    if (showHint) {
      dom.$modelSettingsGroup.append(dom.$ollamaModelsHint);
    } else {
      dom.$ollamaModelsHint.detach();
    }
    if (!uniqueModels.length) {
      parametersUi.showModelPlaceholder(showHint
        ? t('settings.ollamaNoModels', null, 'No Ollama models found')
        : 'No models available');
      updateModelMetadataButton();
      return '';
    }

    dom.$modelSelector.empty();
    uniqueModels.forEach(function appendModel(modelName) {
      const $option = $('<option>').val(modelName).text(modelName);
      if (modelName === selectedModel) {
        $option.prop('selected', true);
      }
      dom.$modelSelector.append($option);
    });
    dom.$modelSelector.val(selectedModel);
    updateModelMetadataButton();

    return selectedModel;
  }

  // Fetch one model list and let the polling loop handle transient errors.
  async function fetchModelsForEngine(engine, fetchOptions) {
    const refreshSuffix = fetchOptions?.refresh ? '&refresh=1' : '';
    const data = await getJson(`/api/models/?engine=${encodeURIComponent(engine)}${refreshSuffix}`, { cache: 'no-store' });
    if (!Array.isArray(data?.models)) {
      throw new Error('Invalid model list');
    }
    return data.models;
  }

  // Render the first model list and begin loading the selected model's metadata separately.
  async function ensureModelsLoadedForActiveEngine(options) {
    const loadOptions = options || {};
    const engine = getActiveEngine();
    const preferredModel = loadOptions.preferredModel || dom.$modelSelector.val() || getRememberedLastModel(engine) || '';

    if (Array.isArray(state.modelsCache[engine]) && state.modelsCache[engine].length > 0) {
      const selectedModel = renderModelOptions(state.modelsCache[engine], preferredModel);
      void loadModelInfo(selectedModel);
      return selectedModel;
    }

    const selectionVersion = state.engineSelectionVersion;
    resetModelUiState('Loading models...');
    const models = await fetchModelsForEngine(engine);
    if (selectionVersion !== state.engineSelectionVersion) {
      return '';
    }

    state.modelsCache[engine] = models;
    const selectedModel = renderModelOptions(models, preferredModel);
    void loadModelInfo(selectedModel);
    return selectedModel;
  }

  // Reload models for the active engine after an address or key change.
  async function refreshActiveEngineModels(options) {
    const refreshOptions = options || {};
    const engine = normalizeEngineValue(refreshOptions.engine || getActiveEngine());
    const preferredModel = Object.prototype.hasOwnProperty.call(refreshOptions, 'preferredModel')
      ? (refreshOptions.preferredModel || '')
      : (dom.$modelSelector.val() || '');
    const selectionVersion = typeof refreshOptions.selectionVersion === 'number'
      ? refreshOptions.selectionVersion
      : state.engineSelectionVersion;

    clearModelCache(engine);

    if (selectionVersion !== state.engineSelectionVersion || engine !== getActiveEngine()) {
      return '';
    }

    updateEngineAddressUi();
    resetModelUiState(refreshOptions.loadingMessage || 'Loading models...');
    return ensureModelsLoadedForActiveEngine({
      preferredModel
    });
  }


  // Runtime settings.
  // Serialize writes so slower requests cannot commit over newer changes.
  function saveRuntimeSettings(patch) {
    settingsWriteCount += 1;
    const request = settingsWrites.then(() => postJson('/api/runtime_settings/', patch)).finally(function countWrite() {
      settingsWriteCount -= 1;
    });
    settingsWrites = request.catch(function keepQueueOpen() {
      // The caller handles the failure for the active selection.
    });
    return request;
  }

  // Apply the server's engine options and keep the custom selector in sync.
  function applyRuntimeSettings(payload) {
    if (JSON.stringify(payload.engine_options) !== JSON.stringify(state.runtimeSettings.engine_options)) {
      dom.$engineSelector.empty();
      payload.engine_options.forEach(function appendEngine(engine) {
        dom.$engineSelector.append($('<option>').val(engine.id).text(engine.label));
      });
    }
    state.runtimeSettings = payload;
  }

  // Refresh settings on entry or resume, without applying a read overtaken by a user edit.
  function syncRuntimeSettings(initial = false) {
    window.clearTimeout(settingsRetryTimer);
    if (settingsRead) {
      return settingsRead;
    }

    const selectionVersion = state.engineSelectionVersion;
    settingsRead = settingsWrites.then(async function readRuntimeSettings() {
      let payload;
      try {
        payload = await getJson('/api/runtime_settings/', { cache: 'no-store' });
        if (!payload?.['llm-engine'] || !Array.isArray(payload.engine_options)) {
          throw new Error('Invalid runtime settings');
        }
      } catch (error) {
        if (selectionVersion === state.engineSelectionVersion) {
          if (initial) {
            await applyEngineSelection(getActiveEngine(), { persist: false });
          }
          if (isTransientRequestError(error)) {
            settingsRetryTimer = window.setTimeout(syncRuntimeSettings, 2000);
          }
        }
        return;
      }

      if (selectionVersion !== state.engineSelectionVersion) {
        return;
      }
      const currentEngine = getActiveEngine();
      const nextEngine = normalizeEngineValue(payload['llm-engine']);
      const previousEndpoint = state.runtimeSettings.engine_urls?.[currentEngine];
      const previousHasKey = hasStoredEngineApiKey(currentEngine);
      applyRuntimeSettings(payload);
      if (initial || nextEngine !== currentEngine || previousEndpoint !== payload.engine_urls?.[nextEngine]
          || previousHasKey !== hasStoredEngineApiKey(nextEngine)) {
        await applyEngineSelection(nextEngine, { persist: false });
      } else {
        dom.$engineSelector.val(currentEngine).trigger('change.settingsSelect');
      }
    }).finally(function finishSettingsRead() {
      settingsRead = null;
    });
    return settingsRead;
  }

  // Switch the active engine and rebuild the model-related UI.
  async function applyEngineSelection(engine, options) {
    const settingsOptions = options || {};
    let normalizedEngine = normalizeEngineValue(engine);
    const selectionVersion = ++state.engineSelectionVersion;
    const autoLoadModels = settingsOptions.autoLoadModels !== false;
    const preferredModel = settingsOptions.preferredModel
      || (normalizedEngine === getActiveEngine() ? getSelectedModelName() : '');

    state.activeEngine = normalizedEngine;
    ollamaListRetryStartedAt = null;
    clearModelsRefreshTimer();
    dom.$body.data('llm-engine', normalizedEngine);
    dom.$engineSelector.val(normalizedEngine).trigger('change.settingsSelect');
    updateEngineAddressUi();
    resetModelUiState('Models load on demand');

    try {
      if (settingsOptions.persist !== false) {
        setEngineAddressStatus('Switching...', 'pending');
        const payload = await saveRuntimeSettings({ 'llm-engine': normalizedEngine });
        if (selectionVersion !== state.engineSelectionVersion) {
          return;
        }
        applyRuntimeSettings(payload);
        normalizedEngine = normalizeEngineValue(payload['llm-engine']);
        state.activeEngine = normalizedEngine;
        dom.$body.data('llm-engine', normalizedEngine);
        dom.$engineSelector.val(normalizedEngine).trigger('change.settingsSelect');
        updateEngineAddressUi();
      }
      clearModelCache(normalizedEngine);
      if (autoLoadModels) {
        try {
          await ensureModelsLoadedForActiveEngine({ preferredModel });
        } catch (error) {
          if (selectionVersion !== state.engineSelectionVersion) {
            return;
          }
          if (normalizedEngine === 'ollama-service') {
            showOllamaModelListFailure(error, false);
          } else {
            console.error('Failed to load engine models:', error);
            resetModelUiState(modelListErrorMessage(normalizedEngine));
          }
        }
      }

      if (selectionVersion === state.engineSelectionVersion) {
        syncModelsRefresh();
      }
    } catch (error) {
      if (selectionVersion !== state.engineSelectionVersion) {
        return;
      }
      await syncRuntimeSettings();
      syncModelsRefresh();
      throw error;
    }
  }

  // Refresh the active engine model list while polling is active.
  async function refreshActiveEngineModelList() {
    clearModelsRefreshTimer();

    const engine = getActiveEngine();

    if (state.modelsRefreshInFlight) {
      scheduleModelsRefresh();
      return;
    }

    const refreshVersion = state.engineSelectionVersion;
    const previousModels = normalizeModelNames(state.modelsCache[engine] || getAvailableModelsForEngine(engine));

    state.modelsRefreshInFlight = true;

    try {
      // Ollama shares a short cache with the background inventory. Other engines require a forced probe.
      const refresh = engine !== 'ollama-service';
      const refreshedModels = normalizeModelNames(await fetchModelsForEngine(engine, { refresh }));

      if (refreshVersion !== state.engineSelectionVersion || getActiveEngine() !== engine) {
        return;
      }

      ollamaListRetryStartedAt = null;
      state.modelsCache[engine] = refreshedModels;

      const previousSelectedModel = getSelectedModelName();
      const shouldRerender = !dom.$modelSelector.children().length
        || !areModelListsEqual(previousModels, refreshedModels)
        || (!previousSelectedModel && refreshedModels.length > 0)
        || (previousSelectedModel && !refreshedModels.includes(previousSelectedModel))
        || (engine === 'ollama-service' && refreshedModels.length === 0 && !dom.$ollamaModelsHint.get(0).isConnected);

      if (!shouldRerender) {
        return;
      }

      const selectedModel = renderModelOptions(refreshedModels, previousSelectedModel);
      if (selectedModel !== previousSelectedModel) {
        void loadModelInfo(selectedModel);
      }
    } catch (error) {
      if (refreshVersion === state.engineSelectionVersion && engine === 'ollama-service') {
        showOllamaModelListFailure(error, previousModels.length > 0);
        if (isTransientRequestError(error)) {
          return;
        }
      }
      throw error;
    } finally {
      state.modelsRefreshInFlight = false;

      if (refreshVersion === state.engineSelectionVersion && getActiveEngine() === engine) {
        scheduleModelsRefresh();
      }
    }
  }


  // Preset helpers.
  // Build the preset configuration payload for the active engine.
  function buildActivePresetConfigPayload() {
    const adapter = getEngineAdapter(getActiveEngine());
    const optionsPayload = parametersUi.collectOptionsPayload();
    if (typeof adapter.buildPresetConfig === 'function') {
      return adapter.buildPresetConfig(optionsPayload);
    }
    return optionsPayload;
  }

  // Save the captured controls before a preset action can change the active record.
  function flushPresetSync() {
    window.clearTimeout(state.presetSyncTimer);
    const pending = pendingPresetSync;
    pendingPresetSync = null;
    if (pending) {
      presetSyncRequest = presetSyncRequest.then(async function savePreset() {
        const payload = await postJson(`${pending.apiBase}/sync/`, { model: pending.model, config: pending.config });
        if (getActiveEngine() === pending.engine && getSelectedModelName() === pending.model
          && state.modelInfoRequestVersion === pending.modelInfoVersion
          && dom.$presetSelector.val() === state.presetState.activePresetId) {
          applyPresetState(payload);
        }
      }).catch(function onSyncError(error) {
        console.error('Failed to sync preset:', error);
      });
    }
    return presetSyncRequest;
  }

  // Debounce edits to the same selection and preserve edits when the user switches models.
  function schedulePresetSync() {
    const engine = getActiveEngine();
    const adapter = getEngineAdapter(engine);
    const model = getSelectedModelName();
    if (!adapter.presetApiBase || !model || model !== state.presetState.model || engine !== state.presetState.engine
      || dom.$presetSelector.val() !== state.presetState.activePresetId) {
      return;
    }

    if (pendingPresetSync && (pendingPresetSync.model !== model || pendingPresetSync.engine !== engine)) {
      flushPresetSync();
    }
    pendingPresetSync = {
      engine,
      model,
      modelInfoVersion: state.modelInfoRequestVersion,
      apiBase: adapter.presetApiBase,
      config: buildActivePresetConfigPayload()
    };
    window.clearTimeout(state.presetSyncTimer);
    state.presetSyncTimer = window.setTimeout(flushPresetSync, 220);
  }


  // Model info loading.
  // Clear the scheduled daily metadata re-check.
  function clearModelInfoRefreshTimer() {
    if (modelInfoRefreshTimer !== null) {
      window.clearTimeout(modelInfoRefreshTimer);
      modelInfoRefreshTimer = null;
    }
  }

  // Schedule one metadata re-check a day after the last successful model info load.
  function scheduleModelInfoRefresh() {
    clearModelInfoRefreshTimer();
    modelInfoRefreshedAt = Date.now();
    modelInfoRefreshTimer = window.setTimeout(function refreshModelInfo() {
      modelInfoRefreshTimer = null;
      const modelName = getSelectedModelName();
      if (modelName) {
        void loadModelInfo(modelName);
      }
    }, MODEL_INFO_REFRESH_INTERVAL_MS);
  }

  // Re-check the selected model metadata when a daily interval passed while the page was hidden.
  function refreshModelInfoIfStale() {
    if (!modelInfoRefreshedAt || Date.now() - modelInfoRefreshedAt < MODEL_INFO_REFRESH_INTERVAL_MS) {
      return;
    }
    const modelName = getSelectedModelName();
    if (modelName) {
      void loadModelInfo(modelName);
    }
  }

  // Load capabilities and defaults for the selected model.
  async function loadModelInfo(model, retryDelay = 1000) {
    window.clearTimeout(modelInfoRetryTimer);
    clearModelInfoRefreshTimer();
    const requestedEngine = getActiveEngine();
    const requestedEndpoint = getModelEndpoint(requestedEngine, state.runtimeSettings);
    const selectionVersion = state.engineSelectionVersion;
    const requestVersion = ++state.modelInfoRequestVersion;

    const matchesCurrentModel = state.currentModelInfo?.model === model && state.currentModelInfo?.engine === requestedEngine
      && state.currentModelInfoEndpoint === requestedEndpoint;
    if (!matchesCurrentModel) {
      clearModelDetails();
    }
    if (!model) {
      return;
    }

    // Restrict replies and retries to the active model and connection.
    function isCurrentRequest() {
      return requestVersion === state.modelInfoRequestVersion && selectionVersion === state.engineSelectionVersion
        && requestedEngine === getActiveEngine() && model === getSelectedModelName();
    }

    // Re-read transient or provisional metadata independently of the model list poll.
    function retryModelInfo() {
      modelInfoRetryTimer = window.setTimeout(function loadCurrentModelAgain() {
        if (isCurrentRequest()) {
          void loadModelInfo(model, Math.min(retryDelay * 2, 15000));
        }
      }, retryDelay);
    }

    try {
      if (pendingPresetSync && pendingPresetSync.model === model && pendingPresetSync.engine === requestedEngine) {
        await flushPresetSync();
      }
      const query = new URLSearchParams({ engine: requestedEngine, model, include_tools: '0' });
      const data = await getJson('/api/model_info/?' + query, { cache: 'no-store' });

      if (!isCurrentRequest()) {
        return;
      }
      if (!data || data.metadata_fallback) {
        retryModelInfo();
        if (!data || matchesCurrentModel) {
          return;
        }
      }

      // Rebuild all capability-dependent panels from the latest payload.
      state.currentModelInfo = data;
      state.currentModelInfoEndpoint = requestedEndpoint;
      updateModelMetadataButton();
      scheduleModelInfoRefresh();
      rememberLastModel(requestedEngine, model);
      parametersUi.resetDynamicPanels();
      applyPresetState(
        data.ollama_presets
        || data.lms_presets
        || data.openai_presets
        || data.google_genai_presets
        || null
      );

      state.toolState.supported = !!data.supports_tool_calling;
      if (state.toolState.supported) {
        parametersUi.renderToolControls();
        parametersUi.reloadAvailableToolServers().catch(function onToolCatalogError(error) {
          console.error('Failed to load tools', error);
        });
      } else {
        parametersUi.clearToolCatalog();
      }

      state.visionState.supported = !!data.supports_vision;
      state.fileState.supported = !!data.supports_files;
      attachmentsUi.updateAttachmentControls();
      // Do not drop queued attachments during routine model-info refreshes.
      // Pending files should only be cleared explicitly by user action,
      // after send, or when starting a new chat.

      state.thinkState.supported = !!data.supports_thinking;
      state.thinkState.paramName = data.think_param_name || 'think';
      state.thinkState.levelSupported = !!data.supports_think_level;
      state.thinkState.toggleSupported = data.supports_think_toggle === undefined
        ? false
        : !!data.supports_think_toggle;
      state.thinkState.levelParamName = data.think_level_param_name || 'think_level';
      const metadataThinkLevelOptions = Array.isArray(data.think_level_options) && data.think_level_options.length > 0
        ? data.think_level_options.map(function mapOption(value) { return String(value); })
        : [];
      const fallbackThinkLevelOptions = state.thinkState.levelSupported
        ? (LLM_PARAMETER_OPTION_SETS[state.thinkState.levelParamName] || [])
        : [];
      state.thinkState.levelOptions = metadataThinkLevelOptions.length > 0
        ? metadataThinkLevelOptions
        : fallbackThinkLevelOptions.slice();
      state.thinkState.enabled = data.defaults && data.defaults[state.thinkState.paramName] !== undefined
        ? String(data.defaults[state.thinkState.paramName]).toLowerCase() === 'true' || data.defaults[state.thinkState.paramName] === true
        : true;
      state.thinkState.level = data.defaults && data.defaults[state.thinkState.levelParamName] !== undefined
        ? String(data.defaults[state.thinkState.levelParamName])
        : (state.thinkState.levelOptions[0] || '');
      if (
        state.thinkState.levelSupported
        && state.thinkState.levelOptions.length > 0
        && String(state.thinkState.level || '').toLowerCase() === 'off'
        && state.thinkState.enabled
      ) {
        state.thinkState.level = state.thinkState.levelOptions[0];
      }

      parametersUi.renderThinkLevelControls();
      parametersUi.updateThinkControls();

      if (!data.defaults) {
        parametersUi.updateVisibleDividers();
        return;
      }

      // Remove thinking keys because they are rendered by dedicated controls.
      const adapter = getEngineAdapter(getActiveEngine());
      let defaults = { ...data.defaults };
      delete defaults[state.thinkState.paramName];
      delete defaults[state.thinkState.levelParamName];
      if (typeof adapter.sanitizeModelDefaults === 'function') {
        defaults = adapter.sanitizeModelDefaults(defaults);
      }

      parametersUi.renderModelParameters(data, defaults);
    } catch (error) {
      if (!isCurrentRequest()) {
        return;
      }
      if (isTransientRequestError(error)) {
        retryModelInfo();
      }
      if (matchesCurrentModel) {
        return;
      }

      clearModelDetails();
      console.error('Failed to load model parameters', error);
    }
  }


  // Preset actions.
  // Activate one preset for the selected model.
  async function selectPreset(presetId) {
    const engine = getActiveEngine();
    const adapter = getEngineAdapter(engine);
    const modelName = getSelectedModelName();
    if (!adapter.presetApiBase || !presetId || !modelName) {
      return;
    }

    await flushPresetSync();
    const payload = await postJson(`${adapter.presetApiBase}/select/`, {
      model: modelName,
      preset_id: presetId
    });
    if (getActiveEngine() !== engine || getSelectedModelName() !== modelName) {
      return;
    }
    applyPresetState(payload);
    await loadModelInfo(modelName);
  }

  // Create a new preset from the current control values.
  async function createPreset() {
    const adapter = getEngineAdapter(getActiveEngine());
    const modelName = getSelectedModelName();
    if (!adapter.presetApiBase || !modelName) {
      return;
    }

    const requestedName = await textDialog({
      title: t('settings.presetNewTitle', null, 'New preset'),
      label: t('settings.presetNameLabel', null, 'Preset name'),
      confirmText: t('settings.presetNew', null, 'New'),
      required: false
    });
    if (requestedName === null) {
      return;
    }

    await flushPresetSync();
    const payload = await postJson(`${adapter.presetApiBase}/create/`, {
      model: modelName,
      name: requestedName.trim(),
      config: buildActivePresetConfigPayload()
    });
    applyPresetState(payload);
    await loadModelInfo(modelName);
  }

  // Rename the active custom preset.
  async function renamePreset() {
    const adapter = getEngineAdapter(getActiveEngine());
    const activePreset = getActivePreset();
    const modelName = getSelectedModelName();
    if (!adapter.presetApiBase || !modelName || !activePreset || activePreset.is_default) {
      return;
    }

    const requestedName = await textDialog({
      title: t('settings.presetRenameTitle', null, 'Rename preset'),
      label: t('settings.presetNameLabel', null, 'Preset name'),
      value: activePreset.name || '',
      confirmText: t('sidebar.rename', null, 'Rename')
    });
    if (requestedName === null) {
      return;
    }

    const payload = await postJson(`${adapter.presetApiBase}/rename/`, {
      model: modelName,
      preset_id: activePreset.id,
      name: requestedName.trim()
    });
    applyPresetState(payload);
  }

  // Delete the active custom preset and refresh model info.
  async function deletePreset() {
    const adapter = getEngineAdapter(getActiveEngine());
    const activePreset = getActivePreset();
    const modelName = getSelectedModelName();
    if (!adapter.presetApiBase || !modelName || !activePreset || activePreset.is_default) {
      return;
    }

    const confirmed = await confirmDialog({
      title: t('confirm.deletePresetTitle', null, 'Delete preset'),
      message: t('confirm.deletePreset', { name: activePreset.name }, `Delete preset "${activePreset.name}"?`),
      confirmText: t('settings.presetDelete', null, 'Delete'),
      danger: true
    });
    if (!confirmed) {
      return;
    }

    await flushPresetSync();
    const payload = await postJson(`${adapter.presetApiBase}/delete/`, {
      model: modelName,
      preset_id: activePreset.id
    });
    applyPresetState(payload);
    await loadModelInfo(modelName);
  }


  // Persistence actions.
  // Persist the active engine address and reload models when needed.
  async function persistEngineAddress() {
    const engine = getActiveEngine();
    const addressKey = getEngineAddressKey(engine);
    if (!addressKey) {
      return;
    }

    const addressValue = dom.$engineAddressInput.val().trim();
    clearModelsRefreshTimer();

    if (!settingsWriteCount && (state.runtimeSettings[addressKey] || '') === addressValue) {
      setEngineAddressStatus('Saved', null);
      syncModelsRefresh();
      return;
    }

    const selectionVersion = ++state.engineSelectionVersion;
    try {
      setEngineAddressStatus('Saving...', 'pending');
      await applyConnectionSettings({ [addressKey]: addressValue }, selectionVersion);
    } catch (error) {
      if (selectionVersion === state.engineSelectionVersion) {
        console.error('Failed to save engine address:', error);
        setEngineAddressStatus('Error', 'error');
      }
    } finally {
      if (selectionVersion === state.engineSelectionVersion) {
        syncModelsRefresh();
      }
    }
  }

  // Toggle the active engine API key state.
  async function handleApiKeyToggle() {
    const engine = getActiveEngine();
    const apiKeyKey = getEngineApiKeyKey(engine);
    if (!apiKeyKey) {
      return;
    }

    const isEnabled = dom.$engineApiKeyEnabled.is(':checked');
    updateApiKeyInput(isEnabled);
    if (isEnabled) {
      setEngineApiKeyStatus('On', null);
      dom.$engineApiKeyInput.trigger('focus');
      return;
    }

    await saveEngineApiKey(apiKeyKey, '');
  }

  // Persist a new API key for the active engine.
  async function persistApiKey() {
    const engine = getActiveEngine();
    const apiKeyKey = getEngineApiKeyKey(engine);
    if (!apiKeyKey || !dom.$engineApiKeyEnabled.is(':checked')) {
      return;
    }

    const apiKeyValue = dom.$engineApiKeyInput.val().trim();
    if (!apiKeyValue) {
      setEngineApiKeyStatus(hasStoredEngineApiKey(engine) ? 'On' : 'Off', null);
      return;
    }

    await saveEngineApiKey(apiKeyKey, apiKeyValue);
  }

  // Reload models using the effective connection returned by the server.
  async function applyConnectionSettings(patch, selectionVersion) {
    const payload = await saveRuntimeSettings(patch);
    if (selectionVersion !== state.engineSelectionVersion) {
      return;
    }
    applyRuntimeSettings(payload);
    const engine = normalizeEngineValue(payload['llm-engine']);
    if (engine !== getActiveEngine()) {
      await applyEngineSelection(engine, { persist: false });
      return;
    }
    await refreshActiveEngineModels({ engine, selectionVersion });
  }

  // Save a key change and retire responses from superseded settings operations.
  async function saveEngineApiKey(apiKeyKey, apiKeyValue) {
    const selectionVersion = ++state.engineSelectionVersion;
    clearModelsRefreshTimer();
    try {
      setEngineApiKeyStatus('Saving...', 'pending');
      await applyConnectionSettings({ [apiKeyKey]: apiKeyValue }, selectionVersion);
    } catch (error) {
      if (selectionVersion === state.engineSelectionVersion) {
        console.error('Failed to save API key:', error);
        setEngineApiKeyStatus('Error', 'error');
      }
    } finally {
      if (selectionVersion === state.engineSelectionVersion) {
        syncModelsRefresh();
      }
    }
  }

  return {
    applyEngineSelection,
    applyLocalModelMetadata,
    createPreset,
    deletePreset,
    fetchModelsForEngine,
    getActiveEngine,
    getActivePreset,
    getEngineAddressKey,
    getEngineApiKeyKey,
    getSelectedModelName,
    hasStoredEngineApiKey,
    handleApiKeyToggle,
    loadModelInfo,
    persistApiKey,
    persistEngineAddress,
    refreshActiveEngineModels,
    refreshModelInfoIfStale,
    rememberLastModel,
    renamePreset,
    resetModelUiState,
    schedulePresetSync,
    selectPreset,
    setEngineAddressStatus,
    syncModelsRefresh,
    syncRuntimeSettings,
    updateEngineAddressUi
  };
}
