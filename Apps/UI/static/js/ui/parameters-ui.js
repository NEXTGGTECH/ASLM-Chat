// Copyright NEXTGGTECH. Elastic License 2.0.

import {
  LLM_PARAMETER_OPTION_SETS,
  OLLAMA_UNSUPPORTED_RUNTIME_PARAMS,
  PARAMETER_DEFINITIONS
} from '../main/constants.js';
import { getEngineAdapter, normalizeEngineValue } from '../engines/engine-registry.js';
import {
  deleteNestedValue,
  escapeAttributeValue,
  escapeTextareaValue,
  isThinkingParameterKey,
  setNestedValue
} from '../main/utils.js';
import { getJson, isTransientRequestError, postJson } from '../main/api.js';
import { t } from '../main/i18n.js';
import { messageDialog } from './dialogs.js';
import { mcpConnectionStatus, openMcpEditor } from './mcp-editor.js';

// Parameter keys that cap generated tokens. Their ceiling may only come from a limit the engine
// published for the model; without one the control keeps its own range and claims no model limit.
const OUTPUT_TOKEN_PARAMETER_KEYS = ['num_predict', 'maxTokens', 'max_output_tokens', 'max_completion_tokens'];

// Parameters UI.
// Create helpers for model controls, tool selection, and option payloads.
export function createParametersUi(context, settingsSelectUi) {
  const { dom, state, icons } = context;
  let toolCatalogRequest = null;
  let toolCatalogRetryTimer = null;
  let onToolSelectionChanged = null;

  // Tool selection helpers.
  // Normalize one tool server id for Set usage.
  function normalizeToolServerId(serverId) {
    return String(serverId || '').trim();
  }

  // Update the available tools without modifying the user's selection.
  function updateAvailableToolServers(tools) {
    const all = tools.filter(function hideResearchTool(server) {
      const id = normalizeToolServerId(server?.id);
      return id && id.toLowerCase() !== 'deep_research';
    });
    state.availableToolServers = all.filter(function filterBundled(server) {
      return !server.user_mcp;
    });
    state.userMcpToolServers = all.filter(function filterUserMcp(server) {
      return server.user_mcp;
    });

    renderToolControls();
  }

  // Store a deliberate change and mirror it to both composer menus without rebuilding them.
  function toggleToolServer(serverId, checked) {
    if (checked) {
      state.selectedToolServerIds.add(serverId);
    } else {
      state.selectedToolServerIds.delete(serverId);
    }
    dom.$composerToolMenus.find('.tool-server-checkbox').each(function updateCheckbox() {
      if (this.value === serverId && !this.disabled) {
        this.checked = checked;
      }
    });
    onToolSelectionChanged?.(Array.from(state.selectedToolServerIds));
  }

  // Notify the chat controller only for user changes.
  function setToolSelectionChangedHandler(handler) {
    onToolSelectionChanged = handler;
  }

  // Apply selected tool ids, even if the live server list is not loaded yet.
  function applySelectedToolServerIds(ids) {
    // Chats can be restored before model capabilities arrive, so keep the raw
    // selection here and reconcile it against the live server list later.
    state.selectedToolServerIds = new Set(
      (Array.isArray(ids) ? ids : (ids ? [ids] : []))
        .map(function normalizeId(id) {
          return normalizeToolServerId(id);
        })
        .filter(function keepSelectableTool(id) {
          return Boolean(id) && id.toLowerCase() !== 'deep_research';
        })
    );

    renderToolControls();
  }

  // Tool server list rendering.
  function toolServerIconClass(server) {
    const text = `${server && server.id ? server.id : ''} ${server && server.name ? server.name : ''}`.toLowerCase();
    if (text.includes('browser')) {
      return 'is-browser-agent';
    }
    if (text.includes('sandbox')) {
      return 'is-sandbox';
    }
    if (text.includes('web') || text.includes('search')) {
      return 'is-web-search';
    }
    return 'is-generic-tool';
  }

  // Build a hoverable info affordance with a short description for a tool row.
  function buildToolHelp(text) {
    const $help = $('<span class="setting-help composer-tool-help" tabindex="0" role="button">').attr('aria-label', text);
    $help.append('<span class="setting-help-icon" aria-hidden="true"></span>');
    $('<span class="setting-help-popover" role="tooltip">')
      .append($('<p class="setting-help-desc">').text(text))
      .appendTo($help);
    // The row is a <label>; keep hover/focus on the icon from toggling the checkbox.
    $help.on('mousedown click', function stopHelp(ev) {
      ev.stopPropagation();
    });
    return $help;
  }

  // Build the "requires Docker" info affordance, mirroring the settings help icon.
  function buildDockerHelp() {
    return buildToolHelp(t('tools.requiresDocker', null, 'This tool requires Docker'));
  }

  // Build the web search API key recommendation help affordance.
  function buildWebSearchHelp() {
    return buildToolHelp(t(
      'tools.webSearchApiHint',
      null,
      'For the best search results, add search provider API keys in Settings -> ASLM-Chat -> WebSearch API'
    ));
  }

  // Build the refresh control that re-probes the host for Docker and reloads tools.
  function buildDockerRefreshButton() {
    const text = t('tools.refreshDocker', null, 'Re-check Docker');
    const $btn = $('<button type="button" class="composer-tool-refresh">').attr({ 'aria-label': text, title: text });
    $btn.append('<span class="composer-tool-refresh-icon" aria-hidden="true"></span>');
    $btn.on('mousedown', function stopDown(ev) {
      ev.stopPropagation();
    });
    $btn.on('click', async function onRefresh(ev) {
      ev.preventDefault();
      ev.stopPropagation();
      if ($btn.hasClass('is-loading')) {
        return;
      }
      $btn.addClass('is-loading');
      try {
        await postJson('/api/docker_status/refresh/', {});
      } catch (_err) {
        // Ignore; the reload below reflects whatever the server now reports.
      }
      try {
        await reloadAvailableToolServers();
      } catch (_err) {
        $btn.removeClass('is-loading');
      }
    });
    return $btn;
  }

  // Render bundled tool server checkboxes into one target.
  function renderToolServerList($target, hasToolSupport) {
    $target.empty();

    const $research = $('<button type="button" class="composer-tool-row composer-deep-research-row" role="menuitem">')
      .attr('aria-pressed', state.deepResearchEnabled ? 'true' : 'false');
    const $researchName = $('<span class="tool-server-name">').text('Deep Research');
    $research.append($researchName);
    $research.on('click', function toggleDeepResearch(event) {
      event.preventDefault();
      event.stopPropagation();
      state.deepResearchEnabled = !state.deepResearchEnabled;
      renderToolControls();
      dom.$composerMenuPopover.add(dom.$composerMenuPopoverConv).hide();
      dom.$composerMenuBtn.add(dom.$composerMenuBtnConv)
        .removeClass('is-open')
        .attr('aria-expanded', 'false');
    });
    $target.append($research);

    if (!hasToolSupport) {
      return;
    }

    state.availableToolServers.forEach(function renderServer(server) {
      const serverId = normalizeToolServerId(server.id);
      const label = server.name || serverId;
      const iconClass = toolServerIconClass(server);
      const requiresDocker = Boolean(server.requires_docker);
      const unavailable = requiresDocker && server.docker_available === false;
      const checked = state.selectedToolServerIds.has(serverId) && !unavailable;

      const $row = $('<label class="tool-server-row composer-tool-row">');
      if (unavailable) {
        $row.addClass('is-unavailable');
      }
      const $icon = $('<span class="composer-tool-icon">').addClass(iconClass).attr('aria-hidden', 'true');
      const $checkbox = $('<input type="checkbox" class="tool-server-checkbox">').val(serverId).prop('checked', checked);
      const $name = $('<span class="tool-server-name">').text(label);

      $checkbox.prop('disabled', unavailable);
      $checkbox.on('change', function onChange() {
        toggleToolServer(serverId, this.checked);
      });

      const $lead = $('<span class="composer-tool-label">').append($name);
      if (requiresDocker) {
        $lead.append(buildDockerHelp());
      }
      if (iconClass === 'is-web-search') {
        $lead.append(buildWebSearchHelp());
      }
      $row.append($icon).append($lead);
      if (unavailable) {
        $row.append(buildDockerRefreshButton());
      }
      $row.append($checkbox);
      $target.append($row);
    });
  }

  // Keep the first-class mode visible beside the plus button. The pill is the
  // sole selected-state affordance and clicking it turns the mode off.
  function renderDeepResearchPills() {
    dom.$composerModePills.each(function renderPill() {
      const $host = $(this).empty();
      if (!state.deepResearchEnabled) {
        return;
      }
      const $pill = $('<button type="button" class="composer-mode-pill composer-deep-research-pill">')
        .attr({ 'aria-label': 'Disable Deep Research', title: 'Disable Deep Research' })
        .append($('<span>').text('Deep Research'))
        .append($('<span class="composer-mode-pill-dismiss" aria-hidden="true">').text('\u00d7'));
      $pill.on('click', function disableDeepResearch(event) {
        event.preventDefault();
        event.stopPropagation();
        state.deepResearchEnabled = false;
        renderToolControls();
      });
      $host.append($pill);
    });
  }

  // Rebuild the tool server checkbox list from the current state.
  function renderToolControls() {
    const hasToolSupport = state.toolState.supported
      && Array.isArray(state.availableToolServers)
      && state.availableToolServers.length > 0;

    dom.$groupTools.hide();
    dom.$dividerTools.hide();
    dom.$composerToolMenus.show();

    const $content = dom.$groupTools.find('.settings-section-content');
    $content.empty();
    dom.$composerToolLists.each(function renderComposerToolList() {
      renderToolServerList($(this), hasToolSupport);
    });

    renderDeepResearchPills();
    renderMcpControls();
  }

  // Render the MCP flyout entry (server list + JSON editor action) into the composer "Other" menu.
  // Mirrors the skills entry so MCP appears as a row with a flyout, not a standalone section.
  function renderMcpControls() {
    const show = Boolean(state.toolState.supported);
    dom.$composerMcpHosts.empty();
    if (!show) {
      return;
    }

    const userList = Array.isArray(state.userMcpToolServers) ? state.userMcpToolServers : [];
    const chevron = '<svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6" stroke-linecap="round" stroke-linejoin="round"></path></svg>';

    dom.$composerMcpHosts.each(function renderMcpHost() {
      const $host = $(this);

      const $entry = $('<div class="composer-skills-entry">');
      const $trigger = $('<button type="button" class="composer-tool-row composer-skills-trigger" aria-haspopup="menu">');
      const $icon = $('<span class="composer-tool-icon is-mcp" aria-hidden="true">');
      const $name = $('<span class="tool-server-name">').text(t('settings.mcp'));
      const $chev = $('<span class="composer-skills-chevron" aria-hidden="true">').html(chevron);
      $trigger.append($icon).append($name).append($chev);

      const $flyout = $('<div class="composer-skills-flyout composer-mcp-flyout" role="menu">').attr('aria-label', t('settings.mcp'));
      const $list = $('<div class="composer-skills-flyout-list">');

      if (!userList.length) {
        $list.append($('<div class="composer-skills-empty">').text(t('mcp.noServers', null, 'No MCP servers')));
      } else {
        userList.forEach(function renderUserMcpServer(server) {
          const serverId = normalizeToolServerId(server.id);
          const toolCount = Number(server.tool_count || (server.tools || []).length || 0);
          const displayName = server.name || serverId;
          const label = toolCount > 0
            ? t('mcp.serverTools', { name: displayName, count: toolCount })
            : displayName;
          const checked = state.selectedToolServerIds.has(serverId);

          const $row = $('<label class="tool-server-row composer-tool-row mcp-user-tool-server-row">');
          const $rowName = $('<span class="tool-server-name">').text(label);
          const $checkbox = $('<input type="checkbox" class="tool-server-checkbox">').val(serverId).prop('checked', checked);

          $row.on('mousedown click', function onRowPointer(ev) {
            ev.stopPropagation();
          });
          $checkbox.on('mousedown click', function onCheckboxPointer(ev) {
            ev.stopPropagation();
          });
          $checkbox.on('change', function onChange() {
            toggleToolServer(serverId, this.checked);
          });

          $row.attr('title', mcpConnectionStatus(server));
          $row.append($rowName).append($checkbox);
          $list.append($row);
        });
      }

      // Same chrome as "Attach files": text action row + leading SVG icon.
      const reloadLabel = t('mcp.reload', null, 'Reload MCP servers');
      const $reload = $('<button type="button" class="composer-menu-action composer-skills-manage" role="menuitem">')
        .attr({ title: reloadLabel, 'aria-label': reloadLabel })
        .append(icons.MCP_RELOAD_ICON || '')
        .append($('<span>').text(reloadLabel));
      $reload.on('click', function onReloadMcp(ev) {
        ev.preventDefault();
        ev.stopPropagation();
        reloadUserMcpServers($reload);
      });

      const editLabel = t('mcp.editConfig', null, 'Edit mcp.json');
      const $manage = $('<button type="button" class="composer-menu-action composer-skills-manage" role="menuitem">')
        .attr({ title: editLabel, 'aria-label': editLabel })
        .append(icons.MCP_EDIT_ICON || '')
        .append($('<span>').text(editLabel));
      $manage.on('click', function onOpenMcp(ev) {
        ev.preventDefault();
        ev.stopPropagation();
        openMcpEditor(() => state.userMcpToolServers || [], reloadAvailableToolServers, settingsSelectUi);
      });

      const $divider = $('<div class="composer-skills-flyout-divider" aria-hidden="true">');

      $flyout.on('click', function onFlyoutClick(ev) {
        ev.stopPropagation();
      });
      $flyout.append($list).append($divider).append($reload).append($manage);
      $entry.append($trigger).append($flyout);
      $host.append($entry);
    });
  }

  // Cancel discovery when the model changes or a newer request replaces it.
  function cancelToolCatalogRequest() {
    window.clearTimeout(toolCatalogRetryTimer);
    toolCatalogRequest?.controller.abort();
    toolCatalogRequest = null;
  }

  // Clear available tools while keeping the selection for the next catalog.
  function clearToolCatalog() {
    cancelToolCatalogRequest();
    updateAvailableToolServers([]);
  }

  // Capture the model and connection that own this catalog.
  function beginToolCatalogRequest() {
    cancelToolCatalogRequest();
    const engine = normalizeEngineValue(state.activeEngine || 'ollama-service');
    const model = String(dom.$modelSelector.val() || '').trim();
    const selectionVersion = state.engineSelectionVersion;
    toolCatalogRequest = { engine, model, selectionVersion, controller: new AbortController() };
    return toolCatalogRequest;
  }

  // Ignore responses for a previous selection or an earlier catalog request.
  function isCurrentToolCatalogRequest(request) {
    return request === toolCatalogRequest
      && request.selectionVersion === state.engineSelectionVersion
      && request.model === String(dom.$modelSelector.val() || '').trim();
  }

  // Apply the partial list immediately and schedule a fresh read while discovery is incomplete.
  function applyToolCatalog(data, request) {
    if (!isCurrentToolCatalogRequest(request)) {
      return;
    }
    const servers = data?.tool_servers || data?.tools || data?.servers;
    if (!Array.isArray(servers)) {
      throw new Error('Invalid tool catalog');
    }
    updateAvailableToolServers(servers);
    const retryAfter = Number(data.retry_after);
    if (retryAfter > 0) {
      scheduleToolCatalogRetry(request, retryAfter * 1000);
    }
  }

  // Keep at most one retry for the active selection.
  function scheduleToolCatalogRetry(request, delay) {
    toolCatalogRetryTimer = window.setTimeout(function retryToolCatalog() {
      if (isCurrentToolCatalogRequest(request)) {
        void loadToolCatalog(request, Math.min(delay * 2, 15000));
      }
    }, delay);
  }

  // Recover from temporary network failures even before the server can report partial discovery.
  async function loadToolCatalog(request, retryDelay = 1000) {
    const query = new URLSearchParams({ engine: request.engine, model: request.model });
    try {
      const data = await getJson('/api/tools/?' + query, { cache: 'no-store', signal: request.controller.signal });
      applyToolCatalog(data, request);
    } catch (error) {
      if (isCurrentToolCatalogRequest(request)) {
        if (isTransientRequestError(error)) {
          scheduleToolCatalogRetry(request, retryDelay);
        } else {
          console.error('Failed to load tools', error);
        }
      }
    }
  }

  // Re-fetch the live tool catalog independently of model settings and chat history.
  function reloadAvailableToolServers() {
    return loadToolCatalog(beginToolCatalogRequest());
  }

  // Restart persistent user MCP sessions and apply the fresh server inventory.
  async function reloadUserMcpServers($button) {
    if ($button && $button.prop('disabled')) {
      return;
    }

    const request = beginToolCatalogRequest();
    if ($button) {
      $button.prop('disabled', true).attr('aria-busy', 'true');
    }

    try {
      const data = await postJson('/api/mcp_reload/', { engine: request.engine, model: request.model });
      applyToolCatalog(data, request);
    } catch (err) {
      if (isCurrentToolCatalogRequest(request)) {
        if (isTransientRequestError(err)) {
          scheduleToolCatalogRetry(request, 1000);
        }
        await messageDialog(
          t('errors.generic', null, 'Something went wrong'),
          err && err.message ? err.message : String(err)
        );
      }
    } finally {
      if ($button) {
        $button.prop('disabled', false).removeAttr('aria-busy');
      }
    }
  }

  // Dynamic panel helpers.
  // Show a placeholder in the model selector while models are unavailable.
  function showModelPlaceholder(message) {
    const placeholderText = message || 'Models load on demand';
    dom.$modelSelector.empty().append(
      $('<option>').val('').text(placeholderText)
    );
  }

  // Hide and clear all model-dependent settings panels.
  function resetDynamicPanels() {
    $('.settings-section').filter(function filterPanels() {
      return this.id.startsWith('group-')
        && this.id !== 'group-system'
        && this.id !== 'group-sandbox-default';
    }).hide().find('.settings-section-content').empty();

    $('.settings-divider[id^="divider-"]').not('#divider-sandbox-default').hide();
  }


  // Parameter definition helpers.
  // Normalize one parameter name to lower-case underscore form for metadata comparisons.
  function normalizeParameterName(value) {
    return String(value || '').trim().toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  }

  // Return whether the model metadata declares a parameter name; an empty list means unknown.
  function isParameterDeclared(supportedNames, candidates) {
    if (!supportedNames.length) {
      return true;
    }
    return candidates.some(function isDeclared(candidate) {
      return supportedNames.indexOf(normalizeParameterName(candidate)) >= 0;
    });
  }

  // Return parameter definitions supported by the current engine.
  function getSupportedParameterDefinitions(engine) {
    const canonicalEngine = normalizeEngineValue(engine);
    return Object.entries(PARAMETER_DEFINITIONS).filter(function filterSupported([key, definition]) {
      if (!(definition.engines || []).includes(canonicalEngine)) {
        return false;
      }

      if (isThinkingParameterKey(key)) {
        return false;
      }

      if (canonicalEngine === 'ollama-service' && OLLAMA_UNSUPPORTED_RUNTIME_PARAMS.has(key)) {
        return false;
      }

      return true;
    });
  }

  // Map one parameter key to its target settings group.
  function getParameterGroup(paramKey) {
    if (PARAMETER_DEFINITIONS[paramKey] && PARAMETER_DEFINITIONS[paramKey].group) {
      return `#group-${PARAMETER_DEFINITIONS[paramKey].group}`;
    }
    if (['temperature', 'num_ctx', 'num_predict', 'seed', 'num_keep'].includes(paramKey)) {
      return '#group-settings';
    }
    if (['top_k', 'top_p', 'min_p', 'repeat_penalty', 'presence_penalty', 'frequency_penalty', 'mirostat', 'tfs_z', 'typical_p', 'repeat_last_n'].includes(paramKey)) {
      return '#group-sampling';
    }
    if (['think', 'think_level', 'thinking', 'reasoning', 'thinking_level', 'reasoning_effort'].includes(paramKey)) {
      return '#group-custom';
    }
    return '#group-advanced';
  }

  // Infer the editor type for an unknown runtime parameter.
  function inferExperimentalParameterType(key, value) {
    if (typeof value === 'boolean') {
      return 'boolean';
    }

    if (typeof value === 'number') {
      return Number.isInteger(value) ? 'integer' : 'number';
    }

    if (Array.isArray(value) || (value && typeof value === 'object')) {
      return 'json';
    }

    if (typeof value === 'string' && LLM_PARAMETER_OPTION_SETS[key]) {
      return 'select';
    }

    return 'string';
  }

  // Convert a raw parameter key into a readable label.
  function formatExperimentalParameterLabel(key) {
    return key
      .replace(/[._-]+/g, ' ')
      .replace(/\b\w/g, function capitalize(letter) {
        return letter.toUpperCase();
      });
  }

  // Resolve the localized label for one parameter.
  function localizedParamLabel(key, config) {
    const fallback = (config && config.label) || formatExperimentalParameterLabel(key);
    return t(`parameters.${key}.label`, {}, fallback);
  }

  // Resolve the localized help note for one parameter.
  function localizedParamNote(key, config) {
    if (config && config.note) {
      return t(`parameters.${key}.note`, {}, config.note);
    }
    return getParameterNote(config, key);
  }

  // Build the help text shown under a parameter control.
  function getParameterNote(config, paramKey) {
    if (!config) {
      return '';
    }

    if (config.note && paramKey) {
      return t(`parameters.${paramKey}.note`, {}, config.note);
    }

    if (config.note) {
      return config.note;
    }

    if (config.type === 'range' || config.type === 'optional-number') {
      const parts = [`Range: ${config.min} - ${config.max}`];
      if (config.step !== undefined) {
        parts.push(`step ${config.step}`);
      }
      return parts.join(', ');
    }

    if (config.type === 'select' && Array.isArray(config.options)) {
      const labels = config.options.map(function mapLabels(option) {
        return typeof option === 'object' ? option.label : String(option);
      });
      return `Options: ${labels.join(', ')}`;
    }

    if (config.type === 'json') {
      return 'Accepts a JSON object/array. Plain text is also accepted when supported by the engine.';
    }

    if (config.type === 'string' && config.example) {
      return `Example: ${config.example}`;
    }

    return '';
  }

  // Format one metadata value for the parameter chip row.
  function formatParameterMetaValue(value) {
    if (value === null || value === undefined || value === '') {
      return 'auto';
    }
    return String(value);
  }

  // Build the metadata chips shown for a parameter.
  function getParameterMeta(config) {
    if (!config) {
      return [];
    }

    const meta = [];
    if (config.min !== undefined) {
      meta.push({ label: 'Min', value: formatParameterMetaValue(config.min) });
    }
    if (config.max !== undefined) {
      meta.push({ label: 'Max', value: formatParameterMetaValue(config.max) });
    }
    if (config.step !== undefined) {
      meta.push({ label: 'Step', value: formatParameterMetaValue(config.step) });
    }
    if (config.fallback !== undefined) {
      meta.push({ label: 'Default', value: formatParameterMetaValue(config.fallback) });
    }
    return meta;
  }

  // Resolve the placeholder text for a parameter input.
  function getInputPlaceholder(config) {
    if (!config) {
      return '';
    }

    if (config.placeholder) {
      return config.placeholder;
    }

    if (config.example) {
      return config.example;
    }

    if (config.type === 'optional-number' && config.min !== undefined && config.max !== undefined) {
      return `${config.min} - ${config.max}`;
    }

    if (config.type === 'json') {
      return 'Enter JSON value';
    }

    return '';
  }

  // Build sensible slider steps for token-based controls.
  function buildTokenStepValues(minValue, maxValue) {
    const values = [];
    const normalizedMin = Math.max(128, Number(minValue) || 128);
    const normalizedMax = Math.max(normalizedMin, Number(maxValue) || normalizedMin);

    for (let value = normalizedMin; value <= Math.min(normalizedMax, 1024); value += 128) {
      values.push(value);
    }

    if (normalizedMax > 1024) {
      const start = values.length && values[values.length - 1] >= 1024 ? 2048 : 1024;
      for (let value = start; value <= normalizedMax; value += 1024) {
        if (!values.includes(value)) {
          values.push(value);
        }
      }
    }

    if (!values.length || values[values.length - 1] !== normalizedMax) {
      values.push(normalizedMax);
    }

    return values;
  }

  // Snap a token-range value to the nearest allowed slider step.
  function resolveTokenRangeValue(rawValue, allowedValues) {
    const numericValue = Number(rawValue);
    if (!allowedValues.length) {
      return Number.isFinite(numericValue) ? numericValue : 0;
    }

    if (!Number.isFinite(numericValue)) {
      return allowedValues[0];
    }

    return allowedValues.reduce(function findClosest(closest, candidate) {
      return Math.abs(candidate - numericValue) < Math.abs(closest - numericValue) ? candidate : closest;
    }, allowedValues[0]);
  }


  // Parameter rendering.
  // Render one supported parameter control into its target group.
  // Build the help icon plus its hover/focus popover (description and allowed
  // values) for one parameter. Returns '' when there is nothing to show.
  function buildParamHelpHtml(key, config) {
    const note = localizedParamNote(key, config);
    const metrics = getParameterMeta(config);
    if (!note && !metrics.length) {
      return '';
    }
    const descHtml = note ? `<p class="setting-help-desc">${note}</p>` : '';
    const metricsHtml = metrics.length
      ? `<div class="setting-help-metrics">${metrics.map(function metricRow(item) {
          return `<div class="setting-help-metric"><span class="setting-help-metric-key">${item.label}</span><span class="setting-help-metric-val">${escapeAttributeValue(item.value)}</span></div>`;
        }).join('')}</div>`
      : '';
    const aria = escapeAttributeValue(t('settings.paramInfo', null, 'Parameter details'));
    return `<span class="setting-help" tabindex="0" role="button" aria-label="${aria}">`
      + '<span class="setting-help-icon" aria-hidden="true"></span>'
      + `<span class="setting-help-popover" role="tooltip">${descHtml}${metricsHtml}</span>`
      + '</span>';
  }

  // Build the label lead (parameter name + help affordance) shared by all controls.
  function buildLabelLead(key, config) {
    return `<span class="setting-label-lead"><span class="setting-label-text" id="label_${key}">${localizedParamLabel(key, config)}</span>${buildParamHelpHtml(key, config)}</span>`;
  }

  // Inline width for the numeric value field. The minimum is fixed (in CSS) while
  // the width grows with the widest value the field can show, so long integers
  // (e.g. a six-digit context length) no longer overflow the box.
  function buildSettingNumberStyle(config) {
    const max = Number(config.max);
    const intDigits = Number.isFinite(max) ? String(Math.floor(Math.abs(max))).length : 4;
    const decimals = Number(config.decimals) || 0;
    const chars = intDigits + (decimals > 0 ? decimals + 1 : 0) + (Number(config.min) < 0 ? 1 : 0);
    return `width: calc(${chars}ch + 16px);`;
  }

  // Render one supported parameter control into its target group.
  function renderKnownParameter(key, config, value, renderOptions) {
    const options = renderOptions || {};
    const groupId = options.groupId || getParameterGroup(key);
    const $group = $(groupId);
    const $content = $(`${groupId} .settings-section-content`);
    const paramClass = options.paramClass || 'dyn-param';
    const paramPath = options.paramPath || key;
    const compactClass = options.compact ? ' setting-control-compact' : '';
    const noteText = localizedParamNote(key, config);
    const labelLead = buildLabelLead(key, config);
    const numberStyle = buildSettingNumberStyle(config);
    let html = '';

    if (config.type === 'select') {
      const valueType = config.valueType || 'string';
      const normalizedValue = value === undefined || value === null ? config.fallback : value;
      html = `
        <div class="setting-group">
          <div class="setting-label">
            ${labelLead}
          </div>
          <select
            class="model-selector setting-select${compactClass} ${paramClass}"
            id="dyn_${key}"
            aria-labelledby="label_${key}"
            data-param="${key}"
            data-param-path="${paramPath}"
            data-value-type="${valueType}">
            ${(config.options || []).map(function renderOption(option) {
              const optionValue = typeof option === 'object' ? option.value : option;
              const optionLabel = typeof option === 'object' ? option.label : formatExperimentalParameterLabel(String(option));
              return `<option value="${escapeAttributeValue(String(optionValue))}"${String(optionValue) === String(normalizedValue) ? ' selected' : ''}>${optionLabel}</option>`;
            }).join('')}
          </select>        </div>
      `;
    } else if (config.type === 'boolean') {
      const normalizedValue = value === undefined || value === null ? !!config.fallback : !!value;
      html = `
        <div class="setting-group">
          <div class="setting-label setting-label-switch">
            ${labelLead}
            <span class="setting-switch-control">
              <input
                class="setting-switch-input ${paramClass}"
                id="dyn_${key}"
                type="checkbox"
                aria-labelledby="label_${key}"
                data-param="${key}"
                data-param-path="${paramPath}"
                data-value-type="boolean-switch"
                ${normalizedValue ? 'checked' : ''}>
              <span class="setting-switch-slider" aria-hidden="true"></span>
            </span>
          </div>
        </div>
      `;
    } else if (config.type === 'optional-number') {
      const isEnabled = value !== undefined && value !== null && value !== '';
      const normalizedValue = isEnabled ? Number(value) : '';
      const optionalValueType = config.decimals === 0 ? 'optional-integer' : 'optional-number';
      html = `
        <div class="setting-group">
          <div class="setting-label setting-label-switch">
            ${labelLead}
            <span class="setting-switch-control">
              <input
                class="setting-switch-input optional-param-toggle"
                id="toggle_${key}"
                type="checkbox"
                aria-labelledby="label_${key}"
                data-target="dyn_${key}"
                ${isEnabled ? 'checked' : ''}>
              <span class="setting-switch-slider" aria-hidden="true"></span>
            </span>
          </div>
          <div class="setting-dependent-field${isEnabled ? '' : ' is-hidden'}" id="dyn_${key}_container">
            <input
              type="number"
              class="setting-input${compactClass} ${paramClass}"
              id="dyn_${key}"
              aria-labelledby="label_${key}"
              data-param="${key}"
              data-param-path="${paramPath}"
              data-value-type="${optionalValueType}"
              data-decimals="${config.decimals}"
              min="${config.min}"
              max="${config.max}"
              step="${config.step}"
              placeholder="${escapeAttributeValue(getInputPlaceholder(config))}"
              title="${escapeAttributeValue(noteText || '')}"
              value="${isEnabled ? escapeAttributeValue(String(normalizedValue)) : ''}"
              ${isEnabled ? '' : 'disabled'}>
          </div>
        </div>
      `;
    } else if (config.type === 'json') {
      const normalizedValue = value === undefined || value === null ? config.fallback : value;
      html = `
        <div class="setting-group">
          <div class="setting-label">
            ${labelLead}
          </div>
          <textarea
            class="setting-textarea${compactClass} ${paramClass}"
            id="dyn_${key}"
            aria-labelledby="label_${key}"
            data-param="${key}"
            data-param-path="${paramPath}"
            data-value-type="json"
            placeholder="${escapeAttributeValue(getInputPlaceholder(config))}"
            rows="4">${normalizedValue === null ? '' : escapeTextareaValue(JSON.stringify(normalizedValue, null, 2))}</textarea>
        </div>
      `;
    } else if (config.type === 'string') {
      const normalizedValue = value === undefined || value === null ? config.fallback : value;
      html = `
        <div class="setting-group">
          <div class="setting-label">
            ${labelLead}
          </div>
          <input
            type="text"
            class="setting-input${compactClass} ${paramClass}"
            id="dyn_${key}"
            aria-labelledby="label_${key}"
            data-param="${key}"
            data-param-path="${paramPath}"
            data-value-type="string"
            placeholder="${escapeAttributeValue(getInputPlaceholder(config))}"
            title="${escapeAttributeValue(noteText || '')}"
            value="${escapeAttributeValue(String(normalizedValue || ''))}">
        </div>
      `;
    } else if (config.type === 'token-range') {
      const allowedValues = buildTokenStepValues(config.min, config.max);
      const resolvedValue = resolveTokenRangeValue(
        value === undefined || value === null ? config.fallback : value,
        allowedValues
      );
      const sliderIndex = Math.max(allowedValues.indexOf(resolvedValue), 0);
      html = `
        <div class="setting-group">
          <div class="setting-label">
            ${labelLead}
            <input
              type="number"
              class="setting-number"
              style="${numberStyle}"
              id="val_${key}"
              aria-labelledby="label_${key}"
              data-param="${key}"
              data-decimals="${config.decimals}"
              data-scale="token-range"
              value="${resolvedValue}"
              min="${config.min}"
              max="${config.max}"
              step="128">
          </div>
          <input
            type="range"
            class="setting-range ${paramClass}"
            id="dyn_${key}"
            aria-labelledby="label_${key}"
            data-param="${key}"
            data-param-path="${paramPath}"
            data-value-type="integer"
            data-decimals="${config.decimals}"
            data-scale="token-range"
            data-allowed-values="${escapeAttributeValue(JSON.stringify(allowedValues))}"
            min="0"
            max="${Math.max(allowedValues.length - 1, 0)}"
            step="1"
            value="${sliderIndex}">
        </div>
      `;
    } else {
      const numericValue = Number(value === undefined || value === null ? config.fallback : value);
      html = `
        <div class="setting-group">
          <div class="setting-label">
            ${labelLead}
            <input
              type="number"
              class="setting-number"
              style="${numberStyle}"
              id="val_${key}"
              aria-labelledby="label_${key}"
              data-param="${key}"
              data-decimals="${config.decimals}"
              value="${numericValue.toFixed(config.decimals)}"
              min="${config.min}"
              max="${config.max}"
              step="${config.step}">
          </div>
          <input
            type="range"
            class="setting-range ${paramClass}"
            id="dyn_${key}"
            aria-labelledby="label_${key}"
            data-param="${key}"
            data-param-path="${paramPath}"
            data-value-type="${config.decimals === 0 ? 'integer' : 'number'}"
            data-decimals="${config.decimals}"
            min="${config.min}"
            max="${config.max}"
            step="${config.step}"
            value="${numericValue}">
        </div>
      `;
    }

    $content.append(html);
    $group.show();
    if (config.omitFallback) {
      // Sliders also render a number input that is never collected, so the marker belongs on the
      // collected control. Its shown value is recorded because a stepped slider clamps the fallback
      // into its allowed steps, and that clamped value is the one the user has not changed.
      const $control = $content.find(`.${paramClass}[data-param="${key}"]`).first();
      let renderedValue = $control.is(':checkbox')
        ? ($control.is(':checked') ? 'true' : 'false')
        : String($control.val());
      if ($control.attr('data-scale') === 'token-range') {
        const allowedValues = JSON.parse($control.attr('data-allowed-values') || '[]');
        const resolvedValue = allowedValues[parseInt(renderedValue, 10)];
        renderedValue = String(resolvedValue === undefined ? renderedValue : resolvedValue);
      }
      $control
        .attr('data-omit-fallback', 'true')
        .attr('data-fallback-value', renderedValue);
    }
  }

  // Render an unknown parameter using a best-effort generic editor.
  function renderExperimentalParameter(key, value) {
    const groupId = getParameterGroup(key);
    const $group = $(groupId);
    const $content = $(`${groupId} .settings-section-content`);
    const valueType = inferExperimentalParameterType(key, value);
    const label = formatExperimentalParameterLabel(key);
    let controlHtml = '';

    if (valueType === 'boolean') {
      controlHtml = `
        <select
          class="model-selector setting-select dyn-param"
          id="dyn_${key}"
          aria-labelledby="label_${key}"
          data-param="${key}"
          data-value-type="boolean">
          <option value="true"${value ? ' selected' : ''}>True</option>
          <option value="false"${!value ? ' selected' : ''}>False</option>
        </select>
      `;
    } else if (valueType === 'select') {
      const options = LLM_PARAMETER_OPTION_SETS[key] || [];
      controlHtml = `
        <select
          class="model-selector setting-select dyn-param"
          id="dyn_${key}"
          aria-labelledby="label_${key}"
          data-param="${key}"
          data-value-type="string">
          ${options.map(function renderExperimentalOption(optionValue) {
            return `<option value="${optionValue}"${optionValue === value ? ' selected' : ''}>${formatExperimentalParameterLabel(optionValue)}</option>`;
          }).join('')}
        </select>
      `;
    } else if (valueType === 'json') {
      controlHtml = `
        <textarea
          class="setting-textarea dyn-param"
          id="dyn_${key}"
          aria-labelledby="label_${key}"
          data-param="${key}"
          data-value-type="json"
          rows="4">${escapeTextareaValue(JSON.stringify(value, null, 2))}</textarea>
      `;
    } else {
      const inputType = valueType === 'string' ? 'text' : 'number';
      controlHtml = `
        <input
          type="${inputType}"
          class="setting-input dyn-param"
          id="dyn_${key}"
          aria-labelledby="label_${key}"
          data-param="${key}"
          data-value-type="${valueType}"
          value="${escapeAttributeValue(String(value ?? ''))}">
      `;
    }

    const html = `
      <div class="setting-group">
        <div class="setting-label">
          <span class="setting-label-lead">
            <span class="setting-label-text" id="label_${key}">${label}</span>
          </span>
        </div>
        ${controlHtml}
      </div>
    `;

    $content.append(html);
    $group.show();
  }

  // Show only the dividers required by the visible settings groups.
  function updateVisibleDividers() {
    $('#divider-system').hide();

    const visibleGroups = ['load', 'custom', 'settings', 'sampling', 'advanced'].filter(function isVisible(groupName) {
      return $(`#group-${groupName}`).is(':visible');
    });

    if (visibleGroups.length > 0) {
      $('#divider-system').show();
    }

    visibleGroups.forEach(function showDivider(groupName, index) {
      const nextGroup = visibleGroups[index + 1];
      if (!nextGroup) {
        return;
      }

      if (nextGroup === 'sampling' || groupName === 'custom') {
        return;
      }

      $(`#divider-${groupName}`).show();
    });
  }


  // Thinking controls.
  // Rebuild both think-level button strips from the model payload.
  function renderThinkLevelControls() {
    $('.think-toggle-btn').not('.think-level-selector .think-toggle-btn').remove();

    const metadataOptions = Array.isArray(state.thinkState.levelOptions)
      ? state.thinkState.levelOptions
      : [];
    const canDisableThinking = !!state.thinkState.toggleSupported;
    const baseOptions = state.thinkState.levelSupported
      ? metadataOptions
      : (state.thinkState.supported ? ['on'] : []);
    const normalizedOptions = (canDisableThinking ? ['off'] : []).concat(baseOptions)
      .map(function normalizeOption(optionValue) {
        return String(optionValue || '').trim().toLowerCase();
      })
      .filter(function uniqueOption(optionValue, index, options) {
        return optionValue && options.indexOf(optionValue) === index;
      });

    function labelForThinkOption(normalizedValue) {
      const labels = {
        off: t('think.instant', null, 'Instant'),
        on: t('think.thinking', null, 'Thinking'),
        minimal: 'Minimal',
        low: 'Low',
        medium: 'Medium',
        high: 'High',
        xhigh: 'XHigh',
        max: 'Max',
        ultra: 'Ultra'
      };
      if (labels[normalizedValue]) {
        return labels[normalizedValue];
      }
      return normalizedValue
        .replace(/[_-]+/g, ' ')
        .replace(/\b\w/g, function capitalize(letter) {
          return letter.toUpperCase();
        });
    }

    [
      { $selector: dom.$thinkLevelSelector, buttonId: 'thinkToggleBtn' },
      { $selector: dom.$thinkLevelSelectorConv, buttonId: 'thinkToggleBtnConv' }
    ].forEach(function rebuildSelector(pair) {
      const $selector = pair.$selector;
      let $trigger = $selector.find('.think-toggle-btn').first();
      let $menu = $selector.find('.think-level-menu').first();

      if (!$trigger.length) {
        $trigger = $('<button type="button" class="think-toggle-btn">');
      }
      $trigger
        .attr({
          id: pair.buttonId,
          title: 'Reasoning effort',
          'aria-haspopup': 'menu',
          'aria-expanded': 'false'
        })
        .empty()
        .append(
          $('<span class="think-toggle-label select-label">')
            .append($('<span class="select-label-text">').text(t('think.instant', null, 'Instant')))
        )
        .append(
          $('<svg class="think-toggle-chevron" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true">')
            .append($('<path d="M6 9l6 6 6-6" stroke-linecap="round" stroke-linejoin="round">'))
        );

      if (!$menu.length) {
        $menu = $('<div class="think-level-menu" role="menu" aria-label="Reasoning effort" style="display:none;">');
      }
      $menu.empty().append($('<div class="think-level-menu-title">').text(t('composer.effort', null, 'Effort')));

      normalizedOptions.forEach(function appendOption(optionValue) {
        const normalizedValue = String(optionValue || '').trim().toLowerCase();
        if (!normalizedValue) {
          return;
        }

        $menu.append(
          $('<button type="button" class="think-level-btn">')
            .attr('data-value', normalizedValue)
            .attr('role', 'menuitem')
            .append(
              $('<span class="select-label">')
                .append($('<span class="select-label-text">').text(labelForThinkOption(normalizedValue)))
            )
            .append($('<span class="think-level-check" aria-hidden="true">').text('\u2713'))
        );
      });

      $selector.empty().append($trigger).append($menu);
    });

    dom.$thinkToggleBtn = dom.$thinkLevelSelector.find('.think-toggle-btn').first();
    dom.$thinkToggleBtnConv = dom.$thinkLevelSelectorConv.find('.think-toggle-btn').first();
  }

  // Resolve the display label for one thinking level value.
  function getThinkLevelLabel(value) {
    const normalizedValue = String(value || '').trim().toLowerCase();
    const $matchingButton = dom.$thinkLevelSelector
      .add(dom.$thinkLevelSelectorConv)
      .find(`.think-level-btn[data-value="${normalizedValue}"]`)
      .first();
    if ($matchingButton.length) {
      return $matchingButton.find('.select-label-text').text() || $matchingButton.text().trim();
    }
    return normalizedValue || t('think.instant', null, 'Instant');
  }

  // Update think toggles and think-level selectors for both composers.
  function updateThinkControls() {
    const hasLevelOptions = state.thinkState.levelSupported
      && Array.isArray(state.thinkState.levelOptions)
      && state.thinkState.levelOptions.length > 0;
    const canDisableThinking = !!state.thinkState.toggleSupported;
    const showThinkControl = state.thinkState.supported
      && (hasLevelOptions || state.thinkState.toggleSupported || state.thinkState.supported);
    let selectedValue = '';
    if (hasLevelOptions) {
      selectedValue = canDisableThinking && (!state.thinkState.enabled || String(state.thinkState.level || '').toLowerCase() === 'off')
        ? 'off'
        : String(state.thinkState.level || state.thinkState.levelOptions[0] || '').toLowerCase();
    } else {
      selectedValue = state.thinkState.enabled ? 'on' : 'off';
    }
    const selectedLabel = getThinkLevelLabel(selectedValue);

    [dom.$thinkLevelSelector, dom.$thinkLevelSelectorConv].forEach(function updatePair($selector) {
      const $toggle = $selector.find('.think-toggle-btn').first();

      if (!showThinkControl) {
        $selector.hide();
        $toggle.attr('aria-expanded', 'false');
        $selector.find('.think-level-menu').hide();
        return;
      }

      $selector.show();
      $toggle.show();
      $toggle
        .toggleClass('active', selectedValue !== 'off')
        .find('.select-label-text')
        .text(selectedLabel);
      $selector.find('.think-level-btn').each(function toggleButton() {
        $(this).toggleClass('active', $(this).data('value') === selectedValue);
      });
    });
  }


  // Model parameter rendering.
  // Hide GPU controls while preserving their values for the active preset.
  function updateOllamaGpuControls() {
    const cpuOnly = $('#dyn_load_only_on_cpu').is(':checked');
    $('#dyn_num_gpu, #dyn_main_gpu').closest('.setting-group').toggle(!cpuOnly);
  }

  // Render all supported and experimental parameters for the active model.
  function renderModelParameters(modelInfo, defaults) {
    const data = modelInfo || {};
    const engine = normalizeEngineValue(state.activeEngine);
    const remainingDefaults = { ...(defaults || {}) };
    const supportedNames = Array.isArray(data.supported_parameters)
      ? data.supported_parameters.map(normalizeParameterName).filter(Boolean)
      : [];
    const metadataIncomplete = data.metadata_complete === false;
    // The caller clears dynamic panels before rebuilding model-dependent UI.
    // Repeating that reset here would also hide already-rendered non-dynamic
    // sections such as Tools.

    // Cloud-hosted models run on the engine's servers, so local execution
    // controls (the "load" group: GPU layers, main GPU, CPU threads, memory)
    // have no effect. The engine reports whether the model is cloud-hosted; we
    // derive which parameters to drop from each definition's own group instead
    // of a hardcoded list of option names.
    const hideLocalRuntimeParams = Boolean(data.is_cloud);
    const openAiParameterCandidates = {
      max_completion_tokens: ['max_completion_tokens', 'max_tokens'],
    };

    getSupportedParameterDefinitions(engine).forEach(function renderDefinition([key, config]) {
      if ((hideLocalRuntimeParams && config.group === 'load')
        || (key === 'load_only_on_cpu' && data.supports_cpu_only !== true)) {
        delete remainingDefaults[key];
        return;
      }

      const renderedConfig = { ...config };
      const runtimeLimits = data.runtime_limits || {};
      const fromMetadata = remainingDefaults[key] !== undefined;
      const parameterCandidates = openAiParameterCandidates[key] || [key];
      if (engine === 'openai' && supportedNames.length && !fromMetadata
        && !isParameterDeclared(supportedNames, parameterCandidates)) {
        delete remainingDefaults[key];
        return;
      }

      if (key === 'num_ctx' && data.context_length) {
        renderedConfig.max = data.context_length;
        renderedConfig.note = `Context window. Model limit: ${data.context_length}`;
      }
      // An output cap is sent only when the model metadata or the user supplied it; a control left at
      // its own fallback must not impose a limit the engine never published.
      if (OUTPUT_TOKEN_PARAMETER_KEYS.indexOf(key) >= 0) {
        const outputLimit = Number(runtimeLimits.output_token_limit);
        if (Number.isFinite(outputLimit) && outputLimit > 0) {
          renderedConfig.max = outputLimit;
          if (Number(renderedConfig.fallback) > outputLimit) {
            renderedConfig.fallback = outputLimit;
          }
          renderedConfig.note = `Maximum generated tokens. Model limit: ${outputLimit}`;
        } else {
          renderedConfig.note = 'Maximum generated tokens';
        }
        if (!fromMetadata) {
          renderedConfig.omitFallback = true;
        }
      }
      if (engine === 'openai' && metadataIncomplete && !fromMetadata) {
        renderedConfig.omitFallback = true;
      }
      if (key === 'cpuThreads' && runtimeLimits.cpu_threads) {
        renderedConfig.max = runtimeLimits.cpu_threads;
        renderedConfig.note = `CPU threads. Detected: ${runtimeLimits.cpu_threads}`;
      }
      // Reasoning levels declared by the model replace the generic option list of the select.
      if (key === 'reasoning_effort'
        && Array.isArray(data.think_level_options) && data.think_level_options.length) {
        renderedConfig.options = data.think_level_options.map(function mapLevel(level) {
          const value = String(level);
          return { value, label: formatExperimentalParameterLabel(value) };
        });
      }
      if (key === 'num_gpu' && runtimeLimits.model_layers) {
        renderedConfig.max = runtimeLimits.model_layers;
        renderedConfig.note = `GPU layers. Model layers: ${runtimeLimits.model_layers}`;
      }
      if (key === 'main_gpu') {
        const gpuDevices = Array.isArray(runtimeLimits.gpu_devices) ? runtimeLimits.gpu_devices : [];
        renderedConfig.options = [{ value: '', label: 'Automatic' }].concat(
          gpuDevices.map(function mapDevice(device) {
            return {
              value: device.id,
              label: `GPU ${device.id} - ${device.name}`
            };
          })
        );
        renderedConfig.max = runtimeLimits.main_gpu_max || 0;
        renderedConfig.note = runtimeLimits.gpu_count > 0
          ? 'Primary GPU'
          : 'No NVIDIA GPU detected by the local runtime';
      }
      if (key === 'num_thread' && runtimeLimits.cpu_threads) {
        renderedConfig.max = runtimeLimits.cpu_threads;
        renderedConfig.note = `CPU threads. Detected: ${runtimeLimits.cpu_threads}`;
      }

      const renderOptions = {};
      if (engine === 'openai' && key === 'max_completion_tokens' && supportedNames.length
        && supportedNames.indexOf('max_tokens') >= 0
        && supportedNames.indexOf('max_completion_tokens') < 0) {
        renderOptions.paramPath = 'max_tokens';
      }
      const value = remainingDefaults[key] !== undefined ? remainingDefaults[key] : renderedConfig.fallback;
      renderKnownParameter(key, renderedConfig, value, renderOptions);
      delete remainingDefaults[key];
    });

    Object.entries(remainingDefaults).forEach(function renderUnknown([key, value]) {
      if (value !== undefined && value !== null) {
        renderExperimentalParameter(key, value);
      }
    });

    if (engine === 'ollama-service') {
      updateOllamaGpuControls();
    }
    updateVisibleDividers();
  }


  // Payload collection.
  // Collect parameter values from a selector set into a nested payload object.
  function collectParameterPayload(selector) {
    const payload = {};
    $(selector).each(function collectValue() {
      const param = $(this).data('param');
      const paramPath = $(this).data('param-path') || $(this).data('paramPath') || param;
      const valueType = $(this).data('value-type') || 'number';
      const scale = $(this).data('scale');
      let rawValue = $(this).is(':checkbox') ? ($(this).is(':checked') ? 'true' : 'false') : $(this).val();

      if (scale === 'token-range') {
        const allowedValues = JSON.parse($(this).attr('data-allowed-values') || '[]');
        const resolvedValue = allowedValues[parseInt(rawValue, 10)] || allowedValues[0] || 0;
        rawValue = String(resolvedValue);
      }

      const fallbackValue = $(this).attr('data-fallback-value');
      if ($(this).attr('data-omit-fallback') === 'true' && fallbackValue !== undefined) {
        const numericRaw = Number(rawValue);
        const numericFallback = Number(fallbackValue);
        const sameValue = String(rawValue) === String(fallbackValue)
          || (Number.isFinite(numericRaw) && Number.isFinite(numericFallback)
            && numericRaw === numericFallback);
        if (sameValue) {
          return;
        }
      }

      // Normalize each control according to the value type metadata stored on
      // the rendered input.
      if (valueType === 'boolean') {
        setNestedValue(payload, paramPath, String(rawValue).toLowerCase() === 'true');
        return;
      }

      if (valueType === 'boolean-switch') {
        setNestedValue(payload, paramPath, $(this).is(':checked'));
        return;
      }

      if (valueType === 'json') {
        if (String(rawValue || '').trim() === '') {
          deleteNestedValue(payload, paramPath);
          return;
        }
        try {
          setNestedValue(payload, paramPath, JSON.parse(rawValue));
        } catch (_error) {
          setNestedValue(payload, paramPath, rawValue);
        }
        return;
      }

      if (valueType === 'integer') {
        const integerValue = parseInt(rawValue, 10);
        if (!Number.isNaN(integerValue)) {
          setNestedValue(payload, paramPath, integerValue);
        }
        return;
      }

      if (valueType === 'optional-integer') {
        const toggleId = `#toggle_${param}`;
        if (!$(toggleId).is(':checked')) {
          deleteNestedValue(payload, paramPath);
          return;
        }

        const integerValue = parseInt(rawValue, 10);
        if (!Number.isNaN(integerValue)) {
          setNestedValue(payload, paramPath, integerValue);
        }
        return;
      }

      if (valueType === 'optional-number') {
        const toggleId = `#toggle_${param}`;
        if (!$(toggleId).is(':checked')) {
          deleteNestedValue(payload, paramPath);
          return;
        }

        const numericValue = parseFloat(rawValue);
        if (!Number.isNaN(numericValue)) {
          setNestedValue(payload, paramPath, numericValue);
        }
        return;
      }

      if (valueType === 'number') {
        const numericValue = parseFloat(rawValue);
        if (!Number.isNaN(numericValue)) {
          setNestedValue(payload, paramPath, numericValue);
        }
        return;
      }

      if (rawValue !== '') {
        setNestedValue(payload, paramPath, rawValue);
      }
    });

    return payload;
  }

  // Collect the final options payload sent to the backend.
  function collectOptionsPayload() {
    let payload = collectParameterPayload('#dynamicParameters .dyn-param');
    const adapter = getEngineAdapter(state.activeEngine);
    const selectedModel = String(dom.$modelSelector.val() || '').trim();
    if (payload.load_only_on_cpu !== undefined && state.currentModelInfo?.model !== selectedModel) {
      delete payload.load_only_on_cpu;
      delete payload.num_gpu;
      delete payload.main_gpu;
    }

    if (
      state.thinkState.supported
      && state.thinkState.toggleSupported
    ) {
      payload[state.thinkState.paramName] = state.thinkState.enabled;
    }
    if (
      state.thinkState.supported
      && state.thinkState.levelSupported
      && String(state.thinkState.level || '').toLowerCase() !== 'off'
    ) {
      payload[state.thinkState.levelParamName] = state.thinkState.level;
    }

    if (typeof adapter.sanitizeRequestOptions === 'function') {
      payload = adapter.sanitizeRequestOptions(payload);
    }

    return payload;
  }


  // Control synchronization.
  // Keep the numeric token range field in sync with its slider.
  function handleRangeInput($input) {
    const param = $input.data('param');
    const decimals = parseInt($input.data('decimals') || '0', 10);
    const scale = $input.data('scale');

    if (scale === 'token-range') {
      const allowedValues = JSON.parse($input.attr('data-allowed-values') || '[]');
      const index = parseInt($input.val(), 10);
      const resolvedValue = allowedValues[Math.max(index, 0)] || allowedValues[0] || 0;
      $(`#val_${param}`).val(resolvedValue);
      return;
    }

    $(`#val_${param}`).val(parseFloat($input.val()).toFixed(decimals));
  }

  // Clamp and sync the numeric input back into its paired slider.
  function handleNumberInput($input) {
    const param = $input.data('param');
    const decimals = parseInt($input.data('decimals') || '0', 10);
    const scale = $input.data('scale');

    if (scale === 'token-range') {
      const $range = $(`#dyn_${param}`);
      const allowedValues = JSON.parse($range.attr('data-allowed-values') || '[]');
      const resolvedValue = resolveTokenRangeValue($input.val(), allowedValues);
      const resolvedIndex = Math.max(allowedValues.indexOf(resolvedValue), 0);

      $input.val(String(resolvedValue));
      $range.val(resolvedIndex);
      return;
    }

    const min = parseFloat($input.attr('min'));
    const max = parseFloat($input.attr('max'));
    let value = parseFloat($input.val());

    if (Number.isNaN(value)) {
      value = parseFloat($(`#dyn_${param}`).val());
    }

    value = Math.min(max, Math.max(min, value));
    $input.val(value.toFixed(decimals));
    $(`#dyn_${param}`).val(value);
  }

  // Normalize optional numeric inputs while preserving empty disabled states.
  function normalizeOptionalNumericInput($input) {
    if ($input.prop('disabled')) {
      return;
    }

    const rawValue = String($input.val() || '').trim();
    if (!rawValue) {
      return;
    }

    const decimals = parseInt($input.data('decimals') || '0', 10);
    const min = parseFloat($input.attr('min'));
    const max = parseFloat($input.attr('max'));
    let numericValue = decimals === 0 ? parseInt(rawValue, 10) : parseFloat(rawValue);

    if (Number.isNaN(numericValue)) {
      return;
    }

    if (!Number.isNaN(min)) {
      numericValue = Math.max(min, numericValue);
    }
    if (!Number.isNaN(max)) {
      numericValue = Math.min(max, numericValue);
    }

    $input.val(decimals === 0 ? String(Math.round(numericValue)) : numericValue.toFixed(decimals));
  }

  // Show or hide one optional parameter input from its toggle state.
  function toggleOptionalParameter($toggle) {
    const targetId = $toggle.data('target');
    const $target = $(`#${targetId}`);
    const $targetContainer = $(`#${targetId}_container`);
    const isEnabled = $toggle.is(':checked');

    $target.prop('disabled', !isEnabled);
    $targetContainer.toggleClass('is-hidden', !isEnabled);
    if (isEnabled) {
      $target.trigger('focus');
    } else {
      $target.val('');
    }
  }

  // Return the chosen tools that can be used in the active model's next request.
  function getSelectedToolServerIds() {
    const availableIds = new Set([...state.availableToolServers, ...state.userMcpToolServers]
      .filter(server => !(server.requires_docker && server.docker_available === false) && !server.connection_error)
      .map(server => normalizeToolServerId(server.id)));
    return Array.from(state.selectedToolServerIds).filter(id => availableIds.has(id));
  }

  return {
    applySelectedToolServerIds,
    clearToolCatalog,
    collectOptionsPayload,
    getSelectedToolServerIds,
    getSupportedParameterDefinitions,
    handleNumberInput,
    handleRangeInput,
    normalizeOptionalNumericInput,
    renderModelParameters,
    reloadAvailableToolServers,
    renderThinkLevelControls,
    renderToolControls,
    resetDynamicPanels,
    showModelPlaceholder,
    setToolSelectionChangedHandler,
    toggleOptionalParameter,
    updateOllamaGpuControls,
    updateThinkControls,
    updateVisibleDividers
  };
}
