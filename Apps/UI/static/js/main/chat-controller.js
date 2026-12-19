// Copyright NEXTGGTECH. Elastic License 2.0.

import { deleteJson, getJson, isTransientRequestError, patchJson, postJson } from './api.js';
import { intlLocaleTag, t } from './i18n.js';
import { confirmDialog, largeTextDialog, messageDialog, textDialog } from '../ui/dialogs.js';

// Chat controller.
// Create the chat workflow controller for sending, loading, and mutating chats.
export function createChatController(context, dependencies) {
  const {
    attachmentUi,
    engineManager,
    historyUi,
    messagesUi,
    parametersUi,
    skillsUi
  } = dependencies;
  const { dom, state } = context;
  const contextUsagePollIntervalMs = 2000;
  let contextUsageTimer = null;
  let contextUsagePollTimer = null;
  let contextUsageRefreshPromise = null;
  let contextCompressionInFlight = false;
  const savedChatKey = 'aslm-chat.open-chat';
  const pendingRequestKey = 'aslm-chat.pending-first-message';
  const draftToolSelectionKey = 'aslm-chat.draft-tools';
  let draftToolSelectionLoad = null;
  const toolSelectionWrites = new Set();
  const visibleGenerations = new Map();
  let viewVersion = 0;
  let navigationVersion = 0;
  let submissionView = -1;
  let streamController = null;
  let hideCompressedIndicator = false;
  let clearCompressedIndicatorAfterNextAssistant = false;
  let sendCooldownUntil = 0;
  const sendCooldownMs = 1500;
  const slashPalette = {
    $input: null,
    $panel: null,
    entries: [],
    activeIndex: 0,
    query: '',
    tokenStart: -1,
    tokenEnd: -1
  };

  // Chat lifecycle helpers.
  // Reset the page into a fresh chat state.
  function startNewChat(pushState) {
    resetVisibleGenerations();
    sessionStorage.removeItem(savedChatKey);
    sessionStorage.removeItem(pendingRequestKey);
    dom.$chatTitle.text(t('chat.newChat', {}, 'New Chat'));
    document.title = t('meta.appTitle', {}, 'ASLM Chat');
    dom.$messagesInner.find('.msg').remove();
    dom.$conversationInput.hide();
    dom.$welcomeScreen.show();
    dom.$chatInput.val('').css('height', 'auto').focus();
    dom.$chatInputConv.val('').css('height', 'auto');
    state.currentChatId = null;
    if (pushState === true) {
      sessionStorage.removeItem(draftToolSelectionKey);
    }
    applyDraftToolSelection();
    refreshDraftToolSelection();
    hideCompressedIndicator = false;
    clearCompressedIndicatorAfterNextAssistant = false;
    historyUi.clearActiveChat();
    dom.$messagesArea.show();
    attachmentUi.clearPendingAttachments();
    messagesUi.updateSendButtons();
    refreshContextUsageNow();

    // Navigate to the new-chat page so the URL reflects it (mirrors loadChat's pushState).
    if (pushState === true && window.location.pathname !== '/') {
      history.pushState({ chatId: null }, '', '/');
    }
  }

  // Keep the draft and each chat's unacknowledged selection separate across navigations.
  function toolSelectionKey(chatId) {
    return chatId ? 'aslm-chat.pending-tools.' + chatId : draftToolSelectionKey;
  }

  // Restore pending choices before applying an older snapshot from the server.
  function readToolSelection(chatId) {
    return JSON.parse(sessionStorage.getItem(toolSelectionKey(chatId)) || 'null');
  }

  // Seed the composer from the last submission unless the current draft has checkbox changes.
  function applyDraftToolSelection() {
    parametersUi.applySelectedToolServerIds(readToolSelection(null) || state.lastUsedToolServerIds);
  }

  // Use the latest server defaults for this draft without overwriting local checkbox changes.
  function refreshDraftToolSelection() {
    const version = viewVersion;
    const request = getJson('/api/chat/', { cache: 'no-store' }).then(function applyPreferences(payload) {
      if (version === viewVersion && !state.currentChatId && Array.isArray(payload?.last_used_tool_server_ids)) {
        state.lastUsedToolServerIds = payload.last_used_tool_server_ids;
        applyDraftToolSelection();
      }
    }).catch(function keepKnownPreferences(error) {
      // The page snapshot still provides a default if the module is temporarily unavailable.
      console.debug('Failed to refresh new chat tool selection:', error);
    }).finally(function finishPreferencesRequest() {
      if (draftToolSelectionLoad === request) {
        draftToolSelectionLoad = null;
      }
    });
    draftToolSelectionLoad = request;
  }

  // Serialize saves per chat and retry a pending change if the module is restarting.
  async function flushToolSelection(chatId) {
    const key = toolSelectionKey(chatId);
    const pending = sessionStorage.getItem(key);
    if (!pending || toolSelectionWrites.has(chatId)) {
      return;
    }

    toolSelectionWrites.add(chatId);
    let retryDelay = 0;
    try {
      await patchJson(`/api/chat/${chatId}/`, { active_tool_server_ids: JSON.parse(pending) }, { keepalive: true });
      if (sessionStorage.getItem(key) === pending) {
        sessionStorage.removeItem(key);
      }
    } catch (error) {
      if (isTransientRequestError(error)) {
        retryDelay = 2000;
      } else {
        if (sessionStorage.getItem(key) === pending) {
          sessionStorage.removeItem(key);
        }
        console.error('Failed to save chat tool selection:', error);
      }
    } finally {
      toolSelectionWrites.delete(chatId);
    }
    if (sessionStorage.getItem(key)) {
      if (retryDelay) {
        window.setTimeout(() => void flushToolSelection(chatId), retryDelay);
      } else {
        void flushToolSelection(chatId);
      }
    }
  }

  // Record explicit checkbox changes immediately, even before a new chat has an ID.
  function saveToolSelection(ids, chatId = state.currentChatId) {
    sessionStorage.setItem(toolSelectionKey(chatId), JSON.stringify(ids));
    if (chatId) {
      void flushToolSelection(chatId);
    }
  }


  // Context usage helpers.
  // Collect both context-usage buttons that are present in the DOM.
  function contextUsageButtons() {
    return [dom.$contextUsageBtn, dom.$contextUsageBtnConv].filter(function keep($el) {
      return $el && $el.length;
    });
  }

  // Sync disabled state on context compression controls.
  function syncContextCompressionButtons() {
    const disabled = !!state.isChatGenerating || contextCompressionInFlight;
    contextUsageButtons().forEach(function syncButton($btn) {
      $btn
        .prop('disabled', disabled)
        .toggleClass('is-disabled', disabled)
        .attr('aria-disabled', disabled ? 'true' : 'false');
    });
  }

  // Format token counts in compact K/M notation for button labels.
  function formatCompactTokens(value) {
    const numericValue = Number(value) || 0;
    if (numericValue >= 1000000) {
      return `${Math.round(numericValue / 100000) / 10} M`;
    }
    if (numericValue >= 1000) {
      return `${Math.round(numericValue / 1000)} K`;
    }
    return numericValue.toLocaleString(intlLocaleTag());
  }

  // Format token counts with full locale grouping for tooltips.
  function formatDetailedTokens(value) {
    return (Number(value) || 0).toLocaleString(intlLocaleTag());
  }

  // Build the short aria-label shown on the context usage ring.
  function buildContextUsageLabel(percent, used, windowTokens) {
    const remaining = Math.max(0, 100 - percent);
    return t('context.usageLabel', {
      percent,
      remaining,
      used: formatCompactTokens(used),
      window: formatCompactTokens(windowTokens)
    }, `Context: ${percent}% used, ${remaining}% remaining. ${formatCompactTokens(used)} / ${formatCompactTokens(windowTokens)} tokens.`);
  }

  // Build the multi-line tooltip shown on hover for the context ring.
  function buildContextUsageTooltip(percent, used, windowTokens) {
    const remaining = Math.max(0, 100 - percent);
    return [
      t('context.windowTitle', {}, 'Context window:'),
      t('context.used', {}, 'Used') + `: ${percent}%`,
      t('context.remaining', {}, 'Remaining') + `: ${remaining}%`,
      `${formatDetailedTokens(used)} / ${formatDetailedTokens(windowTokens)} tokens`
    ].join('\n');
  }

  // Apply ring progress and accessibility text to one context button.
  function updateContextUsageButtonMetrics($btn, percent, label, tooltip) {
    const boundedPercent = Math.max(0, Math.min(100, percent));
    const circumference = 37.7;
    const progress = boundedPercent > 0
      ? Math.max(1.8, (boundedPercent / 100) * circumference)
      : 0;
    $btn
      .css('--context-usage-progress', progress.toFixed(2))
      .removeAttr('title')
      .removeAttr('data-tooltip')
      .attr('data-context-tooltip', tooltip)
      .attr('aria-label', label);
  }

  // Render context usage metrics and warning states on all ring buttons.
  function setContextUsageUi(payload) {
    const ratio = Math.max(0, Math.min(1, Number(payload && payload.ratio) || 0));
    const percent = Math.round(ratio * 100);
    const used = Number(payload && payload.estimated_used_tokens) || 0;
    const windowTokens = Number(payload && payload.context_window_tokens) || 0;
    state.contextUsage = payload || {};
    if (contextCompressionInFlight) {
      contextUsageButtons().forEach(function updateBusy($btn) {
        $btn
          .removeClass('is-warn is-danger is-compressed')
          .addClass('is-compressing')
          .css('--context-usage-progress', '37.7')
          .removeAttr('title')
          .removeAttr('data-tooltip')
          .attr('data-context-tooltip', `${t('context.windowTitle', {}, 'Context window:')}\n${t('context.compressing', {}, 'Compressing context')}`)
          .attr('aria-label', t('context.compressionInProgress', {}, 'Context compression in progress'));
      });
      syncContextCompressionButtons();
      return;
    }
    const compressedActive = payload && payload.compressed_context_active === true;
    const showCompressedIndicator = compressedActive && !hideCompressedIndicator;
    const label = showCompressedIndicator
      ? `${buildContextUsageLabel(percent, used, windowTokens)} ${t('context.compressedActive', {}, 'Compressed context is active.')}`
      : buildContextUsageLabel(percent, used, windowTokens);
    const tooltip = showCompressedIndicator
      ? `${buildContextUsageTooltip(percent, used, windowTokens)}\n${t('context.compressedActiveTooltip', {}, 'Compressed context active')}`
      : buildContextUsageTooltip(percent, used, windowTokens);

    contextUsageButtons().forEach(function updateOne($btn) {
      $btn.removeClass('is-warn is-danger is-compressed is-compressing');
      updateContextUsageButtonMetrics($btn, percent, label, tooltip);
      if (ratio >= 0.9) {
        $btn.addClass('is-danger');
      } else if (ratio >= 0.75) {
        $btn.addClass('is-warn');
      }
      if (showCompressedIndicator) {
        $btn.addClass('is-compressed');
      }
    });
    syncContextCompressionButtons();
  }

  // Toggle the compressing spinner state while a compression request runs.
  function setContextCompressionBusy(isBusy) {
    contextCompressionInFlight = !!isBusy;
    if (contextCompressionInFlight) {
      contextUsageButtons().forEach(function updateBusy($btn) {
        $btn
          .removeClass('is-warn is-danger is-compressed')
          .addClass('is-compressing')
          .css('--context-usage-progress', '37.7')
          .removeAttr('title')
          .removeAttr('data-tooltip')
          .attr('data-context-tooltip', `${t('context.windowTitle', {}, 'Context window:')}\n${t('context.compressing', {}, 'Compressing context')}`)
          .attr('aria-label', t('context.compressionInProgress', {}, 'Context compression in progress'));
      });
      syncContextCompressionButtons();
      return;
    }
    setContextUsageUi(state.contextUsage || {});
  }

  // Read draft text from the active composer for usage estimation.
  function getContextUsageDraftText(overrideText) {
    if (overrideText !== undefined && overrideText !== null) {
      return String(overrideText || '');
    }
    const activeInput = dom.$chatInputConv && dom.$chatInputConv.is(':visible')
      ? dom.$chatInputConv
      : dom.$chatInput;
    return String(activeInput && activeInput.length ? activeInput.val() : '');
  }

  // Fetch fresh context usage metrics from the backend.
  async function refreshContextUsageNow(options) {
    const refreshOptions = options || {};
    const engine = engineManager.getActiveEngine();
    const model = engineManager.getSelectedModelName();
    const chatId = state.currentChatId;
    if (!model || (engine === 'ollama-service' && state.currentModelInfo?.model !== model)) {
      if (state.contextUsage?.model) {
        setContextUsageUi({});
      }
      return state.contextUsage || {};
    }
    if (contextUsageRefreshPromise && !refreshOptions.force) {
      return contextUsageRefreshPromise;
    }

    const requestPromise = (async function refreshUsage() {
      const draftText = getContextUsageDraftText(refreshOptions.draftText);
      const systemPrompt = String(dom.$systemPrompt && dom.$systemPrompt.length ? dom.$systemPrompt.val() : '');
      const instantMode = !requestWantsReasoning(parametersUi.collectOptionsPayload());
      const payload = await getJson(`/api/context_usage/?engine=${encodeURIComponent(engine)}&model=${encodeURIComponent(model)}&chat_id=${encodeURIComponent(chatId || '')}&draft=${encodeURIComponent(draftText)}&system_prompt=${encodeURIComponent(systemPrompt)}&instant_mode=${instantMode ? '1' : '0'}`);
      if (engine === engineManager.getActiveEngine() && model === engineManager.getSelectedModelName()
          && chatId === state.currentChatId) {
        setContextUsageUi(payload || {});
      }
      return payload || {};
    })();
    contextUsageRefreshPromise = requestPromise;

    try {
      return await requestPromise;
    } catch (_error) {
      // keep silent for UI telemetry failures
      return state.contextUsage || {};
    } finally {
      if (contextUsageRefreshPromise === requestPromise) {
        contextUsageRefreshPromise = null;
      }
    }
  }

  // Start periodic context usage refresh while the page is open.
  function startContextUsagePolling() {
    if (contextUsagePollTimer !== null) {
      return;
    }

    contextUsagePollTimer = window.setInterval(function pollContextUsage() {
      refreshContextUsageNow().catch(function ignoreContextUsagePollError() {});
    }, contextUsagePollIntervalMs);
  }

  // Run manual or forced context compression for the active chat.
  async function triggerContextCompression(force) {
    if (state.isChatGenerating || contextCompressionInFlight) {
      return { applied: false, reason: 'busy' };
    }
    if (!state.currentChatId) {
      return { applied: false };
    }
    const draftText = getContextUsageDraftText();
    const $pendingRow = messagesUi.appendCompressionPending();
    setContextCompressionBusy(true);
    try {
      const payload = await postJson('/api/context_compress/', {
        engine: engineManager.getActiveEngine(),
        model: engineManager.getSelectedModelName() || '',
        chat_id: state.currentChatId,
        options: parametersUi.collectOptionsPayload(),
        system_prompt: String(dom.$systemPrompt && dom.$systemPrompt.length ? dom.$systemPrompt.val() : ''),
        draft: draftText,
        force: !!force
      });
      messagesUi.removeCompressionPending($pendingRow);
      if (payload && payload.applied && payload.message) {
        hideCompressedIndicator = false;
        clearCompressedIndicatorAfterNextAssistant = true;
        const message = payload.message;
        messagesUi.appendMessage(
          message.role,
          message.content || '',
          (message.attachments || message.images || []).map(attachmentUi.normalizeAttachment).filter(Boolean),
          message.created_at,
          {
            activitySegments: Array.isArray(message.activity_segments) ? message.activity_segments : [],
            reasoningMode: message.reasoning_mode === true,
            messageId: message.id
          }
        );
      }
      await refreshContextUsageNow({ autoCompress: false });
      return payload || { applied: false };
    } catch (error) {
      messagesUi.removeCompressionPending($pendingRow);
      throw error;
    } finally {
      setContextCompressionBusy(false);
    }
  }

  // Debounce context usage refresh while the user types in the composer.
  function scheduleContextUsageRefresh() {
    if (contextUsageTimer !== null) {
      window.clearTimeout(contextUsageTimer);
    }
    contextUsageTimer = window.setTimeout(function run() {
      contextUsageTimer = null;
      refreshContextUsageNow();
    }, 250);
  }


  // Attachment payload helpers.
  // Normalize pending attachments into the request-safe shape.
  function clonePendingAttachments(attachments) {
    return (attachments || [])
      .map(attachmentUi.normalizeAttachment)
      .filter(Boolean);
  }

  // Resolve attachment metadata into the payload shape expected by the backend.
  async function buildAttachmentPayloads(attachments) {
    const payloads = [];

    for (const attachment of attachments || []) {
      const resolved = await attachmentUi.resolveAttachmentData(attachment);
      if (!resolved) {
        continue;
      }

      // URL attachments: sent without data/base64. Server will fetch content via read_page.
      if (resolved.kind === 'url' || resolved.url) {
        payloads.push({
          kind: 'url',
          name: resolved.name || resolved.url,
          url: resolved.url || resolved.name,
          mime_type: resolved.mimeType || 'text/x-url',
          size_bytes: 0
        });
        continue;
      }

      if (!resolved.base64) {
        continue;
      }
      if (resolved.fileId && resolved.kind !== 'image') {
        continue;
      }

      payloads.push({
        kind: resolved.kind,
        name: resolved.name,
        mime_type: resolved.mimeType,
        size_bytes: resolved.size,
        data: resolved.base64
      });
    }

    return payloads;
  }

  // Collect unique uploaded file ids referenced by pending attachments.
  function collectUploadedFileIds(attachments) {
    const ids = [];
    const seen = new Set();

    (attachments || []).forEach(function collectId(attachment) {
      const normalized = attachmentUi.normalizeAttachment(attachment);
      const fileId = normalized ? String(normalized.fileId || '').trim() : '';
      if (fileId && !seen.has(fileId)) {
        seen.add(fileId);
        ids.push(fileId);
      }
    });

    return ids;
  }


  // Live generation subscriptions.
  // Detach the visible chat and invalidate callbacks that still refer to its old rows.
  function resetVisibleGenerations() {
    navigationVersion += 1;
    viewVersion += 1;
    if (streamController) {
      streamController.abort();
      streamController = null;
    }
    visibleGenerations.clear();
    syncGenerationControls();
  }

  // Drive the composer from the accepted turns in the visible chat.
  function syncGenerationControls() {
    state.isChatGenerating = visibleGenerations.size > 0;
    messagesUi.updateSendButtons();
    messagesUi.updateRegenButtons();
    syncContextCompressionButtons();
  }

  // Update the sidebar without changing the selected chat when a background submission completes.
  function updateChatTitle(chatId, title) {
    const $item = dom.$historyList.find(`.chat-item[data-chat-id="${chatId}"]`);
    if ($item.length) {
      $item.find('.chat-item-title').text(title);
    } else {
      historyUi.prependChatItem(chatId, title, 'just now');
      historyUi.setActiveChat(state.currentChatId || '');
    }
    if (chatId === state.currentChatId) {
      dom.$chatTitle.text(title);
      document.title = `${title} - ASLM`;
    }
  }

  // Track one committed assistant row until its generation reaches a terminal state.
  function trackGeneration(generation, $assistantRow) {
    const $userRow = dom.$messagesInner.find(`.msg.user[data-message-id="${generation.user_message_id}"]`);
    const queued = generation.status === 'queued';
    $assistantRow.toggle(!queued);
    messagesUi.setQueuedMessageState($userRow, queued);
    visibleGenerations.set(generation.id, { generation, $assistantRow, $userRow });
  }

  // Monitor the first unfinished turn in the visible chat. Later turns are ordered on the server.
  function subscribeToVisibleGeneration() {
    if (streamController || !visibleGenerations.size) {
      return;
    }
    const controller = new AbortController();
    streamController = controller;
    const entry = visibleGenerations.values().next().value;
    void readGeneration(entry, controller).finally(function finishSubscription() {
      if (streamController === controller) {
        streamController = null;
        subscribeToVisibleGeneration();
      }
    });
  }

  // Read newline-delimited updates, resuming from the last rendered generation cursor after a disconnect.
  async function readGeneration(entry, controller) {
    const { generation, $assistantRow, $userRow } = entry;
    const signal = controller.signal;
    let cursor = 0;
    let draft = '';
    let paintTimer = null;

    // Batch markdown and tools without delaying the server's progress.
    function schedulePaint() {
      if (paintTimer !== null) {
        return;
      }
      paintTimer = window.setTimeout(function paintStream() {
        paintTimer = null;
        if (signal.aborted) {
          return;
        }
        const area = dom.$messagesArea[0];
        const atBottom = area.scrollHeight - area.clientHeight <= area.scrollTop + 50;
        messagesUi.renderMessageStream($assistantRow, draft);
        if (atBottom) {
          messagesUi.scrollBottom();
        }
      }, 80);
    }

    // Finalize this row from the committed snapshot and move on to the next accepted turn.
    function finish(update) {
      window.clearTimeout(paintTimer);
      if (update.removed) {
        $assistantRow.remove();
      } else {
        $assistantRow.show();
        messagesUi.renderStoredAssistant($assistantRow, update.message, update.generation);
        updateChatTitle(update.chat_id, update.title);
      }
      messagesUi.setQueuedMessageState($userRow, false);
      visibleGenerations.delete(generation.id);
      syncGenerationControls();
      refreshContextUsageNow();
    }

    try {
      while (!signal.aborted) {
        try {
          const response = await fetch(`/api/chat/generations/${generation.id}/events/?after=${cursor}`, { signal });
          if (response.status === 404) {
            finish({ removed: true });
            return;
          }
          if (!response.ok || !response.body) {
            throw new Error(`Generation stream returned ${response.status}`);
          }

          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let pending = '';
          try {
            while (!signal.aborted) {
              const { done, value } = await reader.read();
              if (done || signal.aborted) {
                break;
              }
              pending += decoder.decode(value, { stream: true });
              const lines = pending.split('\n');
              pending = lines.pop();
              for (const line of lines) {
                if (!line) {
                  continue;
                }
                const update = JSON.parse(line);
                if (update.message || update.removed) {
                  finish(update);
                  return;
                }
                generation.status = update.status;
                if (update.assistant) {
                  messagesUi.updateAssistantHeader($assistantRow, update.assistant);
                }
                if (update.status === 'running') {
                  $assistantRow.show();
                  messagesUi.setQueuedMessageState($userRow, false);
                }
                cursor = update.cursor;
                if (update.reset) {
                  draft = '';
                }
                if (update.text || update.reset) {
                  draft += update.text;
                  schedulePaint();
                }
              }
            }
          } finally {
            await reader.cancel().catch(function ignoreClosedStream() {});
            reader.releaseLock();
          }
        } catch (error) {
          if (!signal.aborted) {
            console.debug('Reconnecting to chat generation:', error);
          }
        }
        if (!signal.aborted) {
          await new Promise(function waitToReconnect(resolve) { window.setTimeout(resolve, 300); });
        }
      }
    } finally {
      window.clearTimeout(paintTimer);
    }
  }


  // Request building.
  // Return whether one thinking option value means reasoning should be shown.
  function isReasoningOptionEnabled(value) {
    if (value === undefined || value === null) {
      return false;
    }

    if (typeof value === 'boolean') {
      return value;
    }

    const normalized = String(value).trim().toLowerCase();
    return !!normalized && !['false', '0', 'off', 'no', 'none', 'disabled'].includes(normalized);
  }

  // Snapshot whether the current request is expected to produce reasoning.
  // The assistant row receives this before the first stream chunk, so early
  // tool events render inside the reasoning shell immediately.
  function requestWantsReasoning(options) {
    if (!state.thinkState.supported) {
      return false;
    }

    const safeOptions = options && typeof options === 'object' ? options : {};

    if (state.thinkState.levelSupported) {
      if (Object.prototype.hasOwnProperty.call(safeOptions, state.thinkState.levelParamName)) {
        return isReasoningOptionEnabled(safeOptions[state.thinkState.levelParamName]);
      }
      return isReasoningOptionEnabled(state.thinkState.level);
    }

    if (state.thinkState.toggleSupported) {
      if (Object.prototype.hasOwnProperty.call(safeOptions, state.thinkState.paramName)) {
        return isReasoningOptionEnabled(safeOptions[state.thinkState.paramName]);
      }
      return !!state.thinkState.enabled;
    }

    return false;
  }

  // Capture the engine and options before sending, so a later settings change cannot affect a queued turn.
  function buildSubmission() {
    const engine = engineManager.getActiveEngine();
    const deepResearch = state.deepResearchEnabled === true;
    return {
      request_id: crypto.randomUUID(),
      engine,
      model: engineManager.getSelectedModelName() || state.modelsCache[engine]?.[0] || '',
      options: parametersUi.collectOptionsPayload(),
      system_prompt: dom.$systemPrompt.val(),
      active_tool_server_ids: Array.from(state.selectedToolServerIds),
      tool_server_ids: !deepResearch && state.toolState.supported ? parametersUi.getSelectedToolServerIds() : [],
      deep_research: deepResearch
    };
  }

  // Recover a committed acknowledgement if the connection closed after the server accepted the turn.
  async function submitTurn(url, payload) {
    try {
      return await postJson(url, payload);
    } catch (error) {
      if (error.response) {
        throw error;
      }
      try {
        return await getJson(`/api/chat/generations/${payload.request_id}/`);
      } catch (_lookupError) {
        // The server can deduplicate another attempt with the same request ID.
        return await postJson(url, payload);
      }
    }
  }

  // Commit a new user turn and keep its streaming subscription separate from the send request.
  async function sendMessage(text, $input) {
    const version = viewVersion;
    if (!state.currentChatId && draftToolSelectionLoad) {
      await draftToolSelectionLoad;
      if (version !== viewVersion) {
        return;
      }
    }

    const message = String(text || '');
    const pending = state.attachmentState.pending.slice();
    if (submissionView === viewVersion || Date.now() < sendCooldownUntil
        || (!message.trim() && !pending.length)
        || pending.some(attachment => attachment && ['uploading', 'error'].includes(attachment.status))) {
      return;
    }

    submissionView = version;
    sendCooldownUntil = Date.now() + sendCooldownMs;
    const payload = buildSubmission();
    payload.chat_id = state.currentChatId;
    payload.message = message.trim() ? message : '';
    const attachments = clonePendingAttachments(pending);
    if (!payload.chat_id) {
      sessionStorage.setItem(pendingRequestKey, payload.request_id);
    }

    try {
      payload.attachments = await buildAttachmentPayloads(attachments);
      payload.uploaded_file_ids = collectUploadedFileIds(attachments);
      const accepted = await submitTurn('/api/chat/', payload);
      if (sessionStorage.getItem(pendingRequestKey) === payload.request_id) {
        sessionStorage.removeItem(pendingRequestKey);
      }

      updateChatTitle(accepted.chat_id, accepted.title);
      if (version !== viewVersion) {
        if (state.currentChatId === accepted.chat_id
            && !dom.$messagesInner.find(`.msg.user[data-message-id="${accepted.generation.user_message_id}"]`).length) {
          await loadChat(accepted.chat_id, false, true);
        }
        return;
      }
      if (!state.currentChatId) {
        state.currentChatId = accepted.chat_id;
        const selected = Array.from(state.selectedToolServerIds);
        if (JSON.stringify(selected) !== JSON.stringify(payload.active_tool_server_ids)) {
          saveToolSelection(selected, accepted.chat_id);
        }
        sessionStorage.removeItem(draftToolSelectionKey);
        historyUi.setActiveChat(accepted.chat_id);
        sessionStorage.setItem(savedChatKey, accepted.chat_id);
        updateChatTitle(accepted.chat_id, accepted.title);
        history.pushState({ chatId: accepted.chat_id }, accepted.title, `/chat/${accepted.chat_id}/`);
        dom.$welcomeScreen.hide();
        dom.$conversationInput.show();
      }

      const { generation } = accepted;
      messagesUi.appendMessage('user', payload.message, attachments, null, {
        messageId: generation.user_message_id,
        queued: generation.status === 'queued'
      });
      const $assistantRow = messagesUi.appendMessage('assistant', '', [], accepted.assistant?.created_at, {
        messageId: generation.assistant_message_id,
        assistant: accepted.assistant,
        generation
      });
      $assistantRow.data('reasoningModeEnabled', requestWantsReasoning(payload.options));
      if (generation.status === 'queued' || generation.status === 'running') {
        trackGeneration(generation, $assistantRow);
        subscribeToVisibleGeneration();
      } else {
        await loadChat(accepted.chat_id, false, true);
      }

      if ($input.val() === text) {
        $input.val('').css('height', 'auto');
      }
      state.attachmentState.pending = state.attachmentState.pending.filter(item => !pending.includes(item));
      attachmentUi.rebuildPreviewStrips();
      if ($input[0] === dom.$chatInput[0]) {
        dom.$chatInputConv.focus();
      }
      syncGenerationControls();
      refreshContextUsageNow();
    } catch (error) {
      if (error.response && sessionStorage.getItem(pendingRequestKey) === payload.request_id) {
        sessionStorage.removeItem(pendingRequestKey);
      }
      if (version === viewVersion) {
        await showSubmissionError(error);
      }
    } finally {
      if (submissionView === version) {
        submissionView = -1;
      }
    }
  }

  // Show request-level failures without creating a fake response in the conversation.
  async function showSubmissionError(error) {
    await messageDialog(t('messages.generationFailed'), error.message || t('errors.network'));
  }

  // Stop the visible generation by its accepted ID while keeping the result subscription open.
  async function abortGeneration() {
    const entry = visibleGenerations.values().next().value;
    if (!entry || entry.stopping) {
      return;
    }
    entry.stopping = true;
    try {
      await deleteJson(`/api/chat/generations/${entry.generation.id}/`);
    } catch (error) {
      entry.stopping = false;
      console.error('Failed to stop generation:', error);
    }
  }

  // Regenerate the selected turn on the server and display its new persistent reply row.
  async function queueRegenerationRequest($userRow) {
    const chatId = state.currentChatId;
    const version = viewVersion;
    if (!chatId || state.isChatGenerating || submissionView === version || !$userRow.length) {
      return;
    }

    submissionView = version;
    const payload = buildSubmission();
    payload.user_message_id = $userRow.attr('data-message-id');
    payload.deep_research = false;
    try {
      await submitTurn(`/api/chat/${chatId}/regenerate/`, payload);
      if (viewVersion === version) {
        await loadChat(chatId, false, true);
      }
    } catch (error) {
      if (viewVersion === version) {
        await showSubmissionError(error);
      }
    } finally {
      if (submissionView === version) {
        submissionView = -1;
      }
    }
  }

  // Regenerate the most recent user turn.
  function regenerateLastResponse() {
    return queueRegenerationRequest(dom.$messagesInner.find('.msg.user').last());
  }

  // Regenerate a particular user turn.
  function regenerateFromUserMessage($userMsg) {
    return queueRegenerationRequest($userMsg);
  }


  // Composer wiring.
  // Slash command palette helpers.
  function closeSlashPalette() {
    if (slashPalette.$panel) {
      slashPalette.$panel.remove();
    }
    slashPalette.$panel = null;
    slashPalette.$input = null;
    slashPalette.entries = [];
    slashPalette.activeIndex = 0;
    slashPalette.query = '';
    slashPalette.tokenStart = -1;
    slashPalette.tokenEnd = -1;
  }

  // Shared icon resolver for tool server rows in the slash palette.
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
    if (server && server.user_mcp) {
      return 'is-mcp';
    }
    return 'is-generic-tool';
  }

  // Read the current slash token from a textarea caret position.
  function getSlashToken($input) {
    const inputEl = $input && $input[0];
    if (!inputEl) {
      return null;
    }
    const value = String($input.val() || '');
    const caret = Number(inputEl.selectionStart || 0);
    const before = value.slice(0, caret);
    const match = before.match(/(?:^|\s)\/([^\s]*)$/);
    if (!match) {
      return null;
    }
    const tokenStart = caret - match[0].trimStart().length;
    return {
      query: String(match[1] || '').toLowerCase(),
      tokenStart,
      tokenEnd: caret
    };
  }

  // Return the live tool catalog grouped for the slash menu.
  function getSlashToolSources() {
    return { tools: state.availableToolServers, mcp: state.userMcpToolServers };
  }

  // Check whether the selected engine/model can receive tool definitions.
  function modelSupportsToolsForSlash() {
    if (!state.toolState || state.toolState.supported !== true) {
      return false;
    }
    if (state.currentModelInfo && state.currentModelInfo.supports_tool_calling === false) {
      return false;
    }
    return true;
  }

  // Explain why a tool row cannot be applied from the slash palette.
  function slashToolUnavailableReason(server) {
    if (!modelSupportsToolsForSlash()) {
      return t('tools.unsupportedByModel', null, 'Model does not support tools');
    }
    if (server && server.requires_docker && server.docker_available === false) {
      return t('tools.dockerRequiredShort', null, 'Docker required');
    }
    return '';
  }

  // Build the canonical slash command for one tool server id.
  function slashToolCommand(serverId) {
    return serverId === 'web_search' ? '/search ' : `/tool ${serverId} `;
  }

  // Build the small right-side status chip for one tool row.
  function slashEntryStatus(server, unavailableReason) {
    const serverId = String(server && server.id || '').trim();
    if (unavailableReason) {
      return '';
    }
    if (serverId && state.selectedToolServerIds && state.selectedToolServerIds.has(serverId)) {
      return t('common.enabled', null, 'Enabled');
    }
    if (server && server.user_mcp) {
      const count = Number(server.tool_count || (server.tools || []).length || 0);
      return count > 0 ? t('mcp.toolCountShort', { count }, `${count} tools`) : '';
    }
    return '';
  }

  // Convert one tool or MCP server into a slash palette entry.
  function buildSlashToolEntry(server, section) {
    const serverId = String(server && server.id || '').trim();
    if (!serverId || serverId.toLowerCase() === 'deep_research') {
      return null;
    }
    const unavailableReason = slashToolUnavailableReason(server);
    const command = slashToolCommand(serverId);
    return {
      kind: section,
      section,
      command,
      iconClass: toolServerIconClass(server),
      title: String(server && server.name || serverId),
      detail: command.trim(),
      status: slashEntryStatus(server, unavailableReason),
      disabled: Boolean(unavailableReason),
      serverId,
      requiresDocker: Boolean(server && server.requires_docker),
      dockerUnavailable: Boolean(server && server.requires_docker && server.docker_available === false),
      keywords: `${command} ${serverId} ${server && server.name ? server.name : ''}`
    };
  }

  // Match slash entries by prefix only, like command autocomplete.
  function slashMatchesQuery(entry, needle) {
    if (!needle) {
      return true;
    }
    const haystack = `${entry.command} ${entry.title} ${entry.detail} ${entry.keywords}`
      .toLowerCase()
      .split(/[^a-z0-9_.-]+/)
      .filter(Boolean);
    return haystack.some(function matchToken(token) {
      return token.startsWith(needle);
    });
  }

  // Build all visible slash entries for the current token.
  function buildSlashEntries(query) {
    const entries = [];
    const sources = getSlashToolSources();

    sources.tools.forEach(function addTool(server) {
      const entry = buildSlashToolEntry(server, 'tools');
      if (entry) {
        entries.push(entry);
      }
    });

    sources.mcp.forEach(function addMcp(server) {
      const entry = buildSlashToolEntry(server, 'mcp');
      if (entry) {
        entries.push(entry);
      }
    });

    const folders = skillsUi && typeof skillsUi.getSkillFolders === 'function'
      ? skillsUi.getSkillFolders()
      : [];
    (Array.isArray(folders) ? folders : []).forEach(function addSkill(folder) {
      if (!folder) {
        return;
      }
      const name = String(folder.name || '').trim();
      if (!name) {
        return;
      }
      const skillDisabled = folder.enabled === false;
      entries.push({
        kind: 'skill',
        section: 'skills',
        command: `/skill ${name} `,
        iconClass: 'is-skills-file',
        title: String(folder.title || name),
        skillName: name,
        detail: `/skill ${name}`,
        status: skillDisabled ? t('skills.disabledShort', null, 'Disabled') : '',
        disabled: skillDisabled,
        keywords: `/skill ${name} ${folder.title || ''}`
      });
    });

    // The palette scrolls, so every matching entry stays visible.
    const needle = String(query || '').trim().toLowerCase();
    return entries.filter(function matchEntry(entry) {
      return slashMatchesQuery(entry, needle);
    });
  }

  // Find the first command that can actually be inserted.
  function firstEnabledSlashEntryIndex(entries) {
    return Math.max(0, entries.findIndex(function findEnabled(entry) {
      return !entry.disabled;
    }));
  }

  // Keep keyboard focus on an enabled row when possible.
  function clampSlashActiveIndex(entries, currentIndex) {
    if (!entries.length) {
      return 0;
    }
    const currentEntry = entries[currentIndex];
    if (currentEntry && !currentEntry.disabled) {
      return currentIndex;
    }
    return firstEnabledSlashEntryIndex(entries);
  }

  // Move the active keyboard row while skipping disabled commands.
  function moveSlashActive(delta) {
    const entries = slashPalette.entries;
    if (!entries.length || entries.every(function allDisabled(entry) { return entry.disabled; })) {
      return;
    }
    let index = slashPalette.activeIndex;
    for (let step = 0; step < entries.length; step += 1) {
      index = (index + delta + entries.length) % entries.length;
      if (!entries[index].disabled) {
        slashPalette.activeIndex = index;
        return;
      }
    }
  }

  // Return the visual section title for one slash entry group.
  function slashSectionLabel(section) {
    if (section === 'mcp') {
      return t('settings.mcp', null, 'MCP');
    }
    if (section === 'skills') {
      return t('settings.skills', null, 'Skills');
    }
    return t('settings.tools', null, 'Tools');
  }

  // Re-check Docker availability and refresh tool metadata in place.
  async function refreshDockerForSlash(ev) {
    ev.preventDefault();
    ev.stopPropagation();
    const $btn = $(ev.currentTarget);
    if ($btn.hasClass('is-loading')) {
      return;
    }
    $btn.addClass('is-loading');
    try {
      await postJson('/api/docker_status/refresh/', {});
      if (parametersUi && typeof parametersUi.reloadAvailableToolServers === 'function') {
        await parametersUi.reloadAvailableToolServers();
      }
    } catch (_error) {
      // The next render reflects the current server-side status if it changed.
    } finally {
      $btn.removeClass('is-loading');
      if (slashPalette.$input && slashPalette.$input.length) {
        updateSlashPalette(slashPalette.$input);
      }
    }
  }

  // Render one slash palette row.
  function renderSlashEntry(entry, index) {
    const $row = $('<div class="slash-command-row" role="option" tabindex="-1">')
      .toggleClass('is-active', index === slashPalette.activeIndex)
      .toggleClass('is-disabled', Boolean(entry.disabled))
      .attr('aria-selected', index === slashPalette.activeIndex ? 'true' : 'false')
      .attr('aria-disabled', entry.disabled ? 'true' : 'false');
    $row.append($('<span class="composer-tool-icon slash-command-icon" aria-hidden="true">').addClass(entry.iconClass));

    const $text = $('<span class="slash-command-text">');
    const $main = $('<span class="slash-command-main">');
    $main.append($('<span class="slash-command-title">').text(entry.title));
    if (entry.status) {
      $main.append($('<span class="slash-command-status">')
        .toggleClass('is-warning', Boolean(entry.disabled))
        .toggleClass('is-enabled', !entry.disabled && state.selectedToolServerIds && state.selectedToolServerIds.has(entry.serverId))
        .text(entry.status));
    }
    $text.append($main);
    $text.append($('<span class="slash-command-detail">').text(entry.detail));
    $row.append($text);

    if (entry.dockerUnavailable) {
      const $refresh = $('<button type="button" class="slash-command-refresh" aria-label="Re-check Docker" title="Re-check Docker">');
      $refresh.append('<span class="composer-tool-refresh-icon" aria-hidden="true"></span>');
      $refresh.on('mousedown click', function stopRefreshPointer(pointerEv) {
        pointerEv.stopPropagation();
      });
      $refresh.on('click', refreshDockerForSlash);
      $row.append($refresh);
    }

    $row.on('mousedown', function onMouseDown(ev) {
      ev.preventDefault();
    });
    $row.on('click', function onClick(ev) {
      ev.preventDefault();
      applySlashEntry(index);
    });
    return $row;
  }

  // Render one slash palette section with its divider and rows.
  function renderSlashSection($panel, section, entries) {
    if (!entries.length) {
      return;
    }
    const $section = $('<div class="slash-command-section">');
    $section.append($('<div class="slash-command-section-title">').text(slashSectionLabel(section)));
    entries.forEach(function appendEntry(entry) {
      const index = slashPalette.entries.indexOf(entry);
      $section.append(renderSlashEntry(entry, index));
    });
    $panel.append($section);
  }

  // Render or update the slash palette for the current composer token.
  function renderSlashPalette($input, token) {
    const entries = buildSlashEntries(token.query);
    if (!entries.length) {
      closeSlashPalette();
      return;
    }

    const queryChanged = slashPalette.query !== token.query;
    slashPalette.$input = $input;
    slashPalette.entries = entries;
    slashPalette.query = token.query;
    slashPalette.activeIndex = queryChanged
      ? firstEnabledSlashEntryIndex(entries)
      : clampSlashActiveIndex(entries, Math.min(slashPalette.activeIndex, entries.length - 1));
    slashPalette.tokenStart = token.tokenStart;
    slashPalette.tokenEnd = token.tokenEnd;

    if (!slashPalette.$panel) {
      slashPalette.$panel = $('<div class="slash-command-palette" role="listbox" aria-label="Slash commands">');
      $input.closest('.input-wrapper').append(slashPalette.$panel);
    }

    slashPalette.$panel.empty();
    ['tools', 'mcp', 'skills'].forEach(function renderSection(section) {
      renderSlashSection(
        slashPalette.$panel,
        section,
        entries.filter(function filterBySection(entry) {
          return entry.section === section;
        })
      );
    });
  }

  // Open, update, or close the slash palette after composer input changes.
  function updateSlashPalette($input) {
    const token = getSlashToken($input);
    if (!token) {
      closeSlashPalette();
      return;
    }
    renderSlashPalette($input, token);
  }

  // Insert the selected slash command as inline text at the typed token.
  // The command stays part of the message, so the backend sees it at the
  // exact position where the user wrote it.
  function applySlashEntry(index) {
    const entry = slashPalette.entries[index];
    const $input = slashPalette.$input;
    if (!entry || !$input || !$input.length) {
      closeSlashPalette();
      return;
    }
    if (entry.disabled) {
      return;
    }
    const value = String($input.val() || '');
    const before = value.slice(0, slashPalette.tokenStart);
    const after = value.slice(slashPalette.tokenEnd).replace(/^[ \t]+/, '');
    const insertion = String(entry.command || '');
    const nextValue = `${before}${insertion}${after}`;
    const caret = before.length + insertion.length;
    $input.val(nextValue);
    const inputEl = $input[0];
    if (inputEl && inputEl.setSelectionRange) {
      inputEl.setSelectionRange(caret, caret);
    }
    closeSlashPalette();
    $input.trigger('input').trigger('focus');
  }

  // Handle keyboard navigation while the slash palette is open.
  function handleSlashPaletteKeydown(event) {
    if (!slashPalette.$panel || !slashPalette.entries.length) {
      return false;
    }
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      moveSlashActive(1);
      renderSlashPalette(slashPalette.$input, {
        query: slashPalette.query,
        tokenStart: slashPalette.tokenStart,
        tokenEnd: slashPalette.tokenEnd
      });
      return true;
    }
    if (event.key === 'ArrowUp') {
      event.preventDefault();
      moveSlashActive(-1);
      renderSlashPalette(slashPalette.$input, {
        query: slashPalette.query,
        tokenStart: slashPalette.tokenStart,
        tokenEnd: slashPalette.tokenEnd
      });
      return true;
    }
    if (event.key === 'Enter' || event.key === 'Tab') {
      event.preventDefault();
      applySlashEntry(slashPalette.activeIndex);
      return true;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      closeSlashPalette();
      return true;
    }
    return false;
  }

  // Bind one textarea and send button pair to the chat workflow.
  function wireInput($input, $button) {
    $input.on('input', function onInput() {
      // Any composer edit ends the insert-as-text window of pending pasted artifacts.
      attachmentUi.invalidatePasteInsertions();
      this.style.height = 'auto';
      this.style.height = `${Math.min(this.scrollHeight, 200)}px`;
      messagesUi.updateSendButtons();
      scheduleContextUsageRefresh();
      updateSlashPalette($input);
    });

    $input.on('keydown', function onKeyDown(event) {
      if (handleSlashPaletteKeydown(event)) {
        return;
      }
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();

        if (!$button.prop('disabled')) {
          closeSlashPalette();
          void sendMessage($input.val(), $input);
        }
      }
    });

    $input.on('blur', function onBlur() {
      // Row clicks keep focus because the palette swallows mousedown, so a
      // real blur means the user moved on and the palette should close.
      if (slashPalette.$input && slashPalette.$input[0] === this) {
        closeSlashPalette();
      }
    });

    $input.on('paste', function onPaste(event) {
      const clipboardData = event.originalEvent && event.originalEvent.clipboardData
        ? event.originalEvent.clipboardData
        : event.clipboardData;
      if (attachmentUi.handleClipboardPaste(clipboardData, { input: $input })) {
        event.preventDefault();
      }
    });

    $button.on('click', function onClick() {
      if ($button.hasClass('stop-btn') && state.isChatGenerating) {
        abortGeneration();
        return;
      }

      if (!$button.prop('disabled')) {
        closeSlashPalette();
        void sendMessage($input.val(), $input);
      }
    });
  }


  // Chat history loading.
  // Restore a chat on page reload or when ASLM revisits the WebView at the module root.
  async function restoreOpenChat(preloadChatId) {
    const version = navigationVersion;
    let chatId = preloadChatId ? String(preloadChatId) : sessionStorage.getItem(savedChatKey);
    const pendingId = sessionStorage.getItem(pendingRequestKey);
    let recoveredFirstTurn = false;
    applyDraftToolSelection();

    // A reloaded document can ask about the first turn before its commit is visible.
    if (!preloadChatId && pendingId) {
      for (let attempt = 0; attempt < 4 && navigationVersion === version; attempt += 1) {
        try {
          const accepted = await getJson(`/api/chat/generations/${pendingId}/`);
          chatId = accepted.chat_id;
          recoveredFirstTurn = true;
          break;
        } catch (error) {
          if (error.response?.status !== 404) {
            break;
          }
          await new Promise(resolve => window.setTimeout(resolve, 150));
        }
      }
    }
    if (chatId && navigationVersion === version && await loadChat(chatId, false)) {
      const recoveredDraft = recoveredFirstTurn && readToolSelection(null);
      if (recoveredDraft) {
        parametersUi.applySelectedToolServerIds(recoveredDraft);
        saveToolSelection(recoveredDraft, chatId);
        sessionStorage.removeItem(draftToolSelectionKey);
      }
      history.replaceState({ chatId }, document.title, `/chat/${chatId}/`);
    }
  }

  // Load the persisted conversation and attach its unfinished turns to the visible message rows.
  async function loadChat(chatId, pushState, forceReload) {
    if (!chatId) {
      return false;
    }
    const version = ++navigationVersion;
    if (state.currentChatId === chatId && !forceReload) {
      return true;
    }

    const pendingSelection = readToolSelection(chatId);
    try {
      const data = await getJson(`/api/chat/${chatId}/`, { cache: 'no-store' });
      if (version !== navigationVersion || !Array.isArray(data.messages)) {
        return false;
      }

      resetVisibleGenerations();
      sessionStorage.removeItem(pendingRequestKey);
      const sameChat = state.currentChatId === chatId;
      state.currentChatId = chatId;
      sessionStorage.setItem(savedChatKey, chatId);
      hideCompressedIndicator = false;
      clearCompressedIndicatorAfterNextAssistant = false;
      historyUi.setActiveChat(chatId);
      if (!sameChat) {
        parametersUi.applySelectedToolServerIds(readToolSelection(chatId) || pendingSelection || data.active_tool_server_ids);
      }
      void flushToolSelection(chatId);
      updateChatTitle(chatId, data.title);

      if (pushState !== false) {
        history.pushState({ chatId }, data.title, `/chat/${chatId}/`);
      }

      dom.$messagesInner.find('.msg').remove();
      dom.$welcomeScreen.hide();
      dom.$messagesArea.show();
      dom.$conversationInput.show();

      const storedMessages = data.messages.map(function buildStoredMessage(message) {
        return {
          role: message.role,
          text: message.content,
          attachments: (message.attachments || message.images || []).map(attachmentUi.normalizeAttachment).filter(Boolean),
          timestamp: message.created_at,
          options: {
            activitySegments: message.activity_segments || [],
            reasoningMode: message.reasoning_mode === true,
            messageId: message.id,
            branchLinks: message.branch_links || [],
            assistant: message.role === 'assistant' ? message : null,
            generation: message.generation
          }
        };
      });

      const rows = messagesUi.appendMessages(storedMessages);
      data.messages.forEach(function resumeUnfinishedTurn(message, index) {
        const generation = message.generation;
        if (generation && ['queued', 'running'].includes(generation.status)) {
          trackGeneration(generation, rows[index]);
        }
      });
      syncGenerationControls();
      subscribeToVisibleGeneration();
      refreshContextUsageNow();
      return true;
    } catch (error) {
      if (version === navigationVersion) {
        console.error('Failed to load chat history:', error);
      }
      return false;
    }
  }

  // Rename the chat currently targeted by the history menu.
  async function renameActiveMenuChat() {
    const $item = historyUi.getActiveMenuTarget();
    if (!$item) {
      return;
    }

    const chatId = $item.data('chat-id');
    const currentTitle = $item.find('.chat-item-title').text();
    historyUi.closeChatMenu();

    const newTitle = await textDialog({
      title: t('chat.renameTitle', null, 'Rename chat'),
      label: t('chat.renameLabel', null, 'Chat name'),
      value: currentTitle,
      confirmText: t('sidebar.rename', null, 'Rename')
    });
    if (!newTitle || !newTitle.trim() || newTitle.trim() === currentTitle) {
      return;
    }

    try {
      const data = await patchJson(`/api/chat/${chatId}/rename/`, {
        title: newTitle.trim()
      });
      if (!data.ok) {
        return;
      }

      $item.find('.chat-item-title').text(data.title);
      if (chatId === state.currentChatId) {
        dom.$chatTitle.text(data.title);
        document.title = `${data.title} - ASLM`;
      }
    } catch (error) {
      console.error('Failed to rename chat:', error);
    }
  }

  // Delete the chat currently targeted by the history menu.
  async function deleteActiveMenuChat() {
    const $item = historyUi.getActiveMenuTarget();
    if (!$item) {
      return;
    }

    const chatId = $item.data('chat-id');
    const title = $item.find('.chat-item-title').text();
    historyUi.closeChatMenu();

    const confirmed = await confirmDialog({
      title: t('confirm.deleteChatTitle', null, 'Delete chat'),
      message: t('confirm.deleteChatNamed', { title }, `Delete "${title}"?`),
      confirmText: t('sidebar.delete', null, 'Delete'),
      danger: true
    });
    if (!confirmed) {
      return;
    }

    try {
      const data = await deleteJson(`/api/chat/${chatId}/delete/`);
      if (!data.ok) {
        return;
      }

      historyUi.removeChatItem(chatId);
      if (chatId === state.currentChatId) {
        startNewChat(true);
      }
    } catch (error) {
      console.error('Failed to delete chat:', error);
    }
  }

  // Download the chat selected in the sidebar as a portable ZIP archive.
  function downloadActiveMenuChat() {
    const $item = historyUi.getActiveMenuTarget();
    if (!$item) {
      return;
    }
    const chatId = String($item.data('chat-id') || '');
    historyUi.closeChatMenu();
    if (!chatId) {
      return;
    }
    const link = document.createElement('a');
    link.href = `/api/chat/${chatId}/export/`;
    link.download = '';
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  // Create and immediately open a linked conversation branch.
  async function branchFromMessage($message) {
    if (state.isChatGenerating) {
      return;
    }
    const messageId = $message && $message.length ? $message.attr('data-message-id') : '';
    if (!messageId) {
      return;
    }
    try {
      const data = await postJson(`/api/message/${messageId}/branch/`, {});
      if (!data.ok || !data.chat_id) {
        return;
      }
      historyUi.prependChatItem(data.chat_id, data.title || 'Branch', 'just now');
      await loadChat(data.chat_id, true);
    } catch (error) {
      console.error('Failed to create chat branch:', error);
    }
  }

  // Replace a user message, truncate its stale continuation, then regenerate.
  async function editUserMessage($message) {
    if (!state.currentChatId || state.isChatGenerating || !$message || !$message.hasClass('user')) {
      return;
    }
    const messageId = $message.attr('data-message-id');
    if (!messageId) {
      return;
    }
    const currentText = String($message.find('.msg-bubble').attr('data-raw') || '');
    const editedText = await largeTextDialog({
      title: t('messages.editTitle', null, 'Edit message'),
      label: t('messages.editHint', null, 'The later conversation will be regenerated.'),
      value: currentText,
      confirmText: t('messages.saveAndRegenerate', null, 'Save and regenerate')
    });
    if (editedText === null || editedText === currentText) {
      return;
    }
    try {
      const data = await patchJson(`/api/message/${messageId}/edit/`, { content: editedText });
      if (!data.ok) {
        return;
      }
      const chatId = state.currentChatId;
      await loadChat(chatId, false, true);
      const $updatedRow = dom.$messagesInner.find(`.msg.user[data-message-id="${messageId}"]`).first();
      if ($updatedRow.length) {
        queueRegenerationRequest($updatedRow);
      }
    } catch (error) {
      console.error('Failed to edit user message:', error);
    }
  }

  // Delete one message row and keep the local UI in sync.
  async function deleteMessage($message) {
    const messageId = $message.data('message-id');
    if (!messageId) {
      $message.remove();
      messagesUi.updateRegenButtons();
      return;
    }

    try {
      const data = await deleteJson(`/api/message/${messageId}/delete/`);
      if (data.ok) {
        $message.remove();
        messagesUi.updateRegenButtons();
      }
    } catch (error) {
      console.error('Failed to delete message', messageId, error);
    }
  }

  return {
    abortGeneration,
    branchFromMessage,
    deleteActiveMenuChat,
    deleteMessage,
    downloadActiveMenuChat,
    editUserMessage,
    loadChat,
    restoreOpenChat,
    regenerateFromUserMessage,
    regenerateLastResponse,
    renameActiveMenuChat,
    sendMessage,
    saveToolSelection,
    startNewChat,
    wireInput,
    refreshContextUsageNow,
    startContextUsagePolling,
    triggerContextCompression
  };
}

