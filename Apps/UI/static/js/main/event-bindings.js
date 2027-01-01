// Copyright NEXTGGTECH. Elastic License 2.0.

import { openModelMetadataEditor } from '../ui/model-metadata-editor.js';

// Event bindings.
// Wire all DOM events used by the chat page.
export function bindEventHandlers(context, dependencies) {
  const {
    attachmentsUi,
    chatController,
    deepResearchUi,
    engineManager,
    historyUi,
    messagesUi,
    parametersUi,
    settingsSelectUi
  } = dependencies;
  const { dom, state } = context;
  const rightSidebarStorageKey = 'aslm.settingsSidebarCollapsed';
  const $activityRoots = dom.$messagesInner
    .add($('#reasoningDrawerBody'))
    .add(dom.$toolInspectorModal);

  // Layout helpers.
  // Collapse or expand the right settings sidebar and optionally persist state.
  function setRightSidebarCollapsed(collapsed, persist) {
    dom.$chatShell.toggleClass('settings-collapsed', !!collapsed);
    dom.$sidebarRightToggle
      .attr('aria-expanded', collapsed ? 'false' : 'true')
      .attr('aria-label', collapsed ? 'Expand settings' : 'Collapse settings')
      .attr('title', collapsed ? 'Expand settings' : 'Collapse settings');

    if (persist !== false) {
      try {
        window.localStorage.setItem(rightSidebarStorageKey, collapsed ? '1' : '0');
      } catch (_error) {
        // Ignore storage failures in privacy-restricted contexts.
      }
    }
  }

  try {
    setRightSidebarCollapsed(window.localStorage.getItem(rightSidebarStorageKey) === '1', false);
  } catch (_error) {
    setRightSidebarCollapsed(false, false);
  }

  // Settings section collapse state, persisted per section id in the browser.
  const sectionsStorageKey = 'aslm.settingsSectionsCollapsed';

  // Read the persisted {sectionId: collapsed} map.
  function readSectionCollapseMap() {
    try {
      const parsed = JSON.parse(window.localStorage.getItem(sectionsStorageKey) || '{}');
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch (_error) {
      return {};
    }
  }

  // Persist one section's collapsed state, keyed by its element id.
  function persistSectionCollapsed(sectionId, collapsed) {
    if (!sectionId) {
      return;
    }
    const map = readSectionCollapseMap();
    map[sectionId] = !!collapsed;
    try {
      window.localStorage.setItem(sectionsStorageKey, JSON.stringify(map));
    } catch (_error) {
      // Ignore storage failures in privacy-restricted contexts.
    }
  }

  // Re-apply the saved collapse state to every settings section on load.
  // Sections render hidden until a model loads, but the class survives show/hide.
  function restoreSectionCollapseState() {
    const map = readSectionCollapseMap();
    Object.keys(map).forEach(function applyState(sectionId) {
      const section = document.getElementById(sectionId);
      if (section && section.classList.contains('settings-section')) {
        section.classList.toggle('collapsed', !!map[sectionId]);
      }
    });
  }

  restoreSectionCollapseState();

  // Recent-chats list collapse state, persisted per browser. Expanded by default.
  const historyStorageKey = 'aslm.historyCollapsed';

  // Collapse or expand the recent-chats list and optionally persist the state.
  function setHistoryCollapsed(collapsed, persist) {
    $('#historyToggle')
      .toggleClass('collapsed', !!collapsed)
      .attr('aria-expanded', collapsed ? 'false' : 'true');
    if (persist !== false) {
      try {
        window.localStorage.setItem(historyStorageKey, collapsed ? '1' : '0');
      } catch (_error) {
        // Ignore storage failures in privacy-restricted contexts.
      }
    }
  }

  try {
    setHistoryCollapsed(window.localStorage.getItem(historyStorageKey) === '1', false);
  } catch (_error) {
    setHistoryCollapsed(false, false);
  }

  $(document).on('click', '#historyToggle', function onHistoryToggleClick() {
    setHistoryCollapsed(!$(this).hasClass('collapsed'), true);
  });

  // Chat shell events.
  dom.$newChatBtn.on('click', function onNewChatClick(event) {
    if ($(this).attr('href') === '/') {
      event.preventDefault();
      chatController.startNewChat(true);
    }
  });

  dom.$messagesInner.on('click', '.msg-regen-btn', function onRegenClick() {
    const $msg = $(this).closest('.msg');

    if ($msg.hasClass('user')) {
      chatController.regenerateFromUserMessage($msg);
      return;
    }

    chatController.regenerateLastResponse();
  });

  dom.$messagesInner.on('click', '.msg-copy-btn', function onCopyClick() {
    messagesUi.copyMessage($(this));
  });

  dom.$messagesInner.on('click', '.msg-branch-btn', function onBranchClick() {
    chatController.branchFromMessage($(this).closest('.msg'));
  });

  dom.$messagesInner.on('click', '.msg-edit-btn', function onEditMessageClick() {
    chatController.editUserMessage($(this).closest('.msg'));
  });

  dom.$messagesInner.on('click', '.msg-branch-link', function onBranchLinkClick(event) {
    event.preventDefault();
    chatController.loadChat($(this).attr('data-chat-link'), true);
  });

  dom.$messagesInner.on('click', '.msg-sources-btn', function onSourcesClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.openSourcesDrawer($(this));
  });

  $activityRoots.on('click', '.md-code-copy-btn', function onMarkdownCodeCopyClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.copyCodeBlock($(this));
  });

  $activityRoots.on('click', '.md-code-view-btn', function onMarkdownCodeViewClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.setCodeBlockView($(this));
  });

  dom.$messagesInner.on('click', '.msg-delete-btn', function onDeleteClick() {
    chatController.deleteMessage($(this).closest('.msg'));
  });

  dom.$sidebarRightToggle.on('click', function onRightSidebarToggleClick() {
    setRightSidebarCollapsed(!dom.$chatShell.hasClass('settings-collapsed'), true);
  });

  $(document).on('click', '#contextUsageBtn, #contextUsageBtnConv', function onContextUsageClick(event) {
    event.preventDefault();
    if ($(this).prop('disabled') || state.isChatGenerating) {
      return;
    }
    chatController.triggerContextCompression(true).catch(function onContextCompressionError(error) {
      console.error('Failed to compress context:', error);
    });
  });


  // Composer menu helpers.
  // Hide both welcome and conversation composer popovers.
  function closeComposerMenus() {
    dom.$composerMenuPopover.add(dom.$composerMenuPopoverConv).hide();
    dom.$composerMenuBtn.add(dom.$composerMenuBtnConv)
      .removeClass('is-open')
      .attr('aria-expanded', 'false');
  }

  // Hide both thinking-level dropdown menus.
  function closeThinkLevelMenus() {
    dom.$thinkLevelSelector.add(dom.$thinkLevelSelectorConv)
      .removeClass('is-open')
      .find('.think-level-menu')
      .hide();
    dom.$thinkLevelSelector.add(dom.$thinkLevelSelectorConv)
      .find('.think-toggle-btn')
      .attr('aria-expanded', 'false');
  }

  // Open one composer menu popover and close competing menus.
  function toggleComposerMenu($button, $popover) {
    const willOpen = !$popover.is(':visible');
    closeComposerMenus();
    closeThinkLevelMenus();
    if (!willOpen) {
      return;
    }
    $popover.show();
    $button.addClass('is-open').attr('aria-expanded', 'true');
  }

  dom.$composerMenuBtn.on('click', function onComposerMenuClick(event) {
    event.preventDefault();
    event.stopPropagation();
    toggleComposerMenu(dom.$composerMenuBtn, dom.$composerMenuPopover);
  });

  dom.$composerMenuBtnConv.on('click', function onComposerMenuConvClick(event) {
    event.preventDefault();
    event.stopPropagation();
    toggleComposerMenu(dom.$composerMenuBtnConv, dom.$composerMenuPopoverConv);
  });

  $(document).on('click', function onComposerMenuDocumentClick(event) {
    if (!$(event.target).closest('.composer-menu-popover, .composer-menu-btn, .composer-skills-flyout').length) {
      closeComposerMenus();
    }
    if (!$(event.target).closest('.think-level-selector').length) {
      closeThinkLevelMenus();
    }
  });

  $(document).on('keydown', function onComposerMenuKeydown(event) {
    if (event.key === 'Escape') {
      closeComposerMenus();
      closeThinkLevelMenus();
    }
  });

  $activityRoots.on('click', '.msg-shared-file-reveal', function onSharedFileRevealClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.revealSharedFile($(this));
  });

  $activityRoots.on('keydown', '.msg-shared-file-reveal', function onSharedFileRevealKeyDown(event) {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    messagesUi.revealSharedFile($(this));
  });

  $activityRoots.on('click', '.msg-search-chip:not(.msg-search-chip--more)', function onSearchChipClick(event) {
    event.stopPropagation();
  });

  $activityRoots.on('click', '.msg-citation-chip', function onCitationChipClick(event) {
    event.stopPropagation();
  });

  $activityRoots.on('click', '.msg-search-chip--more', function onSearchMoreClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.toggleSearchSources($(this));
  });

  $activityRoots.on('click', [
    '.msg-tool-call-card[data-tool-segment-index]',
    '.msg-reasoning-tool-row[data-tool-segment-index]',
    '.msg-deep-research-card[data-tool-segment-index]'
  ].join(', '), function onToolCardClick(event) {
    if ($(event.target).closest('.msg-search-chip, .msg-write-card, .msg-edit-card, a, button, textarea, details, summary').length) {
      return;
    }
    messagesUi.openToolInspectorFromCard($(this));
  });

  $activityRoots.on('keydown', '.msg-deep-research-card[data-tool-segment-index]', function onResearchCardKeyDown(event) {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    if ($(event.target).is('button, textarea, input')) {
      return;
    }
    event.preventDefault();
    messagesUi.openToolInspectorFromCard($(this));
  });

  // Deep Research controls live both on the compact card and in the inspector.
  $(document).on('click', '[data-deep-research-action]', function onResearchActionClick(event) {
    event.preventDefault();
    event.stopPropagation();
    deepResearchUi.handleAction($(this)).catch(function onResearchControlError(error) {
      console.error('Deep Research control failed:', error);
    });
  });

  $(document).on('keydown', '.deep-research-report-preview[data-deep-research-action="open-report"]', function onResearchReportPreviewKeyDown(event) {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    deepResearchUi.handleAction($(this)).catch(function onResearchReportOpenError(error) {
      console.error('Failed to open Deep Research report:', error);
    });
  });

  $(document).on('click', '.deep-research-download-menu', function keepResearchDownloadMenuOpen(event) {
    event.stopPropagation();
  });

  $(document).on('click', '[data-deep-research-editor-action]', function onResearchEditorActionClick(event) {
    event.preventDefault();
    event.stopPropagation();
    const action = String($(this).attr('data-deep-research-editor-action') || '');
    if (action === 'cancel') {
      deepResearchUi.cancelEdit();
      return;
    }
    if (action === 'save') {
      deepResearchUi.saveEdit().catch(function onResearchPlanSaveError(error) {
        console.error('Failed to save Deep Research plan:', error);
      });
    }
  });

  $(document).on('keydown', '.deep-research-plan-textarea', function onResearchEditorKeyDown(event) {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      deepResearchUi.saveEdit().catch(function onResearchPlanShortcutError(error) {
        console.error('Failed to save Deep Research plan:', error);
      });
    }
  });

  $activityRoots.on('click', '.msg-write-card[data-write-segment-index]', function onWriteCardClick() {
    messagesUi.toggleWriteCard($(this));
  });

  $activityRoots.on('keydown', '.msg-write-card[data-write-segment-index]', function onWriteCardKeyDown(event) {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    event.preventDefault();
    messagesUi.toggleWriteCard($(this));
  });

  $activityRoots.on('click', '.msg-edit-card[data-edit-segment-index]', function onEditCardClick() {
    messagesUi.toggleEditCard($(this));
  });

  $activityRoots.on('keydown', '.msg-edit-card[data-edit-segment-index]', function onEditCardKeyDown(event) {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    event.preventDefault();
    messagesUi.toggleEditCard($(this));
  });

  $activityRoots.on('click', '.msg-sandbox-toggle', function onSandboxToggleClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.toggleSandboxCard($(this));
  });

  $activityRoots.on('click', '.msg-compression-context-btn', function onCompressionContextClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.toggleCompressionContext($(this));
  });

  $activityRoots.on('mousedown', '.msg-write-preview, .msg-edit-preview', function onToolPreviewMouseDown(event) {
    messagesUi.startWritePreviewPan(event, $(this));
  });

  $activityRoots.on('auxclick', '.msg-write-preview, .msg-edit-preview', function onToolPreviewAuxClick(event) {
    if (event.button === 1) {
      event.preventDefault();
      event.stopPropagation();
    }
  });

  dom.$messagesInner.on('click', '.msg-thoughts-toggle', function onThoughtToggleClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.toggleThoughtSection($(this));
  });

  // Reasoning drawer: close button and backdrop.
  $(document).on('click', '#reasoningDrawerClose', function onReasoningDrawerClose() {
    messagesUi.closeReasoningDrawer();
  });

  $(document).on('click', '#reasoningDrawerBackdrop', function onReasoningDrawerBackdropClick() {
    messagesUi.closeReasoningDrawer();
  });

  $(document).on('click', '#sourcesDrawerClose, #sourcesDrawerBackdrop', function onSourcesDrawerClose() {
    messagesUi.closeSourcesDrawer();
  });

  $(document).on('keydown', function onReasoningDrawerKeydown(event) {
    if (event.key !== 'Escape') {
      return;
    }
    if ($('#sourcesDrawer').hasClass('is-open')) {
      messagesUi.closeSourcesDrawer();
    } else if ($('#reasoningDrawer').hasClass('is-open')) {
      messagesUi.closeReasoningDrawer();
    }
  });


  // Attachment events.
  const $dropOverlay = $('<div class="file-drop-overlay" aria-hidden="true"><div class="file-drop-overlay-inner">Drop files to attach</div></div>');
  $('body').append($dropOverlay);

  // Show the full-page file drop highlight overlay.
  function showDropOverlay() {
    $dropOverlay.addClass('is-visible');
    dom.$chatShell.addClass('is-file-dragging');
  }

  // Hide the full-page file drop highlight overlay.
  function hideDropOverlay() {
    $dropOverlay.removeClass('is-visible');
    dom.$chatShell.removeClass('is-file-dragging');
  }

  dom.$imageInput.add(dom.$imageInputConv).on('change', function onAttachmentChange(event) {
    attachmentsUi.handleFileInput(event);
  });

  $(document).on('click', '#attachBtn', function onAttachClick() {
    closeComposerMenus();
    dom.$imageInput.attr('accept', '*/*').prop('disabled', false).trigger('click');
  });

  $(document).on('click', '#attachBtnConv', function onAttachConvClick() {
    closeComposerMenus();
    dom.$imageInputConv.attr('accept', '*/*').prop('disabled', false).trigger('click');
  });

  $(document).on('click', '.img-preview-remove', function onAttachmentRemove(event) {
    event.stopPropagation();
    const index = $(this).closest('[data-idx]').data('idx');
    attachmentsUi.removePendingAttachment(index);
  });

  // Click anywhere on a pasted file chip (except the remove X) opens the editor.
  // This makes the entire attachment widget clickable for editing the pasted content.
  $(document).on('click', '.file-preview-chip.is-pasted', function onPastedFileClick(event) {
    if ($(event.target).closest('.img-preview-remove, .file-preview-insert-text').length) {
      return;
    }
    const index = $(this).closest('[data-idx]').data('idx');
    attachmentsUi.editPastedAttachment(index);
  });

  // Turn a pending pasted chip back into composer text instead of opening the editor.
  $(document).on('click', '.file-preview-insert-text', function onInsertPastedAsText(event) {
    event.stopPropagation();
    const index = $(this).closest('[data-idx]').data('idx');
    attachmentsUi.insertPastedAttachmentAsText(index);
  });

  // Open a read-only viewer for a sent pasted-text attachment card.
  $(document).on('click', '.msg-upload-file-chip.is-pasted', function onSentPastedClick() {
    const $card = $(this);
    const index = Number($card.attr('data-attachment-index'));
    const attachments = $card.closest('.msg-bubble').data('attachments') || [];
    if (!Number.isInteger(index) || index < 0 || index >= attachments.length) {
      return;
    }
    attachmentsUi.viewPastedAttachment(attachments[index]);
  });

  // Activate the sent pasted-text card from the keyboard as a button.
  $(document).on('keydown', '.msg-upload-file-chip.is-pasted', function onSentPastedKeyDown(event) {
    if (event.key !== 'Enter' && event.key !== ' ') {
      return;
    }
    event.preventDefault();
    $(this).trigger('click');
  });


  // File drag-and-drop helpers.
  // Read the DataTransfer object from a native or jQuery event.
  function getDragDataTransfer(event) {
    return event && (event.dataTransfer || (event.originalEvent && event.originalEvent.dataTransfer));
  }

  // Report whether the skills manager modal is currently open.
  function isSkillsManagerOpen() {
    return document.body.classList.contains('skills-manager-open');
  }

  // Report whether a drag event is over the skills import dropzone.
  function isOverSkillsImportSurface(event) {
    const el = event && (event.target || (event.nativeEvent && event.nativeEvent.target));
    return !!(el && el.closest && (
      el.closest('.skills-import-dropzone')
      || el.closest('.skills-add-dialog')
    ));
  }

  // Highlight the chat drop overlay while files are dragged over the shell.
  function handleFileDrag(event) {
    const dataTransfer = getDragDataTransfer(event);
    if (!dataTransfer) {
      return;
    }

    // Only accept file drag over the import dropzone — global preventDefault breaks
    // Windows drag-and-drop (ghost icon stuck to cursor after mouseup).
    if (isSkillsManagerOpen()) {
      if (isOverSkillsImportSurface(event)) {
        event.preventDefault();
        dataTransfer.dropEffect = 'copy';
      }
      return;
    }

    event.preventDefault();
    event.stopPropagation();
    dataTransfer.dropEffect = 'copy';
    showDropOverlay();
  }

  // Clear drag highlights when the file drag leaves the window.
  function handleFileDragEnd(event) {
    if (!event) {
      return;
    }
    if (isSkillsManagerOpen()) {
      document.querySelectorAll('.skills-import-dropzone.is-dragover').forEach(function (el) {
        el.classList.remove('is-dragover');
      });
      return;
    }
    if (event.type === 'dragend' || event.type === 'drop') {
      hideDropOverlay();
      return;
    }
    if (event.clientX <= 0 || event.clientY <= 0 || event.clientX >= window.innerWidth || event.clientY >= window.innerHeight) {
      hideDropOverlay();
    }
  }

  // Accept dropped files into the pending attachment queue.
  function handleFileDrop(event) {
    const dataTransfer = getDragDataTransfer(event);
    if (!dataTransfer) {
      return;
    }

    // Never read dataTransfer.files while skills manager is open — that triggers
    // Chromium's "upload N files to this site?" confirmation dialog.
    if (isSkillsManagerOpen()) {
      if (isOverSkillsImportSurface(event)) {
        event.preventDefault();
      }
      return;
    }

    const files = dataTransfer.files;
    event.preventDefault();
    event.stopPropagation();
    hideDropOverlay();
    if (files && files.length > 0) {
      attachmentsUi.handleDroppedFiles(files);
    }

    // Support dropping links (e.g. from bookmarks or other pages) as URL attachments.
    // The link text/URL may be inserted by the browser into the input; we attach it anyway.
    if (attachmentsUi.collectDroppedUrls && attachmentsUi.queueUrlAttachment) {
      const urls = attachmentsUi.collectDroppedUrls(dataTransfer) || [];
      urls.forEach(function (u) { attachmentsUi.queueUrlAttachment(u); });
    }
  }

  const dragTargets = [
    window,
    document,
    document.documentElement,
    document.body,
    dom.$chatShell.get(0),
    dom.$messagesArea.get(0),
    dom.$welcomeScreen.get(0),
    dom.$conversationInput.get(0)
  ].filter(Boolean);

  dragTargets.forEach(function bindDragTarget(target) {
    target.addEventListener('dragenter', handleFileDrag, true);
    target.addEventListener('dragover', handleFileDrag, true);
    target.addEventListener('dragleave', handleFileDragEnd, true);
    target.addEventListener('dragend', handleFileDragEnd, true);
    target.addEventListener('drop', handleFileDrop, true);
  });

  const dropOverlayNode = $dropOverlay.get(0);
  if (dropOverlayNode) {
    dropOverlayNode.addEventListener('dragenter', handleFileDrag, true);
    dropOverlayNode.addEventListener('dragover', handleFileDrag, true);
    dropOverlayNode.addEventListener('dragleave', function onOverlayDragLeave(event) {
      if (event.target === dropOverlayNode) {
        hideDropOverlay();
      }
    }, true);
    dropOverlayNode.addEventListener('drop', handleFileDrop, true);
  }


  // Settings panel events.
  $(document).on('click', '.settings-section-header', function onSectionHeaderClick() {
    const $section = $(this).parent('.settings-section');
    $section.toggleClass('collapsed');
    persistSectionCollapsed($section.attr('id'), $section.hasClass('collapsed'));
  });

  // Position a setting's help popover next to its (?) icon. It is fixed so it can
  // escape the scrolling settings panel's clip; opens left of the icon by default.
  function positionSettingHelpPopover(helpEl) {
    const popover = helpEl.querySelector('.setting-help-popover');
    if (!popover) {
      return;
    }
    const iconRect = helpEl.getBoundingClientRect();
    const popRect = popover.getBoundingClientRect();
    const margin = 8;
    let left = iconRect.left - popRect.width - margin;
    if (left < margin) {
      left = iconRect.right + margin;
    }
    left = Math.max(margin, Math.min(left, window.innerWidth - popRect.width - margin));
    let top = iconRect.top + (iconRect.height - popRect.height) / 2;
    top = Math.max(margin, Math.min(top, window.innerHeight - popRect.height - margin));
    popover.style.left = `${Math.round(left)}px`;
    popover.style.top = `${Math.round(top)}px`;
  }

  $(document).on('mouseenter focusin', '.setting-help', function onSettingHelpEnter() {
    positionSettingHelpPopover(this);
  });

  $(document).on('click', '.think-toggle-btn', function onThinkToggleClick() {
    if (!state.thinkState.supported) {
      return;
    }

    const $selector = $(this).closest('.think-level-selector');
    if (!$selector.length) {
      $(this).remove();
      return;
    }

    const $menu = $selector.find('.think-level-menu').first();
    const willOpen = !$menu.is(':visible');
    closeComposerMenus();
    closeThinkLevelMenus();
    if (willOpen) {
      $selector.addClass('is-open');
      $menu.show();
      $(this).attr('aria-expanded', 'true');
    }
  });

  $(document).on('click', '.think-level-btn', function onThinkLevelClick() {
    if (!state.thinkState.supported) {
      return;
    }

    const value = String($(this).data('value') || '').toLowerCase();
    if (value === 'off') {
      state.thinkState.enabled = false;
      state.thinkState.level = 'off';
    } else {
      state.thinkState.enabled = true;
      state.thinkState.level = value || state.thinkState.level || 'medium';
    }
    closeThinkLevelMenus();
    parametersUi.updateThinkControls();
    engineManager.schedulePresetSync();
  });

  $(document).on('input', '.setting-range', function onRangeInput() {
    parametersUi.handleRangeInput($(this));
  });

  $(document).on('change blur', '.setting-number', function onNumberChange() {
    parametersUi.handleNumberInput($(this));
    engineManager.schedulePresetSync();
  });

  $(document).on('keydown', '.setting-number', function onNumberKeyDown(event) {
    if (event.key === 'Enter') {
      $(this).trigger('blur');
    }
  });

  $(document).on(
    'change blur',
    '.dyn-param[data-value-type="optional-number"], .dyn-param[data-value-type="optional-integer"]',
    function onOptionalNumberChange() {
      parametersUi.normalizeOptionalNumericInput($(this));
      engineManager.schedulePresetSync();
    }
  );

  $(document).on('change', '.optional-param-toggle', function onOptionalToggleChange() {
    parametersUi.toggleOptionalParameter($(this));
    engineManager.schedulePresetSync();
  });

  $(document).on('change', '.dyn-param', function onDynamicParamChange() {
    if (this.id === 'dyn_load_only_on_cpu') {
      parametersUi.updateOllamaGpuControls();
    }
    engineManager.schedulePresetSync();
  });

  $(document).on('blur', '.dyn-param', function onDynamicParamBlur() {
    if ($(this).is(':checkbox')) {
      return;
    }

    engineManager.schedulePresetSync();
  });


  // Chat history events.
  $(document).on('click', function onDocumentClick(event) {
    if (!$(event.target).closest('#chatItemDropdown, .chat-item-menu-btn').length) {
      historyUi.closeChatMenu();
    }
  });

  $(document).on('click', '.chat-item-menu-btn', function onChatMenuClick(event) {
    historyUi.toggleChatMenu($(this).closest('.chat-item'), event);
  });

  $(document).on('click', '#historyList .chat-item', function onHistoryItemClick(event) {
    event.preventDefault();
    chatController.loadChat($(this).data('chat-id'), true);
  });

  $('#chatRenameBtn').on('click', function onRenameClick() {
    chatController.renameActiveMenuChat();
  });

  $(document).on('mouseenter', '.chat-item-export-menu', function onExportMenuEnter() {
    historyUi.openExportSubmenu($(this));
  });

  $(document).on('mouseleave', '.chat-item-export-menu', function onExportMenuLeave() {
    historyUi.closeExportSubmenu($(this));
  });

  $(document).on('focusin', '.chat-item-export-menu', function onExportMenuFocus() {
    historyUi.openExportSubmenu($(this));
  });

  $(document).on('focusout', '.chat-item-export-menu', function onExportMenuBlur(event) {
    if (!$(event.relatedTarget).closest('.chat-item-export-menu').length) {
      historyUi.closeExportSubmenu($(this));
    }
  });

  $(document).on('click', '#chatExportBtn', function onExportMenuClick(event) {
    event.preventDefault();
    historyUi.openExportSubmenu($(this).closest('.chat-item-export-menu'));
  });

  $(document).on('click', '#chatExportSubmenu [data-export-format]', function onExportFormatClick(event) {
    event.preventDefault();
    chatController.exportActiveMenuChat($(this).attr('data-export-format'));
  });

  $('#chatDeleteBtn').on('click', function onDeleteChatClick() {
    chatController.deleteActiveMenuChat();
  });


  // Engine settings events.
  dom.$engineSelector.on('change', async function onEngineChange() {
    try {
      await engineManager.applyEngineSelection($(this).val(), {
        persist: true
      });
    } catch (error) {
      console.error('Failed to switch engine:', error);
      engineManager.setEngineAddressStatus('Error', 'error');
    }
  });

  dom.$engineAddressInput.on('keydown', function onAddressKeyDown(event) {
    if (event.key === 'Enter') {
      event.preventDefault();
      $(this).trigger('blur');
    }
  });

  dom.$engineAddressInput.on('blur', function onAddressBlur() {
    engineManager.persistEngineAddress();
  });

  dom.$engineApiKeyEnabled.on('change', function onApiKeyToggle() {
    engineManager.handleApiKeyToggle();
  });

  dom.$engineApiKeyInput.on('keydown', function onApiKeyKeyDown(event) {
    if (event.key === 'Enter') {
      event.preventDefault();
      $(this).trigger('blur');
    }
  });

  dom.$engineApiKeyInput.on('blur', function onApiKeyBlur() {
    engineManager.persistApiKey();
  });

  dom.$modelSelector.on('change', function onModelChange() {
    const modelName = $(this).val();
    engineManager.rememberLastModel(engineManager.getActiveEngine(), modelName);
    engineManager.loadModelInfo(modelName);
  });

  dom.$modelMetadataBtn.on('click', function onModelMetadataClick() {
    const modelName = engineManager.getSelectedModelName();
    if (!modelName) {
      return;
    }
    const engine = engineManager.getActiveEngine();
    const engineLabel = String(dom.$engineSelector.find('option:selected').text() || '').trim();
    void openModelMetadataEditor({
      engine,
      engineLabel,
      model: modelName,
      modelInfo: state.currentModelInfo,
      selectUi: settingsSelectUi,
      onSaved: function reloadModelInfo(savedMetadata) {
        engineManager.applyLocalModelMetadata(savedMetadata);
        engineManager.loadModelInfo(modelName);
      }
    });
  });

  dom.$presetSelector.on('change', function onPresetChange() {
    engineManager.selectPreset($(this).val()).catch(function onSelectError(error) {
      console.error('Failed to select preset:', error);
    });
  });

  dom.$presetCreateBtn.on('click', function onPresetCreate() {
    engineManager.createPreset().catch(function onCreateError(error) {
      console.error('Failed to create preset:', error);
    });
  });

  dom.$presetRenameBtn.on('click', function onPresetRename() {
    engineManager.renamePreset().catch(function onRenameError(error) {
      console.error('Failed to rename preset:', error);
    });
  });

  dom.$presetDeleteBtn.on('click', function onPresetDelete() {
    engineManager.deletePreset().catch(function onDeleteError(error) {
      console.error('Failed to delete preset:', error);
    });
  });


  // Navigation events.
  window.addEventListener('popstate', function onPopState(event) {
    if (event.state && event.state.chatId) {
      chatController.loadChat(event.state.chatId, false);
    } else {
      chatController.startNewChat();
    }
    chatController.rememberCurrentPage();
  });
}
