// Copyright NEXTGGTECH. Elastic License 2.0.

import { createIcons } from '../main/icons.js';
import { initI18n } from '../main/i18n.js';
import { parseJsonScript } from '../main/utils.js';
import { createAttachmentsUi } from '../ui/attachments-ui.js';
import { createMessagesUi } from '../ui/messages-ui.js';

// Export viewer context.
// Build the minimal application context required by the shared message renderer.
function createViewerContext() {
  const dom = {
    $messagesArea: $('#messagesArea'),
    $messagesInner: $('#messagesInner'),
    $chatInput: $('#chatInput'),
    $chatInputConv: $('#chatInputConv'),
    $sendBtn: $('#sendBtn'),
    $sendBtnConv: $('#sendBtnConv'),
    $attachBtn: $('#attachBtn'),
    $attachBtnConv: $('#attachBtnConv'),
    $imageInput: $('#imageInput'),
    $imageInputConv: $('#imageInputConv'),
    $imagePreviewStrip: $('#imagePreviewStrip'),
    $imagePreviewStripConv: $('#imagePreviewStripConv')
  };
  const uiIconPaths = parseJsonScript('uiIconPathsData') || {};
  const iconMarkup = parseJsonScript('aslmExportIconData') || {};
  const iconSources = parseJsonScript('aslmExportIconSources') || {};
  return {
    dom,
    icons: createIcons(uiIconPaths, iconMarkup, iconSources),
    state: {
      attachmentState: { pending: [] },
      currentChatId: '',
      isChatGenerating: false,
      selectedToolServerIds: new Set(),
      visionState: { supported: false }
    }
  };
}

// Convert exported message records into the stored-message shape accepted by the message renderer.
function buildStoredMessages(exportPayload, attachmentUi) {
  return (exportPayload.messages || []).map(function mapExportedMessage(message) {
    return {
      role: message.role,
      text: message.content || '',
      attachments: (message.attachments || [])
        .map(attachmentUi.normalizeAttachment)
        .filter(function keepAttachment(attachment) { return !!attachment; }),
      timestamp: message.created_at,
      options: {
        activitySegments: message.activity_segments || [],
        reasoningMode: message.reasoning_mode === true,
        messageId: message.id
      }
    };
  });
}

// Bind the read-only content interactions shared with the main chat page.
function bindViewerEvents(messagesUi, context) {
  const $activityRoots = context.dom.$messagesInner.add($('#reasoningDrawerBody'));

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

  $activityRoots.on('click', '.msg-search-chip--more', function onSearchMoreClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.toggleSearchSources($(this));
  });

  $activityRoots.on('click', '.msg-search-chip:not(.msg-search-chip--more), .msg-citation-chip', function keepChipClick(event) {
    event.stopPropagation();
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

  context.dom.$messagesInner.on('click', '.msg-thoughts-toggle', function onThoughtToggleClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.toggleThoughtSection($(this));
  });

  context.dom.$messagesInner.on('click', '.msg-sources-btn', function onSourcesClick(event) {
    event.preventDefault();
    event.stopPropagation();
    messagesUi.openSourcesDrawer($(this));
  });

  context.dom.$messagesInner.on('click', '.msg-copy-btn', function onCopyClick() {
    messagesUi.copyMessage($(this));
  });

  $(document).on('click', '#reasoningDrawerClose, #reasoningDrawerBackdrop', function onReasoningDrawerClose() {
    messagesUi.closeReasoningDrawer();
  });

  $(document).on('click', '#sourcesDrawerClose, #sourcesDrawerBackdrop', function onSourcesDrawerClose() {
    messagesUi.closeSourcesDrawer();
  });

  $(document).on('keydown', function onDrawerKeydown(event) {
    if (event.key !== 'Escape') {
      return;
    }
    if ($('#sourcesDrawer').hasClass('is-open')) {
      messagesUi.closeSourcesDrawer();
    } else if ($('#reasoningDrawer').hasClass('is-open')) {
      messagesUi.closeReasoningDrawer();
    }
  });
}

// Register exported favicon paths for the source chips and citation previews rendered by the page.
function installExportFavicons() {
  const favicons = parseJsonScript('aslmExportFavicons') || {};
  window.__aslmFaviconUrl = function resolveExportFavicon(domain) {
    const cleanDomain = String(domain || '').trim().replace(/^www\./i, '').toLowerCase();
    return Object.prototype.hasOwnProperty.call(favicons, cleanDomain) ? favicons[cleanDomain] : '';
  };
}

// Render the exported conversation into the page, reporting startup failures in place.
function renderExportedChat() {
  initI18n();
  installExportFavicons();
  const exportPayload = parseJsonScript('aslmExportData');
  if (!exportPayload || !Array.isArray(exportPayload.messages)) {
    throw new Error('The exported chat data is missing.');
  }

  const context = createViewerContext();
  const attachmentUi = createAttachmentsUi(context);
  const messagesUi = createMessagesUi(context, {
    attachmentUi,
    browserPortalUi: null,
    deepResearchUi: null,
    toolInspector: { open() {} }
  });
  messagesUi.configureMarkdown();
  bindViewerEvents(messagesUi, context);
  messagesUi.appendMessages(buildStoredMessages(exportPayload, attachmentUi), { scroll: false });
  document.documentElement.dataset.exportReady = 'true';
}

// Start the viewer and keep a visible error on screen when module setup fails.
try {
  renderExportedChat();
} catch (error) {
  const container = document.querySelector('.export-page') || document.body;
  const message = document.createElement('div');
  message.className = 'export-load-error';
  message.textContent = `Failed to render the exported chat: ${error && error.message ? error.message : error}`;
  container.appendChild(message);
}
