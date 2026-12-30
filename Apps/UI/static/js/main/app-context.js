// Copyright NEXTGGTECH. Elastic License 2.0.

import { normalizeEngineValue } from '../engines/engine-registry.js';
import { initI18n } from './i18n.js';
import { createIcons } from './icons.js';
import { parseJsonScript } from './utils.js';

initI18n();

// Application context.
// Create the shared DOM map, icon set, and runtime state.
export function createAppContext() {
  const $modelFields = $(document.getElementById('modelSettingsFieldsTemplate').content.cloneNode(true));
  const dom = {
    $body: $('body'),
    $chatShell: $('.chat-shell'),
    $newChatBtn: $('#newChatBtn'),
    $historyList: $('#historyList'),
    $chatTitle: $('#chatTitle'),
    $messagesArea: $('#messagesArea'),
    $messagesInner: $('#messagesInner'),
    $welcomeScreen: $('#welcomeScreen'),
    $chatInput: $('#chatInput'),
    $sendBtn: $('#sendBtn'),
    $contextUsageBtn: $('#contextUsageBtn'),
    $chatInputConv: $('#chatInputConv'),
    $sendBtnConv: $('#sendBtnConv'),
    $contextUsageBtnConv: $('#contextUsageBtnConv'),
    $conversationInput: $('#conversationInput'),
    $engineSelector: $('#engineSelector'),
    $engineSettingsGroup: $('#engineSettingsGroup'),
    $engineAddressGroup: $modelFields.find('#engineAddressGroup'),
    $engineAddressInput: $modelFields.find('#engineAddressInput'),
    $engineAddressStatus: $modelFields.find('#engineAddressStatus'),
    $engineAddressHint: $modelFields.find('#engineAddressHint'),
    $engineApiKeyGroup: $modelFields.find('#engineApiKeyGroup'),
    $engineApiKeyLabel: $modelFields.find('#engineApiKeyLabel'),
    $engineApiKeyToggleRow: $modelFields.find('#engineApiKeyToggleRow'),
    $engineApiKeyEnabled: $modelFields.find('#engineApiKeyEnabled'),
    $engineApiKeyInput: $modelFields.find('#engineApiKeyInput'),
    $engineApiKeyStatus: $modelFields.find('#engineApiKeyStatus'),
    $engineApiKeyHint: $modelFields.find('#engineApiKeyHint'),
    $modelSettingsGroup: $('#modelSettingsGroup'),
    $modelSelector: $('#modelSelector'),
    $modelMetadataBtn: $('#modelMetadataBtn'),
    $modelMetadataNotice: $('#modelMetadataNotice'),
    $ollamaModelsHint: $modelFields.find('#ollamaModelsHint'),
    $presetGroup: $modelFields.find('#ollamaPresetGroup'),
    $presetSelector: $modelFields.find('#ollamaPresetSelector'),
    $presetCreateBtn: $modelFields.find('#ollamaPresetCreateBtn'),
    $presetRenameBtn: $modelFields.find('#ollamaPresetRenameBtn'),
    $presetDeleteBtn: $modelFields.find('#ollamaPresetDeleteBtn'),
    $groupTools: $('#group-tools'),
    $dividerTools: $('#divider-tools'),
    $skillsSettingsContent: $('#skillsSettingsContent'),
    $toolInspectorModal: $('#toolInspectorModal'),
    $chatItemDropdown: $('#chatItemDropdown'),
    $systemPrompt: $('#systemPrompt'),
    $imageInput: $('#imageInput'),
    $imageInputConv: $('#imageInputConv'),
    $imagePreviewStrip: $('#imagePreviewStrip'),
    $imagePreviewStripConv: $('#imagePreviewStripConv'),
    $composerMenuBtn: $('#composerMenuBtn'),
    $composerMenuBtnConv: $('#composerMenuBtnConv'),
    $composerMenuPopover: $('#composerMenuPopover'),
    $composerMenuPopoverConv: $('#composerMenuPopoverConv'),
    $composerToolLists: $('.composer-tool-list'),
    $composerToolMenus: $('[data-tool-menu]'),
    $composerModePills: $('.composer-mode-pills'),
    $composerMcpHosts: $('.composer-mcp-host'),
    $composerSkillsMenus: $('[data-skills-menu]'),
    $composerSkillsHosts: $('.composer-skills-host'),
    $attachBtn: $('#attachBtn'),
    $attachBtnConv: $('#attachBtnConv'),
    $thinkToggleBtn: $('#thinkToggleBtn'),
    $thinkToggleBtnConv: $('#thinkToggleBtnConv'),
    $thinkLevelSelector: $('#thinkLevelSelector'),
    $thinkLevelSelectorConv: $('#thinkLevelSelectorConv'),
    $sidebarRight: $('#sidebarRight'),
    $sidebarRightToggle: $('#sidebarRightToggle')
  };

  const runtimeSettings = parseJsonScript('runtimeSettingsData') || {};
  const uiIconPaths = parseJsonScript('uiIconPathsData') || {};

  const icons = createIcons(uiIconPaths);

  return {
    dom,
    icons,
    state: {
      runtimeSettings,
      availableToolServers: [],
      userMcpToolServers: [],
      selectedToolServerIds: new Set(),
      lastUsedToolServerIds: parseJsonScript('chatComposerPreferencesData')?.last_used_tool_server_ids || [],
      deepResearchEnabled: false,
      currentChatId: null,
      engineSelectionVersion: 0,
      modelInfoRequestVersion: 0,
      activeEngine: normalizeEngineValue(runtimeSettings['llm-engine'] || dom.$body.data('llm-engine') || 'ollama-service'),
      modelsCache: {},
      modelsRefreshTimer: null,
      modelsRefreshInFlight: false,
      presetState: {
        engine: '',
        model: '',
        activePresetId: '',
        presets: []
      },
      presetSyncTimer: null,
      isChatGenerating: false,
      contextUsage: {},
      currentModelInfo: null,
      currentModelInfoEndpoint: null,
      activeMenuTarget: null,
      visionState: {
        supported: false
      },
      fileState: {
        supported: false
      },
      attachmentState: {
        pending: []
      },
      thinkState: {
        supported: false,
        paramName: 'think',
        toggleSupported: false,
        enabled: true,
        levelSupported: false,
        levelParamName: 'think_level',
        levelOptions: [],
        level: ''
      },
      toolState: {
        supported: false
      }
    }
  };
}
