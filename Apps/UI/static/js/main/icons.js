// Copyright NEXTGGTECH. Elastic License 2.0.

import { t } from './i18n.js';
import { escHtml, escapeAttributeValue } from './utils.js';

// Icon helpers.
// Build one SVG icon, inlining exported SVG markup when present or referencing the sprite file.
function svgIcon(iconPath, attrs, iconMarkup) {
  const inlineMarkup = iconMarkup && iconMarkup[iconPath];
  if (inlineMarkup) {
    return `<svg ${attrs}>${inlineMarkup}</svg>`;
  }
  return `<svg ${attrs}><use href="${iconPath}#icon"></use></svg>`;
}

// Build one image icon string, using an inlined data URI source when one is supplied.
function imageIcon(iconPath, className, altText, iconSources) {
  const source = (iconSources && iconSources[iconPath]) || iconPath;
  return `<img class="${className}" src="${source}" alt="${altText || ''}" aria-hidden="true">`;
}


// Icon set.
// Build the icon markup map used by the chat UI and by exported chat pages.
export function createIcons(uiIconPaths, iconMarkup = null, iconSources = null) {
  const icons = {
    STOP_ICON: svgIcon(uiIconPaths.stopSquare, 'width="18" height="18" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    SEND_ICON: svgIcon(uiIconPaths.send, 'width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    REMOVE_ATTACHMENT_ICON: svgIcon(uiIconPaths.removeAttachment, 'width="10" height="10" fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    COPY_MESSAGE_ICON: svgIcon(uiIconPaths.copy, 'width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    REGENERATE_ICON: svgIcon(uiIconPaths.refresh, 'width="18" height="18" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    BRANCH_ICON: svgIcon(uiIconPaths.branch, 'width="17" height="17" viewBox="0 0 21 21" aria-hidden="true"', iconMarkup),
    EDIT_MESSAGE_ICON: svgIcon(uiIconPaths.pen, 'width="15" height="15" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    DELETE_MESSAGE_ICON: svgIcon(uiIconPaths.trash, 'width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    COPIED_ICON: svgIcon(uiIconPaths.check, 'width="14" height="14" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    ARROW_LEFT_ICON: svgIcon(uiIconPaths.arrowLeft, 'width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    CHAT_ITEM_ICON: svgIcon(uiIconPaths.chatBubble, 'width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    GLOBE_ICON: svgIcon(uiIconPaths.globe, 'width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    EYE_ICON: svgIcon(uiIconPaths.eye, 'width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    CODE_ICON: svgIcon(uiIconPaths.toolCode, 'width="16" height="16" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    ADD_ICON: svgIcon(uiIconPaths.addMenu, 'width="16" height="16" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    WEB_SEARCH_ICON: imageIcon(uiIconPaths.webSearch, 'msg-search-main-icon', '', iconSources),
    WEB_SEARCH_ERROR_ICON: imageIcon(uiIconPaths.webSearchError, 'msg-search-main-icon', '', iconSources),
    TOOL_CODE_EXEC_ICON: imageIcon(uiIconPaths.toolBash, 'msg-tool-svg-icon', '', iconSources),
    TOOL_BASH_ICON: imageIcon(uiIconPaths.toolTerminal || uiIconPaths.toolBash, 'msg-tool-svg-icon', '', iconSources),
    TOOL_MAKE_FILE_ICON: imageIcon(uiIconPaths.toolMakeFile, 'msg-tool-svg-icon', '', iconSources),
    TOOL_EDIT_FILE_ICON: imageIcon(uiIconPaths.toolEditFile, 'msg-tool-svg-icon', '', iconSources),
    TOOL_SEARCH_ICON: imageIcon(uiIconPaths.toolSearch, 'msg-tool-svg-icon', '', iconSources),
    TOOL_IMAGE_VIEW_ICON: imageIcon(uiIconPaths.toolImageView, 'msg-tool-svg-icon', '', iconSources),
    BROWSER_CURSOR_ICON: svgIcon(uiIconPaths.browserCursor, 'width="16" height="16" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    BROWSER_KEYBOARD_ICON: svgIcon(uiIconPaths.browserKeyboard, 'width="16" height="16" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    BROWSER_NAVIGATE_ICON: svgIcon(uiIconPaths.browserNavigate, 'width="16" height="16" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    BROWSER_SCROLL_ICON: svgIcon(uiIconPaths.browserScroll, 'width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    BROWSER_TYPE_ICON: svgIcon(uiIconPaths.browserType, 'width="16" height="16" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    BROWSER_DISCONNECTED_ICON: svgIcon(uiIconPaths.browserDisconnected, 'width="16" height="16" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    CHAT_ITEM_MENU_ICON: svgIcon(uiIconPaths.ellipsisVertical, 'width="14" height="14" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    PLAY_ICON: svgIcon(uiIconPaths.play, 'width="20" height="20" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    PAUSE_ICON: svgIcon(uiIconPaths.pause, 'width="20" height="20" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    VOLUME_ICON: svgIcon(uiIconPaths.volume, 'width="18" height="18" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    VOLUME_MUTED_ICON: svgIcon(uiIconPaths.volumeMuted, 'width="18" height="18" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    FULLSCREEN_ICON: svgIcon(uiIconPaths.fullscreen, 'width="18" height="18" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    FULLSCREEN_EXIT_ICON: svgIcon(uiIconPaths.fullscreenExit, 'width="18" height="18" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    POPOUT_ICON: svgIcon(uiIconPaths.popout, 'width="18" height="18" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    DOCK_ICON: svgIcon(uiIconPaths.dock, 'width="18" height="18" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    DOWNLOAD_FILE_ICON: svgIcon(uiIconPaths.download, 'width="20" height="20" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    VIDEO_FILE_ICON: svgIcon(uiIconPaths.video, 'width="20" height="20" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    CLOSE_ICON: svgIcon(uiIconPaths.removeAttachment, 'width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.25" viewBox="0 0 24 24" aria-hidden="true"', iconMarkup),
    SKILLS_FOLDER_ICON: svgIcon(uiIconPaths.skillsFolder, 'width="16" height="16" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    SKILLS_FOLDER_OPEN_ICON: svgIcon(uiIconPaths.skillsFolderOpen, 'width="16" height="16" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    SKILLS_FILE_ICON: svgIcon(uiIconPaths.skillsFile, 'width="16" height="16" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    // Composer flyout action icons (match Attach files sizing).
    SKILLS_MANAGE_ICON: svgIcon(uiIconPaths.skillsManage, 'width="18" height="18" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    MCP_EDIT_ICON: svgIcon(uiIconPaths.mcpEdit, 'width="18" height="18" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup),
    MCP_RELOAD_ICON: svgIcon(uiIconPaths.mcpReload, 'width="18" height="18" fill="currentColor" viewBox="0 -960 960 960" aria-hidden="true"', iconMarkup)
  };

  // Build the shared action buttons used by assistant and user rows.
  icons.buildMessageActionsHtml = function buildMessageActionsHtml(isUser, messageId) {
    const sourcesLabel = t('sources.title', null, 'Sources');
    const sourcesLabelAttr = escapeAttributeValue(sourcesLabel);
    const branchLabel = escapeAttributeValue(t('messages.branch', null, 'Branch from here'));
    const editLabel = escapeAttributeValue(t('messages.editMessage', null, 'Edit message'));
    const infoLabel = escapeAttributeValue(t('messages.generationInfo', null, 'Response statistics'));
    const tooltipId = messageId ? escapeAttributeValue(`generation-info-${messageId}`) : '';
    return `<div class="msg-actions">
      ${isUser ? '' : `<button type="button" class="msg-action-btn msg-generation-info setting-help" aria-label="${infoLabel}"${tooltipId ? ` aria-describedby="${tooltipId}"` : ''}>
        <span class="msg-generation-info-icon" aria-hidden="true"></span>
        <span class="setting-help-popover" role="tooltip"${tooltipId ? ` id="${tooltipId}"` : ''}>
          <span class="setting-help-metrics"></span>
        </span>
      </button>`}
      <button class="msg-action-btn msg-copy-btn" title="Copy" aria-label="Copy message">${icons.COPY_MESSAGE_ICON}</button>
      ${isUser ? '' : `<button class="msg-action-btn msg-branch-btn" title="${branchLabel}" aria-label="${branchLabel}">${icons.BRANCH_ICON}</button>`}
      ${isUser ? `<button class="msg-action-btn msg-edit-btn" title="${editLabel}" aria-label="${editLabel}">${icons.EDIT_MESSAGE_ICON}</button>` : ''}
      <button class="msg-action-btn msg-regen-btn" title="Regenerate" aria-label="Regenerate response">${icons.REGENERATE_ICON}</button>
      <button class="msg-action-btn msg-delete-btn" title="Delete" aria-label="Delete message">${icons.DELETE_MESSAGE_ICON}</button>
      <button class="msg-action-btn msg-sources-btn" type="button" title="${sourcesLabelAttr}" aria-label="${sourcesLabelAttr}" aria-expanded="false" hidden>
        <span class="msg-sources-btn-icons" aria-hidden="true">${icons.GLOBE_ICON}</span>
        <span class="msg-sources-btn-label">${escHtml(sourcesLabel)}</span>
      </button>
      ${isUser ? '' : '<div class="msg-generation-metrics"></div>'}
    </div>`;
  };

  return icons;
}
