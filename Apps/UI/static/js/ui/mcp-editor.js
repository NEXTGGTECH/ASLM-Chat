// Copyright NEXTGGTECH. Elastic License 2.0.

import { getJson, patchJson, postJson } from '../main/api.js';
import { t } from '../main/i18n.js';
import { confirmDialog, messageDialog } from './dialogs.js';

const CONFIG_URL = '/api/mcp_config/';
const HTTP_FIELDS = ['url', 'headers'];
const STDIO_FIELDS = ['command', 'cwd', 'args', 'env'];
const EMPTY_CONFIG = '{"mcpServers":{}}';
let editorOpen = false;


// Render the last complete tool discovery result for one server.
export function mcpConnectionStatus(server) {
  if (!server) {
    return t('mcp.status.unchecked');
  }
  if (server.connection_error) {
    return t(`mcp.status.${server.connection_error}`, null, t('mcp.status.failed'));
  }
  const count = Number(server.tool_count || 0);
  return count ? t('mcp.toolCountShort', { count }) : t('mcp.status.empty');
}


// Keep names and rows in file order; the server retains any fields the form does not edit.
function makeServer(name, config, source = name) {
  return {
    source,
    name,
    transport: config.url == null ? 'stdio' : 'http',
    config: {
      ...config,
      env: config.env == null ? config.env : Object.entries(config.env),
      headers: config.headers == null ? config.headers : Object.entries(config.headers)
    }
  };
}


// Fold editable rows into JSON values without silently dropping repeated mapping keys.
function serializeServers(servers) {
  return servers.map(function serializeServer(server) {
    const config = {};
    const activeFields = server.transport === 'http' ? HTTP_FIELDS : STDIO_FIELDS;
    const inactiveFields = server.transport === 'http' ? STDIO_FIELDS : HTTP_FIELDS;
    const requiredField = activeFields[0];
    config[requiredField] = server.config[requiredField] ?? '';
    inactiveFields.forEach(function keepExplicitNull(field) {
      if (server.config[field] === null) config[field] = null;
    });
    for (const field of activeFields.slice(1)) {
      const value = server.config[field];
      if (value === undefined) continue;
      if (value === null || (field !== 'env' && field !== 'headers')) {
        config[field] = value;
        continue;
      }
      const pairs = new Map();
      for (const [key, item] of value) {
        const path = ['mcpServers', server.name, field, key];
        if (!key.trim() || pairs.has(key)) {
          const error = new Error();
          error.data = { issue: { code: key.trim() ? 'duplicateKey' : 'required', path } };
          throw error;
        }
        pairs.set(key, item);
      }
      config[field] = Object.fromEntries(pairs);
    }
    return { source: server.source, name: server.name, config };
  });
}


// Display a JSON path using bracket notation for arbitrary server names and map keys.
function formatPath(path) {
  return path.reduce(function appendPart(result, part, index) {
    if (index === 0) return part;
    return index === 2 && /^[a-z]+$/i.test(part)
      ? `${result}.${part}` : `${result}[${JSON.stringify(part)}]`;
  }, '');
}


// Reuse the text editor's highlighting and line numbers in the raw JSON view.
function createJsonEditor(onInput) {
  const $gutter = $('<div class="mcp-json-editor-gutter-inner">');
  const $code = $('<code class="hljs language-json">');
  const $pre = $('<pre class="mcp-json-highlight-pre">').append($code);
  const $highlight = $('<div class="mcp-json-highlight-layer" aria-hidden="true">').append($pre);
  const $input = $('<textarea class="mcp-json-editor-textarea" spellcheck="false" autocomplete="off">')
    .attr({ 'aria-label': 'mcp.json', autocapitalize: 'off', autocorrect: 'off' });
  const $body = $('<div class="mcp-json-editor" dir="ltr">').append(
    $('<div class="mcp-json-editor-body">').append(
      $('<div class="mcp-json-editor-gutter" aria-hidden="true">').append($gutter),
      $('<div class="mcp-json-editor-cell">').append($highlight, $input)
    )
  );

  // Align both layers with the editable textarea after typing or scrolling.
  function syncScroll() {
    const top = $input.scrollTop();
    $pre.css('transform', `translate(${-($input.scrollLeft() || 0)}px, ${-top}px)`);
    $gutter.css('transform', `translateY(${-top}px)`);
  }

  // Keep the text visible even if the optional highlighter is unavailable.
  function syncLayers() {
    const raw = $input.val();
    if (typeof hljs !== 'undefined') {
      try {
        $code.html(hljs.highlight(raw, { language: 'json', ignoreIllegals: true }).value);
      } catch (_error) {
        $code.text(raw);
      }
    } else {
      $code.text(raw);
    }
    $gutter.text(raw.split('\n').map((_line, index) => index + 1).join('\n'));
    syncScroll();
  }

  $input.on('input', function onJsonInput() {
    syncLayers();
    onInput();
  }).on('scroll', syncScroll);
  return { $body, $input, syncLayers };
}


// Keep Tab navigation in the active dialog while leaving selector keyboard navigation intact.
function keepDialogFocus(event, $dialog) {
  if (event.key !== 'Tab' || event.isDefaultPrevented()) return;
  const focusable = $dialog.find('button, input, select, textarea, a').filter(function canFocus() {
    return this.tabIndex >= 0 && !this.disabled && !this.closest('[inert]') && $(this).is(':visible');
  }).toArray();
  const current = focusable.indexOf(document.activeElement);
  if (!focusable.length || current === -1 || current === (event.shiftKey ? 0 : focusable.length - 1)) {
    event.preventDefault();
    focusable[event.shiftKey ? focusable.length - 1 : 0]?.focus();
  }
}


// Label a field and record its input for any validation message.
function appendField($root, fields, prefix, field, $input) {
  const id = `${prefix}-${field}`;
  const label = t(`mcp.${field}`);
  $input.attr({ id, 'aria-label': label });
  const $group = $('<div class="mcp-config-field">').append($('<label>').attr('for', id).text(label), $input);
  fields.set(field, { $group, $input });
  $root.append($group);
  return $group;
}


// Edit ordered arguments or key/value pairs without dropping duplicate keys before validation.
function appendCollection($root, fields, server, field, onChange) {
  const pairs = field !== 'args';
  const title = t(`mcp.${field}`);
  const $group = $('<fieldset class="mcp-config-collection">').append($('<legend>').text(title));
  const $rows = $('<div class="mcp-config-fields">');
  const $append = $('<button type="button" class="preset-action-btn">').text(t('mcp.addRow'));
  fields.set(field, { $group, $input: $append });
  $group.append($rows, $append);
  $root.append($group);

  // Keep focus on the new value and preserve the order of the other rows.
  function renderRows(focusLast = false) {
    $rows.empty();
    const rows = server.config[field] || [];
    rows.forEach(function addRow(row, index) {
      const $row = $('<div class="mcp-config-row">');
      if (pairs) {
        $row.append($('<input class="mcp-config-input" autocomplete="off" dir="ltr">')
          .attr({ placeholder: t('mcp.name'), 'aria-label': `${title} ${index + 1} ${t('mcp.name')}` })
          .val(row[0]).on('input', function onKey() {
            row[0] = this.value;
            onChange();
          }));
      }
      $row.append(
        $('<input class="mcp-config-input" autocomplete="off" dir="ltr">')
          .attr({ placeholder: t('mcp.value'), 'aria-label': `${title} ${index + 1} ${t('mcp.value')}` })
          .val(pairs ? row[1] : row).on('input', function onValue() {
            if (pairs) row[1] = this.value;
            else rows[index] = this.value;
            onChange();
          }),
        $('<button type="button" class="preset-action-btn">').text(t('mcp.remove'))
          .on('click', function removeRow() {
            rows.splice(index, 1);
            onChange();
            renderRows();
            $append.trigger('focus');
          })
      );
      $rows.append($row);
    });
    if (focusLast) $rows.children().last().find('input').first().trigger('focus');
  }

  $append.on('click', function appendRow() {
    (server.config[field] ||= []).push(pairs ? ['', ''] : '');
    onChange();
    renderRows(true);
  });
  renderRows();
}


// Allow only a complete HTTP address to unlock the optional headers in the creation form.
function isHttpAddress(value) {
  if (!/^https?:\/\/[^/?#]/i.test(value) || /[\s\\]/.test(value)) return false;
  try {
    const { hostname, port } = new URL(value);
    return Boolean(hostname) && port !== '0';
  } catch (_error) {
    // An address may be incomplete while the user is still typing.
    return false;
  }
}


// Mount the same server fields for existing entries and the progressive creation dialog.
function mountServerForm($root, server, { settingsSelectUi, popoverRoot, onChange, onNameChange, creation }) {
  const fields = new Map();
  const prefix = creation ? 'mcp-create' : 'mcp-config';
  const $name = $('<input class="mcp-config-input" autocomplete="off">').val(server.name);
  const $nameGroup = appendField($root, fields, prefix, 'name', $name);
  const $nameError = creation
    ? $('<div class="mcp-json-modal-error" role="alert">').text(t('mcp.validation.duplicateKey')).hide() : $();
  const $transport = $('<select class="setting-select" tabindex="-1">');
  if (creation) $transport.append($('<option value="" disabled>').text(t('mcp.chooseTransport')));
  $transport.append($('<option value="stdio">').text(t('mcp.stdio')), $('<option value="http">').text(t('mcp.http')))
    .val(server.transport);
  const $transportGroup = appendField($root, fields, prefix, 'transport', $transport);
  const selector = settingsSelectUi.enhanceSelect($transport[0], { popoverRoot });
  const $required = $('<div class="mcp-config-fields">');
  const $optional = $('<div class="mcp-config-fields">');
  const $addressError = creation
    ? $('<div class="mcp-json-modal-error" role="alert">').text(t('mcp.validation.invalidUrl')).hide() : $();
  $nameGroup.append($nameError);
  $root.append($required, $optional);

  // Reveal the next fields without rebuilding an input the user is typing in.
  function syncProgress() {
    if (!creation) return;
    const name = server.name.trim();
    const duplicate = Boolean(name) && creation.nameInUse(name);
    const named = Boolean(name) && !duplicate;
    const typed = named && Boolean(server.transport);
    const remote = server.transport === 'http';
    const address = (server.config[remote ? 'url' : 'command'] || '').trim();
    const ready = typed && (remote ? isHttpAddress(address) : Boolean(address));
    $nameError.toggle(duplicate);
    $transportGroup.toggle(named);
    $required.toggle(typed);
    $optional.toggle(ready);
    $addressError.toggle(typed && remote && Boolean(address) && !ready);
    creation.onReady(ready);
  }

  // Swap only the fields belonging to the selected transport.
  function renderTransportFields() {
    $addressError.detach();
    $required.empty();
    $optional.empty();
    [...STDIO_FIELDS, ...HTTP_FIELDS].forEach(field => fields.delete(field));
    if (!server.transport) return;
    const transportFields = server.transport === 'http' ? HTTP_FIELDS : STDIO_FIELDS;
    for (const [index, field] of transportFields.entries()) {
      if (field === 'args' || field === 'headers' || field === 'env') {
        appendCollection($optional, fields, server, field, onChange);
        continue;
      }
      appendField(index ? $optional : $required, fields, prefix, field,
        $('<input class="mcp-config-input" spellcheck="false" autocomplete="off" dir="ltr">')
          .val(server.config[field] ?? '').on('input', function onValue() {
            server.config[field] = field === 'cwd' && !this.value.trim() ? undefined : this.value;
            onChange();
            syncProgress();
          }));
    }
    if (creation && server.transport === 'http') $required.append($addressError);
  }

  $name.on('input', function onName() {
    server.name = this.value;
    onNameChange?.();
    onChange();
    syncProgress();
  });
  $transport.on('change', function onTransport() {
    server.transport = this.value;
    onChange();
    renderTransportFields();
    syncProgress();
  });
  renderTransportFields();
  syncProgress();
  return { fields, destroy: selector.destroy };
}


// Collect a new server separately so cancelling it never changes the editor's existing draft.
function createMcpServer(settingsSelectUi, nameInUse) {
  return new Promise(function waitForServer(resolve) {
    const server = { ...makeServer('', {}, null), transport: '' };
    const $modal = $('<div class="mcp-json-modal-backdrop" role="dialog" aria-modal="true">')
      .attr('aria-labelledby', 'mcpCreateModalTitle');
    const $box = $('<div class="mcp-json-modal mcp-config-create">');
    const $title = $('<div class="mcp-json-modal-title" id="mcpCreateModalTitle">').text(t('mcp.addServer'));
    const $fields = $('<div class="mcp-config-content mcp-config-fields">');
    const $error = $('<div class="mcp-json-modal-error" id="mcpCreateError" role="alert">').hide();
    const $cancel = $('<button type="button" class="preset-action-btn">').text(t('mcp.cancel'));
    const $add = $('<button type="button" class="preset-action-btn preset-action-btn-primary">').text(t('mcp.addServer'));
    let active = true;
    let checking = false;
    let ready = false;

    // Clear the last server-side diagnostic after the draft changes.
    function clearError() {
      $error.detach().hide();
      $fields.find('[aria-describedby="mcpCreateError"]').removeAttr('aria-describedby aria-invalid');
    }

    // Release the selector before resolving with the validated server or a cancellation.
    function finish(value) {
      if (!active) return;
      active = false;
      form.destroy();
      $modal.remove();
      resolve(value);
    }

    // Ask the normal validator to check this server alone, leaving the main draft untouched.
    async function addServer() {
      if (checking || !ready) return;
      clearError();
      checking = true;
      $fields.prop('inert', true);
      $add.prop('disabled', true);
      $cancel.trigger('focus');
      const candidate = { ...server, name: server.name.trim() };
      try {
        await postJson(CONFIG_URL, { content: EMPTY_CONFIG, servers: serializeServers([candidate]) });
        if (active) finish(candidate);
      } catch (error) {
        if (!active) return;
        checking = false;
        $fields.prop('inert', false);
        $add.prop('disabled', !ready);
        const issue = error.data?.issue;
        const field = form.fields.get(issue?.path?.[2]);
        const message = issue ? t(`mcp.validation.${issue.code}`, null, error.message) : error.message;
        (field?.$group || $fields).append($error.text(message).show());
        field?.$input.attr({ 'aria-invalid': 'true', 'aria-describedby': 'mcpCreateError' }).trigger('focus');
      }
    }

    const $actions = $('<div class="mcp-json-modal-actions">').append($cancel, $add);
    $('body').append($modal.append($box.append($title, $fields, $actions)));
    const form = mountServerForm($fields, server, {
      settingsSelectUi, popoverRoot: $modal[0], onChange: clearError,
      creation: {
        nameInUse,
        onReady(value) {
          ready = value;
          $add.prop('disabled', !ready || checking);
        }
      }
    });
    $fields.on('scroll', settingsSelectUi.closeAll);
    $cancel.on('click', () => finish(null));
    $add.on('click', addServer);
    $modal.on('click', function onBackdrop(event) {
      if (event.target === this) finish(null);
    }).on('keydown', function onKeyDown(event) {
      if (event.key === 'Escape' && !event.isDefaultPrevented()) finish(null);
      keepDialogFocus(event, $box);
    });
    form.fields.get('name').$input.trigger('focus');
  });
}


// Open a single dialog and leave an invalid file repairable in the JSON view.
export async function openMcpEditor(getServers, refreshServers, settingsSelectUi) {
  if (editorOpen) return;
  editorOpen = true;
  const previousFocus = document.activeElement;
  let initial;
  try {
    initial = await getJson(CONFIG_URL);
  } catch (error) {
    editorOpen = false;
    await messageDialog(t('errors.generic'), error.message);
    return;
  }

  const $modal = $('<div class="mcp-json-modal-backdrop" role="dialog" aria-modal="true">')
    .attr('aria-labelledby', 'mcpJsonModalTitle');
  const $box = $('<div class="mcp-json-modal">');
  const $title = $('<div class="mcp-json-modal-title" id="mcpJsonModalTitle">').text(t('mcp.modalTitle'));
  const $docs = $('<a class="mcp-config-docs" target="_blank" rel="noopener noreferrer">').attr({
    'aria-label': t('mcp.documentation'),
    href: 'https://modelcontextprotocol.io/specification/2025-11-25/basic/transports'
  }).text('Docs');
  const $header = $('<div class="mcp-config-header">').append($title, $docs);
  const $modes = $('<div class="mcp-config-buttons" role="group">').attr('aria-label', t('mcp.modalTitle'));
  const $formMode = $('<button type="button" class="preset-action-btn">').text(t('mcp.servers'));
  const $jsonMode = $('<button type="button" class="preset-action-btn">').text('JSON');
  const $content = $('<div class="mcp-config-content">');
  const $form = $('<div class="mcp-config-form">');
  const $toolbar = $('<div class="mcp-config-buttons">');
  const $serverList = $('<select class="setting-select" tabindex="-1">').attr('aria-label', t('mcp.servers'));
  const $add = $('<button type="button" class="preset-action-btn">').text(t('mcp.addServer'));
  const $remove = $('<button type="button" class="preset-action-btn preset-action-btn-danger">').text(t('mcp.remove'));
  const $fields = $('<div class="mcp-config-fields">');
  const $error = $('<div class="mcp-json-modal-error" id="mcpJsonEditorError" role="alert">').hide();
  const $notice = $('<div class="mcp-config-notice" role="status">').hide();
  const $actions = $('<div class="mcp-json-modal-actions">');
  const $close = $('<button type="button" class="preset-action-btn">').text(t('mcp.cancel'));
  const $save = $('<button type="button" class="preset-action-btn preset-action-btn-primary">').text(t('mcp.save'));
  const editor = createJsonEditor(markChanged);

  let content = initial.content;
  let servers = (initial.servers || []).map(({ name, config }) => makeServer(name, config));
  let selected = 0;
  let mode = initial.issue ? 'json' : 'form';
  let busy = false;
  let checking = false;
  let changed = false;
  let creating = false;
  let closing = false;
  let serverForm = null;
  let results = getServers();
  const $serverStatus = $('<div class="mcp-config-notice" role="status">');

  // Remove a stale diagnostic after the user edits its draft.
  function clearIssue() {
    $error.hide().detach();
    $box.find('[aria-describedby="mcpJsonEditorError"]').removeAttr('aria-describedby aria-invalid');
  }

  // Record a change without re-rendering the field the user is editing.
  function markChanged() {
    changed = true;
    clearIssue();
    $notice.hide();
    $serverStatus.hide();
    $close.text(t('mcp.cancel'));
  }

  // Render the configured server names and leave the selected server stable while it is edited.
  function renderServerList() {
    $serverList.empty();
    $serverList.parent('.settings-select-wrap').toggle(servers.length > 0);
    $remove.toggle(servers.length > 0);
    servers.forEach(function addOption(server, index) {
      $serverList.append($('<option>').val(index).text(server.name || t('mcp.name')));
    });
    $serverList.val(String(selected));
    listSelector.syncFromNative();
  }

  // Mount the selected server's controls and dispose the previous transport popover.
  function renderFields() {
    clearIssue();
    serverForm?.destroy();
    $fields.empty();
    const server = servers[selected];
    if (!server) {
      serverForm = null;
      $fields.append($('<div class="mcp-config-notice">').text(t('mcp.noServers')));
      return;
    }

    serverForm = mountServerForm($fields, server, {
      settingsSelectUi,
      popoverRoot: $modal[0],
      onChange: markChanged,
      onNameChange() {
        $serverList.children().eq(selected).text(server.name || t('mcp.name'));
        listSelector.syncFromNative();
      }
    });
    $fields.append($serverStatus);
    renderServerStatus();
  }

  // Show the discovery result for a saved server, and hide it while its draft is being edited.
  function renderServerStatus() {
    const result = results.find(({ config_key: key }) => key === servers[selected]?.source);
    $serverStatus.text(mcpConnectionStatus(result)).toggle(!changed && !checking);
  }

  // Select an input for the backend's error path or focus the raw JSON location.
  function showIssue(data, fallback) {
    clearIssue();
    const issue = data?.issue;
    const path = issue?.path || [];
    const message = issue ? t(`mcp.validation.${issue.code}`, null, fallback) : fallback;
    const location = issue?.line
      ? t('mcp.validation.location', { line: issue.line, column: issue.column }) : formatPath(path);
    let field;
    if (mode === 'form' && path[0] === 'mcpServers' && path.length > 1) {
      const index = servers.findIndex(({ name }) => name === path[1]);
      if (index !== -1 && index !== selected) {
        selected = index;
        renderServerList();
        renderFields();
      }
      field = serverForm?.fields.get(path[2]);
    }
    const $input = field?.$input || (mode === 'json' ? editor.$input : null);
    (field?.$group || $content).append($error);
    $error.text(location ? `${location}\n${message}` : message).show();
    $input?.attr({ 'aria-invalid': 'true', 'aria-describedby': 'mcpJsonEditorError' }).trigger('focus');
    if (mode === 'json' && issue?.line) {
      const lines = editor.$input.val().split('\n');
      const prefix = lines.slice(0, issue.line - 1).reduce((size, line) => size + line.length + 1, 0);
      const offset = prefix + Array.from(lines[issue.line - 1] || '').slice(0, issue.column - 1).join('').length;
      editor.$input[0].setSelectionRange(offset, offset);
    }
  }

  // Prevent competing edits while a preview or save request is in flight.
  function setBusy(value) {
    busy = value;
    if (busy) settingsSelectUi.closeAll();
    $box.attr('aria-busy', String(value));
    $content.prop('inert', value);
    $formMode.add($jsonMode).add($close).prop('disabled', value);
    $save.prop('disabled', value || checking);
  }

  // Rebuild only the active view and retain the other view's draft in memory.
  function renderMode() {
    $formMode.attr('aria-pressed', String(mode === 'form'));
    $jsonMode.attr('aria-pressed', String(mode === 'json'));
    $form.toggle(mode === 'form');
    editor.$body.toggle(mode === 'json');
    if (mode === 'form') {
      renderServerList();
      renderFields();
    } else {
      editor.$input.val(content);
      editor.syncLayers();
    }
  }

  // Keep the server projection aligned with the raw document after a preview or a save.
  function applyDraft(draft) {
    content = draft.content;
    servers = draft.servers.map(({ name, config }) => makeServer(name, config));
    selected = Math.max(0, Math.min(selected, servers.length - 1));
  }

  // Build a payload for both preview and save without applying any changes in the browser.
  function draftPayload() {
    return mode === 'json' ? { content: editor.$input.val() } : { content, servers: serializeServers(servers) };
  }

  // Switching modes uses the same server-side validation as saving the draft.
  async function switchMode(nextMode) {
    if (busy || creating || closing || nextMode === mode) return;
    clearIssue();
    setBusy(true);
    try {
      const payload = draftPayload();
      applyDraft(await postJson(CONFIG_URL, payload));
      mode = nextMode;
      renderMode();
    } catch (error) {
      setBusy(false);
      showIssue(error.data, error.message);
      return;
    }
    setBusy(false);
    (mode === 'json' ? editor.$input : $formMode).trigger('focus');
  }

  // Save the validated draft, then show the result of refreshing the existing tool list.
  async function saveDraft() {
    if (busy || checking || creating || closing) return;
    clearIssue();
    $notice.hide();
    try {
      const payload = draftPayload();
      setBusy(true);
      applyDraft(await patchJson(CONFIG_URL, payload));
    } catch (error) {
      setBusy(false);
      showIssue(error.data, error.message);
      return;
    }

    changed = false;
    checking = true;
    results = [];
    $close.text(t('toolInspector.close'));
    $notice.text(t('mcp.refreshing')).show();
    renderMode();
    setBusy(false);
    $close.trigger('focus');
    try {
      await refreshServers();
      results = getServers();
      if (!changed) $notice.text(t('settings.saved'));
    } catch (_error) {
      if (!changed) $notice.text(t('mcp.refreshFailed'));
    } finally {
      checking = false;
      renderServerStatus();
      $save.prop('disabled', busy);
    }
  }

  // Keep the draft open unless the user confirms discarding unsaved changes.
  async function closeEditor() {
    if (busy || creating || closing) return;
    settingsSelectUi.closeAll();
    if (changed) {
      closing = true;
      $modal.attr('inert', '');
      const discard = await confirmDialog({
        title: t('mcp.modalTitle'),
        message: t('confirm.unsaved'),
        confirmText: t('mcp.discard'),
        danger: true
      });
      $modal.removeAttr('inert');
      closing = false;
      if (!discard) {
        $close.trigger('focus');
        return;
      }
    }
    serverForm?.destroy();
    listSelector.destroy();
    $modal.remove();
    editorOpen = false;
    if (previousFocus?.isConnected) previousFocus.focus();
  }

  $serverList.on('change', function selectServer() {
    selected = Number(this.value);
    renderFields();
  });
  // Append a new entry only after the separate creation form validates it.
  async function addServer() {
    if (creating || busy) return;
    creating = true;
    settingsSelectUi.closeAll();
    $modal.attr('inert', '');
    const server = await createMcpServer(settingsSelectUi, name => servers.some(entry => entry.name.trim() === name));
    $modal.removeAttr('inert');
    creating = false;
    if (!server) {
      $add.trigger('focus');
      return;
    }
    servers.push(server);
    selected = servers.length - 1;
    markChanged();
    renderServerList();
    renderFields();
    serverForm.fields.get('name').$input.trigger('focus');
  }

  $content.on('scroll', settingsSelectUi.closeAll);
  $add.on('click', addServer);
  $remove.on('click', function removeServer() {
    servers.splice(selected, 1);
    selected = Math.max(0, Math.min(selected, servers.length - 1));
    markChanged();
    renderServerList();
    renderFields();
    (servers.length ? $serverList : $add).trigger('focus');
  });
  $formMode.on('click', () => switchMode('form'));
  $jsonMode.on('click', () => switchMode('json'));
  $close.on('click', closeEditor);
  $save.on('click', saveDraft);
  $modal.on('click', function onBackdrop(event) {
    if (event.target === this) closeEditor();
  }).on('keydown', function onKeyDown(event) {
    if (event.key === 'Escape' && !event.isDefaultPrevented()) closeEditor();
    keepDialogFocus(event, $box);
  });

  $modes.append($formMode, $jsonMode);
  $toolbar.append($serverList, $add, $remove);
  $form.append($toolbar, $fields);
  $content.append($form, editor.$body);
  $actions.append($close, $save);
  $box.append($header, $modes, $content, $notice, $actions);
  $('body').append($modal.append($box));
  const listSelector = settingsSelectUi.enhanceSelect($serverList[0], { popoverRoot: $modal[0] });
  clearIssue();
  renderMode();
  if (initial.issue) showIssue(initial, initial.error);
  else $formMode.trigger('focus');
}
