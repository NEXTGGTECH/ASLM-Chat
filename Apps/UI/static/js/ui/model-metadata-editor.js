// Copyright NEXTGGTECH. Elastic License 2.0.

import { getJson, postJson } from '../main/api.js';
import { LLM_PARAMETER_OPTION_SETS } from '../main/constants.js';
import { t } from '../main/i18n.js';

const METADATA_URL = '/api/model_metadata/';
const CUSTOM_CHOICE_VALUE = '__custom__';

// Standard reasoning level lists offered in the editor, joined the same way the custom input is parsed.
const REASONING_LEVEL_OPTION_CHOICES = Array.from(new Set([
  (LLM_PARAMETER_OPTION_SETS.reasoning_effort || []).join(', '),
  (LLM_PARAMETER_OPTION_SETS.thinking_level || []).join(', '),
  (LLM_PARAMETER_OPTION_SETS.think_level || []).join(', ')
].filter(Boolean)));

// Limit fields edited as positive integers; an empty field keeps the value the engine reported.
const LIMIT_FIELDS = [
  { key: 'context_length', labelKey: 'parameters.num_ctx.label', fallback: 'Context Length' },
  { key: 'output_token_limit', labelKey: 'parameters.num_predict.label', fallback: 'Max Output Tokens' }
];

// Capability fields edited as On or Off. Their labels stay in English because they are standard model
// capability names; Thinking level appears only while Thinking is on.
const CAPABILITY_FIELDS = [
  { key: 'supports_vision', label: 'Vision' },
  { key: 'supports_audio_input', label: 'Audio input' },
  { key: 'supports_video_input', label: 'Video input' },
  { key: 'supports_tool_calling', label: 'Tool calling' },
  { key: 'supports_thinking', label: 'Thinking' },
  { key: 'supports_think_level', label: 'Thinking level' }
];

// Reasoning fields edited as standard choices with a custom text input for any other value.
const REASONING_FIELDS = [
  {
    key: 'think_param_name',
    label: 'modelMetadata.thinkParamName',
    fallback: 'Toggle parameter',
    choices: ['enable_thinking', 'reasoning', 'thinking', 'think']
  },
  {
    key: 'think_level_param_name',
    label: 'modelMetadata.thinkLevelParamName',
    fallback: 'Level parameter',
    choices: ['reasoning_effort', 'thinking_level', 'think_level']
  },
  {
    key: 'think_level_options',
    label: 'modelMetadata.thinkLevelOptions',
    fallback: 'Level options',
    choices: REASONING_LEVEL_OPTION_CHOICES,
    list: true,
    descriptionKey: 'modelMetadata.optionsHint',
    descriptionFallback: 'Comma-separated values'
  }
];

// Dependent fields shown only while every listed capability control is on.
const FIELD_DEPENDENCIES = {
  supports_think_level: ['supports_thinking'],
  think_param_name: ['supports_thinking'],
  think_level_param_name: ['supports_thinking', 'supports_think_level'],
  think_level_options: ['supports_thinking', 'supports_think_level']
};

// Marker returned by a limit input that does not contain a positive whole number.
const INVALID_LIMIT = Symbol('invalid-limit');

let editorOpen = false;


// Value helpers.

// Normalize a limit value to a positive whole number, or null when the engine did not report one.
function normalizeLimitValue(value) {
  if (value === undefined || value === null || value === '') {
    return null;
  }
  const number = Number(value);
  if (!Number.isFinite(number) || number < 1) {
    return null;
  }
  return Math.floor(number);
}

// Normalize a text value to a trimmed string.
function normalizeTextValue(value) {
  return String(value ?? '').trim();
}

// Normalize a list value to unique trimmed non-empty strings in their original order.
function normalizeListValue(value) {
  if (!Array.isArray(value)) {
    return [];
  }
  const items = [];
  value.forEach(function appendItem(item) {
    const text = String(item ?? '').trim();
    if (text && !items.includes(text)) {
      items.push(text);
    }
  });
  return items;
}

// Join a list value into the text shown in the custom input and standard choices.
function serializeListValue(value) {
  return normalizeListValue(value).join(', ');
}

// Parse comma-separated text into a normalized list value.
function parseListValue(text) {
  return normalizeListValue(String(text ?? '').split(','));
}

// Compare two normalized values, including lists item by item.
function areValuesEqual(left, right) {
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left) && Array.isArray(right) && left.length === right.length
      && left.every(function sameItem(item, index) {
        return item === right[index];
      });
  }
  return left === right;
}

// Copy a normalized value so snapshots do not share list arrays with the controls.
function cloneValue(value) {
  return Array.isArray(value) ? value.slice() : value;
}


// Control builders.

// Build the small reset button that restores one field to the engine value.
function buildResetButton(labelText, onClick) {
  const $button = $('<button type="button" class="model-metadata-reset">')
    .attr({ title: labelText, 'aria-label': labelText })
    .append($('<span class="model-metadata-reset-icon" aria-hidden="true">'))
    .hide();
  $button.on('click', function onFieldResetClick(event) {
    event.preventDefault();
    onClick();
  });
  return $button;
}

// Build one row with a label column and a control column so only the control itself is clickable.
function buildFieldShell(labelText, descriptionText) {
  const $row = $('<div class="model-metadata-row">');
  $('<span class="model-metadata-label">').text(labelText).appendTo($row);
  const $field = $('<div class="model-metadata-field">');
  const $controlLine = $('<div class="model-metadata-control">');
  $field.append($controlLine);
  if (descriptionText) {
    $('<span class="model-metadata-description">').text(descriptionText).appendTo($field);
  }
  $row.append($field);
  return { $row, $field, $controlLine };
}

// Build one section with its title and rows.
function buildSection(titleText, $rows) {
  const $section = $('<div class="model-metadata-section">');
  $('<div class="model-metadata-section-title">').text(titleText).appendTo($section);
  $rows.forEach(function appendRow($row) {
    $section.append($row);
  });
  return $section;
}

// Build a positive integer field with its own reset button.
function buildLimitField(config, initialValue, resetLabel, onChange, onReset) {
  const labelText = t(config.labelKey, null, config.fallback);
  const $input = $('<input type="number" min="1" step="1" class="aslm-dialog-input model-metadata-input">')
    .attr('aria-label', labelText)
    .val(initialValue === null ? '' : String(initialValue));
  const control = {
    kind: 'int',
    $nativeControl: $input,
    getValue: function readLimitValue() {
      const raw = String($input.val() || '').trim();
      if (!raw) {
        return null;
      }
      if (!/^\d+$/.test(raw)) {
        return INVALID_LIMIT;
      }
      const number = Number(raw);
      return number >= 1 ? number : INVALID_LIMIT;
    },
    setValue: function writeLimitValue(value) {
      $input.val(value === null || value === undefined ? '' : String(value));
    }
  };
  const $reset = buildResetButton(resetLabel, function resetLimit() {
    onReset(control);
  });
  const shell = buildFieldShell(labelText, null);
  shell.$controlLine.append($input, $reset);
  control.$row = shell.$row;
  control.$reset = $reset;
  $input.on('input.modelMetadata', onChange);
  return control;
}

// Build an On/Off select showing the current value.
function buildBoolField(labelText, initialValue, onText, offText, resetLabel, onChange, onReset) {
  const $select = $('<select class="setting-select">').attr('aria-label', labelText);
  $('<option>').val('true').text(onText).appendTo($select);
  $('<option>').val('false').text(offText).appendTo($select);
  $select.val(initialValue ? 'true' : 'false');
  const control = {
    kind: 'bool',
    $nativeControl: $select,
    enhanced: null,
    getValue: function readBoolValue() {
      return String($select.val() || '') === 'true';
    },
    setValue: function writeBoolValue(value) {
      $select.val(value ? 'true' : 'false');
      if (control.enhanced) {
        control.enhanced.syncFromNative();
      }
    }
  };
  const $reset = buildResetButton(resetLabel, function resetBool() {
    onReset(control);
  });
  const shell = buildFieldShell(labelText, null);
  shell.$controlLine.append($select, $reset);
  control.$row = shell.$row;
  control.$reset = $reset;
  $select.on('change', onChange);
  return control;
}

// Build a select of standard variants plus Custom, with a text input shown for custom values.
function buildChoiceField(config, labelText, descriptionText, initialValue, resetLabel, onChange, onReset) {
  const isList = config.list === true;
  const choices = Array.isArray(config.choices) ? config.choices : [];
  const $select = $('<select class="setting-select">').attr('aria-label', labelText);
  choices.forEach(function appendChoice(choice) {
    $('<option>').val(choice).text(choice).appendTo($select);
  });
  $('<option>').val(CUSTOM_CHOICE_VALUE).text(t('settings.custom', null, 'Custom')).appendTo($select);
  const $customInput = $('<input type="text" class="aslm-dialog-input model-metadata-input" spellcheck="false">')
    .attr('aria-label', labelText)
    .hide();
  const control = {
    kind: isList ? 'list' : 'text',
    $nativeControl: $select,
    $customInput,
    enhanced: null,
    getValue: function readChoiceValue() {
      const selected = String($select.val() || '');
      const raw = selected === CUSTOM_CHOICE_VALUE ? String($customInput.val() || '') : selected;
      return isList ? parseListValue(raw) : normalizeTextValue(raw);
    },
    setValue: function writeChoiceValue(value) {
      const text = isList ? serializeListValue(value) : normalizeTextValue(value);
      const isStandard = choices.includes(text);
      $select.val(isStandard ? text : CUSTOM_CHOICE_VALUE);
      $customInput.val(isStandard ? '' : text);
      $customInput.toggle(!isStandard);
      if (control.enhanced) {
        control.enhanced.syncFromNative();
      }
    }
  };
  const $reset = buildResetButton(resetLabel, function resetChoice() {
    onReset(control);
  });
  const shell = buildFieldShell(labelText, descriptionText);
  shell.$controlLine.append($select, $reset);
  shell.$field.append($customInput);
  control.$row = shell.$row;
  control.$reset = $reset;
  control.setValue(initialValue);
  $select.on('change', function onChoiceSelectChange() {
    const isCustom = String($select.val() || '') === CUSTOM_CHOICE_VALUE;
    $customInput.toggle(isCustom);
    if (isCustom) {
      $customInput.trigger('focus');
    }
    onChange();
  });
  $customInput.on('input', onChange);
  return control;
}


// Dialog.

// Open the metadata editor of one model. Fields show the values currently in effect; the save
// callback runs after a successful save so the caller can reload the model metadata.
export async function openModelMetadataEditor(options) {
  if (editorOpen) {
    return;
  }
  const settings = options || {};
  const engine = String(settings.engine || '');
  const model = String(settings.model || '');
  if (!engine || !model) {
    return;
  }

  // Load the saved overrides without interrupting the user if the request fails.
  editorOpen = true;
  const previousFocus = document.activeElement;
  const selectUi = settings.selectUi || null;
  const query = new URLSearchParams({ engine, model }).toString();
  let stored = {};
  try {
    const response = await getJson(`${METADATA_URL}?${query}`);
    stored = response && response.metadata ? response.metadata : {};
  } catch (error) {
    editorOpen = false;
    console.error('Failed to load model metadata', error);
    return;
  }

  // The engine values come from the snapshot kept beside the merged payload; without a saved override
  // the payload itself is what the engine reported.
  const modelInfo = settings.modelInfo || {};
  const engineValues = modelInfo.engine_metadata || modelInfo;
  const engineLabel = modelInfo.engine_label || settings.engineLabel || engine;
  const controls = {};
  const resetFieldLabel = t('modelMetadata.resetField', null, 'Reset to engine value');
  const onText = t('modelMetadata.on', null, 'On');
  const offText = t('think.off', null, 'Off');

  // Return the normalized engine value the reset button restores for one field.
  function readEngineBaseline(key, kind) {
    const value = engineValues[key];
    if (kind === 'int') {
      return normalizeLimitValue(value);
    }
    if (kind === 'bool') {
      return value === true;
    }
    if (kind === 'list') {
      return normalizeListValue(value);
    }
    return normalizeTextValue(value);
  }

  // Return the normalized starting value of one field: the saved override or the engine value.
  function readInitialValue(key, kind) {
    if (!Object.prototype.hasOwnProperty.call(stored, key)) {
      return readEngineBaseline(key, kind);
    }
    const value = stored[key];
    if (kind === 'int') {
      return normalizeLimitValue(value);
    }
    if (kind === 'bool') {
      return value === true;
    }
    if (kind === 'list') {
      return normalizeListValue(value);
    }
    return normalizeTextValue(value);
  }

  // Refresh dependent visibility and action state after an edit.
  function onFieldChange() {
    refreshState();
  }

  // Restore one field to the engine value and save the resulting metadata immediately.
  function onFieldReset(control) {
    if (busy) {
      return;
    }
    control.setValue(control.engineValue);
    refreshState();
    submitMetadata();
  }

  // Build all rows, storing each control by its metadata key.
  const $body = $('<div class="model-metadata-body">');
  const $limitRows = LIMIT_FIELDS.map(function buildLimitRow(config) {
    const control = buildLimitField(
      config,
      readInitialValue(config.key, 'int'),
      resetFieldLabel,
      onFieldChange,
      onFieldReset
    );
    control.engineValue = readEngineBaseline(config.key, 'int');
    controls[config.key] = control;
    return control.$row;
  });
  const $capabilityRows = CAPABILITY_FIELDS.map(function buildCapabilityRow(config) {
    const control = buildBoolField(
      config.label,
      readInitialValue(config.key, 'bool'),
      onText,
      offText,
      resetFieldLabel,
      onFieldChange,
      onFieldReset
    );
    control.engineValue = readEngineBaseline(config.key, 'bool');
    controls[config.key] = control;
    return control.$row;
  });
  const $reasoningRows = REASONING_FIELDS.map(function buildReasoningRow(config) {
    const kind = config.list === true ? 'list' : 'text';
    const labelText = t(config.label, null, config.fallback);
    const descriptionText = config.descriptionKey
      ? t(config.descriptionKey, null, config.descriptionFallback)
      : '';
    const control = buildChoiceField(
      config,
      labelText,
      descriptionText,
      readInitialValue(config.key, kind),
      resetFieldLabel,
      onFieldChange,
      onFieldReset
    );
    control.engineValue = readEngineBaseline(config.key, kind);
    controls[config.key] = control;
    return control.$row;
  });
  const $reasoningSection = buildSection('Reasoning', $reasoningRows);
  $body.append(
    buildSection(t('modelMetadata.limits', null, 'Limits'), $limitRows),
    buildSection(t('modelMetadata.capabilities', null, 'Capabilities'), $capabilityRows),
    $reasoningSection
  );

  // Build the dialog shell, then mount the enhanced selects after the DOM is attached.
  const $backdrop = $('<div class="aslm-dialog-backdrop" role="dialog" aria-modal="true">');
  const $dialog = $('<div class="aslm-dialog model-metadata-dialog">')
    .attr('aria-labelledby', 'modelMetadataTitle');
  const titleText = `${t('modelMetadata.title', null, 'Model metadata editor')} / ${engineLabel} / ${model}`;
  const $title = $('<div class="aslm-dialog-title" id="modelMetadataTitle">').text(titleText);
  const introText = t(
    'modelMetadata.intro',
    null,
    'Adjust model limits, capabilities, and reasoning parameters when the engine does not report them '
      + 'or reports them incorrectly. Every field shows the value currently in effect. Changes apply only to '
      + 'this model on the current engine. Use the reset button next to a changed field to return to the '
      + 'engine value'
  );
  const $intro = $('<div class="model-metadata-intro">').append($('<p>').text(introText));
  const $error = $('<div class="aslm-dialog-error" role="alert">').hide();
  const $actions = $('<div class="aslm-dialog-actions model-metadata-actions">');
  const $resetAll = $('<button type="button" class="preset-action-btn preset-action-btn-danger">')
    .text(t('modelMetadata.reset', null, 'Reset'));
  const $cancel = $('<button type="button" class="preset-action-btn">')
    .text(t('dialog.cancel', null, 'Cancel'));
  const $save = $('<button type="button" class="preset-action-btn preset-action-btn-primary">')
    .text(t('dialog.save', null, 'Save changes'));
  $actions.append($resetAll, $cancel, $save);
  $dialog.append($title, $intro, $body, $error, $actions);
  $backdrop.append($dialog).appendTo(document.body);

  if (selectUi) {
    Object.keys(controls).forEach(function enhanceControl(key) {
      const control = controls[key];
      if (control.$nativeControl.is('select')) {
        control.enhanced = selectUi.enhanceSelect(control.$nativeControl.get(0), {
          popoverRoot: $dialog[0]
        });
      }
    });
  }

  // Capture the starting values so unsaved changes can be detected against them.
  const initialValues = {};
  Object.keys(controls).forEach(function captureInitialValue(key) {
    initialValues[key] = cloneValue(controls[key].getValue());
  });

  // Return whether every capability a field depends on is currently on.
  function isFieldVisible(key) {
    const dependencies = FIELD_DEPENDENCIES[key];
    if (!dependencies) {
      return true;
    }
    return dependencies.every(function dependencyEnabled(dependencyKey) {
      const dependency = controls[dependencyKey];
      return !!dependency && dependency.getValue() === true;
    });
  }

  // Apply dependency visibility to rows and hide the Reasoning section when it has no visible rows.
  function updateDependencies() {
    Object.keys(controls).forEach(function updateRowVisibility(key) {
      controls[key].$row.toggle(isFieldVisible(key));
    });
    const hasVisibleReasoning = REASONING_FIELDS.some(function isReasoningFieldVisible(config) {
      return isFieldVisible(config.key);
    });
    $reasoningSection.toggle(hasVisibleReasoning);
  }

  // Return whether any field currently differs from the engine value.
  function hasEngineDifference() {
    return Object.keys(controls).some(function differsFromEngine(key) {
      return !areValuesEqual(controls[key].getValue(), controls[key].engineValue);
    });
  }

  // Return whether any field currently differs from the state captured when the editor opened.
  function hasUnsavedChanges() {
    return Object.keys(controls).some(function differsFromInitial(key) {
      return !areValuesEqual(controls[key].getValue(), initialValues[key]);
    });
  }

  // Update per-field reset buttons, dependent rows and footer actions for the current form state.
  function refreshState() {
    $error.hide();
    updateDependencies();
    Object.keys(controls).forEach(function updateFieldReset(key) {
      const control = controls[key];
      control.$reset.toggle(!areValuesEqual(control.getValue(), control.engineValue));
    });
    const dirty = hasUnsavedChanges();
    const canReset = hasEngineDifference();
    $resetAll.toggle(canReset);
    $cancel.toggle(dirty);
    $save.toggle(dirty);
    $actions.toggle(canReset || dirty);
  }

  // Restore every control to the engine values and save the resulting metadata immediately.
  function resetControlsToEngine() {
    if (busy) {
      return;
    }
    Object.keys(controls).forEach(function resetControl(key) {
      controls[key].setValue(controls[key].engineValue);
    });
    refreshState();
    submitMetadata();
  }

  // Restore every control to the values that were saved before the current edits.
  function restoreSavedControls() {
    Object.keys(controls).forEach(function restoreControl(key) {
      controls[key].setValue(initialValues[key]);
    });
    refreshState();
  }

  let busy = false;
  let closed = false;

  // Close the dialog and dispose enhanced selects.
  function close() {
    if (closed) {
      return;
    }
    closed = true;
    editorOpen = false;
    if (selectUi) {
      selectUi.closeAll();
    }
    Object.keys(controls).forEach(function destroyControlSelect(key) {
      const control = controls[key];
      if (control.enhanced) {
        control.enhanced.destroy();
        control.enhanced = null;
      }
    });
    $(document).off('keydown.modelMetadata');
    $body.off('scroll.modelMetadata');
    $backdrop.remove();
    if (previousFocus && typeof previousFocus.focus === 'function') {
      previousFocus.focus();
    }
  }

  // Collect the visible overrides that differ from the engine values; an invalid limit returns null.
  function collectMetadata() {
    const config = {};
    for (const key of Object.keys(controls)) {
      if (!isFieldVisible(key)) {
        continue;
      }
      const control = controls[key];
      const value = control.getValue();
      if (control.kind === 'int') {
        if (value === null) {
          continue;
        }
        if (value === INVALID_LIMIT) {
          return null;
        }
        if (!areValuesEqual(value, control.engineValue)) {
          config[key] = value;
        }
      } else if (control.kind === 'bool') {
        if (!areValuesEqual(value, control.engineValue)) {
          config[key] = value;
        }
      } else if (control.kind === 'list') {
        if (value.length && !areValuesEqual(value, control.engineValue)) {
          config[key] = value;
        }
      } else if (value && !areValuesEqual(value, control.engineValue)) {
        config[key] = value;
      }
    }
    return config;
  }

  // Run one write request without closing the dialog; a failure is logged instead of shown.
  async function write(request, onSuccess) {
    if (busy) {
      return;
    }
    busy = true;
    $save.prop('disabled', true);
    $resetAll.prop('disabled', true);
    $cancel.prop('disabled', true);
    try {
      const response = await request();
      onSuccess(response);
    } catch (error) {
      console.error('Failed to save model metadata', error);
    } finally {
      busy = false;
      $save.prop('disabled', false);
      $resetAll.prop('disabled', false);
      $cancel.prop('disabled', false);
    }
  }

  // Validate the current controls and persist the resulting metadata.
  function submitMetadata() {
    const config = collectMetadata();
    if (config === null) {
      $error.text(t('modelMetadata.invalidNumber', null, 'Limits must be positive whole numbers')).show();
      return;
    }
    void write(function saveRequest() {
      return postJson(METADATA_URL, { engine, model, metadata: config });
    }, function onMetadataSaved(response) {
      stored = response && response.metadata ? response.metadata : {};
      Object.keys(controls).forEach(function captureSavedValue(key) {
        initialValues[key] = cloneValue(controls[key].getValue());
      });
      refreshState();
      if (typeof settings.onSaved === 'function') {
        settings.onSaved(stored);
      }
    });
  }

  // Close the dialog on Escape unless an open select popover already consumed the key.
  function onKeyDown(event) {
    if (event.key === 'Escape' && !event.isDefaultPrevented()) {
      event.preventDefault();
      close();
    }
  }

  $save.on('click', function onSave() {
    submitMetadata();
  });
  $resetAll.on('click', function onResetAll() {
    resetControlsToEngine();
  });
  $cancel.on('click', function onCancel() {
    restoreSavedControls();
  });
  $backdrop.on('click', function onBackdropClick(event) {
    if (event.target === $backdrop[0]) {
      close();
    }
  });
  $(document).on('keydown.modelMetadata', onKeyDown);
  $body.on('scroll.modelMetadata', function onBodyScroll() {
    if (selectUi) {
      selectUi.closeAll();
    }
  });
  refreshState();
  controls[LIMIT_FIELDS[0].key].$nativeControl.trigger('focus');
}
