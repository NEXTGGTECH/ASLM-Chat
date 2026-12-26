// Copyright NEXTGGTECH. Elastic License 2.0.

import { button, html, label, rows, visible } from './widget-primitives.js';

const TEXT_TYPES = ['text', 'textarea', 'date', 'time', 'color'];
const MULTI_TYPES = ['multiselect', 'checklist'];
const NUMERIC_TYPES = ['slider', 'number', 'stepper', 'range', 'xy'];

// Compare the scalar or small vector values supported by the control contract.
export function sameValue(first, second) {
  if (Array.isArray(first) && Array.isArray(second)) {
    return first.length === second.length && first.every((value, index) => value === second[index]);
  }
  return first === second;
}

// Clamp numbers and discard saved choices that no longer appear in this revision.
function normalize(control, value) {
  const initial = control.value;
  if (control.type === 'toggle') return Number(value === 1 || value === true);
  if (TEXT_TYPES.includes(control.type)) {
    return typeof value === 'string' ? value.slice(0, control.type === 'textarea' ? 2000 : 200) : initial;
  }
  if (control.options) {
    const allowed = rows(control.options, 24).map(item => item.value);
    if (MULTI_TYPES.includes(control.type)) {
      return Array.isArray(value) ? allowed.filter(item => value.includes(item)) : initial;
    }
    return allowed.includes(value) ? value : initial;
  }

  // Use the step lattice for linked fields and dragged chart markers as well as native sliders.
  function bounded(item, fallback) {
    if (!Number.isFinite(item)) return fallback;
    const boundedValue = Math.min(control.max, Math.max(control.min, item));
    const stepped = control.min + Math.round((boundedValue - control.min) / control.step) * control.step;
    return Math.min(control.max, Math.max(control.min, Number(stepped.toPrecision(14))));
  }

  if (control.type === 'range' || control.type === 'xy') {
    const vector = Array.isArray(value) ? value : initial;
    const pair = [bounded(vector[0], initial[0]), bounded(vector[1], initial[1])];
    return control.type === 'range' ? pair.sort((a, b) => a - b) : pair;
  }
  return bounded(value, initial);
}

// Configure native numeric fields with the validated shared bounds.
function numericInput(control, type) {
  const input = html('input');
  input.type = type;
  input.min = control.min;
  input.max = control.max;
  input.step = control.step;
  return input;
}

// Connect a numeric input to its result and restore a valid value after incomplete entry.
function bindNumber(input, onInput, onCommit) {
  input.addEventListener('input', () => {
    if (Number.isFinite(input.valueAsNumber)) onInput(input.valueAsNumber);
  });
  input.addEventListener('change', onCommit);
  input.addEventListener('blur', onCommit);
}

// Render a range, an XY pad, a slider with exact entry, or a stepper.
function numericField(control, field, heading, change, options) {
  const kind = control.type;
  const pair = kind === 'range' || kind === 'xy';
  const captions = kind === 'range'
    ? [label(options, 'minimum', 'Minimum'), label(options, 'maximum', 'Maximum')] : ['X', 'Y'];
  const wrapper = html('div', 'widget-number-inputs');
  const entries = Array.from({ length: pair ? 2 : 1 }, (_, index) => {
    const input = numericInput(control, 'number');
    input.setAttribute('aria-label', pair ? `${control.label} ${captions[index]}` : control.label);
    if (pair) {
      const position = html('label', 'widget-range-end', captions[index]);
      position.append(input);
      wrapper.append(position);
    } else {
      wrapper.append(input);
    }
    return input;
  });
  const sliders = [];
  let pad;
  let knob;
  let current = control.value;

  // Route changes in one component through the same vector value.
  function replace(index, value) {
    if (!pair) return change(value);
    const next = [...current];
    next[index] = kind !== 'range' ? value : index === 0 ? Math.min(value, next[1]) : Math.max(value, next[0]);
    change(next);
  }

  if (kind === 'slider' || kind === 'range') {
    for (const [index, input] of entries.entries()) {
      const slider = numericInput(control, 'range');
      slider.setAttribute('aria-label', input.getAttribute('aria-label'));
      bindNumber(slider, value => replace(index, value), () => update(current));
      sliders.push(slider);
    }
    if (kind === 'slider') {
      heading.append(wrapper);
      if (control.unit) wrapper.append(html('span', 'widget-unit', control.unit));
      field.append(sliders[0]);
    } else {
      entries.forEach((input, index) => input.parentElement.append(sliders[index]));
    }
  }

  // XY input also exposes equivalent keyboard-editable coordinates.
  if (kind === 'xy') {
    pad = html('div', 'widget-xy-pad');
    knob = html('span', 'widget-xy-knob');
    pad.setAttribute('aria-hidden', 'true');
    pad.append(knob);
    const position = event => {
      const bounds = pad.getBoundingClientRect();
      const span = control.max - control.min;
      change([control.min + span * (event.clientX - bounds.left) / bounds.width,
        control.max - span * (event.clientY - bounds.top) / bounds.height]);
    };
    pad.addEventListener('pointerdown', event => {
      if (field.disabled || event.button !== 0) return;
      pad.setPointerCapture(event.pointerId);
      position(event);
    });
    pad.addEventListener('pointermove', event => {
      if (pad.hasPointerCapture(event.pointerId)) position(event);
    });
    field.append(pad);
  }
  if (kind === 'stepper') {
    for (const [direction, glyph, caption] of [[-1, '−', 'Decrease'], [1, '+', 'Increase']]) {
      const step = button(glyph, () => change(current + control.step * direction));
      step.setAttribute('aria-label', `${label(options, caption.toLowerCase(), caption)} ${control.label}`);
      if (direction < 0) wrapper.prepend(step);
      else wrapper.append(step);
    }
  }
  if (kind !== 'slider') {
    if (control.unit) wrapper.append(html('span', 'widget-unit', control.unit));
    field.append(wrapper);
  }
  entries.forEach((input, index) => bindNumber(input, value => replace(index, value), () => update(current)));

  // Keep the text entry under the cursor while typing and synchronize its siblings.
  function update(value) {
    current = value;
    const vector = pair ? value : [value];
    entries.forEach((input, index) => {
      if (document.activeElement !== input || !Number.isFinite(input.valueAsNumber)) input.value = vector[index];
      if (sliders[index]) sliders[index].value = vector[index];
    });
    if (knob) {
      const span = control.max - control.min;
      knob.style.left = `${100 * (value[0] - control.min) / span}%`;
      knob.style.top = `${100 * (control.max - value[1]) / span}%`;
    }
  }
  for (const [index, input] of entries.entries()) {
    input.addEventListener('change', () => { input.value = pair ? current[index] : current; });
  }
  return update;
}

// Render string and date inputs with native editing behavior.
function textField(control, field, change) {
  const kind = control.type;
  const input = html(kind === 'textarea' ? 'textarea' : 'input');
  if (kind !== 'textarea') input.type = kind;
  else input.rows = 3;
  input.maxLength = kind === 'textarea' ? 2000 : 200;
  input.placeholder = control.placeholder || '';
  input.setAttribute('aria-label', control.label);
  input.addEventListener('input', () => change(input.value));
  field.append(input);
  return value => {
    if (input.value !== value) input.value = value;
  };
}

// Render choices with native selection or grouped buttons, retaining typed option values.
function choiceField(control, field, change, key) {
  const options = rows(control.options, 24);
  const kind = control.type;
  if (kind === 'select') {
    const input = html('select');
    input.setAttribute('aria-label', control.label);
    options.forEach((option, index) => input.add(new Option(option.label, index)));
    input.addEventListener('change', () => change(options[input.selectedIndex]?.value));
    field.append(input);
    return value => { input.selectedIndex = options.findIndex(option => option.value === value); };
  }

  const group = html('div', 'widget-choices');
  field.append(group);
  if (kind === 'multiselect') {
    let active = [];
    const buttons = options.map(option => button(option.label, () => {
      change(active.includes(option.value) ? active.filter(value => value !== option.value) : [...active, option.value]);
    }));
    group.append(...buttons);
    return value => {
      active = value;
      buttons.forEach((control, index) =>
        control.setAttribute('aria-pressed', String(active.includes(options[index].value))));
    };
  }
  if (kind === 'segmented') {
    const buttons = options.map(option => button(option.label, () => change(option.value)));
    group.append(...buttons);
    return value => buttons.forEach((control, index) =>
      control.setAttribute('aria-pressed', String(options[index].value === value)));
  }

  // Give radio and checkbox options native focus and labels.
  const multi = kind === 'checklist';
  const inputs = options.map(option => {
    const wrapper = html('label', 'widget-choice');
    const input = html('input');
    input.type = multi ? 'checkbox' : 'radio';
    if (!multi) input.name = key;
    wrapper.append(input, html('span', '', option.label));
    group.append(wrapper);
    return input;
  });
  group.addEventListener('change', event => {
    change(multi ? options.filter((_option, index) => inputs[index].checked).map(option => option.value)
      : options[inputs.indexOf(event.target)]?.value);
  });
  return value => options.forEach((option, index) => {
    inputs[index].checked = multi ? value.includes(option.value) : value === option.value;
  });
}

// Keep inputs mounted while calculated outputs, visibility and validation update.
export function mountControls(spec, saved, id, options, onChange) {
  const form = html('div', 'widget-controls');
  const defaults = Object.create(null);
  const values = Object.create(null);
  const overrides = Object.create(null);
  const entries = new Map();
  for (const control of rows(spec, 12)) {
    if (!Object.hasOwn(control, 'value')) continue;
    defaults[control.id] = control.value;
    values[control.id] = normalize(control, saved[control.id] ?? control.value);
    if (!Object.hasOwn(saved, control.id) || sameValue(values[control.id], defaults[control.id])) {
      values[control.id] = defaults[control.id];
    } else {
      overrides[control.id] = values[control.id];
    }
  }

  // Apply a batch atomically so compound presets and XY adjustments redraw once.
  function set(changes) {
    let updated = false;
    for (const [key, value] of Object.entries(changes)) {
      const entry = entries.get(key);
      if (!entry || !Object.hasOwn(defaults, key)) continue;
      const next = normalize(entry.control, value);
      if (sameValue(values[key], next)) continue;
      values[key] = next;
      if (sameValue(next, defaults[key])) delete overrides[key];
      else overrides[key] = next;
      entry.write(next);
      updated = true;
    }
    if (updated) onChange();
  }

  // Render each declared input, keeping its built-in label and optional rules.
  for (const control of rows(spec, 12)) {
    const kind = control.type || 'slider';
    const field = html('fieldset', `widget-control widget-control-${kind}`);
    const heading = html('div', 'widget-value-row', control.label);
    const error = html('small', 'widget-control-error', control.error);
    const key = `${id}-${control.id}`;
    const change = value => set({ [control.id]: value });
    heading.id = key;
    field.setAttribute('aria-labelledby', key);
    field.append(heading);
    let write = () => {};
    if (kind === 'presets') {
      const group = html('div', 'widget-choices');
      for (const preset of rows(control.presets, 12)) group.append(button(preset.label, () => set(preset.set)));
      field.append(group);
    } else if (kind === 'toggle') {
      const input = html('input');
      input.type = 'checkbox';
      input.setAttribute('role', 'switch');
      input.setAttribute('aria-label', control.label);
      input.addEventListener('change', () => change(Number(input.checked)));
      field.append(input);
      write = value => { input.checked = value === 1; };
    } else if (NUMERIC_TYPES.includes(kind)) {
      write = numericField(control, field, heading, change, options);
    } else if (TEXT_TYPES.includes(kind)) {
      write = textField(control, field, change);
    } else if (control.options) {
      write = choiceField(control, field, change, key);
    }
    error.id = `${key}-error`;
    error.hidden = true;
    field.append(error);
    write(values[control.id]);
    entries.set(control.id, { field, error, control, write });
    form.append(field);
  }

  // Keep conditional inputs in the DOM and keep errors associated with the relevant field.
  function update(scope) {
    for (const { control, field, error } of entries.values()) {
      field.hidden = !visible(control, scope);
      field.disabled = control.enabled_when !== undefined && !visible({ when: control.enabled_when }, scope);
      const invalid = control.error_when !== undefined
        && visible({ when: control.error_when }, scope) && !field.hidden && !field.disabled;
      error.hidden = !invalid;
      if (invalid) {
        field.setAttribute('aria-describedby', error.id);
        field.setAttribute('aria-invalid', 'true');
      } else {
        field.removeAttribute('aria-describedby');
        field.removeAttribute('aria-invalid');
      }
    }
    form.hidden = ![...entries.values()].some(entry => !entry.field.hidden);
  }
  return { form, values, defaults, overrides, set, update };
}
