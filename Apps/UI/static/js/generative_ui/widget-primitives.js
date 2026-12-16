// Copyright NEXTGGTECH. Elastic License 2.0.

const SVG = 'http://www.w3.org/2000/svg';
const TONES = ['blue', 'teal', 'green', 'orange', 'purple', 'pink', 'gray'];
const IMAGE_ID = /^[a-f0-9]{32}$/;

// Put model-provided text in text nodes.
export function html(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

// Build chart geometry with renderer-owned attributes.
export function svg(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

// Restrict traversal of persisted collections to the renderer's display limits.
export function rows(value, limit) {
  return Array.isArray(value) ? value.slice(0, limit).filter(row => row && typeof row === 'object') : [];
}

// Recheck saved URLs before assigning them to DOM elements.
export function webUrl(value) {
  try {
    const url = new URL(value);
    return ['https:', 'http:'].includes(url.protocol) && !url.username && !url.password ? url.href : '';
  } catch (_error) {
    // Omit malformed or non-web URLs from the presentation.
    return '';
  }
}

// Use the chat's standard navigation behavior for external links.
export function externalLink(href, label, className) {
  const link = html('a', className, label);
  link.href = href;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}

// Render simple Markdown in widget prose using the chat's parser and sanitizer.
export function formatText(element, text, { inline = false, links = true } = {}) {
  if (!text || typeof marked === 'undefined' || typeof DOMPurify === 'undefined') {
    element.textContent = text;
    return element;
  }
  const renderer = new marked.Renderer();

  // Keep literal markup and the description of an inline image as text.
  function literal({ text }) {
    return html('span', '', text).innerHTML;
  }
  renderer.html = literal;
  renderer.image = literal;
  const parse = inline ? marked.parseInline : marked.parse;
  const tags = ['strong', 'em', 'code', 'br', 'del'];
  if (!inline) tags.push('p', 'ol', 'ul', 'li', 'blockquote', 'pre');
  if (links) tags.push('a');
  const fragment = DOMPurify.sanitize(parse(text, { renderer, breaks: true }), {
    ALLOWED_TAGS: tags,
    ALLOWED_ATTR: ['href', 'title', 'start'],
    ALLOW_DATA_ATTR: false,
    ALLOW_ARIA_ATTR: false,
    RETURN_DOM_FRAGMENT: true,
  });

  // Give valid links the same destination behavior as the rest of the widget.
  for (const link of fragment.querySelectorAll('a')) {
    const url = webUrl(link.getAttribute('href'));
    if (url) {
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
    } else {
      link.replaceWith(...link.childNodes);
    }
  }
  element.classList.add('widget-formatted');
  element.replaceChildren(fragment);
  return element;
}

// Create a local widget action that never submits the surrounding chat form.
export function button(text, onClick, className = 'widget-button') {
  const control = html('button', className, text);
  control.type = 'button';
  control.addEventListener('click', onClick);
  return control;
}

// Keep a group of tab or period switches mounted as its content changes.
export function switchGroup(labels, selected, onSelect) {
  const group = html('div', 'widget-switches');
  const buttons = labels.map((label, index) => {
    const control = button(label, () => {
      buttons.forEach((item, position) => item.setAttribute('aria-pressed', String(index === position)));
      onSelect(index);
    });
    control.setAttribute('aria-pressed', String(index === selected));
    group.append(control);
    return control;
  });
  return group;
}

// Resolve theme tones, including optional conditions based on the reader's current inputs.
export function tone(value, index = 0, values = {}) {
  const item = typeof value === 'string' ? { tone: value } : value;
  const selected = rows(item?.tone_when, 6).find(rule => visible(rule, values))?.tone || item?.tone;
  return `widget-tone-${TONES.includes(selected) ? selected : TONES[index % TONES.length]}`;
}

// Resolve the same uploaded or search image in a structured widget and in a custom preview.
export function imageSources(image) {
  const path = IMAGE_ID.test(image?.file_id) ? `/api/uploads/${image.file_id}/content/` : webUrl(image?.url);
  const thumbnail = webUrl(image?.thumbnail_url);
  return [...new Set([path, thumbnail].filter(Boolean))];
}

// Render an image with its own aspect ratio and try the search preview when the original fails.
export function picture(image, onMissing, eager = false) {
  const sources = imageSources(image);
  if (!sources.length) return null;
  const img = html('img', 'widget-card-image');
  img.alt = image.alt || '';
  img.loading = eager ? 'eager' : 'lazy';
  img.referrerPolicy = 'no-referrer';
  if (['wide', 'square', 'portrait'].includes(image.ratio)) img.dataset.ratio = image.ratio;
  if (image.fit === 'contain') img.dataset.fit = 'contain';
  img.addEventListener('error', () => {
    const next = sources.shift();
    if (next) img.src = next;
    else {
      img.hidden = true;
      onMissing?.();
    }
  });
  img.src = sources.shift();
  return img;
}

// Use the chat locale for measured and calculated values.
export function number(value, decimals) {
  if (!Number.isFinite(value)) return 'N/A';
  const options = Number.isInteger(decimals) && decimals >= 0 && decimals <= 8
    ? { minimumFractionDigits: decimals, maximumFractionDigits: decimals }
    : { maximumSignificantDigits: 6 };
  return value.toLocaleString(document.documentElement.lang || undefined, options);
}

// Format compact values with an optional unit without leaving extra spaces.
export function quantity(value, unit, decimals) {
  return [number(value, decimals), unit].filter(Boolean).join(' ');
}

// Treat zero, empty selections and invalid results as false conditions.
function truth(value) {
  return Array.isArray(value) ? value.length > 0 : Boolean(value);
}

// Evaluate the validated arithmetic tree without compiling or executing model-written code.
export function evaluate(node, values, depth = 0) {
  if (Number.isFinite(node)) return node;
  if (typeof node === 'string') return Object.hasOwn(values, node) ? values[node] : NaN;
  if (!Array.isArray(node) || depth >= 32) return NaN;
  const [op, left, right, otherwise] = node;
  if (op === 'text') return typeof left === 'string' ? left : NaN;
  const part = value => evaluate(value, values, depth + 1);
  const a = part(left);

  // Conditions short circuit so a hidden branch can contain an undefined result.
  if (op === 'if') return part(truth(a) ? right : otherwise);
  if (op === 'and') return Number(truth(a) && node.slice(2).every(value => truth(part(value))));
  if (op === 'or') return Number(truth(a) || node.slice(2).some(value => truth(part(value))));
  if (op === 'not') return Number(!truth(a));
  if (op === 'at') return Array.isArray(a) ? a[right] ?? NaN : NaN;
  if (op === 'len') return typeof a === 'string' || Array.isArray(a) ? a.length : NaN;
  if (op === 'lower') return typeof a === 'string' ? a.toLocaleLowerCase() : NaN;
  if (op === 'sum') return Array.isArray(a) && a.every(Number.isFinite) ? a.reduce((sum, item) => sum + item, 0) : NaN;
  if (op === 'abs') return Math.abs(a);
  if (op === 'sqrt') return Math.sqrt(a);
  if (op === 'sin') return Math.sin(a);
  if (op === 'cos') return Math.cos(a);
  if (op === 'log') return Math.log(a);
  if (op === 'floor') return Math.floor(a);
  if (op === 'ceil') return Math.ceil(a);

  // Handle string and collection operations before evaluating numeric operators.
  const b = part(right);
  if (op === 'contains') return Number((Array.isArray(a) || typeof a === 'string') && a.includes(b));
  if (op === 'in' || op === 'not in') {
    const included = (Array.isArray(b) || typeof b === 'string') && b.includes(a);
    return Number(op === 'in' ? included : !included);
  }
  if (op === '==' || op === '!=') {
    if (Number.isNaN(a) || Number.isNaN(b)) return NaN;
    return Number(op === '==' ? a === b : a !== b);
  }
  if (op === '+' && (typeof a === 'string' || typeof b === 'string')) return `${a}${b}`.slice(0, 1000);
  if (op === 'min' || op === 'max') {
    const numbers = [a, b, ...node.slice(3).map(part)];
    return numbers.every(Number.isFinite) ? Math[op](...numbers) : NaN;
  }
  if (op === 'round' && Number.isFinite(a)) {
    const factor = 10 ** Math.max(-8, Math.min(8, Math.round(right === undefined ? 0 : b)));
    return Math.round(a * factor) / factor;
  }
  if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
  switch (op) {
    case 'clamp': return Math.min(part(otherwise), Math.max(b, a));
    case '+': return a + b;
    case '-': return a - b;
    case '*': return a * b;
    case '/': return a / b;
    case '%': return ((a % b) + b) % b;
    case '**': return a ** b;
    case '<': return Number(a < b);
    case '<=': return Number(a <= b);
    case '>': return Number(a > b);
    case '>=': return Number(a >= b);
    default: return NaN;
  }
}

// Apply a validated conditional visibility rule when one was supplied.
export function visible(item, values) {
  return item.when === undefined || truth(evaluate(item.when, values));
}

// Resolve a fallback string or a computed value without HTML interpretation.
export function display(result, unit, decimals) {
  if (typeof result === 'string') return result;
  return quantity(result, unit, decimals);
}

// Resolve an item's numeric or text value from the reader's inputs.
export function itemValue(item, values) {
  return Object.hasOwn(item, 'expression') ? evaluate(item.expression, values) : item.text ?? item.value;
}

// Format a metric, optional coordinate pair, or label derived from its value.
export function displayValue(item, value, values, unit) {
  const choice = rows(item.labels, 8).find(label => label.value === value);
  if (choice) return choice.label;
  if (item.secondary_expression !== undefined) {
    const second = evaluate(item.secondary_expression, values);
    return Number.isFinite(value) && Number.isFinite(second)
      ? `(${number(value, item.decimals)}, ${number(second, item.decimals)})` : 'N/A';
  }
  return display(value, item.unit || unit, item.decimals);
}

// Choose a readable local caption without adding controls the component does not offer.
export function label(options, key, fallback) {
  return options.translate?.(key, fallback) || fallback;
}
