// Copyright NEXTGGTECH. Elastic License 2.0.

const SVG = 'http://www.w3.org/2000/svg';
const TONES = [ 'blue', 'teal', 'green', 'orange', 'purple', 'pink', 'gray' ];
const TOOL_ALIAS = /^render_widget(?:__\d+)?$/;
const WIDGET_ID = /^[a-f0-9]{32}$/;
const BUILTIN_RENDERERS = {
  metrics: renderMetrics,
  bars: renderBars,
  stacked: renderBars,
  flow: renderFlow,
  timeline: renderTimeline,
  plot: renderPlot
};

// Message segments

// Match the presentation tool in both the live stream and saved transcript.
export function isWidgetTool(segment) {
  return segment?.type === 'tool' && (segment.serverId
    ? segment.serverId === 'aslm:generative_ui'
    : TOOL_ALIAS.test(segment.alias));
}

// Read the validated widget from a completed tool call or a retained snapshot.
export function widgetFromSegment(segment) {
  const widget = segment?.structuredContent?.widget;
  return (isWidgetTool(segment) || /^widget_snapshot_[a-f0-9]{32}$/.test(segment?.alias))
    && segment.toolUi?.kind === 'generative_widget' && segment.toolUi.status === 'done'
    && widget?.version === 1 && WIDGET_ID.test(widget.id) && typeof widget.title === 'string'
    && typeof widget.summary === 'string' && Array.isArray(widget.blocks) ? widget : null;
}

// Return the text included when a response with widgets is copied.
export function widgetSummary(segment) {
  const widget = widgetFromSegment(segment);
  return widget ? `${widget.title}\n\n${widget.summary}` : '';
}

// Component rendering

// Create a widget DOM node and put all model-provided labels into text nodes.
function html(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

// Build chart geometry with renderer-owned attributes.
function svg(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

// Restrict array traversal to the server's display limits.
function rows(value, limit) {
  return Array.isArray(value) ? value.slice(0, limit).filter(row => row && typeof row === 'object') : [];
}

// Reuse the theme's series colors, cycling through them in legend order.
function tone(value, index = 0) {
  return `widget-tone-${TONES.includes(value) ? value : TONES[index % TONES.length]}`;
}

// Evaluate the bounded arithmetic tree without compiling or executing model-written code.
function evaluate(node, values, depth = 0) {
  if (Number.isFinite(node)) return node;
  if (typeof node === 'string') return Object.hasOwn(values, node) ? values[node] : NaN;
  if (!Array.isArray(node) || depth >= 32) return NaN;

  // Only the chosen conditional branch is evaluated, so it can exclude undefined operations.
  const [op, left, right, otherwise] = node;
  const a = evaluate(left, values, depth + 1);
  if (!Number.isFinite(a)) return NaN;
  if (op === 'if') return evaluate(a ? right : otherwise, values, depth + 1);
  if (op === 'abs') return Math.abs(a);
  if (op === 'sqrt') return Math.sqrt(a);
  if (op === 'sin') return Math.sin(a);
  if (op === 'cos') return Math.cos(a);
  if (op === 'log') return Math.log(a);
  const b = evaluate(right, values, depth + 1);
  if (!Number.isFinite(b)) return NaN;
  switch (op) {
    case '+': return a + b;
    case '-': return a - b;
    case '*': return a * b;
    case '/': return a / b;
    case '**': return a ** b;
    case '<': return Number(a < b);
    case '<=': return Number(a <= b);
    case '>': return Number(a > b);
    case '>=': return Number(a >= b);
    case '==': return Number(a === b);
    case '!=': return Number(a !== b);
    default: return NaN;
  }
}

// Use the chat locale for quantities generated or recalculated in the widget.
function number(value, decimals) {
  if (!Number.isFinite(value)) return 'N/A';
  const options = Number.isInteger(decimals) && decimals >= 0 && decimals <= 8
    ? { minimumFractionDigits: decimals, maximumFractionDigits: decimals }
    : { maximumSignificantDigits: 5 };
  return value.toLocaleString(document.documentElement.lang || undefined, options);
}

// Resolve an item's numeric value, including any expression bound to the sliders.
function itemValue(item, values) {
  return Object.hasOwn(item, 'expression') ? evaluate(item.expression, values) : item.value;
}

// Format a metric, optional coordinate pair, or label derived from its value.
function displayValue(item, value, values, unit) {
  if (typeof item.text === 'string') return item.text;
  const choice = rows(item.labels, 8).find(label => label.value === value);
  if (choice) return choice.label;
  if (!Number.isFinite(value)) return 'N/A';
  const formatted = number(value, item.decimals);
  if (item.secondary_expression !== undefined) {
    const second = evaluate(item.secondary_expression, values);
    return Number.isFinite(second) ? `(${formatted}; ${number(second, item.decimals)})` : 'N/A';
  }
  const suffix = item.unit || unit;
  return suffix ? `${formatted} ${suffix}` : formatted;
}

// Draw a comparison as a grid of label/value pairs.
function renderMetrics(block, values) {
  const list = html('dl', 'widget-metrics');
  for (const [index, item] of rows(block.items, 16).entries()) {
    const cell = html('div', `widget-metric ${item.tone ? tone(item.tone, index) : ''}`.trim());
    cell.append(html('dt', '', item.label), html('dd', '', displayValue(item, itemValue(item, values), values, block.unit)));
    list.append(cell);
  }
  return list;
}

// Draw comparison bars or an allocation built from the same series and labels.
function renderBars(block, values) {
  const items = rows(block.items, 16);
  const quantities = items.map(item => itemValue(item, values));
  const sizes = quantities.map(value => Number.isFinite(value) ? Math.max(value, 0) : 0);
  const stacked = block.type === 'stacked';
  const measured = stacked ? sizes.reduce((sum, size) => sum + size, 0) : Math.max(0, ...sizes);
  const total = Math.max(measured, Number.isFinite(block.total) ? block.total : 0) || 1;
  const chart = html('div', 'widget-bars');
  const stack = html('div', 'widget-bar-track');
  stack.setAttribute('aria-hidden', 'true');
  if (stacked) chart.append(stack);

  // Keep the numeric values alongside the graphic so the colors are only supplementary.
  items.forEach((item, index) => {
    const color = tone(item.tone, index);
    const row = html('div', 'widget-bar-row');
    const label = html('div', 'widget-value-row');
    const name = html('span', stacked ? `widget-legend-label ${color}` : '', item.label);
    label.append(name, html('strong', '', displayValue(item, quantities[index], values, block.unit)));
    row.append(label);
    const track = stacked ? stack : stack.cloneNode(false);
    const fill = html('span', `widget-bar-fill ${color}`);
    fill.style.width = `${100 * (sizes[index] / total)}%`;
    track.append(fill);
    if (!stacked) row.append(track);
    chart.append(row);
  });
  return chart;
}

// Draw a layered diagram with native labels and SVG connections.
function renderFlow(block) {
  const layers = [];
  for (const node of rows(block.nodes, 24)) {
    if (!Number.isInteger(node.level) || node.level < 0 || node.level >= 24) continue;
    (layers[node.level] ??= []).push(node);
  }
  const scroll = html('div', 'widget-flow-scroll');
  const diagram = html('div', 'widget-flow');
  const columnCount = Math.max(1, ...layers.filter(Boolean).map(layer => layer.length));
  diagram.style.minWidth = `${columnCount * 132 + (columnCount - 1) * 12 + 44}px`;
  diagram.setAttribute('role', 'group');
  if (block.title) diagram.setAttribute('aria-label', block.title);
  const wires = svg('svg', { 'aria-hidden': 'true' });
  const cards = new Map();

  // Lay out native cards at chat font sizes and let each row grow to fit its longest label.
  diagram.append(wires);
  layers.forEach((layer, level) => {
    const row = html('div', 'widget-flow-row');
    for (const node of layer) {
      const card = html('div', `widget-flow-node ${tone(node.tone, level)}`);
      card.append(html('strong', '', node.label));
      if (node.detail) card.append(html('small', '', node.detail));
      cards.set(node.id, { card, level });
      row.append(card);
    }
    diagram.append(row);
  });

  // Measure after layout so connectors stay attached when labels wrap or the chat is resized.
  const observer = new ResizeObserver(() => {
    if (!diagram.isConnected) {
      observer.disconnect();
      return;
    }
    const bounds = diagram.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const geometry = new Map();
    for (const [id, { card, level }] of cards) {
      const rect = card.getBoundingClientRect();
      geometry.set(id, { level, x: (rect.left + rect.right) / 2 - bounds.left, right: rect.right - bounds.left,
        top: rect.top - bounds.top, bottom: rect.bottom - bounds.top });
    }
    wires.setAttribute('viewBox', `0 0 ${bounds.width} ${bounds.height}`);
    const connections = document.createDocumentFragment();
    for (const { source, target, feedback } of rows(block.edges, 40)) {
      const a = geometry.get(source);
      const b = geometry.get(target);
      if (!a || !b) continue;
      const outside = feedback || b.level > a.level + 1;
      const mid = (a.bottom + b.top) / 2;
      const startY = (a.top + a.bottom) / 2;
      const endY = (b.top + b.bottom) / 2;
      const path = outside
        ? `M ${a.right} ${startY} H ${bounds.width - 9} V ${endY} H ${b.right}`
        : `M ${a.x} ${a.bottom} V ${mid} H ${b.x} V ${b.top}`;
      const tip = outside ? `${b.right + 5},${endY - 3} ${b.right},${endY} ${b.right + 5},${endY + 3}`
        : `${b.x - 3},${b.top - 5} ${b.x},${b.top} ${b.x + 3},${b.top - 5}`;
      const color = feedback ? 'widget-flow-feedback' : 'widget-flow-edge';
      connections.append(svg('path', { d: path, class: color }), svg('polyline', { points: tip, class: color }));
    }
    wires.replaceChildren(connections);
  });
  observer.observe(diagram);
  for (const { card } of cards.values()) observer.observe(card);
  scroll.append(diagram);
  return scroll;
}

// Draw labeled intervals on a shared horizontal scale.
function renderTimeline(block) {
  const [min, max] = block.x;
  const chart = html('div', 'widget-timeline');
  const scale = html('div', 'widget-timeline-scale');
  for (let tick = 0; tick <= 4; tick += 1) {
    scale.append(html('span', '', `${number(min + (max - min) * tick / 4)}${block.unit ? ` ${block.unit}` : ''}`));
  }
  chart.append(scale);
  for (const lane of rows(block.lanes, 8)) {
    if (lane.label) chart.append(html('strong', 'widget-lane-label', lane.label));
    const track = html('div', 'widget-lane');
    rows(lane.spans, 24).forEach((span, index) => {
      const item = html('span', `widget-interval ${tone(span.tone, index)}`, span.label);
      item.style.left = `${100 * (span.start - min) / (max - min)}%`;
      item.style.width = `${100 * (span.end - span.start) / (max - min)}%`;
      item.title = `${span.label} (${number(span.start)} - ${number(span.end)}${block.unit ? ` ${block.unit}` : ''})`;
      track.append(item);
    });
    chart.append(track);
  }
  return chart;
}

// Choose a readable axis step anchored at zero instead of dividing the range into arbitrary fractions.
function axisTicks(min, max, divisions) {
  const roughStep = (max - min) / divisions;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  if (!magnitude || !Number.isFinite(magnitude)) return [min, max];
  const normalized = roughStep / magnitude;
  const step = ([1, 2, 2.5, 5, 10].find(size => size >= normalized) || 10) * magnitude;
  if (!Number.isFinite(step)) return [min, max];
  const first = Math.ceil(min / step);
  const count = Math.max(0, Math.floor(max / step) - first + 1);
  return Array.from({ length: Math.min(count, divisions + 2) }, (_, index) => (first + index) * step);
}

// Sample the series and plot them on an explicit or automatic vertical scale.
function renderPlot(block, values, id, availableWidth) {
  const [minX, maxX] = block.x;
  const sampleValues = { ...values };
  const series = rows(block.series, 4).map((item, index) => ({
    ...item, color: tone(item.tone, index),
    data: Array.from({ length: 241 }, (_, sample) => {
      sampleValues.x = minX + (maxX - minX) * sample / 240;
      const y = evaluate(item.expression, sampleValues);
      return Number.isFinite(y) && Math.abs(y) <= 1e15 ? y : NaN;
    })
  }));
  const finite = series.flatMap(item => item.data.filter(Number.isFinite));
  const center = finite[0] ?? 0;
  const padding = Math.max(Math.abs(center) * 0.01, 1);
  const range = finite.length ? [Math.min(...finite), Math.max(...finite)] : [-1, 1];
  const [minY, maxY] = block.y ?? (range[0] === range[1] ? [center - padding, center + padding] : range);

  // Constrain the curves to the plot area while leaving the tick labels outside it.
  const plotWidth = Math.max(180, availableWidth);
  const left = 54;
  const top = 14;
  const width = plotWidth - left - 22;
  const height = Math.round(Math.max(144, Math.min(290, width * 0.42)));
  const plot = svg('svg', { viewBox: `0 0 ${plotWidth} ${top + height + 24}`, role: 'img',
    'aria-label': block.title || series.map(item => item.label).join(', ') });
  const clip = svg('clipPath', { id });
  clip.append(svg('rect', { x: left, y: top, width, height }));
  const defs = svg('defs');
  defs.append(clip);
  plot.append(defs);
  const xPos = x => left + width * ((x - minX) / (maxX - minX));
  const yPos = y => top + height * (1 - (y - minY) / (maxY - minY));
  const locale = document.documentElement.lang || undefined;
  const tickFormat = new Intl.NumberFormat(locale, { notation: 'compact', maximumSignificantDigits: 4 });
  const smallTickFormat = new Intl.NumberFormat(locale, { notation: 'scientific', maximumSignificantDigits: 3 });
  // Keep tiny tick values distinguishable without supersizing the label gutter.
  const formatTick = value => value !== 0 && Math.abs(value) < 0.001
    ? smallTickFormat.format(value) : tickFormat.format(value);
  plot.append(svg('rect', { x: left, y: top, width, height, class: 'widget-plot-frame' }));
  for (const value of axisTicks(minX, maxX, Math.max(2, Math.min(8, Math.floor(width / 68))))) {
    const x = xPos(value);
    const lineClass = value === 0 ? 'widget-axis-line' : 'widget-grid-line';
    plot.append(svg('line', { x1: x, x2: x, y1: top, y2: top + height, class: lineClass }),
      svg('text', { x, y: top + height + 18, 'text-anchor': 'middle' }, formatTick(value)));
  }
  for (const value of axisTicks(minY, maxY, 5)) {
    const y = yPos(value);
    const lineClass = value === 0 ? 'widget-axis-line' : 'widget-grid-line';
    plot.append(svg('line', { x1: left, x2: left + width, y1: y, y2: y, class: lineClass }),
      svg('text', { x: left - 8, y: y + 4, 'text-anchor': 'end' }, formatTick(value)));
  }
  const curves = svg('g', { 'clip-path': `url(#${id})` });

  // Break discontinuous curves rather than drawing across gaps or asymptotes.
  const legend = html('ul', 'widget-legend');
  for (const item of series) {
    let previousY = NaN;
    let path = '';
    item.data.forEach((value, index) => {
      const y = yPos(value);
      if (Number.isFinite(y)) {
        const move = !Number.isFinite(previousY) || Math.abs(previousY - y) > height * 2;
        path += `${move ? 'M' : 'L'}${left + width * index / 240} ${Math.max(-height * 8, Math.min(height * 9, y))} `;
      }
      previousY = y;
    });
    curves.append(svg('path', { d: path, class: `widget-curve ${item.color}` }));
    legend.append(html('li', `widget-legend-label ${item.color}`, item.label));
  }
  rows(block.markers, 6).forEach(marker => {
    const x = xPos(evaluate(marker.x, values));
    const y = yPos(evaluate(marker.y, values));
    if (Number.isFinite(x) && Number.isFinite(y)) {
      curves.append(svg('circle', { cx: x, cy: y, r: 5, class: `widget-marker ${tone(marker.tone)}` }));
    }
  });
  plot.append(curves);
  const out = html('div', 'widget-plot');
  out.append(plot, legend);
  return out;
}

// Widget state

// Restore each slider from the WebView session when reopening the same message.
function loadValues(key) {
  try {
    return JSON.parse(sessionStorage.getItem(key)) || {};
  } catch (_error) {
    // The widget is still usable in a WebView with storage disabled.
    return {};
  }
}

// Mount a complete widget once. Parent transcript updates leave this DOM subtree intact.
export function mountWidget(host, widget, messageKey, resetLabel) {
  if (host.firstChild) return;
  const key = `aslm.widget.${messageKey}.${widget.id}`;
  const saved = loadValues(key);
  const values = Object.create(null);
  const article = html('section', 'chat-widget');
  article.setAttribute('aria-label', widget.title);
  article.append(html('h3', 'widget-title', widget.title));
  const controls = [];
  const form = html('div', 'widget-controls');

  // Keep the range and its readout stable while only the bound charts are redrawn.
  for (const control of rows(widget.controls, 6)) {
    const label = html('label', 'widget-control');
    const heading = html('span', 'widget-value-row', control.label);
    const output = html('output');
    const input = html('input');
    input.type = 'range';
    input.min = control.min;
    input.max = control.max;
    input.step = control.step;
    input.value = Object.hasOwn(saved, control.id) && Number.isFinite(saved[control.id]) ? saved[control.id] : control.value;
    input.setAttribute('aria-label', control.label);
    values[control.id] = input.valueAsNumber;
    heading.append(output);
    label.append(heading, input);
    form.append(label);
    controls.push({ control, input, output });
  }

  // Insert controls after the plot, ahead of any dynamic metrics that follow it.
  const blocks = [];
  const widgetBlocks = rows(widget.blocks, 8);
  const firstPlot = widgetBlocks.findIndex(block => block.type === 'plot');
  if (controls.length && firstPlot < 0) article.append(form);
  widgetBlocks.forEach((block, index) => {
    if (!Object.hasOwn(BUILTIN_RENDERERS, block.type)) return;
    const section = html('div', 'widget-block');
    const content = html('div', block.type === 'plot' ? 'widget-plot-content' : '');
    if (block.title) section.append(html('h4', 'widget-block-title', block.title));
    section.append(content);
    if (block.note) section.append(html('p', 'widget-note', block.note));
    article.append(section);
    if (controls.length && index === firstPlot) article.append(form);
    blocks.push({ block, content, id: `widget-plot-${widget.id}-${index}` });
  });

  // Draw using the actual width for plots, which keeps axis labels legible at any chat width.
  function drawBlock(entry) {
    const { block, content, id } = entry;
    entry.width = content.clientWidth;
    content.replaceChildren(BUILTIN_RENDERERS[block.type](block, values, id, entry.width));
  }

  // Static diagrams and timelines are drawn once even when the widget contains sliders.
  function draw(dynamicOnly) {
    for (const entry of blocks) {
      const { block } = entry;
      if (!dynamicOnly || block.type === 'plot' || rows(block.items, 16).some(item => 'expression' in item)) {
        drawBlock(entry);
      }
    }
    for (const { control, output } of controls) output.value = number(values[control.id]);
  }

  // Persist one snapshot per completed slider movement without posting anything to the chat server.
  function save() {
    try {
      sessionStorage.setItem(key, JSON.stringify(values));
    } catch (_error) {
      // The current DOM still holds the slider positions when session storage is full or disabled.
    }
  }

  // Coalesce slider input into a single redraw per browser frame.
  let frame = null;
  for (const { control, input } of controls) {
    input.addEventListener('input', () => {
      values[control.id] = input.valueAsNumber;
      if (frame !== null) return;
      frame = requestAnimationFrame(() => {
        frame = null;
        if (host.isConnected) draw(true);
      });
    });
    input.addEventListener('change', save);
  }
  if (controls.length) {
    const reset = html('button', 'widget-reset', resetLabel);
    reset.type = 'button';
    reset.addEventListener('click', () => {
      for (const { control, input } of controls) {
        input.value = control.value;
        values[control.id] = input.valueAsNumber;
      }
      draw(true);
      save();
    });
    article.append(reset);
  }
  host.append(article);
  draw(false);

  const plots = blocks.filter(entry => entry.block.type === 'plot');
  if (plots.length) {
    // Chart height can change independently of width. Only recompute ticks on a width change.
    const observer = new ResizeObserver(() => {
      if (!host.isConnected) {
        observer.disconnect();
        return;
      }
      for (const entry of plots) {
        if (entry.content.clientWidth !== entry.width) drawBlock(entry);
      }
    });
    for (const { content } of plots) observer.observe(content);
  }
}
