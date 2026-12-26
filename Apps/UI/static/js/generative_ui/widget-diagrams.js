// Copyright NEXTGGTECH. Elastic License 2.0.

import { axisTicks } from './widget-charts.js';
import { button, evaluate, html, label, quantity, rows, svg, tone, visible } from './widget-primitives.js';

// Size horizontal edge gaps for the captions rather than letting them extend over cards.
function flowColumnGap(edges) {
  const captions = edges.map(edge => edge.label).filter(Boolean);
  if (!captions.length) return 24;
  const context = document.createElement('canvas').getContext('2d');
  if (!context) return 84;
  context.font = '12px ' + getComputedStyle(document.body).fontFamily;
  return Math.max(48, Math.ceil(Math.max(...captions.map(label => context.measureText(label).width))) + 16);
}

// Draw a layered diagram with selectable labels and responsive, measured connections.
export function renderFlow(block, values, width) {
  const layers = [];
  for (const node of rows(block.nodes, 24)) {
    if (!visible(node, values) || !Number.isInteger(node.level) || node.level < 0 || node.level >= 24) continue;
    (layers[node.level] ??= []).push(node);
  }
  const groups = layers.filter(Boolean);
  const edges = rows(block.edges, 40).filter(edge => visible(edge, values));
  const hasCaptions = edges.some(edge => edge.label);
  const scroll = html('div', 'widget-flow-scroll');
  const diagram = html('div', 'widget-flow');
  const columnGap = block.direction === 'horizontal' ? flowColumnGap(edges) : 24;
  const horizontalWidth = groups.length * 118 + Math.max(0, groups.length - 1) * columnGap + 24;
  const horizontal = block.direction === 'horizontal' && width >= horizontalWidth;
  if (hasCaptions) diagram.classList.add('widget-flow-labeled');
  if (horizontal) {
    diagram.classList.add('widget-flow-horizontal');
    diagram.style.setProperty('--widget-flow-columns', groups.length);
    diagram.style.columnGap = columnGap + 'px';
  }
  const columnCount = Math.max(1, ...groups.map(layer => layer.length));
  if (!horizontal && columnCount > 2) diagram.style.minWidth = `${columnCount * 102 + 30}px`;
  diagram.setAttribute('role', 'group');
  if (block.title) diagram.setAttribute('aria-label', block.title);
  const wires = svg('svg', { 'aria-hidden': 'true' });
  const cards = new Map();
  diagram.append(wires);
  groups.forEach((layer, level) => {
    const row = html('div', 'widget-flow-row');
    for (const node of layer) {
      const card = html('div', `widget-flow-node ${tone(node, level, values)}`);
      if (node.kind) card.dataset.kind = node.kind;
      if (node.group) card.append(html('small', 'widget-flow-group', node.group));
      card.append(html('strong', '', node.label));
      if (node.detail) card.append(html('small', '', node.detail));
      cards.set(node.id, { card, level });
      row.append(card);
    }
    diagram.append(row);
  });

  // Remeasure after layout so wires stay clear of labels when the chat narrows.
  let pending = null;

  // Draw on the next animation frame to avoid changing layout inside resize delivery.
  function drawWires() {
    pending = null;
    if (!diagram.isConnected) {
      observer.disconnect();
      return;
    }
    const bounds = diagram.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const geometry = new Map();
    for (const [id, { card, level }] of cards) {
      const { left, right, top, bottom } = card.getBoundingClientRect();
      geometry.set(id, { level, x: (left + right) / 2 - bounds.left, y: (top + bottom) / 2 - bounds.top,
        left: left - bounds.left, right: right - bounds.left, top: top - bounds.top, bottom: bottom - bounds.top });
    }
    wires.setAttribute('viewBox', `0 0 ${bounds.width} ${bounds.height}`);
    const connections = document.createDocumentFragment();
    const captions = document.createDocumentFragment();
    const branching = new Map();

    // Route feedback and skipped levels alongside the diagram instead of through intermediate cards.
    edges.forEach((edge, index) => {
      const a = geometry.get(edge.source);
      const b = geometry.get(edge.target);
      if (!a || !b) return;
      const outside = edge.feedback || b.level > a.level + 1;
      const midpoint = horizontal ? (a.right + b.left) / 2 : (a.bottom + b.top) / 2;
      const group = `${a.level}:${b.level}`;
      const next = branching.get(group) || 0;
      branching.set(group, next + 1);
      const track = midpoint + (next % 3 - 1) * 5;
      const side = (horizontal ? bounds.height : bounds.width) - 6 - index % 4 * 3;
      let path;
      let tip;
      let labelX;
      let labelY;
      let anchor = 'middle';
      if (horizontal) {
        path = outside ? `M${a.x} ${a.bottom} V${side} H${b.x} V${b.bottom}`
          : `M${a.right} ${a.y} H${track} V${b.y} H${b.left}`;
        tip = outside ? `${b.x - 3},${b.bottom + 5} ${b.x},${b.bottom} ${b.x + 3},${b.bottom + 5}`
          : `${b.left - 5},${b.y - 3} ${b.left},${b.y} ${b.left - 5},${b.y + 3}`;
        labelX = outside ? (a.x + b.x) / 2 : midpoint;
        labelY = outside ? bounds.height - 4 : (a.y + b.y) / 2 - 7;
      } else {
        path = outside ? `M${a.right} ${a.y} H${side} V${b.y} H${b.right}`
          : `M${a.x} ${a.bottom} V${track} H${b.x} V${b.top}`;
        tip = outside ? `${b.right + 5},${b.y - 3} ${b.right},${b.y} ${b.right + 5},${b.y + 3}`
          : `${b.x - 3},${b.top - 5} ${b.x},${b.top} ${b.x + 3},${b.top - 5}`;
        if (outside) {
          labelX = side - 4;
          if (a.level === b.level) {
            labelY = (a.y + b.y) / 2 - 5;
          } else {
            const level = Math.floor((a.level + b.level - 1) / 2);
            const upper = geometry.get(groups[level][0].id);
            const lower = geometry.get(groups[level + 1][0].id);
            labelY = (upper.bottom + lower.top) / 2 + 4;
          }
          anchor = 'end';
        } else if (Math.abs(a.x - b.x) < 1) {
          labelX = b.x + 7;
          labelY = midpoint + 4;
          anchor = 'start';
        } else {
          labelX = b.x + Math.sign(a.x - b.x) * Math.min(12, Math.abs(a.x - b.x) / 3);
          labelY = Math.max(a.bottom + 16, track - 5);
        }
      }
      const color = edge.feedback ? 'widget-flow-feedback' : 'widget-flow-edge';
      connections.append(svg('path', { d: path, class: color }), svg('polyline', { points: tip, class: color }));
      if (edge.label) captions.append(svg('text', { x: labelX, y: labelY,
        'text-anchor': anchor, class: 'widget-flow-label' }, edge.label));
    });
    wires.replaceChildren(connections, captions);
  }
  const observer = new ResizeObserver(() => {
    if (pending === null) pending = requestAnimationFrame(drawWires);
  });
  observer.observe(diagram);
  for (const { card } of cards.values()) observer.observe(card);
  scroll.append(diagram);
  return scroll;
}

// Format an elapsed time or a dated time point with the appropriate scale.
function timeText(value, block, span) {
  if (block.x_scale !== 'time') return quantity(value, block.unit);
  const date = new Date(value);
  if (Number.isNaN(date.valueOf())) return quantity(value);
  return date.toLocaleString(document.documentElement.lang || undefined, span >= 86400000
    ? { month: 'short', day: 'numeric' } : { hour: 'numeric', minute: '2-digit' });
}

// Position readable tick values above the tracks using the same domain as the intervals.
function timelineScale(block, min, max, width) {
  const scale = html('div', 'widget-timeline-scale');
  const distance = max - min;
  const count = Math.max(2, Math.min(5, Math.floor(width / 84)));
  const margin = distance * Math.min(0.25, 68 / Math.max(1, width));
  const middle = axisTicks([min, max], count, block.x_scale)
    .filter(value => value - min > margin && max - value > margin);
  for (const tick of [min, ...middle, max]) {
    const caption = html('span', '', timeText(tick, block, distance));
    caption.style.left = `${100 * (tick - min) / distance}%`;
    scale.append(caption);
  }
  return scale;
}

// Draw labeled tracks and show details for intervals that have them.
export function renderTimeline(block, values, width, view) {
  const lanes = rows(block.lanes, 12).filter(lane => visible(lane, values)).map(lane => ({
    ...lane, spans: rows(lane.spans, 24).filter(span => visible(span, values)).map(span => ({
      ...span,
      start: span.start_expression === undefined ? span.start : evaluate(span.start_expression, values),
      end: span.end_expression === undefined ? span.end : evaluate(span.end_expression, values),
    })).filter(span => Number.isFinite(span.start) && Number.isFinite(span.end) && span.end > span.start),
  })).filter(lane => lane.spans.length);
  const spans = lanes.flatMap(lane => lane.spans);
  const [min, max] = block.fixed_x || !spans.length ? block.x : [
    Math.min(block.x[0], ...spans.map(span => span.start)), Math.max(block.x[1], ...spans.map(span => span.end))
  ];
  const distance = max - min;
  const chart = html('div', 'widget-timeline');
  const detail = html('output', 'widget-timeline-detail');
  detail.hidden = true;
  detail.setAttribute('aria-live', 'polite');
  chart.append(timelineScale(block, min, max, width));
  const tracks = html('div', 'widget-timeline-tracks');
  const links = svg('svg', { class: 'widget-timeline-links', 'aria-hidden': 'true' });
  const intervals = new Map();
  tracks.append(links);

  // Keep the readable interval caption when its track is too short to fit the text.
  for (const [index, lane] of lanes.entries()) {
    if (lane.label) tracks.append(html('strong', 'widget-lane-label', lane.label));
    const track = html('div', 'widget-lane');
    for (const [position, span] of lane.spans.entries()) {
      if (span.end <= min || span.start >= max) continue;
      const start = Math.max(min, span.start);
      const end = Math.min(max, span.end);
      const caption = `${span.label} · ${timeText(span.start, block, distance)} → ${timeText(span.end, block, distance)}`;
      const key = span.id ?? `${index}-${position}`;
      const item = span.detail ? button(span.label, () => {
        detail.value = `${caption}\n${span.detail}`;
        detail.hidden = false;
        view.data.interval = key;
        view.save();
      }, 'widget-interval') : html('span', 'widget-interval', span.label);
      item.classList.add(tone(span, position, values));
      item.style.left = `${100 * (start - min) / distance}%`;
      item.style.width = `${100 * (end - start) / distance}%`;
      item.title = caption;
      if (span.id) intervals.set(span.id, item);
      if (span.detail && view.data.interval === key) {
        detail.value = `${caption}\n${span.detail}`;
        detail.hidden = false;
      }
      if (block.layout === 'gantt' && span.depends_on?.length) intervals.set(span, item);
      track.append(item);
    }
    tracks.append(track);
  }
  chart.append(tracks, detail);

  // Link predecessor intervals to the starts of the tasks that depend on them.
  if (block.layout === 'gantt' && spans.some(span => span.depends_on?.length)) {
    let pending = null;

    // Measure the settled track boxes before updating the SVG overlay.
    function drawLinks() {
      pending = null;
      if (!tracks.isConnected) {
        observer.disconnect();
        return;
      }
      const area = tracks.getBoundingClientRect();
      links.setAttribute('viewBox', `0 0 ${area.width} ${area.height}`);
      links.replaceChildren();
      for (const [span, target] of intervals) {
        if (typeof span === 'string') continue;
        const to = target.getBoundingClientRect();
        for (const id of span.depends_on) {
          const from = intervals.get(id)?.getBoundingClientRect();
          if (!from) continue;
          const x1 = from.right - area.left;
          const x2 = to.left - area.left;
          const y1 = (from.bottom + from.top) / 2 - area.top;
          const y2 = (to.bottom + to.top) / 2 - area.top;
          const bend = (x1 + x2) / 2;
          links.append(svg('path', { d: `M${x1} ${y1} H${bend} V${y2} H${x2}`, class: 'widget-flow-edge' }),
            svg('path', { d: `M${x2 - 4} ${y2 - 3} L${x2} ${y2} L${x2 - 4} ${y2 + 3}`, class: 'widget-flow-edge' }));
        }
      }
    }
    const observer = new ResizeObserver(() => {
      if (pending === null) pending = requestAnimationFrame(drawLinks);
    });
    observer.observe(tracks);
  }
  if (!lanes.length) chart.append(html('p', 'widget-note', label(view.options, 'noEvents', 'No events in this view')));
  return chart;
}
