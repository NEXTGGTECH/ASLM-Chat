// Copyright NEXTGGTECH. Elastic License 2.0.

import {
  button, displayValue, evaluate, html, itemValue, label, number, quantity, rows, svg, switchGroup, tone, visible
} from './widget-primitives.js';

const BAR_KINDS = ['bar', 'grouped_bar', 'stacked_bar', 'histogram', 'waveform'];
const BANDED_KINDS = ['bar', 'grouped_bar', 'stacked_bar', 'waveform', 'candlestick', 'range'];
const BAND_FILL = 0.8;
const HEATMAP_ROW_FILL = 0.9;
const CANDLE_BODY = 0.64;
const RADIAL_KINDS = ['pie', 'donut', 'gauge', 'radar'];
const TIME_STEPS = [1000, 5000, 15000, 30000, 60000, 300000, 900000, 1800000, 3600000, 10800000,
  21600000, 43200000, 86400000, 604800000, 2592000000, 7776000000, 31536000000];

// Retain missing samples as gaps and evaluate formulas on the same axis as measured points.
function sample(dataset, block, values) {
  const [min, max] = dataset.x;
  const scope = { ...values };
  return rows(dataset.series, 8).map((series, index) => {
    const data = series.points ?? Array.from({ length: 241 }, (_, i) => {
      scope.x = block.x_scale === 'log' ? min * (max / min) ** (i / 240) : min + (max - min) * i / 240;
      return { x: scope.x, y: evaluate(series.expression, scope) };
    });
    return { ...series, index, color: tone(series, index, values),
      data: data.map(point => ({ ...point, y: Number.isFinite(point.y) && Math.abs(point.y) <= 1e15
        && (block.y_scale !== 'log' || point.y > 0) ? point.y : NaN })) };
  });
}

// Include candle wicks, stacked sums and real zero baselines in the visible domain.
function extent(series, kind, logScale) {
  const values = [];
  const sums = new Map();
  for (const item of series) {
    for (const point of item.data) {
      if (!Number.isFinite(point.y)) continue;
      values.push(point.low ?? point.y, point.high ?? point.y);
      if (kind === 'stacked_bar') {
        const key = `${point.x}:${point.y < 0}`;
        sums.set(key, (sums.get(key) || 0) + point.y);
      }
    }
  }
  if (!values.length) return logScale ? [1, 10] : [0, 1];
  if (BAR_KINDS.includes(kind) && !logScale) values.push(0, ...sums.values());
  return [Math.min(...values), Math.max(...values)];
}

// Pad inferred bounds and retain the reference scale when an input changes.
function domain(block, dataset, series, values, defaults) {
  if (block.y) return block.y;
  const [lo, hi] = extent(series, block.kind, block.y_scale === 'log');
  const reference = block.scale === 'shared' ? block.periods ?? [dataset] : [dataset];
  const ref = reference.flatMap(entry => {
    if (block.scale === 'fit') return [];
    if (block.scale !== 'shared' && !entry.series.some(item => item.expression !== undefined)) return [];
    return extent(sample(entry, block, defaults ?? values), block.kind, block.y_scale === 'log');
  });
  const min = Math.min(lo, ...ref);
  const max = Math.max(hi, ...ref);
  if (block.y_scale === 'log') return min === max ? [min / 2, max * 2] : [min * 0.9, max * 1.1];
  const pad = (max - min) * 0.06 || Math.max(Math.abs(min) * 0.03, 0.5);
  return [BAR_KINDS.includes(block.kind) && min === 0 ? 0 : min - pad, max + pad];
}

// Choose readable linear, logarithmic, time or categorical ticks.
export function axisTicks(bounds, count, scale, categories) {
  const [min, max] = bounds;
  if (scale === 'category') {
    const stride = Math.max(1, Math.ceil((max - min) / count));
    return (categories || []).map((_label, index) => index)
      .filter(index => index >= min && index <= max && index % stride === 0);
  }
  if (scale === 'log') {
    const from = Math.ceil(Math.log10(min));
    const to = Math.floor(Math.log10(max));
    const stride = Math.max(1, Math.ceil((to - from + 1) / count));
    return to < from ? [min, max] : Array.from({ length: Math.floor((to - from) / stride) + 1 },
      (_, index) => 10 ** (from + index * stride));
  }
  const rough = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  if (!magnitude || !Number.isFinite(magnitude)) return [min, max];
  const step = (scale === 'time' ? TIME_STEPS.find(value => value >= rough) : null)
    ?? ([1, 2, 2.5, 5, 10].find(value => value >= rough / magnitude) || 10) * magnitude;
  const first = Math.ceil(min / step);
  const length = Math.max(0, Math.min(count + 3, Math.floor(max / step) - first + 1));
  return length ? Array.from({ length }, (_, index) => (first + index) * step) : [min, max];
}

// Format actual coordinates independently from tick abbreviations.
function axisText(value, scale, categories, span, short = false, timeZone = 'UTC') {
  const locale = document.documentElement.lang || undefined;
  if (scale === 'category') return categories?.[Math.round(value)] ?? number(value);
  if (scale === 'time') {
    const date = new Date(value);
    if (Number.isNaN(date.valueOf())) return number(value);
    const options = span < 86400000
      ? { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', ...(span < 60000 ? { second: '2-digit' } : {}) }
      : { month: 'short', day: 'numeric', ...(span >= 31536000000 ? { year: 'numeric' } : {}) };
    try {
      return date.toLocaleString(locale, { ...options, timeZone: timeZone === 'local' ? undefined : timeZone });
    } catch (error) {
      // Older browser time zone databases can lack a server-validated alias.
      if (!(error instanceof RangeError)) throw error;
      return date.toLocaleString(locale, { ...options, timeZone: 'UTC' });
    }
  }
  if (!short) return number(value);
  const notation = value !== 0 && Math.abs(value) < 0.001 ? 'scientific' : 'compact';
  return new Intl.NumberFormat(locale, { notation, maximumSignificantDigits: 4 }).format(value);
}

// Scale validated data, with an inverse for pointer and keyboard interactions.
function projector(bounds, start, length, scale) {
  const logarithmic = scale === 'log';
  const lower = logarithmic ? Math.log(bounds[0]) : bounds[0];
  const span = (logarithmic ? Math.log(bounds[1]) : bounds[1]) - lower;
  const convert = value => start + length * (((logarithmic ? Math.log(value) : value) - lower) / span);
  convert.invert = position => {
    const equivalent = lower + (position - start) * span / length;
    return logarithmic ? Math.exp(equivalent) : equivalent;
  };
  return convert;
}

// Order the actual positions used by the marks on one axis.
function uniquePositions(values) {
  return [...new Set(values)].sort((a, b) => a - b);
}

// Pick a safe interval between rendered columns or heatmap cells.
function spacing(values, project, fallback) {
  const unique = uniquePositions(values);
  const widths = unique.slice(1).map((item, index) => Math.abs(project(item) - project(unique[index])));
  return Math.min(fallback, ...widths.filter(value => value > 0));
}

// Keep heatmap labels and cell sizes consistent when a series is hidden.
function heatmapPositions(datasets) {
  const points = datasets.flatMap(dataset => dataset.series.flatMap(series => series.points ?? []));
  return { x: uniquePositions(points.map(point => point.x)), y: uniquePositions(points.map(point => point.y)) };
}

// Use the nearest separation between occupied positions, allowing room for a single isolated cell.
function heatmapBand(positions, project, span) {
  return spacing(positions, project, span / (positions.length > 1 ? positions.length - 1 : 2));
}

// Extend an inferred heatmap axis to the outer edges of its cells.
function heatmapDomain(bounds, positions, scale, fill) {
  if (!positions.length) return bounds;
  const log = scale === 'log';
  const project = log ? Math.log : Number;
  const [start, end] = bounds.map(project);
  const padding = heatmapBand(positions, project, end - start) * fill / 2;
  const left = Math.min(start, project(positions[0]) - padding);
  const right = Math.max(end, project(positions.at(-1)) + padding);
  return log ? [Math.max(Number.MIN_VALUE, Math.exp(left)), Math.exp(right)] : [left, right];
}

// Reserve the space occupied by complete marks at a dataset's inferred edges.
function horizontalDomain(block, datasets, heatmap) {
  const bounds = [Math.min(...datasets.map(dataset => dataset.x[0])), Math.max(...datasets.map(dataset => dataset.x[1]))];
  if (block.x_scale === 'category' || datasets.every(dataset => dataset.fixed_x)) return bounds;
  if (heatmap) return heatmapDomain(bounds, heatmap.x, block.x_scale, BAND_FILL);
  if (!BANDED_KINDS.includes(block.kind) && block.kind !== 'scatter') return bounds;
  const log = block.x_scale === 'log';
  const project = log ? Math.log : Number;
  const [start, end] = bounds.map(project);
  const span = end - start;
  const fill = ['candlestick', 'range'].includes(block.kind) ? BAND_FILL * CANDLE_BODY : BAND_FILL;
  let left = start;
  let right = end;

  // Use each series separately so hiding series cannot make its remaining marks exceed the reserved interval.
  for (const dataset of datasets) {
    if (dataset.fixed_x) continue;
    if (block.kind === 'scatter') {
      const padding = span * 0.04;
      left = Math.min(left, project(dataset.x[0]) - padding);
      right = Math.max(right, project(dataset.x[1]) + padding);
      continue;
    }
    for (const series of dataset.series) {
      const positions = series.points?.map(point => point.x) ?? dataset.x;
      const positionsInBounds = positions.filter(position => position >= bounds[0] && position <= bounds[1]);
      if (!positionsInBounds.length) continue;
      const count = Math.max(2, series.points?.length ?? 241);

      // The drawing caps bands at the viewport width per sample, including both new margins.
      const padding = spacing(positions, project, span / (count - fill)) * fill / 2;
      left = Math.min(left, project(Math.min(...positionsInBounds)) - padding);
      right = Math.max(right, project(Math.max(...positionsInBounds)) + padding);
    }
  }
  if (!log) return [left, right];
  return [left === start ? bounds[0] : Math.max(Number.MIN_VALUE, Math.exp(left)),
    right === end ? bounds[1] : Math.exp(right)];
}

// Draw a discontinuity as separate paths and close each filled area separately.
function curve(group, item, kind, x, y, baseline, box, fillId) {
  let run = [];
  for (const point of [...item.data, { y: NaN }]) {
    if (Number.isFinite(point.y)) {
      const current = [x(point.x), y(point.y)];
      const prior = run.at(-1);
      if (!prior || kind === 'scatter' || Math.abs(current[1] - prior[1]) <= box.height * 3
          || (current[1] - box.top - box.height / 2) * (prior[1] - box.top - box.height / 2) >= 0) {
        run.push(current);
        continue;
      }
    }
    if (!run.length) continue;
    const path = run.map(([px, py], index) => {
      const bounded = Math.max(box.top - box.height * 8, Math.min(box.top + box.height * 9, py));
      if (!index) return `M${px} ${bounded}`;
      return kind === 'step' ? `H${px}V${bounded}` : `L${px} ${bounded}`;
    }).join(' ');
    if (fillId && run.length > 1) {
      const area = svg('path', { d: `${path} L${run.at(-1)[0]} ${baseline} H${run[0][0]} Z`,
        class: `widget-area ${item.color}` });
      area.style.fill = `url(#${fillId})`;
      group.append(area);
    }
    if (kind !== 'scatter') group.append(svg('path', { d: path, class: `widget-curve ${item.color}` }));
    if (kind === 'scatter' || run.length === 1) {
      for (const [cx, cy] of run) group.append(svg('circle', { cx, cy, r: 3.5, class: `widget-marker ${item.color}` }));
    }
    run = Number.isFinite(point.y) ? [[x(point.x), y(point.y)]] : [];
  }
}

// Draw columns, signed waveforms, heat cells or the full range of each price or measurement.
function shapes(group, series, kind, x, y, box, heatmap) {
  const data = series.flatMap(item => item.data);
  const band = (heatmap ? heatmapBand(heatmap.x, x, box.width)
    : spacing(data.map(point => point.x), x, box.width / Math.max(2, data.length))) * BAND_FILL;
  const heatHeight = heatmap ? heatmapBand(heatmap.y, y, box.height) * HEATMAP_ROW_FILL : 0;
  const heatValues = heatmap ? data.map(point => point.value) : [];
  const heatMin = Math.min(...heatValues);
  const heatSpan = Math.max(...heatValues) - heatMin || 1;
  const stacked = new Map();

  // Use one bar baseline per sign so opposite contributions stay distinguishable.
  series.forEach((item, index) => {
    for (const point of item.data) {
      if (!Number.isFinite(point.y)) continue;
      const cx = x(point.x);
      if (kind === 'candlestick' || kind === 'range') {
        const color = kind === 'range' ? item.color : point.y >= point.open ? 'widget-tone-green' : 'widget-tone-pink';
        group.append(svg('line', { x1: cx, x2: cx, y1: y(point.low), y2: y(point.high),
          class: `widget-curve ${color}` }));
        const high = kind === 'range' ? point.high : Math.max(point.open, point.y);
        const low = kind === 'range' ? point.low : Math.min(point.open, point.y);
        group.append(svg('rect', { x: cx - band * CANDLE_BODY / 2, width: band * CANDLE_BODY,
          y: y(high), height: Math.max(1, y(low) - y(high)), class: `widget-marker ${color}` }));
        continue;
      }
      if (kind === 'heatmap') {
        const cell = svg('rect', { x: cx - band / 2, y: y(point.y) - heatHeight / 2, width: band, height: heatHeight,
          rx: 2, class: `widget-heat-cell ${item.color}` });
        cell.style.setProperty('--widget-heat', `${25 + 75 * (point.value - heatMin) / heatSpan}%`);
        group.append(cell);
        continue;
      }

      // Histograms use the bin's measured width. Grouped bars subdivide each category.
      const grouped = kind !== 'stacked_bar' && series.length > 1;
      const allocation = point.low_x === undefined ? band : Math.abs(x(point.high_x) - x(point.low_x)) * 0.94;
      const size = allocation / (grouped ? series.length : 1);
      const key = `${point.x}:${point.y < 0}`;
      const baseline = kind === 'stacked_bar' ? stacked.get(key) || 0 : 0;
      const end = baseline + point.y;
      if (kind === 'stacked_bar') stacked.set(key, end);
      group.append(svg('rect', { x: cx - allocation / 2 + (grouped ? size * index : 0), width: Math.max(1, size - 1),
        y: Math.min(y(baseline), y(end)), height: Math.abs(y(end) - y(baseline)), rx: 1.5,
        class: `widget-marker ${item.color}` }));
    }
  });
}

// Label occupied heatmap positions, omitting labels that would overlap at the current zoom.
function heatmapTicks(positions, bounds, project, gap) {
  let last;
  return positions.filter(value => {
    if (value < bounds[0] || value > bounds[1]) return false;
    const position = project(value);
    if (last !== undefined && Math.abs(position - last) < gap) return false;
    last = position;
    return true;
  });
}

// Build chart geometry with enough room for scale labels at the active message width.
function cartesian(block, series, id, availableWidth, boundsX, boundsY, values, heatmap) {
  const small = block.kind === 'sparkline';
  const totalWidth = Math.max(220, availableWidth);
  const left = small ? 6 : Math.min(64, Math.max(38, totalWidth * 0.14));
  const top = 14;
  const width = totalWidth - left - 18;
  const height = small ? 56 : Math.round(Math.max(142, Math.min(248, width * 0.39)));
  const totalHeight = top + height + (small ? 7 : 28);
  const box = { left, top, width, height, totalWidth, totalHeight };
  const x = projector(boundsX, left, width, block.x_scale);
  const y = projector(boundsY, top + height, -height, block.y_scale);
  const plot = svg('svg', { viewBox: `0 0 ${totalWidth} ${totalHeight}`, role: 'img',
    'aria-label': block.title || series.map(item => item.label).filter(Boolean).join(', ') || 'Chart' });
  if (block.range_select || block.markers?.some(marker => marker.x_control || marker.y_control)) {
    plot.classList.add('widget-plot-gestures');
  }
  const defs = svg('defs');
  const clip = svg('clipPath', { id });
  const rect = { x: left, y: top, width, height };
  clip.append(svg('rect', rect));
  defs.append(clip);
  plot.append(defs);
  if (!small) plot.append(svg('rect', { ...rect, class: 'widget-plot-frame' }));

  // Draw tick grids separately from the clipped data marks.
  for (const axis of small ? [] : ['x', 'y']) {
    const horizontal = axis === 'x';
    const project = horizontal ? x : y;
    const bounds = horizontal ? boundsX : boundsY;
    const scale = horizontal ? block.x_scale : block.y_scale;
    const count = horizontal ? Math.max(2, Math.min(8, Math.floor(width / 68))) : 5;
    const ticks = heatmap ? heatmapTicks(horizontal ? heatmap.x : heatmap.y, bounds, project, horizontal ? 62 : 24)
      : axisTicks(bounds, count, scale, block.categories);
    for (const tick of ticks) {
      const at = project(tick);
      const coordinates = horizontal ? { x1: at, x2: at, y1: top, y2: top + height }
        : { x1: left, x2: left + width, y1: at, y2: at };
      const caption = axisText(tick, scale, block.categories, bounds[1] - bounds[0], true, block.time_zone);
      const attrs = horizontal ? { x: at, y: top + height + 18, 'text-anchor': 'middle' }
        : { x: left - 7, y: at + 4, 'text-anchor': 'end' };
      plot.append(svg('line', { ...coordinates, class: tick === 0 ? 'widget-axis-line' : 'widget-grid-line' }),
        svg('text', attrs, caption.length > 14 ? caption.slice(0, 12) + '…' : caption));
    }
  }

  // Clip reference lines, data and markers at the plotting area.
  const curves = svg('g', { 'clip-path': `url(#${id})` });
  for (const threshold of rows(block.thresholds, 8)) {
    const horizontal = threshold.axis !== 'x';
    const at = (horizontal ? y : x)(evaluate(threshold.value, values));
    if (!Number.isFinite(at)) continue;
    curves.append(svg('line', { ...(horizontal ? { x1: left, x2: left + width, y1: at, y2: at }
      : { x1: at, x2: at, y1: top, y2: top + height }), class: `widget-plot-threshold ${tone(threshold)}` }));
    if (threshold.label) curves.append(svg('text', { x: horizontal ? left + 4 : at + 4,
      y: horizontal ? at - 5 : top + 13, class: 'widget-plot-annotation' }, threshold.label));
  }
  if (BAR_KINDS.includes(block.kind) || ['range', 'candlestick', 'heatmap'].includes(block.kind)) {
    shapes(curves, series, block.kind, x, y, box, heatmap);
  } else {
    for (const item of series) {
      const fillId = block.fill || block.kind === 'area' ? `${id}-fill-${item.index}` : null;
      if (fillId) {
        const fill = svg('linearGradient', { id: fillId, y2: '100%', x2: '0%', class: item.color });
        fill.append(svg('stop', { offset: 0, 'stop-opacity': 0.32, class: 'widget-gradient-stop' }),
          svg('stop', { offset: '100%', 'stop-opacity': 0.025, class: 'widget-gradient-stop' }));
        defs.append(fill);
      }
      curve(curves, item, block.kind, x, y, y(boundsY[0]), box, fillId);
    }
  }
  const markers = [];
  for (const [index, marker] of rows(block.markers, 8).entries()) {
    const px = x(evaluate(marker.x, values));
    const py = y(evaluate(marker.y, values));
    if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
    const mark = svg('circle', { cx: px, cy: py, r: 5, class: `widget-marker ${tone(marker)}` });
    if (marker.label) curves.append(svg('text', { x: px + 8, y: py - 7, class: 'widget-plot-annotation' }, marker.label));
    if (marker.x_control || marker.y_control) {
      mark.setAttribute('tabindex', '0');
      mark.setAttribute('aria-label', marker.label || [marker.x_control, marker.y_control].filter(Boolean).join(', '));
      mark.dataset.widgetFocus = `${id}-marker-${index}`;
      mark.classList.add('widget-draggable');
      markers.push({ mark, marker });
    }
    curves.append(mark);
  }
  plot.append(curves);
  return { plot, box, x, y, markers, clipped: curves };
}

// Describe a measured point with its source time and meaningful units.
function readPoint(point, item, block, bounds, options) {
  const x = point.label || axisText(point.x, block.x_scale, block.categories, bounds[1] - bounds[0], false, block.time_zone);
  const unit = block.y_unit || block.unit;
  let detail = quantity(point.value ?? point.y, unit);
  if (block.kind === 'candlestick') {
    detail = [['open', 'Open', point.open], ['high', 'High', point.high], ['low', 'Low', point.low],
      ['close', 'Close', point.y]].map(([key, fallback, value]) => `${label(options, key, fallback)} ${quantity(value, unit)}`).join(' · ');
  } else if (block.kind === 'heatmap') {
    detail = [quantity(point.y, block.y_unit), quantity(point.value, block.unit)].join(' · ');
  } else if (block.kind === 'range') {
    detail = `${number(point.low)}–${quantity(point.high, unit)}`;
  }
  return [item.label, [x, block.x_unit].filter(Boolean).join(' '), detail].filter(Boolean).join(' · ');
}

// Let pointer, touch and keyboard inspect real data and select a range without changing the model.
function bindInspection(graph, frame, series, block, bounds, view, redraw, zoomTo) {
  const { plot, box, x, y, markers, clipped } = graph;
  const measured = series.flatMap(item => item.data.filter(point => Number.isFinite(point.y)
    && point.x >= bounds[0] && point.x <= bounds[1]).map(point => ({ item, point })));
  if (!measured.length && !markers.length) return;
  const positions = [...new Set(measured.map(({ point }) => point.x))].sort((a, b) => a - b);
  const guide = svg('g', { class: 'widget-plot-guide', 'aria-hidden': 'true' });
  const brush = svg('rect', { y: box.top, height: box.height, class: 'widget-plot-brush' });
  clipped.append(brush, guide);
  const tooltip = html('output', 'widget-plot-tooltip');
  const readout = html('output', 'widget-range-summary');
  tooltip.hidden = true;
  tooltip.setAttribute('aria-live', 'polite');
  readout.hidden = true;
  frame.append(tooltip, readout);
  let index = 0;
  let drag;
  let pinned = false;

  // Keep selection snapped to actual samples for keyboard navigation and statistics.
  function nearest(raw, plotY) {
    return measured.reduce((best, entry) => {
      const dx = Math.abs(x(entry.point.x) - x(raw));
      const dy = Number.isFinite(plotY) ? Math.abs(y(entry.point.y) - plotY) : 0;
      const distance = dx * dx + dy * dy;
      return !best || distance < best.distance ? { ...entry, distance } : best;
    }, null);
  }

  // Show every series with a value at this sample without interpolating across missing data.
  function select(raw, plotY) {
    if (!block.cursor || !measured.length) return;
    const entry = nearest(raw, plotY);
    const focus = entry.point.x;
    index = positions.indexOf(focus);
    const entries = block.kind === 'heatmap' ? [entry] : measured.filter(({ point }) => point.x === focus);
    const at = x(focus);
    guide.replaceChildren(svg('line', { x1: at, x2: at, y1: box.top, y2: box.top + box.height,
      class: 'widget-plot-cursor' }));
    const actualY = y(entry.point.y);
    if (block.kind === 'heatmap') guide.append(svg('line', { x1: box.left, x2: box.left + box.width,
      y1: actualY, y2: actualY, class: 'widget-plot-cursor' }));
    for (const { item, point } of entries) guide.append(svg('circle', {
      cx: at, cy: y(point.y), r: 4, class: `widget-marker ${item.color}`
    }));
    tooltip.replaceChildren(...entries.map(({ item, point }) =>
      html('span', '', readPoint(point, item, block, bounds, view.options))));
    tooltip.hidden = false;
    tooltip.style.left = `${Math.max(14, Math.min(86, 100 * at / box.totalWidth))}%`;
    tooltip.style.top = `${Math.max(10, Math.min(60, 100 * actualY / box.totalHeight - 22))}%`;
  }

  // Keep range selection local to the chart and use selected values for the statistical readout.
  function range(selection) {
    if (!selection || !selection.every(Number.isFinite) || selection[0] === selection[1]) {
      brush.setAttribute('width', '0');
      readout.hidden = true;
      return;
    }
    const [start, end] = [...selection].sort((a, b) => a - b);
    brush.setAttribute('x', x(start));
    brush.setAttribute('width', Math.max(0, x(end) - x(start)));
    readout.replaceChildren();
    for (const item of series) {
      const selected = item.data.filter(point => Number.isFinite(point.y) && point.x >= start && point.x <= end);
      if (!selected.length) continue;
      const values = selected.map(point => point.value ?? point.y);
      const unit = block.y_unit || block.unit;
      const stats = [
        item.label, `${label(view.options, 'samples', 'Samples')} ${values.length}`,
        `${label(view.options, 'minimum', 'Minimum')} ${quantity(Math.min(...values), unit)}`,
        `${label(view.options, 'maximum', 'Maximum')} ${quantity(Math.max(...values), unit)}`,
        `${label(view.options, 'average', 'Average')} ${quantity(values.reduce((sum, value) => sum + value, 0) / values.length, unit)}`,
        `${label(view.options, 'change', 'Change')} ${quantity(values.at(-1) - values[0], unit)}`
      ];
      readout.append(html('span', '', stats.filter(Boolean).join(' · ')));
    }
    readout.hidden = !readout.childElementCount;
  }
  range(view.data.range);

  // Convert pointer coordinates using the actual resized SVG viewport.
  function position(event) {
    const rect = plot.getBoundingClientRect();
    const px = (event.clientX - rect.left) * box.totalWidth / rect.width;
    const py = (event.clientY - rect.top) * box.totalHeight / rect.height;
    const cx = Math.max(box.left, Math.min(box.left + box.width, px));
    const cy = Math.max(box.top, Math.min(box.top + box.height, py));
    return { px: cx, py: cy, raw: x.invert(cx), inside: px === cx && py === cy };
  }

  // Drag marker geometry locally and commit its linked controls on release.
  plot.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    const at = position(event);
    if (!at.inside) return;
    const marker = markers.find(entry => entry.mark === event.target);
    const pan = block.zoom && event.shiftKey && view.data.zoom;
    if (!marker && !pan && (!block.range_select || !measured.length)) return;
    event.preventDefault();
    drag = { start: at, marker, pan, moved: false };
    plot.setPointerCapture(event.pointerId);
  });
  plot.addEventListener('pointermove', event => {
    const at = position(event);
    if (drag) {
      drag.moved ||= Math.abs(drag.start.px - at.px) > 3 || Math.abs(drag.start.py - at.py) > 3;
      if (drag.marker) {
        if (drag.marker.marker.x_control) drag.marker.mark.setAttribute('cx', at.px);
        if (drag.marker.marker.y_control) drag.marker.mark.setAttribute('cy', at.py);
      } else if (drag.moved && !drag.pan) {
        range([drag.start.raw, at.raw]);
      }
    } else if (at.inside && !pinned) {
      select(at.raw, at.py);
    } else if (!pinned) {
      tooltip.hidden = true;
      guide.replaceChildren();
    }
  });
  plot.addEventListener('pointerup', event => {
    const at = position(event);
    const action = drag;
    drag = null;
    if (!action?.moved) {
      if (at.inside) {
        pinned = !pinned;
        select(at.raw, at.py);
      }
      return;
    }
    if (action.marker) {
      const { x_control: xControl, y_control: yControl } = action.marker.marker;
      view.setControls({ ...(xControl ? { [xControl]: at.raw } : {}), ...(yControl ? { [yControl]: y.invert(at.py) } : {}) });
      redraw();
    } else if (action.pan) {
      zoomTo(bounds.map(value => value + (action.start.raw - at.raw)));
    } else {
      view.data.range = [action.start.raw, at.raw];
      view.save();
      range(view.data.range);
    }
  });
  plot.addEventListener('pointercancel', () => {
    if (drag) redraw();
    drag = null;
  });
  plot.addEventListener('pointerleave', () => {
    if (!pinned && !drag && document.activeElement !== plot) {
      tooltip.hidden = true;
      guide.replaceChildren();
    }
  });

  // Keyboard inspection steps through samples; Shift extends the selected interval.
  if (measured.length && (block.cursor || block.range_select)) plot.setAttribute('tabindex', '0');
  plot.addEventListener('keydown', event => {
    const { key } = event;
    if (key === 'Escape') {
      pinned = false;
      tooltip.hidden = true;
      guide.replaceChildren();
      delete view.data.range;
      range(null);
      view.save();
      return;
    }
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(key)) return;
    const direction = key === 'ArrowLeft' || key === 'ArrowDown' ? -1 : 1;
    const marker = markers.find(entry => entry.mark === event.target)?.marker;
    if (marker) {
      const control = ['ArrowLeft', 'ArrowRight'].includes(key) ? marker.x_control
        : ['ArrowUp', 'ArrowDown'].includes(key) ? marker.y_control : null;
      if (control) {
        event.preventDefault();
        view.nudge(control, direction);
      }
      return;
    }
    if (!positions.length) return;
    event.preventDefault();
    const previous = positions[index];
    index = key === 'Home' ? 0 : key === 'End' ? positions.length - 1
      : Math.max(0, Math.min(positions.length - 1, index + direction));
    const current = positions[index];
    select(current);
    if (event.shiftKey && block.range_select) {
      view.data.range = [view.data.range?.[0] ?? previous, current];
      view.save();
      range(view.data.range);
    }
  });
}

// Match stable IDs before labels, and keep zero-based selectors compatible with saved widgets.
function periodIndex(periods, value) {
  if (typeof value === 'string') {
    const named = periods.findIndex(period => period.id === value);
    if (named >= 0) return named;
    const labeled = periods.findIndex(period => period.label === value);
    if (labeled >= 0) return labeled;
    value = /^[0-9]+$/.test(value.trim()) ? Number(value) : undefined;
  }
  return Number.isInteger(value) && value >= 0 && value < periods.length ? value : 0;
}

// Identify series driven by an existing multi-choice selector.
function usesChoiceControl(expression, controls) {
  if (!Array.isArray(expression)) return controls?.has(expression) ?? false;
  return expression[0] !== 'text' && expression.slice(1).some(value => usesChoiceControl(value, controls));
}

// Render category shares and gauges using theme-colored sectors or proportions.
function proportions(block, values, options) {
  const items = rows(block.items, 16).filter(item => visible(item, values));
  const amounts = items.map(item => Math.max(0, Number(itemValue(item, values)) || 0));
  const sum = amounts.reduce((total, amount) => total + amount, 0);
  const total = Math.max(Number(block.total) || 0, sum) || 1;
  const frame = html('div', `widget-proportions widget-proportions-${block.kind}`);
  const chart = svg('svg', { viewBox: '0 0 160 160', role: 'img', 'aria-label': block.title || 'Distribution' });
  const list = html('ul', 'widget-share-legend');
  chart.append(svg('circle', { cx: 80, cy: 80, r: block.kind === 'pie' ? 66 : 59,
    class: block.kind === 'pie' ? 'widget-share-background' : 'widget-share-track' }));
  let start = 0;
  items.forEach((item, index) => {
    const color = tone(item, index, values);
    const value = amounts[index];
    if (value > 0) {
      const portion = 100 * value / total;
      const radius = block.kind === 'pie' ? 33 : 59;
      const sector = svg('circle', { cx: 80, cy: 80, r: radius, pathLength: 100, transform: 'rotate(-90 80 80)',
        class: `widget-share ${color}`, 'stroke-width': block.kind === 'pie' ? 66 : 16,
        'stroke-dasharray': `${portion} 100`, 'stroke-dashoffset': -start });
      sector.append(svg('title', {}, `${item.label} · ${number(portion)}%`));
      chart.append(sector);
      start += portion;
    }
    const itemText = displayValue(item, itemValue(item, values), values, block.unit);
    list.append(html('li', `widget-legend-label ${color}`, `${item.label} · ${itemText}`));
  });
  if (block.kind !== 'pie') chart.append(svg('text', { x: 80, y: 85, 'text-anchor': 'middle', class: 'widget-share-value' },
    block.kind === 'gauge' ? `${number(100 * sum / total)}%` : quantity(sum, block.unit)));
  frame.append(chart);
  if (block.legend !== false && items.length) frame.append(list);
  if (!items.length) frame.append(html('span', 'widget-note', label(options, 'noData', 'No data')));
  return frame;
}

// Render categorical series on a shared polar scale.
function radar(block, series, bounds, options) {
  const categories = block.categories ?? [];
  const chart = svg('svg', { viewBox: '0 0 320 260', role: 'img', 'aria-label': block.title || 'Radar chart' });
  const center = [160, 130];
  const coordinate = (index, ratio) => {
    const angle = 2 * Math.PI * index / categories.length - Math.PI / 2;
    return [center[0] + 84 * ratio * Math.cos(angle), center[1] + 84 * ratio * Math.sin(angle)];
  };
  for (const ratio of [0.25, 0.5, 0.75, 1]) chart.append(svg('polygon', {
    points: categories.map((_label, index) => coordinate(index, ratio).join(',')).join(' '),
    class: 'widget-plot-frame',
  }));
  categories.forEach((caption, index) => {
    const [x, y] = coordinate(index, 1);
    const [lx, ly] = coordinate(index, 1.26);
    chart.append(svg('line', { x1: center[0], y1: center[1], x2: x, y2: y, class: 'widget-grid-line' }));
    chart.append(svg('text', { x: lx, y: ly + 4, 'text-anchor': 'middle' },
      caption.length > 18 ? caption.slice(0, 16) + '…' : caption));
  });
  for (const item of series) {
    const points = item.data.filter(point => Number.isFinite(point.y)).map(point => ({
      point, coords: coordinate(point.x, Math.max(0, Math.min(1, (point.y - bounds[0]) / (bounds[1] - bounds[0])))),
    }));
    chart.append(svg('polygon', { points: points.map(point => point.coords.join(',')).join(' '),
      class: `widget-radar-series ${item.color}` }));
    for (const { point, coords: [cx, cy] } of points) {
      const dot = svg('circle', { cx, cy, r: 4, tabindex: 0, class: `widget-marker ${item.color}` });
      const caption = readPoint(point, item, block, bounds, options);
      dot.setAttribute('aria-label', caption);
      dot.append(svg('title', {}, caption));
      chart.append(dot);
    }
  }
  return chart;
}

// Bind data selection, a series legend and the controls appropriate for the chart.
export function renderPlot(raw, values, id, availableWidth, view) {
  const block = { kind: raw.fill ? 'area' : 'line', x_scale: 'linear', y_scale: 'linear', cursor: true, ...raw };
  if (RADIAL_KINDS.includes(block.kind) && block.kind !== 'radar') return proportions(block, values, view.options);
  const out = html('div', `widget-plot widget-plot-${block.kind}`);
  const header = html('div', 'widget-plot-header');
  const options = view.options;
  const periods = rows(block.periods, 12);
  const body = html('div', 'widget-plot-body');
  const legend = html('div', 'widget-plot-legend');
  const details = html('div', 'widget-plot-details');
  const toolbar = html('div', 'widget-plot-toolbar');
  let period = periodIndex(periods, block.period_control ? values[block.period_control] : view.data.period);
  let dataset = periods[period] ?? block;
  let rangeX = dataset.x;
  let available = rangeX;
  let allSeries = [];
  let heatmap;
  const inactive = new Set(Array.isArray(view.data.hidden) ? view.data.hidden : []);

  // Use the dataset's saved legend identity across redraws.
  const seriesKey = item => item.label || String(item.index);

  // Keep the color key passive when a separate control already toggles the series.
  const toggleable = item => block.legend === true || !usesChoiceControl(item.when, view.choiceControls);

  // Honor the saved legend state only for series managed by the legend.
  const active = item => !toggleable(item) || !inactive.has(seriesKey(item));

  // Clamp the visible window to the selected dataset and keep it through local redraws.
  function zoomTo(interval) {
    const [lo, hi] = available;
    const span = Math.min(hi - lo, interval[1] - interval[0]);
    if (span <= (hi - lo) / 100) return;
    const start = Math.max(lo, Math.min(hi - span, interval[0]));
    if (span >= (hi - lo) * 0.99999) delete view.data.zoom;
    else view.data.zoom = [start, start + span];
    view.save();
    draw();
  }

  // Keep the focus in place when a legend button toggles its series.
  function createLegend() {
    legend.replaceChildren();
    if (block.legend === false || (block.legend !== true && allSeries.length <= 1)) return;
    for (const item of allSeries) {
      const caption = item.label || `${label(options, 'series', 'Series')} ${item.index + 1}`;
      const toneClass = `widget-legend-label ${item.color}`;
      if (!toggleable(item)) {
        legend.append(html('span', toneClass, caption));
        continue;
      }
      const key = seriesKey(item);
      const toggle = button(caption, () => {
        if (inactive.has(key)) inactive.delete(key);
        else if (allSeries.filter(active).length > 1) {
          inactive.add(key);
        }
        view.data.hidden = [...inactive];
        view.save();
        toggle.setAttribute('aria-pressed', String(!inactive.has(key)));
        draw();
      }, `widget-button ${toneClass}`);
      toggle.dataset.widgetFocus = `${id}-series-${item.index}`;
      toggle.setAttribute('aria-pressed', String(!inactive.has(key)));
      legend.append(toggle);
    }
  }

  // Render the visible window with axes chosen from the data and the stable reference scale.
  function draw() {
    const series = allSeries.filter(active);
    const shown = series.length ? series : allSeries;
    rangeX = block.zoom && view.data.zoom ? view.data.zoom : available;
    const kind = block.kind;
    const empty = !shown.some(item => item.data.some(point => Number.isFinite(point.y)))
      && !block.markers?.length && !block.thresholds?.length;
    toolbar.hidden = empty;
    if (empty) {
      body.replaceChildren(html('p', 'widget-note', label(options, 'plotEmpty', 'No data to plot')));
      return;
    }
    let boundsY = domain(block, dataset, allSeries, values, view.defaults);
    if (heatmap && !block.y) boundsY = heatmapDomain(boundsY, heatmap.y, block.y_scale, HEATMAP_ROW_FILL);
    if (kind === 'radar') {
      body.replaceChildren(radar(block, shown, [Math.min(0, boundsY[0]), boundsY[1]], options));
      return;
    }
    const graph = cartesian(block, shown, id, availableWidth, rangeX, boundsY, values, heatmap);
    const frame = html('div', 'widget-plot-stage');
    graph.plot.dataset.widgetFocus = id;
    frame.append(graph.plot);
    if (block.cursor || block.range_select || block.zoom || graph.markers.length) {
      bindInspection(graph, frame, shown, block, rangeX, view, draw, zoomTo);
    }
    body.replaceChildren(frame);
    for (const control of toolbar.querySelectorAll('[data-zoom-active]')) control.hidden = !view.data.zoom;
    const zoomOut = toolbar.querySelector('[data-zoom-out]');
    if (zoomOut) zoomOut.hidden = !view.data.zoom;
  }

  // Show the selected dataset, its metrics and its table as one local state change.
  function loadPeriod(index) {
    period = index;
    dataset = periods[index] ?? block;
    allSeries = sample(dataset, block, values).filter(item => visible(item, values));
    const scaleDatasets = block.scale === 'shared' && periods.length ? periods : [dataset];
    heatmap = block.kind === 'heatmap' ? heatmapPositions(scaleDatasets) : null;
    available = horizontalDomain(block, scaleDatasets, heatmap);
    if (view.data.dataset !== period || block.period_control && view.data.boundPeriod !== period) {
      delete view.data.zoom;
      delete view.data.range;
      view.data.dataset = period;
      if (block.period_control) view.data.boundPeriod = period;
    }
    createLegend();
    details.replaceChildren();
    if (dataset.stats?.length) details.append(view.renderMetrics({ items: dataset.stats, unit: block.y_unit }, values));
    if (dataset.table) details.append(view.renderTable(dataset.table, values, `${id}-period-${period}`));
    draw();
  }

  if (periods.length > 1 && !block.period_control) {
    const switches = switchGroup(periods.map(item => item.label), period, index => {
      view.data.period = index;
      loadPeriod(index);
      view.save();
    });
    header.append(switches);
  }
  const axes = [[block.x_label, block.x_unit], [block.y_label, block.y_unit]].map(([name, unit]) =>
    name && unit ? `${name} (${unit})` : name || unit).filter(Boolean);
  const zone = block.time_zone || 'UTC';
  if (block.x_scale === 'time' && zone !== 'local' && !axes.some(caption => caption.includes(zone))) axes.push(zone);
  if (axes.length) header.append(html('div', 'widget-axis-caption', axes.join(' · ')));
  if (block.zoom && block.kind !== 'radar') {
    for (const [glyph, factor, caption] of [['−', 1.5, 'Zoom out'], ['+', 2 / 3, 'Zoom in']]) {
      const zoom = button(glyph, () => {
        const middle = (rangeX[0] + rangeX[1]) / 2;
        const half = (rangeX[1] - rangeX[0]) * factor / 2;
        zoomTo([middle - half, middle + half]);
      });
      zoom.setAttribute('aria-label', label(options, factor > 1 ? 'zoomOut' : 'zoomIn', caption));
      zoom.title = zoom.getAttribute('aria-label');
      if (factor > 1) zoom.dataset.zoomOut = '';
      toolbar.append(zoom);
    }
    for (const [direction, glyph, key, caption] of [[-1, '‹', 'panLeft', 'Pan left'], [1, '›', 'panRight', 'Pan right']]) {
      const pan = button(glyph, () => {
        const offset = (rangeX[1] - rangeX[0]) * direction * 0.5;
        zoomTo(rangeX.map(value => value + offset));
      });
      pan.setAttribute('aria-label', label(options, key, caption));
      pan.title = pan.getAttribute('aria-label');
      pan.dataset.zoomActive = '';
      toolbar.append(pan);
    }
    const reset = button(label(options, 'resetZoom', 'Reset zoom'), () => zoomTo(available));
    reset.dataset.zoomActive = '';
    toolbar.append(reset);
    header.append(toolbar);
  }
  if (header.childElementCount) out.append(header);
  out.append(body, legend, details);
  loadPeriod(period);
  return out;
}
