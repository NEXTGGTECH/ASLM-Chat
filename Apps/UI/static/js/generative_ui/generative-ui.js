// Copyright NEXTGGTECH. Elastic License 2.0.

import { mountCustomWidget } from './custom-widget.js';
import { renderPlot } from './widget-charts.js';
import {
  renderActions, renderBars, renderCalendar, renderCards, renderCarousel, renderCells, renderChecklist,
  renderComparison, renderConverter, renderDetails, renderDiff, renderEditor, renderEvents, renderFlashcards,
  renderImageComparison, renderMetrics, renderQuiz, renderScoreboard, renderSequence, renderTable, renderTabs
} from './widget-components.js';
import { mountControls, sameValue } from './widget-controls.js';
import { renderFlow, renderTimeline } from './widget-diagrams.js';
import {
  button, display, evaluate, externalLink, formatText, html, label, number, rows, tone, visible, webUrl
} from './widget-primitives.js';

const TOOL_ALIAS = /^(?:render_(?:custom_)?widget|edit_widget|widget_help|validate_widget)(?:__\d+)?$/;
const WIDGET_ID = /^[a-f0-9]{32}$/;
const mountedWidgets = new WeakMap();
const RESPONSIVE_BLOCKS = new Set(['plot', 'flow', 'timeline', 'tabs', 'details', 'template', 'comparison', 'scoreboard']);
const RENDERERS = {
  actions: renderActions, bars: renderBars, calendar: renderCalendar, carousel: renderCarousel,
  checklist: renderChecklist, comparison: renderComparison, converter: renderConverter, details: renderDetails,
  diff: renderDiff, editor: renderEditor, events: renderEvents, flashcards: renderFlashcards, flow: renderFlow,
  grid: renderCards, image_comparison: renderImageComparison, matrix: renderCells, media: renderCards,
  metrics: renderMetrics, quiz: renderQuiz, scoreboard: renderScoreboard, segments: renderCells,
  sequence: renderSequence, stacked: renderBars, table: renderTable, tabs: renderTabs, timeline: renderTimeline,
  plot: (block, values, width, view) => renderPlot(block, values, view.id, width, view),
  template: (block, _values, _width, view) => view.renderBlocks(block.blocks, 'template'),
  text: (block, values) => block.expression === undefined
    ? formatText(html('div', 'widget-prose'), block.text)
    : html('p', 'widget-prose', display(evaluate(block.expression, values))),
};

// Match presentation and validation tools in both the live stream and saved transcript.
export function isWidgetTool(segment) {
  return segment?.type === 'tool' && (segment.serverId
    ? segment.serverId === 'aslm:generative_ui'
    : TOOL_ALIAS.test(segment.alias));
}

// Read the validated widget from a completed tool call or retained snapshot.
export function widgetFromSegment(segment) {
  const widget = segment?.structuredContent?.widget;
  return (isWidgetTool(segment) || /^widget_snapshot_[a-f0-9]{32}$/.test(segment?.alias))
    && segment.toolUi?.kind === 'generative_widget' && segment.toolUi.status === 'done'
    && widget?.version === 1 && WIDGET_ID.test(widget.id) && typeof widget.title === 'string'
    && typeof widget.summary === 'string'
    && (Array.isArray(widget.blocks) || typeof widget.custom?.html === 'string') ? widget : null;
}

// Render the newest revision at the widget's first appearance in the answer.
export function collectWidgets(segments) {
  const widgets = new Map();
  const timeline = segments.flatMap(segment => {
    const widget = widgetFromSegment(segment);
    if (!widget) return isWidgetTool(segment) ? [] : [segment];
    const previous = widgets.get(widget.id);
    if (!previous || (widget.revision || 1) >= (previous.revision || 1)) widgets.set(widget.id, widget);
    return previous ? [] : [{ type: 'widget', id: widget.id }];
  });
  return { widgets, timeline };
}

// Find image searches already embedded in accepted widgets, including nested sections.
export function widgetImageQueries(widgets) {
  const queries = new Set();

  // Read persisted image references, including those declared outside custom HTML.
  function visit(value) {
    if (!value || typeof value !== 'object') return;
    if (typeof value.search_query === 'string' && value.search_query) {
      queries.add(value.search_query.trim().replace(/\s+/gu, ' ').toLowerCase());
    }
    Object.values(value).forEach(visit);
  }
  for (const widget of widgets.values()) visit(widget.blocks || widget.custom?.images);
  return queries;
}

// Preserve local edits and control state when the same message is opened again.
function loadState(key) {
  try {
    const stored = JSON.parse(sessionStorage.getItem(key)) || {};
    return { overrides: stored.overrides ?? stored, views: stored.views ?? {} };
  } catch (_error) {
    // The widget still works when storage is disabled or cleared.
    return { overrides: {}, views: {} };
  }
}

// Attach a source link and its date to the component that uses the data.
function renderSource(source) {
  const footer = html('div', 'widget-source');
  const href = webUrl(source.url);
  footer.append(href ? externalLink(href, source.label, 'widget-link') : html('span', '', source.label));
  if (source.as_of) footer.append(html('span', '', source.as_of));
  return footer;
}

// Keep static content next to the surrounding prose, with a surface for compound inputs.
function widgetStyle(widget) {
  if (['inline', 'surface', 'panel'].includes(widget.style)) return widget.style;
  return widget.controls?.length > 1 || widget.blocks?.some(block => ['calculator', 'converter', 'quiz'].includes(block.type))
    ? 'surface' : 'inline';
}

// Find a scoreboard at the start of a block, including older template snapshots.
function leadingScoreboard(block) {
  if (!block || block.when !== undefined) return null;
  if (block.type === 'scoreboard') return block;
  return block.type === 'template' ? leadingScoreboard(block.blocks?.[0]) : null;
}

// Suppress headings that repeat the complete matchup and score already shown below them.
function repeatsScoreTitle(title, scoreboard) {
  if (!title || scoreboard?.teams?.length !== 2) return false;
  const [home, away] = scoreboard.teams;

  // Match punctuation variants without removing any words from the heading.
  function normalize(value) {
    return value.trim().replace(/\s*[-–—:]\s*/gu, '-').replace(/\s+/gu, ' ').toLocaleLowerCase();
  }
  return [String, number].some(format => normalize(title)
    === normalize(`${home.name} ${format(home.score)}-${format(away.score)} ${away.name}`));
}

// Keep the total below sortable rows in saved scoreboards that used a separate table.
function withScoreFooter(block, previous, options) {
  if (block.type !== 'table' || block.columns?.length !== 3 || block.rows?.length < 2) return block;
  const teams = leadingScoreboard(previous)?.teams;
  if (teams?.length !== 2
      || !teams.every((team, index) => team.name === block.columns[index + 1])) return block;
  const footer = block.rows.at(-1);
  const names = ['total', label(options, 'matchTotal', 'Total').toLocaleLowerCase()];
  if (!names.includes(String(footer[0]).trim().toLocaleLowerCase())
      || !teams.every((team, index) => String(footer[index + 1]) === String(team.score))) return block;
  return { ...block, rows: block.rows.slice(0, -1), footer };
}

// Mount one revision and retain the frame when a custom edit changes only its metadata.
export function mountWidget(host, widget, messageKey, options) {
  const revision = widget.revision || 1;
  const existing = mountedWidgets.get(host);
  if (existing?.revision === revision) return;
  if (widget.custom && existing?.custom && JSON.stringify(existing.custom) === JSON.stringify(widget.custom)) {
    existing.controller.update(widget);
    existing.revision = revision;
    return;
  }
  existing?.controller?.dispose();
  host.replaceChildren();
  const controller = widget.custom ? mountCustomWidget(host, widget, options)
    : mountStructuredWidget(host, widget, messageKey, options);
  mountedWidgets.set(host, { revision, custom: widget.custom, controller });
}

// Render one structured widget with local state shared by its inputs and component views.
function mountStructuredWidget(host, widget, messageKey, options) {
  const key = `aslm.widget.${messageKey}.${widget.id}`;
  const saved = loadState(key);
  const views = Object.assign(Object.create(null), saved.views);
  const choiceControls = new Set(rows(widget.controls, 12)
    .filter(control => control.type === 'multiselect' || control.type === 'checklist').map(control => control.id));
  const article = html('section', 'chat-widget');
  article.dataset.style = widgetStyle(widget);
  article.setAttribute('aria-label', widget.title || widget.summary);
  const widgetTitle = repeatsScoreTitle(widget.title, leadingScoreboard(widget.blocks[0])) ? '' : widget.title;
  if (widgetTitle) article.append(html('h3', 'widget-title', widgetTitle));
  let scope = Object.create(null);
  let frame = null;
  let resizeFrame = null;
  let previousWidth = 0;
  let reset;
  let controls;

  // Persist reader choices without writing them into the assistant message or sending them to the model.
  function save() {
    try {
      sessionStorage.setItem(key, JSON.stringify({ overrides: controls.overrides, views }));
    } catch (_error) {
      // The DOM retains its current input values when session storage is full or disabled.
    }
  }

  // Resolve named calculations in dependency order and preserve initial values for chart comparisons.
  function calculate(input) {
    const values = Object.assign(Object.create(null), input);
    for (const { id, expression } of rows(widget.computed, 12)) values[id] = evaluate(expression, values);
    return values;
  }

  // Update only the components that refer to inputs that changed.
  function inputChanged() {
    save();
    if (frame !== null) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      if (!article.isConnected) return;
      const before = scope;
      scope = calculate(controls.values);
      controls.update(scope);
      for (const entry of entries) {
        const used = entry.block.bindings;
        const legacy = !used && (entry.block.type === 'plot'
          || rows(entry.block.items, 16).some(item => 'expression' in item));
        if (legacy || used?.some(id => !sameValue(before[id], scope[id]))) draw(entry);
      }
      if (reset) reset.hidden = !Object.keys(controls.overrides).length;
    });
  }
  controls = mountControls(widget.controls, saved.overrides, widget.id, options, inputChanged);
  const initial = calculate(controls.defaults);
  scope = calculate(controls.values);

  // Give each nested component one state key and the same reactive input scope.
  function viewAt(path, width, heading = '') {
    const id = `widget-${widget.id}-${path}`;
    const data = views[path] ?? (views[path] = {});
    const child = name => viewAt(`${path}-${name}`, width);
    return {
      data, id, options, save, child, heading, widgetTitle, choiceControls, defaults: initial,
      setControls: controls.set,
      nudge(name, direction) {
        const field = widget.controls?.find(control => control.id === name);
        if (field && Number.isFinite(scope[name])) controls.set({ [name]: scope[name] + field.step * direction });
      },
      renderMetrics,
      renderTable: (block, values, name) => renderTable(block, values, width, child(name)),
      renderBlocks(blocks, name) {
        const stack = html('div', 'widget-nested-blocks');
        rows(blocks, 8).forEach((block, index, entries) => {
          const entry = makeEntry(withScoreFooter(block, entries[index - 1], options),
            `${path}-${name}-${block.id || index}`);
          draw(entry, width);
          stack.append(entry.section);
        });
        return stack;
      },
    };
  }

  // Keep the outer block's identity stable across width and data changes.
  function makeEntry(block, path, first = false) {
    const section = html('div', `widget-block widget-block-${block.type}`);
    const content = html('div', 'widget-block-content');
    if (block.style && block.style !== 'auto') section.dataset.style = block.style;
    const title = repeatsScoreTitle(block.title, leadingScoreboard(block)) ? '' : block.title;
    if (title && !(first && title === widgetTitle)) section.append(html('h4', 'widget-block-title', title));
    section.append(content);
    if (block.note) section.append(formatText(html('p', 'widget-note'), block.note, { inline: true }));
    if (block.source) section.append(renderSource(block.source));
    return { block, path, section, content, heading: title || (first ? widgetTitle : '') };
  }

  // Preserve focus on a surviving chart, marker or sorted column when its view is rebuilt.
  function draw(entry, inheritedWidth = 0) {
    const { block, path, section, content } = entry;
    section.hidden = !visible(block, scope);
    if (section.hidden || !Object.hasOwn(RENDERERS, block.type)) return;
    const active = content.contains(document.activeElement) ? document.activeElement.dataset.widgetFocus : '';
    if (entry.accent) section.classList.remove(entry.accent);
    if (block.tone || block.tone_when) {
      entry.accent = tone(block, 0, scope);
      section.classList.add(entry.accent);
    }
    const width = content.clientWidth || inheritedWidth || article.clientWidth || host.clientWidth;
    const view = viewAt(path, width, entry.heading);
    content.replaceChildren(RENDERERS[block.type](block, scope, width, view));
    if (active) content.querySelector(`[data-widget-focus="${CSS.escape(active)}"]`)?.focus({ preventScroll: true });
  }

  // When the model leaves placement at auto, put plot controls next to the first plot.
  const entries = rows(widget.blocks, 12).map((block, index, blocks) =>
    makeEntry(withScoreFooter(block, blocks[index - 1], options), String(block.id || index), index === 0));
  const firstPlot = entries.findIndex(entry => entry.block.type === 'plot');
  const placement = widget.controls_position || 'auto';
  const hasControls = controls.form.childElementCount > 0;
  if (hasControls && (placement === 'top' || placement === 'auto' && firstPlot < 0)) article.append(controls.form);
  entries.forEach((entry, index) => {
    article.append(entry.section);
    if (hasControls && placement === 'auto' && index === firstPlot) article.append(controls.form);
  });
  if (hasControls && placement === 'bottom') article.append(controls.form);
  if (widget.reset === true || widget.reset !== false && Object.keys(controls.defaults).length >= 3) {
    reset = button(options.resetLabel || label(options, 'reset', 'Reset parameters'), () => controls.set(controls.defaults));
    reset.classList.add('widget-parameter-reset');
    reset.hidden = !Object.keys(controls.overrides).length;
    article.append(reset);
  }
  controls.update(scope);
  host.append(article);
  entries.forEach(entry => draw(entry));

  // Measure only width changes, which affect the chart scale and diagram layout.
  const responsive = entries.filter(entry => RESPONSIVE_BLOCKS.has(entry.block.type));
  const observer = responsive.length ? new ResizeObserver(() => {
    if (!article.isConnected) {
      observer.disconnect();
      return;
    }
    if (article.clientWidth === previousWidth || resizeFrame !== null) return;
    resizeFrame = requestAnimationFrame(() => {
      resizeFrame = null;
      if (!article.isConnected || article.clientWidth === previousWidth) return;
      previousWidth = article.clientWidth;
      responsive.forEach(entry => draw(entry));
    });
  }) : null;
  previousWidth = article.clientWidth;
  observer?.observe(article);
  return {
    // Stop resize and pending input callbacks when the accepted definition changes.
    dispose() {
      observer?.disconnect();
      if (frame !== null) cancelAnimationFrame(frame);
      if (resizeFrame !== null) cancelAnimationFrame(resizeFrame);
    },
  };
}
