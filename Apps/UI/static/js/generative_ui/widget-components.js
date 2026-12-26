// Copyright NEXTGGTECH. Elastic License 2.0.

import {
  button, display, displayValue, evaluate, externalLink, formatText, html, itemValue, label, number, picture, quantity,
  rows, switchGroup, tone, visible, webUrl
} from './widget-primitives.js';

// Draw a compact grid of label and value pairs.
export function renderMetrics(block, values) {
  const list = html('dl', 'widget-metrics');
  if (block.layout === 'stretch') list.dataset.layout = 'stretch';
  for (const [index, item] of rows(block.items, 16).entries()) {
    if (!visible(item, values)) continue;
    const cell = html('div', `widget-metric ${tone(item, index, values)}`);
    if (item.tone || item.tone_when) cell.classList.add('widget-accented');
    cell.append(html('dt', '', item.label), html('dd', '', displayValue(item, itemValue(item, values), values, block.unit)));
    list.append(cell);
  }
  return list;
}

// Draw comparison bars or an allocation with explicit values beside the graphic.
export function renderBars(block, values) {
  const items = rows(block.items, 16).filter(item => visible(item, values));
  const quantities = items.map(item => itemValue(item, values));
  const sizes = quantities.map(value => Number.isFinite(value) ? Math.abs(value) : 0);
  const stacked = block.type === 'stacked';
  const measured = stacked ? sizes.reduce((sum, size) => sum + size, 0) : Math.max(0, ...sizes);
  const total = Math.max(measured, Number.isFinite(block.total) ? block.total : 0) || 1;
  const chart = html('div', 'widget-bars');
  const stack = html('div', 'widget-bar-track');
  stack.setAttribute('aria-hidden', 'true');
  if (stacked) chart.append(stack);
  items.forEach((item, index) => {
    const color = tone(item, index, values);
    const row = html('div', 'widget-bar-row');
    const caption = html('div', 'widget-value-row');
    const name = html('span', stacked ? `widget-legend-label ${color}` : '', item.label);
    caption.append(name, html('strong', '', displayValue(item, quantities[index], values, block.unit)));
    row.append(caption);
    const track = stacked ? stack : stack.cloneNode(false);
    const fill = html('span', `widget-bar-fill ${color}`);
    fill.style.width = `${100 * sizes[index] / total}%`;
    track.append(fill);
    if (!stacked) row.append(track);
    chart.append(row);
  });
  return chart;
}

// Match text filters against the visible caption or cell text.
function matches(query, fields) {
  if (typeof query !== 'string' || !query.trim()) return true;
  return fields.some(field => String(field ?? '').toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()));
}

// Sort a filtered list only when the reader has selected one of its visible fields.
function orderItems(items, order, fields) {
  if (!fields.includes(order)) return items;
  const locale = document.documentElement.lang || undefined;
  return items.sort((first, second) =>
    String(first[order] ?? '').localeCompare(String(second[order] ?? ''), locale, { numeric: true }));
}

// Resolve a card value before formatting it for display or comparing numeric pairs.
function cardValue(card, values) {
  return card.value_expression === undefined ? card.value : evaluate(card.value_expression, values);
}

// Keep calculated descriptions plain while allowing Markdown in model-authored prose.
function cardText(card, values) {
  return card.text_expression === undefined ? card.text : display(evaluate(card.text_expression, values));
}

// Render a photo at the edge of its own grid and keep the text readable on its own.
function cardTile(card, layout, values, heading) {
  const href = webUrl(card.href || card.image?.page_url);
  const item = href ? externalLink(href, undefined, 'widget-card') : html('article', 'widget-card');
  const value = cardValue(card, values);
  const hasValue = value !== '' && value !== undefined;
  const text = cardText(card, values);
  const title = card.title === heading && (card.image || hasValue || text) ? '' : card.title;
  if (card.tone || card.tone_when) item.classList.add('widget-accented', tone(card, 0, values));
  if (card.image) {
    item.classList.add('widget-photo-card');
    const photo = picture(card.image, () => {
      if (!title && card.image.alt) item.append(html('p', 'widget-note', card.image.alt));
    });
    if (photo) item.append(photo);
  }
  const content = html('div', 'widget-card-content');
  if (title || card.icon) {
    const caption = html('h5', 'widget-card-title', title);
    if (card.icon) caption.prepend(html('span', 'widget-card-icon', card.icon));
    content.append(caption);
  }
  if (hasValue) {
    const amount = html('strong', 'widget-card-value');
    amount.append(html('bdi', '', display(value)));
    content.append(amount);
  }
  if (text) {
    const description = html('div', 'widget-card-text', text);
    if (card.text_expression === undefined) formatText(description, text, { links: !href });
    content.append(description);
  }
  if (content.childElementCount) item.append(content);
  if (layout === 'media') item.classList.add('widget-media-card');
  return item;
}

const CARD_FIELDS = ['title', 'value', 'text', 'icon'];

// Search visible card text, including computed values, without changing its visual order.
function cardMatches(card, block, values) {
  return !block.filter_by || matches(values[block.filter_by], [card.title, cardValue(card, values), card.icon,
    cardText(card, values)]);
}

// Apply layout and filtering to a reusable series of cards.
function cardList(cards, block, values, layout = block.type, heading) {
  const list = html('div', layout === 'media' ? 'widget-media' : 'widget-grid');
  const shown = orderItems(rows(cards, 12).filter(card => visible(card, values) && cardMatches(card, block, values)),
    values[block.order_by], CARD_FIELDS);
  if (layout === 'media') {
    if (block.side === 'right') list.dataset.side = 'right';
    if (block.size) list.dataset.size = block.size;
  } else {
    // Fit as many cards as their content allows, up to the requested column limit.
    const columns = Math.max(1, Math.min(block.grid_columns || 4, shown.length));
    const mode = block.type === 'grid' ? block.layout || 'auto' : 'auto';
    list.dataset.layout = mode;
    list.style.setProperty('--widget-columns', columns);
    const longText = shown.some(card => card.text?.length > 96 || card.title?.length > 36);
    if (longText && mode !== 'compact') list.style.setProperty('--widget-card-min', '198px');

    // Give neighboring photos the same frame and honor a shared explicit aspect ratio.
    const photos = shown.filter(card => card.image);
    if (photos.length > 1 && block.image_layout !== 'original') {
      const ratio = photos[0].image.ratio;
      list.dataset.photoRatio = ['wide', 'square', 'portrait'].includes(ratio)
        && photos.every(card => card.image.ratio === ratio) ? ratio : 'wide';
    }
    if (!photos.length && shown.length === 1) list.classList.add('widget-grid-single');
  }
  const repeatedHeading = shown.length === 1 ? heading : undefined;
  for (const card of shown) list.append(cardTile(card, layout, values, repeatedHeading));
  return list;
}

// Render an illustrated listing or an inline card grid.
export function renderCards(block, values, _width, view) {
  const result = cardList(block.cards, block, values, block.type, view.heading);
  if (!result.childElementCount && block.filter_by) result.append(html('p', 'widget-note',
    label(view.options, 'noMatches', 'No matches')));
  return result;
}

// Read comparable quantities with a plain numeric value and an optional shared unit.
function cardQuantity(card, values) {
  const value = cardValue(card, values);
  if (Number.isFinite(value)) return [value, ''];
  const match = typeof value === 'string' && value.trim().match(/^([+-]?\d+(?:\.\d+)?)\s*([^\d]*)$/u);
  return match && Number.isFinite(Number(match[1])) ? [Number(match[1]), match[2]] : null;
}

// Build both tiles before decorating a changed result or its numeric difference.
function pairedTiles(pair, block, values) {
  const before = pair.before ? cardTile(pair.before, 'grid', values) : html('span');
  const after = pair.after ? cardTile(pair.after, 'grid', values) : html('span');
  if (pair.before && pair.after) {
    const changed = cardValue(pair.before, values) !== cardValue(pair.after, values)
      || pair.before.title !== pair.after.title || cardText(pair.before, values) !== cardText(pair.after, values);
    if (changed && block.highlight_changes) after.classList.add('widget-pair-changed');
    if (block.show_delta) {
      const left = cardQuantity(pair.before, values);
      const right = cardQuantity(pair.after, values);
      if (left && right && left[1] === right[1] && left[0] !== right[0]) {
        const delta = right[0] - left[0];
        const change = html('span', 'widget-card-delta');
        change.append(html('bdi', '', `${delta > 0 ? '+' : ''}${quantity(delta, right[1])}`));
        after.querySelector('.widget-card-content').append(change);
      }
    }
  }
  return [before, after];
}

// Hide a connector when a visibility rule leaves only one state of its pair.
function pairConnector(pair) {
  const connector = html('span', pair.before && pair.after ? 'widget-pair-connector' : '');
  connector.setAttribute('aria-hidden', 'true');
  return connector;
}

// Use a common grid for the two states and move intact pairs to new rows at narrow widths.
function renderPaired(block, values, width) {
  const section = html('div', 'widget-comparison widget-comparison-paired');
  const before = rows(block.cards, 12);
  const after = rows(block.after, 12);
  const pairs = [];
  for (let index = 0; index < Math.max(before.length, after.length); index += 1) {
    const left = before[index] && visible(before[index], values) ? before[index] : null;
    const right = after[index] && visible(after[index], values) ? after[index] : null;
    if ((left && cardMatches(left, block, values)) || (right && cardMatches(right, block, values))) {
      pairs.push({ ...(left || right), before: left, after: right });
    }
  }
  orderItems(pairs, values[block.order_by], CARD_FIELDS);
  if (!pairs.length) return section;

  // Show side-by-side states only where there is room for both captions.
  const horizontal = block.direction === 'horizontal' && width >= 340;
  const caption = block.transition ? html('div', 'widget-transition', block.transition) : null;
  const labels = block.labels || [];
  if (horizontal) {
    section.classList.add('widget-comparison-horizontal');
    if (caption) section.append(caption);
    if (labels.some(Boolean)) {
      const headings = html('div', 'widget-pair-cells');
      headings.append(html('strong', 'widget-card-title', labels[0]), html('span'),
        html('strong', 'widget-card-title', labels[1]));
      section.append(headings);
    }
    for (const pair of pairs) {
      const [left, right] = pairedTiles(pair, block, values);
      const row = html('div', 'widget-pair-cells');
      row.append(left, pairConnector(pair), right);
      section.append(row);
    }
    return section;
  }

  // Keep the caption and connectors centered over the same columns as the tiles.
  const columns = Math.max(1, Math.min(pairs.length, block.grid_columns || 4, Math.floor((width + 8) / 158)));
  section.style.setProperty('--widget-columns', columns);
  for (let offset = 0; offset < pairs.length; offset += columns) {
    const group = pairs.slice(offset, offset + columns);
    const states = [html('div', 'widget-pair-cells'), html('div', 'widget-pair-cells')];
    group.forEach(pair => pairedTiles(pair, block, values).forEach((tile, index) => states[index].append(tile)));
    if (labels[0]) section.append(html('strong', 'widget-card-title', labels[0]));
    section.append(states[0]);
    const motion = html('div', 'widget-pair-motion');
    if (offset === 0 && caption) {
      if (columns % 2 === 0) motion.classList.add('widget-pair-motion-inline');
      motion.append(caption);
    }
    const connections = html('div', 'widget-pair-cells widget-pair-connections');
    connections.append(...group.map(pairConnector));
    motion.append(connections);
    section.append(motion);
    if (labels[1]) section.append(html('strong', 'widget-card-title', labels[1]));
    section.append(states[1]);
  }
  return section;
}

// Retain the independent layout for unpaired lists and comparison panels.
export function renderComparison(block, values, width) {
  if (block.layout === 'paired') return renderPaired(block, values, width);
  const section = html('div', `widget-comparison widget-comparison-${block.layout || 'stacked'}`);
  const transition = block.transition ? html('div', 'widget-transition', block.transition) : null;
  if (transition) transition.append(html('span', 'widget-transition-arrow', '↓'));
  const lists = [block.cards, block.after].map((cards, index) => {
    const group = html('div', 'widget-comparison-state');
    if (block.labels?.[index]) group.append(html('strong', 'widget-card-title', block.labels[index]));
    group.append(cardList(cards, block, values, 'grid'));
    return group;
  });
  section.append(lists[0]);
  if (transition) section.append(transition);
  section.append(lists[1]);
  return section;
}

// Render a definite series of captions with navigation only when another item exists.
export function renderCarousel(block, values, _width, view) {
  const cards = rows(block.cards, 12).filter(card => visible(card, values));
  const out = html('div', 'widget-carousel');
  const slide = html('div', 'widget-carousel-slide');
  let index = Math.min(cards.length - 1, Math.max(0, Number(view.data.index) || 0));
  const position = html('output', 'widget-carousel-position');
  const controls = carouselButtons(view.options, offset => show(index + offset));

  // Keep the navigation attached while loading a different illustration.
  function show(next) {
    index = (next + cards.length) % cards.length;
    slide.replaceChildren(cardTile(cards[index], 'grid', values));
    position.value = `${index + 1} / ${cards.length}`;
    view.data.index = index;
    view.save();
  }
  if (!cards.length) return out;
  out.append(slide);
  if (cards.length > 1) {
    controls.insertBefore(position, controls.lastElementChild);
    out.append(controls);
  }
  show(index);
  return out;
}

// Keep two images independent, or align them with an adjustable reveal slider.
export function renderImageComparison(block, _values, _width, view) {
  const out = html('div', `widget-image-comparison widget-image-comparison-${block.mode}`);
  const stage = html('div', 'widget-image-pair');
  const images = [block.before, block.after];
  const slider = block.mode === 'slider';
  let input;
  const figures = images.map(image => {
    const figure = html('figure', 'widget-figure');
    const photo = picture({ ...image, ratio: image.ratio === 'original' && slider ? 'wide' : image.ratio },
      () => {
        figure.classList.add('is-missing');
        stage.classList.add('is-missing');
        stage.classList.remove('is-draggable');
        if (input) input.hidden = true;
        figure.append(html('span', 'widget-note', image.alt));
      });
    if (photo) {
      photo.draggable = false;
      figure.append(photo);
    }
    if (!slider && image.label) figure.append(formatText(html('figcaption'), image.label, { inline: true }));
    return figure;
  });
  stage.append(...figures);
  out.append(stage);
  if (slider) {
    input = html('input', 'widget-image-reveal');
    input.type = 'range';
    input.dir = 'ltr';
    input.min = 0;
    input.max = 100;
    input.value = Number.isFinite(view.data.position) ? view.data.position : 50;
    input.setAttribute('aria-label', label(view.options, 'imageReveal', 'Reveal the second image'));
    const update = () => {
      stage.style.setProperty('--widget-reveal', `${input.value}%`);
      view.data.position = input.valueAsNumber;
    };
    input.addEventListener('input', update);
    input.addEventListener('change', view.save);

    // Apply the same reveal value when the reader drags directly across the images.
    function revealAt(event) {
      const bounds = stage.getBoundingClientRect();
      if (!bounds.width) return;
      input.value = Math.max(0, Math.min(100, (event.clientX - bounds.left) * 100 / bounds.width));
      update();
    }
    stage.classList.add('is-draggable');
    stage.addEventListener('pointerdown', event => {
      if (event.button !== 0 || input.hidden) return;
      stage.setPointerCapture(event.pointerId);
      revealAt(event);
    });
    stage.addEventListener('pointermove', event => {
      if (!input.hidden && stage.hasPointerCapture(event.pointerId)) revealAt(event);
    });
    stage.addEventListener('lostpointercapture', view.save);
    update();
    out.append(input);
    if (images.some(image => image.label)) {
      const captions = html('div', 'widget-image-captions');
      captions.append(...images.map(image => formatText(html('span', 'widget-image-caption'), image.label,
        { inline: true })));
      out.append(captions);
    }
  }
  const sources = html('div', 'widget-source');
  for (const image of images) {
    const href = webUrl(image.page_url);
    if (!href) continue;
    const name = label(view.options, 'source', 'Source');
    const link = externalLink(href, image.label || name, 'widget-link');
    link.setAttribute('aria-label', `${name} · ${image.label || image.alt}`);
    sources.append(link);
  }
  if (sources.childElementCount) out.append(sources);
  return out;
}

// Render a semantic table with optional sort and text-to-row filtering.
export function renderTable(block, values, _width, view) {
  const out = html('div', 'widget-table-container');
  const table = html('table', 'widget-table');
  const head = table.createTHead().insertRow();
  const columns = (block.columns || []).slice(0, 8);
  const bound = values[block.order_by];
  const selected = typeof bound === 'string' ? columns.indexOf(bound) : Number(bound);
  let index = Number.isInteger(selected) && selected >= 0 && selected < columns.length ? selected : view.data.column;
  let descending = view.data.descending === true;
  const headings = [];
  if (block.rank) head.append(html('th', 'widget-row-rank', '#'));
  columns.forEach((caption, column) => {
    const th = html('th');
    th.scope = 'col';
    if (block.sortable && columns.length) {
      const sort = button(caption, () => {
        descending = index === column ? !descending : false;
        index = column;
        view.data.column = index;
        view.data.descending = descending;
        view.save();
        draw();
      }, 'widget-sort-heading');
      sort.dataset.widgetFocus = `${view.id}-column-${column}`;
      th.append(sort);
    } else {
      th.textContent = caption;
    }
    headings.push(th);
    head.append(th);
  });
  const body = table.createTBody();
  if (block.footer) {
    const footer = table.createTFoot().insertRow();
    if (block.rank) footer.insertCell();
    for (const cell of block.footer) footer.insertCell().textContent = typeof cell === 'number' ? number(cell) : cell;
  }
  const empty = html('p', 'widget-note', label(view.options, 'noMatches', 'No matches'));

  // Preserve the original order when no sort is active.
  function draw() {
    const data = (block.rows || []).slice(0, 48).filter(record => matches(values[block.filter_by], record));
    if (Number.isInteger(index) && index >= 0 && index < columns.length) {
      data.sort((a, b) => {
        const [left, right] = [a[index], b[index]];
        const comparison = Number.isFinite(left) && Number.isFinite(right) ? left - right
          : String(left).localeCompare(String(right), document.documentElement.lang || undefined, { numeric: true });
        return descending ? -comparison : comparison;
      });
    }
    headings.forEach((heading, column) => {
      if (column === index) heading.setAttribute('aria-sort', descending ? 'descending' : 'ascending');
      else heading.removeAttribute('aria-sort');
    });
    body.replaceChildren();
    data.forEach((record, position) => {
      const tableRow = body.insertRow();
      if (block.rank) tableRow.insertCell().textContent = position + 1;
      for (const value of record.slice(0, columns.length)) {
        tableRow.insertCell().textContent = typeof value === 'number' ? number(value) : value;
      }
    });
    empty.hidden = data.length > 0;
  }
  draw();
  out.append(table, empty);
  return out;
}

// Render a panel from prose, a table and optional nested components.
function panelContent(panel, values, width, view, index) {
  const content = html('div', 'widget-panel');
  if (panel.text) content.append(formatText(html('div', 'widget-card-text widget-prose'), panel.text));
  if (panel.columns) content.append(renderTable(panel, values, width, view.child(`panel-table-${index}`)));
  if (panel.blocks?.length) content.append(view.renderBlocks(panel.blocks, `panel-${index}`));
  return content;
}

// Omit the switch group when only one tab is available or another control already chooses it.
export function renderTabs(block, values, width, view, renderPanel = panelContent) {
  const tabs = rows(block.tabs, 9).map((tab, index) => ({ tab, index })).filter(({ tab }) => visible(tab, values));
  const out = html('div', 'widget-panels');
  const content = html('div', 'widget-panel-content');
  const bound = values[block.select_by];
  const requested = block.select_by ? bound : view.data.tab;
  const selected = Math.max(0, tabs.findIndex(({ tab, index }) => index === requested || tab.label === requested));
  if (!tabs.length) return out;

  // The pane is redrawn without replacing the tab buttons or their focus.
  function show(position) {
    const { tab, index } = tabs[position];
    if (!block.select_by) view.data.tab = index;
    content.replaceChildren(renderPanel(tab, values, width, view, index));
  }
  if (tabs.length > 1 && !block.select_by) {
    const switches = switchGroup(tabs.map(({ tab }) => tab.label), selected, index => {
      show(index);
      view.save();
    });
    Array.from(switches.children).forEach((control, index) => {
      control.dataset.widgetFocus = `${view.id}-tab-${tabs[index].index}`;
    });
    out.append(switches);
  }
  out.append(content);
  show(selected);
  return out;
}

// Use native disclosure for optional detail panels.
export function renderDetails(block, values, width, view) {
  const out = html('div', 'widget-panels');
  for (const [index, panel] of rows(block.sections, 8).entries()) {
    if (!visible(panel, values)) continue;
    const details = html('details', 'widget-details');
    const key = `section-${index}`;
    details.open = view.data[key] ?? panel.open;
    details.append(html('summary', '', panel.label), panelContent(panel, values, width, view, index));
    details.addEventListener('toggle', () => {
      view.data[key] = details.open;
      view.save();
    });
    out.append(details);
  }
  return out;
}

// Render an editable draft or a readable code block with explicitly requested actions.
export function renderEditor(block, _values, _width, view) {
  const out = html('div', 'widget-editor');
  const options = view.options;
  const content = () => typeof view.data.text === 'string' ? view.data.text : block.text;
  const actions = html('div', 'widget-switches widget-editor-actions');
  const feedback = html('output', 'widget-note');
  if (block.language) out.append(html('span', 'widget-code-language', block.language));
  if (block.editable !== false) {
    const editor = html('textarea', block.language ? 'widget-editor-code' : '');
    editor.maxLength = 5000;
    editor.rows = Math.max(3, Math.min(12, block.text.split('\n').length));
    editor.value = content();
    editor.placeholder = block.placeholder || '';
    editor.dataset.widgetFocus = `${view.id}-editor`;
    editor.setAttribute('aria-label', block.title || block.language || label(options, 'draft', 'Draft'));
    editor.addEventListener('input', () => {
      view.data.text = editor.value;
      for (const action of actions.querySelectorAll('button')) action.disabled = !editor.value.trim();
      feedback.value = '';
      view.save();
    });
    out.append(editor);
  } else {
    const pre = html('pre', 'widget-code');
    const code = html('code');
    if (block.language && options.highlight) code.innerHTML = options.highlight(block.text, block.language);
    else code.textContent = block.text;
    pre.append(code);
    out.append(pre);
  }
  if (block.copy && options.copy) {
    actions.append(button(label(options, 'copy', 'Copy'), async () => {
      const copied = await options.copy(content());
      feedback.value = copied ? label(options, 'copied', 'Copied') : label(options, 'copyFailed', 'Could not copy');
    }));
  }
  if (block.draft && options.onDraft) {
    actions.append(button(label(options, 'insertDraft', 'Insert into message'), () => {
      const inserted = options.onDraft(content());
      feedback.value = inserted ? label(options, 'draftInserted', 'Inserted into message')
        : label(options, 'draftUnavailable', 'Message editor unavailable');
    }));
  }
  if (actions.childElementCount) {
    for (const action of actions.children) action.disabled = !content().trim();
    actions.append(feedback);
    out.append(actions);
  }
  return out;
}

// Keep changed lines and context selectable, with no executable content.
export function renderDiff(block) {
  const code = html('pre', 'widget-diff');
  for (const [op, line] of rows(block.lines, 360)) {
    const kind = op === '+' ? 'add' : op === '-' ? 'remove' : 'keep';
    code.append(html('span', `widget-diff-${kind}`, `${op} ${line}\n`));
  }
  return code;
}

// Open links and draft follow-ups through the normal application actions.
export function renderActions(block, _values, _width, view) {
  const group = html('div', 'widget-switches');
  for (const action of rows(block.actions, 8)) {
    const href = webUrl(action.href);
    if (href) group.append(externalLink(href, action.label, 'widget-link'));
    else if (action.prompt && view.options.onDraft) group.append(button(action.label, () => view.options.onDraft(action.prompt)));
  }
  return group;
}

// Convert either input through a shared base value and retain the user's chosen direction.
export function renderConverter(block, _values, _width, view) {
  const out = html('div', 'widget-converter');
  const units = rows(block.units, 24);
  const store = view.data;
  const options = view.options;
  const selected = [store.from ?? block.from, store.to ?? block.to].map(value =>
    units.findIndex(unit => unit.id === value)).map((index, i) => index < 0 ? i : index);
  const inputs = [];
  const selects = [];
  let active = store.active === 1 ? 1 : 0;
  let amount = Number.isFinite(store.amount) ? store.amount : block.value;

  // Update the derived field whenever either value or unit is changed.
  function update(preserve = -1) {
    const from = units[selected[active]];
    const to = units[selected[1 - active]];
    const result = (amount * from.factor + from.offset - to.offset) / to.factor;
    if (preserve !== active) inputs[active].value = amount;
    inputs[1 - active].value = Number.isFinite(result) ? Number(result.toPrecision(10)) : '';
    [store.from, store.to] = selected.map(index => units[index].id);
    store.active = active;
    store.amount = amount;
    view.save();
  }

  // Supply equivalent labeled input and unit fields on both sides.
  for (const index of [0, 1]) {
    const entry = html('div', 'widget-converter-field');
    const input = html('input');
    input.type = 'number';
    input.step = 'any';
    input.setAttribute('aria-label', label(options, index ? 'toAmount' : 'fromAmount', index ? 'Target amount' : 'Source amount'));
    const select = html('select');
    select.setAttribute('aria-label', label(options, index ? 'toUnit' : 'fromUnit', index ? 'Target unit' : 'Source unit'));
    units.forEach((unit, position) => select.add(new Option(unit.label, position)));
    select.value = selected[index];
    input.addEventListener('input', () => {
      if (!Number.isFinite(input.valueAsNumber)) return;
      active = index;
      amount = input.valueAsNumber;
      update(index);
    });
    input.addEventListener('blur', () => update());
    select.addEventListener('change', () => {
      selected[index] = Number(select.value);
      update();
    });
    entry.append(input, select);
    inputs.push(input);
    selects.push(select);
    out.append(entry);
  }
  const swap = button('⇄', () => {
    selected.reverse();
    selects.forEach((select, index) => { select.value = selected[index]; });
    active = 1 - active;
    update();
  }, 'widget-button widget-converter-swap');
  swap.setAttribute('aria-label', label(options, 'swapUnits', 'Swap units'));
  swap.title = swap.getAttribute('aria-label');
  out.insertBefore(swap, out.lastElementChild);
  update();
  return out;
}

// Format date-only values in UTC so the reader's time zone cannot shift the displayed day.
function dateLabel(value, style = 'medium') {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return value;
  const date = new Date(value + 'T00:00:00Z');
  if (Number.isNaN(date.valueOf()) || date.toISOString().slice(0, 10) !== value) return value;
  return date.toLocaleDateString(document.documentElement.lang || undefined,
    { dateStyle: style, calendar: 'gregory', timeZone: 'UTC' });
}

// Get the first column of a calendar from the locale's week conventions.
function firstWeekday(locale) {
  const tag = typeof Intl.Locale === 'function'
    ? new Intl.Locale(locale || new Intl.DateTimeFormat().resolvedOptions().locale) : null;
  const info = tag?.getWeekInfo?.() ?? tag?.weekInfo;
  return (info?.firstDay ?? (tag?.maximize?.().region === 'US' ? 7 : 1)) % 7;
}

// Render the event information and optional time label as an inline list.
export function renderEvents(block, values = {}, _width, view) {
  const list = html('ul', 'widget-event-list');
  const fields = ['title', 'date', 'time', 'detail'];
  const entries = orderItems(rows(block.items, 48).filter(item => matches(values[block.filter_by],
    fields.map(field => item[field]))), values[block.order_by], fields);
  for (const item of entries) {
    const row = html('li', `widget-event ${tone(item)}`);
    const time = [dateLabel(item.date), item.time].filter(Boolean).join(' · ');
    const href = webUrl(item.href);
    if (time) row.append(html('time', 'widget-event-time', time));
    row.append(href ? externalLink(href, item.title, 'widget-link') : html('strong', '', item.title));
    if (item.detail) row.append(html('span', 'widget-note', item.detail));
    list.append(row);
  }
  if (!entries.length && block.filter_by) list.append(html('li', 'widget-note',
    label(view.options, 'noMatches', 'No matches')));
  return list;
}

// Display the event dates as a compact month grid with a local details selection.
export function renderCalendar(block, _values, _width, view) {
  const out = html('div', 'widget-calendar');
  const calendar = html('div', 'widget-calendar-days');
  const details = html('div', 'widget-calendar-details');
  const locale = document.documentElement.lang || undefined;
  const weekStart = firstWeekday(locale);
  const months = [...new Set([block.month, ...block.items.map(item => item.date.slice(0, 7))])].sort();
  let index = Math.max(0, months.indexOf(view.data.month ?? block.month));
  const monthLabel = html('strong', 'widget-calendar-month');
  const navigation = carouselButtons(view.options, step => showMonth((index + step + months.length) % months.length));
  navigation.insertBefore(monthLabel, navigation.lastElementChild);
  out.append(months.length > 1 ? navigation : monthLabel, calendar, details);

  // Update the selected date and preserve its appointment list across reloads.
  function select(date) {
    view.data.date = date;
    view.save();
    for (const day of calendar.querySelectorAll('[data-date]')) {
      day.setAttribute('aria-pressed', String(day.dataset.date === date));
    }
    details.replaceChildren(renderEvents({ items: block.items.filter(item => item.date === date) }));
  }

  // Render the days of a month using locale labels and UTC dates to avoid shifting the selected day.
  function showMonth(next) {
    index = next;
    const month = months[index];
    view.data.month = month;
    const start = new Date(`${month}-01T00:00:00Z`);
    const [year, part] = month.split('-').map(Number);
    const end = new Date(0);
    end.setUTCFullYear(year, part, 0);
    monthLabel.textContent = start.toLocaleDateString(locale, {
      month: 'long', year: 'numeric', calendar: 'gregory', timeZone: 'UTC',
    });
    calendar.replaceChildren();
    for (let day = 0; day < 7; day += 1) calendar.append(html('span', 'widget-calendar-weekday',
      new Date(Date.UTC(2026, 0, 4 + (weekStart + day) % 7))
        .toLocaleDateString(locale, { weekday: 'short', timeZone: 'UTC' })));
    const startColumn = (start.getUTCDay() - weekStart + 7) % 7;
    for (let blanks = 0; blanks < startColumn; blanks += 1) calendar.append(html('span'));
    for (let day = 1; day <= end.getUTCDate(); day += 1) {
      const date = `${month}-${String(day).padStart(2, '0')}`;
      if (!block.items.some(item => item.date === date)) {
        calendar.append(html('span', 'widget-calendar-day', number(day)));
        continue;
      }
      const entry = button(number(day), () => select(date));
      entry.dataset.date = date;
      entry.setAttribute('aria-label', dateLabel(date, 'long'));
      calendar.append(entry);
    }
    const candidate = block.items.find(item => item.date === view.data.date && item.date.startsWith(month))
      ?? block.items.find(item => item.date.startsWith(month));
    select(candidate?.date);
  }
  showMonth(index);
  return out;
}

// Track completed tasks locally and show a useful completion count.
export function renderChecklist(block, values, _width, view) {
  const out = html('div', 'widget-checklist');
  const tasks = rows(block.items, 32).filter(item => visible(item, values));
  const checked = Object.assign(Object.create(null), view.data.checked);
  view.data.checked = checked;
  const progress = html('progress', 'widget-task-progress');
  const count = html('output', 'widget-note');

  // Recompute completion after a user check without recreating the focused input.
  function update() {
    const done = tasks.filter(task => checked[task.id] ?? task.checked).length;
    progress.value = done;
    count.value = `${done} / ${tasks.length}`;
  }
  if (tasks.length && block.progress !== false) {
    progress.max = tasks.length;
    progress.setAttribute('aria-label', label(view.options, 'taskProgress', 'Task progress'));
    count.classList.add('widget-task-count');
    out.append(html('div', 'widget-value-row'));
    out.firstChild.append(progress, count);
  }
  for (const task of tasks) {
    const row = html('label', 'widget-task');
    const input = html('input');
    input.type = 'checkbox';
    input.checked = checked[task.id] ?? task.checked;
    input.dataset.widgetFocus = `${view.id}-${task.id}`;
    input.addEventListener('change', () => {
      checked[task.id] = input.checked;
      update();
      view.save();
    });
    const caption = html('span', 'widget-task-label', task.label);
    if (task.detail) caption.append(html('small', 'widget-note', task.detail));
    row.append(input, caption);
    out.append(row);
  }
  update();
  return out;
}

// Provide labeled previous and next actions for components with multiple views.
function carouselButtons(options, move) {
  const navigation = html('div', 'widget-switches widget-navigation');
  for (const [step, symbol, key, fallback] of [[-1, '‹', 'previous', 'Previous'], [1, '›', 'next', 'Next']]) {
    const control = button(symbol, () => move(step));
    control.setAttribute('aria-label', label(options, key, fallback));
    control.title = control.getAttribute('aria-label');
    navigation.append(control);
  }
  return navigation;
}

// Render a short quiz with feedback and the number of correct selections.
export function renderQuiz(block, values, _width, view) {
  const out = html('div', 'widget-quiz');
  const items = rows(block.items, 32).filter(item => visible(item, values));
  const answers = Object.assign(Object.create(null), view.data.answers);
  view.data.answers = answers;
  const score = html('output', 'widget-note');
  const options = view.options;

  // Count answers that still exist in this revision.
  function update() {
    const correct = items.filter(item => answers[item.id] === item.answer).length;
    const answered = items.filter(item => Number.isInteger(answers[item.id])).length;
    score.value = answered ? `${label(options, 'score', 'Score')} ${correct} / ${items.length}` : '';
  }
  for (const [index, item] of items.entries()) {
    const group = html('fieldset', 'widget-quiz-question');
    const feedback = html('output', 'widget-note');
    feedback.setAttribute('aria-live', 'polite');
    group.append(html('legend', '', item.question));
    const selected = answer => {
      feedback.value = answer === item.answer ? item.explanation || label(options, 'correct', 'Correct')
        : label(options, 'tryAgain', 'Try again');
      feedback.classList.toggle('is-correct', answer === item.answer);
    };
    item.options.forEach((answer, position) => {
      const row = html('label', 'widget-choice');
      const input = html('input');
      input.type = 'radio';
      input.name = `${view.id}-quiz-${index}`;
      input.checked = answers[item.id] === position;
      input.addEventListener('change', () => {
        answers[item.id] = position;
        selected(position);
        update();
        view.save();
      });
      row.append(input, html('span', '', answer));
      group.append(row);
    });
    if (Number.isInteger(answers[item.id])) selected(answers[item.id]);
    group.append(feedback);
    out.append(group);
  }
  update();
  out.append(score);
  return out;
}

// Make a study answer revealable without sending a message or resetting the active card.
export function renderFlashcards(block, values, _width, view) {
  const out = html('div', 'widget-flashcards');
  const items = rows(block.items, 32).filter(item => visible(item, values));
  if (!items.length) return out;
  const panel = html('div', 'widget-panel');
  const position = html('output', 'widget-carousel-position');
  let index = Math.max(0, items.findIndex(item => item.id === view.data.card));
  const toolbar = carouselButtons(view.options, offset => show((index + offset + items.length) % items.length));
  toolbar.insertBefore(position, toolbar.lastElementChild);

  // Show only the current study card and restore its revealed state.
  function show(next) {
    index = next;
    const item = items[index];
    const details = html('details', 'widget-details');
    details.open = view.data.revealed === item.id;
    details.append(html('summary', '', item.front), html('p', 'widget-card-text', item.back));
    details.addEventListener('toggle', () => {
      view.data.revealed = details.open ? item.id : null;
      view.save();
    });
    panel.replaceChildren(details);
    position.value = `${index + 1} / ${items.length}`;
    view.data.card = item.id;
    view.save();
  }
  out.append(panel);
  if (items.length > 1) out.append(toolbar);
  show(index);
  return out;
}

// Render the fixed period order with team totals in their own column.
function renderScorePeriods(block, options) {
  const out = html('div', 'widget-table-container');
  const table = html('table', 'widget-table widget-score-periods');
  const head = table.createTHead().insertRow();
  const captions = [label(options, 'matchTeam', 'Team'), ...block.periods.map(period => period.label),
    label(options, 'matchTotal', 'Total')];
  for (const name of captions) {
    const heading = html('th', '', name);
    heading.scope = 'col';
    head.append(heading);
  }
  const body = table.createTBody();
  block.teams.forEach((team, index) => {
    const row = body.insertRow();
    const name = html('th', '', team.short_name || team.name);
    name.scope = 'row';
    if (team.short_name) name.title = team.name;
    row.append(name);
    for (const score of [...block.periods.map(period => period.scores[index]), team.score]) {
      row.insertCell().textContent = number(score);
    }
  });
  out.append(table);
  return out;
}

// Give the two scores the same baseline regardless of logo, name or record length.
export function renderScoreboard(block, values, width, view) {
  const out = html('div', 'widget-scoreboard');
  const match = html('div', 'widget-scoreboard-match');
  const isFinal = block.final ?? (block.status?.trim().toLowerCase() === 'final');
  const teams = rows(block.teams, 2).map((team, index) => {
    const entry = html('div', `widget-team widget-team-${index ? 'away' : 'home'}`);
    if (isFinal && team.score > block.teams[1 - index]?.score) entry.classList.add('is-winner');
    const identity = html('div', 'widget-team-identity');
    if (team.image) {
      const logo = picture({ ...team.image, fit: 'contain' });
      if (logo) identity.append(logo);
    }
    const name = html('div', 'widget-team-name', team.name);
    if (team.record) name.append(html('small', 'widget-note', team.record));
    identity.append(name);
    entry.append(identity, html('strong', 'widget-team-score', number(team.score)));
    return entry;
  });
  const event = block.event !== view.widgetTitle && block.event !== block.title ? block.event : '';
  if (event || block.venue) {
    const header = html('div', 'widget-match-heading');
    if (event) header.append(html('strong', '', event));
    if (block.venue) header.append(html('span', 'widget-note', block.venue));
    out.append(header);
  }
  match.append(...teams);
  if (block.status || block.date) {
    const info = html('div', 'widget-match-info');
    if (block.status) info.append(html('strong', '', block.status));
    if (block.date) info.append(html('time', 'widget-note', dateLabel(block.date)));
    match.insertBefore(info, teams[1]);
  }
  out.append(match);

  // Use the ordinary tab renderer so a single statistics view needs no switch.
  const tabs = rows(block.tabs, 8);
  if (block.periods?.length) {
    const overview = { label: label(view.options, 'matchOverview', 'Overview') };
    tabs.unshift(overview);
    out.append(renderTabs({ tabs }, values, width, view.child('match'),
      (...args) => args[0] === overview ? renderScorePeriods(block, view.options) : panelContent(...args)));
  } else if (tabs.length) {
    out.append(renderTabs({ tabs }, values, width, view.child('match')));
  }
  return out;
}

// Show a line of labeled cells or a matrix with optional detail per cell.
export function renderCells(block, values) {
  const out = html('div', 'widget-cells');
  const details = html('output', 'widget-cell-detail');
  const lines = rows(block.lanes, 12);
  const columns = block.columns || [];
  const matrix = block.type === 'matrix';
  const rowHeadings = matrix && lines.some(line => line.label);
  const count = Math.max(1, columns.length, ...lines.map(line => line.cells.length));
  out.style.setProperty('--widget-cell-columns', count);
  const choose = cell => {
    details.value = cell.detail;
    details.hidden = !cell.detail;
  };
  if (columns.length) {
    const header = html('div', 'widget-cell-line');
    header.append(...columns.map(caption => html('span', 'widget-note', caption)));
    if (rowHeadings) {
      const row = html('div', 'widget-matrix-row');
      row.append(html('span', 'widget-matrix-corner'), header);
      out.append(row);
    } else {
      out.append(header);
    }
  }
  for (const line of lines) {
    const row = rowHeadings ? html('div', 'widget-matrix-row') : out;
    if (line.label || rowHeadings) row.append(html('strong', 'widget-lane-label', line.label));
    const cells = html('div', 'widget-cell-line');
    for (const [index, cell] of rows(line.cells, 24).entries()) {
      const element = cell.detail ? button(cell.label, () => choose(cell), 'widget-cell') : html('span', 'widget-cell', cell.label);
      element.classList.add(tone(cell, 0, values));
      element.hidden = !visible(cell, values);
      if (matrix) element.style.gridColumnStart = index + 1;
      cells.append(element);
    }
    row.append(cells);
    if (rowHeadings) out.append(row);
  }
  details.setAttribute('aria-live', 'polite');
  details.hidden = true;
  out.append(details);
  return out;
}

// Draw message directions between actors while keeping labels selectable.
export function renderSequence(block, values) {
  const out = html('div', 'widget-sequence-scroll');
  const diagram = html('div', 'widget-sequence');
  diagram.style.setProperty('--widget-actor-count', block.actors.length);
  const headers = html('div', 'widget-sequence-row');
  for (const actor of block.actors) headers.append(html('strong', 'widget-sequence-actor', actor));
  diagram.append(headers);
  for (const message of rows(block.messages, 32)) {
    if (!visible(message, values)) continue;
    const line = html('div', 'widget-sequence-row widget-sequence-message');
    const arrow = html('div', 'widget-sequence-arrow', message.label);
    arrow.dataset.direction = message.from < message.to ? 'right' : 'left';
    if (message.reply) arrow.classList.add('is-reply');
    arrow.style.gridColumn = `${Math.min(message.from, message.to) + 1} / ${Math.max(message.from, message.to) + 2}`;
    arrow.setAttribute('aria-label', `${block.actors[message.from]} → ${block.actors[message.to]} · ${message.label}`);
    line.append(arrow);
    diagram.append(line);
  }
  out.append(diagram);
  return out;
}
