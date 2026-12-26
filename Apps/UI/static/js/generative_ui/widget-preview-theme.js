// Copyright NEXTGGTECH. Elastic License 2.0.

// Map public widget theme variables to the same palette used by the conversation.
export const WIDGET_PREVIEW_COLORS = {
  elevated: '--surface-tertiary', link: '--c-link', hover: '--surface-hover-strong', selected: '--surface-blue-soft',
  success: '--c-success', warning: '--c-warning', danger: '--c-danger', 'message': '--surface-secondary',
  'system-blue': '--c-system-blue', 'system-green': '--c-system-green', 'system-indigo': '--c-system-indigo',
  'system-orange': '--c-system-orange', 'system-pink': '--c-system-pink', 'system-purple': '--c-system-purple',
  'system-red': '--c-system-red', 'system-teal': '--c-system-teal', 'system-yellow': '--c-system-yellow',
  'system-mint': '--c-system-mint',
};

// Inject a low-specificity theme and opt-in layout classes into the isolated widget document.
export const WIDGET_PREVIEW_STYLE = `
  :root { --preview-space: 8px; --preview-radius: 8px; --preview-font-size: 13px; }
  :where(html,body) { background: transparent; font-size: var(--preview-font-size); line-height: 1.45; }
  :where(a) { color: var(--preview-link,var(--preview-accent)); }
  :where(p,h1,h2,h3,h4) { margin-block: 0 0.6em; }
  :where(img,svg,video,canvas) { max-width: 100%; }
  img[data-aslm-image-unavailable] { display: none !important; }
  :where(.aslm-image-fallback) { color: var(--preview-muted); font-size: var(--preview-font-size); }
  :where(svg[viewBox]:not([height]),svg.aslm-diagram) { max-block-size: var(--preview-diagram-height,520px); }
  :where(svg.aslm-diagram) { display: block; inline-size: 100%; margin-inline: auto; }
  :where(.aslm-diagram-label) { font-size: var(--preview-diagram-label,13px); }
  :where(.aslm-diagram-label:not([fill])) { fill: var(--preview-text); }
  :where(input,textarea,select,button) {
    font: inherit; color: var(--preview-text); accent-color: var(--preview-accent);
  }
  :where(textarea,select,input:not([type]),input[type=text],input[type=number],input[type=date],input[type=time],
    .aslm-select) {
    min-width: 0; max-width: 100%; padding: 5px 8px; border: 1px solid var(--preview-border);
    border-radius: var(--preview-radius); background: var(--preview-elevated,var(--preview-surface));
    color: var(--preview-text);
  }
  :where(textarea) { display: block; inline-size: 100%; min-block-size: 4.5em; resize: vertical; }
  :where(.aslm-field > select,.aslm-field > input:not([type=checkbox],[type=radio])) { inline-size: 100%; }
  :where(input[type=range],.aslm-slider) { min-width: 0; max-width: 100%; }
  :where(button,.aslm-button) {
    display: inline-flex; align-items: center; justify-content: center; gap: 5px; padding: 5px 10px;
    min-height: 30px; border: 1px solid transparent; border-radius: var(--preview-radius);
    background: var(--preview-elevated,var(--preview-surface)); color: var(--preview-text); cursor: pointer;
  }
  :where(button,.aslm-button):hover { background: var(--preview-hover,var(--preview-elevated)); }
  :where(button,.aslm-button)[aria-pressed=true] { background: var(--preview-selected,var(--preview-surface)); }
  :where(:disabled,[aria-disabled=true]) { opacity: 0.55; cursor: default; }
  :where(input,textarea,select,button,a,summary,.aslm-button):focus-visible {
    outline: 2px solid var(--preview-accent); outline-offset: 2px;
  }
  :where(summary) { cursor: pointer; }
  :where(progress,.aslm-progress) { accent-color: var(--preview-accent); max-width: 100%; }
  :where(hr,.aslm-divider) { border: 0; border-top: 1px solid var(--preview-border); }
  :where(.aslm-stack,.aslm-grid,.aslm-field:not(input,textarea,select)) {
    display: grid; gap: var(--preview-space); min-width: 0;
  }
  :where(.aslm-grid) {
    grid-template-columns: repeat(auto-fit,minmax(min(150px,100%),1fr));
  }
  :where(.aslm-row,.aslm-tabs,.aslm-toggle) {
    display: flex; flex-wrap: wrap; align-items: center; gap: var(--preview-space);
  }
  :where(.aslm-card,.aslm-panel,.aslm-metric,.aslm-badge) {
    border-radius: var(--preview-radius); background: var(--preview-surface); color: var(--preview-text);
    padding: var(--preview-space); min-width: 0;
  }
  :where(.aslm-panel) { border: 1px solid var(--preview-border); }
  :where(.aslm-metric) { padding: 7px 9px; font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
  :where(.aslm-metric-label,.aslm-metric-value) { display: block; overflow-wrap: anywhere; }
  :where(.aslm-metric-label) { font-size: var(--preview-font-size); font-weight: 400; }
  :where(.aslm-action-status) { color: var(--preview-text); font-size: var(--preview-font-size); }
  :where(.aslm-badge) { display: inline-flex; align-items: center; border-radius: 999px; padding: 3px 8px; }
  :where(.aslm-table) { width: 100%; border-collapse: collapse; }
  :where(.aslm-table) :where(th,td) {
    text-align: start; padding: 4px var(--preview-space); border-bottom: 1px solid var(--preview-border);
  }
  :where(.aslm-table) :where(tr:last-child td) { border: 0; }
`;
