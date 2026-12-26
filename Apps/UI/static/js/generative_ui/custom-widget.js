// Copyright NEXTGGTECH. Elastic License 2.0.

import { installWidgetActions } from './widget-preview-actions.js';
import { installWidgetImageFallback, prepareWidgetImages } from './widget-preview-media.js';
import { WIDGET_PREVIEW_STYLE } from './widget-preview-theme.js';
import { label, webUrl } from './widget-primitives.js';

const MAX_INLINE_HEIGHT = 900;
const MAX_EXPANDED_HEIGHT = 4096;
const FRAME_INSET = 6;
const FRAME_MESSAGE = 'aslm:custom-widget';

// Set up an iframe with an opaque origin and no access to privileged browser features.
function previewFrame(title) {
  const frame = document.createElement('iframe');
  frame.title = title;
  frame.setAttribute('sandbox', 'allow-scripts');
  frame.referrerPolicy = 'no-referrer';
  frame.allow = "camera 'none'; microphone 'none'; geolocation 'none'; clipboard-read 'none'; clipboard-write 'none'";
  return frame;
}

// Restore readable form colors when model CSS defines only one side of the color pair.
function fitFieldContrast(root, corrections) {
  const context = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  if (!context) return;
  const documentStyle = getComputedStyle(document.documentElement);
  const chromeColor = documentStyle.getPropertyValue('--preview-message') || documentStyle.getPropertyValue('--preview-bg');

  // Read computed colors as sRGB pixels to handle CSS variables and alpha consistently.
  function color(value) {
    context.clearRect(0, 0, 1, 1);
    context.fillStyle = 'transparent';
    context.fillStyle = value.trim();
    context.fillRect(0, 0, 1, 1);
    return context.getImageData(0, 0, 1, 1).data;
  }

  // Resolve the visible background behind a transparent control or label.
  function surface(element) {
    const result = [0, 0, 0];
    let remaining = 1;
    for (let node = element; node && remaining > 0.001; node = node.parentElement) {
      const shade = color(getComputedStyle(node).backgroundColor);
      const coverage = remaining * shade[3] / 255;
      for (let i = 0; i < 3; i += 1) result[i] += coverage * shade[i];
      remaining -= coverage;
    }
    const fallback = color(chromeColor);
    return result.map((channel, index) => channel + remaining * fallback[index]);
  }

  // Calculate WCAG contrast and leave authored colors that already pair well.
  function luminance(rgb) {
    return [0.2126, 0.7152, 0.0722].reduce((sum, weight, index) => {
      const channel = rgb[index] / 255;
      return sum + weight * (channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4);
    }, 0);
  }

  const fields = 'select, textarea, input:not([type="color"]):not([type="hidden"]), button';
  for (const element of root.querySelectorAll(`label, label span, legend, output, ${fields}`)) {
    const previous = corrections.get(element);
    if (previous) {
      element.style.setProperty('color', previous.color, previous.priority);
      element.style.colorScheme = previous.scheme;
      corrections.delete(element);
    }
    if (element.matches(':disabled')) continue;
    const style = getComputedStyle(element);
    const shade = color(style.color);
    if (!shade[3]) continue;
    const background = surface(element);
    const alpha = shade[3] / 255;
    const foreground = background.map((channel, index) => channel * (1 - alpha) + shade[index] * alpha);
    const surfaceLuminance = luminance(background);
    const ink = luminance(foreground);
    if ((Math.max(surfaceLuminance, ink) + 0.05) / (Math.min(surfaceLuminance, ink) + 0.05) >= 4.5) continue;
    const blackContrast = (surfaceLuminance + 0.05) / 0.05;
    const whiteContrast = 1.05 / (surfaceLuminance + 0.05);
    const black = blackContrast >= whiteContrast;
    corrections.set(element, { color: element.style.color, priority: element.style.getPropertyPriority('color'),
      scheme: element.style.colorScheme });
    element.style.setProperty('color', black ? '#000' : '#fff', 'important');
    if (element.matches(fields)) element.style.colorScheme = black ? 'light' : 'dark';
  }
}

// Measure an intrinsic content root rather than the viewport, which cannot shrink with the content.
function measureWidget(channel, rootId, fitColors) {
  const notify = window.parent.postMessage.bind(window.parent);
  let lastHeight = 0;
  let lastWidth = 0;
  let lastViewportHeight = 0;
  let lastContentHeight = 0;
  let frame = 0;
  const corrections = new WeakMap();

  // Send only layout and failure events out of the generated document.
  function send(event, height) {
    notify({ kind: 'aslm:custom-widget', channel, event, height }, '*');
  }

  // Treat initialization errors separately from later browser layout notifications.
  function reportError(event) {
    if (event instanceof ErrorEvent && event.message && !event.message.startsWith('ResizeObserver loop')) {
      send('error');
    }
  }

  // Treat an unhandled initialization rejection as a failed preview.
  function reportRejection() {
    send('error');
  }

  window.addEventListener('error', reportError);
  window.addEventListener('unhandledrejection', reportRejection);
  document.addEventListener('DOMContentLoaded', () => {
    const root = document.getElementById(rootId);
    if (!root) return;
    window.removeEventListener('error', reportError);
    window.removeEventListener('unhandledrejection', reportRejection);
    // Rerun contrast checks when the app theme changes while keeping the same interactive document.
    function checkColors() {
      try {
        fitColors(root, corrections);
      } catch (_error) {
        // Some browser privacy settings disable reading Canvas pixels. Keep the base form theme.
      }
    }
    checkColors();
    send('ready');

    // Coalesce image loads, font changes and view resizes into one report per frame.
    function measure() {
      frame = 0;
      for (const diagram of root.querySelectorAll('svg.aslm-diagram')) {
        const matrix = diagram.getScreenCTM();
        const scale = matrix && Math.hypot(matrix.c, matrix.d);
        if (scale > 0) diagram.style.setProperty('--preview-diagram-label', `${13 / scale}px`);
      }
      const height = Math.ceil(Math.max(root.getBoundingClientRect().height, root.scrollHeight));
      const viewportHeight = window.innerHeight;
      const width = root.clientWidth;
      const viewportDelta = viewportHeight - lastViewportHeight;
      const tracksViewport = width === lastWidth && lastViewportHeight && viewportDelta !== 0
        && Math.abs(height - lastContentHeight - viewportDelta) <= 1;
      lastWidth = width;
      lastViewportHeight = viewportHeight;
      lastContentHeight = height;
      if (!tracksViewport && height !== lastHeight) {
        lastHeight = height;
        send('size', height);
      }
    }

    // Run after the current layout so the frame can settle before it reports a new height.
    function scheduleMeasure() {
      if (!frame) frame = requestAnimationFrame(measure);
    }

    const observer = new ResizeObserver(scheduleMeasure);
    observer.observe(root);
    window.addEventListener('load', scheduleMeasure);
    window.addEventListener('resize', scheduleMeasure);
    window.addEventListener('message', ({ source, data }) => {
      if (source !== window.parent || data?.kind !== 'aslm:custom-widget' || data.channel !== channel) return;
      if (data.event === 'theme') {
        const theme = data.theme;
        if (!theme || typeof theme !== 'object') return;
        const style = document.documentElement.style;
        if (theme.scheme === 'light' || theme.scheme === 'dark') style.colorScheme = theme.scheme;
        for (const [name, value] of Object.entries(theme.colors || {})) {
          if (/^--preview-[a-z-]+$/.test(name) && typeof value === 'string' && CSS.supports('color', value)) {
            style.setProperty(name, value);
          }
        }
        checkColors();
      } else if (data.event === 'overflow') {
        document.documentElement.style.overflowY = data.scroll ? 'auto' : 'hidden';
      }
    });
    measure();
  });
}

// Relay validated status through the trusted frame, which sets the child navigation policy.
function relayWidget(channel, credential, frame) {
  const child = frame.contentWindow;
  const notify = window.parent.postMessage.bind(window.parent);
  window.addEventListener('message', ({ source, origin, data }) => {
    if (data?.kind !== 'aslm:custom-widget' || data.channel !== channel) return;
    if (source === window.parent && ['theme', 'overflow', 'action-result'].includes(data.event)) {
      child.postMessage(data, '*');
      return;
    }
    if (source !== child || origin !== 'null') return;
    if (data.event === 'ready' || data.event === 'error'
      || (data.event === 'size' && Number.isFinite(data.height) && data.height >= 0)) {
      notify({ kind: 'aslm:custom-widget', channel, event: data.event, height: data.height }, '*');
    } else if (data.credential === credential && ['open', 'copy', 'draft'].includes(data.event)) {
      notify({ kind: 'aslm:custom-widget', channel, event: data.event, value: data.value, request: data.request }, '*');
    }
  });
}

// Put the generated code behind a trusted document that only embeds a local srcdoc child.
function previewDocument(widget, head, channel, credential) {
  const { custom } = widget;
  const rootId = `widget-${widget.id}`;
  const media = prepareWidgetImages(custom);
  const actionArgs = [channel, credential, rootId].map(value => JSON.stringify(value)).join(',');
  const script = (custom.javascript || '').replace(/<\/script/gi, '<\\/script');
  // Keep model-defined bindings such as top out of the browser's global lexical scope.
  const scriptNode = script ? `<script>{\n${script}\n}</script>` : '';
  const css = (custom.css || '').replace(/<\/style/gi, '<\\/style');
  const child = previewFrame(widget.title || widget.summary);
  child.style.cssText = 'display:block;width:100%;height:100%;border:0';
  child.srcdoc = `<!doctype html><html><head>${head(false, true, media.sources)}<meta name="referrer" content="no-referrer">
    <style>html,body{height:auto;min-height:0;margin:0;padding:0;overflow:hidden;background:transparent}
      #${rootId}{display:flow-root;max-width:100%;padding:${FRAME_INSET}px;overflow-wrap:anywhere}
      ${WIDGET_PREVIEW_STYLE}
      ${css}</style>
    <script>(${installWidgetActions})(${actionArgs})</script>
    <script>(${installWidgetImageFallback})()</script>
    <script>(${measureWidget})(${JSON.stringify(channel)},${JSON.stringify(rootId)},${fitFieldContrast})</script>
    </head><body><main id="${rootId}">${media.html}</main>${scriptNode}</body></html>`;
  return `<!doctype html><html><head>${head(true, false, media.sources)}
    <style>html,body{height:100%;min-height:0;margin:0;padding:0;overflow:hidden;background:transparent}</style>
    </head><body>${child.outerHTML}
    <script>(${relayWidget})(${JSON.stringify(channel)},${JSON.stringify(credential)},document.querySelector('iframe'))
    </script></body></html>`;
}

// Open a web link through the same new-window path as the chat's ordinary external links.
function openWidgetSource(value) {
  const href = webUrl(value);
  if (!href || href.length > 2048) return;
  const url = new URL(href);
  const hostname = url.hostname.replace(/\.$/, '');
  if (url.origin === location.origin || /^(?:127\.|\[::1\]$)|(?:^|\.)localhost$/i.test(hostname)) return;
  window.open(href, '_blank', 'noopener,noreferrer');
}

// Start a stored widget on visibility and keep it sized to the current message column.
export function mountCustomWidget(host, widget, options) {
  const { custom } = widget;
  const card = document.createElement('section');
  card.className = 'chat-widget widget-custom';
  card.dataset.style = widget.style === 'panel' || widget.style === 'surface' ? widget.style : 'inline';
  const title = document.createElement('h3');
  title.className = 'widget-title';
  title.textContent = widget.title;
  title.hidden = !widget.title;
  const frame = previewFrame(widget.title || widget.summary);
  frame.className = 'widget-custom-frame';
  frame.style.setProperty('--widget-preview-inset', `${FRAME_INSET}px`);
  const toggle = document.createElement('button');
  toggle.className = 'widget-button widget-custom-expand';
  toggle.type = 'button';
  toggle.hidden = true;
  toggle.textContent = options.expandLabel;
  toggle.setAttribute('aria-expanded', 'false');
  card.append(title, frame, toggle);
  host.append(card);

  // Treat all frame reports as untrusted and clamp them to the inline or expanded height.
  const channel = widget.id;
  const credential = crypto.getRandomValues(new Uint32Array(4)).join('-');
  const width = Math.min(960, Math.max(320, Number(custom.width) || 960));
  const height = Math.min(900, Math.max(160, Number(custom.height) || 360));
  const canvas = custom.sizing === 'canvas';
  let reportedHeight = 0;
  let expanded = false;
  let readyTimeout;
  let observedWidth = 0;
  let fallbackText;
  let ready = false;
  let scrolling = false;

  // Forward only trusted theme and layout messages through the outer frame.
  function send(event, details) {
    if (ready) frame.contentWindow?.postMessage({ kind: FRAME_MESSAGE, channel, event, ...details }, '*');
  }

  // Keep the frame consistent with changes applied to the host palette or color scheme.
  function sendTheme() {
    if (options.previewTheme) send('theme', { theme: options.previewTheme() });
  }
  const themeObserver = new MutationObserver(sendTheme);

  // Resize without resetting the inner document or its current game state.
  function resize() {
    const available = host.clientWidth;
    if (!available) return;
    const messageMax = parseFloat(getComputedStyle(host).getPropertyValue('--content-w')) || 960;
    const scale = Math.min(1, available / messageMax);
    card.style.width = `${Math.min(available, Math.max(320, Math.round(width * scale)))}px`;
    const contentWidth = Math.max(0, frame.clientWidth - 2 * FRAME_INSET);
    const preferred = (canvas ? contentWidth / width * height : height * scale) + 2 * FRAME_INSET;
    const desired = Math.max(canvas || !reportedHeight ? preferred : 160 * scale, reportedHeight);
    frame.style.height = `${Math.min(expanded ? MAX_EXPANDED_HEIGHT : MAX_INLINE_HEIGHT, Math.ceil(desired))}px`;
    toggle.hidden = desired <= MAX_INLINE_HEIGHT;
    const nextScrolling = expanded && desired > MAX_EXPANDED_HEIGHT;
    if (scrolling !== nextScrolling) {
      scrolling = nextScrolling;
      send('overflow', { scroll: scrolling });
    }
  }

  // Detach observers and frame messages when a chat or branch is closed.
  function disconnect() {
    window.removeEventListener('message', receive);
    sizeObserver.disconnect();
    visibility.disconnect();
    themeObserver.disconnect();
    clearTimeout(readyTimeout);
  }

  // Keep the text equivalent in the answer when the preview cannot start.
  function fallback() {
    disconnect();
    fallbackText = document.createElement('p');
    fallbackText.className = 'widget-card-text';
    fallbackText.textContent = widget.summary;
    frame.replaceWith(fallbackText);
    toggle.remove();
  }

  // Delegate text actions to the chat and acknowledge only the requesting control.
  async function handleTextAction({ event, value, request }) {
    if (!Number.isSafeInteger(request) || typeof value !== 'string' || value.length > 5000 || !value.trim()) return;
    const copy = event === 'copy';
    const completed = await (copy ? options.copy?.(value) : options.onDraft?.(value));
    const feedback = completed
      ? (copy ? label(options, 'copied', 'Copied') : label(options, 'draftInserted', 'Inserted into message'))
      : (copy ? label(options, 'copyFailed', 'Could not copy') : label(options, 'draftUnavailable', 'Message editor unavailable'));
    send('action-result', { request, label: feedback });
  }

  // Accept messages only from this widget's own trusted intermediary.
  function receive({ source, origin, data }) {
    if (source !== frame.contentWindow || origin !== 'null' || data?.kind !== FRAME_MESSAGE || data.channel !== channel) return;
    if (data.event === 'ready') {
      clearTimeout(readyTimeout);
      ready = true;
      sendTheme();
    }
    if (data.event === 'error') fallback();
    if (data.event === 'size' && Number.isFinite(data.height) && data.height >= 0) {
      reportedHeight = data.height;
      resize();
    }

    // Browser popups and clipboard writes use the active gesture in the conversation window.
    if (!ready || !card.isConnected || (navigator.userActivation && !navigator.userActivation.isActive)) return;
    if (data.event === 'open' && typeof data.value === 'string') openWidgetSource(data.value);
    if (data.event === 'copy' || data.event === 'draft') void handleTextAction(data);
  }

  toggle.addEventListener('click', () => {
    expanded = !expanded;
    toggle.textContent = expanded ? options.collapseLabel : options.expandLabel;
    toggle.setAttribute('aria-expanded', String(expanded));
    resize();
  });
  const sizeObserver = new ResizeObserver(([entry]) => {
    if (!card.isConnected) {
      disconnect();
    } else if (entry.contentRect.width !== observedWidth) {
      observedWidth = entry.contentRect.width;
      requestAnimationFrame(resize);
    }
  });
  const visibility = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    visibility.disconnect();
    window.addEventListener('message', receive);
    readyTimeout = setTimeout(fallback, 8000);
    frame.srcdoc = previewDocument(widget, options.previewHead, channel, credential);
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'style'] });
    const hostTheme = document.getElementById('aslm-host-theme');
    if (hostTheme) themeObserver.observe(hostTheme, { childList: true, characterData: true, subtree: true });
  }, { rootMargin: '120px' });
  sizeObserver.observe(host);
  visibility.observe(host);
  resize();
  return {
    // Keep an interactive session alive when an edit only changes its title or summary.
    update(next) {
      widget = next;
      title.textContent = next.title;
      title.hidden = !next.title;
      card.dataset.style = next.style === 'panel' || next.style === 'surface' ? next.style : 'inline';
      frame.title = next.title || next.summary;
      resize();
      if (fallbackText) fallbackText.textContent = next.summary;
    },
    dispose: disconnect
  };
}
