// Copyright NEXTGGTECH. Elastic License 2.0.

// Listen before generated scripts run and keep the action credential out of the preview DOM.
export function installWidgetActions(channel, credential, rootId) {
  document.currentScript.remove();
  const notify = window.parent.postMessage.bind(window.parent);
  const pending = new Map();
  let sequence = 0;

  // Forward a single action selected by a real click on an anchor or an explicit text button.
  function activate(event) {
    if (event.button > 1 || !(event.target instanceof Element)) return;
    const root = document.getElementById(rootId);
    const link = event.target.closest('a[href]');
    if (link) {
      const href = link.getAttribute('href').trim();
      event.preventDefault();
      if (href.startsWith('#')) {
        // A srcdoc document inherits the host's base URL, so keep its fragment navigation local.
        if (event.isTrusted) document.getElementById(href.slice(1))?.scrollIntoView({ block: 'nearest' });
      } else if (event.isTrusted && /^(?:https?:)?\/\//i.test(href)) {
        event.stopImmediatePropagation();
        const value = href.startsWith('//') ? 'https:' + href : href;
        notify({ kind: 'aslm:custom-widget', channel, credential, event: 'open', value }, '*');
      }
      return;
    }

    // Text actions reference an explicit field in this widget and operate on its current value.
    if (!event.isTrusted || event.type !== 'click' || event.defaultPrevented) return;
    const button = event.target.closest('button[data-aslm-copy], button[data-aslm-draft]');
    if (!button || !root?.contains(button) || button.matches(':disabled,[aria-disabled="true"]')) return;
    const action = button.hasAttribute('data-aslm-copy') ? 'copy' : 'draft';
    const field = document.getElementById(button.getAttribute('data-aslm-' + action));
    if (!field || !root.contains(field) || !field.matches('textarea, input[type="text"], output, pre, code')) return;
    event.preventDefault();
    const value = field.matches('pre, code') ? field.textContent : field.value;
    if (!value?.trim() || value.length > 5000) return;
    const request = ++sequence;
    pending.set(request, button);
    setTimeout(() => pending.delete(request), 3000);
    notify({ kind: 'aslm:custom-widget', channel, credential, event: action, request, value }, '*');
  }

  // Place feedback beside the action, reusing an authored live region when the widget provides one.
  function acknowledge({ source, data }) {
    if (source !== window.parent || data?.kind !== 'aslm:custom-widget' || data.channel !== channel
        || data.event !== 'action-result' || typeof data.label !== 'string') return;
    const button = pending.get(data.request);
    pending.delete(data.request);
    if (!button?.isConnected) return;
    const statusId = button.getAttribute('data-aslm-status');
    let status = statusId ? document.getElementById(statusId) : null;
    if (!status || !document.getElementById(rootId)?.contains(status)) {
      status = button.nextElementSibling;
      if (!status?.classList.contains('aslm-action-status')) {
        status = document.createElement('span');
        status.className = 'aslm-action-status';
        status.setAttribute('role', 'status');
        button.after(status);
      }
    }
    status.textContent = data.label;
  }

  window.addEventListener('click', activate, true);
  window.addEventListener('auxclick', activate, true);
  window.addEventListener('message', acknowledge);
}
