// Copyright NEXTGGTECH. Elastic License 2.0.

// Scroll a clipped select label only while its button is hovered.
export function initSelectLabelUi() {
  const pixelsPerSecond = 40;
  const endPauseMs = 2000;
  let label = null;
  let animation = null;
  let previousShift = 0;
  let previousText = '';
  let pointerX = 0;
  let pointerY = 0;
  const sizeObserver = new ResizeObserver(updateAnimation);
  const contentObserver = new MutationObserver(refreshHoveredLabel);

  // Find the visible label for a point inside a select trigger or option.
  function findLabel(target) {
    return target?.closest('button')?.querySelector(':scope > .select-label') || null;
  }

  // Keep the hovered row in sync when a select rerenders under a stationary pointer.
  function refreshHoveredLabel() {
    const nextLabel = findLabel(document.elementFromPoint(pointerX, pointerY));
    if (nextLabel === label) {
      updateAnimation();
    } else {
      setHoveredLabel(nextLabel);
    }
  }

  // Measure the available label space and loop with a pause at the end.
  function updateAnimation() {
    if (!label?.clientWidth) {
      setHoveredLabel(null);
      return;
    }

    const text = label.firstElementChild;
    const distance = Math.max(0, text.scrollWidth - label.clientWidth);
    const shift = getComputedStyle(label).direction === 'rtl' ? distance : -distance;
    if (shift === previousShift && text.textContent === previousText) {
      return;
    }
    previousShift = shift;
    previousText = text.textContent;

    animation?.cancel();
    animation = null;
    label.classList.toggle('is-scrolling', distance > 0);
    if (distance > 0) {
      const travelMs = distance * 1000 / pixelsPerSecond;
      const duration = travelMs + endPauseMs;
      const end = `translateX(${shift}px)`;
      animation = text.animate([
        { transform: 'translateX(0)' },
        { transform: end, offset: travelMs / duration },
        { transform: end }
      ], { duration, iterations: Infinity });
    }
  }

  // Reset the previous label and track changes only on the newly hovered label.
  function setHoveredLabel(nextLabel) {
    if (nextLabel === label) {
      return;
    }

    animation?.cancel();
    animation = null;
    sizeObserver.disconnect();
    contentObserver.disconnect();
    label?.classList.remove('is-scrolling');
    label = nextLabel;
    previousShift = 0;
    previousText = '';

    if (label) {
      sizeObserver.observe(label);
      const root = label.closest('[role="listbox"], [role="menu"]') || label.parentElement.parentElement;
      contentObserver.observe(root, { childList: true, characterData: true, subtree: true });
      updateAnimation();
    }
  }

  // Include the entire trigger or option, including its icons, in the hover area.
  document.addEventListener('pointerover', function onSelectPointerOver(event) {
    if (event.pointerType !== 'touch') {
      pointerX = event.clientX;
      pointerY = event.clientY;
      setHoveredLabel(findLabel(event.target));
    }
  });

  // Remember the current point within the button for list and label updates.
  document.addEventListener('pointermove', function onSelectPointerMove(event) {
    if (label && event.pointerType !== 'touch') {
      pointerX = event.clientX;
      pointerY = event.clientY;
    }
  });

  // Restore the ellipsis immediately when the pointer leaves the button.
  document.addEventListener('pointerout', function onSelectPointerOut(event) {
    const button = label?.parentElement;
    if (event.pointerType !== 'touch' && button?.contains(event.target) && !button.contains(event.relatedTarget)) {
      setHoveredLabel(null);
    }
  });
}
