/**
 * tooltips.js — the UI's own tooltip for every element with a `title`.
 *
 * Every label's help text is its `title` attribute. The browser's native
 * tooltip for it appears only after a delay the page cannot change, and on some
 * Linux setups not at all, so this shows the same text in a styled box after
 * SHOW_DELAY_MS instead. While the box is up, the element's `title` is moved to
 * `data-tip`, so the native tooltip does not appear as well; it is put back when
 * the pointer leaves.
 *
 * Left to the browser: disabled controls (they receive no mouse events) and SVG
 * elements (the probe-trace graph draws its own tooltip).
 */
(() => {
  const SHOW_DELAY_MS = 200;
  let box = null;     // the tooltip element, created on first use
  let current = null; // the element whose text is shown or about to be
  let timer = null;

  function tipBox() {
    if (!box) {
      box = document.createElement('div');
      box.className = 'ui-tip';
      box.setAttribute('role', 'tooltip');
      document.body.appendChild(box);
    }
    return box;
  }

  function hide() {
    clearTimeout(timer);
    timer = null;
    if (current) {
      if (current.dataset.tip != null && !current.hasAttribute('title')) current.setAttribute('title', current.dataset.tip);
      delete current.dataset.tip;
      current = null;
    }
    if (box) box.style.display = 'none';
  }

  function show(el, text) {
    const b = tipBox();
    b.textContent = text;
    b.style.display = 'block';
    const r = el.getBoundingClientRect();
    const w = b.offsetWidth, h = b.offsetHeight, gap = 6;
    // Below the element, or above it when there is no room below; kept inside the window.
    let top = r.bottom + gap;
    if (top + h > window.innerHeight - 4) top = Math.max(4, r.top - h - gap);
    const left = Math.min(Math.max(4, r.left), window.innerWidth - w - 4);
    b.style.top = `${top}px`;
    b.style.left = `${left}px`;
  }

  document.addEventListener('mouseover', (e) => {
    if (current && current.contains(e.target)) return; // still inside the element shown
    const el = e.target.closest?.('[title]');
    if (!el || el instanceof SVGElement || el.disabled) return;
    const text = el.getAttribute('title');
    if (!text) return;
    hide();
    current = el;
    el.dataset.tip = text;
    el.removeAttribute('title');
    timer = setTimeout(() => { if (current === el && el.isConnected) show(el, text); }, SHOW_DELAY_MS);
  });

  document.addEventListener('mouseout', (e) => {
    if (current && !current.contains(e.relatedTarget)) hide();
  });
  // A click, a scroll or a re-render moves things; take the box down.
  document.addEventListener('mousedown', hide, true);
  document.addEventListener('scroll', hide, true);
  window.addEventListener('blur', hide);
  // Panels that refresh themselves (live views, polls) can replace the element
  // under the pointer, which then never sends a mouseout.
  setInterval(() => { if (current && !current.isConnected) hide(); }, 500);
})();
