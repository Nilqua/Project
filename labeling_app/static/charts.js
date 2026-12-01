const SVG_NS = 'http://www.w3.org/2000/svg';

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      node.setAttribute(k, String(v));
    }
  }
  return node;
}

function htmlEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function ensureTooltip(containerEl) {
  let tip = containerEl.querySelector(':scope > .charttip');
  if (!tip) {
    tip = htmlEl('div', 'charttip hidden');
    tip.setAttribute('role', 'status');
    tip.setAttribute('aria-hidden', 'true');
    const titleEl = htmlEl('div', 'charttip__title');
    const rowsEl = htmlEl('div', 'charttip__rows');
    tip.append(titleEl, rowsEl);
    containerEl.appendChild(tip);
  }
  return tip;
}

function positionTooltip(containerEl, tipEl, clientX, clientY) {
  const rect = containerEl.getBoundingClientRect();
  const relX = clientX - rect.left;
  const relY = clientY - rect.top;
  const tipW = tipEl.offsetWidth || 136;
  const tipH = tipEl.offsetHeight || 52;

  let tx = relX + 14;
  if (tx + tipW > rect.width - 8) {
    tx = relX - tipW - 14;
  }
  tx = Math.max(6, Math.min(rect.width - tipW - 6, tx));

  let ty = relY - tipH - 10;
  if (ty < 6) {
    ty = relY + 14;
  }
  ty = Math.max(6, Math.min(rect.height - tipH - 6, ty));

  tipEl.style.transform = `translate3d(${Math.round(tx)}px, ${Math.round(ty)}px, 0)`;
}

/**
 * Pure SVG Capsule Bar Chart (trackless rx=8 vertical bars over dashed gridlines).
 * Highest or marked active bar uses --pop; others stay muted monochrome.
 */
export function renderCapsuleBarChart(containerEl, config) {
  if (!containerEl) return;

  const {
    items = [],
    height = 220,
    animateBars = true,
    emptyText = 'ยังไม่มีข้อมูลการติดป้ายกำกับ',
    ariaLabel = 'Class distribution chart',
  } = config || {};

  if (!Array.isArray(items) || items.length === 0) {
    containerEl.replaceChildren(htmlEl('div', 'chart-empty', emptyText));
    return;
  }

  const w = Math.max(400, items.length * 64 + 68);
  const h = height;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  let maxV = 0;
  for (const item of items) {
    const v = Number(item.value);
    if (Number.isFinite(v) && v > maxV) maxV = v;
  }
  const effectiveMax = maxV > 0 ? Math.ceil(maxV * 1.15) : 4;

  const svg = svgEl('svg', {
    class: 'capsule-svg',
    viewBox: `0 0 ${w} ${h}`,
    preserveAspectRatio: 'xMidYMid meet',
    role: 'img',
    'aria-label': ariaLabel,
  });

  // 2 horizontal dashed gridlines + base line
  for (let i = 0; i <= 2; i += 1) {
    const ratio = i / 2;
    const val = Math.round(effectiveMax * (1 - ratio));
    const y = padT + ratio * plotH;
    svg.appendChild(
      svgEl('line', {
        x1: padL,
        y1: y.toFixed(1),
        x2: w - padR,
        y2: y.toFixed(1),
        class: i === 2 ? 'chart-grid-base' : 'chart-grid-line',
      }),
    );
    const lbl = svgEl('text', {
      x: padL - 8,
      y: (y + 3.5).toFixed(1),
      'text-anchor': 'end',
      class: 'chart-axis-text tnum',
    });
    lbl.textContent = String(val);
    svg.appendChild(lbl);
  }

  const step = plotW / items.length;
  const barW = Math.min(34, Math.max(16, step * 0.5));
  const rx = Math.min(8, barW / 2);

  const barGroups = [];
  items.forEach((item, idx) => {
    const cx = padL + step * idx + step / 2;
    const x = cx - barW / 2;
    const val = Math.max(0, Number(item.value) || 0);
    const barH = maxV > 0 ? Math.max(val > 0 ? 8 : 3, (val / effectiveMax) * plotH) : 3;
    const y = padT + plotH - barH;

    const g = svgEl('g', {
      class: 'capsule-col',
      tabindex: '0',
      'data-idx': String(idx),
    });

    const fill = svgEl('rect', {
      x: x.toFixed(1),
      y: y.toFixed(1),
      width: barW.toFixed(1),
      height: barH.toFixed(1),
      rx: rx.toFixed(1),
      class: item.active ? 'capsule-bar is-active' : 'capsule-bar',
    });

    if (animateBars && !prefersReducedMotion()) {
      fill.classList.add('is-rising');
      fill.style.animationDelay = `${Math.min(idx * 28, 200)}ms`;
    }

    g.appendChild(fill);

    // Value label above bar
    if (val > 0) {
      const valText = svgEl('text', {
        x: cx.toFixed(1),
        y: Math.max(11, y - 6).toFixed(1),
        'text-anchor': 'middle',
        class: item.active ? 'chart-axis-text is-active tnum' : 'chart-axis-text tnum',
      });
      valText.textContent = String(val);
      g.appendChild(valText);
    }

    // Hit overlay
    g.appendChild(
      svgEl('rect', {
        x: (padL + step * idx).toFixed(1),
        y: padT,
        width: step.toFixed(1),
        height: plotH,
        fill: 'transparent',
      }),
    );

    const xText = svgEl('text', {
      x: cx.toFixed(1),
      y: h - 10,
      'text-anchor': 'middle',
      class: item.active ? 'chart-axis-text is-active' : 'chart-axis-text',
    });
    xText.textContent = item.label || '';
    g.appendChild(xText);

    svg.appendChild(g);
    barGroups.push({ g, item });
  });

  containerEl.replaceChildren(svg);
  const tipEl = ensureTooltip(containerEl);

  const showTip = (item, clientX, clientY) => {
    const titleEl = tipEl.querySelector('.charttip__title');
    const rowsEl = tipEl.querySelector('.charttip__rows');
    titleEl.textContent = item.tooltipTitle || item.label || '';

    const rows = [];
    const r1 = htmlEl('div', 'charttip__row');
    r1.append(
      htmlEl('span', item.active ? 'charttip__key is-primary' : 'charttip__key', 'Count'),
      htmlEl('span', 'charttip__val tnum', String(item.value ?? 0)),
    );
    rows.push(r1);

    if (item.pctText) {
      const r2 = htmlEl('div', 'charttip__row');
      r2.append(
        htmlEl('span', 'charttip__key', 'Share'),
        htmlEl('span', 'charttip__val tnum', item.pctText),
      );
      rows.push(r2);
    }

    rowsEl.replaceChildren(...rows);
    tipEl.classList.remove('hidden');
    positionTooltip(containerEl, tipEl, clientX, clientY);
  };

  const hideTip = () => {
    tipEl.classList.add('hidden');
  };

  for (const { g, item } of barGroups) {
    g.addEventListener('pointerenter', (ev) => showTip(item, ev.clientX, ev.clientY));
    g.addEventListener('pointermove', (ev) => showTip(item, ev.clientX, ev.clientY));
    g.addEventListener('pointerleave', hideTip);
    g.addEventListener('focus', () => {
      const r = g.getBoundingClientRect();
      showTip(item, r.left + r.width / 2, r.top + r.height / 2);
    });
    g.addEventListener('blur', hideTip);
  }
}
