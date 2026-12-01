const STORAGE_THEME_KEY = 'ser_labeling_theme';
const THEME_POLL_MS = 30000;

const themeState = {
  theme: 'dark',
  manualTheme: false,
  themeColors: null,
  lastThemeEtag: '',
  themeTimerId: null,
  themeInFlight: false,
  onAfterChange: null,
};

function readStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage errors in restricted environments.
  }
}

export function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function normalizeEtag(etag) {
  return String(etag || '')
    .trim()
    .replace(/^W\//i, '')
    .replace(/^"|"$/g, '');
}

function relativeLuminance(hex) {
  if (typeof hex !== 'string' || !/^#[0-9a-fA-F]{6}$/.test(hex)) return 0.5;
  const r = Number.parseInt(hex.slice(1, 3), 16) / 255;
  const g = Number.parseInt(hex.slice(3, 5), 16) / 255;
  const b = Number.parseInt(hex.slice(5, 7), 16) / 255;
  const toLinear = (c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * toLinear(r) + 0.7152 * toLinear(g) + 0.0722 * toLinear(b);
}

function mixHex(hexA, hexB, weightA) {
  const parse = (h) => [
    Number.parseInt(h.slice(1, 3), 16),
    Number.parseInt(h.slice(3, 5), 16),
    Number.parseInt(h.slice(5, 7), 16),
  ];
  const [r1, g1, b1] = parse(hexA);
  const [r2, g2, b2] = parse(hexB);
  const w = Math.max(0, Math.min(1, weightA));
  const toHex = (n) => Math.round(n).toString(16).padStart(2, '0');
  return `#${toHex(r1 * w + r2 * (1 - w))}${toHex(g1 * w + g2 * (1 - w))}${toHex(b1 * w + b2 * (1 - w))}`;
}

export function syncContrastSafePop() {
  const root = document.documentElement;
  const computedPrimary = getComputedStyle(root).getPropertyValue('--md-primary').trim();
  const computedInverse = getComputedStyle(root).getPropertyValue('--md-inverse-primary').trim();

  const primaryHex = /^#[0-9a-fA-F]{6}$/.test(themeState.themeColors?.primary || '')
    ? themeState.themeColors.primary
    : /^#[0-9a-fA-F]{6}$/.test(computedPrimary)
      ? computedPrimary
      : '#bfc5e8';

  const inverseHex = /^#[0-9a-fA-F]{6}$/.test(themeState.themeColors?.['inverse-primary'] || '')
    ? themeState.themeColors['inverse-primary']
    : /^#[0-9a-fA-F]{6}$/.test(computedInverse)
      ? computedInverse
      : '';

  const lum = relativeLuminance(primaryHex);
  let safeStroke = primaryHex;

  if (themeState.theme === 'light') {
    if (lum > 0.3) {
      if (inverseHex && relativeLuminance(inverseHex) <= 0.18) {
        safeStroke = inverseHex;
      } else {
        let w = 0.65;
        let candidate = mixHex(primaryHex, '#080808', w);
        while (relativeLuminance(candidate) > 0.18 && w > 0.1) {
          w -= 0.1;
          candidate = mixHex(primaryHex, '#080808', w);
        }
        safeStroke = candidate;
      }
    }
    root.style.setProperty('--pop', safeStroke);
    root.style.setProperty('--pop-ink', '#ffffff');
    root.style.setProperty('--pop-stroke', safeStroke);
    root.style.setProperty('--pop-text', safeStroke);
    return;
  }

  if (lum < 0.22) {
    if (inverseHex && relativeLuminance(inverseHex) >= 0.35) {
      safeStroke = inverseHex;
    } else {
      safeStroke = mixHex(primaryHex, '#ffffff', 0.52);
    }
  }

  root.style.removeProperty('--pop');
  root.style.removeProperty('--pop-ink');
  root.style.setProperty('--pop-stroke', safeStroke);
  root.style.setProperty('--pop-text', safeStroke);
}

function syncThemeIcons() {
  const isLight = themeState.theme === 'light';
  for (const sun of document.querySelectorAll('.theme-sun')) {
    sun.classList.toggle('hidden', isLight);
  }
  for (const moon of document.querySelectorAll('.theme-moon')) {
    moon.classList.toggle('hidden', !isLight);
  }
}

export function applyTheme(theme) {
  themeState.theme = theme === 'light' ? 'light' : 'dark';
  if (themeState.theme === 'light') {
    document.documentElement.dataset.theme = 'light';
  } else {
    document.documentElement.removeAttribute('data-theme');
  }
  syncThemeIcons();
  syncContrastSafePop();
}

export async function checkThemeUpdate() {
  if (themeState.themeInFlight) return;
  themeState.themeInFlight = true;
  try {
    const headers = {};
    if (themeState.lastThemeEtag) {
      headers['If-None-Match'] = themeState.lastThemeEtag;
    }
    const res = await fetch('/api/theme', {
      method: 'GET',
      headers,
      credentials: 'same-origin',
      cache: 'no-store',
    });
    if (res.status === 304 || !res.ok) return;

    const data = await res.json().catch(() => null);
    if (data?.colors && typeof data.colors === 'object') {
      themeState.themeColors = data.colors;
    }

    const headerEtag = res.headers.get('etag') || data?.etag || '';
    const cleanVersion = normalizeEtag(headerEtag);

    if (!themeState.manualTheme && (data?.mode === 'light' || data?.mode === 'dark')) {
      applyTheme(data.mode);
    } else {
      syncContrastSafePop();
    }

    if (headerEtag) {
      const hadPrevious = Boolean(themeState.lastThemeEtag);
      const changed = headerEtag !== themeState.lastThemeEtag;
      themeState.lastThemeEtag = headerEtag;
      const themeLink = document.getElementById('matugen-theme');
      if (hadPrevious && changed && themeLink && cleanVersion) {
        themeLink.href = `/api/theme.css?v=${encodeURIComponent(cleanVersion)}`;
        themeLink.addEventListener('load', () => syncContrastSafePop(), { once: true });
      }
    }
  } catch {
    // Keep existing tokens offline.
  } finally {
    themeState.themeInFlight = false;
  }
}

export function toggleTheme() {
  const next = themeState.theme === 'dark' ? 'light' : 'dark';
  themeState.manualTheme = true;
  writeStorage(STORAGE_THEME_KEY, next);

  const isMobile =
    typeof window.matchMedia === 'function' && window.matchMedia('(max-width: 760px)').matches;
  const canVt =
    typeof document.startViewTransition === 'function' && !prefersReducedMotion() && !isMobile;

  if (canVt) {
    document.documentElement.classList.add('theme-vt');
    const vt = document.startViewTransition(() => applyTheme(next));
    if (vt && vt.finished) {
      void vt.finished
        .catch(() => {})
        .finally(() => {
          document.documentElement.classList.remove('theme-vt');
          if (typeof themeState.onAfterChange === 'function') {
            themeState.onAfterChange();
          }
        });
      return;
    }
    document.documentElement.classList.remove('theme-vt');
  } else {
    applyTheme(next);
    if (typeof themeState.onAfterChange === 'function') {
      themeState.onAfterChange();
    }
  }
}

export function startThemeTimer() {
  stopThemeTimer();
  if (document.hidden) return;
  themeState.themeTimerId = window.setInterval(() => {
    if (!document.hidden) void checkThemeUpdate();
  }, THEME_POLL_MS);
}

export function stopThemeTimer() {
  if (themeState.themeTimerId !== null) {
    window.clearInterval(themeState.themeTimerId);
    themeState.themeTimerId = null;
  }
}

export function initTheme(onAfterChange) {
  themeState.onAfterChange = typeof onAfterChange === 'function' ? onAfterChange : null;
  const saved = readStorage(STORAGE_THEME_KEY);
  if (saved === 'light' || saved === 'dark') {
    themeState.manualTheme = true;
    applyTheme(saved);
  } else {
    applyTheme('dark');
  }
  void checkThemeUpdate();
  startThemeTimer();
}
