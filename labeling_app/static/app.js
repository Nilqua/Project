import { initTheme, toggleTheme, checkThemeUpdate, startThemeTimer, stopThemeTimer, prefersReducedMotion } from './theme.js';
import { renderCapsuleBarChart } from './charts.js';

const EMOTIONS = [
  { key: 'Angry', th: 'โกรธ', hotkey: '1' },
  { key: 'Frustrated', th: 'หงุดหงิด', hotkey: '2' },
  { key: 'Sad', th: 'เศร้า', hotkey: '3' },
  { key: 'Neutral', th: 'ปกติ', hotkey: '4' },
  { key: 'Happy', th: 'สุข', hotkey: '5' },
  { key: 'Unclear', th: 'ไม่แน่ใจ/เสียงเสีย', hotkey: '6' },
];

const IQ_LEVELS = [
  { score: 5, en: '5 · Satisfied', th: 'พึงพอใจมาก การสื่อสารราบรื่นและช่วยเหลือได้ครบถ้วน' },
  { score: 4, en: '4 · Slightly Unsatisfied', th: 'ไม่พอใจเล็กน้อย มีจุดติดขัดเล็กน้อยแต่ยอมรับได้' },
  { score: 3, en: '3 · Unsatisfied', th: 'ไม่พอใจ การแก้ปัญหาหรือการตอบสนองยังไม่ดีพอ' },
  { score: 2, en: '2 · Strongly Unsatisfied', th: 'ไม่พอใจมาก ลูกค้าแสดงความหงุดหงิดหรือผิดหวังชัดเจน' },
  { score: 1, en: '1 · Extremely Unsatisfied', th: 'ไม่พอใจอย่างยิ่ง บทสนทนาล้มเหลวหรือตึงเครียดรุนแรง' },
];

const RESOLUTIONS = [
  { value: 'Resolved', label: 'Resolved · แก้ไขสำเร็จ' },
  { value: 'Unresolved', label: 'Unresolved · ยังไม่คลี่คลาย' },
  { value: 'Needs Further Action', label: 'Needs Further Action · ติดตามต่อ' },
];

const state = {
  user: null,
  activeView: 'calls',
  calls: [],
  callsFilter: 'all',
  currentCallId: null,
  currentCallData: null,
  currentIndex: 0,
  transcriptOpen: false,
  drawerOpen: false,
  maxPlayedTime: 0,
  lastAudioTime: 0,
  audioEnded: false,
  saveInFlight: false,
  ratingCallId: null,
  ratingIq: 5,
  ratingResolution: 'Resolved',
  adminOverview: null,
  distMode: 'majority',
  lastIssuedCode: '',
  pendingDeleteUser: null,
};

const segThumbControllers = [];

const dom = {
  loginGate: document.getElementById('login-gate'),
  loginForm: document.getElementById('login-form'),
  loginCodeInput: document.getElementById('login-code-input'),
  loginError: document.getElementById('login-error'),
  btnLoginSubmit: document.getElementById('btn-login-submit'),
  btnLoginTheme: document.getElementById('btn-login-theme'),

  appShell: document.getElementById('app-shell'),
  topbarUserName: document.getElementById('topbar-user-name'),
  topbarUserHint: document.getElementById('topbar-user-hint'),
  topNav: document.getElementById('top-nav'),
  topNavAdmin: document.getElementById('top-nav-admin'),
  navCallsBadge: document.getElementById('nav-calls-badge'),
  mobileNav: document.getElementById('mobile-nav'),
  mobileNavAdmin: document.getElementById('mobile-nav-admin'),
  btnCalibration: document.getElementById('btn-calibration'),
  btnTheme: document.getElementById('btn-theme'),
  btnLogout: document.getElementById('btn-logout'),

  views: {
    calls: document.getElementById('view-calls'),
    label: document.getElementById('view-label'),
    admin: document.getElementById('view-admin'),
  },

  // Calls view
  callsSubtitle: document.getElementById('calls-subtitle'),
  callsFilterSeg: document.getElementById('calls-filter-seg'),
  kpiCallsVal: document.getElementById('kpi-calls-val'),
  kpiCallsPct: document.getElementById('kpi-calls-pct'),
  kpiCallsSub: document.getElementById('kpi-calls-sub'),
  kpiTurnsVal: document.getElementById('kpi-turns-val'),
  kpiTurnsSub: document.getElementById('kpi-turns-sub'),
  kpiRemainingVal: document.getElementById('kpi-remaining-val'),
  kpiRemainingSub: document.getElementById('kpi-remaining-sub'),
  kpiUserVal: document.getElementById('kpi-user-val'),
  kpiRolePill: document.getElementById('kpi-role-pill'),
  kpiUserSub: document.getElementById('kpi-user-sub'),
  callsGrid: document.getElementById('calls-grid'),
  callsEmpty: document.getElementById('calls-empty'),

  // Label view
  headingLabel: document.getElementById('heading-label'),
  labelCallSubtitle: document.getElementById('label-call-subtitle'),
  btnBackCalls: document.getElementById('btn-back-calls'),
  btnEmptyGoCalls: document.getElementById('btn-empty-go-calls'),
  btnToggleDrawer: document.getElementById('btn-toggle-drawer'),
  drawerCountBadge: document.getElementById('drawer-count-badge'),
  btnOpenRating: document.getElementById('btn-open-rating'),
  labelEmptyState: document.getElementById('label-empty-state'),
  labelWorkspace: document.getElementById('label-workspace'),
  turnCounterPill: document.getElementById('turn-counter-pill'),
  turnSpeakerBadge: document.getElementById('turn-speaker-badge'),
  turnTimePill: document.getElementById('turn-time-pill'),
  turnSavedBadge: document.getElementById('turn-saved-badge'),
  prevTurnBox: document.getElementById('prev-turn-box'),
  prevTurnMeta: document.getElementById('prev-turn-meta'),
  btnPlayPrev: document.getElementById('btn-play-prev'),
  prevAudio: document.getElementById('prev-audio'),
  turnAudio: document.getElementById('turn-audio'),
  qualityGuardBox: document.getElementById('quality-guard-box'),
  guardStatusText: document.getElementById('guard-status-text'),
  guardPctText: document.getElementById('guard-pct-text'),
  guardMeterFill: document.getElementById('guard-meter-fill'),
  btnToggleTranscript: document.getElementById('btn-toggle-transcript'),
  transcriptBox: document.getElementById('transcript-box'),
  transcriptText: document.getElementById('transcript-text'),
  emotionGrid: document.getElementById('emotion-grid'),
  btnPrevTurn: document.getElementById('btn-prev-turn'),
  btnNextTurn: document.getElementById('btn-next-turn'),
  btnNextTurnLabel: document.getElementById('btn-next-turn-label'),
  segmentDrawer: document.getElementById('segment-drawer'),
  btnCloseDrawer: document.getElementById('btn-close-drawer'),
  timelineSubtitle: document.getElementById('timeline-subtitle'),
  segmentTimelineList: document.getElementById('segment-timeline-list'),

  // Admin view
  adminKappaVal: document.getElementById('admin-kappa-val'),
  adminKappaPill: document.getElementById('admin-kappa-pill'),
  adminKappaSub: document.getElementById('admin-kappa-sub'),
  adminIccIqVal: document.getElementById('admin-icc-iq-val'),
  adminIccSub: document.getElementById('admin-icc-sub'),
  adminAlphaVal: document.getElementById('admin-alpha-val'),
  adminAlphaSub: document.getElementById('admin-alpha-sub'),
  adminTotalVal: document.getElementById('admin-total-val'),
  adminTotalSub: document.getElementById('admin-total-sub'),
  adminDistSeg: document.getElementById('admin-dist-seg'),
  adminDistSub: document.getElementById('admin-dist-sub'),
  adminDistChart: document.getElementById('admin-dist-chart'),
  createUserForm: document.getElementById('create-user-form'),
  newUserName: document.getElementById('new-user-name'),
  newUserRole: document.getElementById('new-user-role'),
  createUserError: document.getElementById('create-user-error'),
  btnCreateUser: document.getElementById('btn-create-user'),
  createdCodeBox: document.getElementById('created-code-box'),
  createdCodeTitle: document.getElementById('created-code-title'),
  createdCodeValue: document.getElementById('created-code-value'),
  btnCopyCode: document.getElementById('btn-copy-code'),
  btnCopyInvite: document.getElementById('btn-copy-invite'),
  adminUsersList: document.getElementById('admin-users-list'),
  adminTiesSub: document.getElementById('admin-ties-sub'),
  adminTiesList: document.getElementById('admin-ties-list'),

  // Modals & Toasts
  calibrationModal: document.getElementById('calibration-modal'),
  btnCalibrationClose: document.getElementById('btn-calibration-close'),
  btnCalibrationOk: document.getElementById('btn-calibration-ok'),
  ratingModal: document.getElementById('rating-modal'),
  ratingModalSub: document.getElementById('rating-modal-sub'),
  btnRatingClose: document.getElementById('btn-rating-close'),
  btnRatingCancel: document.getElementById('btn-rating-cancel'),
  ratingForm: document.getElementById('rating-form'),
  iqOptions: document.getElementById('iq-options'),
  ratingEmpathy: document.getElementById('rating-empathy'),
  ratingEmpathyVal: document.getElementById('rating-empathy-val'),
  ratingEngagement: document.getElementById('rating-engagement'),
  ratingEngagementVal: document.getElementById('rating-engagement-val'),
  ratingCsat: document.getElementById('rating-csat'),
  ratingCsatVal: document.getElementById('rating-csat-val'),
  resolutionOptions: document.getElementById('resolution-options'),
  ratingNote: document.getElementById('rating-note'),
  ratingError: document.getElementById('rating-error'),
  btnRatingSave: document.getElementById('btn-rating-save'),
  deleteUserModal: document.getElementById('delete-user-modal'),
  deleteUserDesc: document.getElementById('delete-user-desc'),
  deleteUserImpact: document.getElementById('delete-user-impact'),
  deleteUserError: document.getElementById('delete-user-error'),
  btnDeleteUserClose: document.getElementById('btn-delete-user-close'),
  btnDeleteUserCancel: document.getElementById('btn-delete-user-cancel'),
  btnDeleteUserConfirm: document.getElementById('btn-delete-user-confirm'),
  toastList: document.getElementById('toast-list'),
};

/* --------------------------------------------------------------------------
   DOM & Formatting Helpers (Zero innerHTML, zero inline style attributes)
   -------------------------------------------------------------------------- */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function showToast(message, tone = 'neutral', durationMs = 3600) {
  if (!dom.toastList) return;
  const item = el('div', 'toast-item', message);
  if (tone === 'error') item.classList.add('is-error');
  if (tone === 'success') item.classList.add('is-success');
  item.setAttribute('role', tone === 'error' ? 'alert' : 'status');
  dom.toastList.appendChild(item);
  window.setTimeout(() => item.remove(), durationMs);
}

function formatSec(secVal) {
  const s = Math.max(0, Number(secVal) || 0);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
}

function formatDurationShort(secVal) {
  const total = Math.max(0, Math.round(Number(secVal) || 0));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return mins > 0 ? `${mins}m ${String(secs).padStart(2, '0')}s` : `${secs}s`;
}

function formatMetric(val, digits = 3) {
  if (typeof val !== 'number' || !Number.isFinite(val)) return '--';
  return val.toFixed(digits);
}

function getSegmentEmotion(seg) {
  if (!seg) return null;
  if (typeof seg.label === 'string' && seg.label) return seg.label;
  if (seg.label && typeof seg.label === 'object' && seg.label.emotion) return seg.label.emotion;
  if (typeof seg.emotion === 'string' && seg.emotion) return seg.emotion;
  return null;
}

function getEmotionMeta(key) {
  return EMOTIONS.find((e) => e.key === key) || null;
}

function formatEmotionLabel(key) {
  const meta = getEmotionMeta(key);
  return meta ? `${meta.en || meta.key} (${meta.th})` : String(key || '');
}

function speakerDisplay(speaker) {
  return speaker === 'Agent' ? 'พนักงาน (Agent)' : 'ลูกค้า (Customer)';
}

function applyScaleX(fillEl, ratio) {
  if (!fillEl) return;
  const clamped = Math.max(0, Math.min(1, Number(ratio) || 0));
  fillEl.style.transform = `scaleX(${clamped.toFixed(4)})`;
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    credentials: 'same-origin',
    cache: 'no-store',
    ...opts,
    headers: {
      ...(opts.body ? { 'Content-Type': 'application/json' } : {}),
      ...(opts.headers || {}),
    },
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const msg = data?.detail || data?.error || `HTTP ${res.status}`;
    const err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    err.status = res.status;
    throw err;
  }
  return data;
}

async function copyText(text, okMsg) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(okMsg, 'success');
  } catch {
    showToast('คัดลอกไม่สำเร็จ กรุณาคัดลอกด้วยตนเอง', 'error');
  }
}

/* --------------------------------------------------------------------------
   Sliding .seg__thumb & Magnetic Pointer Pull
   -------------------------------------------------------------------------- */
function attachSegThumb(segEl) {
  if (!segEl) return null;
  const thumb = segEl.querySelector('.seg__thumb, .mobile-nav__thumb');
  if (!thumb) return null;

  const update = () => {
    const active = segEl.querySelector('.seg__btn.is-active, .mobile-nav__btn.is-active');
    if (!active || active.offsetParent === null) {
      thumb.classList.add('is-hidden');
      return;
    }
    const segRect = segEl.getBoundingClientRect();
    const btnRect = active.getBoundingClientRect();
    let x = active.offsetLeft;
    let w = active.offsetWidth;
    if (btnRect.width > 0 && segRect.width > 0) {
      x = btnRect.left - segRect.left - segEl.clientLeft;
      w = btnRect.width;
    }
    if (w <= 0) {
      thumb.classList.add('is-hidden');
      return;
    }
    thumb.classList.remove('is-hidden');
    thumb.style.left = `${x.toFixed(2)}px`;
    thumb.style.width = `${w.toFixed(2)}px`;
  };

  if (typeof ResizeObserver === 'function') {
    const ro = new ResizeObserver(() => update());
    ro.observe(segEl);
    for (const btn of segEl.querySelectorAll('.seg__btn, .mobile-nav__btn')) {
      ro.observe(btn);
    }
  }
  update();

  const ctrl = { segEl, update };
  segThumbControllers.push(ctrl);
  return ctrl;
}

function updateAllSegThumbsSync() {
  for (const ctrl of segThumbControllers) {
    ctrl.update();
  }
}

function updateAllSegThumbs() {
  updateAllSegThumbsSync();
  window.requestAnimationFrame(updateAllSegThumbsSync);
}

function initMagneticButtons() {
  if (prefersReducedMotion()) return;
  if (typeof window.matchMedia === 'function' && !window.matchMedia('(pointer: fine)').matches) {
    return;
  }
  for (const btn of document.querySelectorAll('.magnetic')) {
    btn.addEventListener('pointermove', (ev) => {
      const rect = btn.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dx = ev.clientX - (rect.left + rect.width / 2);
      const dy = ev.clientY - (rect.top + rect.height / 2);
      const tx = Math.max(-4, Math.min(4, dx * 0.16));
      const ty = Math.max(-4, Math.min(4, dy * 0.16));
      btn.style.transform = `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0)`;
    });
    const reset = () => {
      btn.style.transform = '';
    };
    btn.addEventListener('pointerleave', reset);
    btn.addEventListener('blur', reset);
  }
}

/* --------------------------------------------------------------------------
   SPA Router (Desktop View Transitions isolated to .main-container)
   -------------------------------------------------------------------------- */
function switchView(nextView, { skipTransition = false } = {}) {
  if (nextView === 'admin' && state.user?.role !== 'admin') {
    nextView = 'calls';
  }
  if (!dom.views[nextView]) return;

  const isMobile =
    typeof window.matchMedia === 'function' && window.matchMedia('(max-width: 760px)').matches;
  const changed = state.activeView !== nextView;

  const applyViewDom = () => {
    state.activeView = nextView;
    for (const [key, pane] of Object.entries(dom.views)) {
      pane.classList.toggle('hidden', key !== nextView);
    }

    const syncNavButtons = (rootEl) => {
      if (!rootEl) return;
      for (const btn of rootEl.querySelectorAll('[data-view]')) {
        const isMatch = btn.getAttribute('data-view') === nextView;
        btn.classList.toggle('is-active', isMatch);
        if (isMatch) btn.setAttribute('aria-current', 'page');
        else btn.removeAttribute('aria-current');
      }
    };
    syncNavButtons(dom.topNav);
    syncNavButtons(dom.mobileNav);
    updateAllSegThumbsSync();
  };

  if (!skipTransition && changed && !isMobile && typeof document.startViewTransition === 'function' && !prefersReducedMotion()) {
    const vt = document.startViewTransition(() => applyViewDom());
    if (vt && vt.finished) {
      void vt.finished.catch(() => {}).finally(() => updateAllSegThumbs());
    }
  } else {
    applyViewDom();
    if (changed && !skipTransition) {
      if (isMobile && window.scrollY > 40) {
        window.scrollTo({ top: 0, behavior: 'instant' });
      }
      const pane = dom.views[nextView];
      if (pane && !prefersReducedMotion()) {
        pane.classList.remove('is-entering');
        void pane.offsetWidth;
        pane.classList.add('is-entering');
        pane.addEventListener('animationend', () => pane.classList.remove('is-entering'), { once: true });
      }
    }
  }

  if (nextView === 'calls') {
    void loadCalls();
  } else if (nextView === 'admin' && state.user?.role === 'admin') {
    void loadAdminOverview();
  }
}

/* --------------------------------------------------------------------------
   Auth & Session Management
   -------------------------------------------------------------------------- */
function stripCodeQueryParam() {
  const url = new URL(window.location.href);
  if (url.searchParams.has('code')) {
    url.searchParams.delete('code');
    const clean = `${url.pathname}${url.searchParams.toString() ? `?${url.searchParams.toString()}` : ''}${url.hash}`;
    window.history.replaceState({}, '', clean);
  }
}

function applyAuthenticatedUser(user) {
  state.user = user;
  const isAdmin = user?.role === 'admin';

  dom.loginGate.classList.add('hidden');
  dom.appShell.classList.remove('hidden');

  dom.topbarUserName.textContent = user.display_name || '--';
  dom.topbarUserHint.textContent = user.code_hint || '--';

  dom.topNavAdmin.classList.toggle('hidden', !isAdmin);
  dom.mobileNavAdmin.classList.toggle('hidden', !isAdmin);
  dom.mobileNav.classList.toggle('has-admin', isAdmin);

  stripCodeQueryParam();
  updateAllSegThumbs();
  switchView('calls', { skipTransition: true });
}

function showLoginGate() {
  state.user = null;
  state.calls = [];
  state.currentCallId = null;
  state.currentCallData = null;
  dom.turnAudio.pause();
  dom.prevAudio.pause();

  dom.appShell.classList.add('hidden');
  dom.loginGate.classList.remove('hidden');

  const params = new URLSearchParams(window.location.search);
  const prefill = params.get('code');
  if (prefill && !dom.loginCodeInput.value) {
    dom.loginCodeInput.value = prefill.trim().toUpperCase();
  }
}

async function handleLoginSubmit(ev) {
  ev.preventDefault();
  dom.loginError.classList.add('hidden');
  const code = dom.loginCodeInput.value.trim().toUpperCase();
  if (!code) {
    dom.loginError.textContent = 'กรุณากรอก Access Code';
    dom.loginError.classList.remove('hidden');
    dom.loginCodeInput.focus();
    return;
  }

  dom.btnLoginSubmit.disabled = true;
  try {
    const data = await apiJson('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ code }),
    });
    if (data?.user) {
      dom.loginCodeInput.value = '';
      applyAuthenticatedUser(data.user);
      showToast(`ยินดีต้อนรับ ${data.user.display_name}`, 'success');
    }
  } catch (err) {
    dom.loginError.textContent = err.status === 429
      ? 'พยายามเข้าสู่ระบบผิดพลาดหลายครั้ง กรุณารอสักครู่แล้วลองใหม่'
      : err.message || 'Access Code ไม่ถูกต้องหรือถูกปิดใช้งาน';
    dom.loginError.classList.remove('hidden');
  } finally {
    dom.btnLoginSubmit.disabled = false;
  }
}

async function handleLogout() {
  try {
    await apiJson('/api/auth/logout', { method: 'POST' });
  } catch {
    // Clear UI regardless
  }
  showLoginGate();
  showToast('ออกจากระบบแล้ว');
}

/* --------------------------------------------------------------------------
   Calls Dashboard
   -------------------------------------------------------------------------- */
function renderCallsDashboard() {
  const calls = Array.isArray(state.calls) ? state.calls : [];
  let completedCalls = 0;
  let ratedCalls = 0;
  let labeledTurns = 0;
  let totalTurns = 0;

  for (const c of calls) {
    const tot = Number(c.total_segments) || 0;
    const lab = Number(c.labeled_count) || 0;
    totalTurns += tot;
    labeledTurns += Math.min(tot, lab);
    if (tot > 0 && lab >= tot) completedCalls += 1;
    if (c.rated) ratedCalls += 1;
  }

  const totalCalls = calls.length;
  const remaining = Math.max(0, totalTurns - labeledTurns);
  const callsPct = totalCalls > 0 ? Math.round((completedCalls / totalCalls) * 100) : 0;
  const turnsPct = totalTurns > 0 ? Math.round((labeledTurns / totalTurns) * 100) : 0;

  dom.navCallsBadge.textContent = `${completedCalls}/${totalCalls}`;
  dom.kpiCallsVal.textContent = `${completedCalls} / ${totalCalls}`;
  dom.kpiCallsPct.textContent = `${callsPct}%`;
  dom.kpiCallsSub.textContent = `ประเมินท้ายสายแล้ว ${ratedCalls}/${totalCalls} สาย`;
  dom.kpiTurnsVal.textContent = `${labeledTurns} / ${totalTurns}`;
  dom.kpiTurnsSub.textContent = `คิดเป็น ${turnsPct}% ของท่อนเสียงทั้งหมด`;
  dom.kpiRemainingVal.textContent = String(remaining);
  dom.kpiRemainingSub.textContent = remaining === 0 && totalTurns > 0 ? 'ติดป้ายครบทุกท่อนแล้ว' : 'ท่อนเสียงที่รอติดป้าย';

  if (state.user) {
    dom.kpiUserVal.textContent = state.user.display_name || '--';
    dom.kpiRolePill.textContent = state.user.role || 'annotator';
    dom.kpiUserSub.textContent = state.user.code_hint || '--';
  }

  const filtered = calls.filter((c) => {
    const tot = Number(c.total_segments) || 0;
    const lab = Number(c.labeled_count) || 0;
    const isDone = tot > 0 && lab >= tot;
    if (state.callsFilter === 'done') return isDone;
    if (state.callsFilter === 'pending') return !isDone;
    return true;
  });

  if (filtered.length === 0) {
    dom.callsGrid.replaceChildren();
    dom.callsEmpty.classList.remove('hidden');
    return;
  }

  dom.callsEmpty.classList.add('hidden');
  const cards = filtered.map((c) => {
    const tot = Number(c.total_segments) || 0;
    const lab = Math.min(tot, Number(c.labeled_count) || 0);
    const isDone = tot > 0 && lab >= tot;
    const isStarted = lab > 0 && !isDone;

    const card = el('article', isDone ? 'call-card is-done' : 'call-card');

    const top = el('div', 'call-card__top');
    const head = el('div', 'call-card__head');
    head.appendChild(el('span', 'call-card__code mono tnum', c.call_code || `Call #${c.id}`));

    let statusText = 'ยังไม่เริ่ม';
    let statusCls = 'status-badge';
    if (isDone) {
      statusText = 'เสร็จแล้ว';
      statusCls = 'status-badge is-done';
    } else if (isStarted) {
      statusText = `กำลังทำ ${lab}/${tot}`;
      statusCls = 'status-badge is-progress';
    }
    head.appendChild(el('span', `${statusCls} tnum`, statusText));

    const chips = el('div', 'call-card__chips');
    if (c.category) chips.appendChild(el('span', 'chip', c.category));
    chips.appendChild(el('span', 'chip tnum', `${tot} ท่อน · ${formatDurationShort(c.duration_sec)}`));
    chips.appendChild(
      el('span', c.rated ? 'chip chip--rated' : 'chip chip--unrated', c.rated ? 'ประเมินสายแล้ว' : 'ยังไม่ประเมินสาย'),
    );

    top.append(head, chips);

    const meter = el('div', 'call-card__meter');
    const meterRow = el('div', 'call-card__meter-row tnum');
    const ratio = tot > 0 ? lab / tot : 0;
    meterRow.append(
      el('span', '', `${lab} / ${tot} ท่อน`),
      el('span', '', `${Math.round(ratio * 100)}%`),
    );
    const track = el('div', 'meter-bar-track');
    const fill = el('div', isDone ? 'meter-bar-fill is-done' : 'meter-bar-fill');
    applyScaleX(fill, ratio);
    track.appendChild(fill);
    meter.append(meterRow, track);

    const actions = el('div', 'call-card__actions');
    const qaBtn = el('button', 'btn btn--ghost btn--sm', c.rated ? 'แก้ผล QA' : 'ประเมิน QA');
    qaBtn.type = 'button';
    qaBtn.addEventListener('click', () => {
      void openRatingModalForCall(c.id);
    });

    const ctaLabel = isDone ? 'แก้ไข / ทบทวน' : isStarted ? 'ทำต่อ' : 'เริ่มทำ';
    const openBtn = el('button', 'btn btn--pop btn--sm', ctaLabel);
    openBtn.type = 'button';
    openBtn.addEventListener('click', () => {
      void openCallWorkspace(c.id);
    });

    actions.append(qaBtn, openBtn);
    card.append(top, meter, actions);
    return card;
  });

  dom.callsGrid.replaceChildren(...cards);
}

async function loadCalls() {
  try {
    const data = await apiJson('/api/calls');
    state.calls = Array.isArray(data?.calls) ? data.calls : [];
    renderCallsDashboard();
  } catch (err) {
    if (err.status === 401) {
      showLoginGate();
      return;
    }
    showToast(`โหลดรายการสายไม่สำเร็จ: ${err.message}`, 'error');
  }
}

/* --------------------------------------------------------------------------
   Labeling Workspace & Quality Guard
   -------------------------------------------------------------------------- */
function buildEmotionButtons() {
  const nodes = EMOTIONS.map((emo) => {
    const btn = el('button', 'emotion-btn');
    btn.type = 'button';
    btn.setAttribute('data-emotion', emo.key);

    const copy = el('div', 'emotion-btn__copy');
    copy.append(
      el('span', 'emotion-btn__en', emo.key),
      el('span', 'emotion-btn__th', emo.th),
    );
    const kbd = el('kbd', 'kbd-chip', emo.hotkey);

    btn.append(copy, kbd);
    btn.addEventListener('click', () => {
      void selectEmotion(emo.key);
    });
    return btn;
  });
  dom.emotionGrid.replaceChildren(...nodes);
}

function getEffectiveClipDuration(seg) {
  const audioDur = dom.turnAudio.duration;
  if (Number.isFinite(audioDur) && audioDur > 0) return audioDur;
  const span = (Number(seg?.end_sec) || 0) - (Number(seg?.start_sec) || 0);
  return span > 0 ? span : 2.0;
}

function updateQualityGuardUi() {
  const segments = state.currentCallData?.segments || [];
  const seg = segments[state.currentIndex];
  if (!seg) return;

  const savedEmotion = getSegmentEmotion(seg);
  const hasSaved = Boolean(savedEmotion);
  const clipDur = getEffectiveClipDuration(seg);
  const requiredSec = Math.max(0.25, clipDur * 0.5);
  const unlocked = hasSaved || state.audioEnded || state.maxPlayedTime >= requiredSec - 0.05;

  const progressRatio = hasSaved || state.audioEnded
    ? 1
    : Math.max(0, Math.min(1, state.maxPlayedTime / requiredSec));
  const pct = Math.round(progressRatio * 100);

  dom.qualityGuardBox.classList.toggle('is-unlocked', unlocked);
  dom.guardPctText.textContent = `${pct}%`;
  applyScaleX(dom.guardMeterFill, progressRatio);

  if (hasSaved) {
    dom.guardStatusText.textContent = `แก้ไขได้ทันที (บันทึกแล้ว: ${formatEmotionLabel(savedEmotion)})`;
  } else if (unlocked) {
    dom.guardStatusText.textContent = 'ปลดล็อกแล้ว — เลือกอารมณ์ได้เลย (หรือกดปุ่มลัด 1–6)';
  } else {
    const remaining = Math.max(0.1, requiredSec - state.maxPlayedTime);
    dom.guardStatusText.textContent = `ฟังเสียงอย่างน้อย 50% เพื่อปลดล็อก (เหลืออีก ${remaining.toFixed(1)} วินาที)`;
  }

  for (const btn of dom.emotionGrid.querySelectorAll('.emotion-btn')) {
    const key = btn.getAttribute('data-emotion');
    btn.disabled = !unlocked || state.saveInFlight;
    btn.classList.toggle('is-selected', key === savedEmotion);
  }
}

function renderTimelineDrawer() {
  const segments = state.currentCallData?.segments || [];
  const labeled = segments.filter((s) => Boolean(getSegmentEmotion(s))).length;
  dom.drawerCountBadge.textContent = `${labeled}/${segments.length}`;
  dom.timelineSubtitle.textContent = `${labeled} / ${segments.length} ท่อน`;

  const rows = segments.map((seg, idx) => {
    const emo = getSegmentEmotion(seg);
    const row = el('button', idx === state.currentIndex ? 'timeline-row is-current' : 'timeline-row');
    row.type = 'button';

    const left = el('div', 'timeline-row__left');
    const top = el('div', 'timeline-row__top tnum');
    top.append(
      el('span', '', `#${seg.seq_no ?? idx + 1}`),
      el('span', '', seg.speaker === 'Agent' ? 'พนักงาน' : 'ลูกค้า'),
    );
    left.append(
      top,
      el('span', 'timeline-row__time mono tnum', `${formatSec(seg.start_sec)} – ${formatSec(seg.end_sec)}`),
    );

    const badge = el(
      'span',
      emo ? 'status-badge is-done' : 'status-badge',
      emo || 'รอติดป้าย',
    );
    row.append(left, badge);
    row.addEventListener('click', () => {
      jumpToTurn(idx);
    });
    return row;
  });

  dom.segmentTimelineList.replaceChildren(...rows);
}

function renderCurrentTurn() {
  const data = state.currentCallData;
  if (!data || !Array.isArray(data.segments) || data.segments.length === 0) {
    dom.labelEmptyState.classList.remove('hidden');
    dom.labelWorkspace.classList.add('hidden');
    return;
  }

  dom.labelEmptyState.classList.add('hidden');
  dom.labelWorkspace.classList.remove('hidden');

  const segments = data.segments;
  const idx = Math.max(0, Math.min(segments.length - 1, state.currentIndex));
  state.currentIndex = idx;
  const seg = segments[idx];
  const call = data.call || {};
  const labeledCount = segments.filter((s) => Boolean(getSegmentEmotion(s))).length;

  dom.headingLabel.textContent = call.call_code || `Call #${call.id}`;
  dom.labelCallSubtitle.textContent = `${call.category || 'Thai-H2H'} · ติดป้ายแล้ว ${labeledCount}/${segments.length} ท่อน`;

  dom.turnCounterPill.textContent = `Turn ${idx + 1} / ${segments.length}`;
  dom.turnSpeakerBadge.textContent = speakerDisplay(seg.speaker);
  dom.turnSpeakerBadge.classList.toggle('is-agent', seg.speaker === 'Agent');
  dom.turnTimePill.textContent = `${formatSec(seg.start_sec)} – ${formatSec(seg.end_sec)}`;

  const savedEmo = getSegmentEmotion(seg);
  dom.turnSavedBadge.textContent = savedEmo ? `บันทึกแล้ว: ${savedEmo}` : 'ยังไม่บันทึก';
  dom.turnSavedBadge.className = savedEmo ? 'status-badge is-done' : 'status-badge';

  // Previous turn inline preview
  dom.prevAudio.pause();
  dom.prevAudio.removeAttribute('src');
  dom.prevAudio.classList.add('hidden');
  if (idx > 0) {
    const prevSeg = segments[idx - 1];
    dom.prevTurnBox.classList.remove('hidden');
    dom.prevTurnMeta.textContent = `#${prevSeg.seq_no ?? idx} · ${speakerDisplay(prevSeg.speaker)} (${formatSec(prevSeg.start_sec)}–${formatSec(prevSeg.end_sec)})`;
  } else {
    dom.prevTurnBox.classList.add('hidden');
  }

  // Main turn audio & reset Quality Guard for new turn
  state.maxPlayedTime = Number(seg.listened_sec) || 0;
  state.lastAudioTime = 0;
  state.audioEnded = false;
  dom.turnAudio.pause();
  dom.turnAudio.src = `/api/audio/${encodeURIComponent(seg.id)}`;
  dom.turnAudio.load();

  // Transcript stays hidden by default when entering any turn
  state.transcriptOpen = false;
  dom.transcriptBox.classList.add('hidden');
  dom.btnToggleTranscript.setAttribute('aria-expanded', 'false');
  dom.btnToggleTranscript.textContent = 'แสดงข้อความ (Transcript)';
  dom.transcriptText.textContent = seg.transcript || '(ไม่มีข้อความถอดเสียง)';

  dom.btnPrevTurn.disabled = idx === 0;
  const isLast = idx === segments.length - 1;
  dom.btnNextTurnLabel.textContent = isLast ? 'เสร็จสิ้น & ประเมินท้ายสาย' : 'ท่อนถัดไป';

  updateQualityGuardUi();
  renderTimelineDrawer();
}

function jumpToTurn(idx) {
  const segments = state.currentCallData?.segments || [];
  if (idx < 0 || idx >= segments.length) return;
  state.currentIndex = idx;
  renderCurrentTurn();
}

async function openCallWorkspace(callId) {
  try {
    const data = await apiJson(`/api/calls/${encodeURIComponent(callId)}`);
    state.currentCallId = callId;
    state.currentCallData = data;

    const segments = Array.isArray(data?.segments) ? data.segments : [];
    const firstUnlabeled = segments.findIndex((s) => !getSegmentEmotion(s));
    state.currentIndex = firstUnlabeled >= 0 ? firstUnlabeled : 0;

    switchView('label');
    renderCurrentTurn();
  } catch (err) {
    showToast(`เปิดสายสนทนาไม่สำเร็จ: ${err.message}`, 'error');
  }
}

async function selectEmotion(emotionKey) {
  const segments = state.currentCallData?.segments || [];
  const seg = segments[state.currentIndex];
  if (!seg || state.saveInFlight) return;

  const hasSaved = Boolean(getSegmentEmotion(seg));
  const clipDur = getEffectiveClipDuration(seg);
  const requiredSec = Math.max(0.25, clipDur * 0.5);
  const unlocked = hasSaved || state.audioEnded || state.maxPlayedTime >= requiredSec - 0.05;

  if (!unlocked) {
    showToast('กรุณาฟังเสียงอย่างน้อย 50% ก่อนเลือกอารมณ์', 'error');
    return;
  }

  state.saveInFlight = true;
  updateQualityGuardUi();

  const listened = Math.max(
    Number(seg.listened_sec) || 0,
    state.maxPlayedTime,
    state.audioEnded ? clipDur : 0,
  );

  try {
    const res = await apiJson(`/api/segments/${encodeURIComponent(seg.id)}/label`, {
      method: 'PUT',
      body: JSON.stringify({
        emotion: emotionKey,
        listened_sec: Number(listened.toFixed(2)),
      }),
    });

    seg.label = res?.emotion ?? res?.label ?? emotionKey;
    seg.listened_sec = listened;

    const callInList = state.calls.find((c) => c.id === state.currentCallId);
    if (callInList && typeof res?.labeled_count === 'number') {
      callInList.labeled_count = res.labeled_count;
    }

    dom.turnSavedBadge.textContent = `บันทึกแล้ว: ${emotionKey}`;
    dom.turnSavedBadge.className = 'status-badge is-done';
    showToast(`บันทึกแล้ว: ${formatEmotionLabel(emotionKey)}`, 'success', 2200);

    renderTimelineDrawer();

    // Auto-prompt Call-Level QA modal when finishing final turn if not rated yet
    const isFinalTurn = state.currentIndex === segments.length - 1;
    const allLabeled = segments.every((s) => Boolean(getSegmentEmotion(s)));
    if (isFinalTurn && allLabeled && !state.currentCallData?.rating) {
      openRatingModal();
    }
  } catch (err) {
    showToast(`บันทึกไม่สำเร็จ: ${err.message}`, 'error');
  } finally {
    state.saveInFlight = false;
    updateQualityGuardUi();
  }
}

function toggleDrawer(forceOpen) {
  const next = typeof forceOpen === 'boolean' ? forceOpen : !state.drawerOpen;
  state.drawerOpen = next;
  dom.segmentDrawer.classList.toggle('is-collapsed', !next);
  dom.labelWorkspace.classList.toggle('is-drawer-collapsed', !next);
  dom.btnToggleDrawer.setAttribute('aria-expanded', next ? 'true' : 'false');
}

/* --------------------------------------------------------------------------
   Modals: Calibration Guide & Call-Level QA Rating
   -------------------------------------------------------------------------- */
function syncOverlayLock() {
  const calOpen = !dom.calibrationModal.classList.contains('hidden');
  const ratOpen = !dom.ratingModal.classList.contains('hidden');
  const delOpen = !dom.deleteUserModal.classList.contains('hidden');
  document.body.classList.toggle('overlay-open', calOpen || ratOpen || delOpen);
}

function openCalibrationModal() {
  dom.calibrationModal.classList.remove('hidden');
  syncOverlayLock();
  dom.btnCalibrationOk.focus();
}

function closeCalibrationModal() {
  if (dom.calibrationModal.classList.contains('hidden')) return;
  dom.calibrationModal.classList.add('hidden');
  syncOverlayLock();
}

function buildRatingOptionControls() {
  const iqNodes = IQ_LEVELS.map((lv) => {
    const btn = el('button', 'iq-option');
    btn.type = 'button';
    btn.setAttribute('role', 'radio');
    btn.setAttribute('data-iq', String(lv.score));
    btn.append(
      el('span', 'iq-option__title', lv.en),
      el('span', 'iq-option__desc', lv.th),
    );
    btn.addEventListener('click', () => {
      state.ratingIq = lv.score;
      syncRatingControls();
    });
    return btn;
  });
  dom.iqOptions.replaceChildren(...iqNodes);

  const resNodes = RESOLUTIONS.map((opt) => {
    const btn = el('button', 'res-option', opt.label);
    btn.type = 'button';
    btn.setAttribute('role', 'radio');
    btn.setAttribute('data-res', opt.value);
    btn.addEventListener('click', () => {
      state.ratingResolution = opt.value;
      syncRatingControls();
    });
    return btn;
  });
  dom.resolutionOptions.replaceChildren(...resNodes);
}

function syncRatingControls() {
  for (const btn of dom.iqOptions.querySelectorAll('.iq-option')) {
    const active = Number(btn.getAttribute('data-iq')) === state.ratingIq;
    btn.classList.toggle('is-selected', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  }
  for (const btn of dom.resolutionOptions.querySelectorAll('.res-option')) {
    const active = btn.getAttribute('data-res') === state.ratingResolution;
    btn.classList.toggle('is-selected', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  }
  dom.ratingEmpathyVal.textContent = dom.ratingEmpathy.value;
  dom.ratingEngagementVal.textContent = dom.ratingEngagement.value;
  dom.ratingCsatVal.textContent = dom.ratingCsat.value;
}

function populateAndOpenRatingModal(callObj, existingRating) {
  state.ratingCallId = callObj.id;
  dom.ratingModalSub.textContent = `${callObj.call_code || `Call #${callObj.id}`} · ${callObj.category || 'Thai-H2H'}`;
  dom.ratingError.classList.add('hidden');

  if (existingRating) {
    state.ratingIq = Number(existingRating.interaction_quality) || 5;
    dom.ratingEmpathy.value = String(existingRating.agent_empathy ?? 5);
    dom.ratingEngagement.value = String(existingRating.agent_engagement ?? 5);
    dom.ratingCsat.value = String(existingRating.client_satisfaction ?? 5);
    state.ratingResolution = existingRating.resolution || 'Resolved';
    dom.ratingNote.value = existingRating.note || '';
  } else {
    state.ratingIq = 5;
    dom.ratingEmpathy.value = '5';
    dom.ratingEngagement.value = '5';
    dom.ratingCsat.value = '5';
    state.ratingResolution = 'Resolved';
    dom.ratingNote.value = '';
  }

  syncRatingControls();
  dom.ratingModal.classList.remove('hidden');
  syncOverlayLock();
}

function openRatingModal() {
  const call = state.currentCallData?.call;
  if (!call) {
    showToast('กรุณาเลือกสายสนทนาก่อนประเมิน', 'error');
    return;
  }
  populateAndOpenRatingModal(call, state.currentCallData?.rating || null);
}

async function openRatingModalForCall(callId) {
  try {
    const data = await apiJson(`/api/calls/${encodeURIComponent(callId)}`);
    if (data?.call) {
      populateAndOpenRatingModal(data.call, data.rating || null);
    }
  } catch (err) {
    showToast(`โหลดข้อมูลประเมินสายไม่สำเร็จ: ${err.message}`, 'error');
  }
}

function closeRatingModal() {
  if (dom.ratingModal.classList.contains('hidden')) return;
  dom.ratingModal.classList.add('hidden');
  syncOverlayLock();
}

async function handleRatingSubmit(ev) {
  ev.preventDefault();
  if (!state.ratingCallId) return;
  dom.ratingError.classList.add('hidden');
  dom.btnRatingSave.disabled = true;

  const payload = {
    interaction_quality: Number(state.ratingIq),
    agent_empathy: Number(dom.ratingEmpathy.value),
    agent_engagement: Number(dom.ratingEngagement.value),
    client_satisfaction: Number(dom.ratingCsat.value),
    resolution: state.ratingResolution,
    note: dom.ratingNote.value.trim(),
  };

  try {
    const res = await apiJson(`/api/calls/${encodeURIComponent(state.ratingCallId)}/rating`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });

    if (state.currentCallData?.call?.id === state.ratingCallId) {
      state.currentCallData.rating = res?.rating ?? payload;
    }
    const callInList = state.calls.find((c) => c.id === state.ratingCallId);
    if (callInList) {
      callInList.rated = true;
      renderCallsDashboard();
    }

    closeRatingModal();
    showToast('บันทึกผลการประเมินท้ายสายเรียบร้อยแล้ว', 'success');
  } catch (err) {
    dom.ratingError.textContent = err.message || 'บันทึกไม่สำเร็จ';
    dom.ratingError.classList.remove('hidden');
  } finally {
    dom.btnRatingSave.disabled = false;
  }
}

/* --------------------------------------------------------------------------
   Admin View
   -------------------------------------------------------------------------- */
function showIssuedCodeBanner(code, titleText) {
  state.lastIssuedCode = code;
  dom.createdCodeTitle.textContent = titleText;
  dom.createdCodeValue.textContent = code;
  dom.createdCodeBox.classList.remove('hidden');
}

function renderAdminClassDistribution() {
  const dist = state.adminOverview?.class_distribution || {};
  const counts = state.distMode === 'raw' ? (dist.raw_counts || {}) : (dist.majority_counts || {});
  const total = Object.values(counts).reduce((sum, n) => sum + (Number(n) || 0), 0);

  dom.adminDistSub.textContent =
    state.distMode === 'raw'
      ? `Raw labels ทั้งหมด (${total} ป้าย)`
      : `Majority Vote รายท่อนเสียง (${total} ท่อน)`;

  let maxCount = -1;
  let maxKey = '';
  for (const emo of EMOTIONS) {
    const v = Number(counts[emo.key]) || 0;
    if (v > maxCount) {
      maxCount = v;
      maxKey = emo.key;
    }
  }

  const items = EMOTIONS.map((emo) => {
    const val = Number(counts[emo.key]) || 0;
    const pct = total > 0 ? ((val / total) * 100).toFixed(1) : '0.0';
    return {
      label: emo.key,
      value: val,
      active: val > 0 && emo.key === maxKey,
      tooltipTitle: `${emo.key} (${emo.th})`,
      pctText: `${pct}%`,
    };
  });

  renderCapsuleBarChart(dom.adminDistChart, {
    items,
    animateBars: true,
    ariaLabel: 'Emotion class distribution',
  });
}

function renderAdminUsersTable(users) {
  if (!Array.isArray(users) || users.length === 0) {
    dom.adminUsersList.replaceChildren(el('p', 'empty-state__sub', 'ยังไม่มีผู้ใช้งาน'));
    return;
  }

  const table = el('table', 'data-table');
  const thead = el('thead');
  const hr = el('tr');
  for (const h of ['ชื่อผู้ใช้งาน', 'บทบาท', 'Code Hint', 'Labeled', 'Rated Calls', 'สถานะ', 'จัดการ']) {
    hr.appendChild(el('th', '', h));
  }
  thead.appendChild(hr);

  const tbody = el('tbody');
  for (const u of users) {
    const tr = el('tr');
    tr.appendChild(el('td', '', u.display_name || '--'));
    tr.appendChild(el('td', '', u.role || 'annotator'));
    tr.appendChild(el('td', 'mono', u.code_hint || '--'));
    tr.appendChild(el('td', 'tnum', String(u.labeled_segments ?? 0)));
    tr.appendChild(el('td', 'tnum', String(u.rated_calls ?? 0)));

    const statusTd = el('td');
    statusTd.appendChild(
      el('span', u.active ? 'status-badge is-done' : 'status-badge is-danger', u.active ? 'Active' : 'Disabled'),
    );
    tr.appendChild(statusTd);

    const actTd = el('td');
    const actWrap = el('div', 'table-actions');

    const toggleBtn = el('button', 'btn btn--ghost btn--xs', u.active ? 'ปิดใช้งาน' : 'เปิดใช้งาน');
    toggleBtn.type = 'button';
    if (u.id === state.user?.id && u.active) {
      toggleBtn.disabled = true;
      toggleBtn.title = 'ไม่สามารถปิดใช้งานบัญชีที่กำลังเข้าสู่ระบบอยู่ได้';
    }
    toggleBtn.addEventListener('click', () => {
      void updateAdminUser(u.id, { active: !u.active });
    });

    const regenBtn = el('button', 'btn btn--tonal btn--xs', 'ออกรหัสใหม่');
    regenBtn.type = 'button';
    regenBtn.addEventListener('click', () => {
      void updateAdminUser(u.id, { regenerate_code: true });
    });

    const delBtn = el('button', 'btn btn--danger btn--xs', 'ลบ');
    delBtn.type = 'button';
    if (u.id === state.user?.id) {
      delBtn.disabled = true;
      delBtn.title = 'ไม่สามารถลบบัญชีที่กำลังเข้าสู่ระบบอยู่ได้';
    }
    delBtn.addEventListener('click', () => {
      openDeleteUserModal(u);
    });

    actWrap.append(toggleBtn, regenBtn, delBtn);
    actTd.appendChild(actWrap);
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  }

  table.append(thead, tbody);
  dom.adminUsersList.replaceChildren(table);
}

function renderAdminTieCases(ties) {
  if (!Array.isArray(ties) || ties.length === 0) {
    dom.adminTiesSub.textContent = 'ไม่พบท่อนเสียงที่คะแนนโหวตเสมอกัน';
    dom.adminTiesList.replaceChildren(el('p', 'empty-state__sub', 'ไม่มี Tie Cases ในขณะนี้'));
    return;
  }

  dom.adminTiesSub.textContent = `พบ ${ties.length} ท่อนเสียงที่คะแนนโหวตเสมอกัน`;
  const table = el('table', 'data-table');
  const thead = el('thead');
  const hr = el('tr');
  for (const h of ['Call', 'Turn', 'Speaker', 'Vote Breakdown']) {
    hr.appendChild(el('th', '', h));
  }
  thead.appendChild(hr);

  const tbody = el('tbody');
  for (const item of ties) {
    const tr = el('tr');
    tr.appendChild(el('td', 'mono', item.call_code || `Call #${item.call_id ?? '--'}`));
    tr.appendChild(el('td', 'tnum', `#${item.seq_no ?? item.segment_id ?? '--'}`));
    tr.appendChild(el('td', '', item.speaker || '--'));

    const voteCounts = item.counts && typeof item.counts === 'object' ? item.counts : {};
    const nonZeroVotes = Object.entries(voteCounts)
      .filter(([, cnt]) => Number(cnt) > 0)
      .map(([emo, cnt]) => `${emo}: ${cnt}`);
    const voteStr = nonZeroVotes.length > 0
      ? nonZeroVotes.join(' · ')
      : Array.isArray(item.tied_emotions)
        ? item.tied_emotions.join(' / ')
        : '--';
    tr.appendChild(el('td', 'tnum', voteStr));
    tbody.appendChild(tr);
  }

  table.append(thead, tbody);
  dom.adminTiesList.replaceChildren(table);
}

function renderAdminOverview() {
  const data = state.adminOverview;
  if (!data) return;

  const fk = data.fleiss_kappa || {};
  dom.adminKappaVal.textContent = formatMetric(fk.value, 3);
  dom.adminKappaPill.textContent = fk.interpretation || '--';
  dom.adminKappaSub.textContent = `Evaluated: ${fk.evaluated_segments ?? 0} segments (${fk.annotator_count ?? 0} raters)`;

  const ra = data.rating_agreement || {};
  dom.adminIccIqVal.textContent = formatMetric(ra.interaction_quality_icc, 3);
  dom.adminIccSub.textContent = `Emp ${formatMetric(ra.agent_empathy_icc, 2)} · Eng ${formatMetric(ra.agent_engagement_icc, 2)} · CSAT ${formatMetric(ra.client_satisfaction_icc, 2)}`;

  dom.adminAlphaVal.textContent = formatMetric(ra.interaction_quality_alpha, 3);
  dom.adminAlphaSub.textContent = `IQ α ${formatMetric(ra.interaction_quality_alpha, 3)} · CSAT α ${formatMetric(ra.client_satisfaction_alpha, 3)}`;

  const dist = data.class_distribution || {};
  dom.adminTotalVal.textContent = String(dist.total_labeled ?? 0);
  dom.adminTotalSub.textContent = `${data.total_segments ?? 0} segments · ${data.total_calls ?? 0} calls`;

  renderAdminClassDistribution();
  renderAdminUsersTable(data.users || []);
  renderAdminTieCases(data.tie_cases || []);
}

async function loadAdminOverview() {
  try {
    state.adminOverview = await apiJson('/api/admin/overview');
    renderAdminOverview();
  } catch (err) {
    showToast(`โหลดข้อมูล Admin ไม่สำเร็จ: ${err.message}`, 'error');
  }
}

async function handleCreateUser(ev) {
  ev.preventDefault();
  dom.createUserError.classList.add('hidden');
  const displayName = dom.newUserName.value.trim();
  const role = dom.newUserRole.value || 'annotator';

  if (!displayName) {
    dom.createUserError.textContent = 'กรุณากรอกชื่อผู้ใช้งาน';
    dom.createUserError.classList.remove('hidden');
    dom.newUserName.focus();
    return;
  }

  dom.btnCreateUser.disabled = true;
  try {
    const res = await apiJson('/api/admin/users', {
      method: 'POST',
      body: JSON.stringify({ display_name: displayName, role }),
    });
    dom.newUserName.value = '';
    if (res?.access_code) {
      showIssuedCodeBanner(res.access_code, `รหัสสำหรับ ${displayName} (แสดงครั้งเดียว)`);
    }
    showToast(`สร้างผู้ใช้งาน ${displayName} แล้ว`, 'success');
    await loadAdminOverview();
  } catch (err) {
    dom.createUserError.textContent = err.message || 'สร้างผู้ใช้งานไม่สำเร็จ';
    dom.createUserError.classList.remove('hidden');
  } finally {
    dom.btnCreateUser.disabled = false;
  }
}

async function updateAdminUser(userId, body) {
  try {
    const res = await apiJson(`/api/admin/users/${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    });
    if (res?.access_code) {
      showIssuedCodeBanner(res.access_code, 'รหัสที่ออกใหม่ (แสดงครั้งเดียว)');
    }
    showToast('อัปเดตผู้ใช้งานเรียบร้อยแล้ว', 'success');
    await loadAdminOverview();
  } catch (err) {
    showToast(`อัปเดตไม่สำเร็จ: ${err.message}`, 'error');
  }
}

function openDeleteUserModal(userObj) {
  if (!userObj || userObj.id === state.user?.id) return;
  state.pendingDeleteUser = userObj;
  const labelCount = Number(userObj.labeled_segments) || 0;
  const ratingCount = Number(userObj.rated_calls) || 0;
  dom.deleteUserDesc.textContent = `ต้องการลบบัญชี "${userObj.display_name || '--'}" (${userObj.role || 'annotator'}) ออกจากระบบใช่หรือไม่?`;
  dom.deleteUserImpact.textContent = `ข้อมูลที่ติดป้ายไว้ ${labelCount} ท่อน และผลประเมินสาย ${ratingCount} สาย ของผู้ใช้นี้จะถูกลบถาวรและกู้คืนไม่ได้`;
  dom.deleteUserError.classList.add('hidden');
  dom.btnDeleteUserConfirm.disabled = false;
  dom.deleteUserModal.classList.remove('hidden');
  syncOverlayLock();
  dom.btnDeleteUserCancel.focus();
}

function closeDeleteUserModal() {
  if (dom.deleteUserModal.classList.contains('hidden')) return;
  dom.deleteUserModal.classList.add('hidden');
  state.pendingDeleteUser = null;
  syncOverlayLock();
}

async function confirmDeleteUser() {
  const target = state.pendingDeleteUser;
  if (!target) return;
  dom.deleteUserError.classList.add('hidden');
  dom.btnDeleteUserConfirm.disabled = true;

  try {
    await apiJson(`/api/admin/users/${encodeURIComponent(target.id)}`, {
      method: 'DELETE',
    });
    const deletedName = target.display_name || '--';
    closeDeleteUserModal();
    showToast(`ลบผู้ใช้งาน ${deletedName} แล้ว`, 'success');
    await loadAdminOverview();
  } catch (err) {
    dom.deleteUserError.textContent = err.message || 'ลบผู้ใช้งานไม่สำเร็จ';
    dom.deleteUserError.classList.remove('hidden');
  } finally {
    dom.btnDeleteUserConfirm.disabled = false;
  }
}

/* --------------------------------------------------------------------------
   Events & Bootstrap
   -------------------------------------------------------------------------- */
function bindEvents() {
  // Theme toggles
  dom.btnTheme?.addEventListener('click', toggleTheme);
  dom.btnLoginTheme?.addEventListener('click', toggleTheme);

  // Auth
  dom.loginForm?.addEventListener('submit', handleLoginSubmit);
  dom.btnLogout?.addEventListener('click', handleLogout);

  // Navigation (Top & Mobile)
  const bindNav = (navEl) => {
    if (!navEl) return;
    for (const btn of navEl.querySelectorAll('[data-view]')) {
      btn.addEventListener('click', () => {
        const v = btn.getAttribute('data-view');
        if (v) switchView(v);
      });
    }
  };
  bindNav(dom.topNav);
  bindNav(dom.mobileNav);

  // Calls filter
  if (dom.callsFilterSeg) {
    const btns = dom.callsFilterSeg.querySelectorAll('[data-calls-filter]');
    for (const btn of btns) {
      btn.addEventListener('click', () => {
        state.callsFilter = btn.getAttribute('data-calls-filter') || 'all';
        for (const b of btns) b.classList.toggle('is-active', b === btn);
        updateAllSegThumbs();
        renderCallsDashboard();
      });
    }
  }

  // Label Workspace actions
  dom.btnBackCalls?.addEventListener('click', () => switchView('calls'));
  dom.btnEmptyGoCalls?.addEventListener('click', () => switchView('calls'));
  dom.btnToggleDrawer?.addEventListener('click', () => toggleDrawer());
  dom.btnCloseDrawer?.addEventListener('click', () => toggleDrawer(false));
  dom.btnOpenRating?.addEventListener('click', openRatingModal);

  dom.btnPlayPrev?.addEventListener('click', () => {
    const segments = state.currentCallData?.segments || [];
    const prevSeg = segments[state.currentIndex - 1];
    if (!prevSeg) return;
    dom.turnAudio.pause();
    dom.prevAudio.src = `/api/audio/${encodeURIComponent(prevSeg.id)}`;
    dom.prevAudio.classList.remove('hidden');
    void dom.prevAudio.play().catch(() => {});
  });

  dom.btnToggleTranscript?.addEventListener('click', () => {
    state.transcriptOpen = !state.transcriptOpen;
    dom.transcriptBox.classList.toggle('hidden', !state.transcriptOpen);
    dom.btnToggleTranscript.setAttribute('aria-expanded', state.transcriptOpen ? 'true' : 'false');
    dom.btnToggleTranscript.textContent = state.transcriptOpen
      ? 'ซ่อนข้อความ (Transcript)'
      : 'แสดงข้อความ (Transcript)';
  });

  dom.btnPrevTurn?.addEventListener('click', () => {
    if (state.currentIndex > 0) jumpToTurn(state.currentIndex - 1);
  });

  dom.btnNextTurn?.addEventListener('click', () => {
    const segments = state.currentCallData?.segments || [];
    if (state.currentIndex < segments.length - 1) {
      jumpToTurn(state.currentIndex + 1);
    } else {
      openRatingModal();
    }
  });

  // Main Turn Audio Events (Quality Guard)
  dom.turnAudio?.addEventListener('loadedmetadata', () => {
    state.lastAudioTime = dom.turnAudio.currentTime || 0;
    updateQualityGuardUi();
  });

  dom.turnAudio?.addEventListener('timeupdate', () => {
    const t = dom.turnAudio.currentTime || 0;
    const delta = t - state.lastAudioTime;
    const hasPlayedRanges = dom.turnAudio.played && dom.turnAudio.played.length > 0;
    if (t > state.maxPlayedTime && (!dom.turnAudio.seeking || hasPlayedRanges) && (delta <= 2.2 || hasPlayedRanges)) {
      state.maxPlayedTime = t;
    }
    state.lastAudioTime = t;
    updateQualityGuardUi();
  });

  dom.turnAudio?.addEventListener('ended', () => {
    state.audioEnded = true;
    const dur = dom.turnAudio.duration;
    if (Number.isFinite(dur) && dur > state.maxPlayedTime) {
      state.maxPlayedTime = dur;
    }
    updateQualityGuardUi();
  });

  // Calibration Modal
  dom.btnCalibration?.addEventListener('click', openCalibrationModal);
  dom.btnCalibrationClose?.addEventListener('click', closeCalibrationModal);
  dom.btnCalibrationOk?.addEventListener('click', closeCalibrationModal);
  dom.calibrationModal?.addEventListener('click', (ev) => {
    if (ev.target === dom.calibrationModal) closeCalibrationModal();
  });

  // Rating Modal
  dom.btnRatingClose?.addEventListener('click', closeRatingModal);
  dom.btnRatingCancel?.addEventListener('click', closeRatingModal);
  dom.ratingModal?.addEventListener('click', (ev) => {
    if (ev.target === dom.ratingModal) closeRatingModal();
  });
  dom.ratingEmpathy?.addEventListener('input', syncRatingControls);
  dom.ratingEngagement?.addEventListener('input', syncRatingControls);
  dom.ratingCsat?.addEventListener('input', syncRatingControls);
  dom.ratingForm?.addEventListener('submit', handleRatingSubmit);

  // Admin controls
  if (dom.adminDistSeg) {
    const btns = dom.adminDistSeg.querySelectorAll('[data-dist-mode]');
    for (const btn of btns) {
      btn.addEventListener('click', () => {
        state.distMode = btn.getAttribute('data-dist-mode') || 'majority';
        for (const b of btns) b.classList.toggle('is-active', b === btn);
        updateAllSegThumbs();
        renderAdminClassDistribution();
      });
    }
  }
  dom.createUserForm?.addEventListener('submit', handleCreateUser);
  dom.btnCopyCode?.addEventListener('click', () => {
    if (state.lastIssuedCode) void copyText(state.lastIssuedCode, 'คัดลอก Access Code แล้ว');
  });
  dom.btnCopyInvite?.addEventListener('click', () => {
    if (!state.lastIssuedCode) return;
    const invite = `${window.location.origin}/?code=${encodeURIComponent(state.lastIssuedCode)}`;
    void copyText(invite, 'คัดลอกลิงก์เชิญแล้ว');
  });

  // Delete User Modal
  dom.btnDeleteUserClose?.addEventListener('click', closeDeleteUserModal);
  dom.btnDeleteUserCancel?.addEventListener('click', closeDeleteUserModal);
  dom.deleteUserModal?.addEventListener('click', (ev) => {
    if (ev.target === dom.deleteUserModal) closeDeleteUserModal();
  });
  dom.btnDeleteUserConfirm?.addEventListener('click', () => {
    void confirmDeleteUser();
  });

  // Keyboard shortcuts
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
      if (!dom.deleteUserModal.classList.contains('hidden')) {
        ev.preventDefault();
        closeDeleteUserModal();
        return;
      }
      if (!dom.calibrationModal.classList.contains('hidden')) {
        ev.preventDefault();
        closeCalibrationModal();
        return;
      }
      if (!dom.ratingModal.classList.contains('hidden')) {
        ev.preventDefault();
        closeRatingModal();
        return;
      }
    }

    if (!state.user || state.activeView !== 'label' || !state.currentCallData) return;
    if (
      !dom.calibrationModal.classList.contains('hidden') ||
      !dom.ratingModal.classList.contains('hidden') ||
      !dom.deleteUserModal.classList.contains('hidden')
    ) return;

    const tag = ev.target?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    if (ev.key >= '1' && ev.key <= '6') {
      ev.preventDefault();
      const emo = EMOTIONS[Number(ev.key) - 1];
      if (emo) void selectEmotion(emo.key);
      return;
    }

    if (ev.code === 'Space' && ev.target?.tagName !== 'BUTTON') {
      ev.preventDefault();
      if (dom.turnAudio.paused) void dom.turnAudio.play().catch(() => {});
      else dom.turnAudio.pause();
      return;
    }

    if (ev.key === 'ArrowLeft') {
      ev.preventDefault();
      if (state.currentIndex > 0) jumpToTurn(state.currentIndex - 1);
    } else if (ev.key === 'ArrowRight') {
      ev.preventDefault();
      const segments = state.currentCallData?.segments || [];
      if (state.currentIndex < segments.length - 1) jumpToTurn(state.currentIndex + 1);
      else openRatingModal();
    }
  });

  // Visibility pause/resume for live matugen polling
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      stopThemeTimer();
    } else {
      void checkThemeUpdate();
      startThemeTimer();
    }
  });
}

async function init() {
  initTheme(() => updateAllSegThumbs());
  buildEmotionButtons();
  buildRatingOptionControls();

  attachSegThumb(dom.topNav);
  attachSegThumb(dom.mobileNav);
  attachSegThumb(dom.callsFilterSeg);
  attachSegThumb(dom.adminDistSeg);

  initMagneticButtons();
  bindEvents();

  if (document.fonts && document.fonts.ready) {
    void document.fonts.ready.then(() => updateAllSegThumbs());
  }

  try {
    const me = await apiJson('/api/auth/me');
    if (me?.user) {
      applyAuthenticatedUser(me.user);
      return;
    }
  } catch {
    // Unauthenticated -> show login gate
  }
  showLoginGate();
}

void init();
