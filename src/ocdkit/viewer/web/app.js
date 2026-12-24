const CONFIG = window.__VIEWER_CONFIG__ || {};
let imgWidth = CONFIG.width || 0;
let imgHeight = CONFIG.height || 0;
let imageDataUrl = CONFIG.imageDataUrl || '';
const colorTable = CONFIG.colorTable || [];
let hasNColor = Boolean(
  CONFIG.hasNColor
  ?? CONFIG.nColor
  ?? CONFIG.ncolor
  ?? CONFIG.enableNColor
  ?? CONFIG.nColorMask
  ?? CONFIG.ncolorMask
  ?? false,
);
const initialBrushRadius = CONFIG.brushRadius ?? 6;
const sessionId = CONFIG.sessionId || null;
let currentImagePath = CONFIG.imagePath || null;
let currentImageName = CONFIG.imageName || null;
let localStateKey = `VIEWER_STATE:${CONFIG.imagePath || CONFIG.imageName || 'default'}`;

const ViewerColormap = window.ViewerColormap;
const ViewerUI = window.ViewerUI;
const ViewerState = window.ViewerState;
const ViewerFileNav = window.ViewerFileNav;

// Module delegates – imported here to avoid TDZ (const is not hoisted like function)
const IMAGE_COLORMAPS = ViewerColormap.IMAGE_COLORMAPS;
const PALETTE_TEXTURE_SIZE = ViewerColormap.PALETTE_TEXTURE_SIZE;
const DEFAULT_NCOLOR_COUNT = ViewerColormap.DEFAULT_NCOLOR_COUNT;
const isIOSDevice = ViewerUI.isIOSDevice;
const isSafariWebKit = ViewerUI.isSafariWebKit;
const rgbToCss = ViewerUI.rgbToCss;
const parseCssColor = ViewerUI.parseCssColor;
const readableTextColor = ViewerUI.readableTextColor;
const lightenRgb = ViewerUI.lightenRgb;
const svgCursorUrl = ViewerUI.svgCursorUrl;
const buildDotCursorCss = ViewerUI.buildDotCursorCss;
const stateDebugLog = ViewerState.stateDebugLog;
const scheduleStateSave = ViewerState.scheduleStateSave;
const saveViewerState = ViewerState.saveViewerState;
const requestImageChange = ViewerFileNav.requestImageChange;
const selectImageFolder = ViewerFileNav.selectImageFolder;
const selectImageFile = ViewerFileNav.selectImageFile;
const openImageFolder = ViewerFileNav.openImageFolder;
const openImageByPath = ViewerFileNav.openImageByPath;
const navigateDirectory = ViewerFileNav.navigateDirectory;
const clamp = ViewerUI.clamp;
const truncateFilename = ViewerUI.truncateFilename;
const pointerPercent = ViewerUI.pointerPercent;
const valueToPercent = ViewerUI.valueToPercent;
const percentToValue = ViewerUI.percentToValue;
const updateNativeRangeFill = ViewerUI.updateNativeRangeFill;
const registerSlider = ViewerUI.registerSlider;
const refreshSlider = ViewerUI.refreshSlider;
const attachNumberInputStepper = ViewerUI.attachNumberInputStepper;
const closeDropdown = ViewerUI.closeDropdown;
const openDropdown = ViewerUI.openDropdown;
const toggleDropdown = ViewerUI.toggleDropdown;
const positionDropdown = ViewerUI.positionDropdown;
const registerDropdown = ViewerUI.registerDropdown;
const refreshDropdown = ViewerUI.refreshDropdown;
const LABEL_COLORMAPS = ViewerColormap.LABEL_COLORMAPS;
const setPanelCollapsed = ViewerUI.setPanelCollapsed;
const decodeBase64ToUint8 = ViewerState.decodeBase64ToUint8;
const base64FromUint32 = ViewerState.base64FromUint32;
const uint32FromBase64 = ViewerState.uint32FromBase64;
const base64FromUint8Array = ViewerState.base64FromUint8Array;
const encodeHistoryField = ViewerState.encodeHistoryField;
const decodeHistoryField = ViewerState.decodeHistoryField;
const normalizeAngle = ViewerUI.normalizeAngle;
const suppressDoubleTapZoom = ViewerUI.suppressDoubleTapZoom;
const flashButton = ViewerUI.flashButton;
const base64FromUint8 = ViewerState.base64FromUint8;
const sinebowColor = ViewerColormap.sinebowColor;
const rgbToHex = ViewerColormap.rgbToHex;
const hexToRgb = ViewerColormap.hexToRgb;
const hslToRgb = ViewerColormap.hslToRgb;
const interpolateStops = ViewerColormap.interpolateStops;
const seededRandom = ViewerColormap.seededRandom;
const hashColorForLabel = ViewerColormap.hashColorForLabel;
const COLORMAP_STOPS = ViewerColormap.COLORMAP_STOPS;
const generateImageCmapLut = ViewerColormap.generateImageCmapLut;
const IMAGE_CMAP_LUT_SIZE = ViewerColormap.IMAGE_CMAP_LUT_SIZE;
const generateSinebowPalette = ViewerColormap.generateSinebowPalette;
const collectLabelsFromMask = ViewerColormap.collectLabelsFromMask;
const showConfirmDialog = ViewerUI.showConfirmDialog;
const initTooltips = ViewerUI.initTooltips;
const formatBytes = ViewerUI.formatBytes;
const generateColormapGradient = ViewerColormap.generateColormapGradient;


function loadLocalViewerState() {
  return ViewerState.loadLocalViewerState(localStateKey);
}
let directoryEntries = Array.isArray(CONFIG.directoryEntries) ? CONFIG.directoryEntries : [];
let directoryIndex = typeof CONFIG.directoryIndex === 'number' ? CONFIG.directoryIndex : null;
let directoryPath = CONFIG.directoryPath || null;
let savedViewerState = CONFIG.savedViewerState || loadLocalViewerState();
let hasPendingSavedNiter = false;
let pendingSavedNiter = null;
let hasPrevImage = Boolean(CONFIG.hasPrev);
let hasNextImage = Boolean(CONFIG.hasNext);
let nColorPalette = [];
let nColorPaletteColors = [];
let labelColormap = 'sinebow'; // Default to sinebow (cyclic with hue offset support)
let nColorColormap = 'sinebow'; // Colormap for N-color mode (legacy, now uses labelColormap)
let nColorHueOffset = 0; // Hue offset for N-color palette
let labelShuffle = true;
let labelShuffleSeed = 0;
// Image colormap (for grayscale images)
let imageColormap = 'gray'; // Default grayscale
let imageCmapLutTexture = null;
let imageCmapLutDirty = true;
// Track current max label for dynamic palette sizing
let currentMaxLabel = 128;
// Permutation cache for shuffle - ensures bijective mapping (no color collisions)
// Maps [1..N] to [1..N] using golden ratio for optimal visual separation
let shufflePermutation = null;
let shufflePermutationSize = 0;
let shufflePermutationSeed = 0;
let paletteTextureDirty = true;
if (!Array.isArray(colorTable) || colorTable.length === 0) {
  labelColormap = 'sinebow';
}
const DEBUG_FILL_PERF = Boolean(
  CONFIG.debugFillPerf
  ?? CONFIG.debugFillPerformance
  ?? false,
);
const ENABLE_MASK_PIPELINE_V2 = Boolean(
  CONFIG.enableMaskPipelineV2
  ?? CONFIG.maskPipelineV2
  ?? false,
);
const DEBUG_STATE_SAVE = Boolean(
  CONFIG.debugStateSave
  ?? CONFIG.debugViewerState
  ?? false,
);
if (typeof window !== 'undefined') {
  window.__VIEWER_FILL_DEBUG__ = DEBUG_FILL_PERF;
  const hasConfigForceGrid = Object.prototype.hasOwnProperty.call(CONFIG, 'debugForceGridMask');
  const hasWindowForceGrid = Object.prototype.hasOwnProperty.call(window, '__VIEWER_FORCE_GRID_MASK__');
  const forceGridMask = hasConfigForceGrid
    ? Boolean(CONFIG.debugForceGridMask)
    : (hasWindowForceGrid ? Boolean(window.__VIEWER_FORCE_GRID_MASK__) : false);
  window.__VIEWER_FORCE_GRID_MASK__ = forceGridMask;
  if (ENABLE_MASK_PIPELINE_V2) {
    window.__VIEWER_MASK_PIPELINE_V2__ = true;
  }
  if (DEBUG_STATE_SAVE) {
    window.__VIEWER_SAVE_DEBUG__ = true;
  }
}

const ViewerPointer = window.ViewerPointer || {};
const POINTER_OPTIONS = ViewerPointer.POINTER_OPTIONS;
const createPointerState = typeof ViewerPointer.createPointerState === 'function'
  ? ViewerPointer.createPointerState
  : null;
if (!POINTER_OPTIONS || !createPointerState) {
  throw new Error('ViewerPointer helpers missing; ensure /static/js/pointer-state.js loads before app.js');
}

const RAD_TO_DEG = 180 / Math.PI;
// Force the WebGL pipeline on for every build; the legacy canvas renderer is
// intentionally disabled so we exercise a single code path everywhere.
const USE_WEBGL_PIPELINE = true;
const MAIN_WEBGL_CONTEXT_ATTRIBUTES = {
  alpha: true,
  antialias: true,
  premultipliedAlpha: true,
  preserveDrawingBuffer: false,
  depth: false,
  stencil: false,
  desynchronized: true,
};

const supportsGestureEvents = typeof window !== 'undefined'
  && (typeof window.GestureEvent === 'function' || 'ongesturestart' in window);
const pointerOptionsOverride = CONFIG.pointerOptions || {};
const pointerState = createPointerState({
  stylus: { ...POINTER_OPTIONS.stylus, ...(pointerOptionsOverride.stylus || {}) },
  touch: { ...POINTER_OPTIONS.touch, ...(pointerOptionsOverride.touch || {}) },
  mouse: { ...POINTER_OPTIONS.mouse, ...(pointerOptionsOverride.mouse || {}) },
});
const debugTouchOverlay = CONFIG.debugTouchOverlay ?? false;

const canvas = document.getElementById('canvas');
let gl = null;
let ctx = null;

// --- Cached canvas bounding rect (issue #4) ---------------------------------
// getBoundingClientRect() forces sync layout. Caching it for the duration of
// one animation frame and listening for invalidating events (resize, scroll,
// canvas size change) cuts hundreds of forced layouts per second of brushing.
let _canvasRectCache = null;
let _canvasRectInvalidationScheduled = false;
function _invalidateCanvasRect() { _canvasRectCache = null; }
function getCanvasRect() {
  if (_canvasRectCache) return _canvasRectCache;
  if (!canvas) return null;
  _canvasRectCache = canvas.getBoundingClientRect();
  if (!_canvasRectInvalidationScheduled) {
    _canvasRectInvalidationScheduled = true;
    requestAnimationFrame(() => {
      _canvasRectInvalidationScheduled = false;
      _canvasRectCache = null;
    });
  }
  return _canvasRectCache;
}
window.addEventListener('resize', _invalidateCanvasRect, { passive: true });
window.addEventListener('scroll', _invalidateCanvasRect, { passive: true, capture: true });
window.addEventListener('orientationchange', _invalidateCanvasRect, { passive: true });
// Some sidebar/panel toggles change the layout; the easiest catch-all is to
// observe size changes on the canvas itself.
if (typeof ResizeObserver !== 'undefined' && canvas) {
  try {
    new ResizeObserver(_invalidateCanvasRect).observe(canvas);
  } catch (err) {
    console.warn('[canvas-rect-cache] ResizeObserver setup failed:', err);
  }
}
// ---------------------------------------------------------------------------
const webglPipelineRequested = USE_WEBGL_PIPELINE && typeof WebGL2RenderingContext !== 'undefined';
if (!webglPipelineRequested) {
  throw new Error('WebGL2 support is required: the legacy canvas renderer has been retired');
}
if (canvas && webglPipelineRequested) {
  try {
    gl = canvas.getContext('webgl2', MAIN_WEBGL_CONTEXT_ATTRIBUTES);
  } catch (err) {
    console.warn('WebGL pipeline context creation failed:', err);
    gl = null;
  }
  if (!gl) {
    console.warn('WebGL pipeline requested but unavailable, falling back to 2D canvas.');
  } else {
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  }
}
const viewer = document.getElementById('viewer');
const ENABLE_WEBGL_LOGGING = Boolean(window.__VIEWER_WEBGL_LOGGING__);
function perfNow() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}
function logWebgl(kind, data) {
  if (!ENABLE_WEBGL_LOGGING) {
    return;
  }
  try {
    if (typeof window !== 'undefined' && typeof window.__viewerLogPush === 'function') {
      window.__viewerLogPush(kind, data);
    } else if (console && typeof console.debug === 'function') {
      console.debug('[webgl]', kind, data);
    }
  } catch (_) {
    /* ignore */
  }
}
const AFFINITY_DRAW_LOG_INTERVAL = 30;
let affinityDrawLogCounter = 0;
let webglUnavailableNotified = false;
const dropOverlay = document.getElementById('dropOverlay');
let debugFillOverlay = null;
let debugFillOverlayHideTimer = null;
if (viewer) {
  viewer.setAttribute('tabindex', '0');
  const focusViewer = () => {
    try {
      viewer.focus({ preventScroll: true });
    } catch (_) {
      viewer.focus();
    }
  };
  viewer.addEventListener('mousedown', focusViewer);
  viewer.addEventListener('touchstart', focusViewer, { passive: true });
  viewer.addEventListener('pointerdown', focusViewer);
  focusViewer();
  debugFillOverlay = document.createElement('div');
  Object.assign(debugFillOverlay.style, {
    position: 'absolute',
    border: '2px solid rgba(0, 196, 255, 0.85)',
    background: 'rgba(0, 196, 255, 0.2)',
    pointerEvents: 'none',
    zIndex: 60,
    display: 'none',
    opacity: '0',
    transition: 'opacity 0.2s ease',
  });
  viewer.appendChild(debugFillOverlay);
}
if (canvas) {
  canvas.setAttribute('tabindex', '0');
}
const dpr = window.devicePixelRatio || 1;
const rootStyle = window.getComputedStyle(document.documentElement);
const rootStyleWrite = document.documentElement && document.documentElement.style ? document.documentElement.style : null;
const sidebarWidthRaw = rootStyle.getPropertyValue('--sidebar-width');
const sidebarWidthValue = Number.parseFloat(sidebarWidthRaw || '');
const sidebarWidthDefault = Number.isFinite(sidebarWidthValue) ? Math.max(0, sidebarWidthValue) : 260;
const BRUSH_CROSSHAIR_ENABLED = CONFIG.showBrushCrosshair ?? true;
function getSidebarWidthPx() {
  const el = document.getElementById('sidebar');
  if (!el) return sidebarWidthDefault;
  const r = el.getBoundingClientRect();
  const w = Math.max(0, Math.round(r.width - glassBleedPx(el)));
  return Number.isFinite(w) && w > 0 ? w : sidebarWidthDefault;
}

const leftPanelWidthRaw = rootStyle.getPropertyValue('--left-panel-width');
const leftPanelWidthValue = Number.parseFloat(leftPanelWidthRaw || '');
const leftPanelWidthDefault = Number.isFinite(leftPanelWidthValue) ? Math.max(0, leftPanelWidthValue) : 260;
const rightPanelWidthRaw = rootStyle.getPropertyValue('--sidebar-width');
const rightPanelWidthValue = Number.parseFloat(rightPanelWidthRaw || '');
const rightPanelWidthDefault = Number.isFinite(rightPanelWidthValue) ? Math.max(0, rightPanelWidthValue) : 260;
// (the columns' extra reach for the glass shadow, layout.css; not part of the panels)
function glassBleedPx(el) {
  const v = Number.parseFloat(getComputedStyle(el).getPropertyValue('--glass-bleed'));
  return Number.isFinite(v) ? v : 0;
}
function getLeftPanelWidthPx() {
  const el = document.getElementById('leftPanel');
  if (!el) return leftPanelWidthDefault;
  const r = el.getBoundingClientRect();
  const w = Math.max(0, Math.round(r.width - glassBleedPx(el)));
  return Number.isFinite(w) && w > 0 ? w : leftPanelWidthDefault;
}
function getRightPanelWidthPx() {
  const el = document.getElementById('sidebar');
  if (!el) return rightPanelWidthDefault;
  const r = el.getBoundingClientRect();
  const w = Math.max(0, Math.round(r.width - glassBleedPx(el)));
  return Number.isFinite(w) && w > 0 ? w : rightPanelWidthDefault;
}

// The center of the area between the side panels (client pixels): where the 2D
// view centers its image, and where the 3D view centers its orbit.
window.__viewerVisibleCenter = () => {
  const m = getViewportSize();
  return { x: m.leftInset + m.visibleWidth / 2, y: m.height / 2 };
};

function getViewportSize() {
  // Use the true viewport size to avoid layout effects from scrolling sidebar
  const baseWidth = Math.max(1, Math.floor(window.innerWidth || document.documentElement.clientWidth || 1));
  const h = Math.max(1, Math.floor(window.innerHeight || document.documentElement.clientHeight || 1));
  const leftInset = getLeftPanelWidthPx();
  const rightInset = getRightPanelWidthPx();
  const visibleWidth = Math.max(1, baseWidth - leftInset - rightInset);
  return {
    width: baseWidth,
    height: h,
    visibleWidth,
    leftInset,
    rightInset,
  };
}


let accentLiveTimer = null;
function markAccentLive() {
  // Flag the document so layout.css suppresses background/color transitions
  // during rapid accent updates (slider drag). Debounced so a one-shot
  // change snaps too, but hover/click animations resume ~140ms after the
  // last accent update — well past any pointerup.
  const root = document.documentElement;
  if (!root) return;
  root.classList.add('accent-live');
  if (accentLiveTimer) clearTimeout(accentLiveTimer);
  accentLiveTimer = setTimeout(() => {
    root.classList.remove('accent-live');
    accentLiveTimer = null;
  }, 140);
}

// A light accent (dark text on it) marks the root with .accent-light: knobs that
// sit on an accent fill (value pills, round slider knobs, an on toggle's knob,
// the dropdown indicator) are then cutouts showing the panel through the accent,
// with text on them in the panel's text color. On a dark accent they stay white.
// The color the panels actually render: their translucent surface over the
// viewer's background (what their backdrop blur sees). Text and icons on a light
// accent use it, so they match the see-through knobs, which show the panel itself.
function panelRenderedColor() {
  const nums = (c) => (String(c).match(/[\d.]+/g) || []).map(Number);
  const [sr, sg, sb, sa = 1] = nums(getComputedStyle(document.documentElement).getPropertyValue('--panel-surface'));
  const viewerEl = document.getElementById('viewer');
  const [br, bg, bb] = nums(viewerEl ? getComputedStyle(viewerEl).backgroundColor : 'rgb(17, 17, 17)');
  if (![sr, sg, sb, br, bg, bb].every(Number.isFinite)) return null;
  const mix = (s, b) => Math.round(sa * s + (1 - sa) * b);
  return [mix(sr, br), mix(sg, bg), mix(sb, bb)];
}
function updateAccentCutout() {
  if (!rootStyleWrite) return;
  const c = panelRenderedColor();
  // dark panels: the panel's rendered gray; light panels keep the dark ink (a light
  // gray on a bright accent would not read)
  if (c && (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255 < 0.5) {
    rootStyleWrite.setProperty('--accent-cutout', `rgb(${c[0]}, ${c[1]}, ${c[2]})`);
  } else {
    rootStyleWrite.removeProperty('--accent-cutout');
  }
}
// Light / dark: follows the OS until a theme is chosen with the toggle in the
// bottom-left corner (stored; right-click it to follow the OS again). The
// choice sets data-theme on the root (layout.css) and the color-scheme the
// browser uses for its own controls.
const THEME_KEY = 'ocdkit-theme';
function storedTheme() {
  try { const t = localStorage.getItem(THEME_KEY); return t === 'light' || t === 'dark' ? t : null; } catch (e) { return null; }
}
function effectiveTheme() {
  const t = storedTheme();
  if (t) return t;
  return window.matchMedia && matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}
window.__viewerIsLightTheme = () => effectiveTheme() === 'light';
// The image backdrop (--viewer-bg) as 0..1 rgb, for the native shader's light path.
let viewerBackdropCache = null;
function viewerBackdropRgb() {
  if (viewerBackdropCache) return viewerBackdropCache;
  const el = document.getElementById('viewer');
  const m = el && /rgba?\(([^)]+)\)/.exec(getComputedStyle(el).backgroundColor || '');
  const p = m ? m[1].split(',').map((x) => parseFloat(x) / 255) : [0.91, 0.91, 0.91];
  viewerBackdropCache = [p[0], p[1], p[2]];
  return viewerBackdropCache;
}
// Tell every image renderer which backdrop it is on: the 2D image layer, the 3D
// volume, the HDR controls (suspended on light) and the native WebGL image.
function applyThemeToImage() {
  const light = effectiveTheme() === 'light';
  viewerBackdropCache = null;
  if (typeof window.__viewerOnTheme === 'function') { try { window.__viewerOnTheme(light); } catch (e) {} }
  if (window.OcdHdr && OcdHdr.setOnLight) { try { OcdHdr.setOnLight(light); } catch (e) {} }
  if (window.OcdHdrUI && OcdHdrUI.setLight) { try { OcdHdrUI.setLight(light); } catch (e) {} }
  try { scheduleDraw(); } catch (e) { /* not ready */ }
}
function onThemeChanged() {
  applyThemeToImage();
  requestAnimationFrame(() => {
    updateAccentCutout();
    try { renderHistogram(); } catch (e) { /* not ready */ }
    if (typeof window.__refreshCmapIcon === 'function') { try { window.__refreshCmapIcon(); } catch (e) {} }
    syncThemeToggle();
  });
}
function applyTheme(t) {
  const root = document.documentElement;
  const set = () => {
    if (t) { root.dataset.theme = t; root.style.colorScheme = t; } else { delete root.dataset.theme; root.style.colorScheme = ''; }
    try { if (t) localStorage.setItem(THEME_KEY, t); else localStorage.removeItem(THEME_KEY); } catch (e) {}
    onThemeChanged();
  };
  // the macOS desktop window switches its own appearance first (the glass
  // follows it), then the page, in one crossfade
  if (typeof window.__switchNativeAppearance === 'function') window.__switchNativeAppearance(t || '', set);
  else set();
}
const SUN_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M8 12a4 4 0 1 0 8 0a4 4 0 1 0 -8 0"/><path d="M3 12h1m8 -9v1m8 8h1m-9 8v1m-6.4 -15.4l.7 .7m12.1 -.7l-.7 .7m0 11.4l.7 .7m-12.1 -.7l-.7 .7"/></svg>';
const MOON_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
  + '<path d="M12 3c.132 0 .263 0 .393 0a7.5 7.5 0 0 0 7.92 12.446a9 9 0 1 1 -8.313 -12.454l0 .008"/></svg>';
let themeToggle = null;
function syncThemeToggle() {
  if (!themeToggle) return;
  const t = effectiveTheme();
  themeToggle.innerHTML = t === 'light' ? SUN_ICON : MOON_ICON;   // (the theme in use)
  const follows = !storedTheme();
  themeToggle.title = (t === 'light' ? 'Light' : 'Dark') + ' theme' + (follows ? ' (following the system)' : '')
    + '. Click for ' + (t === 'light' ? 'dark' : 'light') + '; right-click to follow the system.';
  themeToggle.setAttribute('aria-label', 'Switch to ' + (t === 'light' ? 'dark' : 'light') + ' theme');
  if (typeof window.__syncNativeAppearance === 'function') window.__syncNativeAppearance();
}
// The macOS desktop window's title bar pill (html[data-titlebar="inset"]): show the
// window title in it, and tell the window where it is, so the native side keeps the
// traffic lights and the drag area on it (ocdkit/viewer/mac_chrome.py).
(function initWindowBar() {
  const bar = document.getElementById('windowBar');
  if (!bar || document.documentElement.dataset.titlebar !== 'inset') return;
  const title = new URLSearchParams(location.search).get('title');
  const label = bar.querySelector('.window-bar-title');
  if (label && title) label.textContent = title;
  let last = '';
  // The pill lines up with the panels below it: same left edge, same width (the
  // column's scrollbar, when there is one, narrows the panels but not the column).
  const firstPanel = () => document.querySelector('#leftPanel .panel-section');
  const fit = () => {
    const p = firstPanel();
    const r = p && p.getBoundingClientRect();
    if (!r || !r.width) return;
    bar.style.left = `${r.left}px`;
    bar.style.width = `${r.width}px`;
  };
  const report = () => {
    fit();
    const api = window.pywebview && window.pywebview.api;
    if (!api || typeof api.set_window_bar_rect !== 'function') return;
    const r = bar.getBoundingClientRect();
    if (!r.width || !r.height) return;   // (hidden, e.g. in full screen)
    const key = [r.left, r.top, r.width, r.height].map((v) => v.toFixed(1)).join(',');
    if (key === last) return;
    last = key;
    api.set_window_bar_rect(r.left, r.top, r.width, r.height);
  };
  if (typeof ResizeObserver === 'function') {
    const ro = new ResizeObserver(report);
    ro.observe(bar);
    if (firstPanel()) ro.observe(firstPanel());
  }
  // The window's appearance follows the page's theme (the glass follows the
  // window). WebKit keeps the glass it already built in the old appearance, so
  // after each change the material comes off for one frame and is built again.
  const root = document.documentElement;
  let sent = null;   // the appearance last given to the window
  const nativeApi = () => {
    const api = window.pywebview && window.pywebview.api;
    return api && typeof api.set_appearance === 'function' ? api : null;
  };
  const rebuildGlass = () => {
    root.dataset.glassRefresh = '';
    requestAnimationFrame(() => requestAnimationFrame(() => { delete root.dataset.glassRefresh; }));
  };
  // a theme switch: the window first (crossfading from the current look), then
  // the page's colors and the new glass, in the same frame
  window.__switchNativeAppearance = (theme, applyPage) => {
    const api = nativeApi();
    if (!api) { applyPage(); return; }
    sent = theme;
    Promise.resolve(api.set_appearance(theme, true)).catch(() => {}).then(() => {
      applyPage();
      rebuildGlass();
    });
  };
  window.__syncNativeAppearance = () => {
    const api = nativeApi();
    const theme = storedTheme() || '';
    if (!api || theme === sent) return;
    sent = theme;
    Promise.resolve(api.set_appearance(theme, false)).catch(() => {}).then(rebuildGlass);
  };
  window.addEventListener('pywebviewready', () => { last = ''; sent = null; report(); window.__syncNativeAppearance(); });
  window.addEventListener('resize', report);
  report();
})();
(function initThemeToggle() {
  const t = storedTheme();
  if (t) { document.documentElement.dataset.theme = t; document.documentElement.style.colorScheme = t; }
  themeToggle = document.getElementById('themeToggle');   // (the Image header, beside Home)
  if (!themeToggle) return;
  themeToggle.addEventListener('click', () => applyTheme(effectiveTheme() === 'light' ? 'dark' : 'light'));
  themeToggle.addEventListener('contextmenu', (e) => { e.preventDefault(); applyTheme(null); });
  syncThemeToggle();
})();
try {
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (!storedTheme()) onThemeChanged(); });
} catch (_) { /* old browsers */ }
requestAnimationFrame(updateAccentCutout);   // (also when the saved accent was restored before this ran)

function setAccentKnobColors(ink) {
  const darkInk = !/^#f/i.test(String(ink).trim());
  document.documentElement.classList.toggle('accent-light', darkInk);
  updateAccentCutout();
  // text and icons on a light accent: the cutout color (the panel's own gray in
  // dark mode, so they match the see-through knobs; the dark ink in light mode)
  if (darkInk && rootStyleWrite) rootStyleWrite.setProperty('--accent-ink', 'var(--accent-cutout, ' + ink + ')');
}

function updateAccentColorsFromRgb(rgb) {
  if (!rootStyleWrite || !Array.isArray(rgb) || rgb.length < 3) {
    return;
  }
  const base = rgbToCss(rgb);
  const hover = rgbToCss(lightenRgb(rgb));
  const ink = readableTextColor(rgb);
  markAccentLive();
  rootStyleWrite.setProperty('--accent-color', base);
  rootStyleWrite.setProperty('--accent-hover', hover);
  rootStyleWrite.setProperty('--accent-ink', ink);
  setAccentKnobColors(ink);
  accentColor = base;
  // Persist accent for instant restore on reload (avoids yellow flash)
  try {
    localStorage.setItem('__viewer_accent', JSON.stringify({ c: base, h: hover, k: ink }));
  } catch (_) {}
  if (typeof renderHistogram === 'function') {
    renderHistogram();
  }
}

function resetAccentColors() {
  if (!rootStyleWrite) {
    return;
  }
  markAccentLive();
  rootStyleWrite.setProperty('--accent-color', accentColorDefault);
  rootStyleWrite.setProperty('--accent-hover', accentHoverDefault);
  const parsed = parseCssColor(accentColorDefault);
  if (parsed) {
    rootStyleWrite.setProperty('--accent-ink', readableTextColor(parsed));
    setAccentKnobColors(readableTextColor(parsed));
  }
  accentColor = accentColorDefault;
  try { localStorage.removeItem('__viewer_accent'); } catch (_) {}
  if (typeof renderHistogram === 'function') {
    renderHistogram();
  }
}
const accentColorDefault = (rootStyle.getPropertyValue('--accent-color') || '#d8a200').trim();
const accentHoverDefault = (rootStyle.getPropertyValue('--accent-hover') || '#f3c54a').trim();
let accentColor = accentColorDefault;
const histogramWindowColor = (rootStyle.getPropertyValue('--histogram-window-color') || 'rgba(140, 140, 140, 0.35)').trim();
const panelTextColor = (rootStyle.getPropertyValue('--panel-text-color') || '#f4f4f4').trim();
// Custom cursor assets and override control
let cursorOverride = null;
let cursorOverrideTimer = null;
// 3x larger dot cursor (48px box, ~12px radius)
const dotCursorCss = buildDotCursorCss(48, [128, 128, 128, 0.5]);
function setCursorTemporary(style, durationMs = 400) {
  cursorOverride = style;
  updateCursor();
  if (cursorOverrideTimer) {
    clearTimeout(cursorOverrideTimer);
  }
  if (style) {
    cursorOverrideTimer = setTimeout(() => {
      if (cursorOverride === style) {
        cursorOverride = null;
        updateCursor();
      }
    }, Math.max(50, durationMs | 0));
  }
}
function setCursorHold(style) {
  if (cursorOverrideTimer) {
    clearTimeout(cursorOverrideTimer);
    cursorOverrideTimer = null;
  }
  cursorOverride = style;
  updateCursor();
}
function clearCursorOverride() {
  if (cursorOverrideTimer) {
    clearTimeout(cursorOverrideTimer);
    cursorOverrideTimer = null;
  }
  cursorOverride = null;
  updateCursor();
}

const offscreen = document.createElement('canvas');
offscreen.width = imgWidth;
offscreen.height = imgHeight;
const offCtx = offscreen.getContext('2d');

const maskCanvas = document.createElement('canvas');
maskCanvas.width = imgWidth;
maskCanvas.height = imgHeight;
const maskCtx = maskCanvas.getContext('2d');
let maskData = maskCtx.createImageData(imgWidth, imgHeight);
let maskValues = new Uint32Array(imgWidth * imgHeight);
let maskHasNonZero = false;
// Outline state bitmap (1 = boundary), used to modulate per-pixel alpha in mask rendering
let outlineState = new Uint8Array(maskValues.length);
const MASK_DISPLAY_MODES = {
  OUTLINED: 'outlined',
  SOLID: 'solid',
  OUTLINE: 'outline',
  HIDDEN: 'hidden',
};
// Volumes default to clean EDGES (outline-only); flat 2D images keep outline+fill.
let maskDisplayMode = (typeof CONFIG !== 'undefined' && CONFIG && CONFIG.isVolume)
  ? MASK_DISPLAY_MODES.OUTLINE
  : MASK_DISPLAY_MODES.OUTLINED;
let outlinesVisible = true; // derives from maskDisplayMode

function normalizeMaskDisplayMode(value) {
  if (value === MASK_DISPLAY_MODES.SOLID || value === MASK_DISPLAY_MODES.OUTLINE || value === MASK_DISPLAY_MODES.HIDDEN) {
    return value;
  }
  return MASK_DISPLAY_MODES.OUTLINED;
}
let viewStateDirty = false;
const imageInfo = document.getElementById('imageInfo');
let webglPipeline = null;
let webglPipelineReady = false;
let pendingMaskTextureFull = false;
let pendingOutlineTextureFull = false;
const maskDirtyRegions = [];
const outlineDirtyRegions = [];
let maskTextureFullDirty = false;
let outlineTextureFullDirty = false;
let maskValueClampWarned = false;
let flowOverlayImage = null;
let flowOverlaySource = null;
let distanceOverlayImage = null;
let distanceOverlaySource = null;
let pointsOverlayInfo = null;
let pointsOverlayData = null;
let selectedPointCoords = [];
let selectedPointIndices = new Set();
const POINT_SELECT_COLOR = [255, 64, 64, 255];
const POINT_DEFAULT_COLOR = [255, 255, 255, 255];
const POINT_PICK_RADIUS = 6;
let vectorOverlayInfo = null;
let vectorOverlayData = null;
let showFlowOverlay = false;
let showDistanceOverlay = false;
let showPointsOverlay = false;
let showVectorOverlay = false;
let vectorOverlayPreferred = false;
const DEFAULT_AFFINITY_STEPS = [
  [-1, -1],
  [-1, 0],
  [-1, 1],
  [0, -1],
  [0, 1],
  [1, -1],
  [1, 0],
  [1, 1],
];
// Overlay color: use pure white for all affinity segments
const AFFINITY_LINE_ALPHA = 1.0;
const AFFINITY_OVERLAY_COLOR = 'rgba(255, 255, 255, 1)';
// Enable WebGL overlay for affinity graph rendering
const USE_WEBGL_OVERLAY = true;
// WebGL overlay quality controls (configurable via __VIEWER_CONFIG__)
const OVERLAY_MSAA_ENABLED = CONFIG.webglOverlayMsaa ?? false;
const OVERLAY_MSAA_SAMPLES = Math.max(1, Math.min(CONFIG.webglOverlayMsaaSamples ?? 2, 8));
const OVERLAY_FXAA_ENABLED = CONFIG.webglOverlayFxaa ?? false;
const OVERLAY_TAA_ENABLED = CONFIG.webglOverlayTaa ?? false;
const OVERLAY_TAA_BLEND = Math.max(0, Math.min(typeof CONFIG.webglOverlayTaaBlend === 'number' ? CONFIG.webglOverlayTaaBlend : 0.18, 1));
const FXAA_SUBPIX = CONFIG.webglOverlayFxaaSubpixel ?? 0.75;
const FXAA_EDGE_THRESHOLD = CONFIG.webglOverlayFxaaEdgeThreshold ?? 0.125;
const FXAA_EDGE_THRESHOLD_MIN = CONFIG.webglOverlayFxaaEdgeThresholdMin ?? 1 / 12;
const OVERLAY_PIXEL_FADE_CUTOFF = Math.max(0.0001, typeof CONFIG.webglOverlayPixelFadeCutoff === 'number' ? CONFIG.webglOverlayPixelFadeCutoff : 10);
const POINTS_OVERLAY_ALPHA = 0.35;
const VECTOR_OVERLAY_ALPHA = 0.35;
const VECTOR_ARROW_LENGTH = 4;
const VECTOR_ARROW_WIDTH = 2;
const OVERLAY_GENERATE_MIPS = CONFIG.webglOverlayGenerateMips ?? false;
const OVERLAY_CONTEXT_ATTRIBUTES = {
  antialias: true,
  premultipliedAlpha: true,
  alpha: true,
  desynchronized: true,
  preserveDrawingBuffer: false,
};
const FLOOD_REBUILD_THRESHOLD_RAW = CONFIG.webglFloodRebuildThreshold ?? 0.35;
const FLOOD_REBUILD_THRESHOLD = Math.min(1, Math.max(0, FLOOD_REBUILD_THRESHOLD_RAW));
// Live WebGL overlay updates during painting (toggle visibility of edges)
const LIVE_AFFINITY_OVERLAY_UPDATES = true;
// Batch GPU uploads to once per frame
const BATCH_LIVE_OVERLAY_UPDATES = true;
// If live updates are enabled, do not defer
const DEFER_AFFINITY_OVERLAY_DURING_PAINT = !LIVE_AFFINITY_OVERLAY_UPDATES;

// Use coalesced pointer events for denser brush sampling on fast motion
const USE_COALESCED_EVENTS = true;
// Throttle mask redraw + draw() to once per animation frame during paint
const THROTTLE_DRAW_DURING_PAINT = true;
let paintingFrameScheduled = false;
let needsMaskRedraw = false;
const DEBUG_COUNTERS = {
  draw: 0,
  requestPaintFrame: 0,
  flushMaskTextureUpdates: 0,
  applyMaskRedrawImmediate: 0,
  affinityUpdateLastMs: 0,
};
const DEBUG_DIRTY_TRACKER = {
  maskCalls: 0,
  maskLastCount: 0,
  maskLastRect: null,
  maskFullDirtyTransitions: 0,
  maskPendingRegions: 0,
  maskUploads: 0,
  maskLastUploadRect: null,
  outlineCalls: 0,
  outlineLastCount: 0,
  outlineLastRect: null,
  outlineFullDirtyTransitions: 0,
  outlinePendingRegions: 0,
  outlineUploads: 0,
  outlineLastUploadRect: null,
  flushCalls: 0,
  lastFlushUsedFullMask: false,
  lastFlushMaskRegions: 0,
  lastFlushUsedFullOutline: false,
  lastFlushOutlineRegions: 0,
};

function requestPaintFrame() {
  DEBUG_COUNTERS.requestPaintFrame += 1;
  if (!THROTTLE_DRAW_DURING_PAINT) {
    if (typeof paintingApi.flushPendingAffinityUpdates === 'function') {
      paintingApi.flushPendingAffinityUpdates();
    }
    if (needsMaskRedraw) {
      if (isWebglPipelineActive()) {
        flushMaskTextureUpdates();
      } else {
        redrawMaskCanvas();
      }
      needsMaskRedraw = false;
    }
    draw();
    return;
  }
  if (paintingFrameScheduled) {
    return;
  }
  paintingFrameScheduled = true;
  requestAnimationFrame(() => {
    paintingFrameScheduled = false;
    if (typeof paintingApi.flushPendingAffinityUpdates === 'function') {
      paintingApi.flushPendingAffinityUpdates();
    }
    if (needsMaskRedraw) {
      if (isWebglPipelineActive()) {
        flushMaskTextureUpdates();
      } else {
        redrawMaskCanvas();
      }
      needsMaskRedraw = false;
    }
    draw();
  });
}

function isWebglPipelineActive() {
  return Boolean(webglPipelineReady && webglPipeline && webglPipeline.gl);
}

function applyMaskRedrawImmediate() {
  DEBUG_COUNTERS.applyMaskRedrawImmediate += 1;
  if (!needsMaskRedraw) {
    return;
  }
  if (isWebglPipelineActive()) {
    flushMaskTextureUpdates();
  } else {
    redrawMaskCanvas();
  }
  needsMaskRedraw = false;
}


ViewerFileNav.init({
  getSessionId: function () { return sessionId; },
  saveBeforeNavigate: function () { return saveViewerState({ immediate: true }); },
  onReinitialize: function (config) { reinitializeForNewImage(config); },
});

let _dragAndDropReady = false;
function setupDragAndDrop() {
  if (_dragAndDropReady) { return; }
  ViewerFileNav.setupDragAndDrop(viewer, dropOverlay);
  _dragAndDropReady = true;
}


function rectFromIndices(indices) {
  if (!indices) {
    return null;
  }
  const total = Array.isArray(indices) || indices instanceof Uint32Array || indices instanceof Uint16Array
    || indices instanceof Uint8Array ? indices.length : 0;
  if (total === 0) {
    return null;
  }
  let minX = imgWidth;
  let maxX = -1;
  let minY = imgHeight;
  let maxY = -1;
  const width = imgWidth | 0;
  for (let i = 0; i < total; i += 1) {
    const idx = indices[i] | 0;
    if (idx < 0 || idx >= maskValues.length) {
      continue;
    }
    const y = (idx / width) | 0;
    const x = idx - y * width;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  if (maxX < minX || maxY < minY) {
    return null;
  }
  return {
    x: minX,
    y: minY,
    width: (maxX - minX + 1),
    height: (maxY - minY + 1),
  };
}

function appendDirtyRect(list, rect) {
  if (!rect || !list) {
    return;
  }
  list.push(rect);
}

function markMaskTextureFullDirty() {
  DEBUG_DIRTY_TRACKER.maskFullDirtyTransitions += 1;
  if (!isWebglPipelineActive()) {
    pendingMaskTextureFull = true;
    needsMaskRedraw = true;
    return;
  }
  pendingMaskTextureFull = false;
  maskTextureFullDirty = true;
  maskDirtyRegions.length = 0;
  DEBUG_DIRTY_TRACKER.maskPendingRegions = 0;
  needsMaskRedraw = true;
}

function markOutlineTextureFullDirty() {
  DEBUG_DIRTY_TRACKER.outlineFullDirtyTransitions += 1;
  if (!isWebglPipelineActive()) {
    pendingOutlineTextureFull = true;
    needsMaskRedraw = true;
    return;
  }
  pendingOutlineTextureFull = false;
  outlineTextureFullDirty = true;
  outlineDirtyRegions.length = 0;
  DEBUG_DIRTY_TRACKER.outlinePendingRegions = 0;
  needsMaskRedraw = true;
}

function applyPendingFullTextureUpdates() {
  if (!isWebglPipelineActive()) {
    return;
  }
  if (pendingMaskTextureFull) {
    pendingMaskTextureFull = false;
    maskTextureFullDirty = true;
    maskDirtyRegions.length = 0;
    needsMaskRedraw = true;
  }
  if (pendingOutlineTextureFull) {
    pendingOutlineTextureFull = false;
    outlineTextureFullDirty = true;
    outlineDirtyRegions.length = 0;
    needsMaskRedraw = true;
  }
}

function markMaskIndicesDirty(indices) {
  DEBUG_DIRTY_TRACKER.maskCalls += 1;
  DEBUG_DIRTY_TRACKER.maskLastCount = indices && typeof indices.length === 'number' ? (indices.length | 0) : 0;
  DEBUG_DIRTY_TRACKER.maskLastRect = null;
  if (!isWebglPipelineActive()) {
    redrawMaskCanvas();
    return;
  }
  if (!indices || maskTextureFullDirty) {
    markMaskTextureFullDirty();
    return;
  }
  const rect = rectFromIndices(indices);
  if (!rect) {
    return;
  }
  DEBUG_DIRTY_TRACKER.maskLastRect = Object.assign({}, rect);
  const area = rect.width * rect.height;
  const totalArea = Math.max(1, imgWidth * imgHeight);
  if (area >= totalArea * 0.8) {
    markMaskTextureFullDirty();
    return;
  }
  appendDirtyRect(maskDirtyRegions, rect);
  DEBUG_DIRTY_TRACKER.maskPendingRegions = maskDirtyRegions.length;
  needsMaskRedraw = true;
}

function markOutlineIndicesDirty(indices) {
  DEBUG_DIRTY_TRACKER.outlineCalls += 1;
  DEBUG_DIRTY_TRACKER.outlineLastCount = indices && typeof indices.length === 'number' ? (indices.length | 0) : 0;
  DEBUG_DIRTY_TRACKER.outlineLastRect = null;
  if (!isWebglPipelineActive()) {
    redrawMaskCanvas();
    return;
  }
  if (!indices || outlineTextureFullDirty) {
    markOutlineTextureFullDirty();
    return;
  }
  const rect = rectFromIndices(indices);
  if (!rect) {
    return;
  }
  DEBUG_DIRTY_TRACKER.outlineLastRect = Object.assign({}, rect);
  const area = rect.width * rect.height;
  const totalArea = Math.max(1, imgWidth * imgHeight);
  if (area >= totalArea * 0.8) {
    markOutlineTextureFullDirty();
    return;
  }
  appendDirtyRect(outlineDirtyRegions, rect);
  DEBUG_DIRTY_TRACKER.outlinePendingRegions = outlineDirtyRegions.length;
  needsMaskRedraw = true;
}

function getDisplayValueForIndex(index) {
  if (index < 0 || index >= maskValues.length) {
    return 0;
  }
  let value = maskValues[index] | 0;
  if (value < 0) {
    value = 0;
  }
  if (value > 0xffff) {
    if (!maskValueClampWarned) {
      console.warn('Mask value exceeds 16-bit range; clamping for GPU upload.');
      maskValueClampWarned = true;
    }
    value = 0xffff;
  }
  return value;
}

function ensureScratchBuffer(pipeline, kind, size) {
  if (!pipeline) {
    return null;
  }
  const channels = kind === 'mask' ? 2 : 1;
  const bytesNeeded = size * channels;
  const key = kind === 'mask' ? 'maskScratch' : 'outlineScratch';
  let buffer = pipeline[key];
  if (!buffer || buffer.length < bytesNeeded) {
    buffer = new Uint8Array(bytesNeeded);
    pipeline[key] = buffer;
  }
  return buffer;
}

function uploadMaskRegion(rect) {
  if (!isWebglPipelineActive() || !rect || !webglPipeline || !webglPipeline.maskTexture) {
    return;
  }
  const { gl } = webglPipeline;
  const area = rect.width * rect.height;
  if (area <= 0) {
    return;
  }
  const buffer = ensureScratchBuffer(webglPipeline, 'mask', area);
  let offset = 0;
  const full = area === maskValues.length && rect.width === imgWidth;
  if (full) {                              // the whole slice, on every step through a stack
    for (let i = 0; i < area; i += 1) {
      const v = maskValues[i];
      if (v > 0xffff) { offset = -1; break; }        // (needs clamping: the loop below)
      buffer[2 * i] = v & 0xff;
      buffer[2 * i + 1] = v >> 8;
    }
  }
  for (let row = 0; row < ((full && offset === 0) ? 0 : rect.height); row += 1) {
    if (row === 0) offset = 0;
    const baseIndex = (rect.y + row) * imgWidth + rect.x;
    for (let col = 0; col < rect.width; col += 1) {
      const idx = baseIndex + col;
      const value = getDisplayValueForIndex(idx);
      buffer[offset] = value & 0xff;
      buffer[offset + 1] = (value >> 8) & 0xff;
      offset += 2;
    }
  }
  gl.bindTexture(gl.TEXTURE_2D, webglPipeline.maskTexture);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, rect.x, rect.y, rect.width, rect.height, gl.RG, gl.UNSIGNED_BYTE, buffer.subarray(0, area * 2));
  gl.bindTexture(gl.TEXTURE_2D, null);
  DEBUG_DIRTY_TRACKER.maskUploads += 1;
  DEBUG_DIRTY_TRACKER.maskLastUploadRect = Object.assign({}, rect);
}

function uploadOutlineRegion(rect) {
  if (!isWebglPipelineActive() || !rect || !webglPipeline || !webglPipeline.outlineTexture) {
    return;
  }
  const { gl } = webglPipeline;
  const area = rect.width * rect.height;
  if (area <= 0) {
    return;
  }
  const buffer = ensureScratchBuffer(webglPipeline, 'outline', area);
  let offset = 0;
  for (let row = 0; row < rect.height; row += 1) {
    const baseIndex = (rect.y + row) * imgWidth + rect.x;
    for (let col = 0; col < rect.width; col += 1) {
      const idx = baseIndex + col;
      buffer[offset] = outlineState[idx] ? 255 : 0;
      offset += 1;
    }
  }
  gl.bindTexture(gl.TEXTURE_2D, webglPipeline.outlineTexture);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, rect.x, rect.y, rect.width, rect.height, gl.RED, gl.UNSIGNED_BYTE, buffer.subarray(0, area));
  gl.bindTexture(gl.TEXTURE_2D, null);
  DEBUG_DIRTY_TRACKER.outlineUploads += 1;
  DEBUG_DIRTY_TRACKER.outlineLastUploadRect = Object.assign({}, rect);
}

function uploadFullMaskTexture() {
  if (!isWebglPipelineActive() || !webglPipeline) {
    return;
  }
  uploadMaskRegion({
    x: 0,
    y: 0,
    width: imgWidth,
    height: imgHeight,
  });
  maskTextureFullDirty = false;
  DEBUG_DIRTY_TRACKER.maskUploads += 1;
  DEBUG_DIRTY_TRACKER.maskLastUploadRect = { x: 0, y: 0, width: imgWidth, height: imgHeight };
}

function uploadFullOutlineTexture() {
  if (!isWebglPipelineActive() || !webglPipeline) {
    return;
  }
  uploadOutlineRegion({
    x: 0,
    y: 0,
    width: imgWidth,
    height: imgHeight,
  });
  outlineTextureFullDirty = false;
  DEBUG_DIRTY_TRACKER.outlineUploads += 1;
  DEBUG_DIRTY_TRACKER.outlineLastUploadRect = { x: 0, y: 0, width: imgWidth, height: imgHeight };
}

function flushMaskTextureUpdates() {
  DEBUG_COUNTERS.flushMaskTextureUpdates += 1;
  DEBUG_DIRTY_TRACKER.flushCalls += 1;
  applyPendingFullTextureUpdates();
  if (!isWebglPipelineActive()) {
    return;
  }
  if (!webglPipeline || !webglPipeline.gl) {
    return;
  }
  const usedFullMask = maskTextureFullDirty;
  const usedFullOutline = outlineTextureFullDirty;
  const maskRegionsBefore = maskDirtyRegions.length;
  const outlineRegionsBefore = outlineDirtyRegions.length;
  if (maskTextureFullDirty) {
    uploadFullMaskTexture();
    maskDirtyRegions.length = 0;
    DEBUG_DIRTY_TRACKER.maskPendingRegions = 0;
  } else {
    for (let i = 0; i < maskDirtyRegions.length; i += 1) {
      uploadMaskRegion(maskDirtyRegions[i]);
    }
    maskDirtyRegions.length = 0;
    DEBUG_DIRTY_TRACKER.maskPendingRegions = 0;
  }
  if (outlineTextureFullDirty) {
    uploadFullOutlineTexture();
    outlineDirtyRegions.length = 0;
    DEBUG_DIRTY_TRACKER.outlinePendingRegions = 0;
  } else {
    for (let i = 0; i < outlineDirtyRegions.length; i += 1) {
      uploadOutlineRegion(outlineDirtyRegions[i]);
    }
    outlineDirtyRegions.length = 0;
    DEBUG_DIRTY_TRACKER.outlinePendingRegions = 0;
  }
  DEBUG_DIRTY_TRACKER.lastFlushUsedFullMask = usedFullMask;
  DEBUG_DIRTY_TRACKER.lastFlushMaskRegions = maskRegionsBefore;
  DEBUG_DIRTY_TRACKER.lastFlushUsedFullOutline = usedFullOutline;
  DEBUG_DIRTY_TRACKER.lastFlushOutlineRegions = outlineRegionsBefore;
}

const PIPELINE_VERTEX_SHADER = `#version 300 es
layout (location = 0) in vec2 a_position;
layout (location = 1) in vec2 a_texCoord;

uniform mat3 u_matrix;
out vec2 v_texCoord;

void main() {
  vec3 pos = u_matrix * vec3(a_position, 1.0);
  gl_Position = vec4(pos.xy, 0.0, 1.0);
  v_texCoord = a_texCoord;
}
`;

const PIPELINE_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_texCoord;
out vec4 outColor;

uniform sampler2D u_baseSampler;
uniform sampler2D u_maskSampler;
uniform sampler2D u_outlineSampler;
uniform sampler2D u_flowSampler;
uniform sampler2D u_distanceSampler;
uniform sampler2D u_pointsSampler;
uniform sampler2D u_paletteSampler;
uniform sampler2D u_imageCmapSampler;

uniform float u_maskOpacity;
uniform float u_maskVisible;
uniform float u_outlinesVisible;
uniform float u_maskStyle;
uniform float u_imageVisible;
uniform float u_baseAlpha;   // 1 = opaque (default); 0 = transparent base so an
                             // external image layer (HDR overlay) shows through.
uniform float u_flowVisible;
uniform float u_flowOpacity;
uniform float u_distanceVisible;
uniform float u_distanceOpacity;
uniform float u_pointsVisible;
uniform float u_pointsOpacity;
uniform float u_colorOffset;
uniform float u_paletteSize;
uniform float u_usePalette;
uniform float u_imageCmapType;
uniform float u_onLight;     // the light theme: colormap reversed, opacity from the value
uniform vec3 u_lightBg;      // ...over this backdrop (--viewer-bg)

vec3 sinebow(float t) {
  float angle = 6.28318530718 * fract(t);
  float r = sin(angle) * 0.5 + 0.5;
  float g = sin(angle + 2.09439510239) * 0.5 + 0.5;
  float b = sin(angle + 4.18879020479) * 0.5 + 0.5;
  return vec3(r, g, b);
}

vec3 hashColor(float label) {
  float golden = 0.61803398875;
  float t = fract(label * golden + u_colorOffset);
  return sinebow(t);
}

vec3 paletteColor(float label) {
  float size = max(u_paletteSize, 2.0);
  // palette[0] = background; labels cycle through entries 1..size-1
  // (ViewerColormap.paletteIndex), so label 1024 is not drawn as the background
  float idx = label > 0.5 ? 1.0 + mod(label - 1.0, size - 1.0) : 0.0;
  float u = (idx + 0.5) / size;
  return texture(u_paletteSampler, vec2(u, 0.5)).rgb;
}

// Apply image colormap to grayscale value
vec3 applyImageCmap(float intensity) {
  // 0 = grayscale (passthrough)
  if (u_imageCmapType < 0.5) {
    return vec3(intensity);
  }
  // 1 = grayscale with red clipping indicator
  if (u_imageCmapType < 1.5) {
    if (intensity > 0.999) {
      return vec3(1.0, 0.0, 0.0); // Red for clipped pixels
    }
    return vec3(intensity);
  }
  // 2+ = use LUT texture
  return texture(u_imageCmapSampler, vec2(intensity, 0.5)).rgb;
}

// The image color at a value. On the light theme the colormap is reversed and laid
// over the backdrop with opacity = value (HdrColormap.onLightLut, the 3D shaders'
// imagePixel): bright material dark and opaque, empty space the backdrop.
vec3 imageColor(float intensity) {
  if (u_onLight < 0.5) return applyImageCmap(intensity);
  if (u_imageCmapType > 0.5 && u_imageCmapType < 1.5 && intensity > 0.999) return vec3(1.0, 0.0, 0.0);
  vec3 rev = u_imageCmapType < 1.5 ? vec3(1.0 - intensity) : texture(u_imageCmapSampler, vec2(1.0 - intensity, 0.5)).rgb;
  return mix(u_lightBg, rev, intensity);
}

void main() {
  vec2 baseCoord = vec2(v_texCoord.x, 1.0 - v_texCoord.y);
  // (premultiplied: the light backdrop only where the base is opaque, so it does
  // not add over the image layer when that paints the image underneath)
  vec4 baseColor = vec4(u_onLight > 0.5 ? u_lightBg * u_baseAlpha : vec3(0.0), 1.0);
  if (u_imageVisible > 0.5) {
    vec4 rawColor = texture(u_baseSampler, baseCoord);
    // Convert to grayscale intensity (use luminance for color images, or just R for grayscale)
    float intensity = dot(rawColor.rgb, vec3(0.299, 0.587, 0.114));
    // Apply colormap
    baseColor = vec4(imageColor(intensity), rawColor.a);
  }
  vec3 color = baseColor.rgb;
  float outA = u_baseAlpha;     // coverage; 1 keeps the canvas opaque (unchanged)
  if (u_maskVisible > 0.5 && u_maskOpacity > 0.0) {
    vec2 packed = texture(u_maskSampler, v_texCoord).rg;
    float low = floor(packed.r * 255.0 + 0.5);
    float high = floor(packed.g * 255.0 + 0.5);
    float label = low + high * 256.0;
    if (label > 0.5) {
      float alpha = clamp(u_maskOpacity, 0.0, 1.0);
      float outline = 0.0;
      if (u_outlinesVisible > 0.5) {
        float outlineSample = texture(u_outlineSampler, v_texCoord).r;
        outline = outlineSample > 0.5 ? 1.0 : 0.0;
      }
      if (u_maskStyle > 1.5) {
        alpha = alpha * outline;
      } else if (u_maskStyle < 0.5 && u_outlinesVisible > 0.5) {
        alpha = mix(alpha * 0.5, alpha, outline);
      }
      vec3 maskColor = (u_usePalette > 0.5) ? paletteColor(label) : hashColor(label);
      color = mix(color, maskColor, alpha);
      outA = alpha + outA * (1.0 - alpha);
    }
  }
  if (u_flowVisible > 0.5) {
    vec4 overlay = texture(u_flowSampler, v_texCoord);
    float overlayAlpha = clamp(u_flowOpacity, 0.0, 1.0) * overlay.a;
    color = mix(color, overlay.rgb, overlayAlpha);
    outA = overlayAlpha + outA * (1.0 - overlayAlpha);
  }
  if (u_distanceVisible > 0.5) {
    vec4 overlay = texture(u_distanceSampler, v_texCoord);
    float overlayAlpha = clamp(u_distanceOpacity, 0.0, 1.0) * overlay.a;
    color = mix(color, overlay.rgb, overlayAlpha);
    outA = overlayAlpha + outA * (1.0 - overlayAlpha);
  }
  if (u_pointsVisible > 0.5) {
    vec4 overlay = texture(u_pointsSampler, v_texCoord);
    float overlayAlpha = clamp(u_pointsOpacity, 0.0, 1.0) * overlay.a;
    color = mix(color, overlay.rgb, overlayAlpha);
    outA = overlayAlpha + outA * (1.0 - overlayAlpha);
  }
  outColor = vec4(color, outA);
}
`;

const AFFINITY_LINE_VERTEX_SHADER = `#version 300 es
layout (location = 0) in vec2 a_position;

uniform mat3 u_matrix;

void main() {
  vec3 pos = u_matrix * vec3(a_position, 1.0);
  gl_Position = vec4(pos.xy, 0.0, 1.0);
}
`;

const AFFINITY_LINE_FRAGMENT_SHADER = `#version 300 es
precision mediump float;

uniform vec4 u_color;
uniform float u_alpha;
out vec4 outColor;

void main() {
  outColor = vec4(u_color.rgb, u_color.a * u_alpha);
}
`;

function initializeWebglPipelineResources(imageSource) {
  if (!gl || webglPipelineReady || !webglPipelineRequested) {
    return;
  }
  if (!imgWidth || !imgHeight) {
    return;
  }
  const program = createWebglProgram(gl, PIPELINE_VERTEX_SHADER, PIPELINE_FRAGMENT_SHADER);
  if (!program) {
    console.warn('Failed to create WebGL pipeline program; falling back to 2D rendering.');
    return;
  }
  const vao = gl.createVertexArray();
  const positionBuffer = gl.createBuffer();
  const texCoordBuffer = gl.createBuffer();
  const positions = new Float32Array([
    0, 0,
    imgWidth, 0,
    0, imgHeight,
    imgWidth, imgHeight,
  ]);
const texCoords = new Float32Array([
  0, 0,
  1, 0,
  0, 1,
  1, 1,
]);
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, texCoordBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, texCoords, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  const baseTexture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, baseTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (imageSource) {
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, imageSource);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  } else if (offscreen) {
    baseImageDirty = Boolean(originalImageData);   // the canvas can be behind (flushBaseImage)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, offscreen);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, imgWidth, imgHeight, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  }
  gl.bindTexture(gl.TEXTURE_2D, null);

  const maskTexture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, maskTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, imgWidth, imgHeight, 0, gl.RG, gl.UNSIGNED_BYTE, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  const outlineTexture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, outlineTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, imgWidth, imgHeight, 0, gl.RED, gl.UNSIGNED_BYTE, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  const paletteTexture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, paletteTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const paletteInitData = buildPaletteTextureData();
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, PALETTE_TEXTURE_SIZE, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, paletteInitData);
  gl.bindTexture(gl.TEXTURE_2D, null);
  paletteTextureDirty = false;

  const emptyTexture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, emptyTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
  gl.bindTexture(gl.TEXTURE_2D, null);

  const uniforms = {
    matrix: gl.getUniformLocation(program, 'u_matrix'),
    baseSampler: gl.getUniformLocation(program, 'u_baseSampler'),
    maskSampler: gl.getUniformLocation(program, 'u_maskSampler'),
    outlineSampler: gl.getUniformLocation(program, 'u_outlineSampler'),
    maskOpacity: gl.getUniformLocation(program, 'u_maskOpacity'),
    maskVisible: gl.getUniformLocation(program, 'u_maskVisible'),
    imageVisible: gl.getUniformLocation(program, 'u_imageVisible'),
    baseAlpha: gl.getUniformLocation(program, 'u_baseAlpha'),
    outlinesVisible: gl.getUniformLocation(program, 'u_outlinesVisible'),
    maskStyle: gl.getUniformLocation(program, 'u_maskStyle'),
    flowSampler: gl.getUniformLocation(program, 'u_flowSampler'),
    flowVisible: gl.getUniformLocation(program, 'u_flowVisible'),
    flowOpacity: gl.getUniformLocation(program, 'u_flowOpacity'),
    distanceSampler: gl.getUniformLocation(program, 'u_distanceSampler'),
    distanceVisible: gl.getUniformLocation(program, 'u_distanceVisible'),
    distanceOpacity: gl.getUniformLocation(program, 'u_distanceOpacity'),
    pointsSampler: gl.getUniformLocation(program, 'u_pointsSampler'),
    paletteSampler: gl.getUniformLocation(program, 'u_paletteSampler'),
    pointsVisible: gl.getUniformLocation(program, 'u_pointsVisible'),
    pointsOpacity: gl.getUniformLocation(program, 'u_pointsOpacity'),
    colorOffset: gl.getUniformLocation(program, 'u_colorOffset'),
    paletteSize: gl.getUniformLocation(program, 'u_paletteSize'),
    usePalette: gl.getUniformLocation(program, 'u_usePalette'),
    imageCmapSampler: gl.getUniformLocation(program, 'u_imageCmapSampler'),
    imageCmapType: gl.getUniformLocation(program, 'u_imageCmapType'),
    onLight: gl.getUniformLocation(program, 'u_onLight'),
    lightBg: gl.getUniformLocation(program, 'u_lightBg'),
  };
  gl.useProgram(program);
  gl.uniform1i(uniforms.baseSampler, 0);
  gl.uniform1i(uniforms.maskSampler, 1);
  gl.uniform1i(uniforms.outlineSampler, 2);
  gl.uniform1i(uniforms.flowSampler, 3);
  gl.uniform1i(uniforms.distanceSampler, 4);
  gl.uniform1i(uniforms.pointsSampler, 5);
  gl.uniform1i(uniforms.paletteSampler, 6);
  gl.uniform1i(uniforms.imageCmapSampler, 7);
  gl.uniform1f(uniforms.paletteSize, PALETTE_TEXTURE_SIZE);
  gl.uniform1f(uniforms.imageCmapType, 0.0); // Default to grayscale
  gl.useProgram(null);

  const affinityProgram = createWebglProgram(gl, AFFINITY_LINE_VERTEX_SHADER, AFFINITY_LINE_FRAGMENT_SHADER);
  let affinityUniforms = null;
  let affinityVAO = null;
  let affinityBuffer = null;
  if (affinityProgram) {
    affinityUniforms = {
      matrix: gl.getUniformLocation(affinityProgram, 'u_matrix'),
      color: gl.getUniformLocation(affinityProgram, 'u_color'),
      alpha: gl.getUniformLocation(affinityProgram, 'u_alpha'),
    };
    affinityVAO = gl.createVertexArray();
    affinityBuffer = gl.createBuffer();
    if (!affinityVAO || !affinityBuffer) {
      if (affinityVAO) gl.deleteVertexArray(affinityVAO);
      if (affinityBuffer) gl.deleteBuffer(affinityBuffer);
      gl.deleteProgram(affinityProgram);
      console.warn('Failed to initialize affinity line resources; disabling GPU affinity rendering.');
    } else {
      gl.bindVertexArray(affinityVAO);
      gl.bindBuffer(gl.ARRAY_BUFFER, affinityBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
  }

  webglPipeline = {
    gl,
    program,
    vao,
    positionBuffer,
    texCoordBuffer,
    baseTexture,
    maskTexture,
    outlineTexture,
    paletteTexture,
    flowTexture: null,
    distanceTexture: null,
    emptyTexture,
    uniforms,
    matrixCache: new Float32Array(9),
    maskScratch: null,
    outlineScratch: null,
    affinityProgram: affinityProgram && affinityVAO && affinityBuffer ? affinityProgram : null,
    affinityUniforms: affinityProgram && affinityVAO && affinityBuffer ? affinityUniforms : null,
    affinity: affinityProgram && affinityVAO && affinityBuffer ? {
      vao: affinityVAO,
      buffer: affinityBuffer,
      vertexCount: 0,
    } : null,
  };
  if (!webglPipeline.affinityProgram) {
    if (affinityProgram && (!affinityVAO || !affinityBuffer)) {
      // Program already deleted above; nothing to do.
    } else if (affinityProgram && webglPipeline.affinityProgram === null) {
      gl.deleteProgram(affinityProgram);
    }
  }
  webglPipelineReady = true;
  updatePaletteTextureIfNeeded();
  applyPendingFullTextureUpdates();
  markMaskTextureFullDirty();
  markOutlineTextureFullDirty();
  applyMaskRedrawImmediate();
  draw();
  ensureWebglOverlayReady();
  if (flowOverlayImage && flowOverlayImage.complete) {
    updateOverlayTexture('flow', flowOverlayImage);
  }
  if (distanceOverlayImage && distanceOverlayImage.complete) {
    updateOverlayTexture('distance', distanceOverlayImage);
  }
  affinityGeometryDirty = true;
}

// Resize existing WebGL pipeline for new image dimensions without recompiling shaders.
// Returns true if successful; false if pipeline doesn't exist (caller should do full init).
function resizeWebglPipelineForNewImage(newWidth, newHeight) {
  if (!webglPipeline || !webglPipeline.gl || !webglPipelineReady) {
    return false;
  }
  const pgl = webglPipeline.gl;

  // Update position buffer for new dimensions
  const positions = new Float32Array([
    0, 0,
    newWidth, 0,
    0, newHeight,
    newWidth, newHeight,
  ]);
  pgl.bindBuffer(pgl.ARRAY_BUFFER, webglPipeline.positionBuffer);
  pgl.bufferData(pgl.ARRAY_BUFFER, positions, pgl.STATIC_DRAW);
  pgl.bindBuffer(pgl.ARRAY_BUFFER, null);

  // Resize base texture (will be filled by uploadBaseTextureFromCanvas later)
  pgl.bindTexture(pgl.TEXTURE_2D, webglPipeline.baseTexture);
  pgl.texImage2D(pgl.TEXTURE_2D, 0, pgl.RGBA, newWidth, newHeight, 0, pgl.RGBA, pgl.UNSIGNED_BYTE, null);
  pgl.bindTexture(pgl.TEXTURE_2D, null);

  // Resize mask texture
  pgl.bindTexture(pgl.TEXTURE_2D, webglPipeline.maskTexture);
  pgl.texImage2D(pgl.TEXTURE_2D, 0, pgl.RG8, newWidth, newHeight, 0, pgl.RG, pgl.UNSIGNED_BYTE, null);
  pgl.bindTexture(pgl.TEXTURE_2D, null);

  // Resize outline texture
  pgl.bindTexture(pgl.TEXTURE_2D, webglPipeline.outlineTexture);
  pgl.texImage2D(pgl.TEXTURE_2D, 0, pgl.R8, newWidth, newHeight, 0, pgl.RED, pgl.UNSIGNED_BYTE, null);
  pgl.bindTexture(pgl.TEXTURE_2D, null);

  // Clear overlay textures (flow/distance are per-image, will be re-uploaded if needed)
  if (webglPipeline.flowTexture) {
    pgl.deleteTexture(webglPipeline.flowTexture);
    webglPipeline.flowTexture = null;
  }
  if (webglPipeline.distanceTexture) {
    pgl.deleteTexture(webglPipeline.distanceTexture);
    webglPipeline.distanceTexture = null;
  }

  // Reset scratch buffers (will be re-allocated on demand at correct size)
  webglPipeline.maskScratch = null;
  webglPipeline.outlineScratch = null;

  // Reset affinity geometry
  if (webglPipeline.affinity) {
    webglPipeline.affinity.vertexCount = 0;
  }

  return true;
}

function uploadBaseTexture(source) {
  if (!isWebglPipelineActive() || !webglPipeline || !webglPipeline.baseTexture) {
    return;
  }
  const { gl: pipelineGl, baseTexture } = webglPipeline;
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, baseTexture);
  pipelineGl.pixelStorei(pipelineGl.UNPACK_FLIP_Y_WEBGL, true);
  pipelineGl.texSubImage2D(pipelineGl.TEXTURE_2D, 0, 0, 0, pipelineGl.RGBA, pipelineGl.UNSIGNED_BYTE, source);
  pipelineGl.pixelStorei(pipelineGl.UNPACK_FLIP_Y_WEBGL, false);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, null);
}

// The Affinity Graph toggle is enabled by the plugin panel only when a
// segmentation run reports a graph, but the graph is also built locally from
// loaded masks (and rebuilt on edits), which left the toggle disabled over a
// visible graph. Mirror the actual state: whenever a graph exists, the toggle is
// usable and shows whether it is visible. Cheap: touches the DOM only on change.
function syncAffinityToggle() {
  if (!affinityGraphToggle) affinityGraphToggle = document.getElementById('affinityGraphToggle');
  const t = affinityGraphToggle;
  if (!t) return;
  const has = !!(affinityGraphInfo && affinityGraphInfo.values);
  if (!has) return;                       // no graph: leave the panel's disabled state
  if (t.disabled) t.disabled = false;
  if (t.checked !== showAffinityGraph) t.checked = showAffinityGraph;
}

function computeAffinityAlpha() {
  // the graph is part of the labels: hidden labels hide it too
  if (!showAffinityGraph || !maskVisible || !affinityGraphInfo || !affinityGraphInfo.values) {
    return 0;
  }
  const scale = Math.max(0.0001, Number(viewState && viewState.scale ? viewState.scale : 1.0));
  const minStep = minAffinityStepLength > 0 ? minAffinityStepLength : 1.0;
  const minEdgePx = Math.max(0, scale * minStep);
  const dprSafe = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const cutoff = OVERLAY_PIXEL_FADE_CUTOFF * dprSafe;
  const t = cutoff <= 0 ? 1 : Math.max(0, Math.min(1, minEdgePx / cutoff));
  return Math.max(0, Math.min(1, t * t * (3 - 2 * t)));
}

function rebuildAffinityGeometry(gl) {
  const startTime = perfNow();
  if (!webglPipeline || !webglPipeline.affinity || !webglPipeline.affinity.buffer) {
    logWebgl('affinity-geometry', { reason: 'missing-buffer' });
    return;
  }
  if (!affinityGeometryDirty) {
    return;
  }
  if (USE_WEBGL_OVERLAY && webglOverlay && webglOverlay.enabled) {
    affinityGeometryDirty = false;
    return;
  }
  const affinity = webglPipeline.affinity;
  if (!affinityGraphInfo) {
    gl.bindBuffer(gl.ARRAY_BUFFER, affinity.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(0), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    affinity.vertexCount = 0;
    affinityGeometryDirty = false;
    logWebgl('affinity-geometry', { reason: 'hidden', duration: perfNow() - startTime });
    return;
  }
  if (!affinityGraphInfo.vertices || !affinityGraphInfo.vertices.length) {
    buildAffinityGraphSegments();
  }
  const info = affinityGraphInfo;
  if (!showAffinityGraph || !info || !info.vertices || !info.vertices.length) {
    gl.bindBuffer(gl.ARRAY_BUFFER, affinity.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(0), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    affinity.vertexCount = 0;
    affinityGeometryDirty = false;
    logWebgl('affinity-geometry', { reason: 'hidden', duration: perfNow() - startTime });
    return;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, affinity.buffer);
  gl.bufferData(gl.ARRAY_BUFFER, info.vertices, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  affinity.vertexCount = info.vertices.length / 2;
  affinityGeometryDirty = false;
  logWebgl('affinity-geometry', {
    edges: info.vertices.length / 4,
    vertices: affinity.vertexCount,
    byteLength: info.vertices.byteLength,
    duration: perfNow() - startTime,
  });
}

function drawAffinityLines(matrix) {
  const startTime = perfNow();
  if (!webglPipeline || !webglPipeline.affinityProgram || !webglPipeline.affinityUniforms || !webglPipeline.affinity) {
    return;
  }
  if (!showAffinityGraph || !affinityGraphInfo || !affinityGraphInfo.values) {
    return;
  }
  const alpha = computeAffinityAlpha();
  if (alpha <= 0) {
    logWebgl('affinity-draw', { reason: 'alpha-zero', alpha });
    return;
  }
  const { gl, affinityProgram, affinityUniforms, affinity } = webglPipeline;
  rebuildAffinityGeometry(gl);
  if (!affinity.vertexCount || affinity.vertexCount <= 0) {
    logWebgl('affinity-draw', { reason: 'no-vertices' });
    return;
  }
  gl.useProgram(affinityProgram);
  gl.uniformMatrix3fv(affinityUniforms.matrix, false, matrix);
  const rgba = parseCssColorToRgba(AFFINITY_OVERLAY_COLOR, AFFINITY_LINE_ALPHA);
  gl.uniform4f(affinityUniforms.color, rgba[0], rgba[1], rgba[2], rgba[3]);
  gl.uniform1f(affinityUniforms.alpha, alpha);
  gl.bindVertexArray(affinity.vao);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.drawArrays(gl.LINES, 0, affinity.vertexCount);
  gl.disable(gl.BLEND);
  gl.bindVertexArray(null);
  gl.useProgram(null);
  if ((affinityDrawLogCounter++ % AFFINITY_DRAW_LOG_INTERVAL) === 0) {
    logWebgl('affinity-draw', {
      vertexCount: affinity.vertexCount,
      alpha,
      scale: viewState.scale,
      duration: perfNow() - startTime,
    });
  }
}

function updateOverlayTexture(kind, image) {
  if (!isWebglPipelineActive() || !webglPipeline) {
    return;
  }
  if (kind !== 'flow' && kind !== 'distance') {
    return;
  }
  const key = kind === 'flow' ? 'flowTexture' : 'distanceTexture';
  const texUnit = kind === 'flow' ? 3 : 4;
  const { gl: pipelineGl } = webglPipeline;
  if (!image || !image.width || !image.height) {
    if (webglPipeline[key]) {
      pipelineGl.deleteTexture(webglPipeline[key]);
      webglPipeline[key] = null;
    }
    return;
  }
  let texture = webglPipeline[key];
  if (!texture) {
    texture = pipelineGl.createTexture();
    webglPipeline[key] = texture;
  }
  pipelineGl.activeTexture(pipelineGl.TEXTURE0 + texUnit);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, texture);
  pipelineGl.texParameteri(pipelineGl.TEXTURE_2D, pipelineGl.TEXTURE_MIN_FILTER, pipelineGl.NEAREST);
  pipelineGl.texParameteri(pipelineGl.TEXTURE_2D, pipelineGl.TEXTURE_MAG_FILTER, pipelineGl.NEAREST);
  pipelineGl.texParameteri(pipelineGl.TEXTURE_2D, pipelineGl.TEXTURE_WRAP_S, pipelineGl.CLAMP_TO_EDGE);
  pipelineGl.texParameteri(pipelineGl.TEXTURE_2D, pipelineGl.TEXTURE_WRAP_T, pipelineGl.CLAMP_TO_EDGE);
  pipelineGl.texImage2D(pipelineGl.TEXTURE_2D, 0, pipelineGl.RGBA8, image.width, image.height, 0, pipelineGl.RGBA, pipelineGl.UNSIGNED_BYTE, null);
  pipelineGl.texSubImage2D(pipelineGl.TEXTURE_2D, 0, 0, 0, pipelineGl.RGBA, pipelineGl.UNSIGNED_BYTE, image);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, null);
  pipelineGl.activeTexture(pipelineGl.TEXTURE0);
}

function bindOverlayTextureOrEmpty(texture, unit) {
  const { gl: pipelineGl, emptyTexture } = webglPipeline;
  pipelineGl.activeTexture(pipelineGl.TEXTURE0 + unit);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, texture || emptyTexture);
}

function drawWebglFrame() {
  if (!isWebglPipelineActive() || !webglPipeline) {
    return;
  }
  // the colormap LUT, if it was chosen before the pipeline existed (a page that
  // opened in 3D): built here, before any texture is bound for this frame
  if (imageCmapLutDirty && imageColormap !== 'gray' && imageColormap !== 'gray-clip') updateImageCmapTexture();
  if (!(window.OcdHdr && OcdHdr.isActive())) flushBaseImage();
  const {
    gl: pipelineGl,
    program,
    vao,
    uniforms,
    matrixCache,
    baseTexture,
    maskTexture,
    outlineTexture,
    paletteTexture,
    flowTexture,
    distanceTexture,
  } = webglPipeline;
  pipelineGl.bindFramebuffer(pipelineGl.FRAMEBUFFER, null);
  pipelineGl.viewport(0, 0, canvas.width, canvas.height);
  pipelineGl.clearColor(0, 0, 0, 0);
  pipelineGl.clear(pipelineGl.COLOR_BUFFER_BIT);
  pipelineGl.useProgram(program);
  pipelineGl.bindVertexArray(vao);
  const matrix = computeWebglMatrix(matrixCache, canvas.width, canvas.height);
  pipelineGl.uniformMatrix3fv(uniforms.matrix, false, matrix);
  // HDR image layer: when active, the WebGPU overlay paints the image (same
  // image→clip matrix) and the WebGL image is suppressed so the overlay shows
  // through; the WebGL canvas still draws labels/masks/overlays on top.
  const hdrActive = !!(window.OcdHdr && OcdHdr.isActive());
  if (hdrActive) {
    if (hdrImageDirty) hdrSetImage();
    OcdHdr.draw(matrix);
  }
  pipelineGl.uniform1f(uniforms.maskOpacity, Math.max(0, Math.min(1, maskOpacity)));
  pipelineGl.uniform1f(uniforms.maskVisible, maskVisible ? 1 : 0);
  pipelineGl.uniform1f(uniforms.imageVisible, (imageVisible && !hdrActive) ? 1 : 0);
  // Transparent base when the image layer paints the image, so the overlay (and
  // labels/masks composite correctly) show through; opaque otherwise (unchanged).
  pipelineGl.uniform1f(uniforms.baseAlpha, hdrActive ? 0 : 1);
  pipelineGl.uniform1f(uniforms.outlinesVisible, outlinesVisible ? 1 : 0);
  const maskStyleValue = maskDisplayMode === MASK_DISPLAY_MODES.SOLID
    ? 1
    : (maskDisplayMode === MASK_DISPLAY_MODES.OUTLINE ? 2 : 0);
  pipelineGl.uniform1f(uniforms.maskStyle, maskStyleValue);
  pipelineGl.uniform1f(uniforms.colorOffset, nColorActive ? 0.0 : 0.0);
  pipelineGl.uniform1f(uniforms.flowVisible, showFlowOverlay && flowOverlayImage && flowOverlayImage.complete ? 1 : 0);
  pipelineGl.uniform1f(uniforms.flowOpacity, 0.7);
  pipelineGl.uniform1f(uniforms.distanceVisible, showDistanceOverlay && distanceOverlayImage && distanceOverlayImage.complete ? 1 : 0);
  pipelineGl.uniform1f(uniforms.distanceOpacity, 0.6);
  pipelineGl.uniform1f(uniforms.pointsVisible, 0);
  pipelineGl.uniform1f(uniforms.pointsOpacity, 0);
  pipelineGl.uniform1f(uniforms.usePalette, 1);
  pipelineGl.uniform1f(uniforms.imageCmapType, getImageCmapTypeValue());
  const onLight = effectiveTheme() === 'light';
  pipelineGl.uniform1f(uniforms.onLight, onLight ? 1 : 0);
  if (onLight) { const bg = viewerBackdropRgb(); pipelineGl.uniform3f(uniforms.lightBg, bg[0], bg[1], bg[2]); }

  pipelineGl.activeTexture(pipelineGl.TEXTURE0);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, baseTexture || webglPipeline.emptyTexture);
  pipelineGl.activeTexture(pipelineGl.TEXTURE1);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, maskTexture || webglPipeline.emptyTexture);
  pipelineGl.activeTexture(pipelineGl.TEXTURE2);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, outlineTexture || webglPipeline.emptyTexture);
  pipelineGl.activeTexture(pipelineGl.TEXTURE6);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, webglPipeline.paletteTexture || webglPipeline.emptyTexture);
  pipelineGl.activeTexture(pipelineGl.TEXTURE7);
  pipelineGl.bindTexture(pipelineGl.TEXTURE_2D, webglPipeline.imageCmapTexture || webglPipeline.emptyTexture);
  bindOverlayTextureOrEmpty(flowTexture, 3);
  bindOverlayTextureOrEmpty(distanceTexture, 4);

  pipelineGl.drawArrays(pipelineGl.TRIANGLE_STRIP, 0, 4);

  pipelineGl.bindVertexArray(null);
  pipelineGl.useProgram(null);
  const overlayHandled = drawAffinityGraphWebgl();
  if (!overlayHandled) {
    drawAffinityLines(matrix);
  }
  if (vectorOverlay && vectorOverlay.enabled) {
    const matrix = computeWebglMatrix((webglOverlay && webglOverlay.matrixCache) || new Float32Array(9), canvas.width, canvas.height);
    drawVectorOverlay(matrix);
  }
  if (pointsOverlay && pointsOverlay.enabled) {
    const matrix = computeWebglMatrix((webglOverlay && webglOverlay.matrixCache) || new Float32Array(9), canvas.width, canvas.height);
    drawPointsOverlay(matrix);
  }
}


function shouldApplyOverlayZoomFade() {
  return !affinitySegEnabled;
}


function updateVectorOverlayVisibility() {
  if (!vectorOverlay || !vectorOverlay.enabled) {
    return;
  }
  const show = affinitySegEnabled && showVectorOverlay && vectorOverlay.vertexCount > 0;
  if (vectorOverlay.canvas) {
    vectorOverlay.canvas.style.display = show ? 'block' : 'none';
    vectorOverlay.canvas.style.opacity = show ? '1' : '0';
  }
}

function updateOverlayVisibility() {
  if (!webglOverlay || !webglOverlay.enabled) {
    return;
  }
  const hasLines = showAffinityGraph && maskVisible && webglOverlay.edgeCount > 0;
  const visible = hasLines;
  const alpha = hasLines
    ? (Number.isFinite(webglOverlay.displayAlpha) ? webglOverlay.displayAlpha : 1)
    : 0;
  setOverlayCanvasVisibility(visible, alpha);
  updateVectorOverlayVisibility();
}

function drawAffinityGraphShared(matrix) {
  if (!webglOverlay || !webglOverlay.enabled) {
    return;
  }
  const glCanvas = getOverlayCanvasElement();
  const showLines = affinityLinesWanted() && maskVisible && affinityGraphInfo && affinityGraphInfo.values;
  const showPoints = false;
  if (!showLines && !showPoints) {
    clearWebglOverlaySurface();
    return;
  }
  const {
    gl: overlayGl,
    lineProgram,
    lineAttribs,
    lineUniforms,
    pointProgram,
    pointAttribs,
    pointUniforms,
  } = webglOverlay;
  if (!overlayGl || !lineProgram || !lineUniforms || !lineAttribs) {
    clearWebglOverlaySurface();
    return;
  }
  let mustBuild = showLines && Boolean(webglOverlay.needsGeometryRebuild)
    || !webglOverlay.positionsArray
    || !Number.isFinite(webglOverlay.vertexCount) || webglOverlay.vertexCount === 0
    || webglOverlay.width !== (affinityGraphInfo.width | 0)
    || webglOverlay.height !== (affinityGraphInfo.height | 0);
  if (mustBuild) {
    const shouldDefer = DEFER_AFFINITY_OVERLAY_DURING_PAINT && isPainting;
    if (!shouldDefer) {
      ensureWebglGeometry(affinityGraphInfo.width, affinityGraphInfo.height);
    }
  }
  if (showLines && (!webglOverlay.positionsArray || !webglOverlay.positionsArray.length)) {
    if (!showPoints) {
      clearWebglOverlaySurface();
      return;
    }
  }
  const targetWidth = glCanvas ? glCanvas.width : canvas.width;
  const targetHeight = glCanvas ? glCanvas.height : canvas.height;
  overlayGl.viewport(0, 0, targetWidth, targetHeight);
  if (!webglOverlay.shared) {
    overlayGl.bindFramebuffer(overlayGl.FRAMEBUFFER, null);
    overlayGl.clearColor(0, 0, 0, 0);
    overlayGl.clear(overlayGl.COLOR_BUFFER_BIT);
  }
  overlayGl.disable(overlayGl.DEPTH_TEST);
  overlayGl.lineWidth(1);
  overlayGl.useProgram(lineProgram);
  overlayGl.uniformMatrix3fv(lineUniforms.matrix, false, matrix);
  const s = Math.max(0.0001, Number(viewState && viewState.scale ? viewState.scale : 1.0));
  const minStep = minAffinityStepLength > 0 ? minAffinityStepLength : 1.0;
  const minEdgePx = Math.max(0, s * minStep);
  const dprSafe = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const cutoff = OVERLAY_PIXEL_FADE_CUTOFF * dprSafe;
  const t = cutoff <= 0 ? 1 : Math.max(0, Math.min(1, minEdgePx / cutoff));
  const alphaScale = t * t * (3 - 2 * t);
  const clampedAlpha = Math.max(0, Math.min(1, alphaScale));
  const scaledAlpha = clampedAlpha;
  webglOverlay.lineAlpha = clampedAlpha;
  webglOverlay.displayAlpha = clampedAlpha;
  if (BATCH_LIVE_OVERLAY_UPDATES) {
    if (webglOverlay.dirtyPosSlots && webglOverlay.dirtyPosSlots.size) {
      overlayGl.bindBuffer(overlayGl.ARRAY_BUFFER, webglOverlay.positionBuffer);
      for (const slot of webglOverlay.dirtyPosSlots) {
        const basePos = slot * 4;
        overlayGl.bufferSubData(overlayGl.ARRAY_BUFFER, basePos * 4, webglOverlay.positionsArray.subarray(basePos, basePos + 4));
      }
      webglOverlay.dirtyPosSlots.clear();
    }
    if (webglOverlay.dirtyColSlots && webglOverlay.dirtyColSlots.size) {
      overlayGl.bindBuffer(overlayGl.ARRAY_BUFFER, webglOverlay.colorBuffer);
      for (const slot of webglOverlay.dirtyColSlots) {
        const baseCol = slot * 8;
        overlayGl.bufferSubData(overlayGl.ARRAY_BUFFER, baseCol, webglOverlay.colorsArray.subarray(baseCol, baseCol + 8));
      }
      webglOverlay.dirtyColSlots.clear();
    }
  }
  overlayGl.bindBuffer(overlayGl.ARRAY_BUFFER, webglOverlay.positionBuffer);
  overlayGl.enableVertexAttribArray(lineAttribs.position);
  overlayGl.vertexAttribPointer(lineAttribs.position, 2, overlayGl.FLOAT, false, 0, 0);
  overlayGl.bindBuffer(overlayGl.ARRAY_BUFFER, webglOverlay.colorBuffer);
  overlayGl.enableVertexAttribArray(lineAttribs.color);
  overlayGl.vertexAttribPointer(lineAttribs.color, 4, overlayGl.UNSIGNED_BYTE, true, 0, 0);
  overlayGl.enable(overlayGl.BLEND);
  overlayGl.blendFunc(overlayGl.SRC_ALPHA, overlayGl.ONE_MINUS_SRC_ALPHA);
  const edgesToDraw = Math.max(webglOverlay.edgeCount | 0, (webglOverlay.maxUsedSlotIndex | 0) + 1);
  const verticesToDraw = Math.max(0, edgesToDraw) * 2;
  let hasContent = false;
  if (showLines && verticesToDraw > 0) {
    overlayGl.drawArrays(overlayGl.LINES, 0, verticesToDraw);
    hasContent = true;
  }
  overlayGl.disableVertexAttribArray(lineAttribs.position);
  overlayGl.disableVertexAttribArray(lineAttribs.color);
  overlayGl.disable(overlayGl.BLEND);
  overlayGl.bindBuffer(overlayGl.ARRAY_BUFFER, null);
  overlayGl.useProgram(null);
  let finalAlpha = hasContent ? Math.max(0, Math.min(1, webglOverlay.displayAlpha || 0)) : 0;
  if (finalAlpha <= 0.001) {
    finalAlpha = 0;
  }
  if (webglOverlay.shared) {
    webglOverlay.displayAlpha = finalAlpha;
    updateOverlayVisibility();
    return;
  }
  if (finalAlpha > 0) {
    setOverlayCanvasVisibility(true, finalAlpha);
  } else {
    clearWebglOverlaySurface();
  }
}
let affinityOppositeSteps = [];
let webglOverlay = null;
let pointsOverlay = null;
let vectorOverlay = null;

function getOverlayCanvasElement() {
  if (!webglOverlay || !webglOverlay.enabled) {
    return null;
  }
  return webglOverlay.canvas || null;
}

let affinityGeometryDirty = true;

function markAffinityGeometryDirty() {
  affinityGeometryDirty = true;
  if (affinityGraphInfo) {
    affinityGraphInfo.vertices = null;
  }
}

function setOverlayCanvasVisibility(visible, alpha = 1) {
  const glCanvas = getOverlayCanvasElement();
  if (!glCanvas || !glCanvas.style) {
    return;
  }
  if (visible) {
    if (glCanvas.style.display === 'none') {
      glCanvas.style.display = 'block';
    }
    glCanvas.style.opacity = String(Math.max(0, Math.min(1, alpha)));
  } else {
    if (glCanvas.style.display !== 'none') {
      glCanvas.style.display = 'none';
    }
    glCanvas.style.opacity = '0';
  }
}

function clearWebglOverlaySurface() {
  if (!webglOverlay || !webglOverlay.enabled) {
    return;
  }
  webglOverlay.displayAlpha = 0;
  if (!webglOverlay.shared && webglOverlay.gl) {
    const { gl } = webglOverlay;
    const target = webglOverlay.canvas;
    if (target) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      const w = target.width || gl.drawingBufferWidth || 0;
      const h = target.height || gl.drawingBufferHeight || 0;
      if (w > 0 && h > 0) {
        gl.viewport(0, 0, w, h);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
    }
  }
  if (webglOverlay.canvas) {
    setOverlayCanvasVisibility(false, 0);
  }
}
let minAffinityStepLength = 1.0;
const previewCanvas = document.getElementById('brushPreview');
const previewCtx = previewCanvas.getContext('2d');
previewCanvas.width = canvas.width;
previewCanvas.height = canvas.height;
  // Ensure brush preview is above WebGL overlay for visibility
  try { previewCanvas.style.zIndex = '3'; } catch (_) { /* ignore */ }

function updateFps(now) {
  const delta = now - lastFrameTimestamp;
  lastFrameTimestamp = now;
  if (delta <= 0 || delta > 2000) {
    return;
  }
  const fps = 1000 / delta;
  fpsSamples.push(fps);
  if (fpsSamples.length > FPS_SAMPLE_LIMIT) {
    fpsSamples.shift();
  }
  const average = fpsSamples.reduce((sum, value) => sum + value, 0) / fpsSamples.length;
  const interval = 1000 / Math.max(average, 1);
  const smoothing = 0.3;
  const blendedInterval = (frameIntervalEstimateMs * (1 - smoothing)) + (interval * smoothing);
  frameIntervalEstimateMs = Math.max(MIN_FRAME_INTERVAL_MS, blendedInterval);
  if (!fpsDisplay) {
    return;
  }
  if (now - lastFpsUpdate < 250) {
    return;
  }
  lastFpsUpdate = now;
  let text = `FPS: ${average.toFixed(1)}`;
  fpsDisplay.textContent = text;
  if (average >= 50) {
    fpsDisplay.style.color = '#8ff7c1';
  } else if (average >= 30) {
    fpsDisplay.style.color = '#f7d774';
  } else {
    fpsDisplay.style.color = '#ff8787';
  }
}

const loadingOverlay = null;
const loadingOverlayMessage = null;
let overlayDismissed = true;

function setLoadingOverlay() {}

function hideLoadingOverlay() {}

const ViewerLog = window.ViewerLog || {};
const log = typeof ViewerLog.log === 'function' ? ViewerLog.log : () => {};
const flushLogs = typeof ViewerLog.flushLogs === 'function' ? ViewerLog.flushLogs : () => {};
const scheduleLogFlush = typeof ViewerLog.scheduleLogFlush === 'function' ? ViewerLog.scheduleLogFlush : () => {};
const setPywebviewReady = typeof ViewerLog.setPywebviewReady === 'function' ? ViewerLog.setPywebviewReady : () => {};
const clearLogQueue = typeof ViewerLog.clearQueue === 'function' ? ViewerLog.clearQueue : () => {};
const ViewerHistory = window.ViewerHistory || {};
let loggedPixelSample = false;
let drawLogCount = 0;
const SEGMENTATION_UPDATE_DELAY = 180;
let segmentationUpdateTimer = null;
let pendingMaskRebuild = false;
let canRebuildMask = false;
// Queue for segmentation payloads that arrive while painting; applied after stroke completes
let pendingSegmentationPayload = null;
// Default ON: the affinity graph is the headline omnipose visualization, so
// it auto-shows after a segment. The host-rendered `#affinityGraphToggle`
// must reflect this — `DISPLAY_TOGGLES` in plugin-panel.js declares
// `defaultOn: true` for this toggle so its initial checkbox state matches.
let showAffinityGraph = true;
let affinityGraphInfo = null;
let affinityGraphNeedsLocalRebuild = false;
let affinityGraphSource = 'none';
let savedAffinityGraphPayload = null;
let affinitySteps = DEFAULT_AFFINITY_STEPS.map((step) => step.slice());
refreshOppositeStepMapping();
let shuttingDown = false;

function clearHoverPreview() {
  if (interactionsApi && typeof interactionsApi.clearHoverPreview === 'function') {
    interactionsApi.clearHoverPreview();
    return;
  }
  drawBrushPreview(null);
  updateHoverInfo(null);
}


function handleWindowBlur() {
  if (touchPointers && typeof touchPointers.clear === 'function') {
    touchPointers.clear();
  }
  pinchState = null;
  panPointerId = null;
  pointerState.resetPen();
  gestureState = null;
  wheelRotationBuffer = 0;
  clearHoverPreview();
  ViewerUI.closeOpenDropdown();
}

document.addEventListener('mouseleave', (evt) => {
  if (!evt.relatedTarget && !evt.toElement) {
    clearHoverPreview();
  }
});

function currentTouchPoints() {
  return Array.from(touchPointers.entries()).map(([id, data]) => ({ id, x: data.x, y: data.y }));
}

function beginPinchGesture() {
  if (touchPointers.size < 2) {
    return;
  }
  const rect = getCanvasRect();
  const points = currentTouchPoints().slice(0, 2);
  const dx = points[0].x - points[1].x;
  const dy = points[0].y - points[1].y;
  const distance = Math.hypot(dx, dy) || 1;
  const angle = Math.atan2(dy, dx);
  const midpoint = {
    x: (points[0].x + points[1].x) / 2,
    y: (points[0].y + points[1].y) / 2,
  };
  const canvasMid = {
    x: midpoint.x - rect.left,
    y: midpoint.y - rect.top,
  };
  const imageMid = screenToImage(canvasMid);
  pinchState = {
    pointers: [points[0].id, points[1].id],
    startDistance: distance,
    startScale: viewState.scale,
    startAngle: angle,
    startRotation: normalizeAngle(viewState.rotation),
    imageMid,
    lastLoggedRotation: 0,
  };
  log('pinch gesture start distance=' + distance.toFixed(2) + ' angle=' + (angle * RAD_TO_DEG).toFixed(2) + ' deg');
  wheelRotationBuffer = 0;
  isPanning = false;
  isPainting = false;
  setHoverState(imageMid, canvasMid);
  updateHoverInfo(imageMid);
  renderHoverPreview();
}

function handleTouchPointerDown(evt, pointer) {
  if (pointerState.shouldIgnoreTouch(evt)) {
    evt.preventDefault();
    return;
  }
  evt.preventDefault();
  touchPointers.set(evt.pointerId, { x: evt.clientX, y: evt.clientY });
  try {
    canvas.setPointerCapture(evt.pointerId);
  } catch (_) {
    /* ignore */
  }
  if (pinchState) {
    // already in pinch gesture, ignore additional touches
    return;
  }
  if (touchPointers.size >= 2) {
    if (!pointerState.options.touch.enablePinchZoom && !pointerState.options.touch.enableRotate) {
      return;
    }
    if (panPointerId !== null) {
      try {
        canvas.releasePointerCapture(panPointerId);
      } catch (_) {
        /* ignore */
      }
      panPointerId = null;
    }
    beginPinchGesture();
    return;
  }
  // single finger: treat as pan gesture
  if (!pointerState.options.touch.enablePan) {
    return;
  }
  isPainting = false;
  isPanning = true;
  panPointerId = evt.pointerId;
  try {
    canvas.setPointerCapture(evt.pointerId);
  } catch (_) {
    /* ignore */
  }
  const worldPoint = screenToImage(pointer);
  setHoverState(worldPoint, { x: pointer.x, y: pointer.y });
  updateHoverInfo(worldPoint);
  renderHoverPreview();
  lastPoint = pointer;
  updateCursor();
}

function handleGestureStart(evt) {
  if (!pointerState.options.touch.enableRotate && !pointerState.options.touch.enablePinchZoom) {
    return;
  }
  if (!canvas) {
    return;
  }
  evt.preventDefault();
  const origin = resolveGestureOrigin(evt);
  const imagePoint = screenToImage(origin);
  gestureState = {
    startScale: viewState.scale,
    startRotation: normalizeAngle(viewState.rotation),
    origin,
    imagePoint,
  };
  if (interactionsApi && typeof interactionsApi.resetGestureScheduling === 'function') {
    interactionsApi.resetGestureScheduling();
  }
  wheelRotationBuffer = 0;
  setHoverState(imagePoint, origin);
  updateHoverInfo(imagePoint);
  renderHoverPreview();
  isPanning = false;
  spacePan = false;
}

function handleGestureChange(evt) {
  if (!gestureState) {
    return;
  }
  evt.preventDefault();
  if (interactionsApi && typeof interactionsApi.setPendingGestureUpdate === 'function') {
    interactionsApi.setPendingGestureUpdate({
      origin: resolveGestureOrigin(evt),
      scale: Number.isFinite(evt.scale) ? evt.scale : 1,
      rotation: Number.isFinite(evt.rotation) ? evt.rotation : 0,
    });
  }
  scheduleGestureUpdate();
}

function handleGestureEnd(evt) {
  if (!gestureState) {
    return;
  }
  if (evt && typeof evt.preventDefault === 'function') {
    evt.preventDefault();
  }
  applyPendingGestureUpdate();
  gestureState = null;
  if (interactionsApi && typeof interactionsApi.resetGestureScheduling === 'function') {
    interactionsApi.resetGestureScheduling();
  }
  clearCursorOverride();
  updateHoverInfo(getHoverPoint() || null);
  renderHoverPreview();
}

const MIN_BRUSH_DIAMETER = 1;
const MAX_BRUSH_DIAMETER = 25;

const BRUSH_KERNEL_MODES = {
  SMOOTH: 'smooth',
  SNAPPED: 'snapped',
};
let brushKernelMode = BRUSH_KERNEL_MODES.SMOOTH;

function clampBrushDiameter(value) {
  const numeric = Number(value);
  if (Number.isNaN(numeric)) {
    return MIN_BRUSH_DIAMETER;
  }
  return Math.max(MIN_BRUSH_DIAMETER, Math.min(MAX_BRUSH_DIAMETER, Math.round(numeric)));
}

const defaultDiameter = clampBrushDiameter(initialBrushRadius * 2 + 1);
let brushDiameter = defaultDiameter;

const brushSizeSlider = document.getElementById('brushSizeSlider');
const brushSizeInput = document.getElementById('brushSizeInput');
const brushKernelModeSelect = document.getElementById('brushKernelMode');
if (brushSizeSlider) {
  brushSizeSlider.min = String(MIN_BRUSH_DIAMETER);
  brushSizeSlider.max = String(MAX_BRUSH_DIAMETER);
  brushSizeSlider.step = '1';
}
if (brushSizeInput) {
  brushSizeInput.min = String(MIN_BRUSH_DIAMETER);
  brushSizeInput.max = String(MAX_BRUSH_DIAMETER);
  brushSizeInput.step = '1';
}
if (brushKernelModeSelect) {
  brushKernelModeSelect.value = brushKernelMode;
}

window.addEventListener('resize', () => {
  ViewerUI.repositionOpenDropdown();
});

const gammaSlider = document.getElementById('gamma');
// looked up before the slider component registers (it detaches the range inputs)
const clipLoSlider = document.getElementById('clipLo');
const clipHiSlider = document.getElementById('clipHi');
const clipLoInput = document.getElementById('clipLoInput');
const clipHiInput = document.getElementById('clipHiInput');
const gammaValue = document.getElementById('gammaValue');
const maskLabel = document.getElementById('maskLabel');
const labelValueInput = document.getElementById('labelValueInput');
const labelStepDown = document.getElementById('labelStepDown');
const labelStepUp = document.getElementById('labelStepUp');
const undoButton = document.getElementById('undoButton');
const redoButton = document.getElementById('redoButton');
const resetViewButton = document.getElementById('resetViewButton');
const saveStateButton = document.getElementById('saveStateButton');
const rotateLeftButton = document.getElementById('rotateLeftButton');
const rotateRightButton = document.getElementById('rotateRightButton');
const prevImageButton = document.getElementById('prevImageButton');
const nextImageButton = document.getElementById('nextImageButton');
const imageNavigator = document.getElementById('imageNavigator');
const leftPanelEl = document.getElementById('leftPanel');
const sidebarEl = document.getElementById('sidebar');
const maskVisibility = document.getElementById('maskVisibility');
const toolInfo = document.getElementById('toolInfo');
// Both elements live inside the dynamic plugin panel — they don't exist at
// script-load time. Use `let` and re-resolve in the use sites below.
let segmentButton = document.getElementById('segmentButton');
let segmentStatus = document.getElementById('segmentStatus');
const clearMasksButton = document.getElementById('clearMasksButton');
const clearCacheButton = document.getElementById('clearCacheButton');
const colorMode = document.getElementById('colorMode');
const gammaInput = document.getElementById('gammaInput');
const histogramCanvas = document.getElementById('histogram');
const histRangeLabel = document.getElementById('histRange');
const segmentationModelSelect = document.getElementById('segmentationModel');
const segmentationModelFile = document.getElementById('segmentationModelFile');
const niterSlider = document.getElementById('niterSlider');
const niterInput = document.getElementById('niterInput');
if (niterSlider) {
  niterSlider.min = '-1';
}
if (niterInput) {
  niterInput.min = '-1';
}

const hoverInfo = document.getElementById('hoverInfo');
const fpsDisplay = document.getElementById('fpsDisplay');
const hoverValueDisplay = document.getElementById('hoverValueDisplay');
const hoverCoordDisplay = document.getElementById('hoverCoordDisplay');
const histogramValueMarker = document.getElementById('histogramValueMarker');
const maskOpacitySlider = document.getElementById('maskOpacity');
const maskOpacityInput = document.getElementById('maskOpacityInput');
const maskThresholdSlider = document.getElementById('maskThresholdSlider');
const maskThresholdInput = document.getElementById('maskThresholdInput');
const flowThresholdSlider = document.getElementById('flowThresholdSlider');
const flowThresholdInput = document.getElementById('flowThresholdInput');
const clusterToggle = document.getElementById('clusterToggle');
const affinityToggle = document.getElementById('affinityToggle');
const segModeToggle = document.getElementById('segModeToggle');
const segModeButtons = segModeToggle
  ? Array.from(segModeToggle.querySelectorAll('.kernel-option'))
  : [];
// Display-overlay toggles are injected by ViewerPluginPanel after the
// plugin manifest loads — re-resolve at use time, not at script load.
let affinityGraphToggle = document.getElementById('affinityGraphToggle');
let flowOverlayToggle = document.getElementById('flowOverlayToggle');
let distanceOverlayToggle = document.getElementById('distanceOverlayToggle');
let pointsOverlayToggle = document.getElementById('pointsOverlayToggle');
let vectorOverlayToggle = document.getElementById('vectorOverlayToggle');
let vectorOverlayRow = document.getElementById('vectorOverlayRow');
function _resolveOverlayToggles() {
  if (!affinityGraphToggle) affinityGraphToggle = document.getElementById('affinityGraphToggle');
  if (!flowOverlayToggle) flowOverlayToggle = document.getElementById('flowOverlayToggle');
  if (!distanceOverlayToggle) distanceOverlayToggle = document.getElementById('distanceOverlayToggle');
  if (!pointsOverlayToggle) pointsOverlayToggle = document.getElementById('pointsOverlayToggle');
  if (!vectorOverlayToggle) vectorOverlayToggle = document.getElementById('vectorOverlayToggle');
  if (!vectorOverlayRow) vectorOverlayRow = document.getElementById('vectorOverlayRow');
}
const imageHideToggle = document.getElementById('imageHideToggle');   // (the eye: on = image hidden)
const maskVisibilityToggle = document.getElementById('maskVisibilityToggle');
const intensityPanel = document.getElementById('intensityPanel');
const labelStylePanel = document.getElementById('labelStylePanel');
const autoNColorToggle = document.getElementById('autoNColorToggle');
const cmapPanel = document.getElementById('cmapPanel');
const cmapSelect = document.getElementById('cmapSelect');
const cmapHueOffsetSlider = document.getElementById('cmapHueOffset');
const cmapHueOffsetWrapper = document.querySelector('[data-slider-id="cmapHueOffset"]');
const cmapPreviewPill = document.getElementById('cmapPreviewPill');
const imageCmapPanel = document.getElementById('imageCmapPanel');
const imageCmapSelect = document.getElementById('imageCmapSelect');
const imageCmapPreviewPill = document.getElementById('imageCmapPreviewPill');
const ncolorSubsection = document.getElementById('ncolorSubsection');
const ncolorSwatches = document.getElementById('ncolorSwatches');
const ncolorAddColor = document.getElementById('ncolorAddColor');
const ncolorRemoveColor = document.getElementById('ncolorRemoveColor');
// Legacy references for compatibility
const ncolorPanel = cmapPanel;
const ncolorHueOffsetSlider = cmapHueOffsetSlider;
const ncolorColormapPreview = cmapPreviewPill;
const instanceColormapPreview = cmapPreviewPill;
const labelColormapSelect = cmapSelect;
const labelShuffleToggle = document.getElementById('labelShuffleToggle');
const labelShuffleSeedInput = document.getElementById('labelShuffleSeed');
const labelColorModeToggle = document.getElementById('labelColorMode');   // N-color / shuffled / sequential
const labelClearButton = document.getElementById('labelClearButton');
const brushKernelToggle = document.getElementById('brushKernelToggle');
const systemRamEl = document.getElementById('systemRam');
const systemCpuEl = document.getElementById('systemCpu');
const systemGpuEl = document.getElementById('systemGpu');
const systemGpuLabelEl = document.getElementById('systemGpuLabel');
// `useGpuToggle` is now a plugin-declared widget under Advanced Options
// (not a fixed element in sidebar.html). Resolve at use-time.
let useGpuToggle = document.getElementById('useGpuToggle');
const maskStyleToggle = document.getElementById('maskStyleToggle');
const maskStyleButtons = maskStyleToggle
  ? Array.from(maskStyleToggle.querySelectorAll('.kernel-option'))
  : [];
const toolStopButtons = Array.from(document.querySelectorAll('.tool-stop'));
const toolOptionsBlocks = Array.from(document.querySelectorAll('.tool-options'));
const TOOL_MODE_ORDER = ['draw', 'erase', 'fill', 'picker'];
const PREVIEW_TOOL_TYPES = new Set(['brush', 'erase']);
const CROSSHAIR_TOOL_TYPES = new Set(['brush', 'erase', 'fill', 'picker']);

if (savedViewerState) {
  if (brushSizeSlider && typeof savedViewerState.brushDiameter === 'number') {
    brushSizeSlider.value = String(savedViewerState.brushDiameter);
    updateNativeRangeFill(brushSizeSlider);
  }
  if (maskOpacitySlider && typeof savedViewerState.maskOpacity === 'number') {
    maskOpacitySlider.value = Number(savedViewerState.maskOpacity).toFixed(2);
    updateNativeRangeFill(maskOpacitySlider);
  }
  if (maskThresholdSlider && typeof savedViewerState.maskThreshold === 'number') {
    maskThresholdSlider.value = Number(savedViewerState.maskThreshold).toFixed(1);
    updateNativeRangeFill(maskThresholdSlider);
  }
  if (flowThresholdSlider && typeof savedViewerState.flowThreshold === 'number') {
    flowThresholdSlider.value = Number(savedViewerState.flowThreshold).toFixed(1);
    updateNativeRangeFill(flowThresholdSlider);
  }
  if (CONFIG.isVolume) {
    // Volumes default to clean EDGES (outline-only) — what's wanted for slices, and
    // immune to the persisted-style poisoning that hid outlines under a solid fill.
    maskDisplayMode = MASK_DISPLAY_MODES.OUTLINE;
    outlinesVisible = true;
  } else if (typeof savedViewerState.maskDisplayMode === 'string') {
    maskDisplayMode = normalizeMaskDisplayMode(savedViewerState.maskDisplayMode);
    outlinesVisible = maskDisplayMode === MASK_DISPLAY_MODES.OUTLINED || maskDisplayMode === MASK_DISPLAY_MODES.OUTLINE;
  }
  if (gammaSlider && typeof savedViewerState.gamma === 'number') {
    const sliderValue = Math.round(savedViewerState.gamma * 100);
    gammaSlider.value = String(Math.min(600, Math.max(10, sliderValue)));
    updateNativeRangeFill(gammaSlider);
  }
  if ('niter' in savedViewerState) {
    hasPendingSavedNiter = true;
    pendingSavedNiter = savedViewerState.niter;
  }
}

document.querySelectorAll('[data-slider-id]').forEach((root) => {
  registerSlider(root);
});
document.querySelectorAll('[data-dropdown-id]').forEach((root) => {
  registerDropdown(root);
});
updateBrushControls();
updateKernelToggle();

if (labelValueInput) {
  labelValueInput.addEventListener('change', (evt) => {
    applyCurrentLabel(evt.target.value);
  });
  labelValueInput.addEventListener('keydown', (evt) => {
    if (evt.key === 'Enter') {
      applyCurrentLabel(evt.target.value);
    }
  });
}
if (labelStepDown) {
  labelStepDown.addEventListener('click', () => {
    applyCurrentLabel(currentLabel - 1);
  });
}
if (labelStepUp) {
  labelStepUp.addEventListener('click', () => {
    applyCurrentLabel(currentLabel + 1);
  });
}
if (undoButton) {
  undoButton.addEventListener('click', () => {
    undo();
  });
}
if (redoButton) {
  redoButton.addEventListener('click', () => {
    redo();
  });
}
if (resetViewButton) {
  resetViewButton.addEventListener('click', () => {
    // in 3D, Home resets the 3D camera (rotation, zoom and pan: the orbit center
    // back on the volume), as the H key does; in 2D, the 2D view
    if (typeof window.__viewerVolumeResetView === 'function' && window.__viewerVolumeResetView()) return;
    resetView();
  });
}
if (saveStateButton) {
  saveStateButton.addEventListener('click', () => { saveMasks(); });
}
// rotate: in 3D, 90 degrees about the chosen axis (the View pane's axis button);
// in 2D, the image in its plane
if (rotateLeftButton) {
  rotateLeftButton.addEventListener('click', () => {
    if (typeof window.__viewerVolumeRotate === 'function' && window.__viewerVolumeRotate(-90)) return;
    rotateView(-Math.PI / 2);
  });
}
if (rotateRightButton) {
  rotateRightButton.addEventListener('click', () => {
    if (typeof window.__viewerVolumeRotate === 'function' && window.__viewerVolumeRotate(90)) return;
    rotateView(Math.PI / 2);
  });
}
// transpose (2D: the image or the current slice) and reset (2D and 3D)
const transposeButton = document.getElementById('transposeButton');
const resetOrientationButton = document.getElementById('resetOrientationButton');
if (transposeButton) {
  transposeButton.addEventListener('click', () => {
    if (typeof window.__viewerVolumeIs3D === 'function' && window.__viewerVolumeIs3D()) return;   // (2D only)
    transposeView();
  });
}
if (resetOrientationButton) {
  resetOrientationButton.addEventListener('click', () => {
    if (typeof window.__viewerVolumeResetOrientation === 'function' && window.__viewerVolumeResetOrientation()) return;
    resetViewOrientation();
  });
}
setupImageNavigator();


function setupImageNavigator() {
  ViewerFileNav.setupImageNavigator({
    imageNavigator: imageNavigator,
    directoryEntries: directoryEntries,
    currentImageName: currentImageName,
    currentImagePath: currentImagePath,
    truncateFilename: truncateFilename,
    refreshDropdown: refreshDropdown,
    getDropdown: ViewerUI.getDropdown,
  });
}

suppressDoubleTapZoom(leftPanelEl);
suppressDoubleTapZoom(sidebarEl);

attachNumberInputStepper(brushSizeInput, (delta) => {
  setBrushDiameter(brushDiameter + delta, true);
});

attachNumberInputStepper(gammaInput, (delta) => {
  setGamma(currentGamma + delta);
});


const HISTORY_LIMIT = 200;
if (typeof ViewerHistory.init === 'function') {
  try {
    ViewerHistory.init({ limit: HISTORY_LIMIT });
  } catch (err) {
    console.warn('ViewerHistory init failed', err);
  }
}
ViewerState.init({
  debugStateSave: DEBUG_STATE_SAVE,
  log: typeof log === 'function' ? log : null,
  collectViewerState: function () { return collectViewerState(); },
  getLocalStateKey: function () { return localStateKey; },
  getSessionId: function () { return sessionId; },
  getCurrentImagePath: function () { return currentImagePath; },
});
const undoStack = typeof ViewerHistory.getUndoStack === 'function'
  ? ViewerHistory.getUndoStack()
  : [];
const redoStack = typeof ViewerHistory.getRedoStack === 'function'
  ? ViewerHistory.getRedoStack()
  : [];
const viewState = { scale: 1.0, offsetX: 0.0, offsetY: 0.0, rotation: 0.0, transposed: false };
// The view's linear part at unit scale, image -> screen: rotation after an optional
// transpose (x and y swapped), as [a, b, c, d] for x' = a x + c y, y' = b x + d y
// (canvas setTransform order). Every transform below goes through it.
function viewLinear() {
  const cos = Math.cos(viewState.rotation), sin = Math.sin(viewState.rotation);
  return viewState.transposed ? [-sin, cos, cos, sin] : [cos, sin, -sin, cos];
}
let maskVisible = true;
let imageVisible = true;
let currentLabel = 1;
if (savedViewerState && typeof savedViewerState.currentLabel === 'number' && savedViewerState.currentLabel > 0) {
  currentLabel = savedViewerState.currentLabel;
}
let originalImageData = null;
// Full-precision (16-bit) copy of the displayed grayscale image, normalized to
// the data's own min..max. The histogram, the percentiles and the 2D display use
// it, so nothing is binned to 8 bits on the way to the screen; the 8-bit
// originalImageData remains for RGB images and as a fallback.
let sourceU16 = null;
let sourceValueRange = null;             // [min, max] in the data's own units
function rawUrlFor(url) {
  if (typeof url !== 'string') return null;
  if (url.indexOf('/api/volume_slice/') >= 0) return url.replace('/api/volume_slice/', '/api/volume_slice_raw/');
  if (url.indexOf('/api/image/') >= 0) return url.replace('/api/image/', '/api/image_raw/');
  return null;
}
function fetchRawU16(url) {
  const raw = rawUrlFor(url);
  if (!raw) return Promise.resolve(null);
  return fetch(raw).then(async (r) => {
    if (!r.ok) return null;
    const range = (r.headers.get('X-Value-Range') || '').split(',').map(Number);
    return { u16: new Uint16Array(await r.arrayBuffer()),
             range: range.length === 2 && range.every(Number.isFinite) ? range : null };
  }).catch(() => null);
}
function setSourceRaw(raw) {
  if (raw && raw.u16 && raw.u16.length === imgWidth * imgHeight) {
    sourceU16 = raw.u16;
    if (raw.range) sourceValueRange = raw.range;
  } else {
    sourceU16 = null;
  }
}
// The HDR layer takes the full-precision values when there are any.
let hdrImageDirty = false;               // the layer is off and still holds an older slice
let hdrValues = null;                    // reused across slices (the layer copies it)
function hdrSetImage() {
  hdrImageDirty = false;
  if (!window.OcdHdr) return;
  if (sourceU16) {
    if (!hdrValues || hdrValues.length !== sourceU16.length) hdrValues = new Float32Array(sourceU16.length);
    const f = hdrValues;
    for (let i = 0; i < f.length; i += 1) f[i] = sourceU16[i] / 65535;
    OcdHdr.setImage(f, imgWidth, imgHeight);
  } else {
    OcdHdr.setImage(originalImageData, imgWidth, imgHeight);
  }
}
// A window position (0..255 along the histogram) in the data's own units.
function windowValueLabel(v) {
  if (!sourceValueRange) return (Math.round(v * 10) / 10).toString();
  const x = sourceValueRange[0] + (v / 255) * (sourceValueRange[1] - sourceValueRange[0]);
  return Number(x.toPrecision(5)).toString();
}
let isPanning = false;
let isPainting = false;
let lastPoint = { x: 0, y: 0 };
let tool = 'brush';
let spacePan = false;

const FPS_SAMPLE_LIMIT = 30;
let fpsSamples = [];
let lastFrameTimestamp = (typeof performance !== 'undefined' ? performance.now() : Date.now());
let lastFpsUpdate = lastFrameTimestamp;
const DEFAULT_FRAME_INTERVAL_MS = 1000 / 60;
const MIN_FRAME_INTERVAL_MS = 1000 / 240;
let frameIntervalEstimateMs = DEFAULT_FRAME_INTERVAL_MS;
let drawRequestHandle = 0;
let drawRequestPending = false;
let lastDrawCompletedAt = lastFrameTimestamp;

let eraseActive = false;
let erasePreviousLabel = null;
let isSegmenting = false;
let histogramData = null;
let windowLow = 0;
let windowHigh = 255;
let currentGamma = 1.0;
const NITER_MIN = -1;
const NITER_MAX = 400;
let niter = typeof CONFIG.niter === 'number' ? clamp(CONFIG.niter, 0, NITER_MAX) : 0;
let niterAuto = typeof CONFIG.niter !== 'number';
if (hasPendingSavedNiter) {
  setNiter(pendingSavedNiter, { silent: true });
  hasPendingSavedNiter = false;
  pendingSavedNiter = null;
}

let histDragTarget = null;
let histDragOffset = 0;
let cursorInsideCanvas = false;
let cursorInsideImage = false;
let maskOpacity = CONFIG.maskOpacity ?? 0.8;
const MASK_THRESHOLD_MIN = -5;
const MASK_THRESHOLD_MAX = 5;
const FLOW_THRESHOLD_MIN = 0;
const FLOW_THRESHOLD_MAX = 5;
let maskThreshold = clamp(
  typeof CONFIG.maskThreshold === 'number' ? CONFIG.maskThreshold : -2,
  MASK_THRESHOLD_MIN,
  MASK_THRESHOLD_MAX,
);
const DEFAULT_SEGMENTATION_MODEL = 'bact_phase_affinity';
// Colormaps with hasOffset=true are cyclic and support hue rotation
// Colormaps with hasOffset=false are linear gradients (no offset control)

const SEGMENTATION_MODELS = [
  'bact_phase_omni',
  'bact_fluor_omni',
  'worm_omni',
  'worm_bact_omni',
  'worm_high_res_omni',
  'cyto2_omni',
  'bact_phase_cp',
  'bact_fluor_cp',
  'plant_cp',
  'worm_cp',
  'plant_omni',
  'bact_phase_affinity',
];
let segmentationModel = typeof CONFIG.model === 'string'
  ? CONFIG.model
  : DEFAULT_SEGMENTATION_MODEL;
let customSegmentationModelPath = null;
let flowThreshold = clamp(
  typeof CONFIG.flowThreshold === 'number' ? CONFIG.flowThreshold : 0,
  FLOW_THRESHOLD_MIN,
  FLOW_THRESHOLD_MAX,
);
let clusterEnabled = typeof CONFIG.cluster === 'boolean' ? CONFIG.cluster : false;
let affinitySegEnabled = typeof CONFIG.affinitySeg === 'boolean' ? CONFIG.affinitySeg : true;
let segMode = affinitySegEnabled ? 'affinity' : (clusterEnabled ? 'cluster' : 'none');
let userAdjustedScale = false;
let viewStateRestored = false;
const touchPointers = new Map();
window.addEventListener('blur', handleWindowBlur);
const brushTapHistory = { pen: 0, mouse: 0 };
const brushTapLastPos = { pen: null, mouse: null };
let brushTapUndoBaseline = null;
let pendingBrushDoubleTap = null;
const BRUSH_DOUBLE_TAP_MAX_INTERVAL_MOUSE_MS = 220;
const BRUSH_DOUBLE_TAP_MAX_INTERVAL_STYLUS_MS = 420;
const BRUSH_DOUBLE_TAP_MAX_POINTER_DISTANCE = 24;
window.ViewerBrush = window.ViewerBrush || {};
const brushApi = window.ViewerBrush;
window.ViewerPainting = window.ViewerPainting || {};
const paintingApi = window.ViewerPainting;
if (typeof brushApi.init === 'function') {
  try {
    brushApi.init({
      getBrushDiameter: () => brushDiameter,
      getBrushKernelMode: () => brushKernelMode,
      modes: BRUSH_KERNEL_MODES,
      getImageDimensions: () => ({ width: imgWidth, height: imgHeight }),
      previewCanvas,
      previewCtx,
      canvas,
      viewer,
      applyViewTransform,
      getViewState: () => viewState,
      getDpr: () => dpr,
      getTool: () => tool,
      previewToolTypes: PREVIEW_TOOL_TYPES,
      crosshairToolTypes: CROSSHAIR_TOOL_TYPES,
      isCrosshairEnabled: () => BRUSH_CROSSHAIR_ENABLED,
      isDebugTouchOverlay: () => debugTouchOverlay,
      getTouchPointers: () => touchPointers,
    });
  } catch (err) {
    console.warn('ViewerBrush init failed', err);
  }
}
const paintingInitOptions = {
  maskValues,
  outlineState,
  viewState,
  getImageDimensions: () => ({ width: imgWidth, height: imgHeight }),
  getCurrentLabel: () => currentLabel,
  setCurrentLabel: (value) => {
    currentLabel = value;
    if (value > currentMaxLabel) {
      currentMaxLabel = value;
      shufflePermutation = null;
      markPaletteDirty();
      clearColorCaches();
    }
    refreshSequentialLabels();
    updateMaskLabel();
  },
  hasNColor,
  isNColorActive: () => nColorActive,
  getMaskHasNonZero: () => maskHasNonZero,
  setMaskHasNonZero: (value) => {
    maskHasNonZero = Boolean(value);
  },
  markMaskIndicesDirty,
  markMaskTextureFullDirty,
  markOutlineTextureFullDirty,
  markOutlineIndicesDirty,
  updateAffinityGraphForIndices,
  rebuildLocalAffinityGraph,
  markAffinityGeometryDirty,
  getAffinityGraphInfo: () => affinityGraphInfo,
  getAffinitySteps: () => affinitySteps,
  hasLiveAffinityOverlay: () => Boolean(webglOverlay && webglOverlay.enabled && LIVE_AFFINITY_OVERLAY_UPDATES),
  isWebglPipelineActive,
  clearColorCaches,
  requestPaintFrame: () => requestPaintFrame(),
  scheduleStateSave: () => scheduleStateSave(),
  pushHistory,
  log,
  draw,
  scheduleDraw: (options) => scheduleDraw(options),
  redrawMaskCanvas,
  markNeedsMaskRedraw: () => {
    needsMaskRedraw = true;
  },
  applySegmentationMask: showSegmentation,
  getPendingSegmentationPayload: () => pendingSegmentationPayload,
  setPendingSegmentationPayload: (value) => {
    pendingSegmentationPayload = value;
  },
  getPendingMaskRebuild: () => pendingMaskRebuild,
  setPendingMaskRebuild: (value) => {
    pendingMaskRebuild = Boolean(value);
  },
  getSegmentationTimer: () => segmentationUpdateTimer,
  setSegmentationTimer: (value) => {
    segmentationUpdateTimer = value;
  },
  canRebuildMask: () => canRebuildMask,
  triggerMaskRebuild,
  applyMaskRedrawImmediate,
  collectBrushIndices: (target, x, y) => {
    if (typeof brushApi.collectBrushIndices === 'function') {
      brushApi.collectBrushIndices(target, x, y);
    }
  },
  enqueueAffinityIndexBatch: (buffer, length) => enqueueAffinityIndexBatch(buffer, length),
  onMaskBufferReplaced: (next) => {
    maskValues = next;
    if (!next || !next.length) {
      return;
    }
    if (affinityGraphSource === 'remote') {
      return;
    }
    if (!maskHasNonZero) {
      return;
    }
    const lastBuild = typeof window !== 'undefined' && window.__VIEWER_DEBUG__
      ? window.__VIEWER_DEBUG__.lastLocalAffinityBuild
      : null;
    const localGraphEmpty = Boolean(lastBuild && lastBuild.hasValues && lastBuild.nonZero === false);
    const missingGraph = !affinityGraphInfo || !affinityGraphInfo.values || !affinityGraphInfo.stepCount;
    if (!localGraphEmpty && !missingGraph) {
      return;
    }
    affinityGraphNeedsLocalRebuild = true;
    if (showAffinityGraph || affinitySegEnabled || outlinesVisible) {
      try {
        rebuildLocalAffinityGraph();
      } catch (err) {
        log('affinity rebuild after mask buffer replace failed', err);
      }
    }
  },
  debugFillPerformance: () => DEBUG_FILL_PERF,
  enableMaskPipelineV2: ENABLE_MASK_PIPELINE_V2,
};
let paintingInitApplied = false;
let debugGridBootstrapped = false;

function logDebugGridStatus(reason) {
  if (!window.__VIEWER_DEBUG__ || !window.__VIEWER_DEBUG__.gridLogs) {
    return;
  }
  if (!paintingApi || typeof paintingApi.__debugGetState !== 'function') {
    return;
  }
  try {
    const state = paintingApi.__debugGetState();
    const ctx = state && state.ctx;
    if (!ctx || !ctx.maskValues) {
      console.log('[debug-grid]', reason, 'no ctx/mask');
      return;
    }
    const mask = ctx.maskValues;
    let nonZero = 0;
    for (let i = 0; i < mask.length; i += 1) {
      if ((mask[i] | 0) > 0) {
        nonZero += 1;
      }
    }
    console.log('[debug-grid]', reason, {
      total: mask.length,
      nonZero,
      trackerReady: Boolean(state.componentTracker && state.componentTracker.components),
      affinityInfo: typeof window.__VIEWER_DEBUG__ === 'object' && window.__VIEWER_DEBUG__
        && typeof window.__VIEWER_DEBUG__.getAffinityInfo === 'function'
        ? window.__VIEWER_DEBUG__.getAffinityInfo()
        : null,
    });
  } catch (err) {
    console.log('[debug-grid]', reason, 'error', err);
  }
}

function ensureDebugGridBootstrap() {
  if (!window.__VIEWER_FORCE_GRID_MASK__ || debugGridBootstrapped) {
    return;
  }
  if (!paintingApi || typeof paintingApi.__debugGetState !== 'function') {
    return;
  }
  const paintingState = paintingApi.__debugGetState();
  if (!paintingState || !paintingState.ctx) {
    return;
  }
  const ctx = paintingState.ctx;
  const execute = () => {
    if (paintingState.componentTracker && typeof paintingState.componentTracker.rebuild === 'function') {
      try {
        paintingState.componentTracker.rebuild(ctx);
      } catch (err) {
        log('debug grid tracker bootstrap failed', err);
      }
    }
    try {
      rebuildLocalAffinityGraph();
    } catch (err) {
      log('debug grid affinity bootstrap failed', err);
    }
    if (typeof markAffinityGeometryDirty === 'function') {
      markAffinityGeometryDirty();
    }
    markMaskTextureFullDirty();
    markOutlineTextureFullDirty();
    needsMaskRedraw = true;
    if (typeof ctx.scheduleStateSave === 'function') {
      try {
        ctx.scheduleStateSave();
      } catch (err) {
        log('debug grid bootstrap scheduleStateSave failed', err);
      }
    }
    try {
      requestPaintFrame();
    } catch (err) {
      if (err && /nColorActive/.test(String(err))) {
        if (typeof setTimeout === 'function') {
          setTimeout(() => {
            try { requestPaintFrame(); } catch (_) { /* ignore */ }
          }, 0);
        }
      } else {
        throw err;
      }
    }
    if (window.__VIEWER_DEBUG__) {
      window.__VIEWER_DEBUG__.gridBootstrapCompleted = true;
    }
  };
  debugGridBootstrapped = true;
  if (typeof setTimeout === 'function') {
    setTimeout(execute, 0);
    setTimeout(() => logDebugGridStatus('post-bootstrap'), 1000);
  } else if (typeof requestAnimationFrame === 'function') {
    requestAnimationFrame(() => {
      execute();
      logDebugGridStatus('post-bootstrap-ra');
    });
  } else {
    execute();
    logDebugGridStatus('post-bootstrap-sync');
  }
}
function applyPaintingInit() {
  if (paintingInitApplied) {
    return true;
  }
  if (typeof paintingApi.init !== 'function') {
    return false;
  }
  try {
    paintingApi.init(paintingInitOptions);
    paintingInitApplied = true;
    if (typeof setTimeout === 'function') {
      setTimeout(() => ensureDebugGridBootstrap(), 0);
    } else {
      ensureDebugGridBootstrap();
    }
  } catch (err) {
    console.warn('ViewerPainting init failed', err);
  }
  return paintingInitApplied;
}
if (!applyPaintingInit()) {
  Object.defineProperty(paintingApi, 'init', {
    configurable: true,
    enumerable: true,
    get: () => undefined,
    set(fn) {
      Object.defineProperty(paintingApi, 'init', {
        configurable: true,
        enumerable: true,
        writable: true,
        value: fn,
      });
      applyPaintingInit();
    },
  });
}

if (typeof window !== 'undefined') {
  window.__VIEWER_DEBUG__ = window.__VIEWER_DEBUG__ || {};
  window.__VIEWER_DEBUG__.walkGridFill = async function walkGridFill(options = {}) {
    const painting = window.ViewerPainting;
    if (!painting || typeof painting.__debugGetState !== 'function') {
      throw new Error('ViewerPainting debug state unavailable');
    }
    const state = painting.__debugGetState();
    const ctx = state.ctx;
    if (!ctx || !ctx.maskValues || typeof ctx.getImageDimensions !== 'function') {
      throw new Error('Painting context missing required helpers');
    }
    const dims = ctx.getImageDimensions();
    const width = dims.width | 0;
    const height = dims.height | 0;
    if (options.forceGrid && typeof painting.__debugApplyGridIfNeeded === 'function') {
      painting.__debugApplyGridIfNeeded(true);
      await new Promise((resolve) => setTimeout(resolve, options.settleDelay || 50));
    }
    const mask = ctx.maskValues;
    const resolvedTargetLabel = Number.isFinite(options.targetLabel)
      ? (options.targetLabel | 0)
      : ((window.__VIEWER_DEBUG__ && typeof window.__VIEWER_DEBUG__.gridBackgroundLabel === 'number')
        ? window.__VIEWER_DEBUG__.gridBackgroundLabel | 0
        : 0);
    const targetLabel = resolvedTargetLabel;
    const paintLabel = Number.isFinite(options.paintLabel)
      ? (options.paintLabel | 0)
      : 1;
    if (targetLabel === paintLabel) {
      throw new Error('walkGridFill paintLabel matches targetLabel; choose a different paintLabel.');
    }
    const visited = new Set();
    const components = [];
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const idx = y * width + x;
        if ((mask[idx] | 0) !== targetLabel || visited.has(idx)) {
          continue;
        }
        const comp = [];
        const queue = [idx];
        visited.add(idx);
        while (queue.length) {
          const current = queue.pop();
          if ((mask[current] | 0) !== targetLabel) {
            continue;
          }
          comp.push(current);
          const cx = current % width;
          const cy = (current / width) | 0;
          const neighbors = [
            cy > 0 ? current - width : -1,
            cy < height - 1 ? current + width : -1,
            cx > 0 ? current - 1 : -1,
            cx < width - 1 ? current + 1 : -1,
          ];
          for (const n of neighbors) {
            if (n >= 0 && !visited.has(n)) {
              visited.add(n);
              queue.push(n);
            }
          }
        }
        if (comp.length) {
          components.push(comp);
        }
      }
    }
    const fastMode = Boolean(options.fast || options.instant || options.noDelay);
    const delay = fastMode
      ? 0
      : (Number.isFinite(options.delay) ? Math.max(0, options.delay) : 35);
    const useAnimationFrameDelay = !fastMode && delay <= 0 && typeof requestAnimationFrame === 'function';
    const documentHidden = typeof document !== 'undefined'
      && typeof document.visibilityState === 'string'
      && document.visibilityState === 'hidden';
    const waitForFrame = () => new Promise((resolve) => {
      if (typeof requestAnimationFrame === 'function') {
        let settled = false;
        const finish = () => {
          if (settled) {
            return;
          }
          settled = true;
          resolve();
        };
        requestAnimationFrame(() => finish());
        // Fallback in case RAF never fires (hidden tabs / throttled timers)
        setTimeout(finish, 32);
        return;
      }
      setTimeout(resolve, 0);
    });
    const waitForDelay = (ms) => new Promise((resolve) => setTimeout(resolve, Math.max(0, ms | 0)));
    const results = [];
    const wantsVisualFastUpdates = fastMode
      && !(options.visual === false || options.visualize === false);
    for (let tile = 0; tile < components.length; tile += 1) {
      const comp = components[tile];
      const sampleIdx = comp[Math.floor(comp.length / 2)] | 0;
      const sx = sampleIdx % width;
      const sy = (sampleIdx / width) | 0;
      const maskBefore = ctx.maskValues[sampleIdx] | 0;
      ctx.setCurrentLabel(paintLabel);
      painting.floodFill({ x: sx, y: sy });
      if (fastMode) {
        if (wantsVisualFastUpdates && !documentHidden) {
          await waitForFrame();
        }
      } else if (useAnimationFrameDelay) {
        await waitForFrame();
      } else if (delay > 0) {
        await waitForDelay(delay);
      } else {
        await waitForFrame();
      }
      let failures = 0;
      for (let i = 0; i < comp.length; i += 1) {
        const idx = comp[i] | 0;
        if ((ctx.maskValues[idx] | 0) !== paintLabel) {
          failures += 1;
        }
      }
      const lastResult = painting.__debugGetState().lastFillResult;
      const entry = {
        tile,
        componentSize: comp.length,
        sample: { x: sx, y: sy, idx: sampleIdx },
        failures,
        lastFill: lastResult ? Object.assign({}, lastResult) : null,
        finalizeCount: state && typeof state.finalizeCallCount === 'number'
          ? state.finalizeCallCount
          : null,
        maskBefore,
      };
      console.log('[debug-walk-grid]', entry);
      results.push(entry);
      if (failures > 0) {
        break;
      }
    }
    return results;
  };
}
window.ViewerInteractions = window.ViewerInteractions || {};
const interactionsApi = window.ViewerInteractions;
if (!interactionsApi || typeof interactionsApi.init !== 'function') {
  console.warn('ViewerInteractions helpers missing; ensure /static/js/interactions.js loads before app.js');
}
let pinchState = null;
let panPointerId = null;
let activePointerId = null;
let gestureState = null;
let wheelRotationBuffer = 0;

// Interaction dot overlay removed; dot is now the cursor itself

const MIN_GAMMA = 0.1;
const MAX_GAMMA = 6.0;
const DEFAULT_GAMMA = 1.0;
const HIST_HANDLE_THRESHOLD = 8;
let autoFitPending = true;

function resizePreviewCanvas() {
  if (typeof brushApi.resizePreviewCanvas === 'function') {
    brushApi.resizePreviewCanvas();
  }
}

function drawBrushPreview(point, options = {}) {
  if (typeof brushApi.drawBrushPreview === 'function') {
    brushApi.drawBrushPreview(point, options);
  }
}

function getBrushKernelCenter(x, y) {
  if (typeof brushApi.getBrushKernelCenter === 'function') {
    return brushApi.getBrushKernelCenter(x, y);
  }
  return { x, y };
}

function enumerateBrushPixels(centerX, centerY) {
  if (typeof brushApi.enumerateBrushPixels === 'function') {
    return brushApi.enumerateBrushPixels(centerX, centerY);
  }
  return [];
}

function collectBrushIndices(target, centerX, centerY) {
  if (typeof brushApi.collectBrushIndices === 'function') {
    brushApi.collectBrushIndices(target, centerX, centerY);
  }
}

function scheduleGestureUpdate() {
  if (interactionsApi && typeof interactionsApi.scheduleGestureUpdate === 'function') {
    interactionsApi.scheduleGestureUpdate();
  }
}

function applyPendingGestureUpdate() {
  if (interactionsApi && typeof interactionsApi.applyPendingGestureUpdate === 'function') {
    interactionsApi.applyPendingGestureUpdate();
  }
}

function renderHoverPreview() {
  if (interactionsApi && typeof interactionsApi.renderHoverPreview === 'function') {
    interactionsApi.renderHoverPreview();
    return;
  }
  const point = getHoverPoint();
  if (!point) {
    drawBrushPreview(null);
    return;
  }
  if (PREVIEW_TOOL_TYPES.has(tool)) {
    drawBrushPreview(point);
    return;
  }
  if (CROSSHAIR_TOOL_TYPES.has(tool) && cursorInsideImage) {
    drawBrushPreview(point, { crosshairOnly: true });
    return;
  }
  drawBrushPreview(null);
}

function getHoverPoint() {
  if (interactionsApi && typeof interactionsApi.getHoverPoint === 'function') {
    return interactionsApi.getHoverPoint();
  }
  return null;
}

function getHoverScreenPoint() {
  if (interactionsApi && typeof interactionsApi.getHoverScreenPoint === 'function') {
    return interactionsApi.getHoverScreenPoint();
  }
  return null;
}

function setHoverState(worldPoint, screenPoint = null) {
  if (interactionsApi && typeof interactionsApi.setHoverState === 'function') {
    interactionsApi.setHoverState(worldPoint, screenPoint);
  }
}

function clearHoverState() {
  if (interactionsApi && typeof interactionsApi.clearHoverState === 'function') {
    interactionsApi.clearHoverState();
  }
}

function queuePanPointer(point) {
  if (interactionsApi && typeof interactionsApi.queuePanPointer === 'function') {
    interactionsApi.queuePanPointer(point);
  }
}

function queueHoverUpdate(point, hasPreview = false) {
  if (interactionsApi && typeof interactionsApi.queueHoverUpdate === 'function') {
    interactionsApi.queueHoverUpdate(point, { hasPreview });
  }
}

function clearInteractionPending() {
  if (interactionsApi && typeof interactionsApi.clearPending === 'function') {
    interactionsApi.clearPending();
  }
}

if (interactionsApi && typeof interactionsApi.init === 'function') {
  interactionsApi.init({
    pointerState,
    getTool: () => tool,
    getPreviewToolTypes: () => PREVIEW_TOOL_TYPES,
    getCrosshairToolTypes: () => CROSSHAIR_TOOL_TYPES,
    isCursorInsideImage: () => cursorInsideImage,
    drawBrushPreview: (point, options) => drawBrushPreview(point, options),
    updateHoverInfo: (point) => updateHoverInfo(point),
    draw: () => draw(),
    scheduleDraw: (options) => scheduleDraw(options),
    screenToImage: (point) => screenToImage(point),
    setCursorHold: (style) => setCursorHold(style),
    cursorStyles: { dot: dotCursorCss },
    normalizeAngle: (value) => normalizeAngle(value),
    setOffsetForImagePoint: (imagePoint, origin) => setOffsetForImagePoint(imagePoint, origin),
    getViewState: () => viewState,
    setViewStateScale: (value) => {
      viewState.scale = value;
    },
    setViewStateRotation: (value) => {
      viewState.rotation = value;
    },
    applyPanDelta: (dx, dy) => {
      viewState.offsetX += dx;
      viewState.offsetY += dy;
    },
    markViewStateDirty: () => {
      viewStateDirty = true;
    },
    setUserAdjustedScale: (value) => {
      userAdjustedScale = Boolean(value);
    },
    setAutoFitPending: (value) => {
      autoFitPending = Boolean(value);
    },
    processPaintQueue: () => (typeof paintingApi.processPaintQueue === 'function'
      ? paintingApi.processPaintQueue()
      : null),
    isPainting: () => isPainting,
    isPanning: () => isPanning,
    getLastPointer: () => ({ x: lastPoint.x, y: lastPoint.y }),
    setLastPointer: (value) => {
      if (value && Number.isFinite(value.x) && Number.isFinite(value.y)) {
        lastPoint = { x: value.x, y: value.y };
      }
    },
    getGestureState: () => gestureState,
    setGestureState: (value) => {
      gestureState = value;
    },
    requestAnimationFrame: (callback) => requestAnimationFrame(callback),
  });
}

function schedulePointerFrame() {
  if (interactionsApi && typeof interactionsApi.schedulePointerFrame === 'function') {
    interactionsApi.schedulePointerFrame();
  }
}

function queuePaintPoint(world) {
  if (typeof paintingApi.queuePaintPoint === 'function') {
    paintingApi.queuePaintPoint(world);
  }
}

function updateCursor() {
  if (cursorOverride) {
    canvas.style.cursor = cursorOverride;
    return;
  }
  if (!cursorInsideCanvas) {
    canvas.style.cursor = 'default';
    return;
  }
  if (CROSSHAIR_TOOL_TYPES.has(tool) && cursorInsideImage) {
    canvas.style.cursor = 'none';
  } else {
    canvas.style.cursor = 'default';
  }
}

function updateMaskLabel() {
  if (maskLabel) {
    const prefix = nColorActive ? 'Mask Group' : 'Mask Label';
    maskLabel.textContent = prefix + ': ' + currentLabel;
  }
  updateLabelControls();
}

function updateHistoryButtons() {
  // In volume mode the SERVER owns the mask + its undo history; the buttons
  // reflect the server's state, not the (unused) local client stack.
  const vol = (typeof window.__viewerVolumeActive === 'function') && window.__viewerVolumeActive();
  if (undoButton) {
    const can = vol
      ? !!(window.__viewerVolumeCanUndo && window.__viewerVolumeCanUndo())
      : ((typeof ViewerHistory.getUndoCount === 'function') ? ViewerHistory.getUndoCount() : 0) > 0;
    undoButton.disabled = !can;
  }
  if (redoButton) {
    const can = vol
      ? !!(window.__viewerVolumeCanRedo && window.__viewerVolumeCanRedo())
      : ((typeof ViewerHistory.getRedoCount === 'function') ? ViewerHistory.getRedoCount() : 0) > 0;
    redoButton.disabled = !can;
  }
}
window.__viewerUpdateHistory = updateHistoryButtons;

function updateLabelControls() {
  if (!labelValueInput) {
    return;
  }
  labelValueInput.value = String(currentLabel);
  if (currentLabel > 0) {
    let rgb = null;
    if (typeof nColorActive !== 'undefined' && typeof rawColorMap !== 'undefined') {
      rgb = nColorActive
        ? getNColorLabelColor(currentLabel)
        : getRawLabelColor(currentLabel);
    } else {
      rgb = hashColorForLabel(currentLabel, 0.0);
    }
    if (Array.isArray(rgb) && rgb.length >= 3) {
      const [r, g, b] = rgb;
      const color = 'rgb(' + (r | 0) + ', ' + (g | 0) + ', ' + (b | 0) + ')';
      const textColor = readableTextColor([r, g, b]);
      labelValueInput.style.setProperty('background', color);
      labelValueInput.style.setProperty('background-clip', 'padding-box');
      labelValueInput.style.setProperty('border-color', 'var(--slider-track-border)');
      labelValueInput.style.setProperty('color', textColor);
      labelValueInput.style.setProperty('caret-color', textColor);
      updateAccentColorsFromRgb(rgb);
      return;
    }
  }
  labelValueInput.style.removeProperty('background');
  labelValueInput.style.removeProperty('background-clip');
  labelValueInput.style.removeProperty('border-color');
  labelValueInput.style.removeProperty('color');
  labelValueInput.style.removeProperty('caret-color');
  resetAccentColors();
}

function updateMaskVisibilityLabel() {
  if (!maskVisibility) {
    return;
  }
  maskVisibility.textContent = 'Mask Layer: ' + (maskVisible ? 'On' : 'Off') + " (toggle with 'M')";
}

function updateMaskOpacityLabel() {
}

function updateToolInfo() {
  if (!toolInfo) {
    return;
  }
  const mode = getActiveToolMode();
  let description = 'Brush (B)';
  if (mode === 'erase') {
    description = 'Erase (E)';
  } else if (mode === 'fill') {
    description = 'Fill (G)';
  } else if (mode === 'picker') {
    description = 'Eyedropper (I)';
  }
  toolInfo.textContent = 'Tool: ' + description;
}

function applyCurrentLabel(nextLabel, { scheduleSave = true } = {}) {
  const parsed = Number(nextLabel);
  if (!Number.isFinite(parsed)) {
    updateLabelControls();
    return;
  }
  const normalized = Math.max(0, Math.floor(parsed));
  if (normalized === currentLabel) {
    updateLabelControls();
    return;
  }
  if (eraseActive && normalized !== 0) {
    stopEraseOverride();
  }
  currentLabel = normalized;
  // Update max label tracking if selecting a higher label
  if (normalized > currentMaxLabel) {
    currentMaxLabel = normalized;
    shufflePermutation = null;
    markPaletteDirty();
    clearColorCaches();
  }
  if (refreshSequentialLabels()) draw();
  updateMaskLabel();
  if (scheduleSave) {
    scheduleStateSave();
  }
}

function updateImageInfo() {
  if (!imageInfo) {
    return;
  }
  if (currentImageName) {
    if (directoryPath) {
      imageInfo.textContent = currentImageName + ' — ' + directoryPath;
    } else {
      imageInfo.textContent = currentImageName;
    }
  } else {
    imageInfo.textContent = 'Sample Image';
  }
}

function startEraseOverride() {
  if (eraseActive) {
    return;
  }
  eraseActive = true;
  erasePreviousLabel = currentLabel;
  setTool('brush');
  currentLabel = 0;
  updateMaskLabel();
  updateToolButtons();
}

function stopEraseOverride() {
  if (!eraseActive) {
    return;
  }
  if (erasePreviousLabel !== null) {
    currentLabel = erasePreviousLabel;
  }
  eraseActive = false;
  erasePreviousLabel = null;
  updateMaskLabel();
  updateToolButtons();
}

function setTool(nextTool) {
  if (tool === nextTool) {
    updateToolButtons();
    return;
  }
  tool = nextTool;
  updateToolInfo();
  updateCursor();
  updateToolButtons();
  renderHoverPreview();
}

function getActiveToolMode() {
  if (eraseActive) {
    return 'erase';
  }
  if (tool === 'fill') {
    return 'fill';
  }
  if (tool === 'picker') {
    return 'picker';
  }
  return 'draw';
}


function updateToolOptions() {
  if (!toolOptionsBlocks.length) {
    return;
  }
  const mode = getActiveToolMode();
  toolOptionsBlocks.forEach((block) => {
    const tools = (block.getAttribute('data-tool') || '')
      .split(',')
      .map((value) => value.trim())
      .filter(Boolean);
    const active = tools.includes(mode);
    block.style.display = active ? 'flex' : 'none';
  });
  // a tool with no options (fill, eyedropper) hides the pane body too, so the
  // pane is just its header row instead of keeping the body's gap below it
  const hasOptions = toolOptionsBlocks.some((block) => block.style.display !== 'none'
    && !block.classList.contains('tool-options--empty'));
  const body = toolOptionsBlocks[0].closest('.panel-body');
  if (body) body.hidden = !hasOptions;
}

function updateToolButtons() {
  if (!toolStopButtons || !toolStopButtons.length) {
    return;
  }
  const mode = getActiveToolMode();
  toolStopButtons.forEach((btn) => {
    const btnMode = btn.getAttribute('data-mode');
    const isActive = btnMode === mode;
    if (isActive) {
      btn.setAttribute('data-active', 'true');
      btn.setAttribute('aria-pressed', 'true');
    } else {
      btn.removeAttribute('data-active');
      btn.setAttribute('aria-pressed', 'false');
    }
  });
  updateToolOptions();
}

function selectToolMode(mode) {
  switch (mode) {
    case 'erase':
      startEraseOverride();
      break;
    case 'fill':
      if (eraseActive) stopEraseOverride();
      setTool('fill');
      break;
    case 'picker':
      if (eraseActive) stopEraseOverride();
      setTool('picker');
      break;
    case 'draw':
    default:
      if (eraseActive) stopEraseOverride();
      setTool('brush');
      break;
  }
  updateToolButtons();
}

function updateBrushControls() {
  if (brushSizeSlider) {
    brushSizeSlider.value = String(brushDiameter);
    updateNativeRangeFill(brushSizeSlider);
    refreshSlider('brushSizeSlider');
  }
  if (brushSizeInput) {
    brushSizeInput.value = String(brushDiameter);
  }
}

function setBrushDiameter(nextDiameter, fromUser = false) {
  const clamped = clampBrushDiameter(nextDiameter);
  if (brushDiameter === clamped) {
    if (fromUser) {
      setTool('brush');
    }
    return;
  }
  brushDiameter = clamped;
  updateBrushControls();
  log('brush size set to ' + brushDiameter);
  if (fromUser) {
    selectToolMode('draw');
    scheduleStateSave();
  }
  refreshSlider('brushSizeSlider');
  drawBrushPreview(getHoverPoint());
}

function syncMaskOpacityControls() {
  if (maskOpacitySlider) {
    maskOpacitySlider.value = maskOpacity.toFixed(2);
    updateNativeRangeFill(maskOpacitySlider);
    refreshSlider('maskOpacity');
  }
  if (maskOpacityInput && document.activeElement !== maskOpacityInput) {
    maskOpacityInput.value = maskOpacity.toFixed(2);
  }
  updateMaskOpacityLabel();
}

function setMaskOpacity(value, { silent = false } = {}) {
  const numeric = typeof value === 'number' ? value : parseFloat(value);
  if (Number.isNaN(numeric)) {
    syncMaskOpacityControls();
    return;
  }
  const clamped = clamp(numeric, 0, 1);
  if (maskOpacity === clamped && !silent) {
    syncMaskOpacityControls();
    return;
  }
  maskOpacity = clamped;
  syncMaskOpacityControls();
  // the 3D view's labels too
  try {
    const vg = window.__volumeMode && window.__volumeMode.gpu && window.__volumeMode.gpu();
    if (vg && vg.setLabelOpacity) vg.setLabelOpacity(maskOpacity);
  } catch (e) { /* not in 3D */ }
  if (!silent) {
    if (!isWebglPipelineActive()) {
      redrawMaskCanvas();
    }
    scheduleDraw();
    scheduleStateSave();
  }
}

function updateMaskThresholdLabel() {
}

function syncMaskThresholdControls() {
  if (maskThresholdSlider) {
    maskThresholdSlider.value = maskThreshold.toFixed(1);
    updateNativeRangeFill(maskThresholdSlider);
    refreshSlider('maskThreshold');
  }
  if (maskThresholdInput && document.activeElement !== maskThresholdInput) {
    maskThresholdInput.value = maskThreshold.toFixed(1);
  }
  updateMaskThresholdLabel();
}

function setMaskThreshold(value, { silent = false } = {}) {
  const numeric = typeof value === 'number' ? value : parseFloat(value);
  if (Number.isNaN(numeric)) {
    syncMaskThresholdControls();
    return;
  }
  const clamped = clamp(numeric, MASK_THRESHOLD_MIN, MASK_THRESHOLD_MAX);
  if (maskThreshold === clamped && !silent) {
    syncMaskThresholdControls();
    return;
  }
  maskThreshold = clamped;
  syncMaskThresholdControls();
  if (!silent) {
    scheduleMaskRebuild({ interactive: true });
    scheduleStateSave();
  }
}

function updateFlowThresholdLabel() {
}


function syncNiterControls() {
  const isAuto = Boolean(niterAuto);
  if (niterSlider) {
    if (niterSlider.min !== String(NITER_MIN)) {
      niterSlider.min = '-1';
    }
    niterSlider.value = String(isAuto ? -1 : (niter | 0));
    updateNativeRangeFill(niterSlider);
    refreshSlider('niter');
  }
  if (niterInput) {
    if (niterInput.min !== String(NITER_MIN)) {
      niterInput.min = '-1';
    }
    if (isAuto) {
      niterInput.value = 'auto';
    } else {
      niterInput.value = String(niter | 0);
    }
  }
}

function setNiter(value, { silent = false } = {}) {
  if (value === null || value === undefined) {
    niterAuto = true;
    syncNiterControls();
    if (!silent) {
      scheduleMaskRebuild({ interactive: true });
      scheduleStateSave();
    }
    return;
  }
  const raw = typeof value === 'string' ? value.trim().toLowerCase() : value;
  if (raw === 'auto' || raw === 'none') {
    niterAuto = true;
    syncNiterControls();
    if (!silent) {
      scheduleMaskRebuild({ interactive: true });
      scheduleStateSave();
    }
    return;
  }
  const numeric = typeof value === 'number' ? value : parseInt(value, 10);
  if (Number.isNaN(numeric)) {
    syncNiterControls();
    return;
  }
  if (numeric <= NITER_MIN) {
    niterAuto = true;
  } else {
    niterAuto = false;
    niter = clamp(numeric, 0, NITER_MAX);
  }
  syncNiterControls();
  if (!silent) {
    scheduleMaskRebuild({ interactive: true });
    scheduleStateSave();
  }
}

function syncFlowThresholdControls() {
  if (flowThresholdSlider) {
    flowThresholdSlider.value = flowThreshold.toFixed(1);
    updateNativeRangeFill(flowThresholdSlider);
    refreshSlider('flowThreshold');
  }
  if (flowThresholdInput && document.activeElement !== flowThresholdInput) {
    flowThresholdInput.value = flowThreshold <= 0 ? 'off' : flowThreshold.toFixed(1);
  }
  updateFlowThresholdLabel();
}

function setFlowThreshold(value, { silent = false } = {}) {
  const numeric = typeof value === 'number' ? value : parseFloat(value);
  if (Number.isNaN(numeric)) {
    syncFlowThresholdControls();
    return;
  }
  const clamped = clamp(numeric, FLOW_THRESHOLD_MIN, FLOW_THRESHOLD_MAX);
  if (flowThreshold === clamped && !silent) {
    syncFlowThresholdControls();
    return;
  }
  flowThreshold = clamped;
  syncFlowThresholdControls();
  if (!silent) {
    scheduleMaskRebuild({ interactive: true });
    scheduleStateSave();
  }
}

function setClusterEnabled(value, { silent = false } = {}) {
  const next = Boolean(value);
  if (clusterEnabled === next && !silent) {
    return;
  }
  clusterEnabled = next;
  if (clusterToggle) {
    clusterToggle.checked = clusterEnabled;
  }
  if (!silent) {
    scheduleMaskRebuild();
    scheduleStateSave();
  }
}

function setAffinitySegEnabled(value, { silent = false } = {}) {
  const next = Boolean(value);
  if (affinitySegEnabled === next && !silent) {
    return;
  }
  affinitySegEnabled = next;
  if (affinityToggle) {
    affinityToggle.checked = affinitySegEnabled;
  }
  if (vectorOverlayToggle) {
    vectorOverlayToggle.disabled = !affinitySegEnabled || !vectorOverlayData;
    vectorOverlayToggle.checked = showVectorOverlay;
  }
  if (vectorOverlayRow) {
    vectorOverlayRow.style.display = affinitySegEnabled ? '' : 'none';
  }
  updateVectorOverlayVisibility();
  if (!silent) {
    scheduleMaskRebuild();
    scheduleStateSave();
  }
}


function setImageVisible(value, { silent = false } = {}) {
  const next = Boolean(value);
  if (imageVisible === next) {
    if (!silent) {
      draw();
    }
    return;
  }
  imageVisible = next;
  if (imageHideToggle) {
    imageHideToggle.checked = !imageVisible;
  }
  // the image hides everywhere: the 2D WebGL path (u_imageVisible), the HDR
  // image layer and the 3D view; the pane stays as it is (its icon collapses it)
  if (window.OcdHdr && OcdHdr.setVisible) OcdHdr.setVisible(imageVisible);
  if (typeof window.__viewerOnImageVisible === 'function') {
    try { window.__viewerOnImageVisible(imageVisible); } catch (e) {}
  }
  if (!silent) {
    draw();
    scheduleStateSave();
  }
}

function pushHistory(indices, before, after) {
  // Volume mode: the server records the edit (via __onViewerStroke → paint_sphere),
  // so DON'T also build a parallel local stack — that's the drift that let undone
  // edits resurface. 2D mode: client owns the mask, keep local history.
  const vol = (typeof window.__viewerVolumeActive === 'function') && window.__viewerVolumeActive();
  if (!vol && typeof ViewerHistory.push === 'function') {
    ViewerHistory.push(indices, before, after);
  }
  if (!vol) refreshSequentialLabels();
  window.__viewerMaskEdited = true;   // volume-mode persists edited slices back
  if (typeof window.__onViewerStroke === 'function') {
    try { window.__onViewerStroke(indices, after); } catch (e) {}   // 3D brush hook
  }
  updateHistoryButtons();
}

function applyHistoryEntry(entry, useAfter) {
  const values = useAfter ? entry.after : entry.before;
  const idxs = entry.indices;
  let sawPositive = maskHasNonZero;
  if (!idxs) {
    sawPositive = false;
    for (let i = 0; i < maskValues.length; i += 1) {
      const next = values[i] | 0;
      maskValues[i] = next;
      if (!sawPositive && next > 0) {
        sawPositive = true;
      }
    }
    maskHasNonZero = sawPositive;
    if (paintingApi && typeof paintingApi.rebuildComponents === 'function') {
      paintingApi.rebuildComponents();
    }
    return;
  }
  for (let i = 0; i < idxs.length; i += 1) {
    const idx = idxs[i];
    const next = values[i];
    maskValues[idx] = next;
    if (!sawPositive && (next | 0) > 0) {
      sawPositive = true;
    }
  }
  if (sawPositive) {
    maskHasNonZero = true;
  } else if (!useAfter && idxs.length === maskValues.length) {
    let sequential = true;
    for (let i = 0; i < idxs.length; i += 1) {
      if ((idxs[i] | 0) !== i) {
        sequential = false;
        break;
      }
    }
    if (sequential) {
      maskHasNonZero = false;
    }
  }
  if (paintingApi && typeof paintingApi.rebuildComponents === 'function') {
    paintingApi.rebuildComponents();
  }
}

function undo() {
  // Volume mode: undo is a server operation; the display refreshes from the server.
  if ((typeof window.__viewerVolumeActive === 'function') && window.__viewerVolumeActive()) {
    if (typeof window.__viewerVolumeUndo === 'function') window.__viewerVolumeUndo();
    return;
  }
  const entry = (typeof ViewerHistory.undo === 'function') ? ViewerHistory.undo() : null;
  if (!entry) {
    return;
  }
  applyHistoryEntry(entry, false);
  refreshSequentialLabels();
  // For large operations (>35% of image), do a full affinity rebuild like fill does
  // Otherwise, use incremental update
  const totalPixels = maskValues ? maskValues.length : 0;
  const indicesCount = entry.indices ? entry.indices.length : totalPixels;
  const isLargeOperation = totalPixels > 0 && indicesCount >= totalPixels * 0.35;
  try {
    if (isLargeOperation || !entry.indices) {
      rebuildLocalAffinityGraph();
    } else {
      updateAffinityGraphForIndices(entry.indices);
    }
  } catch (_) {}
  clearColorCaches();
  if (isWebglPipelineActive()) {
    markMaskIndicesDirty(entry.indices);
    markOutlineIndicesDirty(entry.indices);
  } else {
    redrawMaskCanvas();
  }
  draw();
  scheduleStateSave();
  updateHistoryButtons();
}

function redo() {
  // Volume mode: redo is a server operation; the display refreshes from the server.
  if ((typeof window.__viewerVolumeActive === 'function') && window.__viewerVolumeActive()) {
    if (typeof window.__viewerVolumeRedo === 'function') window.__viewerVolumeRedo();
    return;
  }
  const entry = (typeof ViewerHistory.redo === 'function') ? ViewerHistory.redo() : null;
  if (!entry) {
    return;
  }
  applyHistoryEntry(entry, true);
  refreshSequentialLabels();
  // For large operations (>35% of image), do a full affinity rebuild like fill does
  // Otherwise, use incremental update
  const totalPixels = maskValues ? maskValues.length : 0;
  const indicesCount = entry.indices ? entry.indices.length : totalPixels;
  const isLargeOperation = totalPixels > 0 && indicesCount >= totalPixels * 0.35;
  try {
    if (isLargeOperation || !entry.indices) {
      rebuildLocalAffinityGraph();
    } else {
      updateAffinityGraphForIndices(entry.indices);
    }
  } catch (_) {}
  clearColorCaches();
  if (isWebglPipelineActive()) {
    markMaskIndicesDirty(entry.indices);
    markOutlineIndicesDirty(entry.indices);
  } else {
    redrawMaskCanvas();
  }
  draw();
  scheduleStateSave();
  updateHistoryButtons();
}


function hasAnyMaskPixels() {
  if (maskHasNonZero) {
    return true;
  }
  for (let i = 0; i < maskValues.length; i += 1) {
    if ((maskValues[i] | 0) !== 0) {
      return true;
    }
  }
  return false;
}

const CLEAR_MASK_CONFIRM_MESSAGE = 'Clear all masks? This removes every mask label. You can undo (Cmd/Ctrl+Z) to restore.';

function performClearMasks({ recordHistory = true } = {}) {
  if (!maskValues || maskValues.length === 0) {
    return false;
  }
  stopInteraction(null);
  if (typeof paintingApi.cancelStroke === 'function') {
    paintingApi.cancelStroke();
  }
  const hadPixels = hasAnyMaskPixels();
  const shouldRecord = Boolean(recordHistory && hadPixels);
  if (shouldRecord) {
    const before = maskValues.slice();
    const after = new Uint32Array(before.length);
    pushHistory(null, before, after);
  }
  maskValues.fill(0);
  if (paintingApi && typeof paintingApi.rebuildComponents === 'function') {
    paintingApi.rebuildComponents();
  }
  maskHasNonZero = false;
  outlineState.fill(0);
  nColorValues = null;
  nColorInstanceMask = null;  // Clear instance mask to prevent ghost affinity graph
  nColorLabelToGroup.clear();
  clearColorCaches();
  clearAffinityGraphData();
  applyPointsPayload(null);
  if (window.__VIEWER_FORCE_GRID_MASK__ && window.ViewerPainting
    && typeof window.ViewerPainting.__debugApplyGridIfNeeded === 'function') {
    try {
      window.ViewerPainting.__debugApplyGridIfNeeded(true);
    } catch (err) {
      console.warn('debug grid reapply after clear masks failed', err);
    }
  }
  if (webglOverlay && webglOverlay.enabled) {
    webglOverlay.needsGeometryRebuild = true;
  }
  markAffinityGeometryDirty();
  if (isWebglPipelineActive()) {
    markMaskTextureFullDirty();
    markOutlineTextureFullDirty();
  } else {
    redrawMaskCanvas();
  }
  draw();
  drawBrushPreview(getHoverPoint());
  updateMaskLabel();
  updateColorModeLabel();
  log('Masks cleared');
  scheduleStateSave();
  updatePointsOverlayBuffers();
  return true;
}

async function promptClearMasks({ skipConfirm = false } = {}) {
  if (!skipConfirm && !hasAnyMaskPixels() && !nColorActive) {
    return false;
  }
  if (!skipConfirm) {
    const confirmed = await showConfirmDialog(CLEAR_MASK_CONFIRM_MESSAGE, { confirmText: 'Clear', cancelText: 'Cancel' });
    if (!confirmed) {
      return false;
    }
  }
  return performClearMasks({ recordHistory: true });
}


function updateKernelToggle() {
  if (!brushKernelToggle) {
    return;
  }
  brushKernelToggle.checked = brushKernelMode === BRUSH_KERNEL_MODES.SNAPPED;
}

function updateSegModeControls() {
  if (!segModeButtons || !segModeButtons.length) {
    return;
  }
  segModeButtons.forEach((btn) => {
    const mode = btn.getAttribute('data-seg-mode');
    const isActive = mode === segMode;
    if (isActive) {
      btn.setAttribute('data-active', 'true');
      btn.setAttribute('aria-pressed', 'true');
    } else {
      btn.removeAttribute('data-active');
      btn.setAttribute('aria-pressed', 'false');
    }
  });
}

function setSegMode(nextMode, { silent = false } = {}) {
  const normalized = nextMode === 'cluster' || nextMode === 'none' ? nextMode : 'affinity';
  if (segMode === normalized) {
    updateSegModeControls();
    return;
  }
  segMode = normalized;
  if (segMode === 'cluster') {
    setClusterEnabled(true, { silent: true });
    setAffinitySegEnabled(false, { silent: true });
  } else if (segMode === 'affinity') {
    setClusterEnabled(false, { silent: true });
    setAffinitySegEnabled(true, { silent: true });
  } else {
    setClusterEnabled(false, { silent: true });
    setAffinitySegEnabled(false, { silent: true });
  }
  updateSegModeControls();
  if (segMode !== 'affinity') {
    affinityGraphSource = 'local';
    affinityGraphNeedsLocalRebuild = true;
    rebuildLocalAffinityGraph();
  }
  if (!silent) {
    scheduleMaskRebuild();
    scheduleStateSave();
  }
}

function updateMaskStyleControls() {
  if (!maskStyleButtons || !maskStyleButtons.length) {
    return;
  }
  ViewerLabelPane.showStyle(maskStyleButtons, maskDisplayMode);
}

function setMaskDisplayMode(nextMode, { silent = false } = {}) {
  const normalized = normalizeMaskDisplayMode(nextMode);
  if (maskDisplayMode === normalized) {
    updateMaskStyleControls();
    // Re-sync the 3D volume even on a no-op click: the mode may already be this
    // value while the volume's label visibility is out of step (e.g. created
    // after the mode was set), so a click on "No Mask" must still take effect.
    if (typeof window.__viewerVolumeOnMaskStyle === 'function') {
      try { window.__viewerVolumeOnMaskStyle(maskDisplayMode); } catch (e) {}
    }
    return;
  }
  maskDisplayMode = normalized;
  if (maskDisplayMode === MASK_DISPLAY_MODES.HIDDEN) {
    maskVisible = false;
    outlinesVisible = false;
    setPanelCollapsed(labelStylePanel, true);
  } else {
    maskVisible = true;
    outlinesVisible = maskDisplayMode === MASK_DISPLAY_MODES.OUTLINED || maskDisplayMode === MASK_DISPLAY_MODES.OUTLINE;
    setPanelCollapsed(labelStylePanel, false);
  }
  updateOverlayVisibility();          // the affinity graph shows/hides with the labels
  if (outlinesVisible) {
    if (affinityGraphInfo && affinityGraphInfo.values) {
      rebuildOutlineFromAffinity();
    } else {
      scheduleAffinityRebuildIfStale('mask-style');
    }
  }
  updateMaskStyleControls();
  if (typeof window.__viewerVolumeOnMaskStyle === 'function') {
    try { window.__viewerVolumeOnMaskStyle(maskDisplayMode); } catch (e) {}   // toggle 3D labels
  }
  if (isWebglPipelineActive()) {
    markMaskTextureFullDirty();
    markOutlineTextureFullDirty();
  } else {
    redrawMaskCanvas();
  }
  draw();
  if (!silent) {
    scheduleStateSave();
  }
}
window.__viewerDebugOutline = function () {
  let n = 0; for (let i = 0; i < outlineState.length; i += 1) if (outlineState[i]) n += 1;
  return { outlinePixels: n, steps: affinitySteps.length, webgl: isWebglPipelineActive(),
           outlinesVisible: !!outlinesVisible, mode: maskDisplayMode };
};
window.__viewerMaskDisplayMode = function () { return maskDisplayMode; };
window.__viewerSetMaskDisplayMode = function (m) { setMaskDisplayMode(m); };

function setBrushKernelMode(nextMode) {
  const normalized = nextMode === BRUSH_KERNEL_MODES.SNAPPED
    ? BRUSH_KERNEL_MODES.SNAPPED
    : BRUSH_KERNEL_MODES.SMOOTH;
  if (brushKernelMode === normalized) {
    return;
  }
  brushKernelMode = normalized;
  if (brushKernelModeSelect) {
    brushKernelModeSelect.value = brushKernelMode;
    refreshDropdown('brushKernelMode');
  }
  updateKernelToggle();
  log('brush kernel mode set to ' + brushKernelMode);
  drawBrushPreview(getHoverPoint());
}

function floodFill(point) {
  if (labelsHiddenBlock()) return;
  // Volume mode: fill is a whole-3D-cell op on the server (merge / delete).
  if (window.__viewerVolumeFill && window.__viewerVolumeFill(point.x, point.y)) return;
  if (typeof paintingApi.floodFill === 'function') {
    paintingApi.floodFill(point);
  }
}

function pickColor(point) {
  // Volume mode: pick a whole cell's identity + colour from the server.
  if (window.__viewerVolumePick && window.__viewerVolumePick(point.x, point.y)) return;
  if (typeof paintingApi.pickColor === 'function') {
    paintingApi.pickColor(point);
  }
}

function labelAtPoint(point) {
  if (typeof paintingApi.labelAtPoint === 'function') {
    return paintingApi.labelAtPoint(point);
  }
  return 0;
}

function redrawMaskCanvas() {
  if (isWebglPipelineActive()) {
    markMaskTextureFullDirty();
    markOutlineTextureFullDirty();
    return;
  }
  const data = maskData.data;
  for (let i = 0; i < maskValues.length; i += 1) {
    const label = maskValues[i];
    const p = i * 4;
    if (label <= 0) {
      data[p] = 0;
      data[p + 1] = 0;
      data[p + 2] = 0;
      data[p + 3] = 0;
      continue;
    }
    const rgb = getDisplayColor(i);
    if (!rgb) {
      data[p] = 0;
      data[p + 1] = 0;
      data[p + 2] = 0;
      data[p + 3] = 0;
      continue;
    }
    const maxAlpha = Math.round(Math.max(0, Math.min(1, maskOpacity)) * 255);
    let alpha = maxAlpha;
    if (maskDisplayMode === MASK_DISPLAY_MODES.OUTLINE) {
      alpha = outlineState[i] ? maxAlpha : 0;
    } else if (maskDisplayMode === MASK_DISPLAY_MODES.OUTLINED) {
      alpha = outlineState[i] ? maxAlpha : Math.max(0, Math.min(255, (maxAlpha >> 1)));
    }
    data[p] = rgb[0];
    data[p + 1] = rgb[1];
    data[p + 2] = rgb[2];
    data[p + 3] = alpha;
  }
  maskCtx.putImageData(maskData, 0, 0);
}


function serializeHistoryState() {
  if (typeof ViewerHistory.serialize === 'function') {
    try {
      return ViewerHistory.serialize(encodeHistoryField);
    } catch (err) {
      console.warn('serializeHistoryState failed', err);
    }
  }
  return { undo: [], redo: [] };
}

function restoreHistoryState(serialized, expectedLength) {
  if (typeof ViewerHistory.restore === 'function') {
    try {
      ViewerHistory.restore(serialized || {}, decodeHistoryField, expectedLength);
      updateHistoryButtons();
      return;
    } catch (err) {
      console.warn('restoreHistoryState failed', err);
    }
  }
  if (typeof ViewerHistory.clear === 'function') {
    ViewerHistory.clear();
  }
  updateHistoryButtons();
}

function collectViewerState() {
  // The server keeps a volume's labels and edit history, and every slice's labels
  // are fetched from it. Saving the slice on screen here as well cost tens of MB of
  // base64 per save for a large frame, and could exceed the request size limit.
  const volume = Boolean(CONFIG.isVolume);
  const historyState = volume ? { undo: [], redo: [] } : serializeHistoryState();
  return {
    width: imgWidth,
    height: imgHeight,
    mask: volume ? null : base64FromUint32(maskValues),
    maskHasNonZero: !volume && Boolean(maskHasNonZero),
    outline: volume ? null : base64FromUint8Array(outlineState),
    undoStack: historyState.undo,
    redoStack: historyState.redo,
    currentLabel,
    maskOpacity,
    maskThreshold,
    flowThreshold,
    niter: niterAuto ? null : niter,
    affinityGraph: volume ? null : (savedAffinityGraphPayload && savedAffinityGraphPayload.encoded)
      ? savedAffinityGraphPayload
      : ((affinityGraphSource !== 'none' && affinityGraphInfo && affinityGraphInfo.values && affinityGraphInfo.values.length)
        ? {
          width: affinityGraphInfo.width,
          height: affinityGraphInfo.height,
          steps: affinitySteps.map((p) => [p[0] | 0, p[1] | 0]),
          encoded: base64FromUint8(affinityGraphInfo.values),
        }
        : null),
    segmentationModel,
    customSegmentationModelPath,
    viewState: {
      scale: viewState.scale,
      offsetX: viewState.offsetX,
      offsetY: viewState.offsetY,
      rotation: viewState.rotation,
      transposed: viewState.transposed,
    },
    tool,
    brushDiameter,
    maskVisible,
    maskDisplayMode,
    nColorActive,
    nColorValues: !volume && nColorActive && nColorValues ? base64FromUint32(nColorValues) : null,
    nColorInstanceMask: !volume && nColorInstanceMask ? base64FromUint32(nColorInstanceMask) : null,
    nColorPaletteColors: nColorPaletteColors && nColorPaletteColors.length ? nColorPaletteColors : null,
    nColorHueOffset,
    nColorColormap,
    labelColormap,
    imageColormap,
    labelShuffle,
    labelShuffleSeed,
    currentMaxLabel,
    clusterEnabled,
    affinitySegEnabled,
    showFlowOverlay,
    showDistanceOverlay,
    showPointsOverlay,
    pointsPayload: pointsOverlayData || null,
    showAffinityGraph: Boolean(showAffinityGraph),
    segMode,
    useGpu: useGpuToggle ? Boolean(useGpuToggle.checked) : undefined,
    gamma: currentGamma,
    imageInvert: imageInverted,
    timestamp: Date.now(),
  };
}

// The 2D image's *_masks sidecar (GET /api/sidecar_mask), applied as a
// segmentation: cell labels, or their N-color groups when N-color is on.
async function loadSidecarMask() {
  const imagePath = currentImagePath;
  try {
    const res = await fetch('/api/sidecar_mask/' + encodeURIComponent(sessionId));
    if (!res.ok) return false;
    const sidecar = await res.json();
    if (currentImagePath !== imagePath) return false;      // (another image was opened meanwhile)
    await showSegmentation(sidecar);
    if (typeof ViewerHistory.clear === 'function') ViewerHistory.clear();
    updateHistoryButtons();
    scheduleStateSave();
    return true;
  } catch (err) {
    console.warn('sidecar mask load failed', err);
    return false;
  }
}

function restoreViewerState(saved) {
  if (!saved || typeof saved !== 'object') {
    return;
  }
  ViewerState.setRestoringState(true);
  try {
    const expectedLength = maskValues.length;
    if (saved.mask) {
      const restoredMask = uint32FromBase64(saved.mask, expectedLength);
      maskValues.set(restoredMask.subarray(0, expectedLength));
      maskHasNonZero = Boolean(saved.maskHasNonZero);
      // Update max label for dynamic palette sizing
      updateMaxLabelFromMask();
    } else {
      maskValues.fill(0);
      maskHasNonZero = false;
    }
    if (window.ViewerPainting && typeof window.ViewerPainting.__debugApplyGridIfNeeded === 'function') {
      try {
        window.ViewerPainting.__debugApplyGridIfNeeded(false);
      } catch (err) {
        console.warn('debug grid reapply after restore failed', err);
      }
    }
    if (saved.outline) {
      const outlineBytes = decodeBase64ToUint8(saved.outline);
      if (outlineBytes.length === outlineState.length) {
        outlineState.set(outlineBytes);
      } else {
        outlineState.fill(0);
      }
    } else {
      outlineState.fill(0);
    }
    restoreHistoryState(
      { undo: saved.undoStack, redo: saved.redoStack },
      expectedLength,
    );
    if (typeof saved.currentLabel === 'number') {
      currentLabel = saved.currentLabel;
    }
    if (typeof saved.maskOpacity === 'number') {
      maskOpacity = saved.maskOpacity;
      syncMaskOpacityControls();
      updateMaskOpacityLabel();
    }
    if (typeof saved.maskThreshold === 'number') {
      maskThreshold = saved.maskThreshold;
      syncMaskThresholdControls();
    }
    if (typeof saved.flowThreshold === 'number') {
      flowThreshold = saved.flowThreshold;
      syncFlowThresholdControls();
    }
    if (typeof saved.gamma === 'number') {
      setGamma(saved.gamma, { emit: false });
    }
    if (saved.niter === null) {
      niterAuto = true;
      syncNiterControls();
    } else if (typeof saved.niter === 'number') {
      niterAuto = false;
      niter = clamp(saved.niter, 0, NITER_MAX);
      syncNiterControls();
    }
    if (typeof saved.segmentationModel === 'string') {
      segmentationModel = saved.segmentationModel;
    }
    if (typeof saved.customSegmentationModelPath === 'string') {
      customSegmentationModelPath = saved.customSegmentationModelPath;
    }
    if (saved.viewState) {
      const vs = saved.viewState;
      if (typeof vs.scale === 'number') viewState.scale = vs.scale;
      if (typeof vs.offsetX === 'number') viewState.offsetX = vs.offsetX;
      if (typeof vs.offsetY === 'number') viewState.offsetY = vs.offsetY;
      if (typeof vs.rotation === 'number') viewState.rotation = vs.rotation;
      viewState.transposed = vs.transposed === true;
      // Prevent auto-fit and recenter from overriding restored view
      userAdjustedScale = true;
      autoFitPending = false;
      viewStateRestored = true;
    }
    if (typeof saved.brushDiameter === 'number') {
      setBrushDiameter(saved.brushDiameter, false);
    }
    eraseActive = false;
    erasePreviousLabel = null;
    setTool('brush');
    if (typeof saved.maskVisible === 'boolean') {
      maskVisible = saved.maskVisible;
      if (maskVisibilityToggle) {
        maskVisibilityToggle.checked = maskVisible;
      }
      updateMaskVisibilityLabel();
    }
    if (CONFIG.isVolume) {
      maskDisplayMode = MASK_DISPLAY_MODES.OUTLINE;   // volumes: clean edges only
      outlinesVisible = true;
      maskVisible = true;
      setPanelCollapsed(labelStylePanel, false);
    } else if (typeof saved.maskDisplayMode === 'string') {
      maskDisplayMode = normalizeMaskDisplayMode(saved.maskDisplayMode);
      outlinesVisible = maskDisplayMode === MASK_DISPLAY_MODES.OUTLINED || maskDisplayMode === MASK_DISPLAY_MODES.OUTLINE;
      if (maskDisplayMode === MASK_DISPLAY_MODES.HIDDEN) {
        maskVisible = false;
        setPanelCollapsed(labelStylePanel, true);
      } else {
        maskVisible = true;
        setPanelCollapsed(labelStylePanel, false);
      }
    }
    if (typeof saved.clusterEnabled === 'boolean') {
      setClusterEnabled(saved.clusterEnabled, { silent: true });
    }
    if (typeof saved.affinitySegEnabled === 'boolean') {
      setAffinitySegEnabled(saved.affinitySegEnabled, { silent: true });
    }
    if (typeof saved.showFlowOverlay === 'boolean') {
      showFlowOverlay = saved.showFlowOverlay;
      if (flowOverlayToggle) flowOverlayToggle.checked = showFlowOverlay;
    }
    if (typeof saved.showDistanceOverlay === 'boolean') {
      showDistanceOverlay = saved.showDistanceOverlay;
      if (distanceOverlayToggle) distanceOverlayToggle.checked = showDistanceOverlay;
    }
    if (typeof saved.showPointsOverlay === 'boolean') {
      showPointsOverlay = saved.showPointsOverlay;
      if (pointsOverlayToggle) pointsOverlayToggle.checked = showPointsOverlay;
    }
    if (saved.affinityGraph && saved.affinityGraph.encoded) {
      savedAffinityGraphPayload = saved.affinityGraph;
    }
    if (typeof saved.showVectorOverlay === 'boolean') {
      vectorOverlayPreferred = saved.showVectorOverlay;
      showVectorOverlay = affinitySegEnabled ? vectorOverlayPreferred : false;
      if (vectorOverlayToggle) vectorOverlayToggle.checked = vectorOverlayPreferred;
    }
    if (!affinitySegEnabled) {
      showVectorOverlay = false;
      if (vectorOverlayToggle) vectorOverlayToggle.checked = vectorOverlayPreferred;
    }
    if (saved.pointsPayload) {
      applyPointsPayload(saved.pointsPayload);
    }
    if (typeof saved.showAffinityGraph === 'boolean') {
      showAffinityGraph = saved.showAffinityGraph;
      if (affinityGraphToggle) {
        affinityGraphToggle.checked = showAffinityGraph;
      }
      if (!showAffinityGraph && !showPointsOverlay) {
        clearWebglOverlaySurface();
      } else {
        updateOverlayVisibility();
      }
    }
    if (saved.nColorActive) {
      nColorActive = true;
      nColorValues = null;
    } else if (typeof saved.nColorActive === 'boolean') {
      nColorActive = false;
      nColorValues = null;
    } else {
      nColorActive = true;
      nColorValues = null;
    }
    if (saved.nColorInstanceMask) {
      const restored = uint32FromBase64(saved.nColorInstanceMask, expectedLength);
      if (restored.length === expectedLength) {
        nColorInstanceMask = new Uint32Array(restored);
      }
    }
    if (Number.isFinite(saved.nColorHueOffset)) {
      nColorHueOffset = saved.nColorHueOffset;
    }
    if (typeof saved.nColorColormap === 'string') {
      nColorColormap = saved.nColorColormap;
    }
    if (Array.isArray(saved.nColorPaletteColors)) {
      setNColorPaletteColors(saved.nColorPaletteColors, { render: false, schedule: false });
    }
    if (typeof saved.labelColormap === 'string') {
      labelColormap = saved.labelColormap;
    }
    if (typeof saved.imageColormap === 'string') {
      const validCmaps = IMAGE_COLORMAPS.map(c => c.value);
      if (validCmaps.includes(saved.imageColormap)) {
        imageColormap = saved.imageColormap;
        imageCmapLutDirty = true;
      }
    }
    if (typeof saved.labelShuffle === 'boolean') {
      labelShuffle = saved.labelShuffle;
    }
    if (Number.isFinite(saved.labelShuffleSeed)) {
      labelShuffleSeed = saved.labelShuffleSeed | 0;
    }
    if (Number.isFinite(saved.currentMaxLabel) && saved.currentMaxLabel > 0) {
      currentMaxLabel = saved.currentMaxLabel | 0;
    }
    if (segmentationModelSelect) {
      if (segmentationModel && segmentationModel.startsWith('file:')) {
        const label = segmentationModel.replace(/^file:/, '') || 'Custom Model';
        let option = null;
        for (const opt of segmentationModelSelect.options) {
          if (opt.value === segmentationModel) {
            option = opt;
            break;
          }
        }
        if (!option) {
          option = document.createElement('option');
          option.value = segmentationModel;
          option.textContent = label;
          segmentationModelSelect.insertBefore(option, segmentationModelSelect.lastElementChild);
        }
      }
      segmentationModelSelect.value = segmentationModel || DEFAULT_SEGMENTATION_MODEL;
      refreshDropdown('segmentationModel');
    }
    if (!Number.isFinite(currentLabel) || currentLabel <= 0) {
      currentLabel = 1;
    }
    updateColorModeLabel();
    updateMaskLabel();
    updateMaskVisibilityLabel();
    if (typeof saved.segMode === "string") {
      segMode = saved.segMode;
    }
    setSegMode(segMode, { silent: true });
    maybeApplySavedAffinityGraph();
    updateMaskStyleControls();
    updateToolInfo();
    updateBrushControls();
    if (flowOverlayToggle) flowOverlayToggle.checked = showFlowOverlay;
    if (distanceOverlayToggle) distanceOverlayToggle.checked = showDistanceOverlay;
    if (pointsOverlayToggle) pointsOverlayToggle.checked = showPointsOverlay;
    if (autoNColorToggle) autoNColorToggle.checked = nColorActive;
    if (labelColormapSelect) {
      labelColormapSelect.value = labelColormap || 'sinebow';
      refreshDropdown('labelColormap');
    }
    if (imageCmapSelect) {
      imageCmapSelect.value = imageColormap || 'gray';
      refreshDropdown('imageCmapSelect');
    }
    updateImageCmapPanelUI();
    updateImageCmapTexture();
    syncHdrImageLayer();   // (the restored colormap on the image layer too)
    if (labelShuffleToggle) labelShuffleToggle.checked = labelShuffle;
    if (labelShuffleSeedInput) labelShuffleSeedInput.value = String(labelShuffleSeed);
    if (ncolorHueOffsetSlider) {
      ncolorHueOffsetSlider.value = Math.round(nColorHueOffset * 100);
      // The cmapHueOffset slider uses a custom CSS fill track driven by
      // refreshSlider — setting .value alone moves the native thumb but
      // leaves the filled portion at its old width (default: leftmost).
      refreshSlider('cmapHueOffset');
    }
    updateLabelShuffleControls();
    // Invalidate shuffle permutation cache since seed may have changed
    shufflePermutation = null;
    // Force palette rebuild to match restored shuffle settings
    markPaletteDirty();
    clearColorCaches();
    renderNColorSwatches();
    updateNColorPanel();
    updateInstanceColormapPreview();
    if (isWebglPipelineActive()) {
      markMaskTextureFullDirty();
      markOutlineTextureFullDirty();
    } else {
      redrawMaskCanvas();
    }
    updateToolButtons();
    markAffinityGeometryDirty();
  } finally {
    ViewerState.setRestoringState(false);
  }
  // Apply saved affinity graph if not already applied (e.g., when not in affinity seg mode)
  if (savedAffinityGraphPayload && savedAffinityGraphPayload.encoded && affinityGraphSource === 'none') {
    applyAffinityGraphPayload(savedAffinityGraphPayload);
    affinityGraphSource = 'remote';
  }
  if (affinityGraphSource === 'remote' && affinityGraphInfo && affinityGraphInfo.values) {
    buildAffinityGraphSegments();
    rebuildOutlineFromAffinity();
  } else {
    rebuildLocalAffinityGraph();
  }
  logDebugGridStatus('after-restore');
  if (webglOverlay && webglOverlay.enabled) {
    webglOverlay.needsGeometryRebuild = true;
  }
  if (!showAffinityGraph) {
    clearWebglOverlaySurface();
  }
  needsMaskRedraw = true;
  applyMaskRedrawImmediate();
  draw();
  scheduleAffinityRebuildIfStale('restore');
  ViewerState.resetSaveState();
  stateDebugLog('restore reset sequences');
  updateImageInfo();
}

function refreshOppositeStepMapping() {
  let minLen = Infinity;
  affinityOppositeSteps = affinitySteps.map((step) => {
    const dy = Number(step && step.length > 0 ? step[0] : 0) || 0;
    const dx = Number(step && step.length > 1 ? step[1] : 0) || 0;
    const length = Math.hypot(dy, dx);
    if (length > 0 && Number.isFinite(length) && length < minLen) {
      minLen = length;
    }
    const targetY = -dy;
    const targetX = -dx;
    for (let i = 0; i < affinitySteps.length; i += 1) {
      const candidate = affinitySteps[i];
      if ((candidate[0] | 0) === (targetY | 0) && (candidate[1] | 0) === (targetX | 0)) {
        return i;
      }
    }
    return -1;
  });
  if (!(minLen > 0 && Number.isFinite(minLen))) {
    minLen = 1.0;
  }
  minAffinityStepLength = minLen;
}

function ensureWebglOverlayReady() {
  if (!USE_WEBGL_OVERLAY) {
    return false;
  }
  if (webglOverlay && webglOverlay.enabled) {
    return true;
  }
  if (webglOverlay && webglOverlay.failed) {
    return false;
  }
  return initializeWebglOverlay();
}

function initializeSharedOverlay(gl) {
  if (!gl) {
    webglOverlay = { enabled: false, failed: true };
    return false;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const lineVertexSource = `#version 300 es
layout (location = 0) in vec2 a_position;
layout (location = 1) in vec4 a_color;

uniform mat3 u_matrix;
out vec4 v_color;

void main() {
  vec3 pos = u_matrix * vec3(a_position, 1.0);
  gl_Position = vec4(pos.xy, 0.0, 1.0);
  v_color = a_color;
}
`;
  const lineFragmentSource = `#version 300 es
precision mediump float;
in vec4 v_color;
out vec4 outColor;

void main() {
  outColor = v_color;
}
`;
  const pointVertexSource = `#version 300 es
layout (location = 0) in vec2 a_position;
layout (location = 1) in vec4 a_color;

uniform mat3 u_matrix;
out vec4 v_color;

void main() {
  vec3 pos = u_matrix * vec3(a_position, 1.0);
  gl_Position = vec4(pos.xy, 0.0, 1.0);
  gl_PointSize = 10.0;
  v_color = a_color;
}
`;
  const pointFragmentSource = `#version 300 es
precision mediump float;
in vec4 v_color;
uniform float u_alpha;
out vec4 outColor;

void main() {
  vec2 coord = gl_PointCoord - vec2(0.5);
  if (dot(coord, coord) > 0.25) {
    discard;
  }
  outColor = vec4(v_color.rgb, v_color.a * u_alpha);
}
`;
  const lineProgram = createWebglProgram(gl, lineVertexSource, lineFragmentSource);
  if (!lineProgram) {
    webglOverlay = { enabled: false, failed: true };
    return false;
  }
  const pointProgram = createWebglProgram(gl, pointVertexSource, pointFragmentSource);
  const positionBuffer = gl.createBuffer();
  const colorBuffer = gl.createBuffer();
  const pointsPositionBuffer = gl.createBuffer();
  const pointsColorBuffer = gl.createBuffer();
  gl.clearColor(0, 0, 0, 0);
  gl.lineWidth(1);
  const lineAttribs = {
    position: gl.getAttribLocation(lineProgram, 'a_position'),
    color: gl.getAttribLocation(lineProgram, 'a_color'),
  };
  const lineUniforms = {
    matrix: gl.getUniformLocation(lineProgram, 'u_matrix'),
  };
  const pointAttribs = pointProgram ? {
    position: gl.getAttribLocation(pointProgram, 'a_position'),
    color: gl.getAttribLocation(pointProgram, 'a_color'),
  } : null;
  const pointUniforms = pointProgram ? {
    matrix: gl.getUniformLocation(pointProgram, 'u_matrix'),
    alpha: gl.getUniformLocation(pointProgram, 'u_alpha'),
  } : null;
  webglOverlay = {
    enabled: true,
    failed: false,
    shared: true,
    canvas: null,
    gl,
    lineProgram,
    pointProgram,
    lineAttribs,
    lineUniforms,
    pointAttribs,
    pointUniforms,
    positionBuffer,
    colorBuffer,
    pointsPositionBuffer,
    pointsColorBuffer,
    positionsArray: null,
    colorsArray: null,
    pointsPositions: null,
    pointsColors: null,
    pointsCount: 0,
    edgeCount: 0,
    vertexCount: 0,
    width: 0,
    height: 0,
    displayAlpha: 1,
    targetWidth: 0,
    targetHeight: 0,
    targetsReady: true,
    matrixCache: new Float32Array(9),
    needsGeometryRebuild: true,
    capacityEdges: 0,
    nextSlot: 0,
    maxUsedSlotIndex: -1,
    freeSlots: [],
    dirtyPosSlots: new Set(),
    dirtyColSlots: new Set(),
    useMsaa: false,
    useFxaa: false,
    useTaa: false,
    resolve: { framebuffer: null, texture: null, levels: 1 },
    postProcess: { framebuffer: null, texture: null },
    taa: { framebuffer: null, texture: null, historyTexture: null, hasHistory: false },
    msaa: { framebuffer: null, renderbuffer: null, samples: 0 },
    quad: null,
    fxaaProgram: null,
    fxaaUniforms: null,
    taaProgram: null,
    taaUniforms: null,
  };
  return true;
}


function initializePointsOverlay() {
  if (pointsOverlay && pointsOverlay.enabled) {
    return true;
  }
  if (!viewer || typeof WebGL2RenderingContext === 'undefined') {
    pointsOverlay = { enabled: false, failed: true };
    return false;
  }
  const canvasEl = document.createElement('canvas');
  canvasEl.id = 'pointsWebgl';
  canvasEl.style.position = 'absolute';
  canvasEl.style.inset = '0';
  canvasEl.style.pointerEvents = 'none';
  canvasEl.style.zIndex = '2';
  canvasEl.style.display = 'none';
  canvasEl.style.opacity = '0';
  viewer.appendChild(canvasEl);
  const gl = canvasEl.getContext('webgl2', OVERLAY_CONTEXT_ATTRIBUTES);
  if (!gl) {
    viewer.removeChild(canvasEl);
    pointsOverlay = { enabled: false, failed: true };
    return false;
  }
  if (!(gl instanceof WebGL2RenderingContext)) {
    viewer.removeChild(canvasEl);
    pointsOverlay = { enabled: false, failed: true };
    return false;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const pointVertexSource = `#version 300 es
layout (location = 0) in vec2 a_position;
layout (location = 1) in vec4 a_color;

uniform mat3 u_matrix;
out vec4 v_color;

void main() {
  vec3 pos = u_matrix * vec3(a_position, 1.0);
  gl_Position = vec4(pos.xy, 0.0, 1.0);
  gl_PointSize = 10.0;
  v_color = a_color;
}
`;
  const pointFragmentSource = `#version 300 es
precision mediump float;
in vec4 v_color;
uniform float u_alpha;
out vec4 outColor;

void main() {
  vec2 coord = gl_PointCoord - vec2(0.5);
  if (dot(coord, coord) > 0.25) {
    discard;
  }
  outColor = vec4(v_color.rgb, v_color.a * u_alpha);
}
`;
  const program = createWebglProgram(gl, pointVertexSource, pointFragmentSource);
  if (!program) {
    viewer.removeChild(canvasEl);
    pointsOverlay = { enabled: false, failed: true };
    return false;
  }
  const attribs = {
    position: gl.getAttribLocation(program, 'a_position'),
    color: gl.getAttribLocation(program, 'a_color'),
  };
  const uniforms = {
    matrix: gl.getUniformLocation(program, 'u_matrix'),
    alpha: gl.getUniformLocation(program, 'u_alpha'),
  };
  const positionBuffer = gl.createBuffer();
  const colorBuffer = gl.createBuffer();
  pointsOverlay = {
    enabled: true,
    failed: false,
    canvas: canvasEl,
    gl,
    program,
    attribs,
    uniforms,
    positionBuffer,
    colorBuffer,
    pointsCount: 0,
    width: 0,
    height: 0,
  };
  updatePointsOverlayBuffers();
  return true;
}


function initializeVectorOverlay() {
  if (vectorOverlay && vectorOverlay.enabled) {
    return true;
  }
  if (!viewer || typeof WebGL2RenderingContext === 'undefined') {
    vectorOverlay = { enabled: false, failed: true };
    return false;
  }
  const canvasEl = document.createElement('canvas');
  canvasEl.id = 'vectorsWebgl';
  canvasEl.style.position = 'absolute';
  canvasEl.style.inset = '0';
  canvasEl.style.pointerEvents = 'none';
  canvasEl.style.zIndex = '1.5';
  canvasEl.style.display = 'none';
  canvasEl.style.opacity = '0';
  viewer.appendChild(canvasEl);
  const gl = canvasEl.getContext('webgl2', OVERLAY_CONTEXT_ATTRIBUTES);
  if (!gl) {
    viewer.removeChild(canvasEl);
    vectorOverlay = { enabled: false, failed: true };
    return false;
  }
  if (!(gl instanceof WebGL2RenderingContext)) {
    viewer.removeChild(canvasEl);
    vectorOverlay = { enabled: false, failed: true };
    return false;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const vertexSource = `#version 300 es
layout (location = 0) in vec2 a_position;
layout (location = 1) in vec4 a_color;

uniform mat3 u_matrix;
out vec4 v_color;

void main() {
  vec3 pos = u_matrix * vec3(a_position, 1.0);
  gl_Position = vec4(pos.xy, 0.0, 1.0);
  v_color = a_color;
}
`;
  const fragmentSource = `#version 300 es
precision mediump float;

in vec4 v_color;
uniform float u_alpha;
out vec4 outColor;

void main() {
  outColor = vec4(v_color.rgb, v_color.a * u_alpha);
}
`;
  const program = createWebglProgram(gl, vertexSource, fragmentSource);
  if (!program) {
    viewer.removeChild(canvasEl);
    vectorOverlay = { enabled: false, failed: true };
    return false;
  }
  const attribs = {
    position: gl.getAttribLocation(program, 'a_position'),
    color: gl.getAttribLocation(program, 'a_color'),
  };
  const uniforms = {
    matrix: gl.getUniformLocation(program, 'u_matrix'),
    alpha: gl.getUniformLocation(program, 'u_alpha'),
  };
  const positionBuffer = gl.createBuffer();
  const colorBuffer = gl.createBuffer();
  vectorOverlay = {
    enabled: true,
    failed: false,
    canvas: canvasEl,
    gl,
    program,
    attribs,
    uniforms,
    positionBuffer,
    colorBuffer,
    vertexCount: 0,
    width: 0,
    height: 0,
  };
  updateVectorOverlayBuffers();
  return true;
}

function resizeVectorOverlay() {
  if (!vectorOverlay || !vectorOverlay.enabled || !vectorOverlay.canvas) {
    return;
  }
  const v = getViewportSize();
  const renderWidth = Math.max(1, v.width);
  const canvasEl = vectorOverlay.canvas;
  canvasEl.width = Math.max(1, Math.round(renderWidth * dpr));
  canvasEl.height = Math.max(1, Math.round(v.height * dpr));
  canvasEl.style.width = renderWidth + 'px';
  canvasEl.style.height = v.height + 'px';
}

function drawVectorOverlay(matrix) {
  if (!vectorOverlay || !vectorOverlay.enabled) {
    return;
  }
  const showVectors = showVectorOverlay && affinitySegEnabled && vectorOverlay.vertexCount > 0;
  if (!showVectors) {
    if (vectorOverlay.canvas) {
      vectorOverlay.canvas.style.display = 'none';
      vectorOverlay.canvas.style.opacity = '0';
    }
    return;
  }
  const gl = vectorOverlay.gl;
  const canvasEl = vectorOverlay.canvas;
  if (!gl || !canvasEl) {
    return;
  }
  canvasEl.style.display = 'block';
  canvasEl.style.opacity = '1';
  gl.viewport(0, 0, canvasEl.width, canvasEl.height);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.useProgram(vectorOverlay.program);
  gl.uniformMatrix3fv(vectorOverlay.uniforms.matrix, false, matrix);
  if (vectorOverlay.uniforms.alpha) {
    gl.uniform1f(vectorOverlay.uniforms.alpha, VECTOR_OVERLAY_ALPHA);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, vectorOverlay.positionBuffer);
  gl.enableVertexAttribArray(vectorOverlay.attribs.position);
  gl.vertexAttribPointer(vectorOverlay.attribs.position, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, vectorOverlay.colorBuffer);
  gl.enableVertexAttribArray(vectorOverlay.attribs.color);
  gl.vertexAttribPointer(vectorOverlay.attribs.color, 4, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.drawArrays(gl.LINES, 0, vectorOverlay.vertexCount);
  gl.disableVertexAttribArray(vectorOverlay.attribs.position);
  gl.disableVertexAttribArray(vectorOverlay.attribs.color);
}

function updateVectorOverlayBuffers() {
  if (!vectorOverlay || !vectorOverlay.enabled) {
    return;
  }
  const gl = vectorOverlay.gl;
  if (!gl || !vectorOverlay.positionBuffer || !vectorOverlay.colorBuffer) {
    return;
  }
  if (!vectorOverlay.positions || !vectorOverlay.colors || !vectorOverlay.vertexCount) {
    vectorOverlay.vertexCount = 0;
    gl.bindBuffer(gl.ARRAY_BUFFER, vectorOverlay.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, vectorOverlay.colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(), gl.STATIC_DRAW);
    return;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, vectorOverlay.positionBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, vectorOverlay.positions, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, vectorOverlay.colorBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, vectorOverlay.colors, gl.STATIC_DRAW);
}

function initializeWebglOverlay() {
  if (!viewer || typeof WebGL2RenderingContext === 'undefined') {
    webglOverlay = { enabled: false, failed: true };
    return false;
  }
  if (!viewer.style.position) {
    viewer.style.position = 'relative';
  }
  const canvasEl = document.createElement('canvas');
  canvasEl.id = 'affinityWebgl';
  canvasEl.style.position = 'absolute';
  canvasEl.style.inset = '0';
  canvasEl.style.pointerEvents = 'none';
  canvasEl.style.zIndex = '1';
  canvasEl.style.display = 'none';
  canvasEl.style.opacity = '0';
  viewer.appendChild(canvasEl);
  const gl = canvasEl.getContext('webgl2', OVERLAY_CONTEXT_ATTRIBUTES);
  if (!gl) {
    viewer.removeChild(canvasEl);
    webglOverlay = { enabled: false, failed: true };
    return false;
  }
  if (!(gl instanceof WebGL2RenderingContext)) {
    viewer.removeChild(canvasEl);
    webglOverlay = { enabled: false, failed: true };
    return false;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const success = initializeSharedOverlay(gl);
  initializePointsOverlay();
  initializeVectorOverlay();
  if (!success) {
    viewer.removeChild(canvasEl);
    return false;
  }
  webglOverlay.canvas = canvasEl;
  webglOverlay.shared = false;
  webglOverlay.targetsReady = false;
  webglOverlay.useMsaa = OVERLAY_MSAA_ENABLED;
  webglOverlay.useFxaa = OVERLAY_FXAA_ENABLED;
  webglOverlay.useTaa = OVERLAY_TAA_ENABLED;
  webglOverlay.requestedMsaaSamples = OVERLAY_MSAA_SAMPLES;
  webglOverlay.generateMips = OVERLAY_GENERATE_MIPS;
  webglOverlay.resolve = { framebuffer: null, texture: null, levels: 1 };
  webglOverlay.postProcess = { framebuffer: null, texture: null };
  webglOverlay.taa = { framebuffer: null, texture: null, historyTexture: null, hasHistory: false };
  webglOverlay.msaa = { framebuffer: null, renderbuffer: null, samples: 0 };
  webglOverlay.fxaaProgram = null;
  webglOverlay.quad = null;
  webglOverlay.fxaaUniforms = null;
  webglOverlay.taaProgram = null;
  webglOverlay.taaUniforms = null;
  webglOverlay.displayAlpha = 1;
  webglOverlay.freeSlots = [];
  setupOverlayPostProcessing(gl, webglOverlay);
  if (!webglOverlay.enabled) {
    viewer.removeChild(canvasEl);
    webglOverlay = { enabled: false, failed: true };
    return false;
  }
  resizeWebglOverlay();
  if (affinityGraphInfo && affinityGraphInfo.vertices) {
    affinityGraphInfo.vertices = null;
    affinityGeometryDirty = true;
  }
  return true;
}

function setupOverlayPostProcessing(gl, overlay) {
  overlay.quad = createFullscreenQuad(gl);
  if (!overlay.quad) {
    overlay.enabled = false;
    overlay.failed = true;
    return;
  }
  overlay.presentProgram = createPresentProgram(gl);
  if (!overlay.presentProgram) {
    overlay.enabled = false;
    overlay.failed = true;
    return;
  }
  if (overlay.useFxaa) {
    overlay.fxaaProgram = createFxaaProgram(gl);
    if (!overlay.fxaaProgram) {
      overlay.useFxaa = false;
    }
  }
  if (overlay.useTaa) {
    overlay.taaProgram = createTaaProgram(gl);
    if (!overlay.taaProgram) {
      overlay.useTaa = false;
    }
  }
}

function createFullscreenQuad(gl) {
  const vao = gl.createVertexArray();
  const buffer = gl.createBuffer();
  if (!vao || !buffer) {
    if (vao) gl.deleteVertexArray(vao);
    if (buffer) gl.deleteBuffer(buffer);
    return null;
  }
  const vertices = new Float32Array([
    -1, -1,
     1, -1,
    -1,  1,
     1,  1,
  ]);
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  return {
    vao,
    buffer,
    vertexCount: 4,
  };
}

function createOverlayColorTarget(gl, width, height, { generateMips = false } = {}) {
  const texture = gl.createTexture();
  const framebuffer = gl.createFramebuffer();
  if (!texture || !framebuffer) {
    if (texture) gl.deleteTexture(texture);
    if (framebuffer) gl.deleteFramebuffer(framebuffer);
    return null;
  }
  const levels = generateMips ? Math.floor(Math.log2(Math.max(width, height))) + 1 : 1;
  gl.bindTexture(gl.TEXTURE_2D, texture);
  if (levels > 1 && gl.texStorage2D) {
    gl.texStorage2D(gl.TEXTURE_2D, levels, gl.RGBA8, width, height);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  }
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (generateMips) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  } else {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  }
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteTexture(texture);
    gl.deleteFramebuffer(framebuffer);
    return null;
  }
  return {
    texture,
    framebuffer,
    levels,
  };
}

function createOverlayRenderbuffer(gl, width, height, samples) {
  const framebuffer = gl.createFramebuffer();
  const renderbuffer = gl.createRenderbuffer();
  if (!framebuffer || !renderbuffer) {
    if (framebuffer) gl.deleteFramebuffer(framebuffer);
    if (renderbuffer) gl.deleteRenderbuffer(renderbuffer);
    return null;
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.bindRenderbuffer(gl.RENDERBUFFER, renderbuffer);
  gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.RGBA8, width, height);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, renderbuffer);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindRenderbuffer(gl.RENDERBUFFER, null);
  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteFramebuffer(framebuffer);
    gl.deleteRenderbuffer(renderbuffer);
    return null;
  }
  return {
    framebuffer,
    renderbuffer,
    samples,
  };
}

function deleteOverlayTarget(gl, target) {
  if (!target) return;
  if (target.texture) {
    gl.deleteTexture(target.texture);
    target.texture = null;
  }
  if (target.framebuffer) {
    gl.deleteFramebuffer(target.framebuffer);
    target.framebuffer = null;
  }
}

function deleteOverlayRenderbuffer(gl, msaa) {
  if (!msaa) return;
  if (msaa.renderbuffer) {
    gl.deleteRenderbuffer(msaa.renderbuffer);
    msaa.renderbuffer = null;
  }
  if (msaa.framebuffer) {
    gl.deleteFramebuffer(msaa.framebuffer);
    msaa.framebuffer = null;
  }
  msaa.samples = 0;
}

function ensureOverlayTargets(width, height) {
  if (!webglOverlay || !webglOverlay.enabled) {
    return;
  }
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  if (webglOverlay.targetWidth === w && webglOverlay.targetHeight === h && webglOverlay.targetsReady) {
    return;
  }
  if (webglOverlay.shared) {
    webglOverlay.targetWidth = w;
    webglOverlay.targetHeight = h;
    webglOverlay.targetsReady = true;
    return;
  }
  const { gl } = webglOverlay;
  releaseOverlayTargets();
  // Resolve target is the baseline texture everyone samples from.
  const resolveTarget = createOverlayColorTarget(gl, w, h, { generateMips: webglOverlay.generateMips });
  if (!resolveTarget) {
    webglOverlay.enabled = false;
    webglOverlay.failed = true;
    return;
  }
  webglOverlay.resolve.framebuffer = resolveTarget.framebuffer;
  webglOverlay.resolve.texture = resolveTarget.texture;
  webglOverlay.resolve.levels = resolveTarget.levels;
  // Optional post-process target (FXAA / intermediate).
  if (webglOverlay.useFxaa || webglOverlay.useTaa) {
    const ppTarget = createOverlayColorTarget(gl, w, h, { generateMips: false });
    if (!ppTarget) {
      webglOverlay.useFxaa = false;
    } else {
      webglOverlay.postProcess.framebuffer = ppTarget.framebuffer;
      webglOverlay.postProcess.texture = ppTarget.texture;
    }
  }
  // TAA output + history textures.
  if (webglOverlay.useTaa) {
    const taaTarget = createOverlayColorTarget(gl, w, h, { generateMips: false });
    if (!taaTarget) {
      webglOverlay.useTaa = false;
      webglOverlay.taa.hasHistory = false;
    } else {
      webglOverlay.taa.framebuffer = taaTarget.framebuffer;
      webglOverlay.taa.texture = taaTarget.texture;
      const historyTexture = gl.createTexture();
      if (!historyTexture) {
        webglOverlay.useTaa = false;
        webglOverlay.taa.hasHistory = false;
      } else {
        gl.bindTexture(gl.TEXTURE_2D, historyTexture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindTexture(gl.TEXTURE_2D, null);
        if (webglOverlay.taa.historyTexture) {
          gl.deleteTexture(webglOverlay.taa.historyTexture);
        }
        webglOverlay.taa.historyTexture = historyTexture;
        webglOverlay.taa.hasHistory = false;
      }
    }
  }
  // MSAA target (optional)
  if (webglOverlay.useMsaa) {
    const maxSamples = gl.getParameter(gl.MAX_SAMPLES) | 0;
    const samples = Math.max(1, Math.min(webglOverlay.requestedMsaaSamples | 0, maxSamples));
    if (samples > 1) {
      const msaaTarget = createOverlayRenderbuffer(gl, w, h, samples);
      if (msaaTarget) {
        webglOverlay.msaa.framebuffer = msaaTarget.framebuffer;
        webglOverlay.msaa.renderbuffer = msaaTarget.renderbuffer;
        webglOverlay.msaa.samples = samples;
      } else {
        webglOverlay.msaa.framebuffer = null;
        webglOverlay.msaa.renderbuffer = null;
        webglOverlay.msaa.samples = 0;
      }
    } else {
      webglOverlay.msaa.framebuffer = null;
      webglOverlay.msaa.renderbuffer = null;
      webglOverlay.msaa.samples = 0;
    }
  }
  webglOverlay.targetWidth = w;
  webglOverlay.targetHeight = h;
  webglOverlay.targetsReady = true;
}

function releaseOverlayTargets() {
  if (!webglOverlay || !webglOverlay.gl) {
    return;
  }
  if (webglOverlay.shared) {
    webglOverlay.targetsReady = true;
    return;
  }
  const { gl } = webglOverlay;
  deleteOverlayTarget(gl, webglOverlay.resolve);
  deleteOverlayTarget(gl, webglOverlay.postProcess);
  if (webglOverlay.taa && webglOverlay.taa.texture) {
    gl.deleteTexture(webglOverlay.taa.texture);
    gl.deleteFramebuffer(webglOverlay.taa.framebuffer);
    webglOverlay.taa.texture = null;
    webglOverlay.taa.framebuffer = null;
  }
  if (webglOverlay.taa && webglOverlay.taa.historyTexture) {
    gl.deleteTexture(webglOverlay.taa.historyTexture);
    webglOverlay.taa.historyTexture = null;
    webglOverlay.taa.hasHistory = false;
  }
  if (webglOverlay.msaa) {
    deleteOverlayRenderbuffer(gl, webglOverlay.msaa);
  }
  webglOverlay.targetsReady = false;
  webglOverlay.targetWidth = 0;
  webglOverlay.targetHeight = 0;
}

function createFxaaProgram(gl) {
  const vertexSource = `#version 300 es
layout (location = 0) in vec2 a_position;
out vec2 v_uv;

void main() {
  v_uv = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;
  const fragmentSource = `#version 300 es
precision mediump float;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_input;
uniform vec2 u_texelSize;
uniform float u_subpixel;
uniform float u_edgeThreshold;
uniform float u_edgeThresholdMin;

const vec3 LUMA_WEIGHTS = vec3(0.299, 0.587, 0.114);

void main() {
  vec4 centerSample = texture(u_input, v_uv);
  float lumaM = dot(centerSample.rgb, LUMA_WEIGHTS);
  float lumaN = dot(texture(u_input, v_uv + vec2(0.0, -u_texelSize.y)).rgb, LUMA_WEIGHTS);
  float lumaS = dot(texture(u_input, v_uv + vec2(0.0, u_texelSize.y)).rgb, LUMA_WEIGHTS);
  float lumaE = dot(texture(u_input, v_uv + vec2(u_texelSize.x, 0.0)).rgb, LUMA_WEIGHTS);
  float lumaW = dot(texture(u_input, v_uv + vec2(-u_texelSize.x, 0.0)).rgb, LUMA_WEIGHTS);
  float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaE, lumaW)));
  float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaE, lumaW)));
  float lumaRange = lumaMax - lumaMin;
  if (lumaRange < max(u_edgeThresholdMin, lumaMax * u_edgeThreshold)) {
    outColor = centerSample;
    return;
  }
  vec3 rgbNW = texture(u_input, v_uv + vec2(-u_texelSize.x, -u_texelSize.y)).rgb;
  vec3 rgbNE = texture(u_input, v_uv + vec2(u_texelSize.x, -u_texelSize.y)).rgb;
  vec3 rgbSW = texture(u_input, v_uv + vec2(-u_texelSize.x, u_texelSize.y)).rgb;
  vec3 rgbSE = texture(u_input, v_uv + vec2(u_texelSize.x, u_texelSize.y)).rgb;
  float lumaNW = dot(rgbNW, LUMA_WEIGHTS);
  float lumaNE = dot(rgbNE, LUMA_WEIGHTS);
  float lumaSW = dot(rgbSW, LUMA_WEIGHTS);
  float lumaSE = dot(rgbSE, LUMA_WEIGHTS);
  vec2 dir;
  dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
  dir.y = ((lumaNW + lumaSW) - (lumaNE + lumaSE));
  float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * u_subpixel), u_edgeThresholdMin);
  float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
  dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0));
  dir *= u_texelSize;
  vec3 rgbA = 0.5 * (
    texture(u_input, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb +
    texture(u_input, v_uv + dir * (-1.0 / 3.0 - 0.5)).rgb
  );
  vec3 rgbB = rgbA * 0.5 + 0.25 * (
    texture(u_input, v_uv + dir * (-0.5)).rgb +
    texture(u_input, v_uv + dir * (0.5)).rgb
  );
  float lumaB = dot(rgbB, LUMA_WEIGHTS);
  if (lumaB < lumaMin || lumaB > lumaMax) {
    outColor = vec4(rgbA, centerSample.a);
  } else {
    outColor = vec4(rgbB, centerSample.a);
  }
}
`;
  const program = createWebglProgram(gl, vertexSource, fragmentSource);
  if (!program) {
    return null;
  }
  gl.useProgram(program);
  const uniforms = {
    inputTexture: gl.getUniformLocation(program, 'u_input'),
    texelSize: gl.getUniformLocation(program, 'u_texelSize'),
    subpixel: gl.getUniformLocation(program, 'u_subpixel'),
    edgeThreshold: gl.getUniformLocation(program, 'u_edgeThreshold'),
    edgeThresholdMin: gl.getUniformLocation(program, 'u_edgeThresholdMin'),
  };
  gl.uniform1i(uniforms.inputTexture, 0);
  return { program, uniforms };
}

function createPresentProgram(gl) {
  const vertexSource = `#version 300 es
layout (location = 0) in vec2 a_position;
out vec2 v_uv;

void main() {
  v_uv = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;
  const fragmentSource = `#version 300 es
precision mediump float;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_texture;

void main() {
  outColor = texture(u_texture, v_uv);
}
`;
  const program = createWebglProgram(gl, vertexSource, fragmentSource);
  if (!program) {
    return null;
  }
  gl.useProgram(program);
  const uniforms = {
    texture: gl.getUniformLocation(program, 'u_texture'),
  };
  gl.uniform1i(uniforms.texture, 0);
  return { program, uniforms };
}

function createTaaProgram(gl) {
  const vertexSource = `#version 300 es
layout (location = 0) in vec2 a_position;
out vec2 v_uv;

void main() {
  v_uv = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;
  const fragmentSource = `#version 300 es
precision mediump float;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_current;
uniform sampler2D u_history;
uniform float u_alpha;
uniform int u_hasHistory;

void main() {
  vec4 currentSample = texture(u_current, v_uv);
  vec4 historySample = texture(u_history, v_uv);
  if (u_hasHistory == 1) {
    outColor = mix(currentSample, historySample, u_alpha);
  } else {
    outColor = currentSample;
  }
}
`;
  const program = createWebglProgram(gl, vertexSource, fragmentSource);
  if (!program) {
    return null;
  }
  gl.useProgram(program);
  const uniforms = {
    current: gl.getUniformLocation(program, 'u_current'),
    history: gl.getUniformLocation(program, 'u_history'),
    alpha: gl.getUniformLocation(program, 'u_alpha'),
    hasHistory: gl.getUniformLocation(program, 'u_hasHistory'),
  };
  gl.uniform1i(uniforms.current, 0);
  gl.uniform1i(uniforms.history, 1);
  gl.uniform1f(uniforms.alpha, OVERLAY_TAA_BLEND);
  gl.uniform1i(uniforms.hasHistory, 0);
  return { program, uniforms };
}

function runOverlayFxaa(sourceTexture, width, height) {
  if (!webglOverlay || !webglOverlay.fxaaProgram || !webglOverlay.postProcess || !webglOverlay.postProcess.framebuffer) {
    return sourceTexture;
  }
  const { gl, fxaaProgram, postProcess, quad } = webglOverlay;
  gl.bindFramebuffer(gl.FRAMEBUFFER, postProcess.framebuffer);
  gl.viewport(0, 0, width, height);
  gl.disable(gl.BLEND);
  gl.useProgram(fxaaProgram.program);
  gl.uniform2f(fxaaProgram.uniforms.texelSize, 1 / width, 1 / height);
  gl.uniform1f(fxaaProgram.uniforms.subpixel, FXAA_SUBPIX);
  gl.uniform1f(fxaaProgram.uniforms.edgeThreshold, FXAA_EDGE_THRESHOLD);
  gl.uniform1f(fxaaProgram.uniforms.edgeThresholdMin, FXAA_EDGE_THRESHOLD_MIN);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, sourceTexture);
  if (quad && quad.vao) {
    gl.bindVertexArray(quad.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, quad.vertexCount);
    gl.bindVertexArray(null);
  }
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return postProcess.texture || sourceTexture;
}

function runOverlayTaa(sourceTexture, width, height, hasContent) {
  if (!webglOverlay || !webglOverlay.taaProgram || !webglOverlay.taa || !webglOverlay.taa.framebuffer) {
    return sourceTexture;
  }
  const { gl, taaProgram, taa, quad } = webglOverlay;
  gl.bindFramebuffer(gl.FRAMEBUFFER, taa.framebuffer);
  gl.viewport(0, 0, width, height);
  gl.disable(gl.BLEND);
  gl.useProgram(taaProgram.program);
  gl.uniform1f(taaProgram.uniforms.alpha, webglOverlay.taaBlend);
  gl.uniform1i(taaProgram.uniforms.hasHistory, taa.hasHistory && hasContent ? 1 : 0);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, sourceTexture);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, taa.historyTexture);
  if (quad && quad.vao) {
    gl.bindVertexArray(quad.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, quad.vertexCount);
    gl.bindVertexArray(null);
  }
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, null);
  // Copy freshly rendered frame into history for the next pass
  if (taa.historyTexture) {
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, taa.framebuffer);
    gl.bindTexture(gl.TEXTURE_2D, taa.historyTexture);
    gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, width, height);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    taa.hasHistory = hasContent;
  } else {
    taa.hasHistory = false;
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return taa.texture || sourceTexture;
}

function presentOverlayTexture(sourceTexture, width, height, hasContent) {
  if (!webglOverlay || !webglOverlay.presentProgram) {
    return;
  }
  const { gl, presentProgram, quad } = webglOverlay;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, width, height);
  gl.disable(gl.BLEND);
  if (!hasContent || !sourceTexture) {
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    return;
  }
  gl.useProgram(presentProgram.program);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, sourceTexture);
  if (quad && quad.vao) {
    gl.bindVertexArray(quad.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, quad.vertexCount);
    gl.bindVertexArray(null);
  }
  gl.bindTexture(gl.TEXTURE_2D, null);
}

function finalizeOverlayFrame(hasContent) {
  if (!webglOverlay || !webglOverlay.enabled || !webglOverlay.targetsReady) {
    if (webglOverlay && webglOverlay.gl) {
      webglOverlay.gl.bindFramebuffer(webglOverlay.gl.FRAMEBUFFER, null);
    }
    if (webglOverlay && webglOverlay.canvas && webglOverlay.canvas.style) {
      webglOverlay.canvas.style.opacity = '0';
    }
    return;
  }
  if (webglOverlay.shared) {
    return;
  }
  const { gl, canvas: glCanvas, resolve, msaa, generateMips } = webglOverlay;
  const width = glCanvas.width || 1;
  const height = glCanvas.height || 1;
  if (msaa && msaa.framebuffer && msaa.samples > 1 && resolve && resolve.framebuffer) {
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, msaa.framebuffer);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, resolve.framebuffer);
    gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  if (generateMips && resolve && resolve.texture) {
    gl.bindTexture(gl.TEXTURE_2D, resolve.texture);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }
  let currentTexture = resolve ? resolve.texture : null;
  if (webglOverlay.useFxaa && webglOverlay.fxaaProgram && currentTexture) {
    currentTexture = runOverlayFxaa(currentTexture, width, height);
  }
  if (webglOverlay.useTaa && webglOverlay.taaProgram && currentTexture) {
    currentTexture = runOverlayTaa(currentTexture, width, height, hasContent);
  } else if (webglOverlay.taa) {
    webglOverlay.taa.hasHistory = false;
  }
  presentOverlayTexture(currentTexture, width, height, hasContent);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  if (glCanvas && glCanvas.style) {
    let finalAlpha = hasContent ? (typeof webglOverlay.displayAlpha === 'number' ? webglOverlay.displayAlpha : 1) : 0;
    if (!Number.isFinite(finalAlpha)) {
      finalAlpha = hasContent ? 1 : 0;
    }
    finalAlpha = Math.max(0, Math.min(1, finalAlpha));
    glCanvas.style.opacity = String(finalAlpha);
    if (hasContent && finalAlpha > 0) {
      setOverlayCanvasVisibility(true, finalAlpha);
    } else {
      setOverlayCanvasVisibility(false, 0);
    }
  }
}

function overlayEnsureCapacity(requiredEdges) {
  if (!webglOverlay || !webglOverlay.enabled) return;
  const { gl } = webglOverlay;
  let cap = webglOverlay.capacityEdges | 0;
  // If buffers are missing, force allocation even if requiredEdges <= cap
  const missingBuffers = !webglOverlay.positionsArray || !webglOverlay.colorsArray;
  if (!missingBuffers && requiredEdges <= cap) {
    return;
  }
  let newCap = cap > 0 ? cap : 1;
  while (newCap < requiredEdges) newCap = newCap * 2;
  const newPositions = new Float32Array(newCap * 4);
  const newColors = new Uint8Array(newCap * 8);
  if (webglOverlay.positionsArray) {
    newPositions.set(webglOverlay.positionsArray);
  }
  if (webglOverlay.colorsArray) {
    newColors.set(webglOverlay.colorsArray);
  }
  webglOverlay.positionsArray = newPositions;
  webglOverlay.colorsArray = newColors;
  webglOverlay.capacityEdges = newCap;
  webglOverlay.vertexCount = newCap * 2;
  gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.positionBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, newPositions, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.colorBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, newColors, gl.DYNAMIC_DRAW);
}

function overlayAllocSlot() {
  if (!webglOverlay || !webglOverlay.enabled) return -1;
  let slot = -1;
  if (webglOverlay.freeSlots && webglOverlay.freeSlots.length) {
    slot = webglOverlay.freeSlots.pop();
  } else {
    slot = webglOverlay.nextSlot | 0;
    overlayEnsureCapacity(slot + 1);
    webglOverlay.nextSlot = slot + 1;
  }
  if (slot > (webglOverlay.maxUsedSlotIndex | 0)) {
    webglOverlay.maxUsedSlotIndex = slot;
  }
  return slot;
}

function overlayWriteSlotPosition(slot, coords) {
  if (!webglOverlay || !webglOverlay.enabled || slot < 0) return;
  const basePos = slot * 4;
  webglOverlay.positionsArray[basePos] = coords[0];
  webglOverlay.positionsArray[basePos + 1] = coords[1];
  webglOverlay.positionsArray[basePos + 2] = coords[2];
  webglOverlay.positionsArray[basePos + 3] = coords[3];
  if (BATCH_LIVE_OVERLAY_UPDATES) {
    webglOverlay.dirtyPosSlots.add(slot);
  } else {
    const { gl } = webglOverlay;
    gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.positionBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, basePos * 4, webglOverlay.positionsArray.subarray(basePos, basePos + 4));
  }
}

function overlaySetSlotVisibility(slot, rgba, visible) {
  if (!webglOverlay || !webglOverlay.enabled || slot < 0) return;
  const baseCol = slot * 8;
  const a = visible ? (rgba && rgba.length ? rgba[3] : AFFINITY_LINE_ALPHA) : 0.0;
  const r = rgba && rgba.length ? rgba[0] : 1.0;
  const g = rgba && rgba.length ? rgba[1] : 1.0;
  const b = rgba && rgba.length ? rgba[2] : 1.0;
  const rByte = Math.max(0, Math.min(255, Math.round(r * 255)));
  const gByte = Math.max(0, Math.min(255, Math.round(g * 255)));
  const bByte = Math.max(0, Math.min(255, Math.round(b * 255)));
  const aByte = Math.max(0, Math.min(255, Math.round(a * 255)));
  // Two vertices per edge
  webglOverlay.colorsArray[baseCol] = rByte;
  webglOverlay.colorsArray[baseCol + 1] = gByte;
  webglOverlay.colorsArray[baseCol + 2] = bByte;
  webglOverlay.colorsArray[baseCol + 3] = aByte;
  webglOverlay.colorsArray[baseCol + 4] = rByte;
  webglOverlay.colorsArray[baseCol + 5] = gByte;
  webglOverlay.colorsArray[baseCol + 6] = bByte;
  webglOverlay.colorsArray[baseCol + 7] = aByte;
  if (BATCH_LIVE_OVERLAY_UPDATES) {
    webglOverlay.dirtyColSlots.add(slot);
  } else {
    const { gl } = webglOverlay;
    gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.colorBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, baseCol, webglOverlay.colorsArray.subarray(baseCol, baseCol + 8));
  }
}

function getSegmentRgba(segments, s) {
  const seg = segments[s];
  if (!seg) return [1, 1, 1, AFFINITY_LINE_ALPHA];
  if (!seg.rgba) {
    seg.rgba = parseCssColorToRgba(seg.color, AFFINITY_LINE_ALPHA);
  }
  return seg.rgba;
}

function createWebglProgram(gl, vertexSource, fragmentSource) {
  const vertexShader = compileWebglShader(gl, gl.VERTEX_SHADER, vertexSource);
  const fragmentShader = compileWebglShader(gl, gl.FRAGMENT_SHADER, fragmentSource);
  if (!vertexShader || !fragmentShader) {
    return null;
  }
  const program = gl.createProgram();
  gl.attachShader(program, vertexShader);
  gl.attachShader(program, fragmentShader);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.warn('WebGL program link failed:', gl.getProgramInfoLog(program));
    gl.deleteShader(vertexShader);
    gl.deleteShader(fragmentShader);
    gl.deleteProgram(program);
    return null;
  }
  gl.detachShader(program, vertexShader);
  gl.detachShader(program, fragmentShader);
  gl.deleteShader(vertexShader);
  gl.deleteShader(fragmentShader);
  return program;
}

function compileWebglShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.warn('WebGL shader compile failed:', gl.getShaderInfoLog(shader));
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}


function resizePointsOverlay() {
  if (!pointsOverlay || !pointsOverlay.enabled || !pointsOverlay.canvas) {
    return;
  }
  const v = getViewportSize();
  const renderWidth = Math.max(1, v.width);
  pointsOverlay.canvas.width = Math.max(1, Math.round(renderWidth * dpr));
  pointsOverlay.canvas.height = Math.max(1, Math.round(v.height * dpr));
  pointsOverlay.canvas.style.width = renderWidth + 'px';
  pointsOverlay.canvas.style.height = v.height + 'px';
}

function resizeWebglOverlay() {
  if (!webglOverlay || !webglOverlay.enabled) {
    return;
  }
  if (webglOverlay.shared) {
    return;
  }
  const { canvas: glCanvas } = webglOverlay;
  glCanvas.width = canvas.width;
  glCanvas.height = canvas.height;
  glCanvas.style.width = canvas.style.width;
  glCanvas.style.height = canvas.style.height;
  glCanvas.style.transform = canvas.style.transform || '';
  ensureOverlayTargets(glCanvas.width, glCanvas.height);
}

// Overlay fills the viewer; no additional positioning function needed

// Minimal CSS color parser to rgba floats
function parseCssColorToRgba(color, fallbackAlpha = AFFINITY_LINE_ALPHA) {
  if (typeof color !== 'string') {
    return [1, 1, 1, fallbackAlpha];
  }
  const s = color.trim().toLowerCase();
  // rgba(r,g,b,a) or rgb(r,g,b)
  let m = s.match(/^rgba?\(([^)]+)\)$/i);
  if (m) {
    const parts = m[1].split(',').map((x) => x.trim());
    const r = Math.max(0, Math.min(255, parseFloat(parts[0])));
    const g = Math.max(0, Math.min(255, parseFloat(parts[1])));
    const b = Math.max(0, Math.min(255, parseFloat(parts[2])));
    const a = parts[3] !== undefined ? Math.max(0, Math.min(1, parseFloat(parts[3]))) : fallbackAlpha;
    return [r / 255, g / 255, b / 255, a];
  }
  // #rgb, #rrggbb
  if (s[0] === '#') {
    const hex = s.slice(1);
    if (hex.length === 3) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      return [r / 255, g / 255, b / 255, fallbackAlpha];
    }
    if (hex.length === 6) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      return [r / 255, g / 255, b / 255, fallbackAlpha];
    }
  }
  return [1, 1, 1, fallbackAlpha];
}

// Rebuild geometry to include only active edges from segments to avoid huge buffers
function ensureWebglGeometry(width, height) {
  if (!webglOverlay || !webglOverlay.enabled) {
    return;
  }
  const info = affinityGraphInfo;
  if (info && !info.segments && affinityLinesWanted()) buildAffinityGraphSegments();
  const segments = info && info.segments ? info.segments : null;
  if (!segments) {
    // Clear buffers
    const { gl, positionBuffer, colorBuffer } = webglOverlay;
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(), gl.DYNAMIC_DRAW);
    webglOverlay.positionsArray = null;
    webglOverlay.colorsArray = null;
    webglOverlay.edgeCount = 0;
    webglOverlay.vertexCount = 0;
    webglOverlay.width = width | 0;
    webglOverlay.height = height | 0;
    webglOverlay.needsGeometryRebuild = Boolean(info && info.values && !affinityLinesWanted());   // (built when shown)
    return;
  }
  // Build slot-based geometry and establish slot mapping per segment for live updates
  let totalEdges = 0;
  for (let s = 0; s < segments.length; s += 1) {
    const seg = segments[s];
    if (seg && seg.indices && seg.indices.size) {
      totalEdges += seg.indices.size;
    }
  }
  const { gl } = webglOverlay;
  overlayEnsureCapacity(totalEdges);
  webglOverlay.width = width | 0;
  webglOverlay.height = height | 0;
  webglOverlay.nextSlot = 0;
  webglOverlay.maxUsedSlotIndex = -1;
  webglOverlay.freeSlots.length = 0;
  // Reset segment slot maps
  for (let s = 0; s < segments.length; s += 1) {
    const seg = segments[s];
    if (seg) {
      seg.slots = new Map();
      seg.rgba = parseCssColorToRgba(seg.color, AFFINITY_LINE_ALPHA);
    }
  }
  let cursor = 0;
  for (let s = 0; s < segments.length; s += 1) {
    const seg = segments[s];
    const indices = seg && seg.indices;
    if (!seg || !indices || indices.size === 0) continue;
    const [dyRaw, dxRaw] = affinitySteps[s];
    const dx = dxRaw | 0;
    const dy = dyRaw | 0;
    const rgba = seg.rgba || parseCssColorToRgba(seg.color, AFFINITY_LINE_ALPHA);
    for (const index of indices) {
      const slot = cursor;
      const x = index % width;
      const y = (index / width) | 0;
      const cx1 = x + 0.5;
      const cy1 = y + 0.5;
      const cx2 = x + dx + 0.5;
      const cy2 = y + dy + 0.5;
      // write positions
      const basePos = slot * 4;
      webglOverlay.positionsArray[basePos] = cx1;
      webglOverlay.positionsArray[basePos + 1] = cy1;
      webglOverlay.positionsArray[basePos + 2] = cx2;
      webglOverlay.positionsArray[basePos + 3] = cy2;
      // write colors
      const r = Math.max(0, Math.min(255, Math.round(rgba[0] * 255)));
      const g = Math.max(0, Math.min(255, Math.round(rgba[1] * 255)));
      const b = Math.max(0, Math.min(255, Math.round(rgba[2] * 255)));
      const aByte = Math.max(0, Math.min(255, Math.round(rgba[3] * 255)));
      const baseCol = slot * 8;
      webglOverlay.colorsArray[baseCol] = r;
      webglOverlay.colorsArray[baseCol + 1] = g;
      webglOverlay.colorsArray[baseCol + 2] = b;
      webglOverlay.colorsArray[baseCol + 3] = aByte;
      webglOverlay.colorsArray[baseCol + 4] = r;
      webglOverlay.colorsArray[baseCol + 5] = g;
      webglOverlay.colorsArray[baseCol + 6] = b;
      webglOverlay.colorsArray[baseCol + 7] = aByte;
      seg.slots.set(index, slot);
      cursor += 1;
    }
  }
  // Upload full buffers
  gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.positionBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, webglOverlay.positionsArray, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.colorBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, webglOverlay.colorsArray, gl.DYNAMIC_DRAW);
  webglOverlay.edgeCount = totalEdges;
  webglOverlay.vertexCount = webglOverlay.capacityEdges * 2; // capacity vertices; invisible lines have alpha 0
  webglOverlay.nextSlot = totalEdges;
  webglOverlay.maxUsedSlotIndex = totalEdges - 1;
  webglOverlay.needsGeometryRebuild = false;
}

function syncWebglColors() {
  // Geometry now includes only active edges, with fixed per-segment colors.
  // Color sync is implicit in ensureWebglGeometry/rebuild.
  if (!webglOverlay || !webglOverlay.enabled || !affinityGraphInfo) {
    return;
  }
  ensureWebglGeometry(affinityGraphInfo.width, affinityGraphInfo.height);
}

// No color delta uploads are needed; colors are baked into geometry buffers

function computeWebglMatrix(out, width, height) {
  // Compose clip transform with the exact view transform (scale, rotate, translate) in device pixels.
  // Image -> Device: M = [ a c e; b d f; 0 0 1 ] where
  // a = s*cos, b = s*sin, c = -s*sin, d = s*cos, e = offsetX*dpr, f = offsetY*dpr
  const L = viewLinear();
  const s = viewState.scale * (dpr || 1);
  const a = s * L[0];
  const b = s * L[1];
  const c = s * L[2];
  const d = s * L[3];
  const e = viewState.offsetX * (dpr || 1);
  const f = viewState.offsetY * (dpr || 1);
  // Device -> NDC clip transform C (row-major):
  // [ 2/W  0  -1 ]
  // [ 0  -2/H  1 ]
  // [ 0    0   1 ]
  // U = C * M. We output column-major for WebGL.
  const invW2 = 2 / (width || 1);
  const invH2 = 2 / (height || 1);
  const U00 = invW2 * a;
  const U01 = invW2 * c;
  const U02 = invW2 * e - 1;
  const U10 = -invH2 * b;
  const U11 = -invH2 * d;
  const U12 = -invH2 * f + 1;
  const U20 = 0;
  const U21 = 0;
  const U22 = 1;
  // Column-major order
  out[0] = U00; out[1] = U10; out[2] = U20;
  out[3] = U01; out[4] = U11; out[5] = U21;
  out[6] = U02; out[7] = U12; out[8] = U22;
  return out;
}


function drawPointsOverlay(matrix) {
  if (!pointsOverlay || !pointsOverlay.enabled) {
    return;
  }
  const showPoints = showPointsOverlay && pointsOverlay.pointsCount > 0;
  if (!showPoints) {
    if (pointsOverlay.canvas) {
      pointsOverlay.canvas.style.display = 'none';
      pointsOverlay.canvas.style.opacity = '0';
    }
    return;
  }
  const gl = pointsOverlay.gl;
  const canvasEl = pointsOverlay.canvas;
  if (!gl || !canvasEl) {
    return;
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvasEl.width, canvasEl.height);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.disable(gl.DEPTH_TEST);
  gl.useProgram(pointsOverlay.program);
  gl.uniformMatrix3fv(pointsOverlay.uniforms.matrix, false, matrix);
  if (pointsOverlay.uniforms.alpha) {
    gl.uniform1f(pointsOverlay.uniforms.alpha, POINTS_OVERLAY_ALPHA);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.positionBuffer);
  gl.enableVertexAttribArray(pointsOverlay.attribs.position);
  gl.vertexAttribPointer(pointsOverlay.attribs.position, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.colorBuffer);
  gl.enableVertexAttribArray(pointsOverlay.attribs.color);
  gl.vertexAttribPointer(pointsOverlay.attribs.color, 4, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
  gl.drawArrays(gl.POINTS, 0, pointsOverlay.pointsCount);
  gl.disableVertexAttribArray(pointsOverlay.attribs.position);
  gl.disableVertexAttribArray(pointsOverlay.attribs.color);
  gl.disable(gl.BLEND);
  if (canvasEl.style.display !== 'block') {
    canvasEl.style.display = 'block';
  }
  canvasEl.style.opacity = '1';
}

function drawAffinityGraphWebgl() {
  if (!ensureWebglOverlayReady() || !webglOverlay || !webglOverlay.enabled) {
    return false;
  }
  const showLines = affinityLinesWanted() && maskVisible && affinityGraphInfo && affinityGraphInfo.values;
  const showPoints = false;
  if (webglOverlay.shared) {
    const matrix = computeWebglMatrix(webglOverlay.matrixCache, canvas.width, canvas.height);
    drawAffinityGraphShared(matrix);
    return true;
  }
  const {
    gl, canvas: glCanvas, lineProgram, lineAttribs, lineUniforms, pointProgram, pointAttribs, pointUniforms, matrixCache, msaa, resolve,
  } = webglOverlay;
  ensureOverlayTargets(glCanvas.width, glCanvas.height);
  if (!webglOverlay.enabled || !webglOverlay.targetsReady) {
    finalizeOverlayFrame(false);
    return true;
  }
  const drawFramebuffer = (webglOverlay.useMsaa && msaa && msaa.framebuffer && msaa.samples > 1)
    ? msaa.framebuffer
    : (resolve && resolve.framebuffer ? resolve.framebuffer : null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, drawFramebuffer);
  gl.viewport(0, 0, glCanvas.width, glCanvas.height);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  let hasContent = false;
  if (!showLines && !showPoints) {
    if (webglOverlay) {
      webglOverlay.displayAlpha = 0;
    }
    finalizeOverlayFrame(false);
    return true;
  }
  // Build geometry if marked dirty, or if buffers are empty/mismatched
  let mustBuild = showLines && (
    Boolean(webglOverlay.needsGeometryRebuild)
    || !webglOverlay.positionsArray
    || !Number.isFinite(webglOverlay.vertexCount) || webglOverlay.vertexCount == 0
    || webglOverlay.width != (affinityGraphInfo.width | 0)
    || webglOverlay.height != (affinityGraphInfo.height | 0)
  );
  if (mustBuild) {
    const shouldDefer = DEFER_AFFINITY_OVERLAY_DURING_PAINT && isPainting;
    if (!shouldDefer) {
      ensureWebglGeometry(affinityGraphInfo.width, affinityGraphInfo.height);
    }
  }
  if (showLines && (!webglOverlay.positionsArray || !webglOverlay.positionsArray.length)) {
    if (!showPoints) {
      webglOverlay.displayAlpha = 0;
      finalizeOverlayFrame(false);
      return true;
    }
  }
  gl.useProgram(lineProgram);
  const matrix = computeWebglMatrix(matrixCache, glCanvas.width, glCanvas.height);
  gl.uniformMatrix3fv(lineUniforms.matrix, false, matrix);
  // Compute a global alpha based on the projected pixel size of the shortest affinity edge
  const s = Math.max(0.0001, Number(viewState && viewState.scale ? viewState.scale : 1.0));
  const minStep = minAffinityStepLength > 0 ? minAffinityStepLength : 1.0;
  const minEdgePx = Math.max(0, s * minStep);
  const dprSafe = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const cutoff = OVERLAY_PIXEL_FADE_CUTOFF * dprSafe;
  const t = cutoff <= 0 ? 1 : Math.max(0, Math.min(1, minEdgePx / cutoff));
  const alphaScale = t * t * (3 - 2 * t);
  const clampedAlpha = Math.max(0, Math.min(1, alphaScale));
  const scaledAlpha = clampedAlpha;
  webglOverlay.lineAlpha = clampedAlpha;
  webglOverlay.displayAlpha = clampedAlpha;
  if (DEBUG_AFFINITY && typeof window !== 'undefined') {
    const prev = Number.isFinite(window.__debugAlpha) ? window.__debugAlpha : NaN;
    if (!Number.isFinite(prev) || Math.abs(prev - clampedAlpha) > 0.01) {
      console.log('[affinity] alphaScale', clampedAlpha.toFixed(4), 'zoom', s.toFixed(3), 'minEdgePx', minEdgePx.toFixed(3));
      window.__debugAlpha = clampedAlpha;
    }
  }
  // Flush any batched slot updates
  if (BATCH_LIVE_OVERLAY_UPDATES) {
    if (webglOverlay.dirtyPosSlots && webglOverlay.dirtyPosSlots.size) {
      gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.positionBuffer);
      for (const slot of webglOverlay.dirtyPosSlots) {
        const basePos = slot * 4;
        gl.bufferSubData(gl.ARRAY_BUFFER, basePos * 4, webglOverlay.positionsArray.subarray(basePos, basePos + 4));
      }
      webglOverlay.dirtyPosSlots.clear();
    }
    if (webglOverlay.dirtyColSlots && webglOverlay.dirtyColSlots.size) {
      gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.colorBuffer);
      for (const slot of webglOverlay.dirtyColSlots) {
        const baseCol = slot * 8;
        gl.bufferSubData(gl.ARRAY_BUFFER, baseCol, webglOverlay.colorsArray.subarray(baseCol, baseCol + 8));
      }
      webglOverlay.dirtyColSlots.clear();
    }
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  const edgesToDraw = Math.max(webglOverlay.edgeCount | 0, (webglOverlay.maxUsedSlotIndex | 0) + 1);
  const verticesToDraw = Math.max(0, edgesToDraw) * 2;
  if (showLines && verticesToDraw > 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.positionBuffer);
    gl.enableVertexAttribArray(lineAttribs.position);
    gl.vertexAttribPointer(lineAttribs.position, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.colorBuffer);
    gl.enableVertexAttribArray(lineAttribs.color);
    gl.vertexAttribPointer(lineAttribs.color, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    hasContent = true;
    gl.drawArrays(gl.LINES, 0, verticesToDraw);
  }
  gl.disableVertexAttribArray(lineAttribs.position);
  gl.disableVertexAttribArray(lineAttribs.color);
  gl.disable(gl.BLEND);
  finalizeOverlayFrame(hasContent);
  return true;
}


// Affinity graph rendering is handled exclusively by WebGL.

function clearAffinityGraphData() {
  resetAffinityUpdateQueue();
  affinityGraphInfo = null;
  affinityGraphNeedsLocalRebuild = true;
  affinityGraphSource = 'none';
  savedAffinityGraphPayload = null;
  affinitySteps = DEFAULT_AFFINITY_STEPS.map((step) => step.slice());
  refreshOppositeStepMapping();
  clearOutline();
  if (webglOverlay && webglOverlay.enabled) {
    const { gl, positionBuffer, colorBuffer, canvas: glCanvas } = webglOverlay;
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(), gl.DYNAMIC_DRAW);
    webglOverlay.positionsArray = null;
    webglOverlay.colorsArray = null;
    webglOverlay.edgeCount = 0;
    webglOverlay.vertexCount = 0;
    webglOverlay.capacityEdges = 0;
    webglOverlay.nextSlot = 0;
    webglOverlay.maxUsedSlotIndex = -1;
    if (webglOverlay.freeSlots) webglOverlay.freeSlots.length = 0;
    webglOverlay.needsGeometryRebuild = true;
  }
  clearWebglOverlaySurface();
  if (pointsOverlay && pointsOverlay.enabled) {
    const gl = pointsOverlay.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(), gl.STATIC_DRAW);
    pointsOverlay.pointsCount = 0;
  }
  markAffinityGeometryDirty();
}

let affinityRebuildScheduled = false;

function sampledHasNonZero(values) {
  if (!values || values.length === 0) {
    return false;
  }
  const step = Math.max(1, Math.floor(values.length / 4096));
  for (let i = 0; i < values.length; i += step) {
    if ((values[i] | 0) !== 0) {
      return true;
    }
  }
  return false;
}

function scheduleAffinityRebuildIfStale(reason) {
  if (affinityGraphSource === 'remote' && affinityGraphInfo && affinityGraphInfo.values) {
    return;
  }
  if (affinityRebuildScheduled) {
    return;
  }
  affinityRebuildScheduled = true;
  const schedule = typeof requestAnimationFrame === 'function'
    ? requestAnimationFrame
    : (cb) => setTimeout(cb, 0);
  schedule(() => {
    affinityRebuildScheduled = false;
    if (!maskValues || !maskValues.length) {
      return;
    }
    if (affinityGraphSource === 'remote') {
      return;
    }
    if (!showAffinityGraph && !affinitySegEnabled && !outlinesVisible) {
      return;
    }
    let maskNonZero = maskHasNonZero;
    if (!maskNonZero) {
      maskNonZero = sampledHasNonZero(maskValues);
    }
    if (!maskNonZero) {
      return;
    }
    const lastBuild = typeof window !== 'undefined' && window.__VIEWER_DEBUG__
      ? window.__VIEWER_DEBUG__.lastLocalAffinityBuild
      : null;
    const localGraphEmpty = Boolean(lastBuild && lastBuild.hasValues && lastBuild.nonZero === false);
    if (!localGraphEmpty && affinityGraphInfo && affinityGraphInfo.values) {
      if (sampledHasNonZero(affinityGraphInfo.values)) {
        return;
      }
    }
    affinityGraphNeedsLocalRebuild = true;
    try {
      rebuildLocalAffinityGraph();
    } catch (err) {
      log('affinity rebuild after stale graph (' + reason + ') failed', err);
    }
  });
}

function maybeApplySavedAffinityGraph() {
  if (!affinitySegEnabled || !savedAffinityGraphPayload || !savedAffinityGraphPayload.encoded) {
    return false;
  }
  applyAffinityGraphPayload(savedAffinityGraphPayload);
  affinityGraphSource = 'remote';
  affinityGraphNeedsLocalRebuild = false;
  return true;
}

function applyAffinityGraphPayload(payload) {
  resetAffinityUpdateQueue();
  // If the backend did not provide an affinity graph, fall back to local
  if (!payload || !payload.encoded || !payload.steps || !payload.steps.length) {
    if (affinityGraphInfo && affinityGraphInfo.values) {
      // Keep existing remote graph; just ensure overlays are rebuilt.
      if (showAffinityGraph) {
        buildAffinityGraphSegments();
      }
      rebuildOutlineFromAffinity();
      return;
    }
    clearAffinityGraphData();
    rebuildLocalAffinityGraph();
    if (webglOverlay && webglOverlay.enabled) {
      webglOverlay.needsGeometryRebuild = true;
    }
    if (showAffinityGraph && affinityGraphInfo && affinityGraphInfo.values) {
      buildAffinityGraphSegments();
    }
    if (affinityGraphInfo && affinityGraphInfo.values) {
      rebuildOutlineFromAffinity();
    }
    return;
  }
  const width = Number(payload.width) || imgWidth;
  const height = Number(payload.height) || imgHeight;
  const stepsInput = Array.isArray(payload.steps) ? payload.steps : [];
  if (!stepsInput.length) {
    clearAffinityGraphData();
    if (showAffinityGraph) {
      affinityGraphNeedsLocalRebuild = true;
    }
    return;
  }
  affinitySteps = stepsInput.map((pair) => {
    if (!Array.isArray(pair) || pair.length < 2) {
      return [0, 0];
    }
    return [pair[0] | 0, pair[1] | 0];
  });
  refreshOppositeStepMapping();
  if (ensureWebglOverlayReady()) {
    resizeWebglOverlay();
    if (webglOverlay) {
      webglOverlay.needsGeometryRebuild = true;
    }
  }
  const values = decodeBase64ToUint8(payload.encoded);
  const planeStride = width * height;
  const expectedLength = affinitySteps.length * planeStride;
  if (values.length !== expectedLength) {
    console.warn('affinityGraph payload length mismatch', values.length, expectedLength);
    clearAffinityGraphData();
    if (showAffinityGraph) {
      affinityGraphNeedsLocalRebuild = true;
    }
    return;
  }
  affinityGraphInfo = {
    width,
    height,
    values,
    stepCount: affinitySteps.length,
    segments: null,
  };
  if (webglOverlay && webglOverlay.enabled) {
    webglOverlay.needsGeometryRebuild = true;
  }
  buildAffinityGraphSegments();
  rebuildOutlineFromAffinity();
  affinityGraphNeedsLocalRebuild = false;
  affinityGraphSource = 'remote';
}

let localAffinityValues = null;          // reused from slice to slice
function rebuildLocalAffinityGraph() {
  resetAffinityUpdateQueue();
  refreshOppositeStepMapping();
  // Use maskValues directly - this is the current editing state
  const sourceMask = maskValues;
  if (!sourceMask || sourceMask.length === 0) {
    clearAffinityGraphData();
    affinityGraphSource = 'local';
    affinityGraphNeedsLocalRebuild = false;
    return;
  }
  const width = imgWidth;
  const height = imgHeight;
  const stepCount = affinitySteps.length;
  const planeStride = width * height;
  if (stepCount === 0) {
    affinityGraphInfo = null;
    affinityGraphNeedsLocalRebuild = false;
    affinityGraphSource = 'local';
    return;
  }
  // Always compute affinity based on raw instance labels (mode-invariant): a step
  // connects two pixels of the same label. The outline follows from the same
  // comparisons (as in updateOutlineForIndex), so both come from one pass.
  if (!localAffinityValues || localAffinityValues.length !== stepCount * planeStride) {
    localAffinityValues = new Uint8Array(stepCount * planeStride);
  } else {
    localAffinityValues.fill(0);
  }
  const values = localAffinityValues;
  const outline = outlineState;
  outline.fill(0);
  const dxs = Int32Array.from(affinitySteps, (p) => p[1] | 0);
  const dys = Int32Array.from(affinitySteps, (p) => p[0] | 0);
  const shift = Int32Array.from(affinitySteps, (p) => (p[0] | 0) * width + (p[1] | 0));
  const margin = Math.max(...Array.from(dxs, Math.abs), ...Array.from(dys, Math.abs));
  for (let y = 0, index = 0; y < height; y += 1) {
    const innerRow = y >= margin && y < height - margin;
    for (let x = 0; x < width; x += 1, index += 1) {
      const label = sourceMask[index] | 0;
      if (label <= 0) continue;
      let connected = 0;
      if (innerRow && x >= margin && x < width - margin) {
        for (let s = 0; s < stepCount; s += 1) {
          if ((sourceMask[index + shift[s]] | 0) === label) {
            values[s * planeStride + index] = 1;
            connected += 1;
          }
        }
      } else {
        for (let s = 0; s < stepCount; s += 1) {
          const nx = x + dxs[s];
          const ny = y + dys[s];
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
            connected += 1;                // off the image: the cell is taken to go on
          } else if ((sourceMask[index + shift[s]] | 0) === label) {
            values[s * planeStride + index] = 1;
            connected += 1;
          }
        }
      }
      if (connected > 0 && connected < stepCount) outline[index] = 1;
    }
  }
  affinityGraphInfo = {
    width,
    height,
    values,
    stepCount,
    segments: null,
  };
  refreshAffinityGraphSegments();
  if (isWebglPipelineActive()) {
    markOutlineTextureFullDirty();
  } else {
    redrawMaskCanvas();
  }
  if (typeof window !== 'undefined' && window.__VIEWER_DEBUG__) {
    window.__VIEWER_DEBUG__.lastLocalAffinityBuild = {
      stepCount: affinitySteps.length | 0,
      hasValues: Boolean(values && values.length),
      nonZero: values ? values.some((v) => v !== 0) : false,
    };
  }
  if (webglOverlay && webglOverlay.enabled) {
    webglOverlay.needsGeometryRebuild = true;
  }
  affinityGraphNeedsLocalRebuild = false;
  affinityGraphSource = 'local';
  markAffinityGeometryDirty();
}

// The line sets hold every connected pixel pair, which is slow to build for a large
// frame, so they are built only when the graph is shown and can be seen (it fades
// out as the view zooms out; below this opacity it changes no pixel by more than a
// few levels of 255), and while stepping through a stack only once it stops.
const MIN_AFFINITY_ALPHA = 0.01;
let affinityLinesTimer = 0;
function affinityLinesWanted() {
  return !affinityLinesTimer && computeAffinityAlpha() >= MIN_AFFINITY_ALPHA;
}
function holdAffinityLines() {
  clearTimeout(affinityLinesTimer);
  affinityLinesTimer = setTimeout(() => {
    affinityLinesTimer = 0;
    if (showAffinityGraph && maskHasNonZero) draw();
  }, 250);
}
function refreshAffinityGraphSegments() {
  if (affinityLinesWanted()) {
    buildAffinityGraphSegments();
    return;
  }
  if (affinityGraphInfo) affinityGraphInfo.segments = null;
  affinityGeometryDirty = true;
  if (webglOverlay && webglOverlay.enabled) webglOverlay.needsGeometryRebuild = true;
}

function buildAffinityGraphSegments() {
  if (!affinityGraphInfo) {
    return;
  }
  const { width, height, values, stepCount } = affinityGraphInfo;
  if (!values || values.length === 0 || stepCount === 0) {
    affinityGraphInfo.segments = null;
    affinityGraphInfo.vertices = null;
    markAffinityGeometryDirty();
    return;
  }
  const planeStride = width * height;
  const segments = new Array(stepCount);
  let totalEdges = 0;
  for (let s = 0; s < stepCount; s += 1) {
    const [dyRaw, dxRaw] = affinitySteps[s];
    const dy = dyRaw | 0;
    const dx = dxRaw | 0;
    const planeOffset = s * planeStride;
    const indices = new Set();
    for (let idx = 0; idx < planeStride; idx += 1) {
      if (!values[planeOffset + idx]) {
        continue;
      }
      const x = idx % width;
      const y = (idx / width) | 0;
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
        continue;
      }
      indices.add(idx);
      totalEdges += 1;
    }
    segments[s] = {
      color: AFFINITY_OVERLAY_COLOR,
      indices,
    };
  }
  const overlayActiveForGeometry = Boolean(USE_WEBGL_OVERLAY && webglOverlay && webglOverlay.enabled);
  let vertices = null;
  if (totalEdges > 0 && !overlayActiveForGeometry) {
    vertices = new Float32Array(totalEdges * 4);
    let offset = 0;
    for (let i = 0; i < segments.length; i += 1) {
      const seg = segments[i];
      if (!seg || !seg.map) continue;
      seg.map.forEach((coords) => {
        vertices[offset + 0] = coords[0];
        vertices[offset + 1] = coords[1];
        vertices[offset + 2] = coords[2];
        vertices[offset + 3] = coords[3];
        offset += 4;
      });
    }
  }
  affinityGraphInfo.segments = segments;
  affinityGraphInfo.vertices = vertices;
  affinityGeometryDirty = true;
}

function clearOutline() {
  outlineState.fill(0);
  if (isWebglPipelineActive()) {
    markOutlineTextureFullDirty();
  }
}

function setOutlinePixel(index, isBoundary) {
  outlineState[index] = isBoundary ? 1 : 0;
}

function updateOutlineForIndex(index) {
  // Outline from affinity graph with off-screen continuation:
  // If the pixel's label continues off the image edge, treat that step as connected.
  if (!affinityGraphInfo || !affinityGraphInfo.values || !affinityGraphInfo.stepCount) {
    setOutlinePixel(index, false);
    return;
  }
  const { values, width, height, stepCount } = affinityGraphInfo;
  if (index < 0 || index >= (width * height)) {
    setOutlinePixel(index, false);
    return;
  }
  // Determine outline presence using raw label connectivity from affinity values.
  const label = (maskValues[index] | 0);
  if (label <= 0) {
    setOutlinePixel(index, false);
    return;
  }
  const x = index % width;
  const y = (index / width) | 0;
  const planeStride = width * height;
  let connected = 0;
  for (let s = 0; s < stepCount; s += 1) {
    const [dyRaw, dxRaw] = affinitySteps[s];
    const dx = dxRaw | 0;
    const dy = dyRaw | 0;
    const nx = x + dx;
    const ny = y + dy;
    if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
      // Off-image: assume continuation for foreground labels
      connected += 1;
      continue;
    }
    if (values[s * planeStride + index]) {
      connected += 1;
    }
  }
  const isBoundary = connected > 0 && connected < stepCount;
  setOutlinePixel(index, isBoundary);
}

function updateOutlineForIndices(indicesSet) {
  if (!indicesSet || !indicesSet.size) {
    return;
  }
  const width = imgWidth | 0;
  const height = imgHeight | 0;
  const planeStride = width * height;
  // Expand the update set by a 1-pixel halo to avoid leaving stale
  // pixels along stair-step edges where connectivity flips at neighbors.
  const expanded = new Set();
  const push = (i) => { if (i >= 0 && i < planeStride) expanded.add(i | 0); };
  indicesSet.forEach((idx) => {
    idx = idx | 0;
    if (idx < 0 || idx >= planeStride) return;
    const x = idx % width;
    const y = (idx / width) | 0;
    for (let dy = -1; dy <= 1; dy += 1) {
      for (let dx = -1; dx <= 1; dx += 1) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        push(ny * width + nx);
      }
    }
  });
  let changed = false;
  expanded.forEach((idx) => {
    const before = outlineState[idx];
    updateOutlineForIndex(idx);
    if (outlineState[idx] !== before) changed = true;
  });
  if (changed) {
    if (isWebglPipelineActive()) {
      const rectIndices = Array.from(expanded);
      markOutlineIndicesDirty(rectIndices);
    } else {
      redrawMaskCanvas();
    }
  }
}

function rebuildOutlineFromAffinity() {
  clearOutline();
  if (!affinityGraphInfo || !affinityGraphInfo.values) {
    return;
  }
  for (let i = 0; i < maskValues.length; i += 1) {
    updateOutlineForIndex(i);
  }
  // After rebuilding outline bitmap, refresh mask rendering
  if (isWebglPipelineActive()) {
    markOutlineTextureFullDirty();
  } else {
    redrawMaskCanvas();
  }
}

function updateAffinityGraphForIndices(indices) {
  const needsAffinity = showAffinityGraph || affinitySegEnabled || outlinesVisible;
  if (!needsAffinity) {
    affinityGraphNeedsLocalRebuild = true;
    return;
  }
  if (!indices || !indices.length) {
    rebuildLocalAffinityGraph();
    return;
  }
  const updateStart = typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now();
  debugAffinity(`[affinity] incremental update start (indices=${indices.length})`);
  if (!affinityGraphInfo || !affinityGraphInfo.values || !affinityGraphInfo.stepCount) {
    // Initialize the local affinity graph from the current mask so we can incrementally update it
    rebuildLocalAffinityGraph();
    if (!affinityGraphInfo || !affinityGraphInfo.values || !affinityGraphInfo.stepCount) {
      return;
    }
  }
  const info = affinityGraphInfo;
  // Use maskValues directly - this is the current editing state
  const sourceMask = maskValues;
  if (!sourceMask || sourceMask.length === 0) {
    return;
  }
  if (affinityLinesWanted() && !info.segments) {
    buildAffinityGraphSegments();
    if (!info.segments) {
      return;
    }
  }
  const width = info.width;
  const height = info.height;
  const stepCount = info.stepCount;
  if (width <= 0 || height <= 0 || stepCount <= 0) {
    return;
  }
  ensureWebglOverlayReady();
  const planeStride = width * height;
  if (indices.length === planeStride) {
    let sequential = true;
    for (let i = 0; i < planeStride; i += 1) {
      if ((indices[i] | 0) !== i) {
        sequential = false;
        break;
      }
    }
    if (sequential) {
      rebuildLocalAffinityGraph();
      return;
    }
  }
  ensureAffinityTouchedStorage(planeStride);
  let stamp = affinityTouchedStamp++;
  if (stamp === 0xffffffff) {
    affinityTouchedMask.fill(0);
    stamp = 1;
    affinityTouchedStamp = 2;
  }
  const touchedMask = affinityTouchedMask;
  const touchedList = affinityTouchedList;
  let touchedCount = 0;
  const pushIndex = (idx) => {
    if (idx < 0 || idx >= planeStride) return;
    if (touchedMask[idx] === stamp) return;
    touchedMask[idx] = stamp;
    touchedList[touchedCount++] = idx;
  };
  for (let i = 0; i < indices.length; i += 1) {
    const baseIndex = Number(indices[i]) | 0;
    if (baseIndex < 0 || baseIndex >= planeStride) continue;
    pushIndex(baseIndex);
    const x = baseIndex % width;
    const y = (baseIndex / width) | 0;
    for (let s = 0; s < stepCount; s += 1) {
      const [dyRaw, dxRaw] = affinitySteps[s];
      const dx = dxRaw | 0;
      const dy = dyRaw | 0;
      const nx = x + dx;
      const ny = y + dy;
      if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
        pushIndex(ny * width + nx);
      }
      const px = x - dx;
      const py = y - dy;
      if (px >= 0 && px < width && py >= 0 && py < height) {
        pushIndex(py * width + px);
      }
    }
  }
  if (touchedCount === 0) {
    return;
  }
  const { values } = info;
  const segments = affinityLinesWanted() ? info.segments : null;
  if (!affinityLinesWanted() && info.segments) refreshAffinityGraphSegments();   // out of date from here on
  let outlineChanged = false;
  for (let listIdx = 0; listIdx < touchedCount; listIdx += 1) {
    const index = touchedList[listIdx];
    const label = (sourceMask[index] | 0);
    const x = index % width;
    const y = (index / width) | 0;
    for (let s = 0; s < stepCount; s += 1) {
      const [dyRaw, dxRaw] = affinitySteps[s];
      const dx = dxRaw | 0;
      const dy = dyRaw | 0;
      const nx = x + dx;
      const ny = y + dy;
      const planeOffset = s * planeStride + index;
      let value = 0;
      let neighborIndex = -1;
      if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
        neighborIndex = ny * width + nx;
        const neighborRaw = (sourceMask[neighborIndex] | 0);
        if (label > 0 && neighborRaw > 0 && neighborRaw === label) {
          value = 1;
        }
      }
      values[planeOffset] = value;
      // Maintain symmetric edge in the opposite step direction
      if (neighborIndex >= 0) {
        const oppIdx = affinityOppositeSteps[s] | 0;
        if (oppIdx >= 0) {
          values[oppIdx * planeStride + neighborIndex] = value;
        }
      }
      const segment = segments ? segments[s] : null;
      if (segment) {
        if (!segment.rgba) segment.rgba = parseCssColorToRgba(segment.color, AFFINITY_LINE_ALPHA);
        if (!segment.indices) segment.indices = new Set();
        if (neighborIndex >= 0) {
          const cx1 = x + 0.5;
          const cy1 = y + 0.5;
          const cx2 = (x + (dx | 0)) + 0.5;
          const cy2 = (y + (dy | 0)) + 0.5;
          if (value) {
            segment.indices.add(index);
          } else {
            segment.indices.delete(index);
          }
          if (webglOverlay && webglOverlay.enabled && LIVE_AFFINITY_OVERLAY_UPDATES) {
            if (!segment.slots) segment.slots = new Map();
            let slot = segment.slots.get(index);
            if (value) {
              if (slot === undefined) {
                slot = overlayAllocSlot();
                segment.slots.set(index, slot);
              }
              overlayWriteSlotPosition(slot, [cx1, cy1, cx2, cy2]);
              overlaySetSlotVisibility(slot, segment.rgba, true);
            } else if (slot !== undefined) {
              overlaySetSlotVisibility(slot, segment.rgba, false);
            }
          }
        }
      }
      // Mirror segment for the opposite step direction
      const oppIdx = affinityOppositeSteps[s] | 0;
      if (neighborIndex >= 0 && oppIdx >= 0) {
        const oppSegment = segments ? segments[oppIdx] : null;
        if (oppSegment) {
          if (!oppSegment.rgba) oppSegment.rgba = parseCssColorToRgba(oppSegment.color, AFFINITY_LINE_ALPHA);
          if (!oppSegment.indices) oppSegment.indices = new Set();
          const cx1o = (x + (dx | 0)) + 0.5;
          const cy1o = (y + (dy | 0)) + 0.5;
          const cx2o = x + 0.5;
          const cy2o = y + 0.5;
          if (value) {
            oppSegment.indices.add(neighborIndex);
          } else {
            oppSegment.indices.delete(neighborIndex);
          }
          if (webglOverlay && webglOverlay.enabled && LIVE_AFFINITY_OVERLAY_UPDATES) {
            if (!oppSegment.slots) oppSegment.slots = new Map();
            let slot2 = oppSegment.slots.get(neighborIndex);
            if (value) {
              if (slot2 === undefined) {
                slot2 = overlayAllocSlot();
                oppSegment.slots.set(neighborIndex, slot2);
              }
              overlayWriteSlotPosition(slot2, [cx1o, cy1o, cx2o, cy2o]);
              overlaySetSlotVisibility(slot2, oppSegment.rgba, true);
            } else if (slot2 !== undefined) {
              overlaySetSlotVisibility(slot2, oppSegment.rgba, false);
            }
          }
        }
      }
    }
  }
  // Recompute outline state for the touched region to avoid stale pixels
  // along stair-step edges and ensure outline stays in sync with mask writes.
  if (touchedCount > 0) {
    const indicesSet = new Set();
    for (let i = 0; i < touchedCount; i += 1) {
      indicesSet.add(touchedList[i]);
    }
    updateOutlineForIndices(indicesSet);
  }
  affinityGraphNeedsLocalRebuild = false;
  // Mark as locally modified since we've updated the affinity data
  affinityGraphSource = 'local';
  for (let listIdx = 0; listIdx < touchedCount; listIdx += 1) {
    const idx = touchedList[listIdx];
    const before = outlineState[idx];
    updateOutlineForIndex(idx);
    if (outlineState[idx] !== before) {
      outlineChanged = true;
    }
  }
  if (outlineChanged) {
    const slice = touchedList.subarray(0, touchedCount);
    if (isWebglPipelineActive()) {
      markOutlineIndicesDirty(slice);
    } else {
      redrawMaskCanvas();
    }
  }
  // Force affinity graph persistence to use the latest edited graph (always clear saved payload on edit)
  savedAffinityGraphPayload = null;
  scheduleStateSave();
  if (showAffinityGraph && (!webglOverlay || !webglOverlay.enabled || !LIVE_AFFINITY_OVERLAY_UPDATES)) {
    markAffinityGeometryDirty();
  }
  const updateEnd = typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now();
  DEBUG_COUNTERS.affinityUpdateLastMs = updateEnd - updateStart;
  if (DEBUG_AFFINITY) {
    debugAffinity(`[affinity] incremental update complete (touched=${touchedCount}, outlineChanged=${outlineChanged}, ${Math.round(updateEnd - updateStart)}ms)`);
  }
}
function markAffinityGraphStale() {
  affinityGraphInfo = null;
  affinityGraphNeedsLocalRebuild = true;
  affinityGraphSource = 'local';
  markAffinityGeometryDirty();
}

function shouldLogDraw() {
  if (drawLogCount < 20) {
    drawLogCount += 1;
    return true;
  }
  drawLogCount += 1;
  return drawLogCount % 50 === 0;
}

function applyViewTransform(context, { includeDpr = false } = {}) {
  const L = viewLinear();
  const scaleFactor = viewState.scale * (includeDpr ? dpr : 1);
  const tx = viewState.offsetX * (includeDpr ? dpr : 1);
  const ty = viewState.offsetY * (includeDpr ? dpr : 1);
  context.setTransform(
    scaleFactor * L[0],
    scaleFactor * L[1],
    scaleFactor * L[2],
    scaleFactor * L[3],
    tx,
    ty,
  );
}

function setOffsetForImagePoint(imagePoint, canvasPoint) {
  const L = viewLinear();
  const scaledX = imagePoint.x * viewState.scale;
  const scaledY = imagePoint.y * viewState.scale;
  const rotatedX = L[0] * scaledX + L[2] * scaledY;
  const rotatedY = L[1] * scaledX + L[3] * scaledY;
  viewState.offsetX = canvasPoint.x - rotatedX;
  viewState.offsetY = canvasPoint.y - rotatedY;
  viewStateDirty = true;
}

function normalizeAngleDelta(delta) {
  if (!Number.isFinite(delta)) {
    return 0;
  }
  return Math.atan2(Math.sin(delta), Math.cos(delta));
}


function rotateView(deltaRadians) {
  if (!Number.isFinite(deltaRadians) || deltaRadians === 0) {
    return;
  }
  if (!canvas) {
    return;
  }
  if (!Number.isFinite(imgWidth) || !Number.isFinite(imgHeight) || imgWidth <= 0 || imgHeight <= 0) {
    return;
  }
  const rect = getCanvasRect();
  if (!rect || rect.width <= 0 || rect.height <= 0) {
    return;
  }
  const imageCenter = {
    x: imgWidth / 2,
    y: imgHeight / 2,
  };
  const anchorScreen = imageToScreen(imageCenter);
  viewState.rotation = normalizeAngle(viewState.rotation + deltaRadians);
  log('rotate view delta=' + (deltaRadians * RAD_TO_DEG).toFixed(1) + ' deg, now ' + (viewState.rotation * RAD_TO_DEG).toFixed(1) + ' deg');
  setOffsetForImagePoint(imageCenter, anchorScreen);
  userAdjustedScale = true;
  autoFitPending = false;
  viewStateRestored = false;
  draw();
  drawBrushPreview(getHoverPoint());
  viewStateDirty = true;
  scheduleStateSave();
}

function scheduleDraw(options = {}) {
  if (shuttingDown) {
    return;
  }
  const opts = options || {};
  const immediate = Boolean(opts.immediate);
  if (immediate) {
    if (drawRequestHandle && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(drawRequestHandle);
    }
    drawRequestHandle = 0;
    drawRequestPending = false;
    draw();
    return;
  }
  if (drawRequestPending) {
    return;
  }
  if (typeof requestAnimationFrame !== 'function') {
    draw();
    return;
  }
  drawRequestPending = true;
  drawRequestHandle = requestAnimationFrame(() => {
    drawRequestPending = false;
    drawRequestHandle = 0;
    draw();
  });
}

const AFFINITY_UPDATE_BATCH_SIZE = 24000;
const AFFINITY_UPDATE_MAX_CHUNKS_PER_TICK = 3;
const affinityUpdateQueue = [];
let affinityBatchScheduled = false;
let affinityBatchHandle = null;
let affinityBatchQueuedTotal = 0;
let affinityBatchProcessedTotal = 0;
let affinityBatchChunkCounter = 0;
const idleScheduler = typeof requestIdleCallback === 'function'
  ? {
    request: (cb) => requestIdleCallback(cb, { timeout: 32 }),
    cancel: (handle) => cancelIdleCallback(handle),
  }
  : {
    request: (cb) => setTimeout(() => cb({ didTimeout: true, timeRemaining: () => 0 }), 16),
    cancel: (handle) => clearTimeout(handle),
  };

function enqueueAffinityIndexBatch(source, length) {
  if (!source || typeof length !== 'number') {
    return;
  }
  const total = Math.max(0, Math.min(source.length, length | 0));
  if (total === 0) {
    return;
  }
  const view = total === source.length ? source : source.subarray(0, total);
  if (total <= AFFINITY_UPDATE_BATCH_SIZE) {
    affinityUpdateQueue.push(view.subarray(0, total));
  } else {
    for (let offset = 0; offset < total; offset += AFFINITY_UPDATE_BATCH_SIZE) {
      const end = Math.min(total, offset + AFFINITY_UPDATE_BATCH_SIZE);
      affinityUpdateQueue.push(view.subarray(offset, end));
    }
  }
  affinityBatchQueuedTotal += total;
  debugAffinity(`[affinity] queued ${total} indices (${affinityUpdateQueue.length} chunks pending, total ${affinityBatchQueuedTotal})`);
  if (!affinityBatchScheduled) {
    affinityBatchScheduled = true;
    scheduleAffinityBatch();
  }
}

function scheduleAffinityBatch() {
  debugAffinity('[affinity] scheduling batch processing');
  affinityBatchHandle = idleScheduler.request(processAffinityBatch);
}

function resetAffinityUpdateQueue() {
  affinityUpdateQueue.length = 0;
  if (affinityBatchScheduled && affinityBatchHandle !== null) {
    idleScheduler.cancel(affinityBatchHandle);
  }
  affinityBatchHandle = null;
  affinityBatchScheduled = false;
  affinityBatchQueuedTotal = 0;
  affinityBatchProcessedTotal = 0;
  affinityBatchChunkCounter = 0;
}

function processAffinityBatch(deadline) {
  let processed = 0;
  const allowMore = () => {
    if (!deadline || typeof deadline.timeRemaining !== 'function') {
      return processed < AFFINITY_UPDATE_MAX_CHUNKS_PER_TICK;
    }
    return deadline.timeRemaining() > 1 || deadline.didTimeout || processed < AFFINITY_UPDATE_MAX_CHUNKS_PER_TICK;
  };
  while (affinityUpdateQueue.length && allowMore()) {
    const chunk = affinityUpdateQueue.shift();
    try {
      updateAffinityGraphForIndices(chunk);
    } catch (err) {
      console.warn('incremental affinity update failed', err);
    }
    affinityBatchProcessedTotal += chunk.length;
    affinityBatchChunkCounter += 1;
    debugAffinity(`[affinity] processed chunk ${affinityBatchChunkCounter} (${chunk.length} indices, remaining chunks ${affinityUpdateQueue.length})`);
    processed += 1;
  }
  if (affinityUpdateQueue.length) {
    scheduleAffinityBatch();
  } else {
    affinityBatchScheduled = false;
    affinityBatchHandle = null;
    debugAffinity(`[affinity] batch complete (processed ${affinityBatchProcessedTotal}/${affinityBatchQueuedTotal} indices across ${affinityBatchChunkCounter} chunks)`);
    scheduleDraw();
    drawBrushPreview(getHoverPoint());
  }
}

let affinityTouchedMask = null;
let affinityTouchedStamp = 1;
let affinityTouchedList = new Uint32Array(0);

function ensureAffinityTouchedStorage(length) {
  if (!affinityTouchedMask || affinityTouchedMask.length !== length) {
    affinityTouchedMask = new Uint32Array(length);
    affinityTouchedStamp = 1;
  }
  if (!affinityTouchedList || affinityTouchedList.length < length) {
    affinityTouchedList = new Uint32Array(length);
  }
}

function draw() {
  DEBUG_COUNTERS.draw += 1;
  if (shuttingDown) {
    return;
  }
  const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
  updateFps(now);
  lastDrawCompletedAt = now;
  syncAffinityToggle();
  if (shouldLogDraw()) {
    log('draw start scale=' + viewState.scale.toFixed(3) + ' offset=' + viewState.offsetX.toFixed(1) + ',' + viewState.offsetY.toFixed(1));
  }
  if (isWebglPipelineActive()) {
    // CRITICAL: Must update palette texture before drawing if dirty (e.g., after segmentation or mode change)
    updatePaletteTextureIfNeeded();
    if (needsMaskRedraw) {
      flushMaskTextureUpdates();
      needsMaskRedraw = false;
    }
    drawWebglFrame();
    if (!isPanning) {
      drawBrushPreview(getHoverPoint());
    }
    if (!loggedPixelSample && canvas.width > 0 && canvas.height > 0) {
      loggedPixelSample = true;
      hideLoadingOverlay();
    }
    return;
  }
  if (webglPipelineRequested) {
    if (!webglPipelineReady) {
      return;
    }
  }
  if (!webglUnavailableNotified) {
    webglUnavailableNotified = true;
    console.error('WebGL2 pipeline unavailable; viewer requires WebGL2.');
    setLoadingOverlay('WebGL2 rendering unavailable. Please enable WebGL2 support and reload.', true);
  }
}


// The palette needs one color per group.
function growNColorPalette(groupCount) {
  const palette = ensureNColorPaletteLength(groupCount);
  if (palette.length !== nColorPaletteColors.length) {
    setNColorPaletteColors(palette, { render: true, schedule: false });
  }
}

// Turn N-color on: color the cells in maskValues, keep their labels in
// nColorInstanceMask, and put the groups in their place. Resolves to whether
// N-color is on.
async function showNColorGroups() {
  let labels;
  let found;
  try {
    do {
      labels = new Uint32Array(maskValues);
      found = await ViewerNColor.color(labels, imgWidth, imgHeight);
      if (nColorActive) return true;  // an earlier call finished first
      // color again if the mask was edited or replaced in the meantime
    } while (labels.length !== maskValues.length || labels.some((label, i) => label !== maskValues[i]));
  } catch (err) {
    console.warn('[ncolor] coloring failed:', err);
    return false;
  }
  nColorInstanceMask = labels;
  growNColorPalette(found.n);
  maskValues.set(found.colors);
  maskHasNonZero = found.n > 0;
  nColorValues = null;
  nColorActive = true;
  if (savedAffinityGraphPayload && savedAffinityGraphPayload.encoded) {
    applyAffinityGraphPayload(savedAffinityGraphPayload);
  }
  clearColorCaches();
  markPaletteDirty();
  if (isWebglPipelineActive()) {
    markMaskTextureFullDirty();
    markOutlineTextureFullDirty();
  } else {
    redrawMaskCanvas();
  }
  // Do not modify the affinity graph when toggling N-color
  draw();
  return true;
}

async function relabelFromAffinity() {
  const hasPywebview = Boolean(window.pywebview && window.pywebview.api && (window.pywebview.api.relabel_from_affinity));
  const canHttp = typeof fetch === 'function';
  if (!hasPywebview && !canHttp) return false;
  log(`[ncolor] relabel_from_affinity start hasPywebview=${hasPywebview} canHttp=${canHttp} source=${affinityGraphSource}`);
  try {
    // CRITICAL: When in N-color mode, maskValues contains N-color group IDs (1,2,3,4), NOT instance labels.
    // We must send the saved instance mask (nColorInstanceMask) so the backend can properly relabel using affinity.
    const sourceMask = (nColorActive && nColorInstanceMask && nColorInstanceMask.length === maskValues.length)
      ? nColorInstanceMask
      : maskValues;
    // View, not deep copy (issue #6).
    const bytes = new Uint8Array(sourceMask.buffer, sourceMask.byteOffset, sourceMask.byteLength);
    const b64 = base64FromUint8(bytes);
    // Attach current affinity graph (required); prefer remote graph when available
    let graphPayload = null;
    if (affinityGraphSource === 'remote' && affinityGraphInfo && affinityGraphInfo.values) {
      graphPayload = {
        width: affinityGraphInfo.width,
        height: affinityGraphInfo.height,
        steps: affinitySteps.map((p) => [p[0] | 0, p[1] | 0]),
        encoded: base64FromUint8(affinityGraphInfo.values),
      };
    } else if (savedAffinityGraphPayload && savedAffinityGraphPayload.encoded) {
      graphPayload = savedAffinityGraphPayload;
    } else if (affinityGraphInfo && affinityGraphInfo.values && affinityGraphInfo.stepCount) {
      graphPayload = {
        width: affinityGraphInfo.width,
        height: affinityGraphInfo.height,
        steps: affinitySteps.map((p) => [p[0] | 0, p[1] | 0]),
        encoded: base64FromUint8(affinityGraphInfo.values),
      };
    }
    if (!graphPayload || !graphPayload.encoded) {
      console.warn('No affinity graph available for relabel_from_affinity');
      log(`[ncolor] relabel_from_affinity missing graph values=${affinityGraphInfo && affinityGraphInfo.values ? affinityGraphInfo.values.length : 0} stepCount=${affinityGraphInfo ? affinityGraphInfo.stepCount : 0}`);
      return false;
    }
    const affinityGraph = {
      width: Number(graphPayload.width) || imgWidth,
      height: Number(graphPayload.height) || imgHeight,
      steps: Array.isArray(graphPayload.steps) ? graphPayload.steps : affinitySteps.map((p) => [p[0] | 0, p[1] | 0]),
      encoded: graphPayload.encoded,
    };
    const payload = { mask: b64, width: imgWidth, height: imgHeight, affinityGraph };
    if (hasPywebview) {
      const result = await window.pywebview.api.relabel_from_affinity(payload);
      if (result && result.error) {
        log(`[ncolor] relabel_from_affinity error (pywebview): ${result.error}`);
        return false;
      }
      if (result && result.mask) {
        applySegmentationMask(result, { forceInstanceMask: true });
        log('Applied relabel_from_affinity from backend (pywebview).');
        return true;
      }
      log(`[ncolor] relabel_from_affinity missing mask (pywebview); keys=${result ? Object.keys(result) : 'none'}`);
    }
    if (canHttp) {
      const res = await fetch('/api/relabel_from_affinity', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const result = await res.json();
        if (result && result.error) {
          log(`[ncolor] relabel_from_affinity error (HTTP): ${result.error}`);
          return false;
        }
        if (result && result.mask) {
          applySegmentationMask(result, { forceInstanceMask: true });
          log('Applied relabel_from_affinity from backend (HTTP).');
          return true;
        }
        log(`[ncolor] relabel_from_affinity missing mask (HTTP); keys=${result ? Object.keys(result) : 'none'}`);
      } else {
        log(`[ncolor] relabel_from_affinity HTTP status ${res.status}`);
      }
    }
  } catch (err) {
    console.warn('relabel_from_affinity call failed', err);
  }
  return false;
}

function drawAffinityGraphOverlay() {
  if (!ctx || !showAffinityGraph || !affinityGraphInfo || !affinityGraphInfo.values) {
    return;
  }
  const alpha = computeAffinityAlpha();
  if (alpha <= 0) {
    return;
  }
  if (!affinityGraphInfo.segments) {
    buildAffinityGraphSegments();
  }
  const segments = affinityGraphInfo.segments;
  if (!segments) {
    return;
  }
  ctx.save();
  applyViewTransform(ctx, { includeDpr: true });
  ctx.globalAlpha = alpha;
  ctx.lineWidth = 1;
  ctx.strokeStyle = AFFINITY_OVERLAY_COLOR;
  ctx.beginPath();
  for (let i = 0; i < segments.length; i += 1) {
    const seg = segments[i];
    const indices = seg && seg.indices;
    if (!seg || !indices || indices.size === 0) continue;
    const [dyRaw, dxRaw] = affinitySteps[i];
    const dx = dxRaw | 0;
    const dy = dyRaw | 0;
    for (const index of indices) {
      const x = index % affinityGraphInfo.width;
      const y = (index / affinityGraphInfo.width) | 0;
      const cx1 = x + 0.5;
      const cy1 = y + 0.5;
      const cx2 = x + dx + 0.5;
      const cy2 = y + dy + 0.5;
      ctx.moveTo(cx1, cy1);
      ctx.lineTo(cx2, cy2);
    }
  }
  ctx.stroke();
  ctx.restore();
}

// Change the view's orientation in place: the image center stays where it is on
// screen, the zoom is kept.
function setViewOrientation(rotation, transposed) {
  if (!canvas || !Number.isFinite(imgWidth) || !Number.isFinite(imgHeight) || imgWidth <= 0 || imgHeight <= 0) {
    return;
  }
  const imageCenter = { x: imgWidth / 2, y: imgHeight / 2 };
  const anchorScreen = imageToScreen(imageCenter);
  viewState.rotation = normalizeAngle(rotation);
  viewState.transposed = !!transposed;
  setOffsetForImagePoint(imageCenter, anchorScreen);
  userAdjustedScale = true;
  autoFitPending = false;
  viewStateRestored = false;
  draw();
  drawBrushPreview(getHoverPoint());
  viewStateDirty = true;
  scheduleStateSave();
}
// Transpose: swap the image's x and y (a mirror across its diagonal), keeping the
// current rotation on screen.
function transposeView() {
  setViewOrientation(viewState.rotation, !viewState.transposed);
}
// Back to the stock orientation: no rotation, not transposed (the zoom and the
// image center stay).
function resetViewOrientation() {
  setViewOrientation(0, false);
}

function getPointerPosition(evt) {
  const rect = getCanvasRect();
  return {
    x: evt.clientX - rect.left,
    y: evt.clientY - rect.top,
  };
}

function screenToImage(point) {
  const L = viewLinear();
  const det = L[0] * L[3] - L[2] * L[1];   // (+1 rotated, -1 transposed)
  const scale = (viewState.scale || 1) * det;
  const dx = point.x - viewState.offsetX;
  const dy = point.y - viewState.offsetY;
  const localX = (L[3] * dx - L[2] * dy) / scale;
  const localY = (-L[1] * dx + L[0] * dy) / scale;
  return {
    x: localX,
    y: localY,
  };
}

function imageToScreen(point) {
  const L = viewLinear();
  const scaledX = point.x * viewState.scale;
  const scaledY = point.y * viewState.scale;
  const rotatedX = L[0] * scaledX + L[2] * scaledY;
  const rotatedY = L[1] * scaledX + L[3] * scaledY;
  return {
    x: rotatedX + viewState.offsetX,
    y: rotatedY + viewState.offsetY,
  };
}


function showDebugFillOverlay(rect) {
  if (!debugFillOverlay || !rect) {
    return;
  }
  const topLeft = imageToScreen({ x: rect.x, y: rect.y });
  const bottomRight = imageToScreen({ x: rect.x + rect.width, y: rect.y + rect.height });
  const width = Math.max(1, bottomRight.x - topLeft.x);
  const height = Math.max(1, bottomRight.y - topLeft.y);
  debugFillOverlay.style.display = 'block';
  debugFillOverlay.style.opacity = '1';
  debugFillOverlay.style.transform = `translate(${topLeft.x}px, ${topLeft.y}px)`;
  debugFillOverlay.style.width = `${width}px`;
  debugFillOverlay.style.height = `${height}px`;
  if (debugFillOverlayHideTimer) {
    clearTimeout(debugFillOverlayHideTimer);
  }
  debugFillOverlayHideTimer = setTimeout(() => {
    debugFillOverlay.style.opacity = '0';
    debugFillOverlayHideTimer = setTimeout(() => {
      if (debugFillOverlay) {
        debugFillOverlay.style.display = 'none';
      }
    }, 220);
  }, 150);
}

function resolveGestureOrigin(evt) {
  if (!canvas) {
    return { x: 0, y: 0 };
  }
  const rect = getCanvasRect();
  let x = typeof evt.clientX === 'number'
    ? evt.clientX - rect.left
    : Number.NaN;
  let y = typeof evt.clientY === 'number'
    ? evt.clientY - rect.top
    : Number.NaN;
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    x = rect.width / 2;
    y = rect.height / 2;
  }
  return { x, y };
}

function resizeCanvas() {
  if (shuttingDown) {
    return;
  }
  const v = getViewportSize();
  const viewerRect = viewer ? viewer.getBoundingClientRect() : null;
  if (v.width <= 0 || v.height <= 0) {
    if (viewerRect) {
      log('resize skipped: viewer size ' + viewerRect.width.toFixed(1) + 'x' + viewerRect.height.toFixed(1));
    }
    if (!shuttingDown) {
      requestAnimationFrame(resizeCanvas);
    }
    return;
  }
  const renderWidth = Math.max(1, v.width);
  canvas.width = Math.max(1, Math.round(renderWidth * dpr));
  canvas.height = Math.max(1, Math.round(v.height * dpr));
  canvas.style.width = renderWidth + 'px';
  canvas.style.height = v.height + 'px';
  canvas.style.transform = '';
  resizeWebglOverlay();
  resizePointsOverlay();
  resizeVectorOverlay();
  resizePreviewCanvas();
  // Skip fit/recenter if viewState was restored from saved state
  // viewStateRestored stays true until user explicitly resets view
  if (!viewStateRestored && !fitViewToWindow(v)) {
    recenterView(v);
  }
  draw();
  drawBrushPreview(getHoverPoint());
}

function recenterView(bounds) {
  const metrics = bounds && typeof bounds.width === 'number'
    ? bounds
    : getViewportSize();
  const visibleWidth = metrics.visibleWidth || Math.max(1, metrics.width - (metrics.leftInset || 0));
  const height = metrics.height || 0;
  const leftInset = metrics.leftInset || getLeftPanelWidthPx();
  const imageCenter = { x: imgWidth / 2, y: imgHeight / 2 };
  const target = { x: leftInset + (visibleWidth / 2), y: height / 2 };
  setOffsetForImagePoint(imageCenter, target);
  log('recenter to ' + viewState.offsetX.toFixed(1) + ',' + viewState.offsetY.toFixed(1));
}

function fitViewToWindow(bounds) {
  if (!viewer) {
    return false;
  }
  if (userAdjustedScale && !autoFitPending) {
    return false;
  }
  const metrics = bounds && typeof bounds.width === 'number'
    ? bounds
    : getViewportSize();
  const visibleWidth = metrics.visibleWidth || Math.max(1, metrics.width - (metrics.leftInset || 0));
  if (visibleWidth <= 0 || metrics.height <= 0 || imgWidth === 0 || imgHeight === 0) {
    return false;
  }
  const marginPx = 2; // ensure fully visible by a small pixel margin
  // Fit based on the unobstructed viewport width (excluding the left tool rail)
  const scaleX = Math.max(0.0001, (visibleWidth - marginPx) / imgWidth);
  const scaleY = Math.max(0.0001, (metrics.height - marginPx) / imgHeight);
  const nextScale = Math.max(0.0001, Math.min(scaleX, scaleY));
  if (!Number.isFinite(nextScale) || nextScale <= 0) {
    return false;
  }
  viewState.scale = nextScale;
  viewState.rotation = 0;
  viewState.transposed = false;
  autoFitPending = false;
  recenterView(metrics);
  return true;
}

function resetView() {
  const metrics = getViewportSize();
  autoFitPending = true;
  userAdjustedScale = false;
  viewStateRestored = false;
  viewState.rotation = 0;
  viewState.transposed = false;
  if (!fitViewToWindow(metrics)) {
    viewState.rotation = 0;
    recenterView(metrics);
  }
  draw();
  updateHoverInfo(getHoverPoint() || null);
  renderHoverPreview();
  viewStateDirty = true;
  scheduleStateSave();
}

function clampGammaValue(value) {
  if (Number.isNaN(value)) {
    return currentGamma;
  }
  return Math.min(MAX_GAMMA, Math.max(MIN_GAMMA, value));
}

function updateGammaLabel() {
  if (gammaValue) {
    gammaValue.textContent = 'Gamma: ' + currentGamma.toFixed(2);
  }
}

function syncGammaControls() {
  if (gammaSlider) {
    const sliderValue = Math.round(currentGamma * 100);
    gammaSlider.value = String(Math.min(600, Math.max(10, sliderValue)));
    updateNativeRangeFill(gammaSlider);
    refreshSlider('gamma');
  }
  if (gammaInput) {
    gammaInput.value = currentGamma.toFixed(2);
  }
  updateGammaLabel();
}

const HIST_CURVE_WIDTH = 2.75;   // the transfer curve's stroke (CSS px), the colormap icon's too

// The colormap icon: the display curve over [0, 1] (value^gamma, falling when the
// image is inverted) over a grid colored by the colormap along the output axis:
// a vertical gradient clipped to the grid lines. With the transparent low end
// (alpha) on, the colors' opacity follows the colormap's lightness exactly as the
// image's does (HdrColormap.transparentAlpha).
const CMAP_ICON_GRID = [7.5, 12, 16.5];         // grid line positions (both axes)
const CMAP_ICON_GRID_WIDTH = 1.4;
const CMAP_ICON_GAP = 0.75;                     // clear space each side of the curve
// The grid as a clip path of round-capped lines (capsules). Every capsule winds
// clockwise, so where lines cross they add up under the nonzero rule.
function cmapIconGridClip() {
  const r = CMAP_ICON_GRID_WIDTH / 2, caps = [];
  const f = (v) => +v.toFixed(3);
  for (const p of CMAP_ICON_GRID) {
    caps.push(`M${f(p - r)} ${f(3 + r)}A${r} ${r} 0 0 1 ${f(p + r)} ${f(3 + r)}V${f(21 - r)}A${r} ${r} 0 0 1 ${f(p - r)} ${f(21 - r)}Z`);
    caps.push(`M${f(3 + r)} ${f(p - r)}H${f(21 - r)}A${r} ${r} 0 0 1 ${f(21 - r)} ${f(p + r)}H${f(3 + r)}A${r} ${r} 0 0 1 ${f(3 + r)} ${f(p - r)}Z`);
  }
  return `path("${caps.join(' ')}")`;
}
// The cutout: a mask that is opaque everywhere but a smooth band along the curve
// (the curve's width plus CMAP_ICON_GAP each side), so the grid stops short of the
// curve with edges that follow it.
function cmapIconCutoutMask(d) {
  const w = HIST_CURVE_WIDTH + 2 * CMAP_ICON_GAP;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><defs><mask id="m">`
    + `<rect width="24" height="24" fill="white"/><path d="${d}" fill="none" stroke="black" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`
    + `</mask></defs><rect width="24" height="24" fill="white" mask="url(#m)"/></svg>`;
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
}
// The colormap as the image shows it at display value v (0..1): an rgb (0..255)
// and an opacity (alpha: the transparent low end's ramp, or null). On the light
// theme the colormap is reversed and its opacity follows the value, like the
// image (HdrColormap.onLightLut), so the icon and histogram curve read the same.
function imageDisplayColor(v, alpha) {
  const light = effectiveTheme() === 'light';
  const u = light ? 1 - v : v;
  const c = (ViewerColormap.getColormapColorAtT && ViewerColormap.getColormapColorAtT(u, imageColormap)) || [255 * u, 255 * u, 255 * u];
  let a = alpha ? alpha[Math.round(v * (alpha.length - 1))] : 1;
  if (light) a *= v;
  return [c, a];
}
function updateCmapIconCurve() {
  const curve = document.getElementById('imageCmapIconCurve');
  const grid = document.getElementById('imageCmapIconPill');
  if (!curve) return;
  const g = currentGamma > 0 ? currentGamma : 1;
  let inv = false;
  try { inv = imageInverted; } catch (e) { /* (declared further down: not set yet) */ }
  const out = (t) => Math.pow(inv ? 1 - t : t, g);
  const pts = [];
  for (let i = 0; i <= 48; i += 1) {
    const t = i / 48;
    pts.push([3 + 18 * t, 21 - 18 * out(t)]);
  }
  const d = 'M' + pts.map(([x, y]) => `${x.toFixed(2)} ${y.toFixed(2)}`).join(' L');
  curve.setAttribute('d', d);
  curve.setAttribute('stroke-width', String(HIST_CURVE_WIDTH));   // (the icon is 24 px for 24 units: the histogram's width)
  if (!grid) return;
  grid.style.setProperty('--cmap-icon-clip', cmapIconGridClip());
  grid.style.setProperty('--cmap-icon-mask', cmapIconCutoutMask(d));
  if (ViewerColormap.getColormapColorAtT) {
    // output 0 at y = 21 (the grid's bottom), 1 at y = 3: in the 24 px box, 12.5% to 87.5%
    const transparent = !!(window.OcdHdrUI && OcdHdrUI.transparent);
    const alpha = transparent && window.HdrColormap && HdrColormap.transparentAlpha ? HdrColormap.transparentAlpha(imageColormap) : null;
    const n = 32, stops = [];
    for (let i = 0; i <= n; i += 1) {
      const v = i / n;
      const [c, a] = imageDisplayColor(v, alpha);
      stops.push(`rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${a.toFixed(3)}) ${(12.5 + 75 * v).toFixed(2)}%`);
    }
    grid.style.setProperty('--cmap-icon-gradient', `linear-gradient(to top, ${stops.join(', ')})`);
  }
}

function setGamma(gamma, { emit = true } = {}) {
  currentGamma = clampGammaValue(gamma);
  syncGammaControls();
  updateCmapIconCurve();
  // The HDR layer applies gamma in its shader (it samples the raw image), so it
  // needs the new value too — the native SDR path bakes gamma into the texture.
  if (window.OcdHdr && OcdHdr.setGamma) OcdHdr.setGamma(currentGamma);
  // Let the 3D volume view apply the same gamma (its slider is detached by the
  // custom-slider component, so it can't listen to the DOM element directly).
  if (typeof window.__viewerOnGamma === 'function') {
    try { window.__viewerOnGamma(currentGamma); } catch (e) {}
  }
  if (emit) {
    applyImageAdjustments();
  } else {
    renderHistogram();
  }
}

function applyGamma(gamma) {
  setGamma(gamma, { emit: true });
}

// ── Colormap delegates (pure functions from ViewerColormap) ────────────────

// State-dependent colormap wrappers (inject current state into pure module functions)
function getColormapColorAtT(t, cmap) {
  return ViewerColormap.getColormapColorAtT(t, cmap || labelColormap);
}
function generateNColorSwatches(count, offset) {
  const hueOffset = offset !== null && offset !== undefined ? offset : nColorHueOffset;
  return ViewerColormap.generateNColorSwatches(count, hueOffset, labelColormap);
}
function ensureNColorPaletteLength(targetCount) {
  return ViewerColormap.ensureNColorPaletteLength(targetCount, nColorPaletteColors, DEFAULT_NCOLOR_COUNT, labelColormap);
}
function getLabelShuffleKey(label) {
  return ViewerColormap.getLabelShuffleKey(label, labelShuffle, labelShuffleSeed);
}
function getImageCmapTypeValue() {
  return ViewerColormap.getImageCmapTypeValue(imageColormap);
}
// HDR image layer (window.OcdHdr, hdr_image_layer.js): feed the current colormap
// and gate activation — a real colormap on an HDR-capable display with WebGPU.
// When active, the WebGPU overlay paints the image (lifted to the live display
// headroom) and the WebGL image is hidden in drawWebglFrame; labels/masks keep
// drawing on the WebGL canvas above it.
function syncHdrImageLayer() {
  if (!window.OcdHdr) return;
  OcdHdr.setColormap(imageColormap);
  // Mirror the viewer's contrast window (windowLow/High 0..255) + gamma so the
  // colormap layer matches the native rendering.
  OcdHdr.setRange((windowLow || 0) / 255, (windowHigh == null ? 255 : windowHigh) / 255);
  OcdHdr.setGamma(typeof currentGamma === 'number' ? currentGamma : 1.0);
  // Active for any real colormap on ANY display: WebGPU backend → HDR, WebGL2 → SDR.
  // Grayscale uses the layer too while HDR is on (matching the 3D view, which
  // lifts gray); otherwise gray stays on the native path. gray-clip never does:
  // its red/blue clip markers are an SDR diagnostic.
  const realCmap = imageColormap !== 'gray' && imageColormap !== 'gray-clip';
  const hdrOn = !!(window.OcdHdrUI && OcdHdrUI.available && OcdHdrUI.enabled && !OcdHdrUI.light);
  // the transparent low end is drawn by this layer too (the native path is opaque)
  const transparentOn = !!(window.OcdHdrUI && OcdHdrUI.transparent);
  const grayLayer = imageColormap === 'gray' && (hdrOn || transparentOn);
  const want = OcdHdr.supported() && (realCmap || grayLayer);
  const changed = want !== OcdHdr.isActive();
  OcdHdr.setActive(want);
  // The layer only gets its view transform (and the native image its alpha) on a
  // frame; without a redraw, switching the layer on from the HDR panel left the
  // previous native frame on screen until the next pan or zoom.
  if (changed && typeof scheduleDraw === 'function') scheduleDraw();
}
// hdr_ui.js re-evaluates the gate when HDR is switched on/off.
window.__viewerSyncHdrImageLayer = syncHdrImageLayer;
// Back in 2D from 3D (volume-mode.js): the image colormap re-applied to both 2D
// paths (the WebGL LUT and the image layer), and the view re-homed (fit and
// centered), since the 2D view was hidden while 3D was up.
window.__viewerOnEnter2D = function () {
  imageCmapLutDirty = true;
  updateImageCmapTexture();
  syncHdrImageLayer();
  resetView();
};
// (the theme's backdrop, from the start)
if (window.OcdHdr && OcdHdr.setOnLight) OcdHdr.setOnLight(effectiveTheme() === 'light');
if (window.OcdHdrUI && OcdHdrUI.setLight) OcdHdrUI.setLight(effectiveTheme() === 'light');
function colormapHasOffset(cmapValue) {
  return ViewerColormap.colormapHasOffset(cmapValue);
}

/**
 * Create or update the image colormap LUT texture.
 */
function updateImageCmapTexture() {
  if (!webglPipeline || !webglPipeline.gl) return;

  const gl = webglPipeline.gl;

  // Only create LUT for non-grayscale colormaps
  if (imageColormap === 'gray' || imageColormap === 'gray-clip') {
    return;
  }

  // Create texture if needed
  if (!webglPipeline.imageCmapTexture) {
    webglPipeline.imageCmapTexture = gl.createTexture();
  }

  const lutData = generateImageCmapLut(imageColormap);

  gl.bindTexture(gl.TEXTURE_2D, webglPipeline.imageCmapTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, IMAGE_CMAP_LUT_SIZE, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, lutData);
  gl.bindTexture(gl.TEXTURE_2D, null);

  imageCmapLutDirty = false;
}

// State-dependent colormap wrappers (continued)
function getLabelColorFraction(label) {
  return ViewerColormap.getLabelColorFraction(
    label, labelShuffle, labelShuffleSeed,
    ViewerColormap.colormapHasOffset(labelColormap), nColorHueOffset, sequentialLabelSlots(),
  );
}
function getColormapColor(label) {
  return ViewerColormap.getColormapColor(
    label, labelColormap, labelShuffle, labelShuffleSeed, nColorHueOffset, sequentialLabelSlots(),
  );
}

// The label modes spread the labels the image holds evenly over the whole
// colormap (ViewerColormap.getLabelColorFraction): sequential in label order, so
// 20 cells run from one end of it to the other, shuffled in a seeded order. The list holds the labels present (a volume's from
// the server, a 2D image's from maskValues) and the label being drawn, so a new
// cell has its color before its first stroke and keeps it after.
let sequentialLabels = null;   // ascending Int32Array; null = gather on next use

function gatherSequentialLabels() {
  let seen = new Uint8Array(1024);
  const mark = (l) => {
    if (l >= seen.length) {
      const grown = new Uint8Array(Math.max(l + 1, seen.length * 2));
      grown.set(seen);
      seen = grown;
    }
    seen[l] = 1;
  };
  const vol = (typeof window.__viewerVolumeLabels === 'function') ? window.__viewerVolumeLabels() : null;
  if (vol) {
    for (let i = 0; i < vol.length; i += 1) if (vol[i] > 0) mark(vol[i] | 0);
  } else if (maskValues) {
    for (let i = 0; i < maskValues.length; i += 1) {
      const l = maskValues[i];
      if (l && (l >= seen.length || !seen[l])) mark(l);
    }
  }
  if ((currentLabel | 0) > 0) mark(currentLabel | 0);
  let n = 0;
  for (let l = 1; l < seen.length; l += 1) n += seen[l];
  const out = new Int32Array(n);
  for (let l = 1, k = 0; l < seen.length; l += 1) if (seen[l]) out[k++] = l;
  return out;
}

// the labels the label modes spread, or null in N-color mode
function sequentialLabelSlots() {
  if (nColorActive) return null;
  if (!sequentialLabels) sequentialLabels = gatherSequentialLabels();
  return sequentialLabels;
}

// The mask or the current label changed: in the label modes, recolor when the
// set of labels moved. (In N-color mode, gather afresh on the next use.)
function refreshSequentialLabels() {
  if (nColorActive) { sequentialLabels = null; return false; }
  const prev = sequentialLabels;
  const next = gatherSequentialLabels();
  let same = !!prev && prev.length === next.length;
  for (let i = 0; same && i < next.length; i += 1) same = prev[i] === next[i];
  sequentialLabels = next;
  if (same) return false;
  clearColorCaches();
  markPaletteDirty();
  if (isWebglPipelineActive()) markMaskTextureFullDirty(); else if (typeof redrawMaskCanvas === 'function') redrawMaskCanvas();
  return true;
}
window.__viewerLabelsChanged = () => { if (refreshSequentialLabels()) { updateLabelControls(); draw(); } };

/**
 * Update max label tracking.
 * Call this after any mask modification (segmentation, painting, loading).
 */
function updateMaxLabelFromMask() {
  if (!maskValues || maskValues.length === 0) return;
  let maxL = 0;
  for (let i = 0; i < maskValues.length; i++) {
    if (maskValues[i] > maxL) maxL = maskValues[i];
  }
  if (maxL > 0 && maxL !== currentMaxLabel) {
    currentMaxLabel = maxL;
    // Invalidate shuffle permutation cache
    shufflePermutation = null;
    markPaletteDirty();
    clearColorCaches();
  }
  refreshSequentialLabels();
}

function buildShufflePermutation() {
  const seed = labelShuffleSeed | 0;
  if (shufflePermutation && shufflePermutationSize === currentMaxLabel && shufflePermutationSeed === seed) {
    return shufflePermutation;
  }
  shufflePermutation = ViewerColormap.buildShufflePermutation(currentMaxLabel, seed);
  shufflePermutationSize = currentMaxLabel;
  shufflePermutationSeed = seed;
  return shufflePermutation;
}
// N-color palette is large enough; groups come from backend ncolor.label
nColorPalette = generateSinebowPalette(Math.max(colorTable.length || 0, 1024), nColorHueOffset);
nColorPaletteColors = generateNColorSwatches(DEFAULT_NCOLOR_COUNT);

let nColorActive = true;
let nColorValues = null; // per-pixel group IDs for N-color display only
let nColorInstanceMask = null;
renderNColorSwatches();
updateNColorPanel();
updateLabelShuffleControls();
// Initialize colormap preview after DOM is ready
setTimeout(() => {
  updateInstanceColormapPreview();
  if (ncolorHueOffsetSlider) {
    ncolorHueOffsetSlider.value = Math.round(nColorHueOffset * 100);
  }
}, 0);
// Single authoritative mask buffer: maskValues always holds instance labels.
const rawColorMap = new Map();
const nColorColorMap = new Map();
const nColorLabelToGroup = new Map();
// Legacy assignment structures retained but unused with single-buffer model
const nColorAssignments = new Map();
const nColorColorToLabel = new Map();
let nColorMaxColorId = 0;
let lastLabelBeforeNColor = null;

function clearColorCaches() {
  rawColorMap.clear();
  nColorColorMap.clear();
  // Also clear shuffle permutation cache to force regeneration
  shufflePermutationCache = null;
  shufflePermutationCacheSeed = null;
  shufflePermutationCacheSize = null;
}

function getColorFromMap(label, map, offset = 0.0) {
  if (label <= 0) {
    return null;
  }
  let rgb = map.get(label);
  if (!rgb) {
    rgb = hashColorForLabel(label, offset);
    map.set(label, rgb);
  }
  return rgb;
}

function getRawLabelColor(label) {
  if (label <= 0) {
    return null;
  }
  let rgb = rawColorMap.get(label);
  if (!rgb) {
    rgb = getColormapColor(label);
    rawColorMap.set(label, rgb);
  }
  return rgb;
}

function getNColorLabelColor(label) {
  if (label <= 0) {
    return null;
  }
  const palette = nColorPaletteColors.length ? nColorPaletteColors : generateNColorSwatches(DEFAULT_NCOLOR_COUNT, 0.35);
  const idx = (label - 1) % palette.length;
  return palette[idx];
}

function getDisplayColor(index) {
  const label = maskValues[index] | 0;
  if (label <= 0) return null;
  return nColorActive ? getNColorLabelColor(label) : getRawLabelColor(label);
}

function rebuildNColorLabelMap() {
  nColorLabelToGroup.clear();
  if (!nColorValues || nColorValues.length !== maskValues.length) {
    return;
  }
  for (let i = 0; i < maskValues.length; i += 1) {
    const label = maskValues[i] | 0;
    const group = nColorValues[i] | 0;
    if (label > 0 && group > 0 && !nColorLabelToGroup.has(label)) {
      nColorLabelToGroup.set(label, group);
    }
  }
}

function resetNColorAssignments() {
  nColorAssignments.clear();
  nColorColorToLabel.clear();
  nColorLabelToGroup.clear();
  nColorMaxColorId = 0;
}

// Legacy N-color mapping helpers removed under single-buffer model

// The native image is computed only when it is about to be shown: while the image
// layer (OcdHdr) paints the image, a new slice or window costs nothing here.
// Drawing a frame brings it up to date (flushBaseImage).
let baseImageDirty = false;
let baseImageData = null;                // reused across slices of the same size
function applyImageAdjustments() {
  if (!originalImageData) {
    return;
  }
  baseImageDirty = true;
  draw();
  renderHistogram();
}

// The window, invert and gamma as a table over n levels, so a pixel costs one
// lookup instead of a pow().
function displayLut(n) {
  const low = windowLow / 255;
  const high = windowHigh / 255;
  const range = Math.max(high - low, 1 / 65535);
  const lut = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    let value = Math.min(Math.max((i / (n - 1) - low) / range, 0), 1);
    if (imageInverted) value = 1 - value;
    lut[i] = Math.round(Math.pow(value, currentGamma) * 255);
  }
  return lut;
}

function flushBaseImage() {
  if (!baseImageDirty || !originalImageData) return;
  baseImageDirty = false;
  const source = originalImageData.data;
  if (!baseImageData || baseImageData.width !== imgWidth || baseImageData.height !== imgHeight) {
    baseImageData = offCtx.createImageData(imgWidth, imgHeight);
  }
  const target = baseImageData.data;
  const src16 = (sourceU16 && sourceU16.length * 4 === source.length) ? sourceU16 : null;
  const lut = displayLut(src16 ? 65536 : 256);
  for (let i = 0; i < source.length; i += 4) {
    const v = lut[src16 ? src16[i >> 2] : source[i]];
    target[i] = v;
    target[i + 1] = v;
    target[i + 2] = v;
    target[i + 3] = source[i + 3];
  }
  if (src16 && isWebglPipelineActive()) {
    uploadBaseTexture(baseImageData);      // (opaque: the same pixels as by way of the canvas)
    return;
  }
  offCtx.putImageData(baseImageData, 0, 0);
  if (isWebglPipelineActive()) {
    uploadBaseTexture(offscreen);
  }
}

// Swap only the displayed intensity image (same dimensions) without touching
// masks, view, window/gamma or history. Used by volume-mode.js to scrub through
// z-slices of a loaded volume (2.5D). Reuses the normal adjust→upload→draw path.
// Apply an already-decoded slice image element synchronously (draws once). Lets the
// caller preload the image and the mask, then apply both back-to-back so the 2.5D
// view never paints a new image against the previous slice's mask.
window.__viewerSetSliceImageEl = function (img, raw) {
  if (!img || !img.naturalWidth) return;          // a failed load (e.g. lost session): keep the current image
  offCtx.drawImage(img, 0, 0);
  originalImageData = offCtx.getImageData(0, 0, imgWidth, imgHeight);
  setSourceRaw(raw);                              // the slice's 16-bit values (fetched with the PNG)
  hdrSetImage();
  applyImageAdjustments();   // re-applies current window/gamma → base texture + draw
};
// The same from the slice's 16-bit values alone, with no PNG to encode and decode.
// Returns false if they do not fit the image on screen (the caller then loads the PNG).
// With `more`, the caller sets the slice's mask right after, and that draws both.
window.__viewerSetSliceRaw = function (raw, more) {
  const n = imgWidth * imgHeight;
  if (!raw || !raw.u16 || raw.u16.length !== n) return false;
  if (!originalImageData || originalImageData.data.length !== 4 * n) return false;   // first image still loading
  setSourceRaw(raw);
  if (window.OcdHdr && OcdHdr.isActive()) hdrSetImage(); else hdrImageDirty = true;
  baseImageDirty = true;
  if (!more) draw();
  renderHistogram();
  return true;
};
window.__viewerFetchRawU16 = fetchRawU16;       // volume-mode fetches each slice's 16-bit values
window.__viewerSetSliceImage = function (url) {
  const img = new Image();
  const raw = fetchRawU16(url);
  img.onload = function () { raw.then((r) => window.__viewerSetSliceImageEl(img, r)); };
  img.src = url;
};

// Replace the displayed mask with a full label slice (Uint32Array length W*H), or
// null to clear. Renders with the current label palette + opacity, so volumetric
// masks scrub in the 2D view just like a segmented/hand-drawn mask. (Outline
// style + affinity-graph editing for loaded masks are a follow-up.)
// Show a volumetric mask slice. In N-color mode the values are ncolor group IDs
// (computed once on the whole volume → adjacent cells differ + colors match the
// 3D render), so the N-color palette has no adjacent collisions and the
// affinity/outline (group boundaries == cell boundaries) is reliable. In
// shuffled / sequential mode they are the cell labels. volume-mode.js fetches
// the kind that matches `nColorActive`; this never changes the mode.
function anyNonZero(values) {
  for (let i = 0; i < values.length; i += 1) if (values[i] !== 0) return true;
  return false;
}
window.__viewerSetMaskSlice = function (groups) {
  let nz = false;
  // an empty slice after an empty slice: nothing to rebuild
  if (window.__viewerMaskApplied === false && !maskHasNonZero
      && (!groups || !anyNonZero(groups)) && !anyNonZero(maskValues)) {
    draw();
    return;
  }
  if (groups && groups.length === maskValues.length) {
    maskValues.set(groups);                       // ncolor group IDs (display)
    nz = anyNonZero(groups);
  } else {
    maskValues.fill(0);
  }
  nColorInstanceMask = null;                      // the server holds the labels
  holdAffinityLines();
  maskHasNonZero = nz;
  window.__viewerMaskApplied = nz;   // test/automation hook
  if (typeof updateMaxLabelFromMask === 'function') updateMaxLabelFromMask();
  if (typeof clearAffinityGraphData === 'function') clearAffinityGraphData();
  // Build affinity + outline from the new mask and DRAW now, so outlines appear
  // immediately (the bug: rebuildLocalAffinityGraph populates outlineState but
  // doesn't draw, so outlines only showed after a pan/redraw).
  if (typeof rebuildLocalAffinityGraph === 'function') {
    try { rebuildLocalAffinityGraph(); } catch (e) {}
  }
  maskTextureFullDirty = true;
  outlineTextureFullDirty = true;
  needsMaskRedraw = true;
  markPaletteDirty();
  applyMaskRedrawImmediate();
  draw();
};

window.__viewerGetMask = function () { return maskValues; };
window.__viewerNColorActive = function () { return Boolean(nColorActive); };

// Brush radius in pixels (for the 3D sphere brush) + the active label.
window.__viewerBrushRadius = function () { return Math.max(1, Math.round(brushDiameter / 2)); };
window.__viewerBrushSnap = function () { return brushKernelMode === BRUSH_KERNEL_MODES.SNAPPED; };   // (the 3D brush too)
window.__viewerEraseActive = function () { return eraseActive; };
window.__viewerActiveTool = function () { return getActiveToolMode(); };   // 'draw'|'erase'|'fill'|'picker'
window.__viewerSpacePan = function () { return spacePan; };   // space held → orbit/pan override
// Volume picker uses this to set the active paint colour to a picked cell's group.
window.__viewerSetCurrentColor = function (g) { applyCurrentLabel(g | 0, { scheduleSave: false }); };
window.__viewerCurrentLabel = function () { return currentLabel | 0; };

// Override the N-color palette (e.g. with a golden-ratio HSV palette matching
// the 3D shader, so 2D slices and the 3D volume use identical colors).
window.__viewerSetNColorPalette = function (colors) {
  if (typeof setNColorPaletteColors === 'function' && Array.isArray(colors) && colors.length) {
    const now = nColorPaletteColors || [];       // (called for every slice, mostly with the same colors)
    if (now.length === colors.length && colors.every((c, i) => c.every((v, k) => v === now[i][k]))) return;
    setNColorPaletteColors(colors, { render: true, schedule: false });
  }
};

// histogramFine: 65536 bins (16-bit) for exact percentiles; histogramData: the
// same counts summed into 256 bars for drawing.
let histogramFine = null;
function computeHistogram() {
  if (!originalImageData) {
    histogramData = null;
    histogramFine = null;
    return;
  }
  histogramFine = new Uint32Array(65536);
  if (sourceU16 && sourceU16.length * 4 === originalImageData.data.length) {
    for (let i = 0; i < sourceU16.length; i += 1) histogramFine[sourceU16[i]] += 1;
  } else {
    const data = originalImageData.data;
    for (let i = 0; i < data.length; i += 4) histogramFine[data[i] * 257] += 1;
  }
  histogramData = new Uint32Array(256);
  for (let i = 0; i < 65536; i += 1) histogramData[i >> 8] += histogramFine[i];
}


// ── Display-window policy + histogram options ─────────────────────────────
let windowInitialized = false;
// A real file switch (not an axis switch, which passes no path) starts over: new
// window from that file's percentiles, and that file's own invert setting.
let lastFilePath = CONFIG.imagePath || null;
let pendingPerFileSettings = true;

// ── Invert (display only): 1 - the windowed value, for dark objects on a bright
// background (phase contrast, brightfield). Applies in 2D (both paths) and 3D,
// and is remembered per image with the rest of the viewer state.
let imageInverted = false;
const imageInvertToggle = document.getElementById('imageInvertToggle');
function setImageInvert(on, { save = true } = {}) {
  imageInverted = !!on;
  if (imageInvertToggle) imageInvertToggle.checked = imageInverted;
  updateCmapIconCurve();
  if (window.OcdHdr && OcdHdr.setInvert) OcdHdr.setInvert(imageInverted);
  if (typeof window.__viewerOnInvert === 'function') {
    try { window.__viewerOnInvert(imageInverted); } catch (e) {}
  }
  if (originalImageData) applyImageAdjustments();
  if (save) scheduleStateSave();
}
window.__viewerGetInvert = () => imageInverted;
window.__viewerGetMaskOpacity = () => maskOpacity;   // (the 3D view's label opacity)
if (imageInvertToggle) imageInvertToggle.addEventListener('change', () => setImageInvert(imageInvertToggle.checked));
const HIST_PREFS_KEY = 'ocdkit-histogram-prefs';
// clip bounds in percent; 0 / 100 (the data's full range) by default, so nothing
// clips until you choose to
let histPrefs = { log: false, autoScale: false, clipLo: 0, clipHi: 100, clipDefaults: 2 };
try {
  const stored = JSON.parse(localStorage.getItem(HIST_PREFS_KEY) || '{}');
  if (stored.clipDefaults !== 2) { delete stored.clipLo; delete stored.clipHi; }   // saved under the old 1 / 99 default
  Object.assign(histPrefs, stored, { clipDefaults: 2 });
} catch (e) {}
function saveHistPrefs() { try { localStorage.setItem(HIST_PREFS_KEY, JSON.stringify(histPrefs)); } catch (e) {} }

// The q-quantile of a histogram of any size as a position on the 0..255 axis:
// a lower bound at its bin's low edge, an upper bound at its bin's high edge, so
// 0 / 100 span exactly the data's min..max (nothing clipped).
function quantileOf(counts, q, upper = false) {
  let total = 0;
  for (let i = 0; i < counts.length; i += 1) total += counts[i];
  if (!total) return upper ? 255 : 0;
  const target = total * q;
  let cum = 0;
  let idx = counts.length - 1;
  for (let i = 0; i < counts.length; i += 1) {
    cum += counts[i];
    if (cum >= target && (counts[i] > 0 || !upper)) { idx = i; break; }
  }
  if (upper) {
    while (idx > 0 && counts[idx] === 0) idx -= 1;       // the top of the data, not an empty bin
  }
  return ((upper ? idx + 1 : idx) / counts.length) * 255;
}
function decodeCountsB64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  return new Uint32Array(bytes.buffer);
}

// Clip the display window to the percentiles on the clip slider: of the whole
// volume for a stack (its histogram is fetched once per session and cached; the
// current slice's histogram stands in until it arrives), else of the image.
let volumeHistCounts = null;
let volumeHistSession = null;
let volumeHistPending = null;
function clipWindowToPercentiles({ emit = true } = {}) {
  const lo = histPrefs.clipLo / 100;
  const hi = histPrefs.clipHi / 100;
  const isVolume = !!(CONFIG && CONFIG.isVolume && CONFIG.sessionId);
  if (isVolume && volumeHistCounts && volumeHistSession === CONFIG.sessionId) {
    setWindowBounds(quantileOf(volumeHistCounts, lo), quantileOf(volumeHistCounts, hi, true), { emit });
    return;
  }
  if (histogramFine) setWindowBounds(quantileOf(histogramFine, lo), quantileOf(histogramFine, hi, true), { emit });
  else notifyWindowChange();
  if (!isVolume || volumeHistPending === CONFIG.sessionId) return;
  const sid = CONFIG.sessionId;
  volumeHistPending = sid;
  fetch('/api/volume_histogram/' + encodeURIComponent(sid))
    .then((r) => (r.ok ? r.json() : null))
    .then((j) => {
      volumeHistPending = null;
      if (!j || !(j.counts_b64 || j.counts)) return;
      volumeHistCounts = j.counts_b64 ? decodeCountsB64(j.counts_b64) : j.counts;
      volumeHistSession = sid;
      setWindowBounds(quantileOf(volumeHistCounts, histPrefs.clipLo / 100),
                      quantileOf(volumeHistCounts, histPrefs.clipHi / 100, true));
    })
    .catch(() => { volumeHistPending = null; });
}

// The clip slider (two percentiles) and its two number fields. Moving either
// re-clips the window live; the bounds persist with the histogram options.
function formatPercent(v) { return String(Math.round(v * 100) / 100); }
function syncClipControls() {
  if (clipLoSlider) clipLoSlider.value = String(histPrefs.clipLo);
  if (clipHiSlider) clipHiSlider.value = String(histPrefs.clipHi);
  if (clipLoInput) clipLoInput.value = formatPercent(histPrefs.clipLo);
  if (clipHiInput) clipHiInput.value = formatPercent(histPrefs.clipHi);
  refreshSlider('clipPercentile');
}
function setClipPercentiles(lo, hi, { apply = true } = {}) {
  lo = Math.min(100, Math.max(0, Number(lo)));
  hi = Math.min(100, Math.max(0, Number(hi)));
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) { syncClipControls(); return; }
  if (lo > hi) { const t = lo; lo = hi; hi = t; }
  histPrefs.clipLo = lo; histPrefs.clipHi = hi; saveHistPrefs();
  syncClipControls();
  if (apply) clipWindowToPercentiles();
}

if (clipLoSlider && clipHiSlider) {
  // the slider component keeps lo <= hi; either thumb re-clips live
  const onClipSlide = () => setClipPercentiles(clipLoSlider.value, clipHiSlider.value);
  clipLoSlider.addEventListener('input', onClipSlide);
  clipHiSlider.addEventListener('input', onClipSlide);
}
if (clipLoInput) {
  clipLoInput.addEventListener('change', () => setClipPercentiles(clipLoInput.value, histPrefs.clipHi));
  attachNumberInputStepper(clipLoInput, (delta) => setClipPercentiles(histPrefs.clipLo + delta, histPrefs.clipHi));
}
if (clipHiInput) {
  clipHiInput.addEventListener('change', () => setClipPercentiles(histPrefs.clipLo, clipHiInput.value));
  attachNumberInputStepper(clipHiInput, (delta) => setClipPercentiles(histPrefs.clipLo, histPrefs.clipHi + delta));
}
syncClipControls();

// Right-click on the histogram: log-scale counts, and auto-scale (re-clip on every
// new image). A small menu of switches, styled like the panel.
let histMenuEl = null;
function closeHistogramMenu() { if (histMenuEl) { histMenuEl.remove(); histMenuEl = null; } }
function openHistogramMenu(evt) {
  evt.preventDefault();
  evt.stopPropagation();   // the left panel's own context menu would open on top
  closeHistogramMenu();
  const m = document.createElement('div');
  m.id = 'histogramMenu';
  m.className = 'histogram-menu';
  const row = (key, label, tip) => {
    const r = document.createElement('label');
    r.className = 'histogram-menu-row'; r.title = tip;
    r.innerHTML = '<span>' + label + '</span><span class="toggle toggle-left"><input type="checkbox" data-pref="' + key +
      '"' + (histPrefs[key] ? ' checked' : '') + ' /><span class="toggle-switch"></span></span>';
    r.querySelector('input').addEventListener('change', (e) => {
      histPrefs[key] = e.target.checked; saveHistPrefs();
      if (key === 'log') renderHistogram();
      if (key === 'autoScale' && histPrefs.autoScale) clipWindowToPercentiles();
    });
    return r;
  };
  m.appendChild(row('log', 'Log scale', 'Draw the histogram counts on a log scale (small populations become visible next to a large background peak)'));
  m.appendChild(row('autoScale', 'Auto-scale', 'Re-clip the window to the clip slider percentiles every time a new image or field of view loads (otherwise it is set once and kept)'));
  document.body.appendChild(m);
  const w = m.offsetWidth, h = m.offsetHeight;
  m.style.left = Math.min(evt.clientX, window.innerWidth - w - 8) + 'px';
  m.style.top = Math.min(evt.clientY, window.innerHeight - h - 8) + 'px';
  histMenuEl = m;
  setTimeout(() => {
    const off = (e) => { if (histMenuEl && !histMenuEl.contains(e.target)) { closeHistogramMenu(); document.removeEventListener('pointerdown', off, true); } };
    document.addEventListener('pointerdown', off, true);
  }, 0);
}
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeHistogramMenu(); });

// The outline of a stroke of width w along the points (round caps), as an SVG
// path: the clip path that turns an element into the line.
function strokeOutlinePath(pts, w) {
  const r = w / 2, n = pts.length;
  if (n < 2) return '';
  const nrm = pts.map((p, k) => {
    const a = pts[Math.max(0, k - 1)], b = pts[Math.min(n - 1, k + 1)];
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
    return [-dy / L, dx / L];
  });
  const f = (x, y) => `${x.toFixed(2)} ${y.toFixed(2)}`;
  const out = [];
  for (let k = 0; k < n; k += 1) out.push(f(pts[k][0] + r * nrm[k][0], pts[k][1] + r * nrm[k][1]));
  const cap = (p, nv, from) => {                     // a half circle from +normal around to -normal
    const a0 = Math.atan2(nv[1], nv[0]);
    for (let s = 1; s < 8; s += 1) {
      const a = a0 + from * Math.PI * (s / 8);
      out.push(f(p[0] + r * Math.cos(a), p[1] + r * Math.sin(a)));
    }
  };
  cap(pts[n - 1], nrm[n - 1], -1);
  for (let k = n - 1; k >= 0; k -= 1) out.push(f(pts[k][0] - r * nrm[k][0], pts[k][1] - r * nrm[k][1]));
  cap(pts[0], [-nrm[0][0], -nrm[0][1]], -1);
  return 'M' + out.join(' L') + ' Z';
}

// Place the curve element over the canvas, clip it to the stroke and color it:
// a CSS gradient (with the transparent low end when alpha is on) in SDR, and the
// display values for hdr_ui.js's HDR canvas. The element overhangs the canvas by
// HIST_CURVE_MARGIN on every side, so the stroke's outer half and round caps at
// the plot's edges are not cut off (nothing paints outside an element's box).
const HIST_CURVE_MARGIN = 4;
const HIST_TICK_MARGIN = 8;   // the overlay's reach past each side (bound ticks)
function updateHistogramCurve(pts, width, height) {
  const el = document.getElementById('histogramCurve');
  if (!el) return;
  if (!pts) { el.style.setProperty('--hist-curve-clip', 'inset(50%)'); return; }
  const M = HIST_CURVE_MARGIN, EW = width + 2 * M;
  el.style.left = (histogramCanvas.offsetLeft - M) + 'px';
  el.style.top = (histogramCanvas.offsetTop - M) + 'px';
  el.style.width = EW + 'px';
  el.style.height = (height + 2 * M) + 'px';
  el.style.setProperty('--hist-curve-clip', `path("${strokeOutlinePath(pts.map(([x, y]) => [x + M, y + M]), HIST_CURVE_WIDTH)}")`);
  const F = histCurveFrame(width, height);
  const valueAtElementX = (ex) => histCurveOut(histCurveT(ex - M, F));
  const transparent = !!(window.OcdHdrUI && OcdHdrUI.transparent);
  const alpha = transparent && window.HdrColormap && HdrColormap.transparentAlpha ? HdrColormap.transparentAlpha(imageColormap) : null;
  const n = 48, stops = [];
  for (let k = 0; k <= n; k += 1) {
    const ex = (k / n) * EW, v = valueAtElementX(ex);
    const [c, a] = imageDisplayColor(v, alpha);
    stops.push(`rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${a.toFixed(3)}) ${((k / n) * 100).toFixed(2)}%`);
  }
  el.style.setProperty('--hist-curve-gradient', `linear-gradient(to right, ${stops.join(', ')})`);
  if (window.OcdHdrUI && OcdHdrUI.setHistogramRamp) {
    const W = 512, ramp = new Float32Array(W);
    for (let x = 0; x < W; x += 1) ramp[x] = valueAtElementX(((x + 0.5) / W) * EW);
    OcdHdrUI.setHistogramRamp(ramp);
  }
}

// The histogram's look: a translucent accent fill under an opaque edge through the
// bin centers (a step edge doubles up on its vertical runs: uneven widths).
const HIST_FILL_OPACITY = 0.35;
const HIST_EDGE_WIDTH = 1.5;

// Histogram scale ticks: the count levels, drawn pointing out from the window's
// bound lines (left from the low one, right from the high one), so the vertical
// scale reads at a glance. Log view: powers of ten, with shorter 2..9 between
// them bunching up toward the next (log paper); linear view: evenly spaced
// round counts.
function histGuideLevels(maxCount) {
  const out = [];
  if (!(maxCount > 0)) return out;
  if (histPrefs.log) {
    if (maxCount < 10) return out;
    for (let k = 0; 10 ** k <= maxCount; k += 1) {
      for (let m = 1; m <= 9; m += 1) {
        const c = m * 10 ** k;
        if (c > maxCount) break;
        out.push({ c, major: m === 1 });
      }
    }
  } else {
    const raw = maxCount / 6, p = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((f) => f * p).find((v) => v >= raw);
    for (let c = step; c <= maxCount; c += step) out.push({ c, major: true });
  }
  return out;
}
// the y of a bin count, as the bars draw it
function histCountY(c, maxCount, height) {
  const v = histPrefs.log ? Math.log1p(c) / Math.log1p(maxCount) : c / maxCount;
  return height - v * (height - 4);
}
function renderHistogram() {
  if (!histogramCanvas || !histogramData) {
    return;
  }
  const ctx = histogramCanvas.getContext('2d');
  if (!ctx) {
    return;
  }
  // Draw at the display's pixel density in CSS-pixel units (a 220 x 80 buffer
  // stretched over the panel blurs and stair-steps every line).
  const rect = histogramCanvas.getBoundingClientRect();
  const width = rect.width || 220;
  const height = rect.height || 80;
  const dpr = window.devicePixelRatio || 1;
  const bw = Math.max(1, Math.round(width * dpr)), bh = Math.max(1, Math.round(height * dpr));
  if (histogramCanvas.width !== bw || histogramCanvas.height !== bh) {
    histogramCanvas.width = bw;
    histogramCanvas.height = bh;
  }
  ctx.setTransform(bw / width, 0, 0, bh / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const maxCount = Math.max(...histogramData);
  if (maxCount > 0) {
    // one outline through the bin centers (separate fractional rects leave seams
    // between them): a translucent fill, then the opaque edge along its top
    const binWidth = width / 256;
    const tops = [];
    for (let i = 0; i < 256; i += 1) {
      const value = histPrefs.log ? Math.log1p(histogramData[i]) / Math.log1p(maxCount) : histogramData[i] / maxCount;
      tops.push(height - value * (height - 4));
    }
    // `join`: continue the current subpath (the fill's bottom-left corner); a
    // moveTo there would start a new one and the fill would close from the
    // bottom-right corner to the first bin's top, losing a wedge on the left
    const edgePath = (join = false) => {
      if (join) ctx.lineTo(0, tops[0]); else ctx.moveTo(0, tops[0]);
      tops.forEach((y, i) => ctx.lineTo((i + 0.5) * binWidth, y));
      ctx.lineTo(width, tops[255]);
    };
    ctx.save();
    ctx.globalAlpha = HIST_FILL_OPACITY;
    ctx.fillStyle = accentColor;
    ctx.beginPath();
    ctx.moveTo(0, height);
    edgePath(true);
    ctx.lineTo(width, height);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = accentColor;
    ctx.lineWidth = HIST_EDGE_WIDTH;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    edgePath();
    ctx.stroke();
  }

  const lowX = (windowLow / 255) * width;
  const highX = (windowHigh / 255) * width;
  ctx.fillStyle = histogramWindowColor;
  ctx.fillRect(lowX, 0, Math.max(highX - lowX, 1), height);
  if (windowHigh > windowLow) {
    // the transfer curve: cut its footprint out of the histogram (so the bars never
    // blend into it), then show it as the clipped curve element (vector edges; HDR
    // and alpha follow the image)
    const F = histCurveFrame(width, height);
    const n = Math.max(32, Math.ceil((F.x1 - F.x0) / 2));
    const pts = [];
    for (let k = 0; k <= n; k += 1) {
      const t = k / n;
      pts.push([F.x0 + (F.x1 - F.x0) * t, F.y0 - histCurveOut(t) * (F.y0 - F.y1)]);
    }
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = HIST_CURVE_WIDTH;
    ctx.beginPath();
    pts.forEach((p, k) => (k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.stroke();
    ctx.restore();
    updateHistogramCurve(pts, width, height);
  } else {
    updateHistogramCurve(null);
  }
  renderHistogramTop(width, height, lowX, highX);
  updateHistogramCursor();
}

// Over the curve: the axes, the bottom axis and the window's bound lines (1 px, one
// color; empty bins draw nothing, so the axis is the only line along the bottom).
function renderHistogramTop(width, height, lowX, highX) {
  const top = document.getElementById('histogramTop');
  const ctx = top && top.getContext('2d');
  if (!ctx) return;
  const dpr = window.devicePixelRatio || 1;
  const M = HIST_TICK_MARGIN, EW = width + 2 * M;   // (room for the bounds' outward ticks)
  const bw = Math.max(1, Math.round(EW * dpr)), bh = Math.max(1, Math.round(height * dpr));
  if (top.width !== bw || top.height !== bh) { top.width = bw; top.height = bh; }
  top.style.left = (histogramCanvas.offsetLeft - M) + 'px';
  top.style.top = histogramCanvas.offsetTop + 'px';
  top.style.width = EW + 'px';
  top.style.height = height + 'px';
  ctx.setTransform(bw / EW, 0, 0, bh / height, 0, 0);
  ctx.clearRect(0, 0, EW, height);
  ctx.translate(M, 0);
  // the bottom axis as the row icons render (their color at their label opacity);
  // the bound lines (the handles) in the text color
  const iconEl = document.getElementById('imageCmapIcon');
  const iconStyle = iconEl ? getComputedStyle(iconEl) : null;
  ctx.save();
  ctx.globalAlpha = iconStyle ? (parseFloat(iconStyle.opacity) || 1) : 1;
  const liveText = (getComputedStyle(document.documentElement).getPropertyValue('--panel-text-color') || '').trim() || panelTextColor;
  ctx.fillStyle = (iconStyle && iconStyle.color) || liveText;
  ctx.fillRect(0, height - 1, width, 1);
  ctx.restore();
  ctx.strokeStyle = liveText || '#ffffff';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(lowX, 0);
  ctx.lineTo(lowX, height);
  ctx.moveTo(highX, 0);
  ctx.lineTo(highX, height);
  ctx.stroke();
  if (histogramData) {
    // the scale's levels as ticks pointing out from the bound lines
    const maxCount = Math.max(...histogramData);
    ctx.fillStyle = liveText || '#ffffff';
    for (const { c, major } of histGuideLevels(maxCount)) {
      const y = Math.round(histCountY(c, maxCount, height)), len = major ? 5 : 3;
      ctx.globalAlpha = major ? 0.9 : 0.5;
      ctx.fillRect(lowX - 0.5 - len, y, len, 1);
      ctx.fillRect(highX + 0.5, y, len, 1);
    }
    ctx.globalAlpha = 1;
  }
}
// redraw when the panel resizes or the window moves to a display of another density
if (histogramCanvas && typeof ResizeObserver === 'function') {
  new ResizeObserver(() => { try { renderHistogram(); } catch (e) { /* not ready */ } }).observe(histogramCanvas);
}

function updateHistogramUI() {
  renderHistogram();
}

function histogramValueFromEvent(evt) {
  const rect = histogramCanvas.getBoundingClientRect();
  const x = Math.min(Math.max(evt.clientX - rect.left, 0), rect.width);
  return (x / rect.width) * 255;
}

// The transfer curve's frame: its corners inset by the curve's radius from the
// axes' inner edges (the 1 px baseline and bound lines), so the round caps sit in
// the corners with the axes tangent to them instead of hanging off. t in [0, 1]
// runs across the window, output 0 at y0 to 1 at y1.
function histCurveFrame(width, height) {
  const r = HIST_CURVE_WIDTH / 2;
  const lowX = (windowLow / 255) * width, highX = (windowHigh / 255) * width;
  return { x0: lowX + 0.5 + r, x1: Math.max(lowX + 0.5 + r, highX - 0.5 - r), y0: height - 1 - r, y1: r };
}
// The display transfer: value^gamma, reversed when inverted (the image shows this).
function histCurveOut(t) {
  t = Math.min(Math.max(t, 0), 1);
  return Math.pow(imageInverted ? 1 - t : t, currentGamma);
}
// The frame's t at canvas x.
function histCurveT(x, F) {
  return F.x1 > F.x0 ? Math.min(Math.max((x - F.x0) / (F.x1 - F.x0), 0), 1) : 0;
}
// The curve's y at an intensity (0..255), for hit testing at the pointer's x.
function gammaCurveY(intensity, width, height) {
  if (windowHigh <= windowLow) {
    return height - 1;
  }
  const F = histCurveFrame(width, height);
  return F.y0 - histCurveOut(histCurveT((intensity / 255) * width, F)) * (F.y0 - F.y1);
}

function updateHistogramCursor(evt) {
  if (!histogramCanvas) {
    return;
  }
  if (histDragTarget) {
    histogramCanvas.style.cursor = (histDragTarget === 'range' || histDragTarget === 'gamma') ? 'grabbing' : 'ew-resize';
    if (histDragTarget === 'low') {
      histogramCanvas.dataset.tooltip = 'Low: ' + windowValueLabel(windowLow);
    } else if (histDragTarget === 'high') {
      histogramCanvas.dataset.tooltip = 'High: ' + windowValueLabel(windowHigh);
    } else {
      delete histogramCanvas.dataset.tooltip;
    }
    return;
  }
  const rect = histogramCanvas.getBoundingClientRect();
  const x = evt ? evt.clientX - rect.left : NaN;
  const width = rect.width;
  const height = rect.height;
  const lowX = (windowLow / 255) * width;
  const highX = (windowHigh / 255) * width;
  const threshold = HIST_HANDLE_THRESHOLD;
  let cursor = 'crosshair';
  if (!Number.isNaN(x)) {
    if (Math.abs(x - lowX) < threshold || Math.abs(x - highX) < threshold) {
      cursor = 'ew-resize';
    } else if (x > lowX && x < highX) {
      cursor = 'grab';
      if (evt && windowHigh > windowLow) {
        const intensity = histogramValueFromEvent(evt);
        const y = evt.clientY - rect.top;
        const curveY = gammaCurveY(intensity, width, height);
        if (Math.abs(y - curveY) < threshold) {
          cursor = 'grab';
        }
      }
    }
  }
  histogramCanvas.style.cursor = cursor;
  if (!Number.isNaN(x)) {
    if (Math.abs(x - lowX) < threshold) {
      histogramCanvas.dataset.tooltip = 'Low: ' + windowValueLabel(windowLow);
    } else if (Math.abs(x - highX) < threshold) {
      histogramCanvas.dataset.tooltip = 'High: ' + windowValueLabel(windowHigh);
    } else {
      delete histogramCanvas.dataset.tooltip;
    }
  } else {
    delete histogramCanvas.dataset.tooltip;
  }
}

// Push the display window to the renderers that draw the image outside the
// native WebGL path: the 2D HDR/colormap layer (it used to receive the window
// only on colormap changes, so dragging the histogram did nothing while it was
// drawing) and the 3D volume view (same pattern as gamma).
function notifyWindowChange() {
  if (window.OcdHdr && OcdHdr.setRange) {
    OcdHdr.setRange((windowLow || 0) / 255, (windowHigh == null ? 255 : windowHigh) / 255);
  }
  if (typeof window.__viewerOnWindow === 'function') {
    try { window.__viewerOnWindow(windowLow, windowHigh); } catch (e) {}
  }
}
window.__viewerGetWindow = () => [windowLow, windowHigh];

const WINDOW_MIN_SPAN = 255 / 65535;       // one 16-bit step
function setWindowBounds(low, high, { emit = true } = {}) {
  // full precision: any position on the 0..255 axis (one 16-bit step apart at least)
  let clampedLow = Number(low);
  let clampedHigh = Number(high);
  if (!Number.isFinite(clampedLow)) clampedLow = windowLow;
  if (!Number.isFinite(clampedHigh)) clampedHigh = windowHigh;
  clampedLow = Math.max(0, Math.min(255, clampedLow));
  clampedHigh = Math.max(0, Math.min(255, clampedHigh));
  if (clampedHigh - clampedLow < WINDOW_MIN_SPAN) {
    if (histDragTarget === 'low') {
      clampedLow = Math.max(0, clampedHigh - WINDOW_MIN_SPAN);
    } else {
      clampedHigh = Math.min(255, clampedLow + WINDOW_MIN_SPAN);
      if (clampedHigh - clampedLow < WINDOW_MIN_SPAN) clampedLow = clampedHigh - WINDOW_MIN_SPAN;
    }
  }
  windowLow = clampedLow;
  windowHigh = clampedHigh;
  notifyWindowChange();
  updateHistogramUI();
  if (emit) {
    applyImageAdjustments();
  }
}

function handleHistogramPointerDown(evt) {
  if (!histogramCanvas) {
    return;
  }
  evt.preventDefault();
  histogramCanvas.setPointerCapture(evt.pointerId);
  const rect = histogramCanvas.getBoundingClientRect();
  const width = rect.width;
  const height = rect.height;
  const x = Math.min(Math.max(evt.clientX - rect.left, 0), width);
  const y = Math.min(Math.max(evt.clientY - rect.top, 0), height);
  const intensity = (x / width) * 255;
  const lowX = (windowLow / 255) * width;
  const highX = (windowHigh / 255) * width;
  const threshold = HIST_HANDLE_THRESHOLD;
  histDragTarget = null;
  if (windowHigh > windowLow) {
    const curveY = gammaCurveY(intensity, width, height);
    if (intensity >= windowLow && intensity <= windowHigh && Math.abs(y - curveY) <= threshold) {
      histDragTarget = 'gamma';
    }
  }
  if (!histDragTarget && Math.abs(x - lowX) <= threshold) {
    histDragTarget = 'low';
  } else if (!histDragTarget && Math.abs(x - highX) <= threshold) {
    histDragTarget = 'high';
  } else if (!histDragTarget && x > lowX && x < highX) {
    histDragTarget = 'range';
    histDragOffset = histogramValueFromEvent(evt) - windowLow;
  } else if (!histDragTarget) {
    histDragTarget = Math.abs(x - lowX) < Math.abs(x - highX) ? 'low' : 'high';
  }
  if (histDragTarget !== 'range') {
    histDragOffset = 0;
  }
  updateHistogramCursor(evt);
  handleHistogramPointerMove(evt);
}

function handleHistogramPointerMove(evt) {
  if (!histogramCanvas) {
    return;
  }
  if (!histDragTarget) {
    updateHistogramCursor(evt);
    return;
  }
  evt.preventDefault();
  const value = histogramValueFromEvent(evt);
  if (histDragTarget === 'low') {
    setWindowBounds(Math.min(value, windowHigh - WINDOW_MIN_SPAN), windowHigh);
  } else if (histDragTarget === 'high') {
    setWindowBounds(windowLow, Math.max(value, windowLow + WINDOW_MIN_SPAN));
  } else if (histDragTarget === 'range') {
    const span = windowHigh - windowLow;
    let newLow = value - histDragOffset;
    newLow = Math.max(0, Math.min(255 - span, newLow));
    setWindowBounds(newLow, newLow + span);
  } else if (histDragTarget === 'gamma') {
    if (windowHigh > windowLow) {
      const rect = histogramCanvas.getBoundingClientRect();
      const height = rect.height;
      const width = rect.width;
      // the curve through the pointer, in the curve's inset frame: y = t^gamma
      const F = histCurveFrame(width, height);
      let t = histCurveT(evt.clientX - rect.left, F);
      if (imageInverted) t = 1 - t;
      t = Math.min(Math.max(t, 0.0001), 0.9999);
      const yRatio = Math.min(Math.max((F.y0 - (evt.clientY - rect.top)) / (F.y0 - F.y1), 0.0001), 0.9999);
      let newGamma = Math.log(yRatio) / Math.log(t);
      if (!Number.isFinite(newGamma) || newGamma <= 0) {
        newGamma = currentGamma;
      }
      setGamma(newGamma);
    }
  }
  updateHistogramCursor(evt);
}

function handleHistogramPointerUp(evt) {
  if (!histogramCanvas) {
    return;
  }
  evt.preventDefault();
  histogramCanvas.releasePointerCapture(evt.pointerId);
  histDragTarget = null;
  histDragOffset = 0;
  updateHistogramCursor(evt);
}

function updateHoverInfo(point) {
  const valueTarget = hoverValueDisplay || hoverInfo;
  const coordTarget = hoverCoordDisplay || hoverInfo;
  if (!point || !originalImageData) {
    cursorInsideImage = false;
    if (valueTarget) {
      valueTarget.textContent = 'Y: --, X: --, Val: --';
    }
    if (coordTarget && coordTarget !== valueTarget) {
      coordTarget.textContent = '';
    }
    if (histogramValueMarker) {
      histogramValueMarker.style.opacity = '0';
    }
    updateCursor();
    return;
  }
  const rawX = point.x;
  const rawY = point.y;
  if (rawX < 0 || rawY < 0 || rawX >= imgWidth || rawY >= imgHeight) {
    cursorInsideImage = false;
    if (valueTarget) {
      valueTarget.textContent = 'Y: --, X: --, Val: --';
    }
    if (coordTarget && coordTarget !== valueTarget) {
      coordTarget.textContent = '';
    }
    clearHoverPreview();
    if (histogramValueMarker) {
      histogramValueMarker.style.opacity = '0';
    }
    updateCursor();
    return;
  }
  const x = Math.min(imgWidth - 1, Math.max(0, Math.round(rawX)));
  const y = Math.min(imgHeight - 1, Math.max(0, Math.round(rawY)));
  const idx = (y * imgWidth + x) * 4;
  const r = originalImageData.data[idx];
  const g = originalImageData.data[idx + 1];
  const b = originalImageData.data[idx + 2];
  // grayscale: the value in the data's own units (from the 16-bit copy); the
  // marker position stays on the histogram's 0..255 axis
  const axis = (!CONFIG.isRgb && sourceU16) ? (sourceU16[y * imgWidth + x] / 65535) * 255 : r;
  const value = CONFIG.isRgb ? `${r}, ${g}, ${b}` : (sourceU16 ? windowValueLabel(axis) : r);
  cursorInsideImage = true;
  if (valueTarget) {
    valueTarget.textContent = 'Y: ' + y + ', X: ' + x + ', Val: ' + value;
  }
  if (coordTarget && coordTarget !== valueTarget) {
    coordTarget.textContent = '';
  }
  if (histogramValueMarker && !CONFIG.isRgb) {
    const v = Math.max(0, Math.min(255, Number(axis)));
    const frac = v / 255;
    histogramValueMarker.style.left = `calc(${(frac * 100).toFixed(2)}% - 1px)`;
    histogramValueMarker.style.opacity = '1';
  } else if (histogramValueMarker) {
    histogramValueMarker.style.opacity = '0';
  }
  updateCursor();
}

function handleBrushDoubleTapOnDown(evt, pointer, world) {
  if (!evt || tool !== 'brush' || eraseActive) {
    return null;
  }
  const type = evt.pointerType || (pointerState.isStylusPointer(evt) ? 'pen' : 'mouse');
  if (type !== 'pen' && type !== 'mouse') {
    return null;
  }
  const maxInterval = type === 'pen'
    ? BRUSH_DOUBLE_TAP_MAX_INTERVAL_STYLUS_MS
    : BRUSH_DOUBLE_TAP_MAX_INTERVAL_MOUSE_MS;
  const now = perfNow();
  const lastTime = brushTapHistory[type] || 0;
  const lastPos = brushTapLastPos[type];
  const pointerPos = { x: pointer.x, y: pointer.y };
  brushTapHistory[type] = now;
  brushTapLastPos[type] = pointerPos;
  if (!lastTime || (now - lastTime) > maxInterval) {
    brushTapUndoBaseline = typeof ViewerHistory.getUndoCount === 'function'
      ? ViewerHistory.getUndoCount()
      : null;
    return null;
  }
  if (lastPos) {
    const dp = Math.hypot(pointerPos.x - lastPos.x, pointerPos.y - lastPos.y);
    if (dp > BRUSH_DOUBLE_TAP_MAX_POINTER_DISTANCE) {
      brushTapUndoBaseline = typeof ViewerHistory.getUndoCount === 'function'
        ? ViewerHistory.getUndoCount()
        : null;
      return null;
    }
  }
  brushTapHistory[type] = 0;
  brushTapLastPos[type] = null;
  return {
    pointerType: type,
    pointerId: evt.pointerId,
    world: { x: world.x, y: world.y },
    undoBaseline: brushTapUndoBaseline,
  };
}

function updateColorModeLabel() {
  if (!colorMode) {
    return;
  }
  const mode = nColorActive ? 'N-Color' : 'Palette';
  colorMode.textContent = 'Mask Colors: ' + mode + " (toggle with 'N')";
}


// The label coloring switch shows one of three modes, from the two states the app
// keeps: N-color on; or off with the labels shuffled; or off in label order.
function labelColorMode() {
  return nColorActive ? 'ncolor' : (labelShuffle ? 'shuffle' : 'sequential');
}
function syncLabelColorMode() {
  ViewerLabelPane.showColorMode(ncolorSubsection, labelColorModeToggle, labelColorMode());
}

function updateNColorPanel() {
  if (!cmapPanel || typeof nColorActive === 'undefined') {
    return;
  }
  syncLabelColorMode();
  cmapPanel.classList.toggle('ncolor-active', Boolean(nColorActive));
  // Also update the subsection visibility
  if (ncolorSubsection) {
    ncolorSubsection.classList.toggle('ncolor-active', Boolean(nColorActive));
  }
}

function renderNColorSwatches() {
  if (!ncolorSwatches) {
    return;
  }
  const palette = nColorPaletteColors.length ? nColorPaletteColors : generateNColorSwatches(DEFAULT_NCOLOR_COUNT);
  ViewerLabelPane.showSwatches(ncolorSwatches, palette, (next) => setNColorPaletteColors(next, { render: true }));
  // Update colormap preview
  updateNColorColormapPreview();
}

/**
 * Update the N-color colormap preview pill with current palette colors.
 */
function updateNColorColormapPreview() {
  // Now handled by updateCmapPanelUI for the unified preview
  updateCmapPanelUI();
}

/**
 * Update the instance colormap preview pill with current colormap.
 */
function updateInstanceColormapPreview() {
  // Now handled by updateCmapPanelUI for the unified preview
  updateCmapPanelUI();
}

function setNColorPaletteColors(colors, { render = true, schedule = true } = {}) {
  nColorPaletteColors = Array.isArray(colors) ? colors.map((c) => c.slice(0, 3)) : [];
  if (render) {
    renderNColorSwatches();
  }
  if (nColorActive) {
    clearColorCaches();
    markPaletteDirty();
    if (isWebglPipelineActive()) {
      markMaskTextureFullDirty();
      markOutlineTextureFullDirty();
    } else {
      redrawMaskCanvas();
    }
    draw();
  }
  if (schedule) {
    scheduleStateSave();
  }
}

function buildPaletteTextureData() {
  return ViewerColormap.buildPaletteTextureData({
    nColorActive: nColorActive,
    paletteColors: nColorPaletteColors,
    defaultCount: DEFAULT_NCOLOR_COUNT,
    colormap: labelColormap,
    shuffle: labelShuffle,
    seed: labelShuffleSeed,
    hueOffset: nColorHueOffset,
    labels: sequentialLabelSlots(),
  });
}

// The label palette changed (coloring mode, colormap, shuffle seed, N-color
// colors): the 2D view re-uploads it on its next draw, and a volume's 3D view is
// told once per change batch so its label colors stay the same as the slice's.
function markPaletteDirty() {
  paletteTextureDirty = true;
  if (markPaletteDirty.queued || typeof window.__viewerVolumePaletteChanged !== 'function') return;
  markPaletteDirty.queued = true;
  queueMicrotask(() => {
    markPaletteDirty.queued = false;
    try { window.__viewerVolumePaletteChanged(); } catch (e) { /* the 3D view is optional */ }
  });
}
// the label palette as the 2D view's texture bytes (RGBA8, label l at entry l % 1024)
window.__viewerLabelPalette = () => buildPaletteTextureData();

function updatePaletteTextureIfNeeded() {
  if (!paletteTextureDirty) return;
  if (!isWebglPipelineActive() || !webglPipeline || !webglPipeline.paletteTexture) return;
  const { gl } = webglPipeline;
  const data = buildPaletteTextureData();
  gl.bindTexture(gl.TEXTURE_2D, webglPipeline.paletteTexture);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PALETTE_TEXTURE_SIZE, 1, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
  paletteTextureDirty = false;
}

function updateLabelShuffleControls() {
  syncLabelColorMode();
  if (!labelShuffleToggle) {
    return;
  }
  if (labelShuffleSeedInput) {
    labelShuffleSeedInput.disabled = !labelShuffle;
  }
}

function formatLabelsFromCurrentMask() {
  return new Promise((resolve) => {
    try {
      // View, not deep copy (issue #6).
      const bytes = new Uint8Array(maskValues.buffer, maskValues.byteOffset, maskValues.byteLength);
      const b64 = base64FromUint8(bytes);
      const payload = { mask: b64, width: imgWidth, height: imgHeight };
      const applyMapping = (obj) => {
        try {
          if (!obj || !obj.mask) { resolve(false); return; }
          const bin = atob(obj.mask);
          if (bin.length !== maskValues.length * 4) { resolve(false); return; }
          const buffer = new ArrayBuffer(bin.length);
          const arr = new Uint8Array(buffer);
          for (let i = 0; i < bin.length; i += 1) arr[i] = bin.charCodeAt(i);
          const labels = new Uint32Array(buffer);
          let hasNonZero = false;
          for (let i = 0; i < labels.length; i += 1) {
            maskValues[i] = labels[i];
            if (labels[i] > 0) {
              hasNonZero = true;
            }
          }
          maskHasNonZero = hasNonZero;
          clearColorCaches();
          markPaletteDirty();
          if (isWebglPipelineActive()) {
            markMaskTextureFullDirty();
            markOutlineTextureFullDirty();
          } else {
            redrawMaskCanvas();
          }
          draw();
          resolve(true);
        } catch (e) { resolve(false); }
      };
      if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.format_labels === 'function') {
        window.pywebview.api.format_labels(payload).then(applyMapping).catch((err) => {
          console.warn('[format_labels] pywebview call failed:', err);
          resolve(false);
        });
        return;
      }
      if (typeof fetch === 'function') {
        fetch('/api/format_labels', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
          .then((res) => (res.ok ? res.json() : Promise.reject(new Error('HTTP ' + res.status))))
          .then(applyMapping)
          .catch((err) => { console.warn('[format_labels] fetch failed:', err); resolve(false); });
        return;
      }
      resolve(false);
    } catch (err) {
      console.warn('[format_labels] unexpected error:', err);
      resolve(false);
    }
  });
}

// N-color OFF on a 2D mask: rebuild cell labels from the current color groups.
// Each 4-connected region of one group is a cell. It keeps the label it had when
// N-color was switched on (the saved label of that group covering most of it),
// so strokes painted in N-color mode extend, merge, or erase cells just as they
// looked; a region with no saved label of its own group becomes a new cell.
function instanceLabelsFromGroups(groups, saved, width, height) {
  const n = groups.length;
  const out = new Uint32Array(n);
  const haveSaved = Boolean(saved && saved.length === n);
  let nextLabel = 1;
  // each saved label's group when N-color went on (majority over its pixels)
  const groupOf = new Map();
  if (haveSaved) {
    const votes = new Map();
    for (let i = 0; i < n; i += 1) {
      const l = saved[i] | 0;
      if (l <= 0) continue;
      if (l >= nextLabel) nextLabel = l + 1;
      const g = groups[i] | 0;
      if (g <= 0) continue;
      let v = votes.get(l);
      if (!v) { v = new Map(); votes.set(l, v); }
      v.set(g, (v.get(g) || 0) + 1);
    }
    votes.forEach((v, l) => {
      let best = 0; let bestN = -1;
      v.forEach((c, g) => { if (c > bestN) { bestN = c; best = g; } });
      groupOf.set(l, best);
    });
  }
  const seen = new Uint8Array(n);
  const stack = new Int32Array(n);
  const members = new Int32Array(n);
  for (let s = 0; s < n; s += 1) {
    const g = groups[s] | 0;
    if (g <= 0 || seen[s]) continue;
    let top = 0; let count = 0;
    stack[top++] = s; seen[s] = 1;
    const tally = new Map();
    while (top > 0) {
      const i = stack[--top];
      members[count++] = i;
      if (haveSaved) {
        const l = saved[i] | 0;
        if (l > 0 && groupOf.get(l) === g) tally.set(l, (tally.get(l) || 0) + 1);
      }
      const x = i % width; const y = (i - x) / width;
      if (x > 0 && !seen[i - 1] && (groups[i - 1] | 0) === g) { seen[i - 1] = 1; stack[top++] = i - 1; }
      if (x < width - 1 && !seen[i + 1] && (groups[i + 1] | 0) === g) { seen[i + 1] = 1; stack[top++] = i + 1; }
      if (y > 0 && !seen[i - width] && (groups[i - width] | 0) === g) { seen[i - width] = 1; stack[top++] = i - width; }
      if (y < height - 1 && !seen[i + width] && (groups[i + width] | 0) === g) { seen[i + width] = 1; stack[top++] = i + width; }
    }
    let label = 0; let bestN = 0;
    tally.forEach((c, l) => { if (c > bestN || (c === bestN && l < label)) { bestN = c; label = l; } });
    if (!label) label = nextLabel++;
    for (let k = 0; k < count; k += 1) out[members[k]] = label;
  }
  return out;
}

// The cell labels of a 2D mask, whatever the coloring mode shows.
function currentCellLabels() {
  if (!nColorActive) return maskValues;
  const saved = (nColorInstanceMask && nColorInstanceMask.length === maskValues.length) ? nColorInstanceMask : null;
  return instanceLabelsFromGroups(maskValues, saved, imgWidth, imgHeight);
}

// Save: write the masks to a TIFF file next to the image, and say where.
let saveMasksStatusTimer = null;
function showSaveMasksStatus(text, title) {
  const el = document.getElementById('saveMasksStatus');
  if (!el) return;
  el.textContent = text;
  el.title = title || '';
  el.hidden = false;
  clearTimeout(saveMasksStatusTimer);
  saveMasksStatusTimer = setTimeout(() => { el.hidden = true; }, 10000);
}
async function saveMasks() {
  saveViewerState({ immediate: true }).catch(() => {});
  flashButton(saveStateButton);
  try {
    const volume = typeof window.__viewerVolumeActive === 'function' && window.__viewerVolumeActive();
    const labels = volume ? null : currentCellLabels();
    const query = new URLSearchParams({ width: imgWidth, height: imgHeight, path: currentImagePath || '' });
    const res = await fetch('/api/save_mask/' + encodeURIComponent(sessionId) + '?' + query, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: labels ? new Uint8Array(labels.buffer, labels.byteOffset, labels.byteLength) : null,
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.detail || out.error || 'HTTP ' + res.status);
    if (out.download) {
      const link = document.createElement('a');
      link.href = out.download;
      link.download = out.name;
      document.body.appendChild(link);
      link.click();
      link.remove();
    }
    showSaveMasksStatus((out.download ? 'Downloaded ' : 'Saved ') + out.name, out.path || '');
  } catch (err) {
    showSaveMasksStatus('Not saved. ' + (err && err.message ? err.message : err));
  }
}

// A volume: the server holds the cell labels, so switching the coloring mode
// only reloads the slice as groups (N-color) or labels (shuffled / sequential).
function toggleVolumeColorMode() {
  const prevLabel = currentLabel | 0;
  const turningOn = !nColorActive;
  nColorActive = turningOn;
  nColorInstanceMask = null;
  if (turningOn) {
    const g = window.__viewerVolumeGroupOf ? (window.__viewerVolumeGroupOf(prevLabel) | 0) : 0;
    currentLabel = g > 0 ? g : 1;                     // the chosen cell's color
  } else {
    // a color group is not a cell: start a new one (the next free label)
    const next = window.__viewerVolumeNextLabel ? (window.__viewerVolumeNextLabel() | 0) : 0;
    currentLabel = next > 0 ? next : 1;
  }
  if (autoNColorToggle) autoNColorToggle.checked = nColorActive;
  Promise.resolve(window.__viewerVolumeColorModeChanged()).catch(() => {}).then(() => {
    if (currentLabel > currentMaxLabel) currentMaxLabel = currentLabel;
    sequentialLabels = null;
    clearColorCaches();
    markPaletteDirty();
    if (isWebglPipelineActive()) {
      markMaskTextureFullDirty();
      markOutlineTextureFullDirty();
    } else {
      redrawMaskCanvas();
    }
    updateMaskLabel();
    updateColorModeLabel();
    updateNColorPanel();
    draw();
    scheduleStateSave();
  });
}

function toggleColorMode() {
  if (typeof window.__viewerVolumeActive === 'function' && window.__viewerVolumeActive()
      && typeof window.__viewerVolumeColorModeChanged === 'function') {
    toggleVolumeColorMode();
    return;
  }
  if (!nColorActive) {
    // ON: compute groups from current mask and write into maskValues.
    lastLabelBeforeNColor = currentLabel;
    const prevLabel = currentLabel | 0;
    showNColorGroups().then(() => {
      // Repaint outlines with new palette without changing the graph
      rebuildOutlineFromAffinity();
      // Preserve currentLabel if valid in group space; otherwise default to 1
      try {
        let maxGroup = 0;
        for (let i = 0, n = maskValues.length; i < n; i += Math.max(1, Math.floor(n / 2048))) {
          const g = maskValues[i] | 0; if (g > maxGroup) maxGroup = g;
        }
        // Fallback full scan if sample returned 0
        if (maxGroup === 0) {
          for (let i = 0; i < maskValues.length; i += 1) { const g = maskValues[i] | 0; if (g > maxGroup) maxGroup = g; }
        }
        if (!(prevLabel >= 1 && prevLabel <= maxGroup)) {
          currentLabel = maxGroup >= 1 ? 1 : 0;
        }
      } catch (_) { currentLabel = 1; }
      updateMaskLabel();
      updateColorModeLabel();
      markPaletteDirty();
      if (autoNColorToggle) autoNColorToggle.checked = nColorActive;
      updateNColorPanel();
      draw();
      scheduleStateSave();
    });
    return;
  }
  // OFF: rebuild the cell labels from the current groups and the labels saved
  // when N-color went on. (Restoring the saved mask as is dropped every edit
  // made in N-color mode.)
  const prevLabel = currentLabel | 0;
  const savedInstance = (nColorInstanceMask && nColorInstanceMask.length === maskValues.length)
    ? nColorInstanceMask
    : null;

  if (savedInstance) {
    const labels = instanceLabelsFromGroups(maskValues, savedInstance, imgWidth, imgHeight);
    let nz = false;
    for (let i = 0; i < labels.length; i += 1) { if (labels[i]) { nz = true; break; } }
    log('[ncolor] OFF: rebuilt cell labels from the groups and the saved labels');
    maskValues.set(labels);
    maskHasNonZero = nz;
    nColorActive = false;
    nColorInstanceMask = null;
    if (paintingApi && typeof paintingApi.rebuildComponents === 'function') paintingApi.rebuildComponents();
  } else {
    // No saved mask - fall back to relabeling from affinity (legacy behavior)
    log('[ncolor] OFF: no saved instance mask, falling back to relabelFromAffinity');
    if (!affinityGraphInfo || !affinityGraphInfo.values) {
      if (savedAffinityGraphPayload && savedAffinityGraphPayload.encoded) {
        applyAffinityGraphPayload(savedAffinityGraphPayload);
      } else {
        rebuildLocalAffinityGraph();
      }
    }
    relabelFromAffinity()
      .then((ok) => {
        if (!ok) {
          // no plugin relabel: each connected region of one group is a cell
          log('[ncolor] OFF: relabel unavailable, labeling the connected regions of each group');
          maskValues.set(instanceLabelsFromGroups(maskValues, null, imgWidth, imgHeight));
          if (paintingApi && typeof paintingApi.rebuildComponents === 'function') paintingApi.rebuildComponents();
        }
        nColorActive = false;
        nColorInstanceMask = null;
        finishNColorOff(prevLabel);
      })
      .catch((err) => {
        console.warn('N-color OFF relabel failed', err);
        nColorActive = false;
        nColorInstanceMask = null;
        finishNColorOff(prevLabel);
      });
    return; // async path
  }

  // Synchronous path - finish immediately
  finishNColorOff(prevLabel);

  function finishNColorOff(prevLabel) {
    // CRITICAL: Update currentMaxLabel to reflect actual labels in restored mask
    updateMaxLabelFromMask();
    clearColorCaches();
    markPaletteDirty();
    if (isWebglPipelineActive()) {
      markMaskTextureFullDirty();
      markOutlineTextureFullDirty();
    } else {
      redrawMaskCanvas();
    }
    // Preserve currentLabel if still present; else default to 1
    try {
      let found = false;
      if (prevLabel > 0) {
        for (let i = 0; i < maskValues.length; i += Math.max(1, Math.floor(maskValues.length / 2048))) {
          if ((maskValues[i] | 0) === prevLabel) { found = true; break; }
        }
        if (!found) {
          for (let i = 0; i < maskValues.length; i += 1) { if ((maskValues[i] | 0) === prevLabel) { found = true; break; } }
        }
      }
      if (!found) {
        currentLabel = 1;
      }
    } catch (_) { currentLabel = 1; }
    updateMaskLabel();
    updateColorModeLabel();
    markPaletteDirty();
    if (autoNColorToggle) autoNColorToggle.checked = nColorActive;
    updateNColorPanel();
    draw();
    scheduleStateSave();
  }
}


// buildLinksFromCurrentGraph removed: we keep a single connectivity source based on raw labels only

function getSegmentationSettingsPayload() {
  // Source params from the active plugin's dynamically-rendered widgets.
  // Falls back to {} when no plugin is loaded (panel is absent from DOM).
  const payload = {};
  if (typeof ViewerPluginPanel !== 'undefined') {
    Object.assign(payload, ViewerPluginPanel.getParams());
    const model = ViewerPluginPanel.getModel();
    if (model) payload.model = model;
  }
  if (useGpuToggle && ViewerPluginPanel && ViewerPluginPanel.hasCapability('set_use_gpu')) {
    payload.use_gpu = Boolean(useGpuToggle.checked);
  }
  if (customSegmentationModelPath) {
    payload.model_path = customSegmentationModelPath;
  }
  if (sessionId) {
    payload.sessionId = sessionId;
  }
  if (currentImagePath) {
    payload.image_path = currentImagePath;
  }
  return payload;
}


const overlayUpdateThrottleMs = 140;
const DEBUG_AFFINITY = (typeof window !== 'undefined' && Boolean(window.__DEBUG_AFFINITY));

function debugAffinity(message) {
  if (!DEBUG_AFFINITY || typeof log !== 'function') {
    return;
  }
  log(message);
}
let lastRebuildTime = 0;
let INTERACTIVE_REBUILD_INTERVAL = 120;
let lastRebuildDuration = 120;

// Incremental painting pipeline
// immediate redraw path (no incremental mask pipeline)

function scheduleMaskRebuild({ interactive = false } = {}) {
  // Avoid kicking off expensive recomputes while the user is painting.
  if (isPainting) {
    pendingMaskRebuild = true;
    return;
  }
  if (!canRebuildMask) {
    if (!isSegmenting) {
      runSegmentation();
    }
    return;
  }
  const now = Date.now();
  if (interactive && !isSegmenting && (now - lastRebuildTime) >= INTERACTIVE_REBUILD_INTERVAL) {
    pendingMaskRebuild = false;
    triggerMaskRebuild(true);
    return;
  }
  pendingMaskRebuild = true;
  if (segmentationUpdateTimer !== null) {
    clearTimeout(segmentationUpdateTimer);
  }
  let delay = SEGMENTATION_UPDATE_DELAY;
  if (interactive) {
    const elapsed = now - lastRebuildTime;
    const remaining = Math.max(10, INTERACTIVE_REBUILD_INTERVAL - elapsed);
    delay = Math.min(Math.max(10, remaining), SEGMENTATION_UPDATE_DELAY);
  }
  segmentationUpdateTimer = setTimeout(() => {
    segmentationUpdateTimer = null;
    if (isSegmenting) {
      return;
    }
    pendingMaskRebuild = false;
    triggerMaskRebuild(interactive);
  }, delay);
}

async function requestMaskRebuild() {
  const payload = getSegmentationSettingsPayload();
  payload.mode = 'recompute';
  if (window.pywebview && window.pywebview.api) {
    const api = window.pywebview.api;
    if (typeof api.resegment === 'function') {
      return api.resegment(payload);
    }
    if (typeof api.segment === 'function') {
      return api.segment(payload);
    }
  }
  // AbortController + timeout via shared helper (issue #5).
  let response = await _fetchSegmentationEndpoint('/api/resegment', payload);
  if (!response.ok) {
    if (response.status === 404) {
      response = await _fetchSegmentationEndpoint('/api/segment', payload);
    }
    if (!response.ok) {
      throw new Error('HTTP ' + response.status);
    }
  }
  return response.json();
}

async function triggerMaskRebuild(interactive = false) {
  // Defer rebuilds during paint to keep interactions smooth and to avoid
  // overwriting in-progress edits with async responses.
  if (isPainting) {
    pendingMaskRebuild = true;
    return;
  }
  if (!canRebuildMask) {
    return;
  }
  if (isSegmenting) {
    pendingMaskRebuild = true;
    return;
  }
  pendingMaskRebuild = false;
  isSegmenting = true;
  const startTime = Date.now();
  setSegmentStatus('Updating mask…');
  try {
    const raw = await requestMaskRebuild();
    const payload = typeof raw === 'string' ? JSON.parse(raw) : raw;
    if (payload && payload.error) {
      throw new Error(payload.error);
    }
    await showSegmentation(payload);
    setSegmentStatus('Masks updated.');
    const endTime = Date.now();
    lastRebuildTime = endTime;
    const duration = Math.max(1, endTime - startTime);
    lastRebuildDuration = duration;
    if (interactive) {
      INTERACTIVE_REBUILD_INTERVAL = Math.max(10, Math.min(200, duration));
    } else {
      INTERACTIVE_REBUILD_INTERVAL = Math.max(20, Math.min(300, duration));
    }
  } catch (err) {
    const message = err && err.message ? err.message : err;
    setSegmentStatus('Mask update failed: ' + message, true);
    if (typeof message === 'string' && message.toLowerCase().includes('no cached segmentation data available')) {
      canRebuildMask = false;
    }
  } finally {
    isSegmenting = false;
    if (pendingMaskRebuild && segmentationUpdateTimer === null) {
      const shouldRetry = pendingMaskRebuild;
      pendingMaskRebuild = false;
      if (shouldRetry) {
        scheduleMaskRebuild();
      }
    }
  }
}

function updateOverlayImages(payload) {
  if (!payload) {
    return;
  }
  // Reveal/hide host-rendered overlay toggles based on which extras keys
  // came back in this segment response. Re-resolve the toggle DOM refs in
  // case ViewerPluginPanel just (re)mounted them.
  if (typeof ViewerPluginPanel !== 'undefined'
      && typeof ViewerPluginPanel.setOverlayAvailability === 'function') {
    ViewerPluginPanel.setOverlayAvailability(payload);
  }
  _resolveOverlayToggles();
  if (Object.prototype.hasOwnProperty.call(payload, 'flowOverlay')) {
    setOverlayImage('flow', payload.flowOverlay);
  }
  if (Object.prototype.hasOwnProperty.call(payload, 'distanceOverlay')) {
    setOverlayImage('distance', payload.distanceOverlay);
  }
}

function setOverlayImage(kind, dataUrl) {
  const isFlow = kind === 'flow';
  const isDistance = kind === 'distance';
  if (!isFlow && !isDistance) {
    return;
  }
  const toggle = isFlow ? flowOverlayToggle : distanceOverlayToggle;
  const currentSource = isFlow ? flowOverlaySource : distanceOverlaySource;
  const currentImage = isFlow ? flowOverlayImage : distanceOverlayImage;
  if (!toggle) {
    return;
  }
  if (!dataUrl) {
    toggle.checked = false;
    toggle.disabled = true;
    if (isFlow) {
      flowOverlayImage = null;
      flowOverlaySource = null;
      showFlowOverlay = false;
    } else if (isDistance) {
      distanceOverlayImage = null;
      distanceOverlaySource = null;
      showDistanceOverlay = false;
    }
    if (isWebglPipelineActive()) {
      updateOverlayTexture(kind, null);
    }
    draw();
    return;
  }
  const url = typeof dataUrl === 'string' && dataUrl.startsWith('data:')
    ? dataUrl
    : 'data:image/png;base64,' + dataUrl;
  if (url === currentSource && currentImage && currentImage.complete) {
    if (isWebglPipelineActive()) {
      updateOverlayTexture(kind, currentImage);
    }
    toggle.disabled = false;
    if (toggle.checked) {
      if (isFlow) {
        showFlowOverlay = true;
      } else if (isDistance) {
        showDistanceOverlay = true;
      }
      draw();
    }
    return;
  }
  const image = new Image();
  image.onload = () => {
    if (isFlow) {
      flowOverlayImage = image;
      flowOverlaySource = url;
      if (toggle.checked) {
        showFlowOverlay = true;
      }
    } else if (isDistance) {
      distanceOverlayImage = image;
      distanceOverlaySource = url;
      if (toggle.checked) {
        showDistanceOverlay = true;
      }
    }
    if (isWebglPipelineActive()) {
      updateOverlayTexture(kind, image);
    }
    toggle.disabled = false;
    draw();
  };
  image.onerror = () => {
    if (isFlow) {
      flowOverlayImage = null;
      flowOverlaySource = null;
      showFlowOverlay = false;
    } else if (isDistance) {
      distanceOverlayImage = null;
      distanceOverlaySource = null;
      showDistanceOverlay = false;
    }
    if (isWebglPipelineActive()) {
      updateOverlayTexture(kind, null);
    }
    toggle.checked = false;
    toggle.disabled = true;
    draw();
  };
  toggle.disabled = true;
  image.src = url;
}

function setSegmentStatus(message, isError = false) {
  if (!segmentStatus) segmentStatus = document.getElementById('segmentStatus');
  if (!segmentStatus) {
    return;
  }
  segmentStatus.textContent = message || '';
  segmentStatus.style.color = isError ? '#ff8a8a' : '#9aa';
}


function updatePointsOverlayBuffers() {
  if (!pointsOverlay || !pointsOverlay.enabled) {
    return;
  }
  const gl = pointsOverlay.gl;
  if (!pointsOverlay.positionBuffer || !pointsOverlay.colorBuffer) {
    return;
  }
  if (!pointsOverlay || !pointsOverlay.pointsPositions || !pointsOverlay.pointsColors || !pointsOverlay.pointsCount) {
    pointsOverlay.pointsCount = 0;
    gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(), gl.STATIC_DRAW);
    return;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.positionBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, pointsOverlay.pointsPositions, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, pointsOverlay.colorBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, pointsOverlay.pointsColors, gl.STATIC_DRAW);
  pointsOverlay.pointsCount = pointsOverlay.pointsCount | 0;
  pointsOverlay.width = pointsOverlayData ? (pointsOverlayData.width | 0) : 0;
  pointsOverlay.height = pointsOverlayData ? (pointsOverlayData.height | 0) : 0;
}


function buildVectorOverlayData(pointsPositions, count, width, height) {
  if (!pointsPositions || !count || !maskValues || maskValues.length !== width * height) {
    return null;
  }
  const startPositions = new Float32Array(count * 2);
  let idx = 0;
  for (let y = 0; y < height; y += 1) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x += 1) {
      if (maskValues[rowOffset + x] > 0) {
        if (idx >= count) {
          break;
        }
        startPositions[idx * 2] = x + 0.5;
        startPositions[idx * 2 + 1] = y + 0.5;
        idx += 1;
      }
    }
    if (idx >= count) {
      break;
    }
  }
  const actual = Math.min(idx, count);
  if (actual <= 0) {
    return null;
  }
  const segmentsPer = 3; // main + 2 arrow wings
  const vertexCount = actual * segmentsPer * 2;
  const positions = new Float32Array(vertexCount * 2);
  const colors = new Uint8Array(vertexCount * 4);
  let v = 0;
  const alpha = 200;
  for (let i = 0; i < actual; i += 1) {
    const sx = startPositions[i * 2];
    const sy = startPositions[i * 2 + 1];
    const ex = pointsPositions[i * 2];
    const ey = pointsPositions[i * 2 + 1];
    const dx = ex - sx;
    const dy = ey - sy;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    const arrowLen = Math.min(VECTOR_ARROW_LENGTH, len * 0.5);
    const arrowWidth = VECTOR_ARROW_WIDTH;
    const baseX = ex - ux * arrowLen;
    const baseY = ey - uy * arrowLen;
    const px = -uy;
    const py = ux;
    const lx = baseX + px * arrowWidth;
    const ly = baseY + py * arrowWidth;
    const rx = baseX - px * arrowWidth;
    const ry = baseY - py * arrowWidth;

    // main line
    positions[v] = sx; positions[v + 1] = sy; v += 2;
    positions[v] = ex; positions[v + 1] = ey; v += 2;
    // left wing
    positions[v] = ex; positions[v + 1] = ey; v += 2;
    positions[v] = lx; positions[v + 1] = ly; v += 2;
    // right wing
    positions[v] = ex; positions[v + 1] = ey; v += 2;
    positions[v] = rx; positions[v + 1] = ry; v += 2;
  }
  for (let i = 0; i < vertexCount; i += 1) {
    const o = i * 4;
    colors[o] = 255;
    colors[o + 1] = 255;
    colors[o + 2] = 255;
    colors[o + 3] = alpha;
  }
  return {
    positions,
    colors,
    vertexCount,
    width,
    height,
  };
}

function findNearestPointIndex(world, maxDist = POINT_PICK_RADIUS) {
  if (!pointsOverlay || !pointsOverlay.pointsPositions || !pointsOverlay.pointsCount) {
    return -1;
  }
  const positions = pointsOverlay.pointsPositions;
  let best = -1;
  let bestDist = maxDist;
  for (let i = 0; i < pointsOverlay.pointsCount; i += 1) {
    const dx = positions[i * 2] - world.x;
    const dy = positions[i * 2 + 1] - world.y;
    const d = Math.hypot(dx, dy);
    if (d <= bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

function setPointColor(index, color) {
  if (!pointsOverlay || !pointsOverlay.pointsColors || index < 0) {
    return;
  }
  const colors = pointsOverlay.pointsColors;
  const offset = index * 4;
  colors[offset] = color[0];
  colors[offset + 1] = color[1];
  colors[offset + 2] = color[2];
  colors[offset + 3] = color[3];
  if (webglOverlay && webglOverlay.pointsColors) {
    webglOverlay.pointsColors.set(colors);
  }
  updatePointsOverlayBuffers();
}

function restoreSelectedPoints() {
  if (!selectedPointCoords.length || !pointsOverlay || !pointsOverlay.pointsPositions) {
    return;
  }
  selectedPointIndices = new Set();
  const positions = pointsOverlay.pointsPositions;
  selectedPointCoords.forEach((pt) => {
    let best = -1;
    let bestDist = POINT_PICK_RADIUS;
    for (let i = 0; i < pointsOverlay.pointsCount; i += 1) {
      const dx = positions[i * 2] - pt.x;
      const dy = positions[i * 2 + 1] - pt.y;
      const d = Math.hypot(dx, dy);
      if (d <= bestDist) {
        bestDist = d;
        best = i;
      }
    }
    if (best >= 0) {
      selectedPointIndices.add(best);
      setPointColor(best, POINT_SELECT_COLOR);
    }
  });
}

function togglePointSelectionAt(world) {
  const index = findNearestPointIndex(world);
  if (index < 0) {
    return false;
  }
  const positions = pointsOverlay.pointsPositions;
  const x = positions[index * 2];
  const y = positions[index * 2 + 1];
  if (selectedPointIndices.has(index)) {
    selectedPointIndices.delete(index);
    selectedPointCoords = selectedPointCoords.filter((pt) => Math.hypot(pt.x - x, pt.y - y) > 0.5);
    setPointColor(index, POINT_DEFAULT_COLOR);
  } else {
    selectedPointIndices.add(index);
    selectedPointCoords.push({ x, y });
    setPointColor(index, POINT_SELECT_COLOR);
  }
  return true;
}

function applyPointsPayload(pointsPayload) {
  const gl = webglOverlay && webglOverlay.gl ? webglOverlay.gl : null;
  if (!pointsPayload || !pointsPayload.encoded || !pointsPayload.count) {
    pointsOverlayInfo = null;
    pointsOverlayData = null;
    vectorOverlayInfo = null;
    vectorOverlayData = null;
    selectedPointCoords = [];
    selectedPointIndices = new Set();
    if (pointsOverlay) {
      pointsOverlay.pointsCount = 0;
      pointsOverlay.pointsPositions = null;
      pointsOverlay.pointsColors = null;
      if (vectorOverlay) {
        vectorOverlay.vertexCount = 0;
        vectorOverlay.positions = null;
        vectorOverlay.colors = null;
      }
      if (pointsOverlay.gl && pointsOverlay.positionBuffer) {
        pointsOverlay.gl.bindBuffer(pointsOverlay.gl.ARRAY_BUFFER, pointsOverlay.positionBuffer);
        pointsOverlay.gl.bufferData(pointsOverlay.gl.ARRAY_BUFFER, new Float32Array(), pointsOverlay.gl.STATIC_DRAW);
      }
      if (pointsOverlay.gl && pointsOverlay.colorBuffer) {
        pointsOverlay.gl.bindBuffer(pointsOverlay.gl.ARRAY_BUFFER, pointsOverlay.colorBuffer);
        pointsOverlay.gl.bufferData(pointsOverlay.gl.ARRAY_BUFFER, new Uint8Array(), pointsOverlay.gl.STATIC_DRAW);
      }
      if (pointsOverlay.canvas) {
        pointsOverlay.canvas.style.display = 'none';
        pointsOverlay.canvas.style.opacity = '0';
      }
    }
    if (webglOverlay) { webglOverlay.pointsCount = 0; }
    if (gl && webglOverlay && webglOverlay.pointsPositionBuffer) {
      gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.pointsPositionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(), gl.DYNAMIC_DRAW);
    }
    if (gl && webglOverlay && webglOverlay.pointsColorBuffer) {
      gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.pointsColorBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(), gl.DYNAMIC_DRAW);
    }
    if (pointsOverlayToggle) {
      pointsOverlayToggle.checked = false;
      pointsOverlayToggle.disabled = true;
    }
    if (vectorOverlayToggle) {
      vectorOverlayToggle.checked = false;
      vectorOverlayToggle.disabled = true;
    }
    if (vectorOverlayRow) {
      vectorOverlayRow.style.display = 'none';
    }
    updateOverlayVisibility();
    return;
  }
  const binary = atob(pointsPayload.encoded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const coords = new Float32Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 4));
  const count = pointsPayload.count || Math.floor(coords.length / 2);

  const positions = new Float32Array(count * 2);
  const colors = new Uint8Array(count * 4);
  for (let i = 0; i < count; i += 1) {
    const y = coords[i * 2];
    const x = coords[i * 2 + 1];
    positions[i * 2] = x + 0.5;
    positions[i * 2 + 1] = y + 0.5;
    colors[i * 4] = POINT_DEFAULT_COLOR[0];
    colors[i * 4 + 1] = POINT_DEFAULT_COLOR[1];
    colors[i * 4 + 2] = POINT_DEFAULT_COLOR[2];
    colors[i * 4 + 3] = POINT_DEFAULT_COLOR[3];
  }
  pointsOverlayInfo = {
    width: pointsPayload.width,
    height: pointsPayload.height,
    count,
  };
  pointsOverlayData = pointsPayload;
  if (pointsOverlay) { pointsOverlay.pointsPositions = positions; pointsOverlay.pointsColors = colors; pointsOverlay.pointsCount = count; }
  restoreSelectedPoints();
  if (webglOverlay) { webglOverlay.pointsCount = count; }
  if (webglOverlay) { webglOverlay.pointsPositions = positions; }
  if (webglOverlay) { webglOverlay.pointsColors = colors; }

  const vectorData = buildVectorOverlayData(positions, count, pointsPayload.width, pointsPayload.height);
  vectorOverlayData = vectorData;
  if (vectorOverlay) {
    vectorOverlay.positions = vectorData ? vectorData.positions : null;
    vectorOverlay.colors = vectorData ? vectorData.colors : null;
    vectorOverlay.vertexCount = vectorData ? vectorData.vertexCount : 0;
  }
  if (gl && webglOverlay && webglOverlay.pointsPositionBuffer) {
    gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.pointsPositionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
  }
  if (gl && webglOverlay && webglOverlay.pointsColorBuffer) {
    gl.bindBuffer(gl.ARRAY_BUFFER, webglOverlay.pointsColorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
  }
  if (pointsOverlayToggle) {
    pointsOverlayToggle.disabled = false;
  }
  if (vectorOverlayToggle) {
    vectorOverlayToggle.disabled = !affinitySegEnabled;
  }
  if (vectorOverlayRow) {
    vectorOverlayRow.style.display = affinitySegEnabled ? '' : 'none';
  }
  updatePointsOverlayBuffers();
  updateVectorOverlayBuffers();
  updateVectorOverlayVisibility();
  updateOverlayVisibility();
}

// A payload's mask as one label per pixel (base64 uint32, or one byte per pixel).
function decodeMaskLabels(encoded) {
  const bytes = ViewerState.decodeBase64ToUint8(encoded);
  if (bytes.length === maskValues.length * 4) return new Uint32Array(bytes.buffer);
  if (bytes.length === maskValues.length) return Uint32Array.from(bytes);
  throw new Error('mask size mismatch (' + bytes.length + ' bytes vs expected ' + (maskValues.length * 4) + ')');
}

// Show a mask from the server. In N-color mode its cells are colored first, so
// labels are never drawn in the group palette.
async function showSegmentation(payload) {
  if (nColorActive && payload && payload.mask && !payload.nColorGroups) {
    try {
      const labels = decodeMaskLabels(payload.mask);
      payload.nColorGroups = { labels, ...(await ViewerNColor.color(labels, imgWidth, imgHeight)) };
    } catch (err) {
      console.warn('[ncolor] coloring failed:', err);
    }
  }
  applySegmentationMask(payload);
}

function applySegmentationMask(payload, options = {}) {
  // If a segmentation update comes in while painting, apply it after the stroke
  if (isPainting) {
    pendingSegmentationPayload = payload;
    return;
  }
  if (!payload || !payload.mask) {
    throw new Error('segment payload missing mask');
  }
  if (payload && Object.prototype.hasOwnProperty.call(payload, 'canRebuild')) {
    canRebuildMask = Boolean(payload.canRebuild);
  } else if (!canRebuildMask) {
    canRebuildMask = true;
  }
  const showGroups = nColorActive && !options.forceInstanceMask;
  const groups = showGroups ? payload.nColorGroups : null;  // missing if coloring failed
  const labels = groups ? groups.labels : decodeMaskLabels(payload.mask);
  if (showGroups) nColorInstanceMask = labels;
  if (groups) growNColorPalette(groups.n);
  const values = groups ? groups.colors : labels;
  let changed = false;
  let hasNonZero = false;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    if (maskValues[i] !== value) {
      changed = true;
    }
    maskValues[i] = value;
    if (value > 0) {
      hasNonZero = true;
    }
  }
  if (paintingApi && typeof paintingApi.rebuildComponents === 'function') {
    paintingApi.rebuildComponents();
  }
  maskHasNonZero = hasNonZero;
  // Update max label for dynamic palette sizing
  updateMaxLabelFromMask();
  // Switching to a new mask implicitly leaves current color mode as-is; caller controls nColorActive.
  resetNColorAssignments();
  clearColorCaches();
  // CRITICAL: Must rebuild palette texture to reflect current nColorActive state
  markPaletteDirty();
  if (isWebglPipelineActive()) {
    markMaskTextureFullDirty();
    markOutlineTextureFullDirty();
  } else {
    redrawMaskCanvas();
  }
  updateOverlayImages(payload);
  const hasRemoteAffinity = affinitySegEnabled
    && payload.affinityGraph
    && payload.affinityGraph.encoded;
  if (affinitySegEnabled && !hasRemoteAffinity) {
    console.warn('[affinity] missing affinityGraph in payload', {
      hasAffinitySeg: affinitySegEnabled,
      hasPayload: Boolean(payload.affinityGraph),
      source: affinityGraphSource,
    });
  }
  if (hasRemoteAffinity) {
    savedAffinityGraphPayload = payload.affinityGraph;
    applyAffinityGraphPayload(payload.affinityGraph);
    if (affinityGraphSource === 'remote' && affinityGraphInfo && affinityGraphInfo.values) {
      affinityGraphNeedsLocalRebuild = false;
    }
  } else if (!affinitySegEnabled) {
    savedAffinityGraphPayload = null;
    affinityGraphSource = 'local';
    affinityGraphNeedsLocalRebuild = true;
    rebuildLocalAffinityGraph();
  } else if (!savedAffinityGraphPayload && (!affinityGraphInfo || !affinityGraphInfo.values)) {
    // Cold-start fallback: do not build local graph in affinity mode.
    if (!affinitySegEnabled) {
      affinityGraphSource = 'local';
      affinityGraphNeedsLocalRebuild = true;
      rebuildLocalAffinityGraph();
    }
  }
  applyPointsPayload(payload.points);
  scheduleStateSave();
  draw();
  // If a relabel was requested from a stroke, set currentLabel to the mode over the edited indices
  // If a relabel was requested from a stroke, set currentLabel to the mode over the edited indices
  try {
    const pending = window.__pendingRelabelSelection;
    if (pending && pending.length) {
      const counts = new Map();
      for (let i = 0; i < pending.length; i += 1) {
        const idx = pending[i] | 0;
        if (idx < 0 || idx >= maskValues.length) continue;
        const v = maskValues[idx] | 0;
        if (v > 0) counts.set(v, (counts.get(v) || 0) + 1);
      }
      let best = 0; let bestC = -1;
      counts.forEach((c, v) => { if (c > bestC) { bestC = c; best = v; } });
      if (best > 0) {
        currentLabel = best;
      }
      window.__pendingRelabelSelection = null;
    }
  } catch (_) { /* ignore */ }
  // In single-buffer mode, currentLabel remains valid across updates.
  updateMaskLabel();
  if (!nColorActive) {
    updateColorModeLabel();
  }
  if (!changed) {
    log('mask update returned identical data');
  }
  scheduleStateSave();
}

// Track the in-flight segmentation request so the UI can abort it (issue #5).
const SEGMENTATION_TIMEOUT_MS = 5 * 60 * 1000;  // 5 minutes
let _segmentationController = null;
function cancelSegmentation() {
  if (_segmentationController) {
    try { _segmentationController.abort(); } catch (_) { /* fine */ }
    _segmentationController = null;
  }
}
window.cancelSegmentation = cancelSegmentation;

async function _fetchSegmentationEndpoint(url, payload) {
  cancelSegmentation();  // never let two requests run concurrently
  const controller = new AbortController();
  _segmentationController = controller;
  const timeoutId = setTimeout(() => {
    try { controller.abort(); } catch (_) { /* fine */ }
  }, SEGMENTATION_TIMEOUT_MS);
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    return response;
  } finally {
    clearTimeout(timeoutId);
    if (_segmentationController === controller) {
      _segmentationController = null;
    }
  }
}

async function requestSegmentation() {
  const settings = getSegmentationSettingsPayload();
  if (window.pywebview && window.pywebview.api && window.pywebview.api.segment) {
    return window.pywebview.api.segment(settings);
  }
  const response = await _fetchSegmentationEndpoint('/api/segment', settings);
  if (!response.ok) {
    throw new Error('HTTP ' + response.status);
  }
  return response.json();
}


function setSegmentButtonLoading(active) {
  if (!segmentButton) segmentButton = document.getElementById('segmentButton');
  if (!segmentButton) {
    return;
  }
  if (active) {
    segmentButton.setAttribute('data-loading', 'true');
  } else {
    segmentButton.removeAttribute('data-loading');
  }
}

async function runSegmentation() {
  if (!segmentButton) segmentButton = document.getElementById('segmentButton');
  if (isSegmenting) {
    return;
  }
  isSegmenting = true;
  segmentButton.disabled = true;
  setSegmentButtonLoading(true);
  setSegmentStatus('');
  // Plugin-declared progress target (defaults to #segmentationPanel). The
  // chasing-outline animation runs only here, NOT in triggerMaskRebuild —
  // slider-driven recomputation reuses cached predictions and shouldn't
  // imply a full inference cycle to the user.
  const progressTarget = (window.ViewerPluginPanel
    && window.ViewerPluginPanel.getProgressTarget
    && window.ViewerPluginPanel.getProgressTarget()) || null;
  if (progressTarget) progressTarget.classList.add('is-progress-running');
  try {
    const raw = await requestSegmentation();
    const payload = typeof raw === 'string' ? JSON.parse(raw) : raw;
    if (payload.error) {
      throw new Error(payload.error);
    }
    await showSegmentation(payload);
    if (nColorActive) {
      updateColorModeLabel();
      updateMaskLabel();
      scheduleStateSave();
    }
    setSegmentStatus('Segmentation complete.');
  } catch (err) {
    console.error(err);
    const msg = err && err.message ? err.message : err;
    setSegmentStatus('Segmentation failed: ' + msg, true);
  } finally {
    isSegmenting = false;
    segmentButton.disabled = false;
    setSegmentButtonLoading(false);
    if (progressTarget) progressTarget.classList.remove('is-progress-running');
    if (pendingMaskRebuild && segmentationUpdateTimer === null && canRebuildMask) {
      triggerMaskRebuild().catch((error) => {
        console.error(error);
      });
    }
  }
}

canvas.addEventListener('wheel', (evt) => {
  evt.preventDefault();
  const pointer = getPointerPosition(evt);
  const imagePoint = screenToImage(pointer);
  const deltaY = Number.isFinite(evt.deltaY) ? evt.deltaY : 0;
  const deltaZ = Number.isFinite(evt.deltaZ) ? evt.deltaZ : 0;

  let scaleChanged = false;
  // Safari pinches through its gesture events; skip any ctrl + wheel it sends mid-gesture
  const zoomLog = gestureState && evt.ctrlKey ? 0 : ViewerUI.wheelZoomLog(evt);
  if (zoomLog !== 0) {
    const nextScale = Math.min(Math.max(viewState.scale * Math.exp(zoomLog), 0.1), 40);
    if (nextScale !== viewState.scale) {
      viewState.scale = nextScale;
      scaleChanged = true;
    }
  }

  let rotationApplied = false;
  if (pointerState.options.touch.enableRotate && deltaZ !== 0) {
    wheelRotationBuffer += deltaZ;
    log('wheel gesture deltaY=' + deltaY.toFixed(2) + ' deltaZ=' + deltaZ.toFixed(2) + ' buffer=' + wheelRotationBuffer.toFixed(2));
    const threshold = Math.max(pointerState.options.touch.rotationDeadzoneDegrees || 0, 0);
    if (Math.abs(wheelRotationBuffer) >= threshold) {
      const appliedDegrees = wheelRotationBuffer;
      viewState.rotation = normalizeAngle(viewState.rotation + (appliedDegrees * Math.PI / 180));
      wheelRotationBuffer = 0;
      log('wheel rotation applied ' + appliedDegrees.toFixed(2) + ' deg');
      rotationApplied = true;
    }
  } else if (deltaZ === 0) {
    wheelRotationBuffer = 0;
  }

  if (scaleChanged || rotationApplied) {
    setOffsetForImagePoint(imagePoint, pointer);
    userAdjustedScale = true;
    autoFitPending = false;
    viewStateRestored = false;
    scheduleDraw();
    scheduleStateSave();
  }
}, { passive: false });

function startPointerPan(evt) {
  isPainting = false;
  if (typeof paintingApi.cancelStroke === 'function') {
    paintingApi.cancelStroke();
  }
  isPanning = true;
  lastPoint = getPointerPosition(evt);
  wheelRotationBuffer = 0;
  try {
    canvas.setPointerCapture(evt.pointerId);
    activePointerId = evt.pointerId;
  } catch (_) {
    /* ignore */
  }
  const worldPoint = screenToImage(lastPoint);
  setHoverState(worldPoint, { x: lastPoint.x, y: lastPoint.y });
  updateHoverInfo(worldPoint);
  renderHoverPreview();
}

// Editing labels you cannot see is never intended: block strokes and fills while
// labels are hidden, and say why.
function labelsHiddenBlock() {
  if (maskVisible) return false;
  showViewerHint('Labels are hidden: show them to paint or fill');
  return true;
}
window.__viewerLabelsVisible = () => maskVisible;
let _hintEl = null, _hintT = 0;
function showViewerHint(text) {
  if (!_hintEl) {
    _hintEl = document.createElement('div');
    _hintEl.id = 'viewerHint';
    _hintEl.style.cssText = 'position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:9000;' +
      'padding:6px 12px;border-radius:8px;font:12px -apple-system,system-ui,sans-serif;pointer-events:none;' +
      'background:var(--control-surface);color:var(--panel-text-color);border:1px solid var(--panel-border);' +
      'backdrop-filter:blur(var(--control-blur));transition:opacity .25s;opacity:0;';
    document.body.appendChild(_hintEl);
  }
  _hintEl.textContent = text;
  _hintEl.style.opacity = '1';
  clearTimeout(_hintT);
  _hintT = setTimeout(() => { _hintEl.style.opacity = '0'; }, 1800);
}

function beginBrushStroke(evt, worldPoint) {
  if (labelsHiddenBlock()) return null;
  let result = null;
  if (typeof paintingApi.beginStroke === 'function') {
    result = paintingApi.beginStroke(worldPoint) || null;
  }
  isPainting = true;
  canvas.classList.add('painting');
  updateCursor();
  try {
    canvas.setPointerCapture(evt.pointerId);
    activePointerId = evt.pointerId;
  } catch (_) {
    /* ignore */
  }
  const startPoint = result && result.lastPoint ? result.lastPoint : worldPoint;
  let initialPoint = startPoint;
  if (typeof paintingApi.processPaintQueue === 'function') {
    const processed = paintingApi.processPaintQueue();
    if (processed) {
      initialPoint = processed;
    }
  }
  if (initialPoint) {
    const pointer = getPointerPosition(evt);
    const worldHover = { x: initialPoint.x, y: initialPoint.y };
    const screenHover = pointer ? { x: pointer.x, y: pointer.y } : null;
    setHoverState(worldHover, screenHover);
    drawBrushPreview(worldHover);
    updateHoverInfo(worldHover);
  } else {
    clearHoverState();
    drawBrushPreview(null);
    updateHoverInfo(null);
  }
}

canvas.addEventListener('pointerdown', (evt) => {
  log('pointerdown pointerType=' + evt.pointerType
    + ' button=' + evt.button + ' buttons=' + evt.buttons
    + ' pressure=' + (typeof evt.pressure === 'number' ? evt.pressure.toFixed(3) : '?')
    + ' isPrimary=' + evt.isPrimary
    + ' tilt=' + (evt.tiltX || 0) + ',' + (evt.tiltY || 0)
    + (typeof evt.touchType === 'string' ? ' touchType=' + evt.touchType : ''));
  cursorInsideCanvas = true;
  gestureState = null;
  pointerState.registerPointerDown(evt);
  const pointer = getPointerPosition(evt);
  lastPoint = pointer;
  const world = screenToImage(pointer);
  updateHoverInfo(world);
  const pointerType = evt.pointerType || (pointerState.isStylusPointer(evt) ? 'pen' : 'mouse');
  if (!pendingBrushDoubleTap && tool === 'brush' && (pointerType === 'pen' || pointerType === 'mouse')) {
    const tapTarget = handleBrushDoubleTapOnDown(evt, pointer, world);
    if (tapTarget) {
      pendingBrushDoubleTap = tapTarget;
      return;
    }
  }
  const isStylus = pointerState.isStylusPointer(evt);
  if (isStylus) {
    // Take pointer capture immediately (tldraw pattern): Windows Ink otherwise
    // races its press-and-hold gesture recognition against the stroke and
    // swallows moves. Apple Pencil ignores this — no harm on iPad.
    try {
      canvas.setPointerCapture(evt.pointerId);
      activePointerId = evt.pointerId;
    } catch (_) { /* ignore */ }
    if (!pointerState.options.stylus.allowSimultaneousTouchGestures) {
      if (panPointerId !== null) {
        try {
          canvas.releasePointerCapture(panPointerId);
        } catch (_) {
          /* ignore */
        }
      }
      panPointerId = null;
      touchPointers.clear();
      pinchState = null;
      isPanning = false;
      spacePan = false;
    }
    if (pointerState.isBarrelPanActive()) {
      startPointerPan(evt);
      return;
    }
    const mode = getActiveToolMode();
    if (mode === 'fill') {
      floodFill(world);
      scheduleStateSave();
      return;
    }
    if (mode === 'picker') {
      if (showPointsOverlay && pointsOverlayInfo && togglePointSelectionAt(world)) {
        scheduleStateSave();
        return;
      }
      pickColor(world);
      scheduleStateSave();
      return;
    }
    if (mode === 'erase') {
      startEraseOverride();
    } else if (mode === 'draw' && eraseActive) {
      stopEraseOverride();
    }
    beginBrushStroke(evt, world);
    return;
  }
  if (evt.pointerType === 'touch') {
    handleTouchPointerDown(evt, pointer);
    return;
  }
  const isSecondaryButton = evt.button === 2
    || (evt.buttons & 2) !== 0
    || (evt.ctrlKey && evt.button === 0);
  if (isSecondaryButton && pointerState.options.mouse.secondaryPan) {
    if (typeof evt.preventDefault === 'function') {
      evt.preventDefault();
    }
    startPointerPan(evt);
    return;
  }
  if (evt.button === 0) {
    if (spacePan) {
      startPointerPan(evt);
      return;
    }
    if (!pointerState.options.mouse.primaryDraw) {
      startPointerPan(evt);
      return;
    }
    if (tool === 'fill') {
      floodFill(world);
      return;
    }
    if (tool === 'picker') {
      if (showPointsOverlay && pointsOverlayInfo && togglePointSelectionAt(world)) {
        scheduleStateSave();
        return;
      }
      pickColor(world);
      return;
    }
    beginBrushStroke(evt, world);
    return;
  }
  startPointerPan(evt);
});

canvas.addEventListener('pointermove', (evt) => {
  pointerState.registerPointerMove(evt);
  cursorInsideCanvas = true;
  const pointer = getPointerPosition(evt);
  const world = screenToImage(pointer);
  if (!isPanning && !isPainting && pointerState.isStylusPointer(evt) && pointerState.isBarrelPanActive()) {
    startPointerPan(evt);
    return;
  }
  if (!isPanning && evt.pointerType !== 'touch' && (evt.buttons & 2) !== 0) {
    if (typeof evt.preventDefault === 'function') {
      evt.preventDefault();
    }
    startPointerPan(evt);
    return;
  }
  if (evt.pointerType === 'touch') {
    if (pointerState.shouldIgnoreTouch(evt)) {
      evt.preventDefault();
      return;
    }
    if (touchPointers.has(evt.pointerId)) {
      touchPointers.set(evt.pointerId, { x: evt.clientX, y: evt.clientY });
    }
    if (pinchState && pinchState.pointers.every((id) => touchPointers.has(id))) {
      const rect = getCanvasRect();
      const [idA, idB] = pinchState.pointers;
      const ptA = touchPointers.get(idA);
      const ptB = touchPointers.get(idB);
      if (ptA && ptB) {
        const dx = ptA.x - ptB.x;
        const dy = ptA.y - ptB.y;
        const distance = Math.hypot(dx, dy);
        if (distance > 0.0 && pinchState.startDistance > 0.0) {
          let nextScale = viewState.scale;
          if (pointerState.options.touch.enablePinchZoom) {
            const ratio = distance / pinchState.startDistance;
            nextScale = Math.min(Math.max(pinchState.startScale * ratio, 0.1), 40);
          } else {
            nextScale = pinchState.startScale;
          }
          viewState.scale = nextScale;
          viewStateDirty = true;
          if (pointerState.options.touch.enableRotate) {
            const angle = Math.atan2(dy, dx);
            const delta = normalizeAngleDelta(angle - pinchState.startAngle);
            const rotationDegrees = delta * RAD_TO_DEG;
            const deadzone = Math.max(pointerState.options.touch.rotationDeadzoneDegrees || 0, 0);
            if (pinchState.lastLoggedRotation === undefined || Math.abs(rotationDegrees - pinchState.lastLoggedRotation) >= Math.max(1, deadzone * 2)) {
              if (DEBUG_AFFINITY) {
                log('pinch rotation raw=' + rotationDegrees.toFixed(2) + ' deg');
                pinchState.lastLoggedRotation = rotationDegrees;
              }
            }
            const applyRotation = Math.abs(rotationDegrees) >= deadzone;
            viewState.rotation = applyRotation
              ? normalizeAngle(pinchState.startRotation + delta)
              : pinchState.startRotation;
            if (applyRotation) {
              if (DEBUG_AFFINITY) {
                log('pinch rotation applied delta=' + rotationDegrees.toFixed(2) + ' deg total=' + (viewState.rotation * RAD_TO_DEG).toFixed(2));
              }
              viewStateDirty = true;
            }
          }
          const midpoint = {
            x: (ptA.x + ptB.x) / 2,
            y: (ptA.y + ptB.y) / 2,
          };
          const midCanvas = {
            x: midpoint.x - rect.left,
            y: midpoint.y - rect.top,
          };
          setOffsetForImagePoint(pinchState.imageMid, midCanvas);
          userAdjustedScale = true;
          autoFitPending = false;
          scheduleDraw();
          const worldPoint = screenToImage(midCanvas);
          setHoverState(worldPoint, midCanvas);
          updateHoverInfo(worldPoint);
          renderHoverPreview();
          clearInteractionPending();
        }
      }
      evt.preventDefault();
      return;
    }
    if (isPanning && evt.pointerId === panPointerId) {
      queuePanPointer({ x: pointer.x, y: pointer.y });
      schedulePointerFrame();
      if (typeof evt.preventDefault === 'function') {
        evt.preventDefault();
      }
      return;
    }
  }
  if (isPanning && evt.pointerId === panPointerId) {
    queuePanPointer({ x: pointer.x, y: pointer.y });
    schedulePointerFrame();
    if (typeof evt.preventDefault === 'function') {
      evt.preventDefault();
    }
    return;
  }
  if (isPainting) {
    if (USE_COALESCED_EVENTS && typeof evt.getCoalescedEvents === 'function') {
      const events = evt.getCoalescedEvents();
      if (events && events.length) {
        const rect = getCanvasRect();
        for (let i = 0; i < events.length; i += 1) {
          const e = events[i];
          const local = { x: e.clientX - rect.left, y: e.clientY - rect.top };
          const w = screenToImage(local);
          queuePaintPoint(w);
        }
      } else {
        queuePaintPoint(world);
      }
    } else {
      queuePaintPoint(world);
    }
    setHoverState(world, pointer);
    drawBrushPreview(world);
    updateHoverInfo(world);
    clearInteractionPending();
    schedulePointerFrame();
    return;
  }
  if (!isPanning && !spacePan) {
    queueHoverUpdate({ x: pointer.x, y: pointer.y }, PREVIEW_TOOL_TYPES.has(tool));
    schedulePointerFrame();
  }
  if (isPanning) {
    queuePanPointer({ x: pointer.x, y: pointer.y });
    schedulePointerFrame();
    if (typeof evt.preventDefault === 'function') {
      evt.preventDefault();
    }
  }
});

canvas.addEventListener('dblclick', (evt) => {
  if (spacePan) {
    evt.preventDefault();
    resetView();
  }
});

if (supportsGestureEvents && canvas) {
  canvas.addEventListener('gesturestart', handleGestureStart, { passive: false });
  canvas.addEventListener('gesturechange', handleGestureChange, { passive: false });
  canvas.addEventListener('gestureend', handleGestureEnd, { passive: false });
}
if (supportsGestureEvents && viewer && viewer !== canvas) {
  viewer.addEventListener('gesturestart', handleGestureStart, { passive: false });
  viewer.addEventListener('gesturechange', handleGestureChange, { passive: false });
  viewer.addEventListener('gestureend', handleGestureEnd, { passive: false });
}
// Suppress Safari's native pinch-zoom circle by preventing default at document level
if (supportsGestureEvents) {
  for (const evtName of ['gesturestart', 'gesturechange', 'gestureend']) {
    document.addEventListener(evtName, (e) => e.preventDefault(), { passive: false });
  }
}

function stopInteraction(evt) {
  if (evt) {
    cursorInsideCanvas = evt.type !== 'pointerleave' && evt.type !== 'pointercancel';
    if (typeof evt.clientX === 'number' && typeof evt.clientY === 'number') {
      const pointer = getPointerPosition(evt);
      const screenPoint = { x: pointer.x, y: pointer.y };
      if (CROSSHAIR_TOOL_TYPES.has(tool) || PREVIEW_TOOL_TYPES.has(tool)) {
        const world = screenToImage(pointer);
        setHoverState(world, screenPoint);
      } else {
        setHoverState(getHoverPoint(), screenPoint);
      }
    }
  }
  if (evt && (evt.type === 'pointerup' || evt.type === 'pointercancel')) {
    pointerState.registerPointerUp(evt);
  }
  if (evt && evt.button === 2 && typeof evt.preventDefault === 'function') {
    evt.preventDefault();
  }
  if (evt && evt.pointerType === 'touch') {
    touchPointers.delete(evt.pointerId);
    if (pinchState && pinchState.pointers.includes(evt.pointerId)) {
      pinchState = null;
    }
    if (evt.pointerId === panPointerId) {
      panPointerId = null;
    }
  }
  const wasPainting = isPainting;
  if (wasPainting) {
    canvas.classList.remove('painting');
  }
  // Mark painting complete before finalize so deferred overlay rebuild can run
  isPainting = false;
  if (wasPainting) {
    if (typeof paintingApi.finalizeStroke === 'function') {
      paintingApi.finalizeStroke();
    }
  }
  if (typeof paintingApi.cancelStroke === 'function') {
    paintingApi.cancelStroke();
  }
  const wasPanning = isPanning;
  isPanning = false;
  spacePan = false;
  updateCursor();
  clearInteractionPending();
  // Save state after pan/zoom gesture completes
  if ((wasPanning || viewStateDirty) && !wasPainting) {
    scheduleStateSave();
    viewStateDirty = false;
  }
  if (evt && evt.type === 'pointerleave') {
    clearHoverPreview();
  } else {
    updateHoverInfo(getHoverPoint() || null);
    renderHoverPreview();
  }
  if (evt && evt.pointerId !== undefined) {
    try {
      canvas.releasePointerCapture(evt.pointerId);
    } catch (_) {
      /* ignore */
    }
  } else if (activePointerId !== null) {
    try {
      canvas.releasePointerCapture(activePointerId);
    } catch (_) {
      /* ignore */
    }
  }
  activePointerId = null;
  wheelRotationBuffer = 0;
  clearCursorOverride();
}

let contextMenuEl = null;
let contextMenuBackdrop = null;

function hideContextMenu() {
  if (contextMenuEl) contextMenuEl.remove();
  if (contextMenuBackdrop) contextMenuBackdrop.remove();
  contextMenuEl = null;
  contextMenuBackdrop = null;
}

function _ctxItem(label, onClick, opts) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'omni-context-item';
  btn.textContent = label;
  if (opts && opts.disabled) btn.disabled = true;
  btn.addEventListener('click', onClick);
  return btn;
}

function _ctxSeparator() {
  const sep = document.createElement('div');
  sep.className = 'omni-context-separator';
  return sep;
}

function _ctxHeader(label) {
  const h = document.createElement('div');
  h.className = 'omni-context-header';
  h.textContent = label;
  return h;
}

async function _selectPlugin(name) {
  try {
    const r = await fetch('/api/plugin/select', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({name}),
    });
    if (!r.ok) throw new Error('select failed: ' + r.status);
    // Reload so the panel renders fresh widgets for the new plugin.
    window.location.reload();
  } catch (e) {
    console.error('[plugin] select failed:', e);
    alert('Failed to switch plugin: ' + e.message);
  }
}

function showContextMenu(x, y) {
  hideContextMenu();
  const backdrop = document.createElement('div');
  backdrop.className = 'omni-context-backdrop';
  backdrop.addEventListener('pointerdown', hideContextMenu);
  const menu = document.createElement('div');
  menu.className = 'omni-context-menu';

  menu.appendChild(_ctxItem('Clear Cache & Reload', () => {
    hideContextMenu();
    clearCacheAndReload();
  }));

  // Plugin picker — fetched async so menu opens fast; populates once /api/plugins resolves
  const pluginHeader = _ctxHeader('Loading plugins…');
  menu.appendChild(_ctxSeparator());
  menu.appendChild(pluginHeader);

  fetch('/api/plugins').then(r => r.json()).then(data => {
    const plugins = (data && data.plugins) || [];
    const active = data && data.active;
    pluginHeader.textContent = 'Segmentation plugin';
    if (plugins.length === 0) {
      menu.appendChild(_ctxItem('(none registered)', () => {}, {disabled: true}));
      return;
    }
    plugins.forEach(p => {
      const isActive = p.name === active;
      const label = (isActive ? '✓ ' : '    ') + p.name;
      const item = _ctxItem(label, () => {
        hideContextMenu();
        if (!isActive) _selectPlugin(p.name);
      });
      menu.appendChild(item);
    });
  }).catch(e => {
    pluginHeader.textContent = 'Plugins (failed to load)';
    console.error('[plugin-menu]', e);
  });

  document.body.appendChild(backdrop);
  document.body.appendChild(menu);
  const rect = menu.getBoundingClientRect();
  const left = Math.min(x, window.innerWidth - rect.width - 8);
  const top = Math.min(y, window.innerHeight - rect.height - 8);
  menu.style.left = `${Math.max(8, left)}px`;
  menu.style.top = `${Math.max(8, top)}px`;
  contextMenuEl = menu;
  contextMenuBackdrop = backdrop;
}

function handleContextMenuEvent(evt) {
  const target = evt && evt.target ? evt.target : null;
  const isPanelContext = target && typeof target.closest === 'function'
    ? Boolean(target.closest('#leftPanel') || target.closest('#sidebar'))
    : false;
  if (!isPanelContext) {
    return;
  }
  if (evt && typeof evt.preventDefault === 'function') {
    evt.preventDefault();
  }
  if (document.querySelector('.omni-confirm-backdrop')) {
    return;
  }
  if (evt) {
    showContextMenu(evt.clientX || 0, evt.clientY || 0);
  }
  if (activePointerId !== null) {
    try {
      canvas.releasePointerCapture(activePointerId);
    } catch (_) {
      /* ignore */
    }
    activePointerId = null;
  }
  if (isPainting) {
    if (typeof paintingApi.finalizeStroke === 'function') {
      paintingApi.finalizeStroke();
    }
  }
  if (typeof paintingApi.cancelStroke === 'function') {
    paintingApi.cancelStroke();
  }
  isPainting = false;
  isPanning = false;
  spacePan = false;
  updateCursor();
}


function maybeUndoLastStrokeAtPoint(world, label) {
  if (!world || !Number.isFinite(world.x) || !Number.isFinite(world.y)) {
    return false;
  }
  const stack = (typeof ViewerHistory.getUndoStack === 'function') ? ViewerHistory.getUndoStack() : null;
  if (!stack || !stack.length) {
    return false;
  }
  const entry = stack[stack.length - 1];
  if (!entry || !entry.indices || !entry.after) {
    return false;
  }
  const x = Math.min(imgWidth - 1, Math.max(0, Math.round(world.x)));
  const y = Math.min(imgHeight - 1, Math.max(0, Math.round(world.y)));
  const idx = (y * imgWidth + x) | 0;
  const indices = entry.indices;
  const after = entry.after;
  const want = typeof label === 'number' ? (label | 0) : null;
  for (let i = 0; i < indices.length; i += 1) {
    if ((indices[i] | 0) === idx) {
      if (want !== null && (after[i] | 0) !== want) {
        return false;
      }
      const popped = (typeof ViewerHistory.undo === 'function') ? ViewerHistory.undo() : null;
      if (!popped) {
        return false;
      }
      applyHistoryEntry(popped, false);
      updateHistoryButtons();
      return true;
    }
  }
  return false;
}

function handlePointerUp(evt) {
  const type = evt.pointerType || 'mouse';
  if (pendingBrushDoubleTap
    && pendingBrushDoubleTap.pointerType === type
    && (pendingBrushDoubleTap.pointerId === undefined || pendingBrushDoubleTap.pointerId === evt.pointerId)) {
    const target = pendingBrushDoubleTap;
    pendingBrushDoubleTap = null;
    if (typeof paintingApi.cancelStroke === 'function') {
      paintingApi.cancelStroke();
    }
    brushTapHistory[type] = 0;
    brushTapLastPos[type] = null;
    maybeUndoLastStrokeAtPoint(target.world, currentLabel);
    floodFill(target.world);
    stopInteraction(evt);
    scheduleStateSave();
    return;
  }
  pendingBrushDoubleTap = null;
  stopInteraction(evt);
}

function handlePointerCancel(evt) {
  pendingBrushDoubleTap = null;
  stopInteraction(evt);
}

canvas.addEventListener('pointerup', handlePointerUp);
canvas.addEventListener('pointerleave', (evt) => {
  stopInteraction(evt);
  clearHoverPreview();
  clearHoverState();
});
canvas.addEventListener('pointercancel', handlePointerCancel);
canvas.addEventListener('mouseenter', () => {
  cursorInsideCanvas = true;
  updateCursor();
});
canvas.addEventListener('mouseleave', () => {
  cursorInsideCanvas = false;
  cursorInsideImage = false;
  clearHoverPreview();
  updateHoverInfo(null);
  updateCursor();
});
canvas.addEventListener('contextmenu', (evt) => {
  if (evt && typeof evt.preventDefault === 'function') {
    evt.preventDefault();
  }
});
if (viewer) {
  viewer.addEventListener('contextmenu', (evt) => {
    if (evt && typeof evt.preventDefault === 'function') {
      evt.preventDefault();
    }
  });
}
if (leftPanelEl) {
  leftPanelEl.addEventListener('contextmenu', handleContextMenuEvent);
}
if (sidebarEl) {
  sidebarEl.addEventListener('contextmenu', handleContextMenuEvent);
}

window.addEventListener('keydown', (evt) => {
  // Bail when the user is typing into any editable field, so bare-letter
  // shortcuts (w/s/e/h, …) aren't stolen mid-typing. Beyond native
  // <input>, this must cover <textarea> (e.g. the tooltip editor) and
  // contenteditable hosts — a tagName === 'input' check alone misses them.
  if (evt.target && (evt.target.isContentEditable ||
      (evt.target.closest && evt.target.closest(
        'input, textarea, select, [contenteditable="true"]')))) {
    return;
  }
  const key = evt.key.toLowerCase();
  const modifier = evt.ctrlKey || evt.metaKey;
  if (key === 'escape' && ViewerUI.getOpenDropdownId()) {
    ViewerUI.closeOpenDropdown();
    evt.preventDefault();
    return;
  }
  if (modifier && !evt.altKey) {
    if (key >= '1' && key <= '4') {
      const idx = parseInt(key, 10) - 1;
      const mode = TOOL_MODE_ORDER[idx];
      if (mode) {
        selectToolMode(mode);
        scheduleStateSave();
      }
      evt.preventDefault();
      return;
    }
  }
  if (!modifier && !evt.altKey && !evt.repeat) {
    if (key === 'w' && hasPrevImage) {
      evt.preventDefault();
      navigateDirectory(-1);
      return;
    }
    if (key === 's' && hasNextImage) {
      evt.preventDefault();
      navigateDirectory(1);
      return;
    }
  }
  if (!modifier && !evt.altKey && key === 'e') {
    startEraseOverride();
    evt.preventDefault();
  }
  if (!modifier && !evt.altKey && key === 'h') {
    resetView();
    flashButton(resetViewButton);
    evt.preventDefault();
    return;
  }
  if (modifier && key === 'z') {
    if (evt.shiftKey) {
      redo();
    } else {
      undo();
    }
    evt.preventDefault();
    return;
  }
  if (modifier && !evt.altKey && !evt.shiftKey && key === 's') {
    evt.preventDefault();
    if (!evt.repeat) saveMasks();
    return;
  }
  if (modifier && key === 'y') {
    redo();
    evt.preventDefault();
    return;
  }
  if (modifier && !evt.altKey && key === 'x') {
    evt.preventDefault();
    promptClearMasks();
    return;
  }
  if (!modifier && !evt.altKey) {
    if (key === 'b') {
      selectToolMode('draw');
      scheduleStateSave();
      evt.preventDefault();
      return;
    }
    if (key === 'g') {
      selectToolMode('fill');
      scheduleStateSave();
      evt.preventDefault();
      return;
    }
    if (key === 'i') {
      selectToolMode('picker');
      scheduleStateSave();
      evt.preventDefault();
      return;
    }
    if (key === 'r') {
      const direction = evt.shiftKey ? -1 : 1;
      rotateView(direction * (Math.PI / 4));
      flashButton(direction === -1 ? rotateLeftButton : rotateRightButton);
      evt.preventDefault();
      return;
    }
    if (key === '[') {
      setBrushDiameter(brushDiameter - 1, true);
      evt.preventDefault();
      return;
    }
    if (key === ']') {
      setBrushDiameter(brushDiameter + 1, true);
      evt.preventDefault();
      return;
    }
    if (key === ' ') {
        spacePan = true;
      updateCursor();
      evt.preventDefault();
      return;
    }
  }
  if (key === 'm') {
    maskVisible = !maskVisible;
    if (maskVisible) {
      setMaskDisplayMode(MASK_DISPLAY_MODES.OUTLINED, { silent: true });
    } else {
      setMaskDisplayMode(MASK_DISPLAY_MODES.HIDDEN, { silent: true });
    }
    updateMaskVisibilityLabel();
    if (typeof saved.segMode === "string") {
      segMode = saved.segMode;
    }
    setSegMode(segMode, { silent: true });
    if (maskVisibilityToggle) {
      maskVisibilityToggle.checked = maskVisible;
    }
    draw();
    evt.preventDefault();
    scheduleStateSave();
    return;
  }
  if (!modifier && !evt.altKey && key === 'n') {
    toggleColorMode();
    evt.preventDefault();
    return;
  }
  if (!modifier && key >= '0' && key <= '9') {
    const next = parseInt(key, 10);
    if (eraseActive) {
      erasePreviousLabel = next;
    } else {
      // Digits set the current paint value directly (group ID in N-color mode, instance label otherwise)
      currentLabel = next;
      updateMaskLabel();
      scheduleStateSave();
    }
    evt.preventDefault();
  }
});

window.addEventListener('keyup', (evt) => {
  if (evt.key === ' ') {
    spacePan = false;
    updateCursor();
  }
  if (evt.key && evt.key.toLowerCase() === 'e') {
    stopEraseOverride();
  }
});

// Always save to localStorage on page unload (server save requires sessionId)
window.addEventListener('beforeunload', () => {
  try {
    saveViewerState({ immediate: true });
  } catch (_) {
    /* ignore */
  }
});

function initialize() {
  log('initialize');
  const _initT0 = typeof performance !== 'undefined' ? performance.now() : 0;
  refreshOppositeStepMapping();
  clearAffinityGraphData();
  showAffinityGraph = true;
  if (affinityGraphToggle) {
    affinityGraphToggle.checked = true;
  }
  autoFitPending = true;
  userAdjustedScale = false;
  viewStateRestored = false;
  const img = new Image();
  const rawPromise = fetchRawU16(imageDataUrl);     // the same image at 16-bit, in parallel with the PNG
  img.onload = async () => {
    const _decodeT = typeof performance !== 'undefined' ? performance.now() : 0;
    log('image loaded: ' + imgWidth + 'x' + imgHeight);
    offCtx.drawImage(img, 0, 0);
    if (gl && webglPipelineRequested && !webglPipelineReady) {
      initializeWebglPipelineResources(img);
    }
    originalImageData = offCtx.getImageData(0, 0, imgWidth, imgHeight);
    setSourceRaw(await rawPromise);
    hdrSetImage();                                  // HDR image layer
    computeHistogram();
    // The window is set ONCE (from the clip slider's percentiles; of the whole
    // volume for a stack) and then kept across slices, axes and fields of view,
    // so the display does not jump. "Auto-scale" in the histogram's right-click
    // menu re-clips every new image instead; moving the clip slider re-clips now.
    if (pendingPerFileSettings) {
      pendingPerFileSettings = false;
      setImageInvert(Boolean(savedViewerState && savedViewerState.imageInvert), { save: false });
    }
    if (!windowInitialized || histPrefs.autoScale) {
      if (!windowInitialized) currentGamma = DEFAULT_GAMMA;
      clipWindowToPercentiles({ emit: false });
      windowInitialized = true;
    } else {
      notifyWindowChange();
    }
    setGamma(currentGamma, { emit: false });
    updateHistogramUI();
    applyImageAdjustments();
    let restored = false;
    if (savedViewerState) {
      try {
        restoreViewerState(savedViewerState);
        restored = true;
      } catch (err) {
        console.warn('Failed to restore viewer state', err);
      }
    }
    if (!restored) {
      maskValues.fill(0);
      outlineState.fill(0);
      maskHasNonZero = false;
      if (typeof ViewerHistory.clear === 'function') {
        ViewerHistory.clear();
      }
      needsMaskRedraw = true;
      updateHistoryButtons();
      applyMaskRedrawImmediate();
      draw();
      scheduleAffinityRebuildIfStale('initialize');
    }
    // a 2D image with a *_masks file beside it opens with those labels, unless
    // its saved state brought labels of its own (edits made earlier win)
    if (CONFIG.hasSidecarMask && !CONFIG.isVolume && !maskHasNonZero) {
      loadSidecarMask();
    }
    resizeCanvas();
    updateBrushControls();
    updateToolButtons();
    updateImageInfo();
    updateHistoryButtons();
    const _doneT = typeof performance !== 'undefined' ? performance.now() : 0;
    console.log(`[perf] initialize: decode=${Math.round(_decodeT - _initT0)}ms, render=${Math.round(_doneT - _decodeT)}ms, total=${Math.round(_doneT - _initT0)}ms`);
    // Reveal the page now that everything is rendered
    (document.getElementById('app') || document.documentElement).style.opacity = '1';
    // notify volume-mode so it can (re)load the mask slice after a (re)init,
    // e.g. when switching the slicing axis changes the image dimensions
    if (typeof window.__onViewerImageReady === 'function') {
      try { window.__onViewerImageReady(); } catch (e) {}
    }
  };
  img.onerror = (evt) => {
    const detail = evt?.message || 'unknown error';
    log('image load failed: ' + detail);
    // an axis switch or reload after a server restart: say so instead of just failing
    if (window.__viewerCheckSession && typeof imageDataUrl === 'string' && imageDataUrl.startsWith('/api/')) {
      window.__viewerCheckSession(imageDataUrl);
    }
    setLoadingOverlay('Failed to load image', true);
    (document.getElementById('app') || document.documentElement).style.opacity = '1';
  };
  img.src = imageDataUrl;
  updateCursor();
  ensureWebglOverlayReady();
  setupDragAndDrop();
  updateImageInfo();
}

// ---------------------------------------------------------------------------
// In-place image swap — called by ViewerFileNav when the server returns config
// ---------------------------------------------------------------------------
function reinitializeForNewImage(config) {
  if (!config) {
    console.warn('reinitializeForNewImage: no config');
    return;
  }
  const t0 = typeof performance !== 'undefined' ? performance.now() : 0;

  // 1. Update per-image variables from new config
  // (state was already saved by saveBeforeNavigate in file-navigation.js)
  imgWidth = config.width || 0;
  imgHeight = config.height || 0;
  // Prefer imageUrl (raw binary fetch) over embedded imageDataUrl (base64 in JSON)
  imageDataUrl = config.imageUrl || config.imageDataUrl || '';
  if (config.imagePath && config.imagePath !== lastFilePath) {
    lastFilePath = config.imagePath;
    windowInitialized = false;                    // new file: new window, its own invert
    volumeHistCounts = null; volumeHistSession = null;
    pendingPerFileSettings = true;
  }
  currentImagePath = config.imagePath || null;
  currentImageName = config.imageName || null;
  CONFIG.hasSidecarMask = Boolean(config.hasSidecarMask);
  localStateKey = `VIEWER_STATE:${config.imagePath || config.imageName || 'default'}`;
  directoryEntries = Array.isArray(config.directoryEntries) ? config.directoryEntries : [];
  directoryIndex = typeof config.directoryIndex === 'number' ? config.directoryIndex : null;
  directoryPath = config.directoryPath || null;
  hasPrevImage = Boolean(config.hasPrev);
  hasNextImage = Boolean(config.hasNext);
  hasNColor = Boolean(
    config.hasNColor
    ?? config.nColor
    ?? config.ncolor
    ?? config.enableNColor
    ?? config.nColorMask
    ?? config.ncolorMask
    ?? false,
  );
  savedViewerState = config.savedViewerState || ViewerState.loadLocalViewerState(localStateKey);

  // 2. Resize offscreen + mask canvases
  const px = imgWidth * imgHeight;
  offscreen.width = imgWidth;
  offscreen.height = imgHeight;
  maskCanvas.width = imgWidth;
  maskCanvas.height = imgHeight;
  maskData = maskCtx.createImageData(imgWidth, imgHeight);

  // 3. Reallocate pixel buffers
  maskValues = new Uint32Array(px);
  outlineState = new Uint8Array(px);
  maskHasNonZero = false;
  window.__viewerMaskApplied = undefined;         // the next mask slice is always applied

  // 4. Resize WebGL pipeline (reuse shaders/programs, just resize textures)
  const webglResized = resizeWebglPipelineForNewImage(imgWidth, imgHeight);
  if (!webglResized) {
    // No existing pipeline — full rebuild will happen in initialize()
    webglPipeline = null;
    webglPipelineReady = false;
  }
  pendingMaskTextureFull = false;
  pendingOutlineTextureFull = false;
  maskTextureFullDirty = false;
  outlineTextureFullDirty = false;
  maskDirtyRegions.length = 0;
  outlineDirtyRegions.length = 0;
  needsMaskRedraw = false;

  // 5. Clear history, nColor, affinity state
  if (typeof ViewerHistory.clear === 'function') { ViewerHistory.clear(); }
  nColorValues = null;
  nColorInstanceMask = null;
  nColorLabelToGroup.clear();
  nColorActive = true;
  clearColorCaches();
  clearAffinityGraphData();
  applyPointsPayload(null);

  // 6. Reset label/palette state
  currentLabel = 1;
  currentMaxLabel = 128;
  shufflePermutation = null;
  markPaletteDirty();

  // 7. Re-init painting module with new buffer references
  paintingInitOptions.maskValues = maskValues;
  paintingInitOptions.outlineState = outlineState;
  paintingInitOptions.hasNColor = hasNColor;
  paintingInitApplied = false;
  applyPaintingInit();

  // 8. Rebuild image navigator dropdown
  setupImageNavigator();

  // 9. Update nav button visibility
  updateImageInfo();

  const t1 = typeof performance !== 'undefined' ? performance.now() : 0;
  console.log(`[perf] reinit setup: ${Math.round(t1 - t0)}ms (webgl reuse: ${webglResized})`);

  // 10. Run existing initialize() — handles image load, histogram, state restore, draw
  initialize();
}
window.__viewer_reinitialize = reinitializeForNewImage;

window.addEventListener('resize', resizeCanvas);
let orientationResizePending = false;
window.addEventListener('orientationchange', () => {
  if (orientationResizePending) {
    return;
  }
  orientationResizePending = true;
  setTimeout(() => {
    orientationResizePending = false;
    resizeCanvas();
  }, 120);
});

if (gammaSlider) {
  gammaSlider.addEventListener('input', (evt) => {
    const value = parseInt(evt.target.value, 10);
    const gamma = Number.isNaN(value) ? currentGamma : value / 100.0;
    setGamma(gamma);
    refreshSlider('gamma');
  });
}

if (gammaInput) {
  gammaInput.addEventListener('change', () => {
    const value = parseFloat(gammaInput.value);
    if (Number.isNaN(value)) {
      gammaInput.value = currentGamma.toFixed(2);
      return;
    }
    setGamma(value);
  });
}

brushSizeSlider.addEventListener('input', (evt) => {
  const value = parseInt(evt.target.value, 10);
  if (!Number.isNaN(value)) {
    setBrushDiameter(value, true);
    refreshSlider('brushSizeSlider');
  }
});

brushSizeInput.addEventListener('change', (evt) => {
  let value = parseInt(evt.target.value, 10);
  if (Number.isNaN(value)) {
    brushSizeInput.value = String(brushDiameter);
    return;
  }
  setBrushDiameter(value, true);
});

if (brushKernelModeSelect) {
  brushKernelModeSelect.addEventListener('change', (evt) => {
    setBrushKernelMode(evt.target.value);
  });
}
if (brushKernelToggle) {
  brushKernelToggle.addEventListener('change', (evt) => {
    const nextMode = evt.target.checked ? BRUSH_KERNEL_MODES.SNAPPED : BRUSH_KERNEL_MODES.SMOOTH;
    setBrushKernelMode(nextMode);
  });
}

if (!savedViewerState) {
  updateMaskLabel();
  updateToolButtons();
} else {
  // Avoid flashing a default label/tool before restore completes.
  if (labelValueInput) {
    labelValueInput.value = '';
  }
}
updateMaskVisibilityLabel();
updateToolInfo();
updateBrushControls();
updateColorModeLabel();
if (autoNColorToggle) autoNColorToggle.checked = nColorActive;
updateHoverInfo(null);
// Buttons (#segmentButton, #clearMasksButton) are injected later by
// ViewerPluginPanel after /api/plugins resolves — bind via delegation on
// #sidebar so we don't depend on element existence at script-load time.
if (sidebarEl) {
  sidebarEl.addEventListener('click', (evt) => {
    const t = evt.target instanceof Element ? evt.target.closest('button') : null;
    if (!t) return;
    if (t.id === 'segmentButton') {
      runSegmentation();
    } else if (t.id === 'clearMasksButton') {
      const skip = Boolean(evt.metaKey || evt.ctrlKey);
      promptClearMasks({ skipConfirm: skip });
    }
  });
}
if (clearCacheButton) {
  clearCacheButton.addEventListener('click', async () => {
    if (!confirm('Clear cached viewer state and reload?')) {
      return;
    }
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        const storageKeys = Object.keys(window.localStorage);
        storageKeys
          .filter((key) => key.startsWith('VIEWER') || key.startsWith('__viewer') || key.includes('viewer'))
          .forEach((key) => {
            try {
              window.localStorage.removeItem(key);
            } catch (_) {
              /* ignore */
            }
          });
      }
    } catch (_) {
      // ignore storage access errors
    }
    try {
      const response = await fetch('/api/clear_cache', { method: 'POST', keepalive: true });
      if (!response.ok) {
        console.warn('clear_cache request failed', response.status);
      }
    } catch (_) {
      // ignore network errors
    }
    window.location.reload();
  });
}
if (toolStopButtons.length) {
  toolStopButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.getAttribute('data-mode') || 'draw';
      selectToolMode(mode);
      scheduleStateSave();
      if (viewer && typeof viewer.focus === 'function') {
        try {
          viewer.focus({ preventScroll: true });
        } catch (_) {
          viewer.focus();
        }
      }
    });
  });
}
updateToolButtons();
updateToolOptions();
initTooltips();
if (histogramCanvas) {
  histogramCanvas.addEventListener('contextmenu', openHistogramMenu);
  histogramCanvas.addEventListener('pointerdown', handleHistogramPointerDown);
  histogramCanvas.addEventListener('pointermove', handleHistogramPointerMove);
  histogramCanvas.addEventListener('pointerup', handleHistogramPointerUp);
  histogramCanvas.addEventListener('pointercancel', handleHistogramPointerUp);
  histogramCanvas.addEventListener('pointerleave', (evt) => {
    if (!histDragTarget) {
      updateHistogramCursor(evt);
    }
  });
  updateHistogramCursor();
}
if (maskThresholdSlider) {
  maskThresholdSlider.addEventListener('input', (evt) => {
    setMaskThreshold(evt.target.value);
  });
  maskThresholdSlider.addEventListener('change', (evt) => {
    setMaskThreshold(evt.target.value);
  });
}
if (maskThresholdInput) {
  maskThresholdInput.addEventListener('input', (evt) => {
    if (evt.target.value === '') {
      return;
    }
    setMaskThreshold(evt.target.value);
  });
  maskThresholdInput.addEventListener('change', (evt) => {
    setMaskThreshold(evt.target.value);
  });
  attachNumberInputStepper(maskThresholdInput, (delta) => {
    setMaskThreshold(maskThreshold + delta);
  });
}
if (flowThresholdSlider) {
  flowThresholdSlider.addEventListener('input', (evt) => {
    setFlowThreshold(evt.target.value);
  });
  flowThresholdSlider.addEventListener('change', (evt) => {
    setFlowThreshold(evt.target.value);
  });
}
if (flowThresholdInput) {
  flowThresholdInput.addEventListener('input', (evt) => {
    if (evt.target.value === '') {
      return;
    }
    setFlowThreshold(evt.target.value);
  });
  flowThresholdInput.addEventListener('change', (evt) => {
    setFlowThreshold(evt.target.value);
  });
  attachNumberInputStepper(flowThresholdInput, (delta) => {
    setFlowThreshold(flowThreshold + delta);
  });
}
if (niterSlider) {
  const handleNiterSlider = (evt) => {
    const target = evt.target;
    if (target.min !== String(NITER_MIN)) {
      target.min = String(NITER_MIN);
    }
    const minVal = Number(target.min);
    const value = Number(target.value);
    if (Number.isFinite(minVal) && value <= minVal) {
      setNiter('auto');
      return;
    }
    setNiter(target.value);
  };
  niterSlider.addEventListener('input', handleNiterSlider);
  niterSlider.addEventListener('change', handleNiterSlider);
}
if (niterInput) {
  niterInput.addEventListener('input', (evt) => {
    if (evt.target.value === '') {
      return;
    }
    setNiter(evt.target.value);
  });
  niterInput.addEventListener('change', (evt) => {
    setNiter(evt.target.value);
  });
  attachNumberInputStepper(niterInput, (delta) => {
    const raw = String(niterInput.value || '').trim().toLowerCase();
    const base = raw === 'auto' ? 0 : niter;
    setNiter(base + delta);
  });
}
if (clusterToggle) {
  clusterToggle.addEventListener('change', (evt) => {
    setClusterEnabled(evt.target.checked);
    segMode = clusterEnabled ? (affinitySegEnabled ? 'none' : 'cluster') : (affinitySegEnabled ? 'affinity' : 'none');
    updateSegModeControls();
    scheduleStateSave();
  });
}
if (affinityToggle) {
  affinityToggle.addEventListener('change', (evt) => {
    setAffinitySegEnabled(evt.target.checked);
    segMode = clusterEnabled ? (affinitySegEnabled ? 'none' : 'cluster') : (affinitySegEnabled ? 'affinity' : 'none');
    updateSegModeControls();
    scheduleStateSave();
  });
}
// Overlay toggles live in the dynamic plugin panel, so the elements don't
// exist at script-load time. Use change-event delegation on #sidebar — this
// fires regardless of when the inputs are inserted.
if (sidebarEl) {
  sidebarEl.addEventListener('change', (evt) => {
    const t = evt.target;
    if (!t || t.nodeName !== 'INPUT' || t.type !== 'checkbox') return;
    switch (t.id) {
      case 'affinityGraphToggle': {
        showAffinityGraph = Boolean(t.checked);
        debugAffinity('[affinity] toggle ' + (showAffinityGraph ? 'on' : 'off'));
        if (showAffinityGraph && affinityGraphNeedsLocalRebuild) {
          rebuildLocalAffinityGraph();
        }
        if (webglOverlay && webglOverlay.enabled) {
          const needsBuild = showAffinityGraph
            && webglOverlay.needsGeometryRebuild
            && affinityGraphInfo
            && affinityGraphInfo.width > 0
            && affinityGraphInfo.height > 0;
          if (needsBuild) {
            ensureWebglGeometry(affinityGraphInfo.width, affinityGraphInfo.height);
          }
          updateOverlayVisibility();
        }
        scheduleDraw();
        scheduleStateSave();
        break;
      }
      case 'flowOverlayToggle': {
        if (!flowOverlayImage || !flowOverlayImage.complete) {
          t.checked = false;
          showFlowOverlay = false;
          return;
        }
        showFlowOverlay = t.checked;
        draw();
        scheduleStateSave();
        break;
      }
      case 'distanceOverlayToggle': {
        if (!distanceOverlayImage || !distanceOverlayImage.complete) {
          t.checked = false;
          showDistanceOverlay = false;
          return;
        }
        showDistanceOverlay = t.checked;
        draw();
        scheduleStateSave();
        break;
      }
      case 'pointsOverlayToggle': {
        if (!pointsOverlayInfo || !webglOverlay || !webglOverlay.pointsCount) {
          t.checked = false;
          showPointsOverlay = false;
          updateOverlayVisibility();
          return;
        }
        showPointsOverlay = t.checked;
        updateOverlayVisibility();
        draw();
        scheduleStateSave();
        break;
      }
      case 'vectorOverlayToggle': {
        if (!vectorOverlayData || !vectorOverlayData.vertexCount || !affinitySegEnabled) {
          showVectorOverlay = false;
          updateVectorOverlayVisibility();
          return;
        }
        vectorOverlayPreferred = Boolean(t.checked);
        showVectorOverlay = vectorOverlayPreferred;
        updateVectorOverlayVisibility();
        draw();
        scheduleStateSave();
        break;
      }
      default: break;
    }
  });
}
window.__viewerGetImageVisible = () => imageVisible;   // (the 3D view, when it opens)
if (imageHideToggle) {
  imageHideToggle.addEventListener('change', (evt) => {
    const visible = !evt.target.checked;   // (the eye's "on" is hidden)
    if (visible === imageVisible) {
      return;
    }
    setImageVisible(visible);
  });
}
if (maskVisibilityToggle) {
  maskVisibilityToggle.addEventListener('change', (evt) => {
    const visible = Boolean(evt.target.checked);
    if (visible === maskVisible) {
      return;
    }
    maskVisible = visible;
    updateMaskVisibilityLabel();
    setPanelCollapsed(labelStylePanel, !maskVisible);
    if (typeof saved.segMode === "string") {
      segMode = saved.segMode;
    }
    setSegMode(segMode, { silent: true });
    draw();
    scheduleStateSave();
  });
}


function updateSystemInfo(info) {
  if (!info) {
    return;
  }
  // RAM and CPU are always in use once the server reports them: accent icons.
  for (const [id, known] of [['systemRamLabel', info.ram_total != null], ['systemCpuLabel', Boolean(info.cpu_label || info.cpu_brand_raw || info.cpu_cores_logical || info.cpu_cores)]]) {
    const icon = document.getElementById(id);
    if (icon) icon.dataset.state = known ? 'ok' : 'off';
  }
  if (systemRamEl) {
    // "used / total GB": both in the total's unit, the unit written once
    const total = formatBytes(info.ram_total);
    const usedBytes = Number(info.ram_used);
    if (total !== '--' && Number.isFinite(usedBytes)) {
      const [totalNum, unit] = total.split(' ');
      const scale = 1024 ** ['B', 'KB', 'MB', 'GB', 'TB'].indexOf(unit);
      const used = (Math.max(0, usedBytes) / scale).toFixed(scale >= 1024 ** 2 ? 1 : 0);
      systemRamEl.textContent = `${used} / ${totalNum} ${unit}`;
    } else {
      systemRamEl.textContent = '--';
    }
  }
  if (systemCpuEl) {
    // Visible: brand only (single line, ellipsis if it overflows).
    // Tooltip: full raw brand + physical/logical cores + max clock — the
    // detail lives in `title` so the row stays one line at all panel widths.
    const physCores = Number(info.cpu_cores_physical) || 0;
    const logCores  = Number(info.cpu_cores_logical || info.cpu_cores) || 0;
    const cores = physCores > 0 ? physCores : logCores;
    const label = info.cpu_label || info.cpu_brand_raw || '';
    if (label) {
      systemCpuEl.textContent = label;
    } else if (cores > 0) {
      systemCpuEl.textContent = `${cores} cores`;
    } else {
      systemCpuEl.textContent = '--';
    }
    const tipParts = [];
    if (info.cpu_brand_raw) tipParts.push(info.cpu_brand_raw);
    if (physCores > 0) {
      tipParts.push(physCores + ' cores'
        + (logCores > physCores ? ' (' + logCores + ' threads)' : ''));
    } else if (logCores > 0) {
      tipParts.push(logCores + ' threads');
    }
    if (info.cpu_max_mhz && info.cpu_max_mhz > 0) {
      tipParts.push((info.cpu_max_mhz / 1000).toFixed(1) + ' GHz max');
    }
    systemCpuEl.dataset.tooltip = tipParts.join('\n');
  }
  if (systemGpuEl) {
    const ok = Boolean(info.gpu_torch_ok != null ? info.gpu_torch_ok : info.gpu_available);
    if (info.gpu_available) {
      // Server pre-shortens via _shorten_gpu_name. Append memory if known.
      let label = info.gpu_label
        || (info.gpu_backend ? String(info.gpu_backend).toUpperCase() : null)
        || info.gpu_name
        || 'GPU available';
      const mem = Number(info.gpu_memory_bytes) || 0;
      if (mem > 0 && !/\d+\s*GB/i.test(label)) {
        const gb = Math.round(mem / 1024 / 1024 / 1024);
        if (gb > 0) label = `${label} ${gb} GB`;
      }
      systemGpuEl.textContent = label;
      // Tooltip: full raw vendor string + backend + torch status.
      const gpuTip = [];
      if (info.gpu_name) gpuTip.push(info.gpu_name);
      if (info.gpu_backend) gpuTip.push(String(info.gpu_backend).toUpperCase());
      if (mem > 0) {
        gpuTip.push((mem / 1024 / 1024 / 1024).toFixed(1) + ' GB');
      }
      systemGpuEl.dataset.tooltip = gpuTip.join('\n');
    } else {
      systemGpuEl.textContent = 'Not available';
      systemGpuEl.dataset.tooltip = 'Torch could not reach a GPU device';
    }
    // The GPU icon itself carries the state: full strength when torch can
    // use a GPU, dimmed otherwise (see .system-icon[data-state] in controls.css).
    if (systemGpuLabelEl) {
      systemGpuLabelEl.dataset.state = ok ? 'ok' : 'off';
      const gpuLabel = ok
        ? 'GPU: ' + (info.gpu_name || info.gpu_label || 'available') + (info.gpu_backend ? ' (' + String(info.gpu_backend).toUpperCase() + ')' : '') + ', usable by PyTorch'
        : (info.gpu_available ? 'GPU: detected but not usable by PyTorch' : 'GPU: not available (PyTorch cannot reach a GPU)');
      systemGpuLabelEl.title = gpuLabel;
      systemGpuLabelEl.setAttribute('aria-label', gpuLabel);
    }
  }
  // The Use-GPU toggle is now a plugin widget rendered inside the
  // segmentation panel. Re-resolve it because plugin-panel may have
  // (re)mounted it after the system-info fetch.
  if (!useGpuToggle) useGpuToggle = document.getElementById('useGpuToggle');
  if (useGpuToggle) {
    useGpuToggle.disabled = !info.gpu_available;
    if (typeof info.use_gpu === 'boolean') {
      useGpuToggle.checked = Boolean(info.use_gpu && info.gpu_available);
    }
  }
}

async function fetchSystemInfo() {
  if (!systemRamEl && !systemCpuEl && !systemGpuEl && !useGpuToggle) {
    return;
  }
  try {
    const res = await fetch('/api/system_info', { method: 'GET' });
    if (!res.ok) {
      return;
    }
    const info = await res.json();
    updateSystemInfo(info);
  } catch (err) {
    // silent
  }
}

/**
 * Check if a colormap supports hue offset (cyclic colormaps).
 */

/**
 * Update the cmap panel UI based on current colormap selection.
 */
function updateCmapPanelUI() {
  ViewerLabelPane.showColormap(cmapPanel, cmapHueOffsetWrapper, cmapPreviewPill, labelColormap);
}

function initCmapSelect() {
  if (!cmapSelect) {
    return;
  }
  ViewerLabelPane.fillColormaps(cmapSelect, labelColormap);
  // Update dropdown entry's options array (it was empty at registration time)
  const dropdownEntry = ViewerUI.getDropdown('cmapSelect');
  if (dropdownEntry) {
    dropdownEntry.options = LABEL_COLORMAPS.map(e => ({ value: e.value, label: e.label }));
  }
  refreshDropdown('cmapSelect');
  updateCmapPanelUI();
  cmapSelect.addEventListener('change', () => {
    labelColormap = cmapSelect.value || 'sinebow';
    clearColorCaches();
    markPaletteDirty();
    updateCmapPanelUI();
    // Regenerate N-color palette with new colormap
    const count = nColorPaletteColors.length || DEFAULT_NCOLOR_COUNT;
    nColorPaletteColors = generateNColorSwatches(count);
    renderNColorSwatches();
    // Update active label color to reflect new colormap
    updateLabelControls();
    if (isWebglPipelineActive()) {
      markMaskTextureFullDirty();
      markOutlineTextureFullDirty();
    } else {
      redrawMaskCanvas();
    }
    draw();
    scheduleStateSave();
  });
}

// Legacy alias
const initLabelColormapSelect = initCmapSelect;

/**
 * Compute relative luminance from RGB values (0-255).
 * Returns value 0-1 where 0 is black, 1 is white.
 */
function getLuminance(r, g, b) {
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

/**
 * Update the image colormap panel UI (gradient preview on dropdown).
 */
window.__refreshCmapIcon = () => updateImageCmapPanelUI();   // (hdr_ui.js: the alpha toggle changes the icon)
function updateImageCmapPanelUI() {
  updateCmapIconCurve();
  // the histogram's curve is drawn in the colormap
  try { renderHistogram(); } catch (e) { /* called before the histogram exists */ }
  // The colormap shows in the row's icon; the dropdown is a plain pill with its name.
  const hasGradient = false;
  {
    const icon = document.getElementById('imageCmapIcon');
    const entry = IMAGE_COLORMAPS.find((c) => c.value === imageColormap);
    if (icon) icon.title = 'Colormap: ' + (entry ? entry.label : imageColormap);
  }
  const dropdownWrapper = imageCmapSelect ? imageCmapSelect.closest('.dropdown--gradient-preview') : null;
  const toggle = dropdownWrapper ? dropdownWrapper.querySelector('.dropdown-toggle') : null;

  if (dropdownWrapper) {
    dropdownWrapper.classList.toggle('has-gradient', hasGradient);

    // Get display label for tooltip
    const cmapEntry = IMAGE_COLORMAPS.find(c => c.value === imageColormap);
    const cmapLabel = cmapEntry ? cmapEntry.label : imageColormap;

    if (hasGradient) {
      const stops = COLORMAP_STOPS[imageColormap];
      if (stops && stops.length) {
        // Build colormap gradient
        const gradientStops = stops.map((hex, i) => {
          const pct = (i / (stops.length - 1)) * 100;
          return `${hex} ${pct.toFixed(1)}%`;
        });
        dropdownWrapper.style.setProperty('--cmap-gradient', `linear-gradient(to right, ${gradientStops.join(', ')})`);

        // Arrow color based on rightmost stop
        const lastRgb = hexToRgb(stops[stops.length - 1]);
        const lastLum = getLuminance(lastRgb[0], lastRgb[1], lastRgb[2]);
        dropdownWrapper.style.setProperty('--cmap-arrow-color', lastLum < 0.5 ? '#fff' : '#000');
      }
      // Set tooltip to show colormap name on hover
      if (toggle) toggle.title = cmapLabel;
    } else {
      dropdownWrapper.style.removeProperty('--cmap-gradient');
      dropdownWrapper.style.removeProperty('--cmap-arrow-color');
      // Clear tooltip for grayscale options (text is visible)
      if (toggle) toggle.removeAttribute('title');
    }
  }
  if (window.OcdHdrUI) OcdHdrUI.refresh();   // HDR-skin the preview gradient when on
}

/**
 * Initialize the image colormap dropdown.
 */
function initImageCmapSelect() {
  if (!imageCmapSelect) {
    return;
  }
  imageCmapSelect.innerHTML = '';
  IMAGE_COLORMAPS.forEach((entry) => {
    const option = document.createElement('option');
    option.value = entry.value;
    option.textContent = entry.label;
    imageCmapSelect.appendChild(option);
  });
  imageCmapSelect.value = imageColormap;
  // Update dropdown entry's options array
  const dropdownEntry = ViewerUI.getDropdown('imageCmapSelect');
  if (dropdownEntry) {
    dropdownEntry.options = IMAGE_COLORMAPS.map(e => ({ value: e.value, label: e.label }));
  }
  refreshDropdown('imageCmapSelect');
  updateImageCmapPanelUI();
  imageCmapSelect.addEventListener('change', () => {
    imageColormap = imageCmapSelect.value || 'gray';
    imageCmapLutDirty = true;
    updateImageCmapTexture();
    syncHdrImageLayer();   // HDR image layer: colormap + activation gate
    updateImageCmapPanelUI();
    draw();
    scheduleStateSave();
  });
}

function initSegmentationModelSelect() {
  if (!segmentationModelSelect) {
    return;
  }
  const options = Array.isArray(CONFIG.models)
    ? CONFIG.models
    : (Array.isArray(CONFIG.modelOptions) ? CONFIG.modelOptions : SEGMENTATION_MODELS);
  if (options && options.length) {
    segmentationModelSelect.innerHTML = '';
    for (const opt of options) {
      const option = document.createElement('option');
      if (typeof opt === 'string') {
        option.value = opt;
        option.textContent = opt;
      } else if (opt && typeof opt === 'object') {
        option.value = String(opt.value ?? opt.name ?? '');
        option.textContent = String(opt.label ?? opt.name ?? opt.value ?? '');
      } else {
        continue;
      }
      segmentationModelSelect.appendChild(option);
    }
    const addOption = document.createElement('option');
    addOption.value = '__add__';
    addOption.textContent = 'Add model...';
    segmentationModelSelect.appendChild(addOption);
  }
  const dropdownEntry = ViewerUI.getDropdown('segmentationModel');
  if (dropdownEntry) {
    dropdownEntry.options = Array.from(segmentationModelSelect.options).map((opt) => ({
      value: opt.value,
      label: opt.textContent || opt.value,
      disabled: opt.disabled,
    }));
    if (typeof dropdownEntry.buildMenu === 'function') {
      dropdownEntry.buildMenu();
    }
  }
  if (segmentationModel && segmentationModel.startsWith('file:')) {
    const label = segmentationModel.replace(/^file:/, '') || 'Custom Model';
    let option = null;
    for (const opt of segmentationModelSelect.options) {
      if (opt.value === segmentationModel) {
        option = opt;
        break;
      }
    }
    if (!option) {
      option = document.createElement('option');
      option.value = segmentationModel;
      option.textContent = label;
      segmentationModelSelect.insertBefore(option, segmentationModelSelect.lastElementChild);
    }
  }
  segmentationModelSelect.value = segmentationModel || DEFAULT_SEGMENTATION_MODEL;
  refreshDropdown('segmentationModel');
}

initSegmentationModelSelect();

initLabelColormapSelect();

initImageCmapSelect();

if (segmentationModelSelect) {
  segmentationModelSelect.addEventListener('change', (evt) => {
    const value = String(evt.target.value || '');
    if (value === '__add__') {
      if (segmentationModelFile) {
        segmentationModelFile.click();
      }
      segmentationModelSelect.value = segmentationModel || DEFAULT_SEGMENTATION_MODEL;
      return;
    }
    segmentationModel = value || DEFAULT_SEGMENTATION_MODEL;
    customSegmentationModelPath = null;
    scheduleStateSave();
  });
}

if (segmentationModelFile) {
  segmentationModelFile.addEventListener('change', (evt) => {
    const files = evt.target.files;
    if (!files || !files.length) {
      return;
    }
    const file = files[0];
    const label = file.name || 'Custom Model';
    const value = 'file:' + label;
    let option = null;
    if (segmentationModelSelect) {
      for (const opt of segmentationModelSelect.options) {
        if (opt.value === value) {
          option = opt;
          break;
        }
      }
    }
    if (!option && segmentationModelSelect) {
      option = document.createElement('option');
      option.value = value;
      option.textContent = label;
      segmentationModelSelect.insertBefore(option, segmentationModelSelect.lastElementChild);
    }
    segmentationModel = value;
    customSegmentationModelPath = file.path || file.name || null;
    if (segmentationModelSelect) {
      segmentationModelSelect.value = value;
    }
    scheduleStateSave();
  });
}

if (autoNColorToggle) {
  autoNColorToggle.addEventListener('change', (evt) => {
    const wantsNColor = Boolean(evt.target.checked);
    if (wantsNColor !== nColorActive) {
      toggleColorMode();
    } else {
      autoNColorToggle.checked = nColorActive;
      scheduleStateSave();
    }
  });
}
if (ncolorAddColor) {
  ncolorAddColor.addEventListener('click', () => {
    const currentCount = (nColorPaletteColors && nColorPaletteColors.length)
      ? nColorPaletteColors.length
      : DEFAULT_NCOLOR_COUNT;
    // Regenerate entire palette with new count for even spacing
    const next = generateNColorSwatches(currentCount + 1);
    setNColorPaletteColors(next);
  });
}
if (ncolorRemoveColor) {
  ncolorRemoveColor.addEventListener('click', () => {
    const currentCount = (nColorPaletteColors && nColorPaletteColors.length)
      ? nColorPaletteColors.length
      : DEFAULT_NCOLOR_COUNT;
    if (currentCount <= 2) {
      return;
    }
    // Regenerate entire palette with new count for even spacing
    const next = generateNColorSwatches(currentCount - 1);
    setNColorPaletteColors(next);
  });
}
if (cmapHueOffsetSlider) {
  // Initialize slider to current value and gradient
  cmapHueOffsetSlider.value = Math.round(nColorHueOffset * 100);
  refreshSlider('cmapHueOffset');
  updateCmapPanelUI();
  cmapHueOffsetSlider.addEventListener('input', (evt) => {
    nColorHueOffset = parseInt(evt.target.value, 10) / 100;
    // Regenerate N-color palette with new hue offset
    const count = nColorPaletteColors.length || DEFAULT_NCOLOR_COUNT;
    nColorPaletteColors = generateNColorSwatches(count);
    renderNColorSwatches();
    // Always update display (affects both N-color and instance mode for cyclic colormaps)
    clearColorCaches();
    markPaletteDirty();
    if (isWebglPipelineActive()) {
      markMaskTextureFullDirty();
      markOutlineTextureFullDirty();
    } else {
      redrawMaskCanvas();
    }
    // Re-derive the accent CSS variables from the CURRENT label's new color —
    // without this the label-input color updates (its background is set by
    // this same function) but the global accent (--accent-color / buttons /
    // sliders) stays stuck at whatever the label was BEFORE the hue shift.
    updateLabelControls();
    draw();
    scheduleStateSave();
  });
}
if (labelShuffleToggle) {
  labelShuffleToggle.addEventListener('change', (evt) => {
    labelShuffle = Boolean(evt.target.checked);
    // Invalidate shuffle permutation cache
    shufflePermutation = null;
    markPaletteDirty();
    updateLabelShuffleControls();
    clearColorCaches();
    markPaletteDirty();
    updateInstanceColormapPreview();
    if (!nColorActive) {
      if (isWebglPipelineActive()) {
        markMaskTextureFullDirty();
        markOutlineTextureFullDirty();
      } else {
        redrawMaskCanvas();
      }
      draw();
    }
    // Resync accent color — shuffle changes the current label's on-screen
    // color, so the global UI accent must be re-derived. Same reason as the
    // hue-offset handler: ``updateLabelControls()`` drives
    // ``updateAccentColorsFromRgb(...)`` off the current label's palette entry.
    updateLabelControls();
    scheduleStateSave();
  });
}
// The mode switch drives the two checkboxes (and so their existing handlers).
if (labelColorModeToggle) {
  labelColorModeToggle.addEventListener('click', (evt) => {
    const b = evt.target instanceof Element ? evt.target.closest('[data-mode]') : null;
    if (!b) return;
    const mode = b.getAttribute('data-mode');
    const setBox = (box, on) => {
      if (box && box.checked !== on) { box.checked = on; box.dispatchEvent(new Event('change', { bubbles: true })); }
    };
    if (mode !== 'ncolor') setBox(labelShuffleToggle, mode === 'shuffle');
    setBox(autoNColorToggle, mode === 'ncolor');
    syncLabelColorMode();
  });
}
if (labelClearButton) {
  labelClearButton.addEventListener('click', (evt) => {
    promptClearMasks({ skipConfirm: Boolean(evt.metaKey || evt.ctrlKey) });
  });
}
if (labelShuffleSeedInput) {
  const applySeed = (evt) => {
    const value = parseInt(evt.target.value, 10);
    labelShuffleSeed = Number.isFinite(value) ? value : 0;
    // Invalidate shuffle permutation cache
    shufflePermutation = null;
    markPaletteDirty();
    evt.target.value = String(labelShuffleSeed);
    clearColorCaches();
    markPaletteDirty();
    updateInstanceColormapPreview();
    if (!nColorActive) {
      if (isWebglPipelineActive()) {
        markMaskTextureFullDirty();
        markOutlineTextureFullDirty();
      } else {
        redrawMaskCanvas();
      }
      draw();
    }
    updateLabelControls();  // resync accent (see shuffle-toggle handler)
    scheduleStateSave();
  };
  labelShuffleSeedInput.addEventListener('change', applySeed);
  labelShuffleSeedInput.addEventListener('keydown', (evt) => {
    if (evt.key === 'Enter') {
      applySeed(evt);
    }
  });
}
// Use-GPU toggle now lives inside the dynamic plugin panel (Advanced
// Options group) and rides the standard /api/segment params payload — no
// dedicated handler here. Its value flows through getSegmentationSettingsPayload.
if (maskStyleButtons && maskStyleButtons.length) {
  maskStyleButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.getAttribute('data-mask-style');
      setMaskDisplayMode(mode);
    });
  });
}
if (segModeButtons && segModeButtons.length) {
  segModeButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.getAttribute('data-seg-mode');
      setSegMode(mode);
    });
  });
}
if (maskOpacitySlider) {
  maskOpacitySlider.addEventListener('input', (evt) => {
    setMaskOpacity(evt.target.value);
  });
  maskOpacitySlider.addEventListener('change', (evt) => {
    setMaskOpacity(evt.target.value);
  });
}
if (maskOpacityInput) {
  maskOpacityInput.addEventListener('input', (evt) => {
    if (evt.target.value === '') {
      return;
    }
    setMaskOpacity(evt.target.value);
  });
  maskOpacityInput.addEventListener('change', (evt) => {
    setMaskOpacity(evt.target.value);
  });
  attachNumberInputStepper(maskOpacityInput, (delta) => {
    setMaskOpacity(maskOpacity + delta);
  });
}
syncMaskThresholdControls();
syncFlowThresholdControls();
syncNiterControls();
setClusterEnabled(clusterEnabled, { silent: true });
setAffinitySegEnabled(affinitySegEnabled, { silent: true });
if (maskVisibilityToggle) {
  maskVisibilityToggle.checked = maskVisible;
}
setImageVisible(imageVisible, { silent: true });
if (imageHideToggle) {
  imageHideToggle.checked = !imageVisible;
}
setPanelCollapsed(labelStylePanel, !maskVisible);
syncMaskOpacityControls();
updateMaskStyleControls();
updateSegModeControls();
fetchSystemInfo();

let bootstrapped = false;
function boot() {
  if (bootstrapped) {
    return;
  }
  bootstrapped = true;
  log('boot (readyState=' + document.readyState + ')');
  initialize();
  setTimeout(resizeCanvas, 100);
  flushLogs();
}

if (document.readyState === 'complete' || document.readyState === 'interactive') {
  boot();
} else {
  window.addEventListener('load', boot);
}
window.addEventListener('pywebviewready', () => {
  setPywebviewReady(true);
  log('pywebview ready event');
  flushLogs();
  boot();
});
window.addEventListener('beforeunload', () => {
  shuttingDown = true;
  clearLogQueue();
});

if (typeof window !== 'undefined') {
  window.__VIEWER_DEBUG__ = window.__VIEWER_DEBUG__ || {};
  window.__VIEWER_DEBUG__.getCounters = () => ({
    draw: DEBUG_COUNTERS.draw,
    requestPaintFrame: DEBUG_COUNTERS.requestPaintFrame,
    flushMaskTextureUpdates: DEBUG_COUNTERS.flushMaskTextureUpdates,
    applyMaskRedrawImmediate: DEBUG_COUNTERS.applyMaskRedrawImmediate,
    affinityUpdateLastMs: DEBUG_COUNTERS.affinityUpdateLastMs,
  });
  window.__VIEWER_DEBUG__.resetCounters = () => {
    DEBUG_COUNTERS.draw = 0;
    DEBUG_COUNTERS.requestPaintFrame = 0;
    DEBUG_COUNTERS.flushMaskTextureUpdates = 0;
    DEBUG_COUNTERS.applyMaskRedrawImmediate = 0;
    DEBUG_COUNTERS.affinityUpdateLastMs = 0;
  };
  window.__VIEWER_DEBUG__.initializeWebglPipelineResources = (imageSource = null) => {
    initializeWebglPipelineResources(imageSource);
  };
  window.__VIEWER_DEBUG__.markMaskTextureFullDirty = () => {
    markMaskTextureFullDirty();
  };
  window.__VIEWER_DEBUG__.markOutlineTextureFullDirty = () => {
    markOutlineTextureFullDirty();
  };
  window.__VIEWER_DEBUG__.applyMaskRedrawImmediate = () => {
    applyMaskRedrawImmediate();
  };
  window.__VIEWER_DEBUG__.requestPaintFrame = () => {
    requestPaintFrame();
  };
  window.__VIEWER_DEBUG__.draw = () => {
    draw();
  };
  window.__VIEWER_DEBUG__.isWebglPipelineActive = () => isWebglPipelineActive();
  window.__VIEWER_DEBUG__.getMaskUploadState = () => ({
    isWebglPipelineActive: isWebglPipelineActive(),
    webglPipelineReady,
    needsMaskRedraw,
    maskTextureFullDirty,
    pendingMaskTextureFull,
    maskDirtyRegionCount: maskDirtyRegions.length,
    maskDirtyRegionsPreview: maskDirtyRegions.slice(0, 6),
    outlineTextureFullDirty,
    pendingOutlineTextureFull,
    outlineDirtyRegionCount: outlineDirtyRegions.length,
    outlineDirtyRegionsPreview: outlineDirtyRegions.slice(0, 6),
  });
  window.__VIEWER_DEBUG__.collectFillDiagnostics = (index = null) => {
    const painting = window.ViewerPainting;
    const state = painting && typeof painting.__debugGetState === 'function'
      ? painting.__debugGetState()
      : null;
    const ctx = state ? state.ctx : null;
    const startIdx = Number.isFinite(index)
      ? (index | 0)
      : (state && state.lastFillResult ? state.lastFillResult.startIdx | 0 : null);
    const maskValue = (ctx && Number.isFinite(startIdx) && startIdx >= 0 && startIdx < ctx.maskValues.length)
      ? ctx.maskValues[startIdx] | 0
      : null;
    const undoStack = window.ViewerHistory && typeof window.ViewerHistory.getUndoStack === 'function'
      ? window.ViewerHistory.getUndoStack()
      : [];
    const latestUndo = undoStack && undoStack.length ? undoStack[undoStack.length - 1] : null;
    const report = {
      index: startIdx,
      maskValue,
      lastFillResult: state ? state.lastFillResult || null : null,
      latestUndo: latestUndo
        ? {
          indicesLength: latestUndo.indices ? latestUndo.indices.length : 0,
          beforeSample: latestUndo.before ? latestUndo.before[0] : null,
          afterSample: latestUndo.after ? latestUndo.after[0] : null,
        }
        : null,
      counters: window.__VIEWER_DEBUG__.getCounters ? window.__VIEWER_DEBUG__.getCounters() : null,
      uploadState: window.__VIEWER_DEBUG__.getMaskUploadState ? window.__VIEWER_DEBUG__.getMaskUploadState() : null,
      forceGridMask: Boolean(window.__VIEWER_FORCE_GRID_MASK__),
    dirtyTracker: Object.assign({}, DEBUG_DIRTY_TRACKER),
    ctxFlags: ctx
      ? {
        hasMarkMaskTextureFullDirty: typeof ctx.markMaskTextureFullDirty === 'function',
        hasMarkOutlineTextureFullDirty: typeof ctx.markOutlineTextureFullDirty === 'function',
        hasMarkNeedsMaskRedraw: typeof ctx.markNeedsMaskRedraw === 'function',
        hasRequestPaintFrame: typeof ctx.requestPaintFrame === 'function',
        hasMarkMaskIndicesDirty: typeof ctx.markMaskIndicesDirty === 'function',
        hasMarkOutlineIndicesDirty: typeof ctx.markOutlineIndicesDirty === 'function',
        isWebglPipelineActive: typeof ctx.isWebglPipelineActive === 'function'
          ? Boolean(ctx.isWebglPipelineActive())
          : null,
      }
      : null,
      viewerState: {
        maskVisible,
        maskOpacity,
        outlinesVisible,
        imageVisible,
        showFlowOverlay,
        showDistanceOverlay,
        scale: viewState.scale,
        offsetX: viewState.offsetX,
        offsetY: viewState.offsetY,
        rotation: viewState.rotation,
      },
    paintingDiagnostics: {
      missingMaskDirty: (typeof globalThis === 'object' && globalThis.__VIEWER_DEBUG__)
        ? (globalThis.__VIEWER_DEBUG__.missingMaskDirty || 0)
        : 0,
      missingOutlineDirty: (typeof globalThis === 'object' && globalThis.__VIEWER_DEBUG__)
        ? (globalThis.__VIEWER_DEBUG__.missingOutlineDirty || 0)
        : 0,
    },
      finalizeCallCount: state && typeof state.finalizeCallCount === 'number'
        ? state.finalizeCallCount
        : 0,
      finalizeHistory: (typeof globalThis === 'object' && globalThis.__VIEWER_DEBUG__ && globalThis.__VIEWER_DEBUG__.finalizeHistory)
        ? globalThis.__VIEWER_DEBUG__.finalizeHistory.slice(-8)
        : null,
  };
    console.log('[debug-fill-report]', report);
    return report;
  };
  window.__VIEWER_DEBUG__.summarizeDirtyRegions = () => ({
    maskDirtyRegionCount: maskDirtyRegions.length,
    maskDirtyRegions: maskDirtyRegions.map((rect) => Object.assign({}, rect)),
    outlineDirtyRegionCount: outlineDirtyRegions.length,
    outlineDirtyRegions: outlineDirtyRegions.map((rect) => Object.assign({}, rect)),
    needsMaskRedraw,
    maskTextureFullDirty,
    outlineTextureFullDirty,
    dirtyTracker: Object.assign({}, DEBUG_DIRTY_TRACKER),
  });
  window.__VIEWER_DEBUG__.getDirtyTracker = () => Object.assign({}, DEBUG_DIRTY_TRACKER);
  window.__VIEWER_DEBUG__.summarizeAffinityGraph = () => {
    if (!affinityGraphInfo || !affinityGraphInfo.values) {
      return {
        hasGraph: false,
        showAffinityGraph,
      };
    }
    const { values, stepCount, width, height } = affinityGraphInfo;
    const planeStride = width * height;
    const counts = new Array(stepCount).fill(0);
    for (let step = 0; step < stepCount; step += 1) {
      const offset = step * planeStride;
      let count = 0;
      for (let i = 0; i < planeStride; i += 1) {
        if (values[offset + i]) {
          count += 1;
        }
      }
      counts[step] = count;
    }
    const totalEdges = counts.reduce((sum, c) => sum + c, 0);
    return {
      hasGraph: true,
      showAffinityGraph,
      width,
      height,
      stepCount,
      totalEdges,
      counts,
    };
  };
  window.__VIEWER_DEBUG__.highlightFillRect = (rect) => {
    showDebugFillOverlay(rect);
  };
  window.__VIEWER_DEBUG__.hashColor = (label) => {
    const golden = 0.61803398875;
    const t = ((label * golden) % 1 + 1) % 1;
    const angle = Math.PI * 2 * t;
    const r = Math.sin(angle) * 0.5 + 0.5;
    const g = Math.sin(angle + 2.09439510239) * 0.5 + 0.5;
    const b = Math.sin(angle + 4.18879020479) * 0.5 + 0.5;
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
  };
  window.__VIEWER_DEBUG__.resetWebglPipeline = () => {
    if (webglPipeline && webglPipeline.gl) {
      try {
        webglPipeline.gl.bindVertexArray(null);
      } catch (_) {
        /* ignore */
      }
    }
    webglPipeline = null;
    webglPipelineReady = false;
    pendingMaskTextureFull = false;
    pendingOutlineTextureFull = false;
    maskTextureFullDirty = false;
    outlineTextureFullDirty = false;
    maskDirtyRegions.length = 0;
    outlineDirtyRegions.length = 0;
    needsMaskRedraw = false;
  };
  window.__VIEWER_DEBUG__.getAffinityInfo = () => ({
    hasGraph: Boolean(affinityGraphInfo && affinityGraphInfo.values && affinityGraphInfo.values.length),
    stepCount: affinityGraphInfo ? affinityGraphInfo.stepCount | 0 : 0,
    nonZeroEdges: affinityGraphInfo && affinityGraphInfo.values ? affinityGraphInfo.values.some((v) => v !== 0) : false,
    showAffinityGraph,
    lastLocalAffinityBuild: window.__VIEWER_DEBUG__.lastLocalAffinityBuild || null,
  });
  window.__VIEWER_DEBUG__.setAffinitySentinel = (value = 255) => {
    if (!affinityGraphInfo || !affinityGraphInfo.values || !affinityGraphInfo.values.length) {
      console.warn('[affinity] no graph to mark');
      return false;
    }
    affinityGraphInfo.values[0] = value & 0xff;
    if (webglOverlay && webglOverlay.enabled) {
      webglOverlay.needsGeometryRebuild = true;
    }
    scheduleStateSave();
    return true;
  };
  window.__VIEWER_DEBUG__.getAffinityPersistSnapshot = () => ({
    source: affinityGraphSource,
    needsLocal: affinityGraphNeedsLocalRebuild,
    hasGraph: Boolean(affinityGraphInfo && affinityGraphInfo.values && affinityGraphInfo.values.length),
    firstByte: affinityGraphInfo && affinityGraphInfo.values ? affinityGraphInfo.values[0] : null,
    savedGraph: Boolean(savedViewerState && savedViewerState.affinityGraph && savedViewerState.affinityGraph.encoded),
  });
  // Debug function to get full affinity state for testing
  window.__VIEWER_DEBUG__.getAffinityState = () => ({
    showAffinityGraph,
    affinitySegEnabled,
    affinityGraphSource,
    affinityGraphNeedsLocalRebuild,
    hasAffinityGraphInfo: Boolean(affinityGraphInfo),
    hasValues: Boolean(affinityGraphInfo && affinityGraphInfo.values),
    hasSegments: Boolean(affinityGraphInfo && affinityGraphInfo.segments),
    stepCount: affinityGraphInfo ? affinityGraphInfo.stepCount : 0,
    width: affinityGraphInfo ? affinityGraphInfo.width : 0,
    height: affinityGraphInfo ? affinityGraphInfo.height : 0,
    valuesLength: affinityGraphInfo && affinityGraphInfo.values ? affinityGraphInfo.values.length : 0,
    webglOverlayEnabled: Boolean(webglOverlay && webglOverlay.enabled),
    nextSlot: webglOverlay ? webglOverlay.nextSlot : 0,
    maxUsedSlotIndex: webglOverlay ? webglOverlay.maxUsedSlotIndex : -1,
    savedAffinityGraphPayload: Boolean(savedAffinityGraphPayload),
  });
  // Debug function to access maskValues
  window.__VIEWER_DEBUG__.getMaskValues = () => maskValues;
  // Debug function to access nColorInstanceMask
  window.__VIEWER_DEBUG__.getNColorInstanceMask = () => nColorInstanceMask;
  // Debug function to check nColor state
  window.__VIEWER_DEBUG__.getNColorState = () => ({
    nColorActive,
    hasNColorInstanceMask: Boolean(nColorInstanceMask),
    instanceMaskLength: nColorInstanceMask ? nColorInstanceMask.length : 0,
    maskValuesLength: maskValues ? maskValues.length : 0,
  });
  // Debug function to update affinity for indices
  window.__VIEWER_DEBUG__.updateAffinityForIndices = (indices) => {
    if (!indices || !indices.length) return { error: 'no indices' };
    const before = window.__VIEWER_DEBUG__.getAffinityState();
    updateAffinityGraphForIndices(indices);
    const after = window.__VIEWER_DEBUG__.getAffinityState();
    return { before, after, indicesCount: indices.length };
  };
  // Debug function to check affinity edges in a region
  window.__VIEWER_DEBUG__.checkAffinityInRegion = (x, y, w, h) => {
    if (!affinityGraphInfo || !affinityGraphInfo.values) {
      return { error: 'no affinity graph' };
    }
    const info = affinityGraphInfo;
    const planeStride = info.width * info.height;
    let edgeCount = 0;
    for (let dy = 0; dy < h; dy++) {
      for (let dx = 0; dx < w; dx++) {
        const px = x + dx;
        const py = y + dy;
        const idx = py * info.width + px;
        if (idx < 0 || idx >= planeStride) continue;
        for (let s = 0; s < info.stepCount; s++) {
          if (info.values[s * planeStride + idx]) {
            edgeCount++;
          }
        }
      }
    }
    return {
      region: { x, y, w, h },
      edgeCount,
      stepCount: info.stepCount,
    };
  };
  // Debug function to paint a region and update affinity
  window.__VIEWER_DEBUG__.paintAndUpdateAffinity = (x, y, w, h, label) => {
    if (!maskValues) return { error: 'no maskValues' };
    const width = imgWidth;
    const height = imgHeight;
    const indices = [];
    for (let dy = 0; dy < h; dy++) {
      for (let dx = 0; dx < w; dx++) {
        const px = x + dx;
        const py = y + dy;
        const idx = py * width + px;
        if (idx >= 0 && idx < maskValues.length) {
          maskValues[idx] = label;
          indices.push(idx);
        }
      }
    }
    const stateBefore = window.__VIEWER_DEBUG__.getAffinityState();
    updateAffinityGraphForIndices(indices);
    const stateAfter = window.__VIEWER_DEBUG__.getAffinityState();
    const affinityInRegion = window.__VIEWER_DEBUG__.checkAffinityInRegion(x, y, w, h);
    return {
      paintedCount: indices.length,
      label,
      stateBefore,
      stateAfter,
      affinityInRegion,
    };
  };
}
// no incremental rebuild method; geometry rebuilds in ensureWebglGeometry

async function clearCacheAndReload() {
  const confirmed = await showConfirmDialog('Clear cached viewer state and reload?', { confirmText: 'Clear', cancelText: 'Cancel' });
  if (!confirmed) {
    return;
  }
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      const storageKeys = Object.keys(window.localStorage);
      storageKeys
        .filter((key) => key.startsWith('VIEWER') || key.startsWith('__viewer') || key.includes('viewer'))
        .forEach((key) => {
          try {
            window.localStorage.removeItem(key);
          } catch (_) {
            /* ignore */
          }
        });
    }
  } catch (_) {
    // ignore storage access errors
  }
  try {
    await fetch('/api/clear_state', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId }),
    });
  } catch (_) {
    // ignore errors
  }
  window.location.reload();
}

// Clear cache button removed; now available via context menu

// Build the segmentation panel from the active plugin's WidgetSpec list.
// If no plugin is registered, no panel is inserted into the DOM.
if (typeof ViewerPluginPanel !== 'undefined') {
  ViewerPluginPanel.init().then(() => {
    // Live re-trigger: any widget change (slider drag, toggle flip, segmented
    // selection) immediately schedules a debounced re-segment. For plugins
    // that declare a `resegment` capability (e.g. omnipose) this routes
    // through /api/resegment and reuses the cached network predictions —
    // only the cheap reconstruction step runs, so the UI stays responsive.
    ViewerPluginPanel.onParamsChanged(() => {
      try {
        scheduleMaskRebuild({ interactive: true });
      } catch (err) {
        console.warn('[plugin-panel] onParamsChanged → scheduleMaskRebuild', err);
      }
    });
  }).catch((err) => {
    console.warn('[plugin-panel] init failed', err);
  });
}
