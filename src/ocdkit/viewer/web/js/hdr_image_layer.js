/* hdr_image_layer.js — the viewer's image colormap layer.
 *
 * Backed by the dispatched `ColormapImage.createColormapRenderer` — WebGPU (HDR,
 * lifted, adaptive to the display headroom) when available, else WebGL2 (SDR,
 * same colormap clamped). ONE path: the layer renders the colormapped image on a
 * canvas UNDER the main #canvas; the WebGL #canvas keeps drawing labels/masks/
 * overlays transparently on top (its image is suppressed while the layer is on).
 *
 * app.js drives it through window.OcdHdr (all no-ops if unsupported):
 *   OcdHdr.setImage(imageData, w, h)   // RGBA ImageData, on load
 *   OcdHdr.setColormap(name)           // viewer colormap name
 *   OcdHdr.setRange(vmin, vmax)        // contrast window, normalized 0..1
 *   OcdHdr.setGamma(g)                 // display gamma
 *   OcdHdr.setActive(bool)            // real colormap selected
 *   OcdHdr.draw(mat3col9)             // each frame: image→clip matrix
 */
(function () {
  'use strict';
  const CI = window.ColormapImage, HC = window.HdrColormap, HH = window.HdrHeadroom;
  const supported = !!(CI && HC);   // WebGL2 SDR is ~universal; WebGPU adds HDR

  const api = { active: false, backend: null, hdr: false,
    supported: function () { return supported; }, isActive: function () { return this.active; } };
  window.OcdHdr = api;
  if (!supported) {
    api.setImage = api.setColormap = api.setRange = api.setGamma = api.setInvert = api.draw = api.setVisible = api.setOnLight = function () {};
    api.setActive = function () {};
    return;
  }

  let canvas = null, renderer = null, headroom = null, ready = false;
  // settings that arrive before the renderer is ready (its WebGPU device is
  // created asynchronously), applied once it is; hdr / gain null = not set yet
  const pending = { img: null, cmap: 'viridis', range: null, gamma: null, matrix: null, transparent: false, invert: false,
                    hdr: null, gain: null };
  // originalImageData is already top-row-first (same as the displayed image), and
  // the viewer's matrix maps image-px→clip upright — so NO extra flip (an earlier
  // FLIP_Y guess mirrored the image vs the native render).
  const FLIP_Y = false;

  function ensureCanvas() {
    if (canvas) return canvas;
    const viewer = document.getElementById('viewer');
    canvas = document.createElement('canvas');
    canvas.id = 'hdrCanvas';
    canvas.style.cssText = 'position:absolute; inset:0; width:100%; height:100%; z-index:0; display:none; pointer-events:none;';
    if (api.visible === false) canvas.style.visibility = 'hidden';
    viewer.insertBefore(canvas, viewer.firstChild);   // below #canvas (labels on top)
    return canvas;
  }

  (async function init() {
    ensureCanvas();
    headroom = HH ? new HH() : null;
    const force = (typeof window !== 'undefined' && window.__ocdForceWebgl) || false;
    renderer = await CI.createColormapRenderer(canvas, { hdr: true, headroom: headroom, forceWebgl: force });
    api.backend = renderer.backend; api.hdr = !!renderer.hdr;
    ready = true;
    // the HDR choice made while the renderer started (it starts with HDR on, so
    // a saved "off" restored on page load was lost and the image came up in HDR)
    if (pending.hdr !== null) api.setHdr(pending.hdr);
    if (pending.gain !== null) api.setGain(pending.gain);
    if (pending.img) api.setImage(pending.img.data, pending.img.w, pending.img.h);
    api.setColormap(pending.cmap);
    if (pending.range) api.setRange(pending.range[0], pending.range[1]);
    if (pending.gamma != null) api.setGamma(pending.gamma);
    if (pending.invert) api.setInvert(true);
    if (pending.transparent) api.setTransparent(true);
    if (pending.onLight) api.setOnLight(true);
    if (pending.matrix) api.draw(pending.matrix);
  })().catch(function (e) { console.warn('[OcdHdr] init failed:', e); });

  function intensityFrom(imageData, w, h) {
    // full-precision values (0..1, one per pixel) come as a Float32Array
    if (imageData instanceof Float32Array && imageData.length === w * h) {
      if (!FLIP_Y) return imageData;
      const flipped = new Float32Array(w * h);
      for (let y = 0; y < h; y += 1) flipped.set(imageData.subarray((h - 1 - y) * w, (h - y) * w), y * w);
      return flipped;
    }
    const d = imageData.data || imageData;
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y += 1) {
      const srcRow = FLIP_Y ? (h - 1 - y) : y;
      for (let x = 0; x < w; x += 1) {
        const i = (srcRow * w + x) * 4;
        out[y * w + x] = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;
      }
    }
    return out;
  }

  api.setImage = function (imageData, w, h) {
    if (!ready) { pending.img = { data: imageData, w: w, h: h }; return; }
    renderer.setImage(intensityFrom(imageData, w, h), w, h);
  };
  api.setColormap = function (name) {
    if (!ready) { pending.cmap = name; return; }
    renderer.setColormap(name);
  };
  api.setRange = function (vmin, vmax) {
    if (!ready) { pending.range = [vmin, vmax]; return; }
    renderer.setRange(vmin, vmax);
  };
  api.setGamma = function (g) {
    if (!ready) { pending.gamma = g; return; }
    renderer.setGamma(g);
  };
  // Inverted display: 1 - windowed value (dark objects on a bright background).
  api.setInvert = function (on) {
    if (!ready) { pending.invert = !!on; return; }
    if (renderer.setInvert) renderer.setInvert(!!on);
  };
  // Force the image SDR (unlifted) vs HDR — lets the central HDR toggle drive
  // the image too. No-op on the WebGL2 backend (already SDR).
  api.setHdr = function (on) {
    this.hdr = !!on;
    if (!ready) { pending.hdr = !!on; return; }
    if (renderer.setHdr) renderer.setHdr(!!on);
  };
  api.setGain = function (g) {
    this._gain = g;
    if (!ready) { pending.gain = g; return; }
    if (renderer.setGain) renderer.setGain(g);
  };
  // Transparent low end (the colormap's alpha follows its lightness).
  api.setTransparent = function (on) {
    this.transparent = !!on;
    if (!ready) { pending.transparent = !!on; return; }
    if (renderer.setTransparent) renderer.setTransparent(!!on);
  };
  // A light backdrop (the light theme): reversed colormap, opacity from the value.
  api.setOnLight = function (on) {
    this.onLight = !!on;
    if (!ready) { pending.onLight = !!on; return; }
    if (renderer.setOnLight) renderer.setOnLight(!!on);
  };
  // The image hidden (the panel's eye): the layer stays live, just not shown.
  api.visible = true;
  api.setVisible = function (on) {
    this.visible = !!on;
    if (canvas) canvas.style.visibility = on ? '' : 'hidden';
  };
  api.setActive = function (on) {
    this.active = !!on;
    if (canvas) canvas.style.display = on ? 'block' : 'none';
    // #canvas has its own opaque background (#111) that would hide the overlay
    // beneath it; clear it while active (the #viewer #111 backdrop remains). The
    // WebGL content itself goes transparent via u_baseAlpha (drawWebglFrame).
    const mc = document.getElementById('canvas');
    if (mc) mc.style.background = on ? 'transparent' : '';
    if (on && ready) renderer.requestRedraw();
  };
  api.draw = function (mat3col9) {
    const m = Array.prototype.slice.call(mat3col9, 0, 9);   // copy: caller reuses the buffer
    if (!ready) { pending.matrix = m; return; }
    updateSdrRegions();
    renderer.setTransform(m);
  };

  // The image stays in standard range under the glass panels, title pill and
  // menus: the system glass (and a CSS backdrop blur) blurs an HDR backdrop and
  // only then clips it to SDR white, so dark cells under a panel read light.
  // (renderer.setSdrRegions, hdr_colormap.js; ignored while HDR is off.)
  const GLASS_SELECTOR = '.panel-section, .window-bar, .omni-context-menu, .histogram-menu, .omni-confirm, .omni-tooltip';
  const SDR_INSET = 2, SDR_FADE = 6, SDR_SMALL = 80;   // CSS px
  function updateSdrRegions() {
    if (!ready || !renderer.setSdrRegions || !canvas) return;
    const c = canvas.getBoundingClientRect();
    const out = [];
    document.querySelectorAll(GLASS_SELECTOR).forEach(function (el) {
      const r = el.getBoundingClientRect();
      if (r.width < 1 || r.height < 1 || r.right < c.left || r.left > c.right || r.bottom < c.top || r.top > c.bottom) return;
      if (el.closest('[hidden]')) return;
      const cs = getComputedStyle(el);
      if (cs.visibility === 'hidden') return;
      // (a tooltip or menu that has faded out keeps its box; skip it)
      let op = 1;
      for (let e = el; e && e !== document.documentElement && op > 0.05; e = e.parentElement) {
        op *= parseFloat(getComputedStyle(e).opacity);
      }
      if (!(op > 0.05)) return;
      const rad = parseFloat(cs.borderTopLeftRadius) || 0;
      // A panel's region starts INSIDE it and fades in: any of the
      // standard-range image showing outside the glass reads as a dark outline
      // against the HDR image around it (under the glass the fade is blurred
      // away). A small element (the title pill, a tooltip) is covered to its
      // edge: there the fade would be most of it, and the HDR it let through
      // shows clipped.
      const small = Math.min(r.width, r.height) < SDR_SMALL;
      const inset = small ? 0 : SDR_INSET;
      out.push({ x0: r.left - c.left + inset, y0: r.top - c.top + inset,
                 x1: r.right - c.left - inset, y1: r.bottom - c.top - inset,
                 r: Math.max(0, rad - inset), fade: small ? 1 : SDR_FADE });
    });
    renderer.setSdrRegions(out);
  }
  // panels move without the image redrawing: a column scrolls, a pane folds,
  // a menu opens; follow them on the next frame
  let regionsPending = false;
  function scheduleSdrRegions() {
    if (regionsPending) return;
    regionsPending = true;
    requestAnimationFrame(function () { regionsPending = false; updateSdrRegions(); });
  }
  window.addEventListener('scroll', scheduleSdrRegions, { passive: true, capture: true });
  window.addEventListener('resize', scheduleSdrRegions, { passive: true });
  if (typeof ResizeObserver === 'function') {
    const ro = new ResizeObserver(scheduleSdrRegions);
    const watch = function () { document.querySelectorAll(GLASS_SELECTOR).forEach(function (el) { ro.observe(el); }); };
    // panes added later (plugins, in the side columns) and menus that open (on
    // the body): observe them too. Not the whole subtree: text in the panels
    // changes on every pointer move.
    const mo = new MutationObserver(function () { watch(); scheduleSdrRegions(); });
    const start = function () {
      watch();
      [document.body, document.getElementById('leftPanel'), document.getElementById('sidebar')].forEach(function (el) {
        if (el) mo.observe(el, { childList: true });
      });
    };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
  }
  // (folding a pane animates its height; ResizeObserver reports each step)
  document.addEventListener('transitionend', scheduleSdrRegions, true);
  api._dbg = function () {
    if (!renderer) return { ready: false };
    return { backend: renderer.backend, w: renderer._w, h: renderer._h,
      cw: renderer._cw, ch: renderer._ch,
      clientW: canvas && canvas.clientWidth, clientH: canvas && canvas.clientHeight,
      display: canvas && canvas.style.display, vmin: renderer._vmin, vmax: renderer._vmax,
      gamma: renderer._gamma, matrix: renderer._matrix,
      hdr: renderer._hdr, headroom: renderer._headroomVal, gain: renderer._gain, lutPeak: renderer._lutPeak };
  };
})();
