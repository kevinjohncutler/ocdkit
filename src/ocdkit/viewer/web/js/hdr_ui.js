/* hdr_ui.js — centralized HDR for the viewer chrome.
 *
 * Reality check: WKWebView accepts CSS `color(srgb-linear …)` with >1 components
 * but CLAMPS them to SDR white — so CSS cannot render HDR. The only real HDR
 * surface is a canvas (same as the image layer). So:
 *   • the colormap PREVIEW is a small WebGPU canvas (glows), driven by the gain;
 *   • the IMAGE layer is driven by the same gain (OcdHdr.setGain);
 *   • accent colors keep a centralized `--hdr-gain` / srgb-linear override — it
 *     is SDR-identical at gain 1 and will light up automatically if/when an
 *     engine renders extended CSS color (today it stays SDR).
 *
 * One knob: the gain slider + the HDR toggle. window.OcdHdrUI exposes
 * { available, enabled, gain, setEnabled, setGain, refresh }.
 */
(function () {
  'use strict';
  const root = document.documentElement;
  const HC = window.HdrColormap, CI = window.ColormapImage, HH = window.HdrHeadroom;
  const api = { available: false, enabled: true, gain: 1.0, transparent: false, light: false };
  // HDR in effect: available, switched on, and not the light theme. On the light
  // theme the image is dark on light (the colormap reversed), so a lift would
  // only brighten the clear end past the page; HDR waits for the dark theme.
  function hdrOn() { return api.available && api.enabled && !api.light; }
  window.OcdHdrUI = api;

  function available() {
    const hd = !!(window.matchMedia && matchMedia('(dynamic-range: high)').matches);
    return hd && !!(typeof navigator !== 'undefined' && navigator.gpu) && !!(CI && HC);
  }

  // sRGB component → linear-light (for the srgb-linear accent override).
  function toLin(c) { c = Math.max(0, Math.min(1, c)); return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
  function refreshAccentLinear() {
    const v = getComputedStyle(root).getPropertyValue('--accent-color').trim();
    let r, g, b;
    const hex = /^#?([0-9a-fA-F]{6})$/.exec(v);
    if (hex) { const n = parseInt(hex[1], 16); r = (n >> 16 & 255) / 255; g = (n >> 8 & 255) / 255; b = (n & 255) / 255; }
    else { const m = /rgba?\(([^)]+)\)/.exec(v); if (!m) return; const p = m[1].split(',').map(function (s) { return parseFloat(s); }); r = p[0] / 255; g = p[1] / 255; b = p[2] / 255; }
    root.style.setProperty('--accent-lr', toLin(r).toFixed(4));
    root.style.setProperty('--accent-lg', toLin(g).toFixed(4));
    root.style.setProperty('--accent-lb', toLin(b).toFixed(4));
  }

  // ── HDR colormap preview — a canvas placed INSIDE the cmap dropdown's toggle,
  // over its SDR ::before gradient (z-index -1) and under the chevron (z-index
  // 1), so the dropdown background itself becomes the HDR colormap. A canvas
  // keeps HDR even inside a positioned element (unlike a gain-map image, which
  // Safari forces to SDR under position:relative/absolute). CSS color() clamps,
  // so a canvas is the only real HDR surface. ──
  let pCanvas = null, pR = null, pHeadroom = null;
  // the histogram's transfer curve: an HDR canvas inside the clipped curve element
  let hCanvas = null, hR = null, hRamp = null;
  function setHistRamp() {
    if (!hR || !hRamp) return;
    const W = hRamp.length, img = new Float32Array(W * 2);
    img.set(hRamp, 0); img.set(hRamp, W);
    hR.setImage(img, W, 2); hR.setRange(0, 1);
  }
  function ensureHistCurve() {
    const host = document.getElementById('histogramCurve');
    if (!CI || !host) return null;
    if (!hCanvas) {
      hCanvas = document.createElement('canvas');
      hCanvas.style.cssText = 'position:absolute; inset:0; width:100%; height:100%; pointer-events:none; display:none;';
      CI.createColormapRenderer(hCanvas, { hdr: true, headroom: HH ? new HH() : null }).then(function (r) {
        hR = r; setHistRamp(); updatePreview();
      });
    }
    if (hCanvas.parentElement !== host) host.appendChild(hCanvas);
    return host;
  }
  let gainSliderEl = null, gainNumEl = null;     // HDR gain slider + number field
  let uiSliderEl = null, uiNumEl = null;         // HDR UI brightness slider + number field
  function dropdownToggle() {
    const pill = document.getElementById('imageCmapIconPill');   // the colormap icon, when the panel has one
    if (pill) return pill;
    const sel = document.getElementById('imageCmapSelect');
    const wrap = sel && sel.closest('.dropdown--gradient-preview');
    return wrap ? wrap.querySelector('.dropdown-toggle') : null;
  }
  function ensurePreview() {
    if (!CI) return;
    const toggle = dropdownToggle();
    if (!toggle) return;
    if (!pCanvas) {
      pCanvas = document.createElement('canvas');
      pCanvas.id = 'hdrCmapPreview';
      pCanvas.style.cssText = 'position:absolute; inset:0; z-index:0; pointer-events:none; border-radius:inherit; clip-path: inset(var(--control-inset) round var(--control-inset-radius)); display:none;';
      pHeadroom = HH ? new HH() : null;
      CI.createColormapRenderer(pCanvas, { hdr: true, headroom: pHeadroom }).then(function (r) {
        pR = r;
        setRamp();
        updatePreview();
      });
    }
    if (pCanvas.parentElement !== toggle) {
      toggle.appendChild(pCanvas);   // (re)attach after a dropdown re-render
      if (toggle.id === 'imageCmapIconPill') pCanvas.style.clipPath = 'none';   // (the icon pill clips it)
    }
  }
  // the dropdown: a left-to-right ramp; the colormap icon: a bottom-to-top ramp
  // over its grid (output 0 at the grid's bottom, 1 at its top, like its CSS gradient)
  function setRamp() {
    if (!pR) return;
    const icon = !!document.getElementById('imageCmapIconPill');
    const W = icon ? 2 : 256, H = icon ? 96 : 4, ramp = new Float32Array(W * H);
    for (let y = 0; y < H; y += 1) for (let x = 0; x < W; x += 1) {
      ramp[y * W + x] = icon ? Math.min(1, Math.max(0, ((1 - (y + 0.5) / H) - 0.125) / 0.75)) : x / (W - 1);
    }
    pR.setImage(ramp, W, H); pR.setRange(0, 1);
  }
  function cmapName() {
    const s = document.getElementById('imageCmapSelect'); const n = (s && s.value) || 'viridis';
    if (document.getElementById('imageCmapIconPill')) return n;          // the icon shows every colormap, grayscale too
    const wrap = s && s.closest('.dropdown--gradient-preview');
    if (!wrap || !wrap.classList.contains('has-gradient')) return null;   // (the dropdown is plain now: the icon shows the colormap)
    return (n === 'gray' || n === 'gray-clip') ? null : n;
  }
  function updatePreview() {
    const on = hdrOn();
    ensurePreview();
    const n = cmapName();
    // Show the HDR canvas only while HDR is on; otherwise the toggle's SDR
    // ::before gradient shows through.
    if (pCanvas) pCanvas.style.display = (n && hdrOn()) ? 'block' : 'none';
    // the histogram curve: HDR canvas while HDR is on, else its CSS gradient
    const host = ensureHistCurve();
    if (host) {
      const live = !!(n && hdrOn() && hR);
      host.classList.toggle('hdr-live', live);
      hCanvas.style.display = live ? 'block' : 'none';
      if (live) {
        hR.setColormap(n);
        if (hR.setTransparent) hR.setTransparent(api.transparent);
        if (hR.setHdr) hR.setHdr(on);
        if (hR.setGain) hR.setGain(on ? api.gain : 1);
        hR.requestRedraw();
      }
    }
    if (!pR || !n) return;
    pR.setColormap(n);
    if (pR.setTransparent) pR.setTransparent(api.transparent);
    if (pR.setHdr) pR.setHdr(on);
    if (pR.setGain) pR.setGain(on ? api.gain : 1);
    pR.requestRedraw();
  }

  function apply() {
    const on = hdrOn();
    root.style.setProperty('--hdr-gain', on ? String(api.gain) : '1');
    // The panels beside an HDR image: a CSS brightness filter on a composited
    // layer is applied by the system compositor, which keeps values above SDR
    // white in an EDR window (measured: brightness(k) lights white to about
    // k^2.2 x SDR white), so the panels' contents (text, icons, controls) are
    // lifted to api.uiGain x SDR white; the glass stays as it is. The factor is
    // on gamma-encoded values, hence 1/2.2.
    root.style.setProperty('--hdr-ui-boost', on ? String(Math.pow(api.uiGain, 1 / 2.2)) : '1');
    root.classList.toggle('hdr-ui', on);
    refreshAccentLinear();
    updatePreview();
    if (window.OcdHdr) {
      if (OcdHdr.setHdr) OcdHdr.setHdr(on);
      if (OcdHdr.setGain) OcdHdr.setGain(on ? api.gain : 1);
    }
    if (window.OcdHdr && OcdHdr.setTransparent) OcdHdr.setTransparent(api.transparent);
    try {
      const vt = window.__volumeMode && window.__volumeMode.gpu && window.__volumeMode.gpu();
      if (vt && vt.setTransparent) vt.setTransparent(api.transparent);
    } catch (e) { /* volume not in 3D mode */ }
    const tt = document.getElementById('cmapTransparentToggle');
    if (tt) tt.checked = api.transparent;
    // grayscale uses the 2D HDR layer only while HDR is on (or transparency): re-check the gate
    if (typeof window.__viewerSyncHdrImageLayer === 'function') {
      try { window.__viewerSyncHdrImageLayer(); } catch (e) { /* app not ready */ }
    }
    // Drive the 3D volume too (same lift as the 2D image layer) when it's live.
    try {
      const vg = window.__volumeMode && window.__volumeMode.gpu && window.__volumeMode.gpu();
      if (vg && vg.setHdr) { vg.setGain(on ? api.gain : 1); vg.setHdr(on); }
    } catch (e) { /* volume not in 3D mode */ }
    const sw = document.getElementById('hdrToggle');
    if (sw) {
      sw.checked = api.enabled;                  // (the choice, kept while the light theme suspends it)
      sw.disabled = api.light;
      const chip = document.getElementById('hdrToggleChip');
      if (chip) {
        chip.classList.toggle('is-suspended', api.light);
        chip.title = api.light
          ? 'HDR is off on the light theme (the image is dark on light there); it comes back on the dark theme'
          : 'HDR: render the image in HDR, up to the display\'s measured headroom';
      }
    }
    // gain + measured headroom only matter while HDR is on
    // gain + headroom: shown while HDR is on and the gain slider is switched on
    // in the image panel's right-click menu
    for (const id of ['hdrGainRow', 'hdrHeadroomVal']) {
      const el = document.getElementById(id);
      if (el) el.style.display = (on && api.gainVisible) ? '' : 'none';
    }
    const uiRow = document.getElementById('hdrUiRow');
    if (uiRow) uiRow.style.display = on ? '' : 'none';
    if (window.ViewerUI && ViewerUI.normalizeLabelWidths) ViewerUI.normalizeLabelWidths();
    // re-measure the gain slider once visible (measured while hidden it is 0 wide)
    if (on && window.ViewerUI && ViewerUI.refreshSlider) {
      requestAnimationFrame(function () { ViewerUI.refreshSlider('hdrGainSlider'); ViewerUI.refreshSlider('hdrUiSlider'); });
    }
    if (uiSliderEl) {
      uiSliderEl.value = String(api.uiGain);
      if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider('hdrUiSlider');
    }
    if (uiNumEl) { uiNumEl.value = api.uiGain.toFixed(2); uiNumEl.disabled = !on; }
    // (the range input is detached once the slider component registers it, so
    // keep references instead of looking it up by id)
    if (gainSliderEl) {
      gainSliderEl.value = String(api.gain);
      if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider('hdrGainSlider');
    }
    if (gainNumEl) { gainNumEl.value = api.gain.toFixed(2); gainNumEl.disabled = !on; }

  }

  // Persist the user's HDR choice (enabled + gain) so it survives a refresh.
  // v2: gain is now a multiple of the display's headroom (1 = exactly the
  // headroom), so a gain saved under the old meaning is not reused.
  const HDR_STORE = 'ocdkit-hdr-v2';
  function _persist() {
    try { localStorage.setItem(HDR_STORE, JSON.stringify({ enabled: api.enabled, gain: api.gain })); } catch (e) {}
  }
  function _restore() {
    try { const s = JSON.parse(localStorage.getItem(HDR_STORE) || 'null'); return (s && typeof s.enabled === 'boolean') ? s : null; }
    catch (e) { return null; }
  }

  api.setEnabled = function (on) { api.enabled = !!on && api.available; _persist(); apply(); };
  api.setGain = function (g) { api.gain = Math.max(0.25, Math.min(4, g)); _persist(); apply(); };
  // How bright the panels are while HDR is on, as a multiple of SDR white (1 =
  // as without HDR); saved on its own.
  const UI_GAIN_STORE = 'ocdkit-hdr-ui-gain';
  api.uiGain = 2.0;
  try { const v = parseFloat(localStorage.getItem(UI_GAIN_STORE)); if (v >= 1 && v <= 4) api.uiGain = v; } catch (e) {}
  api.setUiGain = function (g) {
    api.uiGain = Math.max(1, Math.min(4, Number.isFinite(g) ? g : 1));
    try { localStorage.setItem(UI_GAIN_STORE, String(api.uiGain)); } catch (e) {}
    apply();
  };
  // Transparent low end, for 2D and 3D; independent of HDR, so saved on its own.
  const TRANSP_STORE = 'ocdkit-cmap-transparent';
  try { api.transparent = localStorage.getItem(TRANSP_STORE) === '1'; } catch (e) {}
  api.setTransparent = function (on) {
    api.transparent = !!on;
    try { localStorage.setItem(TRANSP_STORE, api.transparent ? '1' : '0'); } catch (e) {}
    apply();
    if (window.__refreshCmapIcon) window.__refreshCmapIcon();   // the colormap icon shows the transparency too
  };
  api.refresh = function () { refreshAccentLinear(); updatePreview(); };
  api.setLight = function (on) { on = !!on; if (on === api.light) return; api.light = on; apply(); };
  try { api.light = !!(window.__viewerIsLightTheme && window.__viewerIsLightTheme()); } catch (e) {}
  api.setHistogramRamp = function (ramp) {
    hRamp = ramp;
    if (hR) { setHistRamp(); if (hdrOn()) hR.requestRedraw(); }
  };
  // The gain slider is hidden unless switched on (image panel, right-click).
  const GAIN_VIS_STORE = 'ocdkit-hdr-gain-visible';
  try { api.gainVisible = localStorage.getItem(GAIN_VIS_STORE) === '1'; } catch (e) { api.gainVisible = false; }
  api.setGainVisible = function (on) {
    api.gainVisible = !!on;
    try { localStorage.setItem(GAIN_VIS_STORE, api.gainVisible ? '1' : '0'); } catch (e) {}
    apply();
  };
  (function attachGainMenu() {
    const panel = document.getElementById('intensityPanel');
    if (!panel) { if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', attachGainMenu); return; }
    panel.addEventListener('contextmenu', function (e) {
      if (!api.available || !(window.ViewerUI && ViewerUI.openPanelMenu)) return;
      ViewerUI.openPanelMenu(e, [{
        label: 'HDR gain slider',
        tip: 'Show the HDR gain slider (a multiple of the display headroom) while HDR is on',
        checked: api.gainVisible,
        onChange: function (on) { api.setGainVisible(on); },
      }]);
    });
  })();

  function injectStyle() {
    const css =
      ':root { --hdr-gain: 1; }\n' +
      // The preview canvas sits in the dropdown toggle at z-index 0; lift the
      // chevron and the hidden label above it. The chevron keeps its base
      // position:absolute (do NOT force position:relative — that broke its
      // centring); z-index applies to it since it is already positioned.
      '.dropdown--gradient-preview .dropdown-label { position: relative; z-index: 2; }\n' +
      '.dropdown--gradient-preview .dropdown-toggle-chevron { z-index: 2; }\n' +
      ':root.hdr-ui { --accent-color: color(srgb-linear ' +
      'calc(var(--accent-lr, 1) * var(--hdr-gain)) ' +
      'calc(var(--accent-lg, 1) * var(--hdr-gain)) ' +
      'calc(var(--accent-lb, 1) * var(--hdr-gain))); }\n' +
      '#hdrToggleRow { display: none; flex-direction: column; gap: 6px; margin-top: 0; }\n' +
      ':root.hdr-available #hdrToggleRow { display: flex; }\n' +
      '#hdrToggleChip { display: none; }\n' +
      ':root.hdr-available #hdrToggleChip { display: flex; }\n' +

      '#hdrHeadroomVal { font-size: 10px; opacity: .75; letter-spacing: .02em; }\n' +
      // The contents of each panel, menu and dialog, never the element that
      // carries the glass or a backdrop blur: a filtered group cuts the glass off
      // from what is behind it, and it turns opaque. (Each child is its own
      // composited layer, so the compositor applies the filter.)
      ':root.hdr-ui .panel-section > *, :root.hdr-ui .window-bar > *, ' +
      ':root.hdr-ui .omni-context-menu > *, :root.hdr-ui .histogram-menu > *, :root.hdr-ui .omni-confirm > *, ' +
      ':root.hdr-ui .omni-tooltip > * { filter: brightness(var(--hdr-ui-boost, 1)); will-change: transform; }\n';
    const s = document.createElement('style'); s.id = 'hdrUiStyle'; s.textContent = css;
    document.head.appendChild(s);
  }

  function injectControls() {
    const panel = document.getElementById('imageCmapPanel');
    if (!panel) return;
    ensurePreview();
    const row = document.createElement('div'); row.id = 'hdrToggleRow'; row.className = 'control';
    // HDR on/off: a switch, like the "transparent" row above it
    const btn = document.createElement('div');
    btn.className = 'control label-style-row';
    btn.innerHTML = '<span class="control-heading control-heading--lower">HDR</span>' +
      '<label class="toggle toggle-left" title="Render the image in HDR, up to the display\'s measured headroom">' +
      '<input type="checkbox" id="hdrToggle" /><span class="toggle-switch"></span></label>';
    btn.querySelector('#hdrToggle').addEventListener('change', function (e) { api.setEnabled(e.target.checked); });
    // Same markup as the other panel sliders (filled track + number field).
    const gainRow = document.createElement('div');
    gainRow.id = 'hdrGainRow'; gainRow.className = 'control slider-inline';
    gainRow.title = 'Multiple of the display headroom: 1 = brightest color exactly at the display limit, above 1 clips';
    gainRow.innerHTML =
      '<span class="control-heading control-heading--lower control-heading--icon" title="HDR gain"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2.5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8"/></svg></span>' +
      '<div class="slider-row">' +
      '<div class="slider" id="hdrGainSliderRoot" data-slider-type="single">' +
      '<input type="range" id="hdrGainSlider" min="0.25" max="4" step="0.05" /></div>' +
      '<div class="number-field" data-number-id="hdrGainInput">' +
      '<input type="number" id="hdrGainInput" min="0.25" max="4" step="0.05" /></div></div>';
    gainSliderEl = gainRow.querySelector('#hdrGainSlider');
    gainNumEl = gainRow.querySelector('#hdrGainInput');
    gainSliderEl.value = String(api.gain); gainNumEl.value = api.gain.toFixed(2);
    gainSliderEl.addEventListener('input', function () { api.setGain(parseFloat(gainSliderEl.value)); });
    gainNumEl.addEventListener('change', function () { api.setGain(parseFloat(gainNumEl.value) || 1); });
    if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
      ViewerUI.attachNumberInputStepper(gainNumEl, function (d) { api.setGain(api.gain + d); });
    }
    const hr = document.createElement('div'); hr.id = 'hdrHeadroomVal';
    // HDR is an icon toggle beside alpha and invert when the panel has a slot for it
    const chip = document.getElementById('hdrToggleChip');
    if (chip) {
      const input = btn.querySelector('#hdrToggle');
      chip.title = 'HDR: render the image in HDR, up to the display\'s measured headroom';
      chip.append(input);
      const t = document.createElement('span'); t.className = 'icon-toggle-text'; t.textContent = 'HDR';
      chip.append(t);
    } else {
      row.appendChild(btn);
    }
    // UI brightness while HDR is on (a multiple of SDR white)
    const uiRow = document.createElement('div');
    uiRow.id = 'hdrUiRow'; uiRow.className = 'control slider-inline';
    uiRow.title = 'Brightness of the panels while HDR is on, as a multiple of standard white (1 = as without HDR)';
    uiRow.innerHTML =
      '<span class="control-heading control-heading--lower control-heading--icon" title="Panel brightness under HDR"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4.5" width="18" height="15" rx="2.5"/><path d="M9 4.5v15"/></svg></span>' +
      '<div class="slider-row">' +
      '<div class="slider" id="hdrUiSliderRoot" data-slider-type="single">' +
      '<input type="range" id="hdrUiSlider" min="1" max="4" step="0.05" /></div>' +
      '<div class="number-field" data-number-id="hdrUiInput">' +
      '<input type="number" id="hdrUiInput" min="1" max="4" step="0.05" /></div></div>';
    uiSliderEl = uiRow.querySelector('#hdrUiSlider');
    uiNumEl = uiRow.querySelector('#hdrUiInput');
    uiSliderEl.value = String(api.uiGain); uiNumEl.value = api.uiGain.toFixed(2);
    uiSliderEl.addEventListener('input', function () { api.setUiGain(parseFloat(uiSliderEl.value)); });
    uiNumEl.addEventListener('change', function () { api.setUiGain(parseFloat(uiNumEl.value) || 1); });
    if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
      ViewerUI.attachNumberInputStepper(uiNumEl, function (d) { api.setUiGain(api.uiGain + d); });
    }
    row.appendChild(gainRow); row.appendChild(uiRow); row.appendChild(hr); panel.appendChild(row);
    const uroot = uiRow.querySelector('#hdrUiSliderRoot');
    if (window.ViewerUI && ViewerUI.registerSlider) {
      uroot.dataset.sliderId = 'hdrUiSlider';
      ViewerUI.registerSlider(uroot);
    }
    const sroot = gainRow.querySelector('#hdrGainSliderRoot');
    if (window.ViewerUI && ViewerUI.registerSlider) {
      sroot.dataset.sliderId = 'hdrGainSlider';
      ViewerUI.registerSlider(sroot);
    }
  }

  // ── Live display headroom ──────────────────────────────────────────────
  // Browsers hide it, but when the viewer server runs on this same Mac it can
  // read it from macOS (GET /api/display_headroom). Publishing it as
  // window.__edrHeadroom lets every HdrHeadroom consumer (2D image, colormap
  // preview, 3D volume) follow it live; the desktop app injects the same value.
  const LOCAL = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
  function showHeadroom() {
    const el = document.getElementById('hdrHeadroomVal');
    if (!el) return;
    const v = window.__edrHeadroom;
    el.textContent = (typeof v === 'number' && v > 0)
      ? 'display headroom ' + v.toFixed(1) + '× (measured)'
      : 'display headroom unknown (assuming 4×)';
  }
  function pollHeadroom() {
    if (!LOCAL) { showHeadroom(); return; }
    // the desktop app feeds it directly (edr_bridge.start_edr_pump): one source
    if (window.__edrNative) { showHeadroom(); setTimeout(pollHeadroom, 2000); return; }
    fetch('/api/display_headroom').then(function (r) { return r.json(); }).then(function (d) {
      if (d && d.available) {
        window.__edrHeadroom = d.headroom;     // the potential: never the 'current' value, which
                                               // reads 1.0 until HDR is already on screen
        showHeadroom();
        setTimeout(pollHeadroom, 2000);      // follows brightness changes
      } else {
        showHeadroom();                      // no EDR display here: keep the fallback
      }
    }).catch(function () { showHeadroom(); });
  }

  function start() {
    injectStyle(); injectControls(); pollHeadroom();
    const tt = document.getElementById('cmapTransparentToggle');
    if (tt) {
      tt.checked = api.transparent;
      tt.addEventListener('change', function () { api.setTransparent(tt.checked); });
    }
    if (api.transparent) apply();          // restore the saved choice even without HDR
    let tries = 0;
    (function poll() {
      api.available = available();
      root.classList.toggle('hdr-available', api.available);
      if (api.available) {
        const saved = _restore();
        if (saved) {                       // honour the user's persisted choice
          api.gain = Math.max(0.25, Math.min(4, saved.gain || 1));
          api.enabled = saved.enabled;
          apply();
        } else {
          api.setEnabled(true);            // first run → default ON when available
        }
        return;
      }
      if (tries++ < 20) setTimeout(poll, 250);
    })();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
  // The preview re-syncs on colormap change because app.js's
  // updateImageCmapPanelUI calls OcdHdrUI.refresh() at its end.
})();
