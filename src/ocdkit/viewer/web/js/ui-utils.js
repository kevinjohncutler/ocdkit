/**
 * ViewerUI — Pure DOM helpers, widget registration, and UI utilities.
 *
 * Exports to window.ViewerUI following the existing IIFE + classic script pattern.
 * No ES modules — PyWebView breaks with type="module".
 */
(function (global) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Constants
  // ---------------------------------------------------------------------------
  var FILENAME_TRUNCATE = 10;

  var isIOSDevice = typeof navigator !== 'undefined' && (
    /iPad|iPhone|iPod/.test(navigator.userAgent)
    || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
  );
  var isSafariWebKit = typeof navigator !== 'undefined'
    && /AppleWebKit/.test(navigator.userAgent)
    && !/Chrome|CriOS|Edg|Firefox|FxiOS/.test(navigator.userAgent);

  // ---------------------------------------------------------------------------
  // Math / value utilities
  // ---------------------------------------------------------------------------

  function clamp(value, min, max) {
    if (!Number.isFinite(value)) {
      return min;
    }
    return Math.min(max, Math.max(min, value));
  }

  function normalizeAngle(angle) {
    if (!Number.isFinite(angle)) {
      return 0;
    }
    return Math.atan2(Math.sin(angle), Math.cos(angle));
  }

  // ---------------------------------------------------------------------------
  // Color utilities
  // ---------------------------------------------------------------------------

  function rgbToCss(rgb) {
    return 'rgb(' + (rgb[0] | 0) + ', ' + (rgb[1] | 0) + ', ' + (rgb[2] | 0) + ')';
  }

  function parseCssColor(value) {
    if (!value || typeof value !== 'string') {
      return null;
    }
    var trimmed = value.trim();
    if (trimmed.startsWith('#')) {
      var hex = trimmed.slice(1);
      if (hex.length === 3) {
        return [
          parseInt(hex[0] + hex[0], 16),
          parseInt(hex[1] + hex[1], 16),
          parseInt(hex[2] + hex[2], 16),
        ];
      }
      if (hex.length === 6) {
        return [
          parseInt(hex.slice(0, 2), 16),
          parseInt(hex.slice(2, 4), 16),
          parseInt(hex.slice(4, 6), 16),
        ];
      }
    }
    var match = trimmed.match(/rgba?\(([^)]+)\)/i);
    if (match) {
      var parts = match[1].split(',').map(function (part) { return Number(part.trim()); });
      if (parts.length >= 3 && parts.every(function (val) { return Number.isFinite(val); })) {
        return parts.slice(0, 3).map(function (val) { return Math.max(0, Math.min(255, val)); });
      }
    }
    return null;
  }

  function readableTextColor(rgb) {
    var r = rgb[0], g = rgb[1], b = rgb[2];
    var luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
    return luminance > 0.62 ? 'rgba(20, 20, 20, 0.86)' : '#f6f6f6';
  }

  function lightenRgb(rgb, amount) {
    if (amount === undefined) { amount = 0.25; }
    var clampChannel = function (value) { return Math.max(0, Math.min(255, value)); };
    var mix = function (a, b) { return Math.round(a + (b - a) * amount); };
    return [
      clampChannel(mix(rgb[0], 255)),
      clampChannel(mix(rgb[1], 255)),
      clampChannel(mix(rgb[2], 255)),
    ];
  }

  // ---------------------------------------------------------------------------
  // Cursor builders
  // ---------------------------------------------------------------------------

  function svgCursorUrl(svg) {
    return 'url("data:image/svg+xml;utf8,' + encodeURIComponent(svg) + '") 16 16, auto';
  }

  function buildDotCursorCss(size, rgba) {
    if (size === undefined) { size = 16; }
    if (rgba === undefined) { rgba = [128, 128, 128, 0.5]; }
    var r = rgba[0], g = rgba[1], b = rgba[2], a = rgba[3];
    var radius = Math.max(2, Math.floor(size / 4));
    var cx = Math.floor(size / 2);
    var cy = Math.floor(size / 2);
    var svg = '<?xml version="1.0" encoding="UTF-8"?>'
      + '<svg xmlns="http://www.w3.org/2000/svg" width="' + size + '" height="' + size
      + '" viewBox="0 0 ' + size + ' ' + size + '">'
      + '<circle cx="' + cx + '" cy="' + cy + '" r="' + radius
      + '" fill="rgb(' + r + ',' + g + ',' + b + ')" fill-opacity="' + a + '" />'
      + '</svg>';
    return 'url("data:image/svg+xml;utf8,' + encodeURIComponent(svg) + '") ' + cx + ' ' + cy + ', auto';
  }

  // ---------------------------------------------------------------------------
  // String / format utilities
  // ---------------------------------------------------------------------------

  function truncateFilename(name, keep) {
    if (keep === undefined) { keep = FILENAME_TRUNCATE; }
    if (!name || typeof name !== 'string') {
      return '';
    }
    var lastDot = name.lastIndexOf('.');
    var hasExt = lastDot > 0 && lastDot < name.length - 1;
    var base = hasExt ? name.slice(0, lastDot) : name;
    var ext = hasExt ? name.slice(lastDot) : '';
    if (base.length <= keep * 2) {
      return base + ext;
    }
    return base.slice(0, keep) + '...' + base.slice(-keep) + ext;
  }

  // Wheel zoom as a natural-log scale step, so a gesture zooms by how far it
  // moves rather than by how many events the browser splits it into.
  //   pinch (Chromium and Firefox send a trackpad pinch as ctrl + wheel, deltaY =
  //     -100 ln(scale) per event): exp(-deltaY / 100), so the image follows the
  //     fingers exactly as Safari's gesture events do;
  //   trackpad two-finger scroll (many small pixel deltas; Chromium and WebKit
  //     report wheelDeltaY = -3 deltaY for these): proportional to the distance;
  //   mouse wheel (a notch is a multiple of 120 in wheelDeltaY, or line deltas):
  //     a fixed 10 % step per notch, as before.
  // Each event is capped at a factor of 2 so one odd event cannot jump the view.
  var WHEEL_ZOOM = { pinchPerPx: 1 / 100, scrollPerPx: 1 / 250, notch: Math.log(1.1), maxStep: Math.LN2 };
  function wheelZoomLog(evt) {
    var dy = Number(evt.deltaY) || 0;
    if (!dy) { return 0; }
    var step;
    if (evt.deltaMode === 1 || evt.deltaMode === 2) {               // lines or pages: a notched wheel
      step = -Math.sign(dy) * WHEEL_ZOOM.notch * Math.max(1, Math.round(Math.abs(dy) / 3));
    } else if (evt.ctrlKey) {                                      // trackpad pinch (or ctrl + wheel)
      step = -dy * WHEEL_ZOOM.pinchPerPx;
    } else {
      var legacy = Number(evt.wheelDeltaY) || 0;
      var trackpad = legacy ? Math.abs(legacy + 3 * dy) < 1e-3 * Math.max(1, Math.abs(legacy))
                            : Math.abs(dy) < 50;
      step = trackpad ? -dy * WHEEL_ZOOM.scrollPerPx
                      : -Math.sign(dy) * WHEEL_ZOOM.notch * Math.max(1, Math.round(Math.abs(legacy || 120) / 120));
    }
    return Math.max(-WHEEL_ZOOM.maxStep, Math.min(WHEEL_ZOOM.maxStep, step));
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) {
      return '--';
    }
    var units = ['B', 'KB', 'MB', 'GB', 'TB'];
    var value = Math.max(0, bytes);
    var idx = 0;
    while (value >= 1024 && idx < units.length - 1) {
      value /= 1024;
      idx += 1;
    }
    return value.toFixed(idx >= 2 ? 1 : 0) + ' ' + units[idx];
  }

  // ---------------------------------------------------------------------------
  // DOM interaction utilities
  // ---------------------------------------------------------------------------

  function flashButton(btn) {
    if (!btn) return;
    btn.classList.remove('shortcut-flash');
    void btn.offsetWidth; // force reflow to restart animation
    btn.classList.add('shortcut-flash');
    btn.addEventListener('animationend', function () { btn.classList.remove('shortcut-flash'); }, { once: true });
  }

  function setPanelCollapsed(panel, collapsed) {
    if (!panel) {
      return;
    }
    if (collapsed) {
      panel.classList.add('panel-collapsed');
    } else {
      panel.classList.remove('panel-collapsed');
    }
    var icon = panel.querySelector('.pane-icon');
    if (icon) { icon.setAttribute('aria-expanded', collapsed ? 'false' : 'true'); }
  }
  // A pane's corner icon collapses and expands the pane (its header row stays);
  // it does nothing else. Clicks and keys are handled once at the document, so
  // panes built later (plugin panes) collapse too; wirePaneIcons() only marks
  // each icon as a button, and runs again whenever a pane is added.
  function togglePaneFromIcon(icon) {
    var panel = icon.closest('.panel-section');
    if (!panel) { return; }
    var open = panel.classList.contains('panel-collapsed');
    if (!floating || !panel.closest('.side-panel')) { setPanelCollapsed(panel, !open); return; }
    movePanes(function () {
      setPanelCollapsed(panel, !open);
      if (open) { settlePanes(panel); } else { fitPanes(panel.parentElement); }
    });
    if (floating.onChange) {
      floating.onChange(columnPanes().filter(function (p) { return p.classList.contains('panel-collapsed'); }).map(function (p) { return p.id; }));
    }
  }
  // Floating panes: the image fills the window and the .side-panel columns lie over
  // it. A collapsed pane is only its icon, an open one covers what is behind it, and
  // nothing moves aside (controls.css, html[data-panes="float"]). The icons stand in
  // the middle of the edge; dragging one moves them all along the edge, and one that
  // is held for a moment first changes places with the others. Opt-in:
  //   floatPanes({ collapsed: ['viewPane'], onChange: function (ids) { ... },
  //                places: {...}, onMove: function (places) { ... } })
  // collapsed: the ids of the panes to start with as icons (default: all of
  // them); onChange gets them when a pane is opened or closed. onMove gets where the
  // icons are after a drag, to be passed as places the next time:
  // { left: { at: 0 (top) to 1 (bottom), order: [ids] }, right: {...} }.
  // oneSide: a media query, such as '(max-aspect-ratio: 1/1)'. While it holds, all panes are
  // in the left column, those of the right one below the others (places.one says where).
  var floating = null, lastOpened = null, oneSide = null, fromRight = new Set();
  function columnPanes() { return Array.from(document.querySelectorAll('.side-panel > .panel-section')); }
  function sideOf(column) { return column.classList.contains('side-panel--right') ? 'right' : 'left'; }
  function eachColumn(run) { document.querySelectorAll('.side-panel').forEach(run); }
  function isOpen(pane) { return !pane.classList.contains('panel-collapsed'); }
  // the panes of a column that are there now, from the top
  function shownPanes(column) {
    return Array.from(column.children).filter(function (p) {
      return p.classList.contains('panel-section') && (p.classList.contains('pane-covered') || p.getClientRects().length);
    }).sort(function (a, b) { return (a.style.order || 0) - (b.style.order || 0); });
  }
  // Where the places of a column are kept.
  function placeOfColumn(column) { return oneSide && oneSide.matches ? 'one' : sideOf(column); }
  function gatherPanes() {
    var left = document.querySelector('.side-panel--left'), right = document.querySelector('.side-panel--right');
    if (!oneSide || !left || !right) { return; }
    var moved = columnPanes().filter(function (p) {
      if (oneSide.matches && p.parentElement === right) { fromRight.add(p); return true; }
      return !oneSide.matches && p.parentElement === left && fromRight.has(p);
    });
    if (!moved.length) { return; }
    Array.from(moves.keys()).forEach(stopPane);
    stood.clear();
    moved.forEach(function (p) { (oneSide.matches ? left : right).appendChild(p); });
  }
  function floatPanes(options) {
    floating = options || {};
    oneSide = floating.oneSide ? window.matchMedia(floating.oneSide) : null;
    gatherPanes();
    if (oneSide) {
      oneSide.addEventListener('change', function () { gatherPanes(); placePanes(); settlePanes(null); eachColumn(stand); });
    }
    document.documentElement.dataset.panes = 'float';
    var start = floating.collapsed;
    columnPanes().forEach(function (pane) {
      setPanelCollapsed(pane, !start || start.indexOf(pane.id) >= 0);
    });
    wirePaneIcons();
    placePanes();
    countPanes();
    settlePanes(null);
    document.addEventListener('pointerdown', dragIcons);
    if (host) {
      document.documentElement.dataset.panesHost = '';
      ['click', 'keyup', 'pointerup', 'transitionend', 'scroll'].forEach(function (n) { document.addEventListener(n, function () { requestAnimationFrame(tellHost); }, true); });
      new MutationObserver(tellHost).observe(document.documentElement, { attributes: true });      // (the theme)
    }
    var width = window.innerWidth;
    window.addEventListener('resize', function () {
      if (window.innerWidth !== width) { width = window.innerWidth; settlePanes(null); }
      eachColumn(function (column) { fitPanes(column); stand(column); });
    });
  }
  // How many icons each column has, for the room above them. Panes come and go with the
  // image and the plugin, and a hidden pane has no size.
  function countPanes() {
    var count = function () {
      document.querySelectorAll('.side-panel .pane-icon').forEach(centerIcon);
      eachColumn(function (column) {
        document.documentElement.style.setProperty('--' + sideOf(column) + '-panes', shownPanes(column).length);
        fitPanes(column);
        glide(column);
      });
    };
    var sizes = new ResizeObserver(count);
    var watch = function () { gatherPanes(); document.querySelectorAll('.side-panel > .panel-section, .side-panel > .panel-section > .panel-header').forEach(function (p) { sizes.observe(p); }); placePanes(); count(); };
    eachColumn(function (column) { new MutationObserver(watch).observe(column, { childList: true }); });
    watch();
  }
  // Every open pane can be reached as a whole. One that needs the room of the icons of its
  // column covers them, the nearest above it first, then those below it. If the window is
  // still too low, its rows scroll. Several open panes that do not fit: the column scrolls
  // under a mouse wheel; for a finger, or with all panes in one column, the one opened last stays.
  function fitPanes(column) {
    tellHost();
    var panes = shownPanes(column), style = getComputedStyle(column), gap = parseFloat(style.rowGap) || 0;
    var room = column.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
    panes.forEach(function (p) { p.classList.remove('pane-covered'); });
    var heights = new Map(), open = [];
    var total = function (list) { return list.reduce(function (sum, p) { return sum + heights.get(p) + gap; }, -gap); };
    var measure = function () {
      open = panes.filter(isOpen);
      panes.forEach(function (p) {
        var at = p.scrollTop, full;
        p.classList.remove('pane-tall');
        p.style.maxHeight = 'none';
        full = p.getBoundingClientRect().height;
        p.style.maxHeight = '';
        heights.set(p, Math.min(full, room));
        p.classList.toggle('pane-tall', full > room + 0.5);
        if (full <= room + 0.5) { return; }
        var header = p.querySelector(':scope > .panel-header'), head = header ? header.offsetHeight + 18 : 0;
        p.style.setProperty('--pane-height', room + 'px');
        p.style.setProperty('--pane-head', head + 'px');
        p.classList.toggle('pane-tall-head', head > room / 2);
        p.scrollTop = at;
      });
    };
    measure();
    if (open.length > 1 && total(panes) > room && ((oneSide && oneSide.matches) || window.matchMedia('(pointer: coarse)').matches)) {
      var stays = open.indexOf(lastOpened) >= 0 ? lastOpened : open[0];
      open.forEach(function (p) { if (p !== stays) { setPanelCollapsed(p, true); } });
      measure();
    }
    if (open.length !== 1) { return; }
    var at = panes.indexOf(open[0]), near = panes.slice(0, at).reverse().concat(panes.slice(at + 1));
    var left = panes.slice();
    near.forEach(function (p) {
      if (total(left) <= room + 0.5) { return; }
      p.classList.add('pane-covered');
      left.splice(left.indexOf(p), 1);
    });
  }
  // How panes move. The layout is at once what it will be; only the picture of it follows, as
  // with the menu of a glass button in iOS: the surface of a pane (its ::before) grows out of
  // the icon on a spring, with the rows in it, and shrinks back into it. Icons in its way
  // leave, and the others glide.
  function spring(response, damping, seconds) {
    var w = 2 * Math.PI / response, d = w * Math.sqrt(1 - damping * damping), at = [];
    for (var i = 0; i <= 40; i++) {
      var t = seconds * i / 40;
      at.push(i === 40 ? 1 : +(1 - Math.exp(-damping * w * t) * (Math.cos(d * t) + damping * w / d * Math.sin(d * t))).toFixed(4));
    }
    var easing = 'linear(' + at.join(', ') + ')';
    if (!window.CSS || !CSS.supports('transition-timing-function', easing)) { easing = 'cubic-bezier(0.2, 0.9, 0.3, 1)'; }
    return { duration: seconds * 1000, easing: easing };
  }
  var OPENS = spring(0.36, 0.8, 0.5), CLOSES = spring(0.28, 0.99, 0.36);
  var moves = new Map(), stood = new Map();      // pane: { runs: animations, undo: function }; pane: its place in the window
  function still() { return host || !document.body.animate || window.matchMedia('(prefers-reduced-motion: reduce)').matches; }
  function animatePane(pane, undo, list) {
    stopPane(pane);
    var move = { undo: undo, runs: list.map(function (a) { return a[0].animate(a[1], a[2]); }) };
    moves.set(pane, move);
    Promise.all(move.runs.map(function (r) { return r.finished; })).then(function () { if (moves.get(pane) === move) { stopPane(pane); } }, function () {});
  }
  function stopPane(pane) {
    var move = moves.get(pane);
    if (!move) { return; }
    moves.delete(pane);
    move.runs.forEach(function (r) { r.cancel(); });
    if (move.undo) { move.undo(); }
  }
  // where a pane is in its column, whatever moves at the moment
  function placeOf(pane) { return pane.offsetTop - pane.parentElement.scrollTop; }
  function stand(column) { tellHost(); shownPanes(column).forEach(function (p) { stood.set(p, placeOf(p)); }); }
  // Panes that found themselves elsewhere (the one above has other rows now) go there.
  function glide(column) {
    tellHost();
    shownPanes(column).forEach(function (p) {
      var from = stood.get(p), to = placeOf(p);
      if (p.classList.contains('pane-covered')) { stood.delete(p); return; }
      stood.set(p, to);
      if (from === undefined || Math.abs(from - to) < 0.5 || moves.has(p) || p.classList.contains('pane-lifted') || still()) { return; }
      animatePane(p, null, [[p, { transform: ['translateY(' + (from - to) + 'px)', 'none'] }, CLOSES]]);
    });
  }
  // the surface of a pane as it is drawn now, also in the middle of a move
  function surfaceOf(pane) {
    var b = pane.getBoundingClientRect(), s = getComputedStyle(pane, '::before');
    if (s.position !== 'absolute') { return { top: b.top, left: b.left, right: b.right, bottom: b.bottom }; }
    var v = function (n) { return (parseFloat(s[n]) || 0) + 1; };
    return { top: b.top + v('top'), left: b.left + v('left'), right: b.right - v('right'), bottom: b.bottom - v('bottom') };
  }
  function rowsOf(pane) {
    var header = pane.querySelector(':scope > .panel-header');
    return Array.from(pane.children).concat(header ? Array.from(header.children) : []).filter(function (r) {
      return r !== header && !r.classList.contains('pane-icon') && r.getClientRects().length;
    });
  }
  // An app around the page can draw the icons and the way between an icon and its pane itself, with
  // the glass buttons of its system. It has a message handler named "panes" (WebKit), which gets
  // { dark, panes: [{ id, side, label, open, shown, lifted, box: [x, y, width, height], radius, icon }] }
  // whenever any of it changes, in time to look at a pane that is about to close. Folded panes are
  // then invisible here, and still where they belong. One that opens is held back (.pane-held)
  // until the app calls ViewerUI.paneShown(id).
  var host = typeof window !== 'undefined' && window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.panes;
  var telling = false, told = '', drawings = new Map(), held = new Map();
  function tellHost() {
    if (!host || !floating || telling) { return; }
    telling = true;
    Promise.resolve().then(function () {
      telling = false;
      var dark = false, panes = [];
      columnPanes().forEach(function (p, i) {
        var icon = p.querySelector('.pane-icon'), b = p.getBoundingClientRect(), open = isOpen(p);
        if (!p.id) { p.id = 'pane-' + i; }
        if (!icon) { return; }
        var style = getComputedStyle(p), rgb = (getComputedStyle(icon).color.match(/[\d.]+/g) || [0]).map(Number);
        dark = rgb[0] > (rgb[0] <= 1 && /srgb/.test(getComputedStyle(icon).color) ? 0.5 : 127);
        // (a menu or a dialog of the page may lie over an icon)
        var top = b.width && document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
        panes.push({ id: p.id, side: sideOf(p.parentElement), label: (icon.getAttribute('aria-label') || icon.title || '').split(':')[0], open: open,
          shown: b.width > 0 && !p.classList.contains('pane-covered') && (open || !top || p.contains(top) || p.classList.contains('pane-lifted')),
          lifted: p.classList.contains('pane-lifted'), box: [b.left, b.top, b.width, b.height], radius: parseFloat(style.borderTopLeftRadius) || 0, icon: drawingOf(p.id, icon) });
      });
      var all = JSON.stringify({ dark: dark, panes: panes });
      if (all !== told) { told = all; host.postMessage(JSON.parse(all)); }
    });
  }
  // The drawing of an icon as a picture (only its shape counts), three pixels to the point.
  function drawingOf(id, icon) {
    var svg = icon.querySelector('svg'), size = svg && svg.getBoundingClientRect(), have = drawings.get(id);
    if (!svg || !size.width || (have && have.of === svg.outerHTML)) { return have ? have.url : ''; }
    var made = { of: svg.outerHTML, url: have ? have.url : '' }, copy = svg.cloneNode(true), from = [svg].concat(Array.from(svg.querySelectorAll('*')));
    drawings.set(id, made);
    [copy].concat(Array.from(copy.querySelectorAll('*'))).forEach(function (n, i) {
      var s = getComputedStyle(from[i]);
      ['stroke', 'fill', 'stroke-width', 'stroke-linecap', 'stroke-linejoin', 'stroke-dasharray', 'opacity', 'fill-opacity', 'stroke-opacity'].forEach(function (k) { n.style.setProperty(k, s.getPropertyValue(k)); });
    });
    copy.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    copy.setAttribute('width', size.width * 3); copy.setAttribute('height', size.height * 3);
    copy.style.width = copy.style.height = '';
    var image = new Image();
    image.onload = function () {
      var canvas = document.createElement('canvas');
      canvas.width = Math.round(size.width * 3); canvas.height = Math.round(size.height * 3);
      canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
      made.url = canvas.toDataURL('image/png');
      tellHost();
    };
    image.src = 'data:image/svg+xml,' + encodeURIComponent(new XMLSerializer().serializeToString(copy));
    return made.url;
  }
  function paneShown(id) {
    var pane = document.getElementById(id);
    clearTimeout(held.get(id));
    if (pane) { pane.classList.remove('pane-held'); }
  }
  // Runs what opens or closes panes, and shows the way from before to after.
  function movePanes(change) {
    // (the rows of a pane that opens can be measured now, before anybody sees them)
    var run = function () { change(); normalizeLabelWidths(); };
    if (host) {
      var were = columnPanes().filter(isOpen);
      run();
      columnPanes().forEach(function (p) {
        if (!isOpen(p)) { paneShown(p.id); return; }
        if (were.indexOf(p) >= 0) { return; }
        p.classList.add('pane-held');
        held.set(p.id, setTimeout(function () { paneShown(p.id); }, 2500));      // (whatever the app does)
      });
      eachColumn(stand);
      return;
    }
    if (still()) { run(); eachColumn(stand); return; }
    var before = new Map();
    columnPanes().forEach(function (p) {
      if (!p.getClientRects().length || p.classList.contains('pane-covered')) { return; }
      var icon = p.querySelector('.pane-icon'), at = surfaceOf(p), open = isOpen(p);
      before.set(p, { at: at, open: open, icon: icon && icon.getBoundingClientRect().top, rows: open ? rowsOf(p).map(function (r) { return [r, r.getBoundingClientRect()]; }) : [] });
    });
    Array.from(moves.keys()).forEach(stopPane);
    run();
    columnPanes().forEach(function (p) {
      var was = before.get(p), column = p.parentElement, covered = p.classList.contains('pane-covered');
      if (!covered && !p.getClientRects().length) { return; }
      if (covered) {
        if (!was || was.open) { return; }
        var c = column.getBoundingClientRect();
        p.classList.add('pane-leaving');
        p.style.left = was.at.left - c.left + column.scrollLeft + 'px';
        p.style.top = was.at.top - c.top + column.scrollTop + 'px';
        animatePane(p, function () { p.classList.remove('pane-leaving'); p.style.left = p.style.top = ''; },
          [[p, { opacity: [1, 0], transform: ['none', 'scale(0.6)'] }, { duration: 150, easing: 'ease-out', fill: 'forwards' }]]);
        return;
      }
      if (!was) {
        animatePane(p, null, [[p, { opacity: [0, 1], transform: ['scale(0.6)', 'none'] }, { duration: 220, delay: 90, easing: 'ease-out', fill: 'backwards' }]]);
        return;
      }
      var b = p.getBoundingClientRect(), open = isOpen(p), dy = was.at.top - b.top;
      if (open === was.open) {
        if (Math.abs(dy) > 0.5) { animatePane(p, null, [[p, { transform: ['translateY(' + dy + 'px)', 'none'] }, open ? OPENS : CLOSES]]); }
        return;
      }
      var right = sideOf(column) === 'right', way = open ? OPENS : CLOSES, icon = p.querySelector('.pane-icon'), list = [];
      list.push([p, [
        { top: was.at.top - b.top - 1 + 'px', left: was.at.left - b.left - 1 + 'px', right: b.right - was.at.right - 1 + 'px', bottom: b.bottom - was.at.bottom - 1 + 'px' },
        { top: '-1px', left: '-1px', right: '-1px', bottom: '-1px' }], Object.assign({ pseudoElement: '::before' }, way)]);
      // (under the system glass the shadow belongs to the pane, which is already as large as it will be)
      if (getComputedStyle(p).boxShadow !== 'none') { list.push([p, [{ boxShadow: '0 0 0 transparent' }, { boxShadow: '0 0 0 transparent', offset: 0.6 }, {}], { duration: way.duration }]); }
      if (icon && Math.abs(was.icon - icon.getBoundingClientRect().top) > 0.5) {
        list.push([icon, { transform: ['translateY(' + (was.icon - icon.getBoundingClientRect().top) + 'px)', 'none'] }, way]);
      }
      // the rows fill the surface all the way: they are as much smaller as it is narrower, from its outer upper corner
      var big = open ? b : was.at, small = open ? was.at : b, scale = Math.min(1, (small.right - small.left) / (big.right - big.left));
      var shrunk = 'translateY(' + (small.top - big.top) + 'px) scale(' + scale + ')';
      var origin = function (r) { return (right ? big.right - r.left : big.left - r.left) + 'px ' + (big.top - r.top) + 'px'; };
      if (open) {
        p.classList.add('pane-opening');
        rowsOf(p).map(function (r) { return [r, r.getBoundingClientRect()]; }).forEach(function (r) {
          list.push([r[0], { transform: [shrunk, 'none'], transformOrigin: [origin(r[1]), origin(r[1])] }, way]);
          list.push([r[0], [{ opacity: 0 }, { opacity: 0, offset: 0.1 }, { offset: 0.45 }, {}], { duration: way.duration }]);
        });
        animatePane(p, function () { p.classList.remove('pane-opening'); }, list);
        return;
      }
      // the rows stay for a moment where they were, out of the layout
      p.classList.add('pane-closing');
      var kept = was.rows.map(function (r) {
        var row = r[0], a = r[1], set = { position: 'absolute', margin: '0', 'box-sizing': 'border-box', 'max-width': 'none', left: a.left - b.left - 1 + 'px', top: a.top - b.top - 1 + 'px', width: a.width + 'px', height: a.height + 'px', 'pointer-events': 'none' }, had = {};
        if (a.bottom > was.at.bottom + 1 || a.top < was.at.top - 1) { set.visibility = 'hidden'; }      // (it was scrolled out)
        Object.keys(set).forEach(function (n) { had[n] = row.style.getPropertyValue(n); row.style.setProperty(n, set[n]); });
        list.push([row, { transform: ['none', shrunk], transformOrigin: [origin(a), origin(a)] }, Object.assign({ fill: 'forwards' }, way)]);
        list.push([row, { opacity: [getComputedStyle(row).opacity, 0] }, { duration: 130, easing: 'ease-out', fill: 'forwards' }]);
        return [row, had];
      });
      animatePane(p, function () {
        p.classList.remove('pane-closing');
        kept.forEach(function (k) { Object.keys(k[1]).forEach(function (n) { k[0].style.setProperty(n, k[1][n]); }); });
      }, list);
    });
    eachColumn(stand);
  }
  // The drawing of an icon in the middle of its box, whatever empty space it was drawn with.
  function centerIcon(icon) {
    var svg = icon.querySelector('svg'), size = svg && svg.viewBox.baseVal;
    if (!size || !size.width || icon.dataset.centered || !svg.getClientRects().length) { return; }
    var b = svg.getBBox();
    if (!b.width && !b.height) { return; }
    icon.dataset.centered = '1';
    svg.setAttribute('viewBox', [b.x + (b.width - size.width) / 2, b.y + (b.height - size.height) / 2, size.width, size.height].join(' '));
  }
  // Puts the icons where they were dragged. A pane that is not in the saved order keeps
  // its place among the others.
  function placePanes() {
    eachColumn(function (column) {
      var side = sideOf(column), place = (floating.places || {})[placeOfColumn(column)] || {}, all = Array.from(column.children);
      if (typeof place.at === 'number') { document.documentElement.style.setProperty('--' + side + '-at', place.at); } else { document.documentElement.style.removeProperty('--' + side + '-at'); }
      all.forEach(function (p) { p.style.order = ''; });
      var order = (place.order || []).map(function (id) { return all.find(function (p) { return id && p.id === id; }); }).filter(Boolean);
      if (!order.length) { return; }
      var next = 0;
      all.forEach(function (p, i) { (order.indexOf(p) >= 0 ? order[next++] : p).style.order = i + 1; });
    });
  }
  function dragIcons(e) {
    var icon = e.target.closest && e.target.closest('.pane-icon'), pane = icon && icon.closest('.side-panel > .panel-section');
    if (!pane || e.button > 0 || !e.isPrimary) { return; }
    var column = pane.parentElement, side = sideOf(column), kept = placeOfColumn(column), root = document.documentElement, panes = shownPanes(column);
    var style = getComputedStyle(column), gap = parseFloat(style.rowGap) || 0;
    var size = function (name) { return parseFloat(getComputedStyle(root).getPropertyValue(name)) || 0; };
    var chip = size('--pane-icon-size') + 2 * size('--pane-icon-inset'), icons = panes.length * (chip + gap) - gap;
    var from = parseFloat(style.paddingTop), to = column.clientHeight - parseFloat(style.paddingBottom) - icons;      // the first icon can be from here to there
    var top = parseFloat(style.scrollPaddingTop), span = column.clientHeight - top - parseFloat(style.scrollPaddingBottom) - icons;
    var start = from + (parseFloat(getComputedStyle(column, '::before').flexBasis) || parseFloat(getComputedStyle(column, '::before').height) || 0);
    var moving = false, lifted = false, grabbed = 0;
    var hold = setTimeout(function () {
      lifted = true;
      if (isOpen(pane)) { setPanelCollapsed(pane, true); fitPanes(column); }
      grabbed = Math.min(chip, Math.max(0, e.clientY - pane.getBoundingClientRect().top));
      pane.classList.add('pane-lifted');
      pane.style.transform = 'scale(1.12)';
      tellHost();
    }, 350);
    var move = function (now) {
      if (now.pointerId !== e.pointerId) { return; }
      var dy = now.clientY - e.clientY;
      if (!lifted && !moving && Math.hypot(now.clientX - e.clientX, dy) < 8) { return; }
      if (!lifted) { clearTimeout(hold); }
      moving = true;
      if (!lifted) {
        var y = Math.max(from, Math.min(to, start + dy)), at = span > 0 ? Math.max(0, Math.min(1, (y - top) / span)) : 0.5;
        if (Math.abs(at - 0.5) * span < 10) { at = 0.5; }      // the middle holds them
        remember({ at: Math.round(at * 1000) / 1000 });
        root.style.setProperty('--' + side + '-at', floating.places[kept].at);
        tellHost();
        return;
      }
      var above = column.getBoundingClientRect().top - column.scrollTop, want = now.clientY - grabbed - above;
      var others = shownPanes(column).filter(function (p) { return p !== pane; });
      var index = others.filter(function (p) { return p.offsetTop + p.offsetHeight / 2 < want + chip / 2; }).length;
      others.splice(index, 0, pane);
      if (others.some(function (p, i) { return p !== panes[i]; })) {
        panes = others;
        remember({ order: panes.map(function (p) { return p.id; }) });
        placePanes();
        glide(column);
      }
      pane.style.transform = 'translateY(' + (want - pane.offsetTop) + 'px) scale(1.12)';
      tellHost();
    };
    var remember = function (part) {
      floating.places = Object.assign({}, floating.places);
      floating.places[kept] = Object.assign({}, floating.places[kept], part);
    };
    var end = function (now) {
      if (now.pointerId !== e.pointerId) { return; }
      clearTimeout(hold);
      ['pointermove', 'pointerup', 'pointercancel'].forEach(function (n, i) { document.removeEventListener(n, i ? end : move); });
      pane.classList.remove('pane-lifted');
      pane.style.transform = '';
      stand(column);
      if (!moving && !lifted) { return; }
      // (the click that follows is not a tap on the icon)
      var stop = function (c) { c.stopPropagation(); c.preventDefault(); };
      document.addEventListener('click', stop, { capture: true, once: true });
      setTimeout(function () { document.removeEventListener('click', stop, true); }, 300);
      if (moving && floating.onMove) { floating.onMove(floating.places); }
    };
    document.addEventListener('pointermove', move);
    document.addEventListener('pointerup', end);
    document.addEventListener('pointercancel', end);
  }
  // Open panes of the two columns never lie on each other: the one opened last stays.
  function settlePanes(opened) {
    var open = columnPanes().filter(function (p) { return !p.classList.contains('panel-collapsed'); });
    if (opened) { open = [opened].concat(open.filter(function (p) { return p !== opened; })); }
    var kept = [];
    open.forEach(function (pane) {
      var a = pane.getBoundingClientRect();
      var hit = kept.some(function (other) {
        var b = other.getBoundingClientRect();
        return other.parentElement !== pane.parentElement && a.left < b.right && b.left < a.right;
      });
      if (hit) { setPanelCollapsed(pane, true); } else { kept.push(pane); }
    });
    if (opened) { lastOpened = opened; }
    eachColumn(fitPanes);
    // (a slider that was hidden has no width to draw itself with)
    if (opened) { opened.querySelectorAll('.slider[data-slider-id]').forEach(function (s) { refreshSlider(s.dataset.sliderId); }); }
  }
  function wirePaneIcons(root) {
    (root || document).querySelectorAll('.pane-icon').forEach(function (icon) {
      centerIcon(icon);
      if (icon.dataset.paneWired) { return; }
      icon.dataset.paneWired = '1';
      var panel = icon.closest('.panel-section');
      icon.setAttribute('role', 'button');
      icon.setAttribute('tabindex', '0');
      icon.setAttribute('aria-expanded', panel && panel.classList.contains('panel-collapsed') ? 'false' : 'true');
      icon.title = (icon.getAttribute('aria-label') || icon.title || '') .split(':')[0] + ': click to collapse or expand' + (floating && icon.closest('.side-panel') ? ', drag to move the icons, hold and drag to change their order' : '');
    });
  }
  if (typeof document !== 'undefined') {
    // Whether the last pointer was a finger or a pen, which do not hover (controls.css).
    ['pointerover', 'pointerdown'].forEach(function (name) {
      document.addEventListener(name, function (e) { document.documentElement.toggleAttribute('data-touch', e.pointerType !== 'mouse'); }, true);
    });
    document.addEventListener('click', function (e) {
      var icon = e.target.closest && e.target.closest('.pane-icon');
      if (icon) { togglePaneFromIcon(icon); }
    });
    document.addEventListener('keydown', function (e) {
      if (e.key !== 'Enter' && e.key !== ' ') { return; }
      var icon = e.target.closest && e.target.closest('.pane-icon');
      if (icon) { e.preventDefault(); togglePaneFromIcon(icon); }
    });
    if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', function () { wirePaneIcons(); }); }
    else { wirePaneIcons(); }
  }

  function showConfirmDialog(message, opts) {
    var confirmText = (opts && opts.confirmText) || 'OK';
    var cancelText = (opts && opts.cancelText) || 'Cancel';
    return new Promise(function (resolve) {
      var backdrop = document.createElement('div');
      backdrop.className = 'omni-confirm-backdrop';
      var dialog = document.createElement('div');
      dialog.className = 'omni-confirm';
      var msg = document.createElement('div');
      msg.className = 'omni-confirm-message';
      msg.textContent = message;
      var actions = document.createElement('div');
      actions.className = 'omni-confirm-actions';
      var cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'omni-confirm-button';
      cancelBtn.textContent = cancelText;
      var okBtn = document.createElement('button');
      okBtn.type = 'button';
      okBtn.className = 'omni-confirm-button omni-confirm-primary';
      okBtn.textContent = confirmText;
      actions.appendChild(cancelBtn);
      actions.appendChild(okBtn);
      dialog.appendChild(msg);
      dialog.appendChild(actions);
      backdrop.appendChild(dialog);
      document.body.appendChild(backdrop);
      var cleanup = function (result) {
        backdrop.remove();
        document.removeEventListener('keydown', onKey);
        resolve(result);
      };
      var onKey = function (evt) {
        if (evt.key === 'Enter') {
          evt.preventDefault();
          cleanup(true);
        } else if (evt.key === 'Escape') {
          evt.preventDefault();
          cleanup(false);
        }
      };
      document.addEventListener('keydown', onKey);
      cancelBtn.addEventListener('click', function () { cleanup(false); });
      okBtn.addEventListener('click', function () { cleanup(true); });
      backdrop.addEventListener('click', function (evt) {
        if (evt.target === backdrop) cleanup(false);
      });
      setTimeout(function () { okBtn.focus(); }, 0);
    });
  }

  function showPromptDialog(message, opts) {
    var confirmText = (opts && opts.confirmText) || 'OK';
    var cancelText = (opts && opts.cancelText) || 'Cancel';
    var defaultValue = (opts && opts.defaultValue) || '';
    var placeholder = (opts && opts.placeholder) || '';
    return new Promise(function (resolve) {
      var backdrop = document.createElement('div');
      backdrop.className = 'omni-confirm-backdrop';
      var dialog = document.createElement('div');
      dialog.className = 'omni-confirm';
      var msg = document.createElement('div');
      msg.className = 'omni-confirm-message';
      msg.textContent = message;
      var input = document.createElement('input');
      input.type = 'text';
      input.className = 'omni-prompt-input';
      input.value = defaultValue;
      input.placeholder = placeholder;
      var actions = document.createElement('div');
      actions.className = 'omni-confirm-actions';
      var cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'omni-confirm-button';
      cancelBtn.textContent = cancelText;
      var okBtn = document.createElement('button');
      okBtn.type = 'button';
      okBtn.className = 'omni-confirm-button omni-confirm-primary';
      okBtn.textContent = confirmText;
      actions.appendChild(cancelBtn);
      actions.appendChild(okBtn);
      dialog.appendChild(msg);
      dialog.appendChild(input);
      dialog.appendChild(actions);
      backdrop.appendChild(dialog);
      document.body.appendChild(backdrop);
      var cleanup = function (result) {
        backdrop.remove();
        document.removeEventListener('keydown', onKey);
        resolve(result);
      };
      var onKey = function (evt) {
        if (evt.key === 'Enter') {
          evt.preventDefault();
          cleanup(input.value.trim() || null);
        } else if (evt.key === 'Escape') {
          evt.preventDefault();
          cleanup(null);
        }
      };
      document.addEventListener('keydown', onKey);
      cancelBtn.addEventListener('click', function () { cleanup(null); });
      okBtn.addEventListener('click', function () { cleanup(input.value.trim() || null); });
      backdrop.addEventListener('click', function (evt) {
        if (evt.target === backdrop) cleanup(null);
      });
      setTimeout(function () { input.focus(); input.select(); }, 0);
    });
  }

  function suppressDoubleTapZoom(element) {
    if (!element || typeof element.addEventListener !== 'function') {
      return;
    }
    var lastTouchTime = 0;
    var lastTouchX = 0;
    var lastTouchY = 0;
    var reset = function () {
      lastTouchTime = 0;
      lastTouchX = 0;
      lastTouchY = 0;
    };
    element.addEventListener('touchend', function (evt) {
      if (!evt || (evt.touches && evt.touches.length > 0)) {
        return;
      }
      var changed = evt.changedTouches && evt.changedTouches[0];
      if (!changed) {
        return;
      }
      if (evt.target && typeof evt.target.closest === 'function') {
        var interactive = evt.target.closest('input, textarea, select, button, label, [role="button"], [contenteditable="true"]');
        if (interactive) {
          reset();
          return;
        }
      }
      var now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      var dt = now - lastTouchTime;
      var dx = changed.clientX - lastTouchX;
      var dy = changed.clientY - lastTouchY;
      var distanceSq = (dx * dx) + (dy * dy);
      if (Number.isFinite(dt) && dt > 0 && dt < 350 && distanceSq < 400) {
        evt.preventDefault();
        evt.stopPropagation();
        reset();
        return;
      }
      lastTouchTime = now;
      lastTouchX = changed.clientX;
      lastTouchY = changed.clientY;
    }, { passive: false });
  }

  function attachNumberInputStepper(input, onAdjust) {
    if (!input || typeof onAdjust !== 'function') {
      return;
    }
    input.addEventListener('keydown', function (evt) {
      if (evt.key !== 'ArrowUp' && evt.key !== 'ArrowDown') {
        return;
      }
      evt.preventDefault();
      var base = Number(input.step || '1');
      var step = Number.isFinite(base) && base > 0 ? base : 1;
      var factor = evt.shiftKey ? 5 : 1;
      var direction = evt.key === 'ArrowUp' ? 1 : -1;
      onAdjust(step * factor * direction);
    });
  }

  // ---------------------------------------------------------------------------
  // Slider helpers
  // ---------------------------------------------------------------------------

  function valueToPercent(input) {
    var min = Number(input.min || 0);
    var max = Number(input.max || 1);
    var span = max - min;
    if (!Number.isFinite(span) || span === 0) {
      return 0;
    }
    var value = Number(input.value || min);
    return clamp((value - min) / span, 0, 1);
  }

  function percentToValue(percent, input) {
    var min = Number(input.min || 0);
    var max = Number(input.max || 1);
    var span = max - min;
    var raw = min + clamp(percent, 0, 1) * span;
    var step = Number(input.step || '1');
    if (!Number.isFinite(step) || step <= 0) {
      return clamp(raw, min, max);
    }
    var snapped = Math.round((raw - min) / step) * step + min;
    var precision = (step.toString().split('.')[1] || '').length;
    var factor = Math.pow(10, precision);
    return clamp(Math.round(snapped * factor) / factor, min, max);
  }

  function pointerPercent(evt, container, inset) {
    var rect = container.getBoundingClientRect();
    var pad = inset > 0 ? inset : 0;
    var usable = rect.width - 2 * pad;
    if (usable <= 0) {
      return 0;
    }
    var ratio = (evt.clientX - rect.left - pad) / usable;
    return clamp(ratio, 0, 1);
  }

  function updateNativeRangeFill(input) {
    if (!input || !(isIOSDevice && isSafariWebKit)) {
      return;
    }
    var percent = valueToPercent(input);
    var root = input.closest('.slider');
    if (!root) {
      return;
    }
    var trackRadius = parseFloat(getComputedStyle(root).getPropertyValue('--slider-track-radius'))
      || Math.round(root.clientHeight / 2);
    var usable = Math.max(0, root.clientWidth - trackRadius * 2);
    var fillPx = Math.round(usable * percent);
    root.style.setProperty('--slider-fill-px', fillPx + 'px');
    var knob = root.querySelector('.slider-native-knob');
    if (knob) {
      var knobSize = parseFloat(getComputedStyle(root).getPropertyValue('--slider-knob-size')) || 16;
      knob.style.left = (trackRadius + fillPx - knobSize / 2) + 'px';
    }
  }

  // Compact value labels for sliders with large ranges (max >= 10000, or
  // data-compact="true" on the number field): at most 4 characters, with k / M
  // suffixes (25, 250, 2.5k, 25k, 250k, 1M) instead of up to 7 digits.
  // A pill's value label: the compact form (above) and/or a fixed suffix after
  // the value (data-suffix on the number field, e.g. " / 64" for a slice). The
  // field itself still holds the bare value, shown while it is typed in.
  function hasThumbLabel(inp) { return isCompactInput(inp) || inp.dataset.suffix !== undefined; }
  function thumbLabelText(inp) {
    return (isCompactInput(inp) ? compactNumber(inp.value) : String(inp.value)) + (inp.dataset.suffix || '');
  }
  function isCompactInput(inp) {
    if (inp.dataset.compact === 'false') { return false; }
    return inp.dataset.compact === 'true' || Number(inp.max) >= 10000;
  }
  function compactNumber(v) {
    var x = Number(v);
    if (!Number.isFinite(x)) { return String(v); }
    var a = Math.abs(x), sign = x < 0 ? '-' : '';
    var fmt = function (n, suffix) {
      var r = n < 10 ? Math.round(n * 10) / 10 : Math.round(n);
      return sign + String(r) + suffix;
    };
    if (a >= 999500) { return fmt(a / 1e6, 'M'); }
    if (a >= 999.5) { return fmt(a / 1e3, 'k'); }
    if (a >= 100) { return sign + String(Math.round(a)); }
    if (a >= 10) { return sign + String(Math.round(a * 10) / 10).replace(/\.0$/, ''); }
    return sign + String(Math.round(a * 100) / 100);
  }

  // ---------------------------------------------------------------------------
  // Value-pill slider art: concentric pills
  // ---------------------------------------------------------------------------

  // SVG path of a pill (a stadium: flat top and bottom, semicircular ends, the
  // same shape as every other pill in the panel) whose flat edges run from xa to
  // xb, centered on cy, with end radius r. A handle (r = b), the fill around it
  // (r = b + 3) and the track (r = b + 4) share their end centers, so the gaps
  // between them are exactly constant, straight and round alike.
  function pillPath(xa, xb, cy, r) {
    var f = function (v) { return v.toFixed(2); };
    return 'M' + f(xa) + ' ' + f(cy - r) + 'L' + f(xb) + ' ' + f(cy - r) +
      'A' + f(r) + ' ' + f(r) + ' 0 0 1 ' + f(xb) + ' ' + f(cy + r) +
      'L' + f(xa) + ' ' + f(cy + r) +
      'A' + f(r) + ' ' + f(r) + ' 0 0 1 ' + f(xa) + ' ' + f(cy - r) + 'Z';
  }

  // ---------------------------------------------------------------------------
  // Slider registry
  // ---------------------------------------------------------------------------

  var sliderRegistry = new Map();
  var nativeSliders = new Map();      // id -> its range inputs, on iPhones and iPads
  // (they are drawn in pixels: again when the width changes, or when a hidden one appears)
  var nativeWidths = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(function (all) {
    all.forEach(function (e) { e.target.querySelectorAll('input[type="range"]').forEach(updateNativeRangeFill); });
  });

  function registerSlider(root) {
    var id = root.dataset.sliderId || root.dataset.slider || root.id;
    if (!id) {
      return;
    }
    var type = (root.dataset.sliderType || 'single').toLowerCase();
    var inputs = Array.from(root.querySelectorAll('input[type="range"]'));
    if (!inputs.length) {
      return;
    }
    if (type === 'dual' && inputs.length < 2) {
      console.warn('slider ' + id + ' configured as dual but only one range input found');
      return;
    }
    // Value pills: the slider's number fields become its thumbs, each a pill
    // showing its value; drag it to slide, click it to type. A dual slider holds
    // its two (class slider-thumb-input) inside its root; a single slider uses the
    // number field beside it in its .slider-row, which is then hidden.
    var pillInputs = Array.from(root.querySelectorAll('input.slider-thumb-input'));
    var sideField = null;
    if (type !== 'dual' && !pillInputs.length && !root.classList.contains('slider--gradient-track')) {
      var row = root.parentElement;
      var nf = row && row.classList.contains('slider-row') ? row.querySelector(':scope > .number-field') : null;
      var ni = nf ? nf.querySelector('input[type="number"]') : null;
      if (ni) { sideField = nf; pillInputs = [ni]; }
    }
    if (isIOSDevice && isSafariWebKit) {
      root.classList.add('slider-native');
      if (!root.querySelector('.slider-native-track')) {
        var track = document.createElement('div');
        track.className = 'slider-native-track';
        var fill = document.createElement('div');
        fill.className = 'slider-native-fill';
        track.appendChild(fill);
        var knob = document.createElement('div');
        knob.className = 'slider-native-knob';
        root.appendChild(track);
        root.appendChild(knob);
      }
      inputs.forEach(function (input) {
        updateNativeRangeFill(input);
        input.addEventListener('input', function () { updateNativeRangeFill(input); });
        input.addEventListener('change', function () { updateNativeRangeFill(input); });
      });
      nativeSliders.set(id, inputs);
      if (nativeWidths) { nativeWidths.observe(root); }
      // The value of a native slider stays in the number field beside it. The two of a
      // dual slider, which has no such fields, go below.
      if (pillInputs.length && !sideField) {
        var below = document.createElement('div');
        below.className = 'clip-values';
        pillInputs.forEach(function (p) {
          var field = document.createElement('div');
          field.className = 'number-field';
          field.appendChild(p);
          below.appendChild(field);
        });
        root.insertAdjacentElement('afterend', below);
      }
      return;
    }

    root.innerHTML = '';
    var track = document.createElement('div');
    track.className = 'slider-track';
    root.appendChild(track);
    var thumbs = inputs.map(function () {
      var thumb = document.createElement('div');
      thumb.className = 'slider-thumb';
      root.appendChild(thumb);
      return thumb;
    });

    var trackRadiusOf = function (e) {
      return parseFloat(getComputedStyle(e.track).getPropertyValue('--slider-track-radius'))
        || Math.round(e.track.clientHeight / 2);
    };

    var pills = pillInputs.length === thumbs.length && (type === 'dual' ? thumbs.length === 2 : thumbs.length === 1);
    var art = null;
    if (pills) {
      root.classList.add('slider--pills');
      if (sideField) { sideField.style.display = 'none'; }        // its input moves into the thumb
      thumbs.forEach(function (t, i) {
        if (hasThumbLabel(pillInputs[i])) {           // large range: show 25k, not 25000 (full value while typing); or a suffix
          var lab = document.createElement('span');
          lab.className = 'slider-thumb-label';
          lab.setAttribute('aria-hidden', 'true');
          t.classList.add('slider-thumb--compact');
          t.appendChild(lab);
        }
        pillInputs[i].classList.add('slider-thumb-input');
        t.classList.add('slider-thumb--pill');
        t.appendChild(pillInputs[i]);
      });
      // track, fill and handles drawn as one SVG, each an exact offset of the next
      var NS = 'http://www.w3.org/2000/svg';
      art = { svg: document.createElementNS(NS, 'svg') };
      art.svg.setAttribute('class', 'slider-pill-art');
      art.svg.setAttribute('aria-hidden', 'true');
      ['track', 'outline', 'fill'].concat(thumbs.map(function (_, i) { return 'h' + i; })).forEach(function (k) {
        var p = document.createElementNS(NS, 'path');
        p.setAttribute('class', 'pill-art-' + (k[0] === 'h' ? 'handle' : k));
        art.svg.appendChild(p);
        art[k] = p;
      });
      root.insertBefore(art.svg, thumbs[0]);
      pillInputs.forEach(function (inp, i) {
        inp.addEventListener('focus', function () { art['h' + i].classList.add('is-editing'); });
        inp.addEventListener('blur', function () { art['h' + i].classList.remove('is-editing'); });
      });
    }

    var entry = {
      id: id,
      type: type === 'dual' ? 'dual' : 'single',
      pills: pills,
      root: root,
      inputs: inputs,
      track: track,
      thumbs: thumbs,
      activePointer: null,
      activeThumb: null,
    };

    if (!entry.root.hasAttribute('tabindex')) {
      entry.root.tabIndex = 0;
    }

    // Pill geometry: pill width w, gap g between a pill and the track edge. The low
    // pill's left edge and the high pill's left edge minus w both travel over the
    // same usable length, so the pills meet (never overlap) when lo == hi, and the
    // fill spans both pills like one longer pill.
    // One width per slider, wide enough for its widest value (its min and max at
    // its step's decimals, or any wider value it has shown), so a pill never
    // changes width, and jumps, while it is dragged. At least --slider-pill-width.
    var measureCtx = null, pillW = 0;
    var textWidth = function (inp, text) {
      var cs = getComputedStyle(inp);
      if (!measureCtx) { measureCtx = document.createElement('canvas').getContext('2d'); }
      measureCtx.font = cs.fontWeight + ' ' + cs.fontSize + ' ' + cs.fontFamily;
      return measureCtx.measureText(text).width;
    };
    var pillWidth = function () {
      if (!pillW) {
        pillInputs.forEach(function (inp) {
          if (inp.dataset.suffix !== undefined && !isCompactInput(inp)) {   // value + suffix, at the min and max
            [inp.min, inp.max].forEach(function (v) {
              if (v !== '') { pillW = Math.max(pillW, textWidth(inp, String(v) + inp.dataset.suffix)); }
            });
            return;
          }
          if (isCompactInput(inp)) {                 // compact labels are at most 4 characters
            // the widest labels this slider can show: the 3-digit and 1-decimal
            // forms of each scale up to its max (888, 8.8k, 888k, 8.8M ...)
            var mx = Math.abs(Number(inp.max)) || 0, mn = Number(inp.min);
            [mn, mx, 8.88, 88.8, 888, 8800, 888000, 8.8e6, 888e6].filter(function (n) { return n <= Math.max(mx, Math.abs(mn)); })
              .forEach(function (n) { pillW = Math.max(pillW, textWidth(inp, compactNumber(n))); });
            return;
          }
          var st = String(inp.step || '1'), dec = st.indexOf('.') >= 0 ? st.split('.')[1].length : 0;
          [inp.min, inp.max].forEach(function (v) {
            if (v !== '' && Number.isFinite(Number(v))) { pillW = Math.max(pillW, textWidth(inp, Number(v).toFixed(dec))); }
          });
        });
      }
      if (entry.activePointer === null) {          // (frozen while dragging)
        pillInputs.forEach(function (inp) {
          pillW = Math.max(pillW, textWidth(inp, hasThumbLabel(inp) ? thumbLabelText(inp) : String(inp.value)));
        });
      }
      var minW = parseFloat(getComputedStyle(entry.root).getPropertyValue('--slider-pill-width')) || 32;
      return Math.max(minW, Math.ceil(pillW + 12));
    };
    var pillGeom = function () {
      var w0 = pillWidth();
      var ws = entry.thumbs.map(function (t) { t.style.width = w0 + 'px'; return w0; });
      var g = Math.max(0, (entry.track.clientHeight - entry.thumbs[0].offsetHeight) / 2);
      var sum = ws.reduce(function (a, b) { return a + b; }, 0);
      return { ws: ws, w: ws[0], g: g, usable: Math.max(0, entry.track.clientWidth - sum - 2 * g) };
    };

    var apply = function () {
      if (entry.pills) {
        var dual = entry.type === 'dual';
        if (dual && Number(entry.inputs[0].value) > Number(entry.inputs[1].value)) {
          var t0 = entry.inputs[0].value; entry.inputs[0].value = entry.inputs[1].value; entry.inputs[1].value = t0;
        }
        var pg = pillGeom();
        // dual: the low pill sits left of its value and the high pill right of it;
        // single: one pill, the fill runs from the track's start to it
        entry.thumbs.forEach(function (t, i) {
          var lab = t.querySelector('.slider-thumb-label');
          if (lab) { lab.textContent = thumbLabelText(pillInputs[i]); }
        });
        var lefts = entry.inputs.map(function (inp, i) {
          return pg.g + (i === 1 ? pg.ws[0] : 0) + Math.round(pg.usable * valueToPercent(inp));
        });
        entry.thumbs.forEach(function (t, i) { t.style.left = lefts[i] + 'px'; });
        var W = entry.track.clientWidth, Hh = entry.track.clientHeight;
        var hb = entry.thumbs[0].offsetHeight / 2;
        if (art && W > 0 && hb > 0) {               // (hidden sliders measure 0: drawn once shown)
          var cy = Hh / 2, gap = pg.g, last = lefts.length - 1;
          var inset = parseFloat(getComputedStyle(entry.root).getPropertyValue('--control-inset')) || 1;   // fill inside the track, as on plain sliders
          art.svg.setAttribute('viewBox', '0 0 ' + W + ' ' + Hh);
          art.svg.setAttribute('width', W); art.svg.setAttribute('height', Hh);
          art.track.setAttribute('d', pillPath(gap + hb, W - gap - hb, cy, hb + gap) +
            lefts.map(function (L, i) { return pillPath(L + hb, L + pg.ws[i] - hb, cy, hb); }).join(''));   // (holes too: a cutout shows the panel)
          art.outline.setAttribute('d', pillPath(gap + hb, W - gap - hb, cy, hb + gap - 0.5));
          art.fill.setAttribute('d', pillPath((dual ? lefts[0] : gap) + hb, lefts[last] + pg.ws[last] - hb, cy, hb + gap - inset) +
            lefts.map(function (L, i) { return pillPath(L + hb, L + pg.ws[i] - hb, cy, hb); }).join(''));   // (holes: evenodd)
          lefts.forEach(function (L, i) { art['h' + i].setAttribute('d', pillPath(L + hb, L + pg.ws[i] - hb, cy, hb)); });
        }
        return;
      }
      if (entry.type === 'dual') {
        var minInput = entry.inputs[0];
        var maxInput = entry.inputs[1];
        var minValue = Number(minInput.value);
        var maxValue = Number(maxInput.value);
        if (minValue > maxValue) {
          var temp = minValue;
          minValue = maxValue;
          maxValue = temp;
          minInput.value = String(minValue);
          maxInput.value = String(maxValue);
        }
        var minPercent = valueToPercent(minInput);
        var maxPercent = valueToPercent(maxInput);
        var dualRadius = trackRadiusOf(entry);
        var dualUsable = Math.max(0, entry.track.clientWidth - dualRadius * 2);
        var x0 = Math.round(dualUsable * minPercent);
        var x1 = Math.round(dualUsable * maxPercent);
        entry.track.style.setProperty('--slider-track-radius', dualRadius + 'px');
        entry.track.style.setProperty('--slider-fill-left', x0 + 'px');
        entry.track.style.setProperty('--slider-fill-px', (x1 - x0) + 'px');
        entry.thumbs[0].style.left = (dualRadius + x0) + 'px';
        entry.thumbs[1].style.left = (dualRadius + x1) + 'px';
      } else {
        var input = entry.inputs[0];
        var percent = valueToPercent(input);
        var trackRadius = trackRadiusOf(entry);
        var usable = Math.max(0, entry.track.clientWidth - trackRadius * 2);
        var fillPx = Math.round(usable * percent);
        entry.track.style.setProperty('--slider-fill-px', fillPx + 'px');
        entry.track.style.setProperty('--slider-track-radius', trackRadius + 'px');
        entry.thumbs[0].style.left = (trackRadius + fillPx) + 'px';
        entry.track.style.setProperty('--thumb-x', (trackRadius + fillPx) + 'px');   // (cutout knob mask)
      }
    };

    var stepInputValue = function (input, direction) {
      if (!input) {
        return;
      }
      var min = Number(input.min || 0);
      var max = Number(input.max || 1);
      var step = Number(input.step || '1');
      if (!Number.isFinite(step) || step <= 0) {
        step = 1;
      }
      var precision = (step.toString().split('.')[1] || '').length;
      var factor = Math.pow(10, precision);
      var current = Number(input.value || min);
      var next = current + direction * step;
      next = clamp(next, min, max);
      next = Math.round(next * factor) / factor;
      input.value = String(next);
      input.dispatchEvent(new Event('input', { bubbles: true }));
      apply();
    };

    var setValueFromPercent = function (index, percent) {
      var input = entry.inputs[index];
      if (!input) {
        return;
      }
      var value = percentToValue(percent, input);
      if (entry.type === 'dual') {
        if (index === 0) {
          var other = Number(entry.inputs[1].value);
          if (value > other) {
            value = other;
          }
        } else {
          var other2 = Number(entry.inputs[0].value);
          if (value < other2) {
            value = other2;
          }
        }
      }
      input.value = String(value);
      input.dispatchEvent(new Event('input', { bubbles: true }));
      apply();
    };

    var pickThumb = function (percent) {
      if (entry.type !== 'dual') {
        return 0;
      }
      var distances = entry.inputs.map(function (input) { return Math.abs(percent - valueToPercent(input)); });
      var bestIndex = 0;
      var bestDistance = distances[0];
      for (var i = 1; i < distances.length; i += 1) {
        if (distances[i] < bestDistance) {
          bestDistance = distances[i];
          bestIndex = i;
        }
      }
      return bestIndex;
    };

    // pills: the pointer's x -> the dragged pill's value, keeping the grab point
    var pillPercent = function (evt, index, grab) {
      var pg = pillGeom(), rect = entry.root.getBoundingClientRect();
      var left = evt.clientX - rect.left - grab - pg.g - (index === 1 ? pg.ws[0] : 0);
      return pg.usable > 0 ? clamp(left / pg.usable, 0, 1) : 0;
    };
    var onPillDown = function (evt) {
      var hit = entry.thumbs.findIndex(function (t) { return t.contains(evt.target); });
      var editing = hit >= 0 && document.activeElement === pillInputs[hit];
      if (editing) { return; }                     // typing in a pill: leave the caret alone
      evt.preventDefault();
      var index = hit, grab;
      if (index < 0) {                             // on the track: the nearer pill, centered on the pointer
        var cx = entry.thumbs.map(function (t) { var b = t.getBoundingClientRect(); return Math.abs(evt.clientX - (b.left + b.width / 2)); });
        index = cx.length < 2 || cx[0] <= cx[1] ? 0 : 1;
        grab = entry.thumbs[index].offsetWidth / 2;
      } else {
        grab = evt.clientX - entry.thumbs[index].getBoundingClientRect().left;
      }
      entry.activePointer = evt.pointerId;
      entry.activeThumb = index;
      entry.pillGrab = grab;
      entry.pillDownX = evt.clientX;
      entry.pillMoved = hit < 0;                   // a press on a pill is a click until it moves
      entry.root.setPointerCapture(entry.activePointer);
      entry.root.dataset.active = 'true';
      if (hit < 0) { setValueFromPercent(index, pillPercent(evt, index, grab)); }
    };
    var onPillMove = function (evt) {
      if (entry.activePointer === null || evt.pointerId !== entry.activePointer) { return; }
      if (!entry.pillMoved && Math.abs(evt.clientX - entry.pillDownX) < 3) { return; }
      entry.pillMoved = true;
      setValueFromPercent(entry.activeThumb, pillPercent(evt, entry.activeThumb, entry.pillGrab));
    };
    var onPillUp = function (evt) {
      if (entry.activePointer === null || evt.pointerId !== entry.activePointer) { return; }
      try { entry.root.releasePointerCapture(entry.activePointer); } catch (_) { /* ignore */ }
      var index = entry.activeThumb, clicked = !entry.pillMoved;
      entry.activePointer = null;
      entry.activeThumb = null;
      entry.root.dataset.active = 'false';
      if (clicked && pillInputs[index]) {          // a click on a pill: type a value
        pillInputs[index].focus({ preventScroll: true });
        pillInputs[index].select();
      }
    };

    var onPointerDown = function (evt) {
      evt.preventDefault();
      var percent = pointerPercent(evt, entry.root, trackRadiusOf(entry));
      var thumbIndex = entry.type === 'dual' ? pickThumb(percent) : 0;
      entry.activePointer = evt.pointerId;
      entry.activeThumb = thumbIndex;
      entry.root.setPointerCapture(entry.activePointer);
      entry.root.dataset.active = 'true';
      if (entry.root.focus) {
        entry.root.focus({ preventScroll: true });
      }
      var targetInput = entry.inputs[thumbIndex];
      if (targetInput) {
        targetInput.focus();
      }
      setValueFromPercent(thumbIndex, percent);
    };

    var onPointerMove = function (evt) {
      if (entry.activePointer === null || evt.pointerId !== entry.activePointer) {
        return;
      }
      var percent = pointerPercent(evt, entry.root, trackRadiusOf(entry));
      setValueFromPercent(entry.activeThumb != null ? entry.activeThumb : 0, percent);
    };

    entry.root.addEventListener('keydown', function (evt) {
      if (evt.target && evt.target.classList && evt.target.classList.contains('slider-thumb-input')) {
        if (evt.key === 'Enter' || evt.key === 'Escape') { evt.target.blur(); }
        return;                                    // a pill being typed in handles its own keys
      }
      if (evt.key === 'ArrowLeft' || evt.key === 'ArrowDown') {
        evt.preventDefault();
        var index = entry.type === 'dual' ? (entry.activeThumb != null ? entry.activeThumb : 0) : 0;
        stepInputValue(entry.inputs[index], -1);
        return;
      }
      if (evt.key === 'ArrowRight' || evt.key === 'ArrowUp') {
        evt.preventDefault();
        var index2 = entry.type === 'dual' ? (entry.activeThumb != null ? entry.activeThumb : 0) : 0;
        stepInputValue(entry.inputs[index2], 1);
        return;
      }
      if (evt.key === 'Home') {
        evt.preventDefault();
        var index3 = entry.type === 'dual' ? (entry.activeThumb != null ? entry.activeThumb : 0) : 0;
        var input = entry.inputs[index3];
        if (input) {
          input.value = String(input.min || 0);
          input.dispatchEvent(new Event('input', { bubbles: true }));
          apply();
        }
        return;
      }
      if (evt.key === 'End') {
        evt.preventDefault();
        var index4 = entry.type === 'dual' ? (entry.activeThumb != null ? entry.activeThumb : 0) : 0;
        var input2 = entry.inputs[index4];
        if (input2) {
          input2.value = String(input2.max || 1);
          input2.dispatchEvent(new Event('input', { bubbles: true }));
          apply();
        }
      }
    });

    var onPointerRelease = function (evt) {
      if (entry.activePointer === null || evt.pointerId !== entry.activePointer) {
        return;
      }
      try {
        entry.root.releasePointerCapture(entry.activePointer);
      } catch (_) {
        /* ignore */
      }
      var percent = pointerPercent(evt, entry.root, trackRadiusOf(entry));
      setValueFromPercent(entry.activeThumb != null ? entry.activeThumb : 0, percent);
      entry.activePointer = null;
      entry.activeThumb = null;
      entry.root.dataset.active = 'false';
    };

    entry.root.addEventListener('pointerdown', pills ? onPillDown : onPointerDown);
    entry.root.addEventListener('pointermove', pills ? onPillMove : onPointerMove);
    entry.root.addEventListener('pointerup', pills ? onPillUp : onPointerRelease);
    entry.root.addEventListener('pointercancel', pills ? onPillUp : onPointerRelease);

    inputs.forEach(function (input) {
      input.addEventListener('focus', function () {
        entry.root.dataset.focused = 'true';
      });
      input.addEventListener('blur', function () {
        entry.root.dataset.focused = 'false';
      });
      input.addEventListener('input', apply);
      input.addEventListener('change', apply);
    });

    entry.apply = apply;
    apply();
    sliderRegistry.set(id, entry);
    // value pills are drawn to the track's size: redraw when it changes (a label
    // width change, a panel shown, a window resize)
    if (pills && typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(function () { apply(); }).observe(entry.track);
    }
  }

  // Within each panel section, every row label gets the width of the section's
  // widest visible label, so the sliders and dropdowns after them start (and end)
  // at the same x. Re-run when rows are shown or hidden.
  // The left panel is a grid of five equal units per row (--unit on the root).
  // Unit 1 is the label column: titles sit left-justified in it and row icons are
  // centered in it. Sliders, dropdowns and the four-way header toggles fill units
  // 2 to 5; the two-way toggles (2D / 3D) are units 1 and 2, so their first icon
  // is centered with the row icons and they split exactly where the sliders
  // start. A unit is --grid-unit (layout.css), widened if a pane title or a row
  // label needs more (its width plus UNIT_GAP), and the panel sizes itself
  // (--left-panel-width) to five units plus its padding.
  var UNIT_GAP = 10;
  function textWidth(el) {
    var range = document.createRange();
    range.selectNodeContents(el);
    var w = range.getBoundingClientRect().width;
    // browsers add the letter spacing after the last letter too: not ink
    var ls = parseFloat(getComputedStyle(el).letterSpacing) || 0;
    return w - (el.textContent.trim() ? ls : 0);
  }
  function panelLabelHeads(sec) {
    // rows that hold a slider, a dropdown, a group of icon toggles or a stepper,
    // and icon rows with a switch; text rows with a switch keep their own width
    return Array.from(sec.querySelectorAll(
      '.slider-inline > .control-heading--lower, .label-style-row > .control-heading--lower'))
      .filter(function (h) {
        var row = h.parentElement;
        return !!row.querySelector('.slider, .dropdown, .icon-toggle-group, .label-stepper')
          || (h.classList.contains('control-heading--icon') && !!row.querySelector('.toggle'));
      });
  }
  function normalizeLabelWidths() {
    // sections outside the left panel (plugin panels with long text labels) keep
    // one label width per section: their widest label
    document.querySelectorAll('.panel-section').forEach(function (sec) {
      if (sec.closest('#leftPanel')) { return; }
      var heads = panelLabelHeads(sec);
      // a pane labeled by icons (a plugin pane with a corner icon) uses the left
      // panel's grid: each icon spans unit 1, centered, like the host rows; the
      // label pane keeps that grid in any column (label-pane.js)
      if (sec.querySelector(':scope > .pane-icon') || sec.classList.contains('label-panel')) {
        heads.forEach(function (h) {
          var g = parseFloat(getComputedStyle(h.parentElement).columnGap) || 0;
          h.style.minWidth = 'var(--unit, 35px)';
          h.style.marginRight = (-g) + 'px';
        });
        return;
      }
      heads.forEach(function (h) { h.style.minWidth = '0px'; });
      var w = 0;
      heads.forEach(function (h) { if (h.offsetParent !== null) { w = Math.max(w, Math.ceil(h.getBoundingClientRect().width)); } });
      heads.forEach(function (h) { h.style.minWidth = w > 0 ? w + 'px' : ''; });
    });
    var left = document.getElementById('leftPanel');
    if (!left) { return; }
    var all = [];
    left.querySelectorAll('.panel-section').forEach(function (sec) {
      panelLabelHeads(sec).forEach(function (h) { all.push(h); });
    });
    // measure each label at its own content width (0 overrides the stylesheet's
    // --control-label-width floor, which would otherwise win every time)
    all.forEach(function (h) { h.style.minWidth = '0px'; h.style.marginRight = ''; });
    var widest = 0;
    all.forEach(function (h) {
      if (h.offsetParent !== null) { widest = Math.max(widest, h.getBoundingClientRect().width); }
    });
    // the column titles (the UNDO / REDO / SAVE header is a sentence, not one)
    var titles = Array.from(left.querySelectorAll('.panel-header > .control-heading')).filter(function (t) {
      return t.offsetParent !== null && t.parentElement.querySelector(':scope > .kernel-toggle, :scope > .spin-controls') !== null;
    });
    // (a pane icon fills the pane's corner on purpose and does not size the unit)
    var inks = titles.map(function (t) { return t.classList.contains('pane-icon') ? 0 : textWidth(t); });
    var widestTitle = Math.max.apply(null, [0].concat(inks));
    widest = Math.max(widest, widestTitle);
    // (floating panes are all folded at first, and nothing has a size: a unit is what the icons need)
    if (!(widest > 0) && !floating) { all.forEach(function (h) { h.style.minWidth = ''; }); return; }
    var root = document.documentElement;
    var base = parseFloat(getComputedStyle(root).getPropertyValue('--grid-unit')) || 35;
    var unit = Math.round(Math.max(base, widestTitle + UNIT_GAP, widest) * 100) / 100;
    root.style.setProperty('--unit', unit + 'px');
    // the panel: five units per row plus its padding (the padding measured: the
    // panel's width minus a full-width row's)
    var refRow = left.querySelector('.panel-header');
    if (refRow && refRow.offsetParent !== null && !floating) {      // (floating panes have a width of their own)
      // (less the column's extra reach for the glass shadow, layout.css: it is
      // not part of the panel, and counting it would widen the panel every run)
      var bleed = parseFloat(getComputedStyle(left).getPropertyValue('--glass-bleed')) || 0;
      var paneW = left.getBoundingClientRect().width - bleed;
      var target = Math.round((5 * unit + (paneW - refRow.getBoundingClientRect().width)) * 100) / 100;
      if (Math.abs(target - paneW) > 0.25) {
        root.style.setProperty('--left-panel-width', target + 'px');
        // (the viewer lays its canvas out against the panel's width)
        requestAnimationFrame(function () { window.dispatchEvent(new Event('resize')); });
      }
    }
    // row labels span unit 1 (their row gap given back by a negative margin), so
    // a centered icon sits on the unit's center, as the toggles' first icon does
    all.forEach(function (h) {
      var g = parseFloat(getComputedStyle(h.parentElement).columnGap) || 0;
      h.style.minWidth = unit + 'px';
      h.style.marginRight = (-g) + 'px';
    });
  }
  var normalizePending = false;
  function scheduleNormalizeLabelWidths() {
    if (normalizePending) { return; }
    normalizePending = true;
    requestAnimationFrame(function () { normalizePending = false; normalizeLabelWidths(); });
  }
  if (typeof MutationObserver !== 'undefined' && typeof document !== 'undefined') {
    var startNormalize = function () {
      scheduleNormalizeLabelWidths();
      new MutationObserver(scheduleNormalizeLabelWidths).observe(document.body,
        { subtree: true, childList: true, attributes: true, attributeFilter: ['hidden'] });
    };
    if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', startNormalize); }
    else { startNormalize(); }
    // the titles' widths change once the web font arrives
    if (document.fonts && document.fonts.ready) { document.fonts.ready.then(scheduleNormalizeLabelWidths); }
  }

  // A small right-click menu of switches, styled like the histogram's: items are
  // { label, tip, checked, onChange(checked) }. Returns the menu element.
  var panelMenuEl = null;
  function closePanelMenu() { if (panelMenuEl) { panelMenuEl.remove(); panelMenuEl = null; } }
  function openPanelMenu(evt, items) {
    evt.preventDefault();
    evt.stopPropagation();                         // (the panel's own context menu would open on top)
    closePanelMenu();
    var m = document.createElement('div');
    m.className = 'histogram-menu';
    items.forEach(function (it) {
      var r = document.createElement('label');
      r.className = 'histogram-menu-row';
      if (it.tip) { r.dataset.tooltip = it.tip; }
      r.innerHTML = '<span></span><span class="toggle toggle-left"><input type="checkbox" /><span class="toggle-switch"></span></span>';
      r.firstChild.textContent = it.label;
      var cb = r.querySelector('input');
      cb.checked = !!it.checked;
      cb.addEventListener('change', function () { it.onChange(cb.checked); });
      m.appendChild(r);
    });
    document.body.appendChild(m);
    var w = m.offsetWidth, h = m.offsetHeight;
    m.style.left = Math.min(evt.clientX, window.innerWidth - w - 8) + 'px';
    m.style.top = Math.min(evt.clientY, window.innerHeight - h - 8) + 'px';
    panelMenuEl = m;
    setTimeout(function () {
      var off = function (e) {
        if (panelMenuEl && !panelMenuEl.contains(e.target)) { closePanelMenu(); document.removeEventListener('pointerdown', off, true); }
      };
      document.addEventListener('pointerdown', off, true);
    }, 0);
    return m;
  }
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') { closePanelMenu(); } });

  // a registered slider's range inputs (registerSlider takes them out of the DOM)
  function getSliderInputs(id) {
    var entry = sliderRegistry.get(id);
    return entry ? entry.inputs.slice() : null;
  }

  function refreshSlider(id) {
    (nativeSliders.get(id) || []).forEach(updateNativeRangeFill);
    var entry = sliderRegistry.get(id);
    if (entry && typeof entry.apply === 'function') {
      entry.apply();
    }
  }

  // ---------------------------------------------------------------------------
  // Dropdown registry
  // ---------------------------------------------------------------------------

  var dropdownRegistry = new Map();
  var dropdownOpenId = null;

  function closeDropdown(entry) {
    if (!entry) {
      return;
    }
    entry.root.dataset.open = 'false';
    entry.button.setAttribute('aria-expanded', 'false');
    if (entry.menu) {
      entry.menu.setAttribute('aria-hidden', 'true');
      entry.menu.scrollTop = 0;
    }
    dropdownOpenId = null;
  }

  if (typeof document !== 'undefined') {
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && dropdownOpenId) { closeDropdown(dropdownRegistry.get(dropdownOpenId)); }
    });
  }

  function openDropdown(entry) {
    if (!entry) {
      return;
    }
    if (dropdownOpenId && dropdownOpenId !== entry.id) {
      closeDropdown(dropdownRegistry.get(dropdownOpenId));
    }
    entry.root.dataset.open = 'true';
    positionDropdown(entry);
    entry.button.setAttribute('aria-expanded', 'true');
    if (entry.menuWrapper) {
      entry.menuWrapper.focus({ preventScroll: true });
    }
    if (entry.menu) {
      entry.menu.setAttribute('aria-hidden', 'false');
    }
    dropdownOpenId = entry.id;
  }

  function toggleDropdown(entry) {
    if (!entry) {
      return;
    }
    var isOpen = entry.root.dataset.open === 'true';
    if (isOpen) {
      closeDropdown(entry);
    } else {
      openDropdown(entry);
    }
  }

  function positionDropdown(entry) {
    if (!entry || !entry.menu) {
      return;
    }
    entry.menu.style.minWidth = '100%';
  }

  // Rounded equilateral triangle, apex pointing right (rotate via CSS to
  // re-aim). Shared by collapsible headings and dropdown toggles so the
  // glyph stays consistent across the UI. `currentColor` honors the host's
  // text color, so accent overrides keep working.
  // Open / closed indicator: a faint knob-sized circle with three round-ended
  // bars inside it, like a menu icon. Open, the outer bars slide to the middle
  // and stretch into one line. Open state: data-open="true" on it, or on an
  // enclosing open .dropdown.
  function makeMoon(opts) {
    var m = document.createElement('span');
    m.className = 'moon-indicator' + (opts && opts.className ? ' ' + opts.className : '');
    m.setAttribute('aria-hidden', 'true');
    var R = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--slider-knob-radius')) || 8;
    // whole-pixel thickness, so all three bars render equally thick; the outer
    // bars sit 2t from the middle one (a gap between bars equal to their
    // thickness), whole pixels too
    var t = Math.max(1, Math.round(0.25 * R)), r = t / 2, ob = 2 * t;
    // Optical inset: thin bars ending on the knob's own circle read closer to
    // the pill's end than a solid knob at the same distance, so they end on a
    // smaller circle Rb (same center), the largest whose bars lie inside the
    // knob's circle. The bars' left ends line up at Rb's left, so the outer
    // bars' round left ends are what reach the knob's circle:
    // (Rb - r)^2 + ob^2 = (R - r)^2.
    var Rb = r + Math.sqrt(Math.max(0, (R - r) * (R - r) - ob * ob));
    var d = R - Rb;
    // a bar `off` from the center: its right end tangent to circle Rb, its left
    // end lined up with the others at Rb's left
    var cap = function (off) {
      var a = Math.sqrt(Math.max(0, (Rb - r) * (Rb - r) - off * off));
      return { left: d, width: Rb + a + r, top: R + off - r };
    };
    var ring = document.createElement('span');
    ring.className = 'moon-ring';
    m.appendChild(ring);
    // open: one line, a little thicker than a bar so its round ends read as round
    // (a 2 px line's 1 px end radius looks square)
    var tOpen = t + 1, mid = cap(0);
    [-ob, 0, ob].forEach(function (off) {
      var c = cap(off), b = document.createElement('span');
      b.className = 'moon-bar';
      var px = function (v) { return v.toFixed(3) + 'px'; };
      b.style.cssText = '--t:' + px(c.top) + ';--l:' + px(c.left) + ';--w:' + px(c.width) + ';--h:' + px(t) +
        ';--to:' + px(R - tOpen / 2) + ';--lo:' + px(mid.left) + ';--wo:' + px(mid.width) + ';--ho:' + px(tOpen) + ';';
      m.appendChild(b);
    });
    return m;
  }

  function makeChevron(opts) {
    var ns = 'http://www.w3.org/2000/svg';
    var svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '-1.15 -1.15 2.3 2.3');
    svg.setAttribute('width', '0.85em');
    svg.setAttribute('height', '0.85em');
    svg.setAttribute('aria-hidden', 'true');
    if (opts && opts.className) svg.classList.add(opts.className);
    svg.style.transition = 'transform 0.18s ease, color 0.12s ease';
    svg.style.transformOrigin = '50% 50%';
    svg.style.opacity = '0.85';
    svg.style.flex = '0 0 auto';
    svg.style.verticalAlign = 'middle';
    svg.style.overflow = 'visible';
    var tri = document.createElementNS(ns, 'path');
    tri.setAttribute('d', 'M 1 0 L -0.5 -0.866 L -0.5 0.866 Z');
    tri.setAttribute('fill', 'currentColor');
    tri.setAttribute('stroke', 'currentColor');
    tri.setAttribute('stroke-width', '0.28');
    tri.setAttribute('stroke-linejoin', 'round');
    tri.setAttribute('stroke-linecap', 'round');
    svg.appendChild(tri);
    return svg;
  }

  function registerDropdown(root) {
    var select = root.querySelector('select');
    if (!select) {
      return;
    }
    var id = root.dataset.dropdownId || select.id || ('dropdown-' + dropdownRegistry.size);
    root.dataset.dropdownId = id;
    root.dataset.open = root.dataset.open || 'false';

    var originalOptions = Array.from(select.options).map(function (opt) {
      return {
        value: opt.value,
        label: opt.textContent || opt.value,
        title: opt.title || opt.dataset.tooltip || '',   // (the tooltip system may already have adopted the title)
        disabled: opt.disabled,
      };
    });

    select.classList.add('dropdown-input');
    root.innerHTML = '';
    root.appendChild(select);

    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'dropdown-toggle';
    button.setAttribute('aria-haspopup', 'listbox');
    button.setAttribute('aria-expanded', 'false');
    var labelSpan = document.createElement('span');
    labelSpan.className = 'dropdown-label';
    button.appendChild(labelSpan);
    // the open / closed indicator, where a slider knob would sit
    var moon = makeMoon({ className: 'dropdown-toggle-moon' });
    button.appendChild(moon);
    var menu = document.createElement('div');
    menu.className = 'dropdown-menu';
    menu.setAttribute('role', 'listbox');
    menu.setAttribute('aria-hidden', 'true');
    menu.id = id + '-menu';
    button.setAttribute('aria-controls', menu.id);
    root.appendChild(button);
    var menuWrapper = document.createElement('div');
    menuWrapper.className = 'dropdown-menu-wrap';
    menuWrapper.appendChild(menu);
    menuWrapper.tabIndex = -1;
    root.appendChild(menuWrapper);

    var entry = {
      id: id,
      root: root,
      select: select,
      button: button,
      menu: menu,
      menuWrapper: menuWrapper,
      options: originalOptions,
      loop: root.dataset.loop === 'true' ? { size: 5, mode: 'loop' } : null,
      countLabel: root.dataset.countLabel || 'items',
      confirm: root.dataset.apply === 'confirm',
      tooltipDisabled: root.dataset.tooltipDisabled === 'true',
    };

    var applySelection = function () {
      var selectedOption = select.options[select.selectedIndex];
      var displayLabel = selectedOption ? selectedOption.textContent : 'Select';
      labelSpan.textContent = displayLabel;
      if (selectedOption) {
        var fullLabel = selectedOption.dataset.fullPath || selectedOption.dataset.fullLabel || selectedOption.title || selectedOption.dataset.tooltip || selectedOption.textContent;
        if (fullLabel) {
          if (entry.tooltipDisabled) {
            button.removeAttribute('title');
            button.removeAttribute('data-tooltip');
          } else if (entry.id === 'imageNavigator' || root.dataset.optionTooltips === 'true') {
            button.dataset.tooltip = fullLabel;
            button.removeAttribute('title');
          } else {
            button.removeAttribute('title');
            button.removeAttribute('data-tooltip');
          }
        }
      }
      menu.querySelectorAll('.dropdown-option').forEach(function (child) {
        var isSelected = child.dataset.value === select.value;
        child.dataset.selected = isSelected ? 'true' : 'false';
        var color = isSelected ? 'var(--accent-ink, #161616)' : 'var(--panel-text-color)';
        child.style.setProperty('color', color, 'important');
      });
    };

    var buildOption = function (opt) {
      var item = document.createElement('div');
      item.className = 'dropdown-option';
      item.dataset.value = opt.value;
      item.setAttribute('role', 'option');
      if (opt.title && !entry.tooltipDisabled && (entry.id === 'imageNavigator' || root.dataset.optionTooltips === 'true')) {
        item.dataset.tooltip = opt.title;
      }
      if (opt.disabled) {
        item.setAttribute('aria-disabled', 'true');
        item.style.opacity = '0.45';
        item.style.pointerEvents = 'none';
      }
      if (opt.deletable && typeof opt.onDelete === 'function') {
        var label = document.createElement('span');
        label.className = 'dropdown-option-label';
        label.textContent = opt.label;
        item.appendChild(label);
        var delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'dropdown-option-delete';
        delBtn.textContent = '\u00d7';
        delBtn.title = 'Remove model';
        delBtn.addEventListener('pointerdown', function (evt) {
          evt.preventDefault();
          evt.stopPropagation();
          opt.onDelete(opt.value, opt.label);
        });
        item.appendChild(delBtn);
      } else {
        item.textContent = opt.label;
      }
      item.addEventListener('pointerdown', function (evt) {
        evt.preventDefault();
        if (opt.disabled) {
          return;
        }
        select.value = opt.value;
        select.dispatchEvent(new Event('change', { bubbles: true }));
        applySelection();
        closeDropdown(entry);
      });
      return item;
    };

    // Sticky-bottom action items: any option whose value starts with `__`
    // (sentinel) is rendered as an `.dropdown-add` row at the bottom of the
    // menu, regardless of loop windowing. Used for "+ Add model…",
    // "Open image file…", "Open image folder…", etc.
    var isAction = function (opt) { return typeof opt.value === 'string' && opt.value.indexOf('__') === 0; };

    var buildMenu = function () {
      menu.innerHTML = '';
      var opts = entry.options || [];
      var loopEnabled = Boolean(entry.loop && entry.loop.mode === 'loop');
      if (loopEnabled && opts.length) {
        var loopOptions = opts.filter(function (opt) { return !isAction(opt); });
        var actionOptions = opts.filter(isAction);
        var size = entry.loop.size || 5;
        var total = loopOptions.length;
        // Don't render the same item more than once when total < window size.
        var visibleCount = Math.min(size, total);
        var half = Math.floor(visibleCount / 2);
        var currentIndex = Math.max(0, loopOptions.findIndex(function (opt) { return opt.value === select.value; }));
        for (var i = -half; i <= half; i += 1) {
          if ((i + half) >= visibleCount) break;
          var idx = total > 0 ? (currentIndex + i + total) % total : 0;
          var opt = loopOptions[idx];
          if (!opt) continue;
          menu.appendChild(buildOption(opt));
        }
        actionOptions.forEach(function (action) {
          var actionRow = buildOption(action);
          actionRow.classList.add('dropdown-add');
          menu.appendChild(actionRow);
        });
        var footer = document.createElement('div');
        footer.className = 'dropdown-footer';
        var count = document.createElement('span');
        count.className = 'dropdown-count';
        count.textContent = total ? (total + ' ' + entry.countLabel) : ('0 ' + entry.countLabel);
        var toggleBtn = document.createElement('button');
        toggleBtn.type = 'button';
        toggleBtn.className = 'dropdown-expand';
        toggleBtn.textContent = 'Show all';
        toggleBtn.addEventListener('click', function (evt) {
          evt.preventDefault();
          entry.loop.mode = 'full';
          buildMenu();
        });
        footer.appendChild(count);
        footer.appendChild(toggleBtn);
        menu.appendChild(footer);
      } else {
        var fullLoopOptions = opts.filter(function (opt) { return !isAction(opt); });
        var fullActionOptions = opts.filter(isAction);
        fullLoopOptions.forEach(function (opt) {
          menu.appendChild(buildOption(opt));
        });
        fullActionOptions.forEach(function (action) {
          var actionRow = buildOption(action);
          actionRow.classList.add('dropdown-add');
          menu.appendChild(actionRow);
        });
        if (entry.loop) {
          var footer2 = document.createElement('div');
          footer2.className = 'dropdown-footer';
          var count2 = document.createElement('span');
          count2.className = 'dropdown-count';
          count2.textContent = fullLoopOptions.length + ' ' + entry.countLabel;
          var toggleBtn2 = document.createElement('button');
          toggleBtn2.type = 'button';
          toggleBtn2.className = 'dropdown-expand';
          toggleBtn2.textContent = 'Show less';
          toggleBtn2.addEventListener('click', function (evt) {
            evt.preventDefault();
            entry.loop.mode = 'loop';
            buildMenu();
          });
          footer2.appendChild(count2);
          footer2.appendChild(toggleBtn2);
          menu.appendChild(footer2);
        }
      }
      applySelection();
    };

    var shiftSelection = function (delta) {
      if (!entry.loop || entry.loop.mode !== 'loop') return;
      var loopOptions = entry.options.filter(function (opt) { return !isAction(opt); });
      if (!loopOptions.length) return;
      var currentIndex = Math.max(0, loopOptions.findIndex(function (opt) { return opt.value === select.value; }));
      var nextIndex = (currentIndex + delta + loopOptions.length) % loopOptions.length;
      var nextValue = loopOptions[nextIndex].value;
      select.value = nextValue;
      if (!entry.confirm) {
        select.dispatchEvent(new Event('change', { bubbles: true }));
      }
      buildMenu();
    };

    button.addEventListener('click', function () {
      toggleDropdown(entry);
    });

    select.addEventListener('change', function () {
      if (entry.loop) {
        buildMenu();
      } else {
        applySelection();
      }
    });

    if (entry.loop) {
      var wheelVelocity = 0;
      var wheelAccumulator = 0;
      var wheelAnimating = false;
      var wheelLastTime = 0;

      var getStepPx = function () {
        var styles = getComputedStyle(menuWrapper);
        var raw = styles.getPropertyValue('--slider-track-height')
          || getComputedStyle(document.documentElement).getPropertyValue('--slider-track-height');
        var parsed = parseFloat(raw);
        return Number.isFinite(parsed) && parsed > 0 ? parsed : 32;
      };

      var animateWheel = function (ts) {
        if (!entry.loop || entry.loop.mode !== 'loop') {
          wheelAnimating = false;
          wheelVelocity = 0;
          wheelAccumulator = 0;
          return;
        }
        if (!wheelLastTime) {
          wheelLastTime = ts;
        }
        var dt = Math.min(48, ts - wheelLastTime);
        wheelLastTime = ts;
        var friction = Math.pow(0.9, dt / 16);
        wheelVelocity *= friction;
        wheelAccumulator += wheelVelocity * (dt / 16);

        var stepPx = getStepPx();
        while (Math.abs(wheelAccumulator) >= stepPx) {
          var direction = wheelAccumulator > 0 ? 1 : -1;
          shiftSelection(direction);
          wheelAccumulator -= direction * stepPx;
        }

        if (Math.abs(wheelVelocity) < 0.05) {
          wheelAnimating = false;
          wheelVelocity = 0;
          wheelAccumulator = 0;
          wheelLastTime = 0;
          return;
        }
        requestAnimationFrame(animateWheel);
      };

      menuWrapper.addEventListener('wheel', function (evt) {
        if (!entry.loop || entry.loop.mode !== 'loop') {
          return;
        }
        evt.preventDefault();
        wheelVelocity += evt.deltaY * 0.6;
        if (!wheelAnimating) {
          wheelAnimating = true;
          wheelLastTime = 0;
          requestAnimationFrame(animateWheel);
        }
      }, { passive: false });
    }

    menuWrapper.addEventListener('keydown', function (evt) {
      if (evt.key === 'ArrowDown' || evt.key === 'ArrowUp') {
        evt.preventDefault();
        var delta = evt.key === 'ArrowDown' ? 1 : -1;
        if (entry.loop && entry.loop.mode === 'loop') {
          shiftSelection(delta);
          return;
        }
        var opts = entry.options.filter(function (opt) { return !opt.disabled; });
        if (!opts.length) return;
        var currentIndex = Math.max(0, opts.findIndex(function (opt) { return opt.value === select.value; }));
        var nextIndex = Math.min(opts.length - 1, Math.max(0, currentIndex + delta));
        var nextValue = opts[nextIndex].value;
        select.value = nextValue;
        if (!entry.confirm) {
          select.dispatchEvent(new Event('change', { bubbles: true }));
        }
        applySelection();
        return;
      }
      if (evt.key === 'Enter') {
        evt.preventDefault();
        if (entry.confirm) {
          select.dispatchEvent(new Event('change', { bubbles: true }));
        }
        closeDropdown(entry);
        return;
      }
    });

    buildMenu();
    entry.applySelection = applySelection;
    entry.buildMenu = buildMenu;
    positionDropdown(entry);
    dropdownRegistry.set(id, entry);
  }

  function refreshDropdown(id) {
    var entry = dropdownRegistry.get(id);
    if (!entry) return;
    if (entry.loop && typeof entry.buildMenu === 'function') {
      entry.buildMenu();
      return;
    }
    if (typeof entry.applySelection === 'function') {
      entry.applySelection();
    }
  }

  function getDropdown(id) {
    return dropdownRegistry.get(id);
  }

  function getOpenDropdownId() {
    return dropdownOpenId;
  }

  function closeOpenDropdown() {
    if (!dropdownOpenId) {
      return false;
    }
    var entry = dropdownRegistry.get(dropdownOpenId);
    if (entry) {
      closeDropdown(entry);
    } else {
      dropdownOpenId = null;
    }
    return true;
  }

  function repositionOpenDropdown() {
    if (!dropdownOpenId) {
      return;
    }
    var entry = dropdownRegistry.get(dropdownOpenId);
    if (entry) {
      positionDropdown(entry);
    } else {
      dropdownOpenId = null;
    }
  }

  // Document-level click-outside handler for dropdowns
  document.addEventListener('pointerdown', function (evt) {
    if (!dropdownOpenId) {
      return;
    }
    var entry = dropdownRegistry.get(dropdownOpenId);
    if (!entry) {
      dropdownOpenId = null;
      return;
    }
    if (!entry.root.contains(evt.target)) {
      closeDropdown(entry);
    }
  });

  // ---------------------------------------------------------------------------
  // Tooltip system
  // ---------------------------------------------------------------------------

  var tooltipState = null;
  // Optional resolver consulted before the dataset.tooltip lookup. The tooltip
  // editor registers one to surface user overrides at hover-time without
  // mutating any element's data-tooltip (keeping the canonical string intact
  // even when other code paths set/refresh it).
  var tooltipResolver = null;
  function setTooltipResolver(fn) {
    tooltipResolver = (typeof fn === 'function') ? fn : null;
  }

  function initTooltips() {
    if (tooltipState) {
      return;
    }
    var tooltip = document.createElement('div');
    tooltip.className = 'omni-tooltip';
    tooltip.setAttribute('role', 'tooltip');
    var tooltipInner = document.createElement('span');
    tooltipInner.className = 'omni-tooltip-inner';
    tooltip.appendChild(tooltipInner);
    document.body.appendChild(tooltip);
    tooltipState = {
      tooltip: tooltip,
      tooltipInner: tooltipInner,
      timer: null,
      target: null,
      lastPoint: null,
    };

    var adoptTitle = function (el) {
      var title = el.getAttribute('title');
      if (title) {
        el.dataset.tooltip = title;
        el.removeAttribute('title');
      }
    };
    document.querySelectorAll('[title]').forEach(adoptTitle);
    // Code that sets a title later (a label that changes with state, a node added
    // after load) would otherwise get the browser's native tooltip on top of
    // ours: adopt those titles as they appear. An element that is removed under the
    // pointer sends no pointerout: its tooltip goes away here.
    if (typeof MutationObserver === 'function') {
      new MutationObserver(function (records) {
        if (tooltipState.target && !tooltipState.target.isConnected) hideTooltip();
        records.forEach(function (r) {
          if (r.type === 'attributes') {
            if (r.target.nodeType === 1 && r.target.hasAttribute('title')) adoptTitle(r.target);
            return;
          }
          r.addedNodes.forEach(function (node) {
            if (node.nodeType !== 1) return;
            if (node.hasAttribute('title')) adoptTitle(node);
            node.querySelectorAll('[title]').forEach(adoptTitle);
          });
        });
      }).observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ['title'] });
    }

    var getTooltipText = function (el) {
      if (!el) return '';
      // Tooltip editor (when active) returns an override string; treat
      // anything else (null/undefined/empty) as no override.
      var override = tooltipResolver ? tooltipResolver(el) : null;
      if (typeof override === 'string' && override.length) return override;
      var existing = el.dataset.tooltip;
      if (existing) return existing;
      var title = el.getAttribute('title');
      if (title) {
        el.dataset.tooltip = title;
        el.removeAttribute('title');
        return title;
      }
      return '';
    };

    var positionTooltip = function (x, y, target) {
      var tip = tooltipState.tooltip;
      if (!tip) return;
      var padding = 12;
      var offset = 14;
      var left = x + offset;
      var top = y + offset;
      var rect = tip.getBoundingClientRect();
      var vw = window.innerWidth;
      var vh = window.innerHeight;
      if (left + rect.width + padding > vw) {
        left = Math.max(padding, x - rect.width - offset);
      }
      if (top + rect.height + padding > vh) {
        top = Math.max(padding, y - rect.height - offset);
      }
      if (Number.isFinite(left) && Number.isFinite(top)) {
        tip.style.left = left + 'px';
        tip.style.top = top + 'px';
      } else if (target) {
        var trect = target.getBoundingClientRect();
        tip.style.left = Math.min(vw - rect.width - padding, Math.max(padding, trect.left)) + 'px';
        tip.style.top = Math.min(vh - rect.height - padding, Math.max(padding, trect.bottom + offset)) + 'px';
      }
    };

    var showTooltip = function (el, point) {
      var text = getTooltipText(el);
      if (!text) return;
      var tip = tooltipState.tooltip;
      tooltipState.tooltipInner.textContent = text;
      tip.classList.add('visible');
      var coords = point || { x: 0, y: 0 };
      positionTooltip(coords.x, coords.y, el);
    };

    var hideTooltip = function () {
      if (!tooltipState) return;
      var tip = tooltipState.tooltip;
      if (tooltipState.timer) {
        clearTimeout(tooltipState.timer);
        tooltipState.timer = null;
      }
      tooltipState.target = null;
      tip.classList.remove('visible');
    };

    var scheduleTooltip = function (target, point) {
      if (!target) return;
      if (tooltipState.timer) {
        clearTimeout(tooltipState.timer);
        tooltipState.timer = null;
      }
      tooltipState.target = target;
      tooltipState.lastPoint = point;
      tooltipState.timer = setTimeout(function () {
        if (tooltipState && tooltipState.target === target) {
          showTooltip(target, tooltipState.lastPoint);
        }
      }, 200);
    };

    var refreshDynamicTooltip = function (target, point) {
      if (!target || target.dataset.tooltipDynamic !== 'true') {
        return false;
      }
      if (target.closest('[data-tooltip-disabled="true"]')) {
        return false;
      }
      var text = getTooltipText(target);
      if (!text) {
        if (tooltipState.target === target) {
          hideTooltip();
        }
        return true;
      }
      if (tooltipState.tooltip.classList.contains('visible') && tooltipState.target === target) {
        tooltipState.tooltipInner.textContent = text;
        positionTooltip(point.x, point.y, target);
        return true;
      }
      scheduleTooltip(target, point);
      return true;
    };

    document.addEventListener('pointerover', function (evt) {
      if (evt.pointerType === 'touch') return;   // a tap is no hover: the tooltip would stay, over what the tap opened
      var target = evt.target.closest('[data-tooltip], [title], [data-tooltip-dynamic="true"]');
      if (!target) return;
      if (target.closest('[data-tooltip-disabled="true"]')) return;
      scheduleTooltip(target, { x: evt.clientX, y: evt.clientY });
    });

    document.addEventListener('pointermove', function (evt) {
      if (!tooltipState) return;
      var point = { x: evt.clientX, y: evt.clientY };
      tooltipState.lastPoint = point;
      var dynamicTarget = evt.target.closest('[data-tooltip-dynamic="true"]');
      if (dynamicTarget) {
        refreshDynamicTooltip(dynamicTarget, point);
      }
      if (tooltipState.tooltip.classList.contains('visible')
          && !document.documentElement.classList.contains('apple-material')) {
        positionTooltip(point.x, point.y, tooltipState.target);
      }
    });

    document.addEventListener('pointerout', function (evt) {
      if (!tooltipState) return;
      var target = evt.target.closest('[data-tooltip], [title], [data-tooltip-dynamic="true"]');
      if (!target) return;
      if (target.closest('[data-tooltip-disabled="true"]')) return;
      if (tooltipState.target === target) {
        hideTooltip();
      }
    });

    document.addEventListener('focusin', function (evt) {
      if (!evt.target.matches(':focus-visible')) return;   // (only focus from the keyboard)
      var target = evt.target.closest('[data-tooltip], [title], [data-tooltip-dynamic="true"]');
      if (!target) return;
      if (target.closest('[data-tooltip-disabled="true"]')) return;
      if (tooltipState.timer) clearTimeout(tooltipState.timer);
      tooltipState.target = target;
      var rect = target.getBoundingClientRect();
      tooltipState.lastPoint = { x: rect.left + rect.width / 2, y: rect.top };
      tooltipState.timer = setTimeout(function () {
        if (tooltipState && tooltipState.target === target) {
          showTooltip(target, tooltipState.lastPoint);
        }
      }, 200);
    });

    document.addEventListener('focusout', function () {
      hideTooltip();
    });
  }

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  var api = {
    // Constants
    FILENAME_TRUNCATE: FILENAME_TRUNCATE,
    isIOSDevice: isIOSDevice,
    isSafariWebKit: isSafariWebKit,

    // Math / value utilities
    clamp: clamp,
    normalizeAngle: normalizeAngle,
    valueToPercent: valueToPercent,
    percentToValue: percentToValue,
    pointerPercent: pointerPercent,

    // Color utilities
    rgbToCss: rgbToCss,
    parseCssColor: parseCssColor,
    readableTextColor: readableTextColor,
    lightenRgb: lightenRgb,

    // Cursor builders
    svgCursorUrl: svgCursorUrl,
    buildDotCursorCss: buildDotCursorCss,

    // String / format utilities
    truncateFilename: truncateFilename,
    formatBytes: formatBytes,
    wheelZoomLog: wheelZoomLog,

    // DOM interaction utilities
    flashButton: flashButton,
    setPanelCollapsed: setPanelCollapsed,
    floatPanes: floatPanes,
    paneShown: paneShown,
    wirePaneIcons: wirePaneIcons,
    showConfirmDialog: showConfirmDialog,
    showPromptDialog: showPromptDialog,
    suppressDoubleTapZoom: suppressDoubleTapZoom,
    attachNumberInputStepper: attachNumberInputStepper,
    updateNativeRangeFill: updateNativeRangeFill,

    // Slider system
    registerSlider: registerSlider,
    refreshSlider: refreshSlider,
    getSliderInputs: getSliderInputs,

    // Dropdown system
    registerDropdown: registerDropdown,
    refreshDropdown: refreshDropdown,
    normalizeLabelWidths: scheduleNormalizeLabelWidths,
    openPanelMenu: openPanelMenu,
    makeMoon: makeMoon,
    openDropdown: openDropdown,
    closeDropdown: closeDropdown,
    toggleDropdown: toggleDropdown,
    positionDropdown: positionDropdown,
    getDropdown: getDropdown,
    getOpenDropdownId: getOpenDropdownId,
    closeOpenDropdown: closeOpenDropdown,
    repositionOpenDropdown: repositionOpenDropdown,

    // Tooltip system
    initTooltips: initTooltips,
    setTooltipResolver: setTooltipResolver,

    // Shared rounded-chevron SVG (used by collapsible headings and dropdowns).
    makeChevron: makeChevron,
  };

  global.ViewerUI = api;
})(window);
