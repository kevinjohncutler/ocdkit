/*
 * ViewerLabelPane: the label pane of the viewer, for the viewer and any other page.
 *
 * The markup is html/label-panel.html. The viewer includes it in its left panel
 * and keeps its own state (app.js); other pages get the whole pane, wired up:
 *
 *   var labels = ViewerLabelPane.create({ onChange: function (state) { redraw(); } });
 *   column.appendChild(labels.node);
 *   labels.setLabels([1, 2, 3], 4);    // the labels there are, and how many N-color groups
 *   labels.color(2, 1);                // [r, g, b], 0 to 255: of label 2, in group 1
 *   labels.state.style;                // outlined, solid, outline, or hidden
 *   labels.state.opacity;
 *
 * How a renderer draws a label image in each style is style() below. Outlines
 * come from the affinity graph, never from the labels alone, so a cell that
 * touches itself has a boundary there: a pixel is on the outline when it is
 * linked to some of its neighbors but not to all of them.
 *
 * Needs colormap.js, ui-utils.js, and controls.js.
 */
(function (global) {
  'use strict';

  var STYLES = ['outlined', 'solid', 'outline', 'hidden'];
  var MODES = ['ncolor', 'shuffle', 'sequential'];

  // Alpha of a labeled pixel inside a cell and on its outline.
  function style(name, opacity) {
    if (name === 'hidden') return { fill: 0, outline: 0 };
    if (name === 'solid') return { fill: opacity, outline: opacity };
    return { fill: name === 'outline' ? 0 : 0.5 * opacity, outline: opacity };
  }
  function onOutline(linked, neighbors) { return linked > 0 && linked < neighbors; }

  // ---------------------------------------------------------------------------
  // What the pane shows
  // ---------------------------------------------------------------------------

  function mark(button, on, className) {
    if (className) button.classList.toggle(className, on);
    if (on) button.setAttribute('data-active', 'true'); else button.removeAttribute('data-active');
    button.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  function showStyle(buttons, current) {
    Array.from(buttons).forEach(function (b) { mark(b, b.getAttribute('data-mask-style') === current); });
  }
  function showColorMode(section, toggle, mode) {
    if (section) {
      section.dataset.mode = mode;
      section.classList.toggle('ncolor-active', mode === 'ncolor');   // (the swatches row)
    }
    if (toggle) {
      toggle.querySelectorAll('[data-mode]').forEach(function (b) { mark(b, b.getAttribute('data-mode') === mode, 'is-active'); });
    }
  }
  // One button per color; a click opens the color picker. onEdit gets the new list.
  function showSwatches(host, palette, onEdit) {
    if (!host) return;
    host.innerHTML = '';
    palette.forEach(function (rgb, i) {
      var hex = global.ViewerColormap.rgbToHex(rgb);
      var swatch = document.createElement('button');
      swatch.type = 'button';
      swatch.className = 'ncolor-swatch';
      swatch.style.setProperty('--swatch-color', hex);
      swatch.setAttribute('aria-label', 'Color ' + (i + 1));
      var input = document.createElement('input');
      input.type = 'color';
      input.value = hex;
      input.addEventListener('input', function (evt) {
        var next = palette.slice();
        next[i] = global.ViewerColormap.hexToRgb(evt.target.value);
        onEdit(next);
      });
      swatch.appendChild(input);
      swatch.addEventListener('click', function () { input.click(); });
      host.appendChild(swatch);
    });
  }
  // The colormap: on the track of the hue slider, or in a pill where a hue offset means nothing.
  function showColormap(panel, slider, pill, colormap) {
    var shifts = global.ViewerColormap.colormapHasOffset(colormap);
    var gradient = global.ViewerColormap.generateColormapGradient(colormap);
    if (panel) panel.classList.toggle('cmap-no-offset', !shifts);
    if (slider) {
      slider.style.setProperty('--cmap-gradient', gradient);
      slider.classList.toggle('no-offset', !shifts);
    }
    if (pill) pill.style.backgroundImage = gradient;
  }
  function fillColormaps(select, value) {
    select.innerHTML = '';
    global.ViewerColormap.LABEL_COLORMAPS.forEach(function (entry) {
      var option = document.createElement('option');
      option.value = entry.value;
      option.textContent = entry.label;
      select.appendChild(option);
    });
    select.value = value;
  }

  // ---------------------------------------------------------------------------
  // The whole pane, for a page without the viewer
  // ---------------------------------------------------------------------------

  // options: state (values remembered from an earlier visit), onChange(state),
  // accent (default true: the page's accent is the color of the first label, as
  // in the viewer), widgets and controls (more rows, see ViewerControls).
  function create(options) {
    options = options || {};
    var C = global.ViewerColormap, UI = global.ViewerUI;
    var state = Object.assign({ style: 'outlined', opacity: 0.8, colormap: 'sinebow', hueOffset: 0, mode: 'ncolor', seed: 0, count: C.DEFAULT_NCOLOR_COUNT, colors: null }, options.state);
    if (STYLES.indexOf(state.style) < 0) state.style = 'outlined';
    if (MODES.indexOf(state.mode) < 0) state.mode = 'ncolor';
    var labels = null, groups = 0, palette = [];

    var box = document.createElement('div');
    box.innerHTML = global.ViewerLabelPane.markup;
    var node = box.querySelector('#labelStylePanel');
    node.querySelectorAll('[data-editing]').forEach(function (n) { n.remove(); });   // (rows that change labels)
    var get = function (id) { return node.querySelector('#' + id); };
    var styles = node.querySelectorAll('[data-mask-style]');
    var opacity = get('maskOpacity'), opacityField = get('maskOpacityInput');
    var select = get('cmapSelect'), hue = get('cmapHueOffset'), seed = get('labelShuffleSeed');

    // Evenly spaced colors, as many as the groups need; or the colors picked by hand.
    function remake() {
      var count = Math.max(state.count, groups);
      palette = state.colors && state.colors.length >= count ? state.colors : C.generateNColorSwatches(count, state.hueOffset, state.colormap);
    }
    function color(label, group) {
      if (state.mode === 'ncolor') return palette[(group - 1) % palette.length];
      return C.getColormapColor(label, state.colormap, state.mode === 'shuffle', state.seed, state.hueOffset, labels);
    }
    function show() {
      remake();
      showStyle(styles, state.style);
      node.querySelector('.panel-body').hidden = state.style === 'hidden';   // (not collapsed: that is up to the pane's icon)
      opacity.value = state.opacity;
      opacityField.value = Number(state.opacity).toFixed(2);
      hue.value = Math.round(100 * state.hueOffset);
      select.value = state.colormap;
      seed.value = String(state.seed);
      showColorMode(get('ncolorSubsection'), get('labelColorMode'), state.mode);
      showSwatches(get('ncolorSwatches'), palette, function (next) { change({ colors: next, count: next.length }); });
      showColormap(get('cmapPanel'), node.querySelector('[data-slider-id="cmapHueOffset"]'), get('cmapPreviewPill'), state.colormap);
      ['maskOpacity', 'cmapHueOffset'].forEach(function (id) { UI.refreshSlider(id); });
      UI.refreshDropdown('cmapSelect');
      if (options.accent !== false) global.ViewerControls.setAccent(UI.rgbToCss(color(1, 1)));
    }
    // A color picker or a slider in use must stay in the page, so only what depends on it is drawn again.
    function change(part) {
      Object.assign(state, part);
      if (part.colors) {
        remake();
        node.querySelectorAll('.ncolor-swatch').forEach(function (s, i) { s.style.setProperty('--swatch-color', C.rgbToHex(palette[i])); });
        if (options.accent !== false) global.ViewerControls.setAccent(UI.rgbToCss(color(1, 1)));
      } else show();
      if (options.onChange) options.onChange(state);
    }

    fillColormaps(select, state.colormap);
    styles.forEach(function (b) { b.addEventListener('click', function () { change({ style: b.getAttribute('data-mask-style') }); }); });
    opacity.addEventListener('input', function () { change({ opacity: Number(opacity.value) }); });
    opacityField.addEventListener('change', function () {
      var v = Number(opacityField.value);
      change({ opacity: Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : state.opacity });
    });
    select.addEventListener('change', function () { change({ colormap: select.value, colors: null }); });
    hue.addEventListener('input', function () { change({ hueOffset: Number(hue.value) / 100, colors: null }); });
    seed.addEventListener('change', function () { change({ seed: parseInt(seed.value, 10) || 0 }); });
    get('labelColorMode').addEventListener('click', function (evt) {
      var b = evt.target.closest('[data-mode]');
      if (b) change({ mode: b.getAttribute('data-mode') });
    });
    var step = function (by) { return function () { change({ count: Math.max(2, groups, palette.length + by), colors: null }); }; };
    get('ncolorAddColor').addEventListener('click', step(1));
    get('ncolorRemoveColor').addEventListener('click', step(-1));

    remake();
    if (options.widgets) options.controls.appendRows(node.querySelector('.panel-body'), options.widgets);
    setTimeout(function () {      // sliders and dropdowns get their looks once they are in the page
      UI.wirePaneIcons(node);
      global.ViewerControls.register(node);
      show();
    }, 0);

    return {
      node: node, state: state, color: color,
      set: function (part) { Object.assign(state, part); show(); },
      // The labels there are (ascending), over which the label modes spread the colormap, and the number of N-color groups.
      setLabels: function (present, count) { labels = present; groups = count || 0; show(); },
      get palette() { return palette; },
    };
  }

  global.ViewerLabelPane = {
    markup: '', STYLES: STYLES, style: style, onOutline: onOutline,
    showStyle: showStyle, showColorMode: showColorMode, showSwatches: showSwatches, showColormap: showColormap, fillColormaps: fillColormaps,
    create: create,
  };
})(typeof window !== 'undefined' ? window : globalThis);
