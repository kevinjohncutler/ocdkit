/*
 * ViewerPluginPanel — dynamic segmentation panel.
 *
 * Reads /api/plugins on startup, renders the active plugin's WidgetSpec
 * declarations (through controls.js) into #sidebar as a fully host-styled panel. If no plugin
 * is registered, no panel is inserted (the container does not exist in DOM).
 *
 * Plugin authors customize layout / icons / accent / labels via the spec —
 * the prebuilt widget kinds (slider, slider_log, number, toggle, dropdown,
 * text, file, color, colormap) are host-defined.
 *
 * Public API on window.ViewerPluginPanel:
 *   init()              — async; fetch plugins, build panel, register widgets.
 *   getPluginName()     — string | null
 *   getModel()          — string | null (active model id from manifest.models)
 *   getParams()         — { [widgetName]: value }, current values
 *   hasCapability(cap)  — boolean (e.g. "resegment", "clear_cache")
 *   onParamsChanged(fn) — register a callback fired on any widget change
 */
(function (global) {
  'use strict';

  // -------------------------------------------------------------------------
  // Internal state
  // -------------------------------------------------------------------------

  var manifests = [];       // [{name, version, widgets, models, capabilities, ...}]
  var activeName = null;    // currently active plugin name
  var activeManifest = null;
  var el = global.ViewerControls.el;
  var isSvgIcon = global.ViewerControls.isSvgIcon;
  var controls = global.ViewerControls.create({ prefix: 'plug-', onChange: function () { notifyChange(); } });
  var values = controls.values;   // { widgetName: currentValue }
  var widgetSpecs = [];     // current plugin's WidgetSpec list (sorted)
  var rootEl = null;        // #segmentationPanel element (when present)
  var paramsListeners = [];

  // -------------------------------------------------------------------------
  // Small helpers
  // -------------------------------------------------------------------------

  function notifyChange() {
    paramsListeners.forEach(function (fn) {
      try { fn(getParams()); } catch (e) { console.warn('[plugin-panel] listener error', e); }
    });
  }

  // -------------------------------------------------------------------------
  // Panel construction
  // -------------------------------------------------------------------------

  function buildPanel(manifest) {
    activeManifest = manifest;
    widgetSpecs = (manifest.widgets || []).slice().sort(function (a, b) {
      var pa = a.placement != null ? a.placement : 1e9;
      var pb = b.placement != null ? b.placement : 1e9;
      return pa - pb;
    });

    controls.reset();

    var panel = el('div', { class: 'panel-section', id: 'segmentationPanel' });

    // A plugin with its own pane icon (inline SVG) gets the host panes' layout:
    // the icon in the pane's corner (it collapses the pane), every row labeled
    // by an icon in unit 1, and no text subheadings. When the first widget is a
    // dropdown or slider with no icon of its own, it shares the corner's row,
    // its unit 1 left empty under the pane icon.
    var paneIcon = isSvgIcon(manifest.icon) ? manifest.icon : null;
    var ICON_ROW_KINDS = { dropdown: 1, slider: 1, slider_log: 1, colormap: 1 };
    var firstRowSpec = null;
    if (paneIcon) {
      var title = manifest.title || 'Segmentation';
      var pi = el('div', {
        class: 'control-heading control-heading--icon pane-icon pane-icon--solo',
        title: title, 'aria-label': title,
      });
      pi.innerHTML = paneIcon;
      panel.appendChild(pi);
      var first = widgetSpecs.filter(function (s) { return !s.asHeader; })[0];
      if (first && ICON_ROW_KINDS[first.kind] && !isSvgIcon(first.icon) && !first.visibleWhen) {
        firstRowSpec = first;
      } else {
        panel.appendChild(el('div', { class: 'control plugin-pane-spacer' }));
      }
    }

    // Plugin selector (only when more than one is registered)
    if (manifests.length > 1) {
      var psSel = el('select', { id: 'pluginSelector' });
      manifests.forEach(function (m) {
        var opt = el('option', { value: m.name }, m.name);
        if (m.name === activeName) opt.selected = true;
        psSel.appendChild(opt);
      });
      psSel.addEventListener('change', function () {
        selectPlugin(psSel.value);
      });
      panel.appendChild(el('div', { class: 'control' }, [
        el('div', { class: 'control-heading' }, 'Plugin'),
        el('div', {
          class: 'dropdown',
          dataset: { dropdownId: 'pluginSelector', tooltipDisabled: 'true' },
        }, [psSel]),
      ]));
    }

    // Model selector — keep id="segmentationModel" for compatibility with
    // existing app.js handlers (file picker, persistence, payload).
    // The host dropdown's `__add__` sentinel renders this as a sticky
    // "+ Add model…" row at the bottom, regardless of where the loop
    // window is currently scrolled.
    if (Array.isArray(manifest.models) && manifest.models.length) {
      var modelSelect = el('select', { id: 'segmentationModel' });
      manifest.models.forEach(function (m) {
        modelSelect.appendChild(el('option', { value: m }, m));
      });
      var addOpt = el('option', { value: '__add__' }, '+ Add model…');
      modelSelect.appendChild(addOpt);

      var fileInput = el('input', {
        type: 'file', id: 'segmentationModelFile',
        accept: '.pth,.pt,.onnx,.ckpt',
        style: { display: 'none' },
      });

      function syncModelDropdown() {
        if (typeof global.ViewerUI === 'undefined') return;
        var dd = global.ViewerUI.getDropdown('segmentationModel');
        if (!dd) return;
        dd.options = Array.from(modelSelect.options).map(function (o) {
          return {
            value: o.value,
            label: o.textContent || o.value,
            disabled: o.disabled,
            title: o.title || o.textContent || o.value,
          };
        });
        if (typeof dd.buildMenu === 'function') dd.buildMenu();
      }

      fileInput.addEventListener('change', function () {
        var f = fileInput.files && fileInput.files[0];
        if (!f) {
          modelSelect.value = manifest.models[0] || '';
          return;
        }
        var value = 'file:' + f.name;
        // Insert just before __add__ so the new entry stays in the loop window
        // while the action sticks at the bottom.
        var opt = el('option', { value: value, title: f.name }, f.name);
        modelSelect.insertBefore(opt, addOpt);
        modelSelect.value = value;
        if (typeof window !== 'undefined') {
          window.customSegmentationModelPath = f.path || f.name;
        }
        syncModelDropdown();
        notifyChange();
      });

      modelSelect.addEventListener('change', function () {
        if (modelSelect.value === '__add__') {
          fileInput.click();
        }
      });

      panel.appendChild(el('div', { class: 'control' }, [
        el('div', { class: 'control-heading' }, 'Model'),
        el('div', {
          class: 'dropdown',
          dataset: { dropdownId: 'segmentationModel', loop: 'true', countLabel: 'models', tooltipDisabled: 'true' },
        }, [modelSelect]),
        fileInput,
      ]));
    }

    controls.appendRows(panel, widgetSpecs, { iconPane: Boolean(paneIcon), firstRow: firstRowSpec });

    // Action row — Segment + Clear only. Clear-cache (when the plugin
    // advertises it) lives on the right-click context menu, not the panel.
    var actionRow = el('div', { class: 'control seg-action-row' });
    actionRow.appendChild(el('button', {
      id: 'segmentButton', class: 'accent-button', type: 'button',
    }, 'Segment'));
    actionRow.appendChild(el('button', {
      id: 'clearMasksButton', class: 'accent-button', type: 'button',
      title: 'Clear all masks (Cmd/Ctrl+X)',
    }, 'Clear'));
    panel.appendChild(actionRow);
    panel.appendChild(el('div', { id: 'segmentStatus', class: 'status' }));

    // Host-managed display toggles. These control visibility of overlays
    // that the host renders from `extras` returned by plugin.run(). They
    // are NOT plugin params (not sent to /api/segment). Toggles appear for
    // every key declared in `manifest.displayOverlays`, but stay disabled
    // until the matching extras payload actually arrives — wired by
    // setOverlayAvailability().
    panel.appendChild(buildDisplaySection(manifest.displayOverlays || []));

    return panel;
  }

  // The IDs here must match the lookups in app.js (overlay handlers).
  // `extrasKey` is the field on /api/segment's response that gates each
  // toggle. `defaultOn: true` matches the matching JS global's initial
  // value so the toggle's checked state agrees with the renderer at first
  // paint — without this, the checkbox shows OFF while a graph still
  // renders because some host globals start `true` (e.g. showAffinityGraph).
  var DISPLAY_TOGGLES = [
    { id: 'affinityGraphToggle', label: 'Affinity Graph', extrasKey: 'affinityGraph', group: 'reconstruction', defaultOn: true },
    { id: 'pointsOverlayToggle', label: 'Final Points',   extrasKey: 'points',         group: 'reconstruction' },
    { id: 'vectorOverlayToggle', label: 'Displacement',   extrasKey: 'vector',         group: 'reconstruction', rowId: 'vectorOverlayRow', title: 'overall pixel displacement' },
    { id: 'flowOverlayToggle',     label: 'Flow',     extrasKey: 'flowOverlay',     group: 'predictions' },
    { id: 'distanceOverlayToggle', label: 'Distance', extrasKey: 'distanceOverlay', group: 'predictions' },
  ];

  function buildDisplaySection(declaredKeys) {
    var declared = new Set(declaredKeys || []);
    // `display: contents` makes the wrapper invisible to layout, so the
    // headings + toggle rows participate directly in the parent
    // .panel-section's flex column gap (12px) — same spacing as the
    // Plugin / Model / Parameters sections above.
    var wrapper = el('div', {
      id: 'displayOverlaysSection',
      style: { display: 'contents' },
    });

    // Each display group can be plain (always-visible heading) or
    // collapsible (clickable chevron heading). Collapsible groups start in
    // the requested `defaultOpen` state. Network Predictions is debug-y, so
    // it starts collapsed by default.
    var groups = [
      { key: 'reconstruction', heading: 'Mask Reconstruction' },
      { key: 'predictions',    heading: 'Network Predictions', collapsible: true, defaultOpen: false },
    ];

    var anyDeclared = false;
    groups.forEach(function (g) {
      var groupToggles = DISPLAY_TOGGLES.filter(function (t) {
        return t.group === g.key && declared.has(t.extrasKey);
      });
      if (!groupToggles.length) return;
      anyDeclared = true;

      var row = el('div', { class: 'control toggle-group' });
      groupToggles.forEach(function (t) {
        var attrs = { type: 'checkbox', id: t.id, disabled: true };
        if (t.defaultOn) attrs.checked = true;
        var input = el('input', attrs);
        var label = el('label', { class: 'toggle' }, [
          input,
          el('span', { class: 'toggle-switch' }),
          el('span', { class: 'toggle-label' }, t.label),
        ]);
        if (t.rowId) label.id = t.rowId;
        if (t.title) label.dataset.tooltip = t.title;
        row.appendChild(label);
      });

      if (g.collapsible) {
        // Reuse the same chevron-heading machinery as plugin asHeader
        // widgets. The collapse state lives on a closure boolean rather
        // than `values` since this is a host-managed (not plugin-driven)
        // section. The row goes inside an inner div so we can show/hide it.
        wrapper.appendChild(controls.collapsibleHeading(g.heading, row, g.defaultOpen));
        wrapper.appendChild(row);
      } else {
        wrapper.appendChild(el('div', { class: 'control-heading' }, g.heading));
        wrapper.appendChild(row);
      }
    });

    // Drop the wrapper if no overlays were declared — `display: contents`
    // would still preserve the gap. Use `display: none` instead.
    if (!anyDeclared) wrapper.style.display = 'none';
    return wrapper;
  }

  // Called by the host after each /api/segment response. Enables/disables
  // each declared display toggle based on whether the matching extras key
  // arrived in this response. Toggles stay visible at all times — only the
  // disabled state changes.
  function setOverlayAvailability(extras) {
    extras = extras || {};
    DISPLAY_TOGGLES.forEach(function (t) {
      var input = document.getElementById(t.id);
      if (!input) return;
      var has = Boolean(extras[t.extrasKey]);
      input.disabled = !has;
      if (!has && input.checked) input.checked = false;
    });
  }

  function mountPanel(panel) {
    if (rootEl && rootEl.parentNode) rootEl.parentNode.removeChild(rootEl);
    var sidebar = document.getElementById('sidebar');
    if (!sidebar) return;
    // Insert at the very top of the sidebar (above #systemInfoPanel).
    sidebar.insertBefore(panel, sidebar.firstChild);
    rootEl = panel;
    // its corner icon collapses the pane like every other pane's
    if (global.ViewerUI && global.ViewerUI.wirePaneIcons) global.ViewerUI.wirePaneIcons(panel);

    // Register host-managed widgets (sliders, dropdowns) so styling/interaction
    // hooks attach. Defer to next tick so layout has settled.
    setTimeout(function () { controls.register(panel); }, 0);

    // Show/hide GPU toggle row based on plugin capability.
    var gpuRow = document.getElementById('useGpuRow');
    if (gpuRow) {
      var showGpu = activeManifest && activeManifest.capabilities && activeManifest.capabilities.set_use_gpu;
      gpuRow.style.display = showGpu ? '' : 'none';
    }

    controls.refreshVisibility();
    // Re-apply any tooltip overrides the user has saved locally — plugin
    // widget tooltips are set fresh each rebuild so they need a re-pass.
    if (global.TooltipEditor && global.TooltipEditor.applyOverrides) {
      global.TooltipEditor.applyOverrides();
    }
    // Don't notify on mount — listeners pull current values when they need
    // them. Firing here would auto-segment on first page load.
  }

  function unmountPanel() {
    if (rootEl && rootEl.parentNode) rootEl.parentNode.removeChild(rootEl);
    rootEl = null;
    activeManifest = null;
    widgetSpecs = [];
    controls.reset();
    var gpuRow = document.getElementById('useGpuRow');
    if (gpuRow) gpuRow.style.display = 'none';
    notifyChange();
  }

  function selectPlugin(name) {
    if (!name) return Promise.resolve(null);
    return fetch('/api/plugin/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: name }),
    }).then(function (r) { return r.json(); }).then(function (resp) {
      if (resp && resp.manifest) {
        activeName = resp.active || name;
        // Update local manifest cache too.
        var idx = manifests.findIndex(function (m) { return m.name === resp.manifest.name; });
        if (idx >= 0) manifests[idx] = resp.manifest;
        else manifests.push(resp.manifest);
        mountPanel(buildPanel(resp.manifest));
      }
      return resp;
    }).catch(function (err) {
      console.warn('[plugin-panel] select failed', err);
    });
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  function init() {
    return fetch('/api/plugins').then(function (r) { return r.json(); }).then(function (resp) {
      manifests = (resp && resp.plugins) || [];
      activeName = (resp && resp.active) || (manifests[0] && manifests[0].name) || null;
      if (!activeName || !manifests.length) {
        // No plugin → no panel. Container is absent from DOM by design.
        return null;
      }
      var manifest = manifests.find(function (m) { return m.name === activeName; }) || manifests[0];
      mountPanel(buildPanel(manifest));
      return manifest;
    }).catch(function (err) {
      console.warn('[plugin-panel] init failed', err);
      return null;
    });
  }

  function getPluginName() { return activeName; }

  function getModel() {
    var sel = document.getElementById('segmentationModel');
    return sel ? sel.value : null;
  }

  function getParams() {
    // Exclude `as_header` widgets — they're UI-state (collapse/expand) for
    // the host, never meant to reach the plugin.
    var out = {};
    var skip = new Set();
    widgetSpecs.forEach(function (s) { if (s.asHeader) skip.add(s.name); });
    Object.keys(values).forEach(function (k) {
      if (!skip.has(k)) out[k] = values[k];
    });
    return out;
  }

  function hasCapability(cap) {
    return Boolean(activeManifest && activeManifest.capabilities && activeManifest.capabilities[cap]);
  }

  // Element to highlight with the chasing-outline animation while inference
  // runs. Plugins can override via SegmentationPlugin.progress_target; default
  // is the segmentation panel root.
  function getProgressTarget() {
    var sel = activeManifest && activeManifest.progressTarget;
    if (sel) {
      var el = document.querySelector(sel);
      if (el) return el;
    }
    return document.getElementById('segmentationPanel');
  }

  function onParamsChanged(fn) {
    if (typeof fn === 'function') paramsListeners.push(fn);
  }

  global.ViewerPluginPanel = {
    init: init,
    getPluginName: getPluginName,
    getModel: getModel,
    getParams: getParams,
    hasCapability: hasCapability,
    onParamsChanged: onParamsChanged,
    selectPlugin: selectPlugin,
    setOverlayAvailability: setOverlayAvailability,
    getProgressTarget: getProgressTarget,
  };
})(window);
