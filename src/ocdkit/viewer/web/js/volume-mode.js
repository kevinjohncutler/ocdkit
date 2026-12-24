/* volume-mode.js — volume support in the main ocdkit viewer. No-op unless the
 * loaded image is a volume (CONFIG.isVolume).
 *
 * Views, switched from the "View" pane (left panel):
 *   - 2D slices (2.5D): the normal app.js canvas showing one slice; a slider
 *     along the bottom of the field of view + arrow keys scrub. An axis toggle
 *     (Z/Y/X) picks the slicing plane (switching axis reinitialises the 2D view
 *     for the new dimensions). Loaded/edited masks render and edit per slice,
 *     and edits persist back to the volume (and into the 3D render).
 *   - 3D volume: raw-WebGPU VolumeGPU render (needs WebGPU). H = home camera.
 */
(function () {
  "use strict";

  function init() {
    const cfg = (typeof window !== "undefined" && window.__VIEWER_CONFIG__) || {};
    if (!cfg.isVolume) return;                         // 2D image → nothing to do

    const panel = document.getElementById("viewModePanel");
    const sliceBar = document.getElementById("sliceBar");
    // the scrubber is a panel pill slider (ui-utils registerSlider), which takes
    // its range input out of the DOM: get it from the registry. The handle is the
    // number field (1-based slice) with its " / depth" suffix.
    const slider = (window.ViewerUI && ViewerUI.getSliderInputs && (ViewerUI.getSliderInputs("sliceSlider") || [])[0])
      || document.getElementById("sliceSlider");
    const sliceInput = document.getElementById("sliceInput");
    const vcanvas = document.getElementById("volumeViewer");
    const canvas2d = document.getElementById("canvas");
    const brush = document.getElementById("brushPreview");
    if (!panel || !sliceBar || !slider || !vcanvas || !canvas2d) return;

    // The status line above the view: messages, and the frame rate while the view turns.
    const statusEl = document.createElement("div");
    statusEl.id = "volumeStatus";
    (vcanvas.parentElement || document.body).appendChild(statusEl);
    const ERROR_MS = 8000;                               // (long enough to read an error)
    let statusTimer = 0, messageUp = false;
    function showStatus(text, ms, readout = false) {
      if (readout && messageUp) return;                  // (a readout never replaces a message)
      messageUp = !readout;
      statusEl.textContent = text;
      statusEl.classList.add("visible");
      clearTimeout(statusTimer);
      statusTimer = setTimeout(() => { messageUp = false; statusEl.classList.remove("visible"); }, ms);
    }
    // the actual render rate, and the adaptive resolution scale
    function showFps(fps, scale) {
      showStatus(Math.round(fps) + " fps" + (scale < 0.995 ? "  · " + Math.round(scale * 100) + "%" : ""), 700, true);
    }
    // Buttons in segmented toggles show selection with data-active; the axis
    // buttons still use the is-active class. Set both so either styling works.
    function setSegActive(el, on) {
      if (!el) return;
      el.classList.toggle("is-active", !!on);
      if (on) el.setAttribute("data-active", "true"); else el.removeAttribute("data-active");
    }
    const btn2d = panel.querySelector('[data-view="2d"]');
    const btn3d = panel.querySelector('[data-view="3d"]');
    const projRow = document.getElementById("projModeRow");
    const axisRow = document.getElementById("sliceAxisRow");
    // The slices button's icon turns with the slice axis: the 3D button's isometric
    // cube (vertices T 12,3  R 20,7.5  C 12,12  L 4,7.5  BL 4,16.5  B 12,21
    // BR 20,16.5), seen through (its inner edges faint), with the slicing plane
    // through its middle. Z: a horizontal plane (like the cube's top); Y: a plane
    // like its left face; X: a plane like its right face.
    const SLICE_CUBE = '<path d="M12 3 20 7.5v9L12 21l-8-4.5v-9Z"/><path d="M4 7.5 12 12l8-4.5M12 12v9" stroke-opacity=".45"/>';
    const SLICE_PLANE = (d) => SLICE_CUBE + '<path d="' + d + '" fill="currentColor" fill-opacity=".3"/>';
    const SLICE_ICONS = [
      SLICE_PLANE("M4 12 12 16.5 20 12 12 7.5Z"),
      SLICE_PLANE("M8 5.25 16 9.75v9l-8-4.5Z"),
      SLICE_PLANE("M16 5.25 8 9.75v9l8-4.5Z"),
    ];
    function paintSliceIcon(a) {   // (the slices button)
      document.querySelectorAll('#viewDimToggle [data-view="2d"] svg.slice-icon')
        .forEach((svg) => { if (SLICE_ICONS[a]) svg.innerHTML = SLICE_ICONS[a]; });
    }
    const loadMasksBtn = document.getElementById("loadMasksButton");

    panel.hidden = false;
    sliceBar.hidden = false;
    // A volume's View pane: the header (the transform tray in slices, the renderer
    // in 3D), then the dimension row (slices / 3D, and the axis), and in 3D the
    // transform row, which the tray moves to beside spin (syncSpinRow).
    const viewDimRow = document.getElementById("viewDimRow");
    const viewRotatePair = document.getElementById("viewRotatePair");
    const viewTransformRow = document.getElementById("viewTransformRow");
    const viewHeader = viewRotatePair ? viewRotatePair.parentElement : null;
    const viewHomeGroup = viewRotatePair ? viewRotatePair.nextElementSibling : null;   // (Home)
    if (viewDimRow) viewDimRow.hidden = false;

    // Labels are the source of truth; each label is colored by sinebow(fract(
    // group·φ)) of its volume ncolor group, so 2D and 3D match (the shader uses
    // the same formula on the group) and adjacent cells differ. golden-ratio
    // spread → well-separated for any group count.
    const PHI = 0.61803398875;
    function sinebow(t) {
      const a = 2 * Math.PI * (t - Math.floor(t));
      return [Math.round((Math.sin(a) * 0.5 + 0.5) * 255),
              Math.round((Math.sin(a + 2 * Math.PI / 3) * 0.5 + 0.5) * 255),
              Math.round((Math.sin(a + 4 * Math.PI / 3) * 0.5 + 0.5) * 255)];
    }
    let labelGroups = [0];   // label → ncolor group (index by label)
    // Per-GROUP palette: maskValues holds group IDs, so the ncolor panel shows
    // only the ~N group colors. group g → palette[g-1] = sinebow(fract(g·φ)),
    // matching the 3D shader.
    function applyNColorPalette() {
      if (typeof window.__viewerSetNColorPalette !== "function") return;
      let maxG = 1;
      for (let i = 1; i < labelGroups.length; i++) if (labelGroups[i] > maxG) maxG = labelGroups[i];
      const pal = [];
      for (let g = 1; g <= maxG; g++) pal.push(sinebow((g * PHI) % 1));
      window.__viewerSetNColorPalette(pal);
    }
    // The label coloring mode decides what the 2D slice holds: N-color shows color
    // GROUPS (strokes paint a group and merge by color); shuffled and sequential
    // show cell LABELS (strokes paint that label exactly).
    function nColorOn() {
      return typeof window.__viewerNColorActive !== "function" || !!window.__viewerNColorActive();
    }
    function maskKind() { return nColorOn() ? "group" : "instance"; }
    function groupOfLabel(l) { return (l > 0 && l < labelGroups.length) ? (labelGroups[l] | 0) : 0; }
    // the server query for a paint value: a color group, or a cell label
    function paintQuery(value) { return nColorOn() ? "group=" + (value | 0) : "label=" + Math.max(0, value | 0); }
    async function fetchNColorMap() {
      try {
        const r = await fetch("/api/ncolor_map/" + encodeURIComponent(cfg.sessionId) + "?t=" + Date.now());
        if (!r.ok) return;
        const j = await r.json();
        labelGroups = j.groups || [0];
        showEditStatus(j);
        applyNColorPalette();
        if (window.__viewerLabelsChanged) window.__viewerLabelsChanged();   // sequential spread
      } catch (e) { /* keep prior palette */ }
    }

    let mode = "2d";
    let vgpu = null;
    let loading = null;
    let curProj = 0;        // projection: 0=emission-absorption (default), 1=MIP, 2=mean, 3=MIDA
    let hasMask = !!cfg.hasVolumeMask;
    let mask3dStale = false; // the 3D view's labels are older than the server's
    let gpuKind = null;      // what the 3D label texture holds: "group" (N-color) or "instance"
    let saved2dMode = null, saved3dMode = null;   // remembered label style per view

    // axis: 0=Z, 1=Y, 2=X. volumeShape = [D, H, W].
    const AXES = ["Z", "Y", "X"];
    const vshape = Array.isArray(cfg.volumeShape) ? cfg.volumeShape
                 : [cfg.volumeDepth || 1, cfg.height || 0, cfg.width || 0];
    let curAxis = 0;
    function depthOf(a) { return vshape[a] || 1; }
    const firstSlice = (a) => depthOf(a) >> 1;           // shown after a switch to axis a
    function sliceDims(a) {                              // {height, width} of a slice along axis a
      const rest = vshape.filter((_, i) => i !== a);
      return { height: rest[0], width: rest[1] };
    }

    // ── persisted per-volume view state (survives refresh): view mode, axis,
    // slice, and the label style per view (2D vs 3D). Keyed by image path.
    function volStateKey() { return "OCDKIT_VOL:" + (cfg.imagePath || cfg.imageName || "vol"); }
    function loadVolState() {
      try { return JSON.parse(localStorage.getItem(volStateKey()) || "null") || {}; } catch (e) { return {}; }
    }
    function saveVolState() {
      try {
        const camera = (vgpu && vgpu.getCamera) ? vgpu.getCamera() : camState;
        localStorage.setItem(volStateKey(), JSON.stringify(
          { mode, axis: curAxis, slice, style2d: saved2dMode, style3d: saved3dMode, camera, eaAbsorption: curDensity, midaOpacity: curMidaOpacity, classify: curClassify, eaVoxDensity: curEaVox, midaVoxDensity: curMidaVox, amipBlock: curAmipBlock, amipDepth: curAmipDepth, amipSelfDim: curAmipSelf, levelFrames: curLevel, fadeZEnds: curFadeZ, depthCue: curDepthCue, zStep: curZStep === FILE_Z_STEP ? undefined : curZStep, proj: curProj, spinAxis: curSpinAxis, facesMix: curFacesMix }));
      } catch (e) {}
    }
    const _vs = loadVolState();
    let camState = _vs.camera || null;   // remembered 3D rotation/zoom/pan
    // EA density (absorption only; 0 = pure glow). Saved under a new key: values
    // saved before meant something else (they also scaled the glow).
    let curDensity = (typeof _vs.eaAbsorption === "number" && _vs.eaAbsorption >= 0) ? _vs.eaAbsorption : 0.0;
    if ([0, 1, 2, 3, 4].includes(_vs.proj)) curProj = _vs.proj;                                // remembered projection
    // MIDA composites real per-voxel opacity, so it needs a nonzero value to show
    // anything; it keeps its own slider value (EA's density defaults to 0)
    const MIDA_OPACITY_DEFAULT = 0.5;
    let curMidaOpacity = (typeof _vs.midaOpacity === "number" && _vs.midaOpacity >= 0) ? _vs.midaOpacity : MIDA_OPACITY_DEFAULT;
    // Window per voxel (EA / MIDA): off by default. Its density slider maps to a
    // much larger absorption (2^(6d) - 1, up to solid voxels), so each mode keeps
    // a separate value for it too.
    let curClassify = _vs.classify === true;
    const VOX_DENSITY_DEFAULT = 0.4;
    const _vd = (x) => (typeof x === "number" && x >= 0 ? x : VOX_DENSITY_DEFAULT);
    let curEaVox = _vd(_vs.eaVoxDensity), curMidaVox = _vd(_vs.midaVoxDensity);
    // Attenuated MIP (projection 4): the brightest light that still arrives after the
    // material in front of it dims it. Saved under amip* keys (read the older scatter*
    // keys once, so settings carry over).
    const _num = (a, b) => (typeof a === "number" ? a : typeof b === "number" ? b : null);
    let curAmipBlock = _num(_vs.amipBlock, _vs.scatterBlock);
    curAmipBlock = curAmipBlock == null ? 0.25 : Math.min(1, Math.max(0, curAmipBlock));   // block (0..1)
    let curAmipSelf = (_vs.amipSelfDim ?? _vs.scatterSelfDim) !== false;   // a voxel dims its own light (the gradient across each cube)
    // block b: the top b of the display window dims at least half as much as its top,
    // i.e. brightness 1 - b dims half as much: the power q = ln 0.5 / ln(1 - b)
    // (b = 0: nothing dims, b = 1: everything above the low end alike)
    const qFromBlock = (b) => (b <= 0 ? Infinity : b >= 1 ? 0 : Math.log(0.5) / Math.log(1 - b));
    let curAmipDepth = _num(_vs.amipDepth, _vs.scatterDepth);
    curAmipDepth = curAmipDepth == null ? 25 : Math.min(1e6, Math.max(0.5, curAmipDepth));   // attenuation depth (voxels)
    // the AMIP depth slider is logarithmic: position p in 0..1 -> 0.5 x 20000^p voxels (0.5..10000);
    // the number field takes larger values (up to 1e6, where AMIP is MIP to within rounding)
    const depthFromPos = (p) => 0.5 * Math.pow(20000, Math.max(0, Math.min(1, p)));
    const posFromDepth = (d) => Math.log(Math.max(0.5, Math.min(10000, d)) / 0.5) / Math.log(20000);
    // Level frames (every 3D mode): divide each z slice by its median background
    // level frames and fade z ends are hidden for now (code kept); while hidden they
    // stay off, so a saved "on" cannot change the render with no control showing it
    const SHOW_LEVEL_FADE = false;
    let curLevel = SHOW_LEVEL_FADE && _vs.levelFrames === true;
    // Fade z ends (every 3D mode): the outermost z slices blend toward the background
    let curFadeZ = SHOW_LEVEL_FADE && _vs.fadeZEnds === true;
    // Depth cue (every 3D mode): 0 = off
    let curDepthCue = typeof _vs.depthCue === "number" ? Math.min(0.95, Math.max(0, _vs.depthCue)) : 0;
    // Z step (every 3D mode): the distance between slices in pixel widths. The file's
    // voxel size gives it (cubes if the file has none), unless one was typed for this volume.
    const [voxelZ, voxelY, voxelX] = cfg.voxelSize || [1, 1, 1];
    const FILE_Z_STEP = voxelZ / voxelX;
    let curZStep = _vs.zStep > 0 ? _vs.zStep : FILE_Z_STEP;
    const densityMode = () => curProj === 0 || curProj === 3;   // modes with a density slider (AMIP has its own)
    const activeDensity = () => (curProj === 3 ? (curClassify ? curMidaVox : curMidaOpacity)
                               : (curClassify ? curEaVox : curDensity));
    // voxel shading (EA / MIDA): 0 = path length, 1 = voxel faces (the old on/off toggle maps to 0 / 1)
    let curFacesMix = typeof _vs.facesMix === "number" ? Math.min(1, Math.max(0, _vs.facesMix)) : (_vs.faceVoxels === true ? 1 : 0);
    let curSpinAxis = (_vs.spinAxis === 0 || _vs.spinAxis === 1) ? _vs.spinAxis : 2;       // spin about x / y / z

    // The image colormap the 2D view is using (grayscale default). The 3D volume
    // colour-maps its intensity through the SAME LUT so both views match.
    function currentImageColormap() {
      const s = document.getElementById("imageCmapSelect");
      return (s && s.value) || "gray";
    }
    // Current gamma value (0.1..6.0). Read from the number input, which stays in
    // the DOM (the range slider is detached by the custom-slider component).
    function currentGamma() {
      const s = document.getElementById("gammaInput");
      const v = s ? parseFloat(s.value) : 1.0;
      return (isFinite(v) && v > 0) ? v : 1.0;
    }
    if (typeof _vs.style2d === "string") saved2dMode = _vs.style2d;
    if (typeof _vs.style3d === "string") saved3dMode = _vs.style3d;

    // If we left off in 3D, hide the 2D view SYNCHRONOUSLY now (before the first
    // paint) and switch the panel to 3D, so the restore never flashes the 2D slice.
    const _startIn3D = (_vs.mode === "3d") && !!(navigator.gpu && window.VolumeGPU && window.decodeBundle);
    if (_startIn3D) {
      mode = "3d";
      canvas2d.style.visibility = "hidden";
      if (brush) brush.style.visibility = "hidden";
      vcanvas.hidden = false;
      sliceBar.hidden = true;
    }

    let slice = (typeof _vs.slice === "number") ? _vs.slice
              : (typeof cfg.currentSlice === "number") ? cfg.currentSlice : (depthOf(0) >> 1);
    let shownSlice = cfg.currentSlice ?? slice;   // the one on screen, which edits are made on, while `slice` loads
    slider.min = "0";
    slider.max = String(Math.max(0, depthOf(curAxis) - 1));
    slider.value = String(slice);
    function paintLabel() {
      const dep = depthOf(curAxis);
      if (sliceInput) {
        sliceInput.max = String(dep);
        sliceInput.value = String(slice + 1);
        sliceInput.dataset.suffix = " / " + dep;
        sliceInput.setAttribute("aria-label", AXES[curAxis] + " slice (of " + dep + ")");
      }
      if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider("sliceSlider");
    }
    paintLabel();

    // overlay the volumetric mask for the slice on screen onto the 2D view:
    // ncolor groups (display) + identity labels (instance), both for this slice
    // { labels } of a slice, null for one without any, or null if the server has no answer
    async function fetchMaskSlice(z, axis, kind) {
      const r = await fetch("/api/mask_slice/" + encodeURIComponent(cfg.sessionId) +
                            "?z=" + z + "&axis=" + axis + "&kind=" + kind + "&skip_empty=1&t=" + Date.now());
      if (!r.ok) return null;
      const buf = await r.arrayBuffer();
      return { labels: r.headers.get("X-Mask-Empty") === "1" ? null : labelArray(r.headers.get("X-Mask-Dtype"), buf) };
    }
    let maskSeq = 0;
    async function updateMaskSlice() {
      const seq = ++maskSeq, z = shownSlice, axis = curAxis, sent = queue;
      if (typeof window.__viewerSetMaskSlice !== "function") return;
      try {
        let labels = null, kind = maskKind();
        if (hasMask) {
          if (labelGroups.length <= 1) await fetchNColorMap();   // palette ready → no first-render flash
          kind = maskKind();
          const mask = await fetchMaskSlice(z, axis, kind);
          if (!mask) return;
          labels = mask.labels;                              // groups or labels
        }
        await window.__viewerStrokeEnd();
        if (kind !== maskKind()) return;                     // the mode changed mid-fetch (its reload follows)
        if (seq !== maskSeq || z !== shownSlice || axis !== curAxis) return;   // so did the labels or the slice
        if (queue !== sent) { await loadAfterEdits(); return; }
        if (labels) applyNColorPalette();   // set the per-group palette BEFORE the mask render
        window.__viewerSetMaskSlice(labels);
      } catch (e) { /* leave current mask on transient error */ }
    }
    // app.js calls this when the label coloring mode switches: reload the slice
    // as groups or labels (the volume itself does not change).
    window.__viewerVolumeColorModeChanged = async function () {
      if (labelGroups.length <= 1) await fetchNColorMap();
      await Promise.all([updateMaskSlice(), sync3DColors()]);
    };
    // The 3D render colors what its label texture holds through the 2D view's
    // palette: in N-color mode the texture holds groups, in the shuffled and
    // sequential modes the cell labels. Bring both in line with the current mode
    // (app.js calls this on every palette change).
    async function sync3DColors() {
      if (!vgpu) return;
      if (hasMask && gpuKind !== maskKind()) await refresh3DLabels();
      if (vgpu && vgpu.setLabelPalette && window.__viewerLabelPalette) vgpu.setLabelPalette(window.__viewerLabelPalette());
    }
    window.__viewerVolumePaletteChanged = () => { sync3DColors().catch(() => {}); };
    // label -> color group, for app.js to carry the current label across a mode switch
    window.__viewerVolumeGroupOf = (l) => groupOfLabel(l | 0);
    window.__viewerVolumeNextLabel = () => Math.max(1, labelGroups.length);   // max label + 1
    // the cell labels the whole volume holds (every one has a color group), so
    // sequential coloring spreads them all, not just this slice's
    window.__viewerVolumeLabels = () => {
      if (!window.__viewerVolumeActive || !window.__viewerVolumeActive()) return null;
      const out = [];
      for (let l = 1; l < labelGroups.length; l++) if (labelGroups[l] > 0) out.push(l);
      return out;
    };

    // reload the mask whenever the 2D image (re)loads (axis switch). Skipped during
    // the initial restore, which loads image+mask together in lockstep.
    let _restoring = true;
    // After an axis switch the slice has new dimensions, and the per-name saved
    // state can carry the old axis's pan and zoom: re-home (fit and center) once
    // the new image is in.
    let rehomeOnReady = false;
    // The image that the page opens with, or gets for another axis, would cover a slice
    // that is shown before it. So slices wait until it is there, has failed, is
    // replaced by the image of yet another axis, or takes too long.
    let imageDone, endWait = null, imageSlice;           // (imageSlice: the slice it holds)
    function imageIsDone() {
      if (endWait) endWait();
      endWait = null;
    }
    function awaitImage(z) {
      imageIsDone();
      imageSlice = z;
      imageDone = new Promise((res) => { endWait = res; });
    }
    awaitImage(shownSlice);
    if (window.__viewerImagePending === false) imageIsDone();
    // False from the choice of an axis until a slice along it is on screen: until then
    // the picture is still the one of the old axis, and nothing may be edited on it.
    let sliceThere = window.__viewerImagePending === false;
    window.__viewerSliceMissing = () => mode !== "3d" && !sliceThere;
    // An image that fails is loaded once more. If that fails too, the next choice of a
    // slice or of the axis tries again.
    let imageFailed = false, retried = false;
    window.__onViewerImageFailed = () => {
      const seq = axisSeq;
      if (!sliceThere && !retried) {
        retried = true;
        setTimeout(() => { if (seq === axisSeq && !sliceThere) openAxisImage(); }, 500);
        return;
      }
      imageFailed = !sliceThere;
      imageIsDone();
      if (imageFailed) showStatus("The slice for this axis did not load: choose a slice to try again", ERROR_MS);
    };
    function openAxisImage() {
      if (typeof window.__viewer_reinitialize !== "function") return;
      const dim = sliceDims(curAxis);
      imageFailed = false;
      rehomeOnReady = true;
      window.__viewer_reinitialize({
        width: dim.width, height: dim.height, imageUrl: sliceUrl(imageSlice, curAxis) + "&t=" + Date.now(),
        imageName: (cfg.imageName || "volume") + " [" + AXES[curAxis] + "]",
        isVolume: true, hasVolumeMask: hasMask, volumeDepth: depthOf(curAxis),
        volumeShape: vshape, currentSlice: imageSlice, sessionId: cfg.sessionId,
        directoryEntries: [], directoryIndex: null,
        hasPrev: false, hasNext: false,
      });
      // mask reloads via __onViewerImageReady once the new image is decoded
    }
    window.__onViewerImageReady = function () {
      const late = !endWait;                            // it covered a slice that did not wait for it
      imageIsDone();
      shownSlice = imageSlice;
      sliceThere = true;
      if (rehomeOnReady) {
        rehomeOnReady = false;
        if (typeof window.__viewerOnEnter2D === "function") { try { window.__viewerOnEnter2D(); } catch (e) {} }
      }
      if (hasMask && (late || !_restoring)) updateMaskSlice();
      if (late) showSlice(slice);
    };

    // Edits persist via __onViewerStroke (which writes LABELS to the volume).
    // maskValues holds group IDs, so we must NOT post it back as labels.
    async function persistIfEdited() { window.__viewerMaskEdited = false; }

    // Slices at full (16-bit) precision, kept for a while and read ahead in the
    // direction of travel. A slice's intensities never change within a session.
    const SLICE_CACHE_BYTES = 256e6, READ_AHEAD = 3;
    const sliceCache = new Map();                       // "axis:z" -> promise of the values or null, oldest first
    const sliceUrl = (z, axis) => "/api/volume_slice/" + encodeURIComponent(cfg.sessionId) +
                                  "?z=" + z + "&axis=" + axis;
    function rawSlice(z, axis) {
      if (!window.__viewerFetchRawU16) return Promise.resolve(null);
      const key = axis + ":" + z;
      let p = sliceCache.get(key);
      if (p) sliceCache.delete(key);                    // re-inserted below as the newest
      else {
        p = window.__viewerFetchRawU16(sliceUrl(z, axis));
        p.then((raw) => { if (!raw && sliceCache.get(key) === p) sliceCache.delete(key); });   // failed: try again next time
      }
      sliceCache.set(key, p);
      const dim = sliceDims(axis);
      const keep = Math.max(2 * READ_AHEAD + 2, Math.floor(SLICE_CACHE_BYTES / (2 * dim.width * dim.height)));
      while (sliceCache.size > keep) sliceCache.delete(sliceCache.keys().next().value);
      return p;
    }

    // scrub within the current axis (dimensions unchanged → cheap image swap).
    // One slice loads at a time, every loaded slice is shown, and the next one is
    // whichever was asked for last, so a fast drag skips slices but keeps moving.
    // (Discarding a slice because a newer one had been asked for meant that nothing
    // was drawn until the drag stopped.) After PATIENCE_MS the next one no longer waits for
    // it, as a request may never get an answer; it is still shown if it comes first.
    // Resolves once the last one asked for is shown.
    const PATIENCE_MS = 3000;
    let wanted = null, pump = null, axisSeq = 0, loadSeq = 0, shownSeq = 0, saveTimer = 0, moveOn = () => {};
    function saveVolStateNow() {
      clearTimeout(saveTimer);
      saveTimer = 0;
      saveVolState();
    }
    window.addEventListener("pagehide", () => { if (saveTimer) saveVolStateNow(); });
    function showSlice(z) {
      z = Math.max(0, Math.min(depthOf(curAxis) - 1, z | 0));
      slice = z;
      slider.value = String(z);
      paintLabel();
      if (!saveTimer) saveTimer = setTimeout(saveVolStateNow, 250);
      wanted = z;
      moveOn();
      if (imageFailed) {
        retried = false;
        awaitImage(imageSlice);
        openAxisImage();
      }
      if (!pump) pump = pumpSlices().finally(() => { pump = null; });
      return pump;
    }
    async function pumpSlices() {
      await persistIfEdited();
      while (wanted !== null) {
        const z = wanted, axis = curAxis, seq = axisSeq, before = shownSlice;
        wanted = null;
        const start = performance.now();
        let timer;
        const overtaken = new Promise((res) => {
          moveOn = () => {
            if (wanted === null || performance.now() - start < PATIENCE_MS) return;
            sliceCache.delete(axis + ":" + z);          // (asked for again, it is requested again)
            imageIsDone();
            res();
          };
          timer = setTimeout(moveOn, PATIENCE_MS + 10);
        });
        try { await Promise.race([loadSlice(z, axis, seq), overtaken]); } catch (e) { console.warn("[viewer] slice", z, "failed:", e); }
        clearTimeout(timer);
        moveOn = () => {};
        if (wanted === null && seq === axisSeq && shownSlice !== z && sliceThere) {
          showStatus(`Slice ${z + 1} did not load: slice ${shownSlice + 1} is still shown`, ERROR_MS);
          continue;
        }
        // let the browser paint this slice and handle input before the next one
        if (!document.hidden) await new Promise((res) => { requestAnimationFrame(res); setTimeout(res, 50); });
        if (wanted === null && seq === axisSeq) {       // caught up: read ahead
          const dir = z < before ? -1 : 1;
          for (let k = 1; k <= READ_AHEAD; k++) {
            const n = z + dir * k;
            if (n >= 0 && n < depthOf(axis)) rawSlice(n, axis);
          }
        }
      }
    }
    // Load the slice and its mask in parallel, then apply both in one synchronous
    // block so the frame never shows a new image over the old mask.
    async function loadSlice(z, axis, seq) {
      const id = ++loadSeq, kind = maskKind(), known = maskSeq, withMask = hasMask;
      const dropped = () => seq !== axisSeq || id < shownSeq;     // another axis, or a later one is shown
      const rawReady = rawSlice(z, axis);
      let maskReady = Promise.resolve(null);
      if (withMask) {
        if (labelGroups.length <= 1) await fetchNColorMap();
        maskReady = fetchMaskSlice(z, axis, kind).catch(() => null);
      }
      const [raw, mask] = await Promise.all([rawReady, maskReady, imageDone]);
      await window.__viewerStrokeEnd();
      if (dropped() || imageFailed) return;
      // no answer about the labels: keep the slice on screen, and do not show this one without them
      if (withMask && !mask) {
        if (window.__viewerCheckSession) window.__viewerCheckSession(sliceUrl(z, axis));
        return;
      }
      const fits = () => withMask && kind === maskKind();
      if (!window.__viewerSetSliceRaw(raw, fits())) {
        // no 16-bit values: the 8-bit PNG
        const url = sliceUrl(z, axis) + "&t=" + Date.now();
        const img = new Image();
        await new Promise((res) => { img.onload = res; img.onerror = res; img.src = url; });
        await window.__viewerStrokeEnd();
        if (dropped()) return;
        if (!img.naturalWidth) {                        // failed to load: don't draw a broken image;
          if (window.__viewerCheckSession) window.__viewerCheckSession(url);   // lost session -> reload banner
          return;
        }
        window.__viewerSetSliceImageEl(img, raw);
      }
      shownSlice = z;
      sliceThere = true;
      shownSeq = id;
      if (fits()) {
        if (mask.labels) applyNColorPalette();
        window.__viewerSetMaskSlice(mask.labels);
      }
      // the mode or the labels changed mid-scrub: fetch them again
      if (hasMask && (!fits() || known !== maskSeq)) updateMaskSlice();
    }
    slider.addEventListener("input", () => showSlice(parseInt(slider.value, 10)));
    if (sliceInput) {
      // typed in the handle (1-based)
      sliceInput.addEventListener("change", () => {
        const v = parseInt(sliceInput.value, 10);
        if (Number.isFinite(v)) showSlice(v - 1); else paintLabel();
      });
      if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
        ViewerUI.attachNumberInputStepper(sliceInput, (d) => showSlice(slice + (d > 0 ? 1 : -1)));
      }
    }

    // ── 2D / 3D brush ────────────────────────────────────────────────────────
    // 2D brush = paint the current slice only. 3D brush = extrude the stroke into
    // a true ball across neighbouring slices (server paint_sphere, radius R).
    let brushDim = 2;
    // ncolor mode: a stroke paints the SELECTED COLOUR (group) and merges into
    // adjacent cells of the same colour — it is never a separate new cell that
    // gets recoloured. maskValues already hold group IDs, so the value app.js
    // just painted (`after[0]`) IS the chosen group; 0 = erase. In shuffled or
    // sequential mode maskValues hold cell labels, so `after[0]` is the label.
    window.__onViewerStroke = function (indices, after) {
      if (!indices || !indices.length) return;
      const dim = sliceDims(curAxis);
      const fp = new Uint8Array((dim.width | 0) * (dim.height | 0));
      for (let i = 0; i < indices.length; i++) fp[indices[i]] = 1;
      const value = (after && after.length) ? (after[0] | 0) : 0;   // chosen color or label; 0 = erase
      const radius = (brushDim === 3 && window.__viewerBrushRadius) ? window.__viewerBrushRadius() : 0;
      sendEdit("paint_sphere", "?z=" + shownSlice + "&axis=" + curAxis + "&radius=" + radius + "&" + paintQuery(value),
               { headers: { "content-type": "application/octet-stream" }, body: fp.buffer }, "Stroke not saved");
    };

    // fetch, with an error that says why when there is no good reply: in the server's
    // words when it gave some.
    async function request(url, init) {
      const r = await fetch(url, init).catch(() => { throw new Error("no answer from the viewer server"); });
      if (r.ok) return r;
      const j = await r.json().catch(() => ({}));
      throw Object.assign(new Error((typeof j.detail === "string" && j.detail) || j.error || "HTTP " + r.status), { status: r.status });
    }
    // POST to this session. Returns the reply, or null after telling the user what failed.
    async function post(path, query, init, failed) {
      try {
        const r = await request("/api/" + path + "/" + encodeURIComponent(cfg.sessionId) + query, { method: "POST", ...init });
        return await r.json();
      } catch (e) {
        showStatus(failed + ": " + e.message, ERROR_MS);
        return null;
      }
    }
    // (the image tells the server which mask is meant, if it has opened another one)
    const IMAGE = "image=" + encodeURIComponent(cfg.imagePath || "");
    // Edits and segmentations go to the server, which owns the labels, one at a time and in
    // the order they were made: an undo must not arrive before the stroke it takes back.
    // Then the view shows the labels the server has: the edited ones, or after a refused
    // edit the ones before it, so that a stroke which was not saved does not stay there.
    // `send` resolves to the reply, to null if it failed, or to nothing if there was
    // nothing to edit.
    let queue = Promise.resolve(), waiting = 0, labelsOld = false;
    function enqueue(send) {
      waiting += 1;
      const reply = queue.then(send);
      queue = reply.catch(() => null).then(edited).catch(console.error);
      return queue.then(showEdited).then(() => reply);
    }
    let lastEdit = queue, editsWaiting = 0;
    function enqueueEdit(send) {
      editsWaiting += 1;
      const shown = enqueue(() => send().finally(() => { editsWaiting -= 1; }));
      lastEdit = queue;
      return shown;
    }
    function sendEdit(path, query, init, failed) {
      return enqueueEdit(() => post(path, query + (query ? "&" : "?") + IMAGE, init, failed));
    }
    // Awaited before another image opens. A segmentation still running is then dropped, but
    // the edits made after it wait for it, so the page says what it is waiting for.
    window.__viewerVolumeEditsSent = async () => {
      const done = lastEdit;
      const segmenting = waiting > editsWaiting ? "the segmentation and " : "";
      const text = `The next image opens when ${segmenting}your edits are done`;
      const timer = setTimeout(() => showStatus(text, 2 ** 31 - 1), 300);   // (most edits take less)
      await done;
      clearTimeout(timer);
      if (statusEl.textContent === text) showStatus(text, 0);
    };
    function edited(j) {
      waiting -= 1;
      if (j === undefined) return;
      clearTimeout(saveCheck);
      saveCheck = setTimeout(checkSaved, 2000);
      if (j) {
        if (j.changed !== false) hasMask = true;
        window.__viewerMaskEdited = false;
        showEditStatus(j);
      }
      if (!j || j.changed !== false) labelsOld = true;
    }
    async function showEdited() {
      if (waiting) return;                              // (once, after the last of them)
      if (labelsOld) { labelsOld = false; await labelsChanged(); }
    }
    // The labels that came for a view are without the edits made since: load them after those.
    function loadAfterEdits() {
      labelsOld = true;
      return showEdited();
    }
    // The server writes its labels a moment after the last edit, so the reply to that one
    // cannot say whether it worked. Ask once edits have settled.
    const SAVE_URL = "/api/save_mask/" + encodeURIComponent(cfg.sessionId) + "?" + IMAGE;
    let saveCheck = 0;
    async function checkSaved() {
      try {
        await request(SAVE_URL + "&pending=1", { method: "POST" });
        showSaveError(null);
      } catch (e) {                                     // (404, 409: the server no longer has this stack open)
        if (e.status !== 404 && e.status !== 409) showSaveError(e.message);
      }
    }
    // The Save button: everything done before it is in the file.
    async function save() {
      await queue;
      clearTimeout(saveCheck);
      window.ViewerLabelFile.save({ image: cfg.imageName, url: SAVE_URL, again: save });
    }
    window.__viewerVolumeSave = save;
    // Edits still on their way over a slow connection would be lost with the page.
    window.addEventListener("beforeunload", (e) => { if (editsWaiting) e.preventDefault(); });
    // The server could not write its labels to their file (a full disk, a read-only
    // folder). The notice stays up until a save works. The labels can also be those of the
    // stack at `path`, which was open before: they come back when it is opened again.
    function showSaveError(text, path) {
      if (!text) window.ViewerLabelFile.settled();
      else if (!path) window.ViewerLabelFile.failed({ image: cfg.imageName, again: save }, text);
      else {
        window.ViewerLabelFile.failed({
          image: path.split(/[\\/]/).pop(), label: "Open it", again: () => window.ViewerFileNav.openImageByPath(path),
        }, text);
      }
    }
    // The labels changed on the server (an edit, an undo, or a redo): bring the
    // colors, the slice, the 3D view, and the undo buttons in line.
    async function labelsChanged() {
      await fetchNColorMap();
      await Promise.all([updateMaskSlice(), refresh3DLabels()]);
    }

    // ----- server-owned undo / redo (the mask volume is the source of truth) -----
    let srvCanUndo = false, srvCanRedo = false;
    function showEditStatus({ canUndo, canRedo, saveError, saveErrorPath }) {
      srvCanUndo = !!canUndo; srvCanRedo = !!canRedo;
      if (window.__viewerUpdateHistory) window.__viewerUpdateHistory();
      showSaveError(saveError, saveErrorPath);
    }
    window.__viewerVolumeActive = () => true;            // (also before there is a mask)
    window.__viewerVolumeCanUndo = () => srvCanUndo;
    window.__viewerVolumeCanRedo = () => srvCanRedo;
    window.__viewerVolumeUndo = () => sendEdit("undo", "", {}, "Undo failed");
    window.__viewerVolumeRedo = () => sendEdit("redo", "", {}, "Redo failed");
    // Clear the labels of the whole stack, if `agreed` says so when it is told what the server
    // would remove. That is asked in turn too: a stroke still on its way is one of them.
    window.__viewerVolumeClear = (agreed) => enqueueEdit(async () => {
      const failed = "Masks not cleared";
      const found = await post("clear_mask", "?check=1&" + IMAGE, {}, failed);
      if (!found) return null;
      if (!found.cells) showStatus("There are no masks to clear", 1800);
      if (!found.cells || !(await agreed(found))) return undefined;
      return post("clear_mask", "?" + IMAGE, {}, failed);
    });

    // ----- Segment: works on the slice on screen, and the server keeps its cells -----
    // (names the file too: app.js no longer knows it after an axis switch, and the label that
    // is chosen, so that no new cell gets it and later strokes with it stay a cell of their own)
    window.__viewerVolumeSlice = () => ({
      image_path: cfg.imagePath || "", volumeSlice: mode === "3d" ? slice : shownSlice, volumeAxis: curAxis,
      ...(nColorOn() ? {} : { currentLabel: window.__viewerCurrentLabel() }),
    });
    window.__viewerVolumeSegment = enqueue;

    // ----- 3D colour picker + 3D fill (whole-cell merge / delete) -----
    let pickedLabel = 0;     // the cell identity captured by the picker → merge target for fill
    window.__viewerVolumePick = function (wx, wy) {
      if (!cfg.isVolume || !hasMask) return false;
      const y = Math.floor(wy), x = Math.floor(wx);
      fetch("/api/label_at/" + encodeURIComponent(cfg.sessionId) +
            "?z=" + shownSlice + "&axis=" + curAxis + "&y=" + y + "&x=" + x)
        .then((r) => r.json()).then((j) => {
          pickedLabel = j.label | 0;                       // remember the cell to merge into
          if (!window.__viewerSetCurrentColor) return;
          if (!nColorOn()) window.__viewerSetCurrentColor(j.label | 0);   // labels mode: the cell itself
          else if (j.group > 0) window.__viewerSetCurrentColor(j.group);
        }).catch(() => {});
      return true;
    };
    window.__viewerVolumeFill = function (wx, wy) {
      if (!cfg.isVolume || !hasMask) return false;
      const y = Math.floor(wy), x = Math.floor(wx);
      // erase OR the zero-marker (currentLabel 0) → delete; a picked cell →
      // identity-merge; otherwise fill with the current colour.
      const group = (window.__viewerCurrentLabel ? window.__viewerCurrentLabel() : 0) | 0;
      const erasing = !!(window.__viewerEraseActive && window.__viewerEraseActive()) || group <= 0;
      // labels mode: the current value IS a cell label, so the fill merges into it
      const q = erasing ? "&erase=1"
              : (!nColorOn() ? "&target=" + group
              : (pickedLabel ? "&target=" + pickedLabel : "&group=" + group));
      sendEdit("fill_cell", "?z=" + shownSlice + "&axis=" + curAxis + "&y=" + y + "&x=" + x + q, {}, "Fill not saved");
      return true;
    };

    // Re-upload the 3D view's labels from the server, in place: the same view and
    // camera, with no blank frame and no second copy of the volume. While slices are
    // shown the labels are only marked out of date, and show3D brings them up to date.
    let labelSeq = 0;
    async function refresh3DLabels() {
      mask3dStale = true;
      const seq = ++labelSeq, sent = queue;   // a reply older than the latest change is dropped
      if (mode !== "3d" || !vgpu) return;
      const limit = vgpu.device.limits.maxTextureDimension3D;
      try {
        let kind, r, buf;
        do {                            // (again if the coloring mode switched mid-fetch)
          kind = maskKind();
          r = await request(volumeUrl("ncolor_volume", kind, limit));
          buf = await r.arrayBuffer();
        } while (kind !== maskKind());
        while (vgpu && vgpu.isPainting()) await new Promise((later) => { setTimeout(later, 50); });
        if (!vgpu || seq !== labelSeq) return;
        if (queue !== sent) { await loadAfterEdits(); return; }
        vgpu.updateLabels(labelArray(r.headers.get("X-Mask-Dtype"), buf));
        gpuKind = kind;
        mask3dStale = false;
      } catch (e) {                     // (tried again when 3D opens; a refused edit says more)
        if (hasMask && !messageUp) showStatus("The 3D view shows old labels: " + e.message, ERROR_MS);
      }
    }

    // ----- 3D-view picker / fill: click the cell under the cursor on the render --
    // The 3D canvas computes a world pick-ray; the server marches the label volume
    // (same math as the shader) to find the hit cell, then we pick or fill it.
    window.__viewerVolume3DPick = async function (ray, toolMode) {
      if (!cfg.isVolume || !hasMask || !ray) return;
      // no 3D fill/erase on labels you cannot see (picking a color is fine)
      if (toolMode !== "picker" && window.__viewerLabelsVisible && !window.__viewerLabelsVisible()) return;
      const init = { headers: { "content-type": "application/json" }, body: JSON.stringify(ray) };
      if (toolMode === "picker") {
        await queue;                                    // (pick among the labels as they are after those)
        const hit = await post("pick_ray", "", init, "Nothing picked");
        if (!hit) return;
        const label = hit.label | 0;
        // empty space → pick the ZERO marker (currentLabel 0) so the next stroke/
        // fill deletes; a cell → pick its colour.
        pickedLabel = label;
        if (window.__viewerSetCurrentColor) window.__viewerSetCurrentColor(label ? (nColorOn() ? (hit.group | 0) : label) : 0);
        return;
      }
      // fill: erase OR the zero-marker (currentLabel 0) → delete; a picked cell →
      // identity-merge; otherwise the current colour. Fills the CONNECTED COMPONENT
      // under the cursor (one ray call → server picks voxel + fills contiguous region).
      const group = (window.__viewerCurrentLabel ? window.__viewerCurrentLabel() : 0) | 0;
      const erasing = !!(window.__viewerEraseActive && window.__viewerEraseActive()) || group <= 0;
      const q = erasing ? "?erase=1"
              : (!nColorOn() ? "?target=" + group
              : (pickedLabel ? "?target=" + pickedLabel : "?group=" + group));
      await enqueueEdit(async () => {
        const hit = await post("pick_ray", "", init, "Fill not saved");
        if (hit && !hit.label) return undefined;        // fill/erase on empty → nothing to fill
        return hit && post("fill_ray", q + "&" + IMAGE, init, "Fill not saved");
      });
    };

    // ----- 3D-view brush: paint balls on the render (draw / erase tools) -----
    // The renderer previews and stamps the stroke locally; on release it lands
    // here and is committed on the server (one undo step).
    function paint3DStroke(centers, value) {
      if (!cfg.isVolume || !centers.length) return;
      const radius = window.__viewerBrushRadius ? window.__viewerBrushRadius() : 3;
      const snap = !!(window.__viewerBrushSnap && window.__viewerBrushSnap());
      sendEdit("paint_balls", "?" + paintQuery(value) + "&radius=" + radius + "&snap=" + (snap ? 1 : 0),
               { headers: { "content-type": "application/json" }, body: JSON.stringify({ centers }) }, "Stroke not saved");
    }
    function attach3DBrush(g) {
      if (!g || !g.setBrushHandler) return;
      g.setBrushHandler({
        // no painting on labels you cannot see (as in 2D)
        active: () => !(window.__viewerLabelsVisible && !window.__viewerLabelsVisible()),
        radius: () => (window.__viewerBrushRadius ? window.__viewerBrushRadius() : 3),
        snap: () => !!(window.__viewerBrushSnap && window.__viewerBrushSnap()),
        value: (tool) => {
          if (!g.showLabels) g.setShowLabels(true);      // (a volume opened without labels)
          if (tool === "erase") return 0;
          const grp = window.__viewerCurrentLabel ? (window.__viewerCurrentLabel() | 0) : 0;
          return grp > 0 ? grp : 0;                      // the zero marker erases, as in 2D
        },
        onStroke: (centers, value) => paint3DStroke(centers, value),
      });
    }

    function setBrushDim(d) {
      brushDim = d | 0;
      if (brushDimRow) brushDimRow.querySelectorAll("[data-brush]").forEach((x) =>
        setSegActive(x, parseInt(x.getAttribute("data-brush"), 10) === brushDim));
    }
    const brushDimRow = document.getElementById("brushDimRow");
    if (brushDimRow) {
      // (on a 2D image the 3D segment stays disabled: its brush is always 2D)
      brushDimRow.querySelectorAll("[data-brush]").forEach((b) => {
        b.disabled = false;
        b.addEventListener("click", () => setBrushDim(parseInt(b.getAttribute("data-brush"), 10)));
      });
    }

    // switch slicing axis: dimensions change, so reinit the 2D view
    async function setAxis(a) {
      a = a | 0;
      if (a === curAxis) {
        if (imageFailed) showSlice(slice);
        return;
      }
      await persistIfEdited();
      await window.__viewerStrokeEnd();
      wanted = null;
      curAxis = a;
      sliceThere = retried = false;
      axisSeq += 1;                                     // a slice of the old axis that still loads is dropped
      const dep = depthOf(a);
      slice = shownSlice = firstSlice(a);
      slider.max = String(Math.max(0, dep - 1));
      slider.value = String(slice);
      paintLabel();
      if (axisRow) axisRow.querySelectorAll("[data-axis]").forEach((x) =>
        setSegActive(x, parseInt(x.getAttribute("data-axis"), 10) === a));
      paintSliceIcon(a);
      awaitImage(slice);
      openAxisImage();
      saveVolState();
    }
    if (axisRow) {
      axisRow.querySelectorAll("[data-axis]").forEach((b) =>
        b.addEventListener("click", () => setAxis(parseInt(b.getAttribute("data-axis"), 10))));
    }

    // keys: H = home (reset 3D camera) in 3D; arrows scrub in 2D.
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target;
      if (t && (t.isContentEditable ||
          (t.closest && t.closest('input, textarea, select, [contenteditable="true"]')))) {
        return;
      }
      if (mode === "3d") {
        if ((e.key === "h" || e.key === "H") && vgpu) { e.preventDefault(); vgpu.resetView(); }
        else if ((e.key === "f" || e.key === "F") && vgpu && vgpu.setFpsCap) {
          e.preventDefault();                                            // cycle fps cap: off -> 60 -> 30 -> off
          const nextCap = { 0: 60, 60: 30, 30: 0 };
          const cap = vgpu.setFpsCap(nextCap[vgpu.getFpsCap()] ?? 60);
          showStatus(cap ? "fps cap: " + cap + " (quieter GPU)" : "fps cap: off (uncapped)", 1800);
        }
        return;
      }
      let d = 0;
      if (e.key === "ArrowRight" || e.key === "ArrowUp") d = 1;
      else if (e.key === "ArrowLeft" || e.key === "ArrowDown") d = -1;
      if (!d) return;
      e.preventDefault();
      showSlice(slice + d);
    });

    // ── 3D volume view (WebGPU) ─────────────────────────────────────────────
    const hasWebGPU = !!(navigator.gpu && window.VolumeGPU && window.decodeBundle);
    if (!hasWebGPU) { btn3d.disabled = true; btn3d.title = "WebGPU not available in this browser"; }

    // Binary volume (GET /api/volume_raw): float16 intensity already normalized
    // on the server, then the label volume. Uploads to the GPU as-is (~20x faster
    // than the JSON bundle's gzip + base64 + per-voxel normalize).
    function labelArray(dtype, buf, offset = 0, n) {
      const C = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array }[dtype] || Uint8Array;
      if (n == null) n = (buf.byteLength - offset) / C.BYTES_PER_ELEMENT;
      return offset % C.BYTES_PER_ELEMENT ? new C(buf.slice(offset), 0, n) : new C(buf, offset, n);
    }
    // `limit`: the most voxels per axis the view's device holds. The server keeps every
    // k-th voxel of a longer axis.
    const volumeUrl = (path, kind, limit) =>
      "/api/" + path + "/" + encodeURIComponent(cfg.sessionId) + "?kind=" + kind + "&limit=" + limit;
    async function fetchVolumeRaw(kind, limit) {
      const r = await request(volumeUrl("volume_raw", kind, limit));
      const buf = await r.arrayBuffer();
      const [W, H, D] = r.headers.get("X-Shape").split(",").map(Number), N = W * H * D;
      const decoded = { meta: { dim: 3, axes: ["t", "y", "x"], depth: vshape[0], height: vshape[1], width: vshape[2] },
                        step: r.headers.get("X-Step").split(",").map(Number),
                        steps: [], trajectories: null, image: null, mask: null,
                        imageF16: { data: new Uint16Array(buf, 0, N), shape: [D, H, W] } };
      const vr = r.headers.get("X-Value-Range");
      if (vr) decoded.valueRange = vr.split(",").map(Number);   // data units -> texture units
      const md = r.headers.get("X-Mask-Dtype");
      const C = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array }[md];
      if (C) {   // typed views need an aligned offset; copy the tail if it isn't
        const off = 2 * N;
        decoded.mask = { data: off % C.BYTES_PER_ELEMENT ? new C(buf.slice(off), 0, N) : new C(buf, off, N), shape: [D, H, W] };
      }
      return decoded;
    }

    async function ensureVolume() {
      if (vgpu) return vgpu;
      if (loading) return loading;
      loading = (async () => {
        const t0 = performance.now();
        const kind = maskKind();
        mask3dStale = false;                     // (an edit during the load sets it again)
        let tData = t0;
        const load = (limit) => fetchVolumeRaw(kind, limit).finally(() => { tData = performance.now(); });
        vgpu = await window.VolumeGPU.create(vcanvas, load, {
          shaderUrl: "/static/js/raymarch.wgsl",
          computeUrl: "/static/js/raymarch_compute.wgsl",
          blitUrl: "/static/js/blit.wgsl",
          overlayShaderUrl: "/static/js/overlay.wgsl",
          // Whine A/B: ?canvas=sdr -> plain 8-bit sRGB surface instead of 16F HDR.
          sdrCanvas: (new URLSearchParams(location.search).get("canvas") === "sdr"),
          mode: curProj,
          renderMode: "compute",   // (the faster march; setRenderMode compares the two)
          colormap: currentImageColormap(),
          gamma: currentGamma(),
          density: activeDensity(),
          invert: !!(window.__viewerGetInvert && window.__viewerGetInvert()),
          facesMix: curFacesMix,
          classify: curClassify,
          amipPower: qFromBlock(curAmipBlock),
          amipSelfDim: curAmipSelf,
          amipDepth: curAmipDepth,
          depthCue: curDepthCue,
          scale: [1, voxelY / voxelX, curZStep],
          levelFrames: curLevel,
          fadeZEnds: curFadeZ,
          window: window.__viewerGetWindow ? window.__viewerGetWindow() : null,   // 2D histogram bounds
          // Inherit the current (persisted) HDR toggle state so the volume opens
          // lifted if HDR is on. Gate on `available` too so we don't lift before
          // the display-capability probe has resolved.
          hdr: !!(window.OcdHdrUI && window.OcdHdrUI.enabled && window.OcdHdrUI.available && !window.OcdHdrUI.light),
          gain: (window.OcdHdrUI && window.OcdHdrUI.gain) || 1,
          transparent: !!(window.OcdHdrUI && window.OcdHdrUI.transparent),   // transparent low end
          onLost: () => deviceLost(),
          onCameraChange: () => { if (vgpu) camState = vgpu.getCamera(); saveVolState(); },
          onFps: (fps, scale) => showFps(fps, scale),
          labelPalette: window.__viewerLabelPalette ? window.__viewerLabelPalette() : null,
        });
        if (!vgpu) throw new Error("no graphics device");
        gpuKind = vgpu.decoded.mask ? kind : null;
        vgpu.setOverlay("axes", false);
        attach3DBrush(vgpu);                                       // draw / erase paint on the render
        if (camState && vgpu.setCamera) vgpu.setCamera(camState);   // restore saved rotation/zoom
        // labels as opaque as the label alpha slider says (as in 2D)
        if (window.__viewerGetMaskOpacity && vgpu.setLabelOpacity) vgpu.setLabelOpacity(window.__viewerGetMaskOpacity());
        // the image hidden or shown as the panel's eye says (as in 2D)
        if (window.__viewerGetImageVisible && vgpu.setImageVisible) vgpu.setImageVisible(window.__viewerGetImageVisible());
        // the theme's backdrop: on a light one the image is drawn dark on light
        if (window.__viewerIsLightTheme && vgpu.setOnLight) vgpu.setOnLight(window.__viewerIsLightTheme());
        window.__volumeGPU = vgpu;
        // how long 3D took to appear, shown briefly in the status readout, and longer what
        // it leaves out of a volume too long for the device's textures
        const { size, NX, NY, NZ } = vgpu;
        const less = [NX, NY, NZ].flatMap((n, a) => (n < size[a] ? [`${n} of ${size[a]} voxels along ${"XYZ"[a]}`] : []));
        vgpu.device.queue.onSubmittedWorkDone().then(() => {
          const t = performance.now();
          window.__volume3dLoadMs = { total: t - t0, data: tData - t0, gpu: t - tData };
          showStatus(`3D ready in ${Math.round(t - t0)} ms  (data ${Math.round(tData - t0)}, GPU ${Math.round(t - tData)})`
            + (less.length ? `, at reduced resolution: ${less.join(", ")}` : ""), less.length ? ERROR_MS : 2500);
        });
        applyLabelVisibilityToGpu();   // respect the current label style (e.g. hidden) on creation
        if (spinToggle && spinToggle.checked) { vgpu.setSpinAxis(curSpinAxis); vgpu.setSpin(true); }   // (after a lost device)
        if (gpuKind && gpuKind !== maskKind()) setTimeout(() => sync3DColors().catch(() => {}), 0);   // mode switched mid-load
        return vgpu;
      })();
      try {
        return await loading;
      } catch (e) {
        console.error("[volume-mode] failed to load 3D view", e);
        showStatus("The 3D view failed to load: " + e.message, ERROR_MS);
        loading = null;
        return null;
      }
    }

    // Draw the volume with the server's current labels, or go back to the slices when
    // there is no 3D view (ensureVolume has said why; the 3D button tries again).
    // Returns whether 3D is shown.
    async function show3D() {
      const g = await ensureVolume();
      if (!g) { if (mode === "3d") await setMode("2d"); return false; }
      applyLabelVisibilityToGpu();
      g.render();
      if (mask3dStale) await refresh3DLabels();
      return true;
    }

    // The graphics device is gone, and the view with it. Build a new one with the same
    // camera, unless one was lost only seconds ago: a new view does not help then.
    let lostAt = -Infinity;
    async function deviceLost() {
      const again = performance.now() - lostAt < 10000;
      lostAt = performance.now();
      if (vgpu) { camState = vgpu.getCamera(); vgpu.destroy(); }
      vgpu = null; window.__volumeGPU = null; loading = null;
      if (mode !== "3d") return;                         // (built when 3D opens again)
      if (!again) { await show3D(); return; }
      showStatus("The 3D view closed: the graphics device was lost twice", ERROR_MS);
      await setMode("2d");
    }

    async function setMode(next) {
      await persistIfEdited();
      const is3d = next === "3d";
      // Per-view label-style memory: remember the style of the view we're leaving,
      // restore the one we're entering. 3D only sensibly shows solid/hidden labels,
      // so it defaults to 'solid'; 2D keeps whatever style you last used there.
      const curStyle = window.__viewerMaskDisplayMode ? window.__viewerMaskDisplayMode() : null;
      if (curStyle) { if (mode === "3d") saved3dMode = curStyle; else saved2dMode = curStyle; }
      mode = next;
      setSegActive(btn2d, !is3d);
      setSegActive(btn3d, is3d);
      canvas2d.style.visibility = is3d ? "hidden" : "";
      if (brush) brush.style.visibility = is3d ? "hidden" : "";
      vcanvas.hidden = !is3d;
      sliceBar.hidden = is3d;
      if (axisRow) axisRow.hidden = is3d;               // axis picker is a 2D control
      if (projRow) projRow.hidden = !is3d;
      syncDensityRow();
      setStyleButtonsFor3D(is3d);
      // 3D → solid (or the remembered 3D style); 2D → the remembered 2D style.
      if (window.__viewerSetMaskDisplayMode) {
        window.__viewerSetMaskDisplayMode(is3d ? (saved3dMode || "solid") : (saved2dMode || "outline"));
      }
      if (!is3d) {
        if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider("sliceSlider");   // (measured 0 while hidden)
        if (typeof window.__viewerOnEnter2D === "function") { try { window.__viewerOnEnter2D(); } catch (e) {} }
      }
      if (is3d) await show3D();
      saveVolState();
    }

    // Label style in 3D: only "solid" (filled labels) and "hidden" (null) apply —
    // outline-based modes don't translate to the volume render, so grey them out.
    function setStyleButtonsFor3D(is3d) {
      document.querySelectorAll('#maskStyleToggle [data-mask-style]').forEach((b) => {
        const m = b.getAttribute("data-mask-style");
        const off = is3d && (m === "outlined" || m === "outline");
        b.disabled = off;
        b.classList.toggle("is-disabled", off);
        b.style.opacity = off ? "0.3" : "";
        b.style.pointerEvents = off ? "none" : "";
      });
    }
    function applyLabelVisibilityToGpu() {
      if (!vgpu || typeof vgpu.setShowLabels !== "function") return;
      const m = window.__viewerMaskDisplayMode ? window.__viewerMaskDisplayMode() : "solid";
      vgpu.setShowLabels(m === "hidden" ? 0 : 1);     // null selector turns labels off in 3D
    }
    // app.js calls this whenever the label-style slider changes → record the
    // style for the CURRENT view and persist it.
    window.__viewerVolumeOnMaskStyle = function () {
      const s = window.__viewerMaskDisplayMode ? window.__viewerMaskDisplayMode() : null;
      if (s) { if (mode === "3d") saved3dMode = s; else saved2dMode = s; }
      applyLabelVisibilityToGpu();
      saveVolState();
    };

    btn2d.addEventListener("click", () => setMode("2d"));
    btn3d.addEventListener("click", () => setMode("3d"));
    window.addEventListener("resize", () => { if (mode === "3d" && vgpu) vgpu.render(); });

    // Apply the 2D view's selected image colormap to the 3D volume too, and keep
    // them in sync when the user changes it (the dropdown dispatches `change`).
    const cmapSel = document.getElementById("imageCmapSelect");
    if (cmapSel) cmapSel.addEventListener("change", () => { if (vgpu) vgpu.setColormap(currentImageColormap()); });
    // Keep the 3D volume's gamma in sync with the 2D gamma control (app.js calls
    // this whenever gamma changes, via slider or number input).
    window.__viewerOnGamma = (g) => { if (vgpu) vgpu.setGamma(g); };
    // ...and the 2D histogram's display window (lower/upper bounds).
    window.__viewerOnWindow = (lo, hi) => { if (vgpu) vgpu.setWindow(lo, hi); };
    // ...and the Invert toggle
    window.__viewerOnInvert = (on) => { if (vgpu) vgpu.setInvert(on); };
    // ...and the Home button: in 3D it resets the 3D camera (returns whether it did)
    window.__viewerVolumeResetView = () => { if (vgpu && mode === "3d") { vgpu.resetView(); return true; } return false; };
    // ...and the rotate buttons: in 3D, 90 degrees about the axis the axis button shows
    window.__viewerVolumeResetOrientation = () => { if (vgpu && mode === "3d" && vgpu.resetOrientation) { vgpu.resetOrientation(); return true; } return false; };
    window.__viewerVolumeIs3D = () => mode === "3d";
    window.__viewerVolumeRotate = (deg) => { if (vgpu && mode === "3d" && vgpu.rotateAbout) { vgpu.rotateAbout(curSpinAxis, deg); return true; } return false; };
    // ...and the panel's eye (hide the image)
    window.__viewerOnImageVisible = (on) => { if (vgpu && vgpu.setImageVisible) vgpu.setImageVisible(on); };
    // ...and the theme (light or dark backdrop)
    window.__viewerOnTheme = (light) => { if (vgpu && vgpu.setOnLight) vgpu.setOnLight(light); };

    function setProj(p) {
      curProj = p | 0;
      syncProjButtons();
      if (vgpu) vgpu.setMode(curProj);
      if (densityMode()) setDensity(activeDensity());   // each mode keeps its own slider value
      syncDensityRow();
      saveVolState();
    }

    // ── EA density: a filled slider + number field (same component as the other
    // panel sliders), shown only in 3D with EA selected. Registered here rather
    // than by app.js so this module keeps the range input's reference (the
    // slider component detaches it from the DOM).
    const densRow = document.getElementById("eaDensityRow");
    const densRange = document.getElementById("eaDensitySlider");
    const densNum = document.getElementById("eaDensityInput");
    function setDensity(v, from) {
      v = Math.max(0, Math.min(1, Number.isFinite(Number(v)) ? Number(v) : 0));
      if (curProj === 3) { if (curClassify) curMidaVox = v; else curMidaOpacity = v; }
      else if (curClassify) curEaVox = v; else curDensity = v;
      if (densRange && from !== "range") {
        densRange.value = String(v);
        if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider("eaDensitySlider");
      }
      if (densNum) densNum.value = v.toFixed(2);
      if (vgpu) vgpu.setDensity(v);
      saveVolState();
    }
    // ── The axis, and spin (3D only). The dimension row ends with the axis toggle:
    // in slices the slicing axis, in 3D the axis rotate left / right and spin turn
    // about (x, y or z). The spin switch ends the transform row. ──
    const spinChip = document.getElementById("spinRow");
    const spinToggle = document.getElementById("spinToggle");
    const spinAxisToggle = document.getElementById("spinAxisToggle");
    function syncSpinAxis() {
      if (spinAxisToggle) {
        spinAxisToggle.querySelectorAll("[data-spin-axis]").forEach((b) =>
          setSegActive(b, Number(b.dataset.spinAxis) === curSpinAxis));
      }
      if (vgpu) vgpu.setSpinAxis(curSpinAxis);
    }
    if (spinAxisToggle) spinAxisToggle.querySelectorAll("[data-spin-axis]").forEach((b) =>
      b.addEventListener("click", () => {
        curSpinAxis = Number(b.dataset.spinAxis);
        syncSpinAxis();
        saveVolState();
      }));
    if (spinToggle) spinToggle.addEventListener("change", () => {
      if (!vgpu) return;
      vgpu.setSpinAxis(curSpinAxis);
      vgpu.setSpin(spinToggle.checked);
    });
    function syncSpinRow() {
      const in3d = mode === "3d";
      if (viewRotatePair && viewTransformRow && viewHeader) {   // the tray: the transform row in 3D, else the header
        if (in3d) { if (viewRotatePair.parentElement !== viewTransformRow) viewTransformRow.insertBefore(viewRotatePair, spinChip); }
        else if (viewRotatePair.parentElement !== viewHeader) viewHeader.insertBefore(viewRotatePair, viewHomeGroup);
        viewTransformRow.hidden = !in3d;
      }
      if (spinChip) spinChip.hidden = !in3d;
      const tb = document.getElementById("transposeButton");   // (transpose is 2D only for now)
      if (tb) { tb.disabled = in3d; tb.title = in3d ? "Transpose: 2D only (slices)" : "Transpose: swap x and y"; }
      if (spinAxisToggle) spinAxisToggle.hidden = !in3d;   // (in slices the slice-axis toggle takes its place)
      if (!in3d && spinToggle && spinToggle.checked) {     // leaving 3D stops the spin
        spinToggle.checked = false;
        if (vgpu) vgpu.setSpin(false);
      }
    }
    syncSpinAxis();

    // ── Voxel shading slider (EA and MIDA only), registered here like density ──
    const facesRow = document.getElementById("faceVoxelRow");
    const facesRange = document.getElementById("faceMixSlider");
    const facesNum = document.getElementById("faceMixInput");
    function setFacesMix(t, from) {
      t = Math.max(0, Math.min(1, Number.isFinite(Number(t)) ? Number(t) : 0));
      curFacesMix = t;
      if (facesRange && from !== "range") {
        facesRange.value = String(t);
        if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider("faceMixSlider");
      }
      if (facesNum) facesNum.value = t.toFixed(2);
      if (vgpu) vgpu.setFacesMix(t);
      saveVolState();
    }
    if (facesRange) {
      facesRange.value = String(curFacesMix);
      facesRange.addEventListener("input", () => setFacesMix(facesRange.value, "range"));
      const froot = document.getElementById("faceMixSliderRoot");
      if (froot && window.ViewerUI && ViewerUI.registerSlider) {
        froot.dataset.sliderId = "faceMixSlider";
        ViewerUI.registerSlider(froot);
      }
    }
    if (facesNum) {
      facesNum.value = curFacesMix.toFixed(2);
      facesNum.addEventListener("change", () => setFacesMix(facesNum.value, "num"));
      if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
        ViewerUI.attachNumberInputStepper(facesNum, (d) => setFacesMix(curFacesMix + d));
      }
    }

    // ── Window per voxel toggle (EA and MIDA only) ──
    const vwRow = document.getElementById("voxelWindowRow");
    const vwToggle = document.getElementById("voxelWindowToggle");
    function setClassify(on) {
      curClassify = !!on;
      if (vwToggle) vwToggle.checked = curClassify;
      if (vgpu) vgpu.setClassify(curClassify);
      if (curProj === 0 || curProj === 3) setDensity(activeDensity());   // its own slider value
      syncDensityRow();
      saveVolState();
    }
    if (vwToggle) {
      vwToggle.checked = curClassify;
      vwToggle.addEventListener("change", () => setClassify(vwToggle.checked));
    }
    window.__viewerSetVoxelWindow = setClassify;

    // ── AMIP block slider (AMIP only) ──
    const slRow = document.getElementById("amipBlockRow");
    const slRange = document.getElementById("amipBlockSlider");
    const slNum = document.getElementById("amipBlockInput");
    function setAmipBlock(t, from) {
      t = Math.max(0, Math.min(1, Number.isFinite(Number(t)) ? Number(t) : 0.25));
      curAmipBlock = t;
      if (slRange && from !== "range") {
        slRange.value = String(t);
        if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider("amipBlockSlider");
      }
      if (slNum) slNum.value = t.toFixed(2);
      if (vgpu) vgpu.setAmipPower(qFromBlock(t));
      saveVolState();
    }
    if (slRange) {
      slRange.value = String(curAmipBlock);
      slRange.addEventListener("input", () => setAmipBlock(slRange.value, "range"));
      const sroot = document.getElementById("amipBlockSliderRoot");
      if (sroot && window.ViewerUI && ViewerUI.registerSlider) {
        sroot.dataset.sliderId = "amipBlockSlider";
        ViewerUI.registerSlider(sroot);
      }
    }
    if (slNum) {
      slNum.value = curAmipBlock.toFixed(2);
      slNum.addEventListener("change", () => setAmipBlock(slNum.value, "num"));
      if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
        ViewerUI.attachNumberInputStepper(slNum, (d) => setAmipBlock(curAmipBlock + d));
      }
    }

    // ── Depth cue slider (3D, every mode) ──
    const cueRow = document.getElementById("depthCueRow");
    const cueRange = document.getElementById("depthCueSlider");
    const cueNum = document.getElementById("depthCueInput");
    function setDepthCue(v, from) {
      v = Math.max(0, Math.min(0.95, Number.isFinite(Number(v)) ? Number(v) : 0));
      curDepthCue = v;
      if (cueRange && from !== "range") {
        cueRange.value = String(v);
        if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider("depthCueSlider");
      }
      if (cueNum) cueNum.value = v.toFixed(2);
      if (vgpu) vgpu.setDepthCue(v);
      saveVolState();
    }
    if (cueRange) {
      cueRange.value = String(curDepthCue);
      cueRange.addEventListener("input", () => setDepthCue(cueRange.value, "range"));
      const croot = document.getElementById("depthCueSliderRoot");
      if (croot && window.ViewerUI && ViewerUI.registerSlider) {
        croot.dataset.sliderId = "depthCueSlider";
        ViewerUI.registerSlider(croot);
      }
    }
    if (cueNum) {
      cueNum.value = curDepthCue.toFixed(2);
      cueNum.addEventListener("change", () => setDepthCue(cueNum.value, "num"));
      if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
        ViewerUI.attachNumberInputStepper(cueNum, (d) => setDepthCue(curDepthCue + d));
      }
    }

    // ── Z step (3D, every mode): a number, or nothing for the file's ──
    const zRow = document.getElementById("zStepRow");
    const zNum = document.getElementById("zStepInput");
    const showZStep = () => { zNum.value = String(+curZStep.toPrecision(3)); };
    function setZStep(v) {
      v = Number(v);
      curZStep = v > 0 ? Math.min(Number(zNum.max), Math.max(Number(zNum.min), v)) : FILE_Z_STEP;
      showZStep();
      if (vgpu) vgpu.setZScale(curZStep);
      saveVolState();
    }
    if (zNum) {
      showZStep();
      zNum.addEventListener("change", () => setZStep(zNum.value));
      if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
        ViewerUI.attachNumberInputStepper(zNum, (d) => setZStep(Math.max(Number(zNum.min), curZStep + d)));
      }
    }

    // ── AMIP depth slider (AMIP only; voxels) ──
    const bmRow = document.getElementById("amipDepthRow");
    const bmRange = document.getElementById("amipDepthSlider");
    const bmNum = document.getElementById("amipDepthInput");
    function setAmipDepthUI(v, from) {
      if (from === "range") v = depthFromPos(Number(v));
      v = Math.max(0.5, Math.min(1e6, Number.isFinite(Number(v)) ? Number(v) : 25));
      curAmipDepth = v;
      if (bmRange && from !== "range") {
        bmRange.value = String(posFromDepth(v));
        if (window.ViewerUI && ViewerUI.refreshSlider) ViewerUI.refreshSlider("amipDepthSlider");
      }
      if (bmNum) bmNum.value = v < 10 ? v.toFixed(1) : v.toFixed(0);
      if (vgpu) vgpu.setAmipDepth(v);
      saveVolState();
    }
    if (bmRange) {
      bmRange.value = String(posFromDepth(curAmipDepth));
      bmRange.addEventListener("input", () => setAmipDepthUI(bmRange.value, "range"));
      const broot = document.getElementById("amipDepthSliderRoot");
      if (broot && window.ViewerUI && ViewerUI.registerSlider) {
        broot.dataset.sliderId = "amipDepthSlider";
        ViewerUI.registerSlider(broot);
      }
    }
    if (bmNum) {
      bmNum.value = curAmipDepth < 10 ? curAmipDepth.toFixed(1) : curAmipDepth.toFixed(0);
      bmNum.addEventListener("change", () => setAmipDepthUI(bmNum.value, "num"));
      if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
        ViewerUI.attachNumberInputStepper(bmNum, (d) => setAmipDepthUI(curAmipDepth * (d > 0 ? 1.25 : 0.8)));
      }
    }

    // ── Level frames toggle (3D, every mode) ──
    const lvRow = document.getElementById("levelFramesRow");
    const lvToggle = document.getElementById("levelFramesToggle");
    if (lvToggle) {
      lvToggle.checked = curLevel;
      lvToggle.addEventListener("change", () => {
        curLevel = lvToggle.checked;
        if (vgpu) vgpu.setLevelFrames(curLevel);
        saveVolState();
      });
    }

    // ── AMIP self dimming: a switch in the view panel's right-click menu (AMIP only) ──
    {
      const vpanel = document.getElementById("viewModePanel");
      if (vpanel) vpanel.addEventListener("contextmenu", (e) => {
        if (mode !== "3d" || curProj !== 4 || !(window.ViewerUI && ViewerUI.openPanelMenu)) return;
        ViewerUI.openPanelMenu(e, [{
          label: "Self dimming",
          tip: "Each voxel dims its own light by half its own path, so a ray grazing a voxel's edge shows it brighter than one through its middle (a gradient across each voxel cube). Off: each voxel shows as at its front face",
          checked: curAmipSelf,
          onChange: (on) => { const t = document.getElementById("amipSelfToggle"); if (t) { t.checked = on; t.dispatchEvent(new Event("change", { bubbles: true })); } },
        }]);
      });
    }
    // ── AMIP self-dimming toggle (AMIP only) ──
    const ssRow = document.getElementById("amipSelfRow");
    const ssToggle = document.getElementById("amipSelfToggle");
    if (ssToggle) {
      ssToggle.checked = curAmipSelf;
      ssToggle.addEventListener("change", () => {
        curAmipSelf = ssToggle.checked;
        if (vgpu) vgpu.setAmipSelfDim(curAmipSelf);
        saveVolState();
      });
    }

    // ── Fade z ends toggle (3D, every mode) ──
    const fzRow = document.getElementById("fadeZRow");
    const fzToggle = document.getElementById("fadeZToggle");
    if (fzToggle) {
      fzToggle.checked = curFadeZ;
      fzToggle.addEventListener("change", () => {
        curFadeZ = fzToggle.checked;
        if (vgpu) vgpu.setFadeZEnds(curFadeZ);
        saveVolState();
      });
    }

    function syncDensityRow() {
      syncSpinRow();
      if (lvRow) lvRow.hidden = !SHOW_LEVEL_FADE || mode !== "3d";
      if (fzRow) fzRow.hidden = !SHOW_LEVEL_FADE || mode !== "3d";
      if (zRow) zRow.hidden = mode !== "3d";
      if (ssRow) ssRow.hidden = true;                   // self dimming: in the view panel's right-click menu (AMIP)
      if (bmRow) {
        const showBm = mode === "3d" && curProj === 4;
        const wasHiddenB = bmRow.hidden;
        bmRow.hidden = !showBm;
        if (showBm && wasHiddenB && window.ViewerUI && ViewerUI.refreshSlider) {
          requestAnimationFrame(() => ViewerUI.refreshSlider("amipDepthSlider"));
        }
      }
      if (cueRow) {
        const showCue = mode === "3d";
        const wasHiddenC = cueRow.hidden;
        cueRow.hidden = !showCue;
        if (showCue && wasHiddenC && window.ViewerUI && ViewerUI.refreshSlider) {
          requestAnimationFrame(() => ViewerUI.refreshSlider("depthCueSlider"));
        }
      }
      if (slRow) {
        const showSl = mode === "3d" && curProj === 4;
        const wasHiddenS = slRow.hidden;
        slRow.hidden = !showSl;
        if (showSl && wasHiddenS && window.ViewerUI && ViewerUI.refreshSlider) {
          requestAnimationFrame(() => ViewerUI.refreshSlider("amipBlockSlider"));
        }
      }
      if (vwRow) vwRow.hidden = !(mode === "3d" && (curProj === 0 || curProj === 3));
      if (facesRow) {
        const showFaces = mode === "3d" && (curProj === 0 || curProj === 3);
        const wasHiddenF = facesRow.hidden;
        facesRow.hidden = !showFaces;
        // measured while hidden the slider is 0 wide: re-measure once visible
        if (showFaces && wasHiddenF && window.ViewerUI && ViewerUI.refreshSlider) {
          requestAnimationFrame(() => ViewerUI.refreshSlider("faceMixSlider"));
        }
      }
      if (!densRow) return;
      const show = mode === "3d" && densityMode();
      const wasHidden = densRow.hidden;
      densRow.hidden = !show;
      const densLabel = document.getElementById("eaDensityLabel");
      if (densLabel) densLabel.title = curProj === 3 ? "Opacity" : "Density";   // (an icon: the name is its tooltip)
      densRow.title = curClassify
        ? "Density: how solid each voxel inside the window is (0 shows nothing, 1 is solid); the voxel in front hides what is behind it"
        : curProj === 3
        ? "Opacity: how strongly each voxel covers what is behind it (0 shows nothing); a brighter voxel further back still shows through"
        : "Density (absorption): 0 = every voxel glows and nothing blocks; higher = nearer structures hide what is behind them";
      // the slider measures its track (rounded ends, fill, thumb) when refreshed;
      // measured while hidden it is 0 wide, so re-measure once it is visible
      if (show && wasHidden && window.ViewerUI && ViewerUI.refreshSlider) {
        requestAnimationFrame(() => ViewerUI.refreshSlider("eaDensitySlider"));
      }
    }
    // the projection dropdown: short names; the selected mode's explanation is
    // its tooltip, and each option's in the open list (data-option-tooltips)
    function syncProjButtons() {
      const sel = document.getElementById("projModeSelect");
      if (sel && String(sel.value) !== String(curProj)) {
        sel.value = String(curProj);
        if (window.ViewerUI && ViewerUI.refreshDropdown) ViewerUI.refreshDropdown("projModeSelect");
      }
    }
    syncProjButtons();
    if (densRange) {
      densRange.value = String(activeDensity());
      densRange.addEventListener("input", () => setDensity(densRange.value, "range"));
      const droot = document.getElementById("eaDensitySliderRoot");
      if (droot && window.ViewerUI && ViewerUI.registerSlider) {
        droot.dataset.sliderId = "eaDensitySlider";
        ViewerUI.registerSlider(droot);
      }
    }
    if (densNum) {
      densNum.value = activeDensity().toFixed(2);
      densNum.addEventListener("change", () => setDensity(densNum.value, "num"));
      if (window.ViewerUI && ViewerUI.attachNumberInputStepper) {
        ViewerUI.attachNumberInputStepper(densNum, (d) => setDensity(activeDensity() + d));
      }
    }
    {
      const sel = document.getElementById("projModeSelect");
      if (sel) sel.addEventListener("change", () => setProj(parseInt(sel.value, 10)));
    }

    async function loadMasks() {
      const body = JSON.stringify({ sessionId: cfg.sessionId });
      const post = (u) => fetch(u, { method: "POST", headers: { "content-type": "application/json" }, body });
      // 1) auto-detect a *_masks / *_masks_edited sibling of the source image
      let loaded = false;
      try { const a = await post("/api/auto_mask"); if (a.ok) loaded = !!(await a.json()).loaded; } catch (e) {}
      // 2) otherwise open the native picker AT the source image's folder
      if (!loaded) {
        const r = await post("/api/select_mask_file");
        if (!r.ok) return false;
      }
      hasMask = true;
      await labelsChanged();
      applyLabelVisibilityToGpu();               // (a volume opened without labels drew none)
      return true;
    }
    if (loadMasksBtn) {
      loadMasksBtn.addEventListener("click", async () => {
        loadMasksBtn.disabled = true;
        try { await loadMasks(); } catch (e) { console.error("[volume-mode] load masks failed", e); }
        loadMasksBtn.disabled = false;
      });
    }

    // test/automation hook
    window.__volumeMode = {
      setMode, getMode: () => mode, gpu: () => vgpu,
      showSlice, getSlice: () => slice, setProj, getProj: () => curProj,
      setAxis, getAxis: () => curAxis,
      setBrushDim, getBrushDim: () => brushDim,
      setRenderMode: (m) => (vgpu && vgpu.setRenderMode) ? vgpu.setRenderMode(m) : null,
      getRenderMode: () => (vgpu && vgpu.getRenderMode) ? vgpu.getRenderMode() : null,
      setFpsCap: (n) => (vgpu && vgpu.setFpsCap) ? vgpu.setFpsCap(n) : null,
      getFpsCap: () => (vgpu && vgpu.getFpsCap) ? vgpu.getFpsCap() : null,
      _dbg: () => ({ mode, saved2dMode, saved3dMode, vs: _vs }),
    };

    // ── restore persisted view state on load: 2D label style, axis, slice (image+
    // mask in lockstep), then the view mode (2D vs 3D) we left off on.
    (async function restoreView() {
      try {
        if (hasMask) await fetchNColorMap();
        if (_startIn3D) {
          // 2D already hidden synchronously → go straight to 3D, no 2D-slice flash.
          setSegActive(btn2d, false);
          setSegActive(btn3d, true);
          if (axisRow) axisRow.hidden = true;
          if (projRow) projRow.hidden = false;
          syncDensityRow();
          setStyleButtonsFor3D(true);
          if (window.__viewerSetMaskDisplayMode) window.__viewerSetMaskDisplayMode(saved3dMode || "solid");
          const shown = await show3D();
          await showSlice(slice);       // prep the hidden 2D view so switching back is instant + matched
          if (!shown && window.__viewerSetMaskDisplayMode) window.__viewerSetMaskDisplayMode(saved2dMode || "outline");
        } else {
          // 2D restore: load image+mask at the restored axis/slice, THEN apply the
          // remembered 2D style (showSlice/reinit can reset the display mode).
          if (typeof _vs.axis === "number" && _vs.axis !== curAxis && _vs.axis >= 0 && _vs.axis < 3) {
            await setAxis(_vs.axis);
            await showSlice(typeof _vs.slice === "number" ? _vs.slice : slice);
          } else {
            await showSlice(slice);
          }
          if (window.__viewerSetMaskDisplayMode) window.__viewerSetMaskDisplayMode(saved2dMode || "outline");
        }
      } catch (e) { /* fall back to defaults */ }
      _restoring = false;
      if (sliceThere && !shownSeq && hasMask) updateMaskSlice();     // the image stayed, without its labels
    })();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
