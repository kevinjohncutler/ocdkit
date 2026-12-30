"""ui_kit() in a page of its own, without the server of the viewer."""

from __future__ import annotations

from ocdkit.viewer.assets import ui_kit


def test_the_label_pane_works_in_any_page(browser):
    kit = ui_kit()
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(f"""<style>{kit["css"]}</style><div id="app"><div id="sidebar" class="side-panel"></div></div>
        <script>{kit["js"]}</script>""")
    colors = page.evaluate("""() => {
      const pane = ViewerLabelPane.create({});
      document.getElementById('sidebar').appendChild(pane.node);
      pane.setLabels([1, 2, 3], 4);
      return [1, 2, 3, 4].map((group) => Array.from(pane.color(1, group)));
    }""")
    page.wait_for_timeout(200)
    assert errors == []
    assert page.locator("#labelStylePanel").is_visible()
    assert page.locator(".ncolor-swatch").count() == 4
    assert len({tuple(color) for color in colors}) == 4
    page.close()


def test_panes_float_over_the_image(browser):
    """floatPanes(): a pane folds to its icon, opens over the image, and passes the pointer through beside itself."""
    kit = ui_kit()
    page = browser.new_page(viewport={"width": 1000, "height": 700}, has_touch=True, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(f"""<style>{kit["css"]}</style><div id="app"><div id="image" style="position:absolute;inset:0"></div>
        <div id="left" class="side-panel side-panel--left"></div><div id="right" class="side-panel side-panel--right"></div></div>
        <script>{kit["js"]}</script>""")
    page.evaluate("""() => {
      const c = ViewerControls.create({ onChange: () => {} });
      const pane = (id, side) => document.getElementById(side).appendChild(c.panel({ id, title: id, icon: '<svg viewBox="0 0 24 24"></svg>', widgets: [{ name: id + 'Value', label: 'value', kind: 'slider', min: 0, max: 1, step: 0.1, default: 0.5 }] }));
      pane('one', 'left'); pane('two', 'left');
      const label = ViewerLabelPane.create({});
      document.getElementById('right').appendChild(label.node);
      ViewerUI.floatPanes({ onChange: (ids) => { window.folded = ids; } });
      label.setLabels([1, 2, 3], 4);
      window.label = label;
    }""")
    boxes = lambda: page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('.side-panel > .panel-section')].map((p) => {
      const b = p.getBoundingClientRect(); return [p.id, [b.left, b.top, b.right, b.bottom].map(Math.round)]; }))""")
    at = lambda x, y: page.evaluate("([x, y]) => document.elementFromPoint(x, y).id", [x, y])
    icons = boxes()
    assert all(b[2] - b[0] == b[3] - b[1] == 50 for b in icons.values())
    assert icons["one"][0] == 14 and icons["labelStylePanel"][2] == 1000 - 14
    # The icons stand in the middle of the edges, 14 px apart.
    assert icons["one"][1] + icons["two"][3] == icons["labelStylePanel"][1] + icons["labelStylePanel"][3] == 700
    assert icons["two"][1] - icons["one"][3] == 14
    assert at(90, icons["one"][1] + 25) == "image"
    # An icon stays where it is when its pane opens, at the edge of its column.
    marks = lambda: page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('.pane-icon svg')].map((s) => {
      const b = s.getBoundingClientRect(); return [s.closest('.panel-section').id, [b.left, b.top]]; }))""")
    before = marks()
    for pane in ("one", "labelStylePanel"):
        page.locator(f"#{pane} .pane-icon").click()
        assert boxes()[pane][2] - boxes()[pane][0] > 200 and marks()[pane] == before[pane]
        page.locator(f"#{pane} .pane-icon").click()
    # Too tall for the room below its icon, a pane moves up, and ends above what the page keeps free.
    page.evaluate("() => { document.documentElement.style.setProperty('--pane-floor', '60px'); document.querySelector('#two').style.height = '500px'; }")
    page.locator("#two .pane-icon").click()
    assert boxes()["two"][3] == 700 - 14 - 60 and boxes()["one"][1] >= 14
    page.locator("#two .pane-icon").click()
    page.evaluate("() => { document.documentElement.style.removeProperty('--pane-floor'); document.querySelector('#two').style.height = ''; }")
    # A pane that appears later takes its place in the middle.
    page.evaluate("() => { document.querySelector('#two').style.display = 'none'; }")
    page.wait_for_function("() => { const b = document.querySelector('#one').getBoundingClientRect(); return Math.round(b.top + b.bottom) === 700; }")
    page.evaluate("() => { document.querySelector('#two').style.display = ''; }")
    page.wait_for_function("(top) => Math.round(document.querySelector('#one').getBoundingClientRect().top) === top", arg=icons["one"][1])
    page.locator("#one .pane-icon").click()
    page.locator("#labelStylePanel .pane-icon").click()
    assert page.evaluate("window.folded") == ["two"]
    assert boxes()["one"][2] > 200 and at(500, 40) == "image"
    # Escape closes the open list of a dropdown.
    page.locator("#labelStylePanel .dropdown-toggle").first.click()
    assert page.locator(".dropdown[data-open='true']").count() == 1
    page.keyboard.press("Escape")
    assert page.locator(".dropdown[data-open='true']").count() == 0
    # New labels leave a folded pane folded.
    page.locator("#labelStylePanel .pane-icon").click()
    page.evaluate("label.setLabels([1, 2], 3)")
    assert boxes()["labelStylePanel"] == icons["labelStylePanel"]
    # A tap is no hover.
    page.evaluate("ViewerUI.initTooltips()")
    page.locator("#two .pane-icon").tap()
    page.locator("#two .pane-icon").tap()
    page.wait_for_timeout(300)
    assert page.locator(".omni-tooltip.visible").count() == 0
    # Without room for both columns, the pane opened last stays.
    page.set_viewport_size({"width": 380, "height": 700})
    page.locator("#labelStylePanel .pane-icon").click()
    assert page.evaluate("window.folded") == ["one", "two"]
    assert errors == []
    page.close()


def test_panes_fit_a_low_window_and_their_icons_can_be_dragged(browser):
    """An open pane covers icons that are in its way, then its rows scroll. A drag moves the icons, and a hold reorders them."""
    kit = ui_kit()
    page = browser.new_page(viewport={"width": 678, "height": 466}, has_touch=True, is_mobile=True, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    def load(places="undefined"):
        page.set_content(f"""<meta name="viewport" content="width=device-width"><style>{kit["css"]}</style><div id="app"><div id="left" class="side-panel side-panel--left"></div>
            <div id="right" class="side-panel side-panel--right"></div></div><script>{kit["js"]}</script>""")
        page.evaluate(f"""() => {{
          const c = ViewerControls.create({{ onChange: () => {{}} }}), rows = {{ one: 2, two: 4, three: 6, four: 20 }};
          for (const id in rows) document.getElementById('right').appendChild(c.panel({{ id, title: id, icon: '<svg viewBox="0 0 24 24"></svg>',
            widgets: Array.from({{ length: rows[id] }}, (_, i) => ({{ name: id + i, label: 'v' + i, kind: 'slider', min: 0, max: 1, step: 0.1, default: 0.5 }})) }}));
          ViewerUI.floatPanes({{ places: {places}, onMove: (places) => {{ window.places = places; }} }});
        }}""")
        page.wait_for_timeout(100)
    boxes = lambda: page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('.side-panel > .panel-section')].filter((p) => p.getClientRects().length).map((p) => {
      const b = p.getBoundingClientRect(); return [p.id, [b.top, b.bottom].map(Math.round)]; }))""")
    tap = lambda pane: (page.locator(f"#{pane} .pane-icon").tap(), page.wait_for_timeout(50))
    load()
    icons = boxes()
    assert icons == {"one": [112, 162], "two": [176, 226], "three": [240, 290], "four": [304, 354]}
    # The lowest pane is much higher than the window: it fills it, and its last row can be scrolled to while its icon stays.
    tap("four")
    assert boxes() == {"four": [14, 452]}
    mark = "() => document.querySelector('#four .pane-icon').getBoundingClientRect().top"
    before = page.evaluate(mark)
    page.evaluate("() => { document.querySelector('#four').scrollTop = 1e6; }")
    page.wait_for_timeout(50)
    last = page.evaluate("() => { const b = [...document.querySelectorAll('#four .control')].pop().getBoundingClientRect(); return [b.top, b.bottom]; }")
    assert 60 < last[0] < last[1] == 452 - 13 and page.evaluate(mark) == before
    # The rows that left end below the first row.
    assert page.evaluate("""() => { const h = document.querySelector('#four > .panel-header').getBoundingClientRect(); return document.elementFromPoint(h.left + 120, h.bottom - 2).closest('.control:not(.panel-header .control)'); }""") is None
    # It opens in place of the one that was open, and everything is back when it closes.
    tap("four")
    assert boxes() == icons
    # Another pane covers only as many icons as it needs to, the nearest above it first.
    page.evaluate("() => { document.querySelector('#three').style.height = '330px'; }")
    tap("three")
    now = boxes()
    assert list(now) == ["three", "four"]
    assert now["three"][1] - now["three"][0] == 330 and min(b[0] for b in now.values()) >= 14 and max(b[1] for b in now.values()) <= 452
    # For a finger, a second pane that does not fit closes the first.
    tap("four")
    assert boxes() == {"four": [14, 452]}
    tap("four")
    page.evaluate("() => { document.querySelector('#three').style.height = ''; }")
    assert boxes() == icons
    # A drag moves all the icons, as far as the edge, and is not a tap.
    touch = page.context.new_cdp_session(page)
    def drag(pane, dy, hold=0):
        b = page.locator(f"#{pane} .pane-icon").bounding_box()
        x, y = b["x"] + 20, b["y"] + 20
        touch.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        page.wait_for_timeout(hold)
        for i in range(1, 9):
            touch.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y + dy * i / 8}]})
        middle = boxes()
        touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        page.wait_for_timeout(350)
        return middle
    drag("three", -60)
    assert boxes() == {k: [b[0] - 60, b[1] - 60] for k, b in icons.items()}
    drag("one", -300)
    assert boxes()["one"] == [14, 64] and page.evaluate("window.places.right.at") == 0
    drag("one", 103)
    assert boxes() == icons      # the middle holds them
    drag("two", 80)
    lower = boxes()
    # One that was held first changes places with the others.
    drag("four", -180, hold=450)
    order = lambda: sorted(boxes(), key=lambda k: boxes()[k][0])
    assert order() == ["one", "four", "two", "three"]
    assert sorted(boxes().values()) == sorted(lower.values())
    # The next visit starts like this. A pane that is new keeps its place among the others.
    places = page.evaluate("JSON.stringify(window.places)")
    was = boxes()
    load(places)
    assert boxes() == was
    load(places.replace('"one",', ""))
    assert order() == ["one", "four", "two", "three"]
    # What the device has at the ends of a column stays free.
    page.evaluate("() => { document.documentElement.style.setProperty('--right-top', '66px'); document.documentElement.style.setProperty('--right-bottom', '78px'); }")
    tap("four")
    assert boxes() == {"four": [66, 388]}
    assert errors == []
    page.close()


def test_a_pane_grows_out_of_its_icon(browser):
    """The surface goes from the icon to the pane and back, whatever is tapped on the way. Then nothing of the motion is left."""
    kit = ui_kit()
    page = browser.new_page(viewport={"width": 678, "height": 466}, has_touch=True, is_mobile=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(f"""<meta name="viewport" content="width=device-width"><style>{kit["css"]}</style><div id="app"><div id="left" class="side-panel side-panel--left"></div>
        <div id="right" class="side-panel side-panel--right"></div></div><script>{kit["js"]}</script>""")
    page.evaluate("""() => {
      const c = ViewerControls.create({ onChange: () => {} }), rows = { one: 2, two: 9, three: 20 };
      const icon = '<svg viewBox="0 0 24 24"><path d="M2 3H12V9H2Z"/></svg>';      // (drawn in a corner of its box)
      for (const id in rows) document.getElementById('right').appendChild(c.panel({ id, title: id, icon,
        widgets: Array.from({ length: rows[id] }, (_, i) => ({ name: id + i, label: 'v' + i, kind: 'slider', min: 0, max: 1, step: 0.1, default: 0.5 })) }));
      ViewerUI.floatPanes({});
      // the surface of a pane, from its ::before, and what a page looks like at rest
      window.surface = (id) => { const p = document.getElementById(id), b = p.getBoundingClientRect(), s = getComputedStyle(p, '::before'), v = (n) => parseFloat(s[n]) + 1;
        return [b.left + v('left'), b.top + v('top'), b.right - v('right'), b.bottom - v('bottom')].map(Math.round); };
      window.rest = () => [...document.querySelectorAll('.side-panel, .side-panel *')].map((e) => { const b = e.getBoundingClientRect();
        return [e.className.baseVal ?? e.className, (e.getAttribute('style') || '').replace(/--pane-[a-z]+: [^;]*;/g, '').trim(), b.left, b.top, b.width, b.height].join(' '); });
      window.icon = (id) => document.querySelector(`#${id} .pane-icon`);
      window.quiet = () => Promise.all(document.getAnimations().map((a) => a.finished.catch(() => 0))).then(() => new Promise((done) => setTimeout(done, 50)));
    }""")
    page.wait_for_timeout(100)
    # The drawing is in the middle of the square.
    middles = page.evaluate("""() => [...document.querySelectorAll('.side-panel > .panel-section')].map((p) => { const a = p.getBoundingClientRect(), b = p.querySelector('path').getBoundingClientRect();
      return [b.left + b.right - a.left - a.right, b.top + b.bottom - a.top - a.bottom]; })""")
    assert all(abs(x) < 0.2 and abs(y) < 0.2 for x, y in middles), middles
    closed, icon = page.evaluate("[rest(), surface('two')]")
    start, end = page.evaluate("""async () => { icon('two').click(); const runs = document.getAnimations(); runs.forEach((a) => { a.pause(); a.currentTime = 0; });
      const start = surface('two'); runs.forEach((a) => a.play()); await quiet(); return [start, surface('two')]; }""")
    assert start == icon and end[2] == icon[2] and end[0] < icon[0] - 150 and end[3] - end[1] > 200
    opened = page.evaluate("rest()")
    start = page.evaluate("""async () => { icon('two').click(); const runs = document.getAnimations(); runs.forEach((a) => { a.pause(); a.currentTime = 0; });
      const column = document.getElementById('right').getBoundingClientRect().left;
      const all = [surface('two'), [...document.querySelectorAll('#two .control')].filter((e) => e.getClientRects().length).length, column < surface('two')[0]]; runs.forEach((a) => a.play()); await quiet(); return all; }""")
    assert start == [end, 9, True]      # (the rows go with it, and the column does not cut them off)
    assert page.evaluate("rest()") == closed
    # Taps in the middle of a move, also on another pane and on one that is higher than the window.
    page.evaluate("""async () => { for (const id of ['two', 'two', 'three', 'three', 'one', 'two', 'two', 'three', 'three', 'two']) { icon(id).click(); await new Promise((done) => setTimeout(done, 70)); } await quiet(); }""")
    page.evaluate("async () => { for (const id of ['one', 'three']) if (!document.getElementById(id).classList.contains('panel-collapsed')) { icon(id).click(); await quiet(); } }")
    if page.evaluate("document.getElementById('two').classList.contains('panel-collapsed')"):
        page.evaluate("async () => { icon('two').click(); await quiet(); }")
    assert page.evaluate("rest()") == opened
    page.evaluate("async () => { icon('two').click(); await quiet(); }")
    assert page.evaluate("rest()") == closed
    assert errors == []
    page.close()


def test_a_tap_leaves_no_mark(browser):
    """Nothing lies over a control that was tapped, and it does not stay hovered. A mouse still hovers."""
    kit = ui_kit()
    page = browser.new_page(viewport={"width": 466, "height": 678}, has_touch=True)
    page.set_content(f"""<style>{kit["css"]}</style><div id="app"><div id="sidebar" class="side-panel"></div></div><script>{kit["js"]}</script>""")
    page.evaluate("() => { const pane = ViewerLabelPane.create({}); document.getElementById('sidebar').appendChild(pane.node); pane.setLabels([1, 2, 3], 4); }")
    look = """(n) => { const e = document.querySelectorAll('#labelStylePanel .mask-style-toggle .kernel-option')[n], s = getComputedStyle(e);
      return [e.dataset.active, s.backgroundColor, getComputedStyle(e, '::before').backgroundColor, s.webkitTapHighlightColor]; }"""
    option = page.locator("#labelStylePanel .mask-style-toggle .kernel-option")
    clear = "rgba(0, 0, 0, 0)"
    untouched = page.evaluate(look, 0)
    assert untouched[0] == "true"
    option.nth(1).tap()
    page.wait_for_timeout(400)
    assert page.evaluate(look, 1) == ["true", clear, untouched[2], clear]
    option.nth(2).hover()
    page.wait_for_timeout(400)
    hovered = page.evaluate(look, 2)
    assert hovered[1] == clear and hovered[2] not in (clear, untouched[2])
    page.close()


def test_native_slider_follows_its_width(browser):
    """On an iPhone, a slider that is drawn before its pane has a size is drawn again when it has one."""
    kit = ui_kit()
    context = browser.new_context(viewport={"width": 466, "height": 678}, has_touch=True, is_mobile=True, user_agent=(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148"))
    page = context.new_page()
    page.set_content(f"""<style>{kit["css"]}</style><div id="app"><div id="left" class="side-panel side-panel--left"></div></div><script>{kit["js"]}</script>""")
    page.evaluate("""() => {
      const c = ViewerControls.create({ onChange: () => {} }), left = document.getElementById('left');
      left.style.display = 'none';
      left.appendChild(c.panel({ id: 'one', title: 'one', icon: '<svg viewBox="0 0 24 24"></svg>', widgets: [{ name: 'v', label: 'v', kind: 'slider', min: 0, max: 1, step: 0.1, default: 0.8 }] }));
      ViewerUI.floatPanes({ collapsed: [] });
    }""")
    page.wait_for_timeout(100)
    at = """() => { const s = document.querySelector('.slider-native'), k = s.querySelector('.slider-native-knob').getBoundingClientRect(), b = s.getBoundingClientRect();
      return (k.left + k.width / 2 - b.left) / b.width; }"""
    page.evaluate("() => { document.getElementById('left').style.display = ''; }")
    page.wait_for_timeout(100)
    assert 0.7 < page.evaluate(at) < 0.85
    context.close()


def test_an_app_can_draw_the_icons_and_the_motion(browser):
    """An app with a message handler "panes" hears where every pane is, and an open pane waits for it. The rest is the kit's as ever."""
    kit = ui_kit()
    page = browser.new_page(viewport={"width": 678, "height": 466}, has_touch=True, is_mobile=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(f"""<meta name="viewport" content="width=device-width"><script>window.told = [];
        Object.defineProperty(window, 'webkit', {{ value: {{ messageHandlers: {{ panes: {{ postMessage: (m) => told.push(m) }} }} }} }});</script>
        <style>{kit["css"]}</style><div id="app"><div id="left" class="side-panel side-panel--left"></div></div><script>{kit["js"]}</script>""")
    page.evaluate("""() => {
      const c = ViewerControls.create({ onChange: () => {} });
      for (const id of ['one', 'two']) document.getElementById('left').appendChild(c.panel({ id, title: id, icon: '<svg viewBox="0 0 24 24"><path d="M2 3H12V9H2Z"/></svg>',
        widgets: [0, 1, 2].map((i) => ({ name: id + i, label: 'v' + i, kind: 'slider', min: 0, max: 1, step: 0.1, default: 0.5 })) }));
      ViewerUI.floatPanes({});
      window.last = (id) => told[told.length - 1].panes.find((p) => p.id === id);
      window.look = (id) => { const p = document.getElementById(id), b = p.getBoundingClientRect(); return [[b.left, b.top, b.width, b.height], +getComputedStyle(p).opacity]; };
    }""")
    page.wait_for_function("told.length && last('two').icon.startsWith('data:image/png')")
    box, opacity = page.evaluate("look('two')")
    folded = page.evaluate("last('two')")
    assert folded["box"] == box and opacity == 0 and folded["shown"] and not folded["open"] and folded["side"] == "left"
    # It opens: the app hears of it, nothing moves here, and the page's own pane comes when the app says so.
    page.evaluate("document.querySelector('#two .pane-icon').click()")
    page.wait_for_function("last('two').open")
    box, opacity = page.evaluate("look('two')")
    assert page.evaluate("last('two').box") == box and box[2] > 200 and opacity < 0.01 and page.evaluate("document.getAnimations().length") == 0
    page.evaluate("ViewerUI.paneShown('two')")
    assert page.evaluate("look('two')")[1] == 1
    # The app hears that it closes before the page draws it closed: it still can take a picture of it.
    assert page.evaluate("""() => new Promise((done) => { const n = told.length; document.querySelector('#two .pane-icon').click();
      requestAnimationFrame(() => done(told.length > n && !last('two').open)); })""")
    assert page.evaluate("[look('two')[0], look('two')[1]]") == [folded["box"], 0]
    # What the page puts over an icon hides the button of the app.
    page.evaluate("""() => { const d = document.body.appendChild(document.createElement('div')); d.id = 'over'; d.style.cssText = 'position:fixed;inset:0;z-index:99999'; d.click(); }""")
    page.wait_for_function("!last('one').shown")
    page.evaluate("() => { document.getElementById('over').remove(); document.body.click(); }")
    page.wait_for_function("last('one').shown")
    assert errors == []
    page.close()


def test_all_panes_in_one_column_of_a_high_window(browser):
    """floatPanes({ oneSide }): in a window higher than wide the panes of the right column are at the left, and go back when it is turned."""
    kit = ui_kit()
    page = browser.new_page(viewport={"width": 466, "height": 678}, has_touch=True, is_mobile=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(f"""<meta name="viewport" content="width=device-width"><style>{kit["css"]}</style><div id="app">
        <div id="bar" class="panel-section glass-bar"></div>
        <div id="left" class="side-panel side-panel--left"></div><div id="right" class="side-panel side-panel--right"></div></div><script>{kit["js"]}</script>""")
    page.evaluate("""() => {
      const c = ViewerControls.create({ onChange: () => {} });
      window.add = (id, side) => document.getElementById(side).appendChild(c.panel({ id, title: id, icon: '<svg viewBox="0 0 24 24"><path d="M2 3H12V9H2Z"/></svg>',
        widgets: [{ name: id + 'v', label: 'v', kind: 'slider', min: 0, max: 1, step: 0.1, default: 0.5 }] }));
      add('one', 'left'); add('two', 'right'); add('three', 'right');
      ViewerUI.floatPanes({ oneSide: '(max-aspect-ratio: 1/1)', places: { left: { at: 0 }, one: { order: ['three', 'one', 'two'] } } });
      window.where = () => ['left', 'right'].map((side) => [...document.querySelectorAll('#' + side + ' > .panel-section')]
        .sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top).map((p) => p.id));
    }""")
    page.wait_for_function("getComputedStyle(document.documentElement).getPropertyValue('--left-panes') == 3")
    assert page.evaluate("where()") == [["three", "one", "two"], []]
    boxes = page.evaluate("[...document.querySelectorAll('.side-panel > .panel-section')].map((p) => { const b = p.getBoundingClientRect(); return [b.left, b.top, b.bottom]; })")
    assert {b[0] for b in boxes} == {14}
    assert abs(min(b[1] for b in boxes) + max(b[2] for b in boxes) - 678) < 1      # (in the middle: the place of the left column alone does not count here)
    page.locator("#two .pane-icon").tap()
    page.wait_for_function("!document.getElementById('two').classList.contains('panel-collapsed')")
    page.set_viewport_size({"width": 900, "height": 466})
    page.wait_for_function("where()[1].length === 2")
    assert page.evaluate("where()") == [["one"], ["two", "three"]]
    assert not page.evaluate("document.getElementById('two').classList.contains('panel-collapsed')")      # (it stays open)
    assert page.evaluate("document.getElementById('one').getBoundingClientRect().top") == 14
    page.set_viewport_size({"width": 466, "height": 678})
    page.wait_for_function("where()[1].length === 0")
    assert page.evaluate("where()")[0] == ["three", "one", "two"]
    page.evaluate("add('four', 'right')")      # a pane that comes later joins the others
    page.wait_for_function("where()[0].length === 4 && where()[1].length === 0")
    # A bar over the image is as high as an icon.
    assert page.evaluate("document.getElementById('bar').getBoundingClientRect().height") == boxes[0][2] - boxes[0][1]
    assert errors == []
    page.close()
