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
    page = browser.new_page(viewport={"width": 1000, "height": 700}, has_touch=True)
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
