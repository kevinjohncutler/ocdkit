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
