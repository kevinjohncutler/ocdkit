"""Embed a tileserve viewer in a notebook.

Two host-neutral helpers used by any tileserve consumer:

* :func:`figure_embed_height` — the figure height (Wref units) for the iframe's
  self-sizing ``aspect-ratio`` box, read straight from :func:`compute_layout`
  (geometry + chrome strip heights) so callers never re-specify a layout default.
* :func:`embed_viewer` — the viewer ``<iframe>`` + the Jupyter-proxy bootstrap
  script (remote-safe: probes the ``ocdkit-tiles`` proxy, then jupyter-server-
  proxy, falling back to direct ``127.0.0.1`` only on a local page).

Domain-agnostic: nothing here knows about scenes, scopes, barcodes, etc. — the
caller supplies the source id, the server base URL, and the viewer URL.
"""
from __future__ import annotations

from .layout import compute_layout, WREF


def figure_embed_height(grid, layers, panel_axes, *, has_title, wref=WREF, cell_aspect=1.0):
    """Wref-unit height of the embedded figure = ``compute_layout`` geometry +
    its chrome-strip heights (ctl + hud, plus title when present). The ONE place
    an embed computes its aspect, so no layout default is specified twice.

    ``layers`` is the ``info.layers`` mapping (only its keys matter, for the
    grid-less flat-wrap fallback); pass ``{}`` for a panel-only figure.
    ``cell_aspect`` is the height of the images divided by their width.
    """
    g = compute_layout(grid, layers or {}, panel_axes, wref, cell_aspect=cell_aspect)
    full_h = float(g["full_h"]) + float(g["ctl_h"]) + float(g["hud_h"])
    if has_title:
        full_h += float(g["title_h"])
    return full_h


def embed_viewer(sid, base, url, full_h, *, background="transparent", wref=WREF):
    """Return an IPython ``HTML`` embedding the tileserve viewer at ``url``.

    The iframe is self-sizing (``width:100%`` + ``aspect-ratio: wref/full_h``)
    so it grows/shrinks with the notebook output box with no letterbox. A small
    bootstrap script rewrites ``iframe.src`` to a remote-safe path: it probes the
    ``ocdkit-tiles`` Jupyter proxy then ``jupyter-server-proxy`` (so the figure
    works when the notebook is opened on another machine, inheriting Jupyter's
    HTTPS + auth), and only falls back to direct ``http://127.0.0.1:{port}`` when
    the page itself is local (or a VS Code webview). ``full_h`` is in Wref units; if the
    figure turns out to have another height, the iframe follows it.
    """
    from IPython.display import HTML
    import json as _json
    import uuid as _uuid
    _bg = str(background or "transparent")
    import re as _re
    _m = _re.search(r":(\d+)$", base.rstrip("/"))
    _port = _m.group(1) if _m else ""
    _path = url[len(base):]                       # /grid/{sid}?…
    _iid = f"ocdtile-{sid}-{_uuid.uuid4().hex[:8]}"
    _script = (
        "<script>(function(){"
        # The same output can be on the page twice: each script takes a frame of its own.
        "var f=document.querySelector('iframe[id=" + _json.dumps(_iid) + "]:not([data-ocd])');"
        "if(!f)return;f.setAttribute('data-ocd','');"
        "function jbase(){"
        "try{var el=document.getElementById('jupyter-config-data');"
        "if(el){var c=JSON.parse(el.textContent||'{}');if(c.baseUrl)return c.baseUrl;}}catch(e){}"
        "var b=document.body&&document.body.dataset&&document.body.dataset.baseUrl;if(b)return b;"
        "var m=location.pathname.match(/^(.*?\\/)(lab|notebooks|tree|voila|files|nbclassic)(\\/|$)/);"
        "return m?m[1]:'/';}"
        "var jb=jbase();if(jb.slice(-1)!=='/')jb+='/';"
        "var port=" + _json.dumps(str(_port)) + ",pathabs=" + _json.dumps(_path) + ",sid=" + _json.dumps(sid)
        + ",origin=" + _json.dumps(base.rstrip("/")) + ";"
        "var directUrl=origin+pathabs;"
        "var bases=[jb+'ocdkit-tiles/'+port, jb+'proxy/'+port];"
        "var local=['localhost','127.0.0.1','::1',''].indexOf(location.hostname)>=0"
        "||location.protocol==='vscode-webview:';"
        "function fail(code){var d=document.createElement('div');"
        "d.style.cssText='padding:10px 14px;font:12px ui-monospace,monospace;color:#f87171;"
        "border:1px solid #f87171;border-radius:6px;background:#0008';"
        "d.textContent='live figure unavailable from this machine: enable the tile proxy "
        "on the Jupyter server (jupyter server extension enable ocdkit.tileserve.jupyter_ext), "
        "then RESTART the Jupyter server. probe '+jb+'ocdkit-tiles/'+port+'/ failed ('+(code||'network')+')';"
        "f.parentNode.replaceChild(d,f);}"
        # VS Code webview: the loopback is THIS computer's, which is the kernel's
        # only when VS Code runs locally or forwards the port (the ocdkit VS Code
        # extension does that for a remote kernel; see tileserve.vscode). Probe
        # first (no-cors: success = reachable) so an unforwarded port gets the fix
        # instead of a blank frame.
        "function vsfail(){var d=document.createElement('div');"
        "d.style.cssText='padding:10px 14px;font:12px ui-monospace,monospace;color:#f87171;"
        "border:1px solid #f87171;border-radius:6px;background:#0008';"
        "d.textContent='live figure unavailable: VS Code cannot reach the tile server on port '+port+'. "
        "If the kernel restarted, re-run the cell. With a remote kernel (Remote-SSH and similar), ocdkit "
        "forwards the port through its ocdkit live figures VS Code extension, which it installs by itself: "
        "look for an [ocdkit] message in the kernel output, or run python -m ocdkit.tileserve.vscode status "
        "in a terminal of this window.';"
        "f.parentNode.replaceChild(d,f);}"
        # Local browser → load the kernel loopback directly. REMOTE browser → ONLY
        # ever load through the Jupyter proxy; NEVER premount the 127.0.0.1 URL (there
        # it's the viewer's OWN machine → "127.0.0.1 refused to connect"). Retry the
        # probe chain a few times: the in-kernel tile server can be briefly GIL-starved
        # during Run-All, and one failed probe must not strand the figure on an error.
        # Kernel-channel transport (VS Code remote server, see tileserve.bridge):
        # the output announced this kernel's tile origin, so load the viewer
        # THROUGH the kernel connection (srcdoc) instead of a URL this page
        # cannot reach.
        "var T=window.__ocdTransport;"
        "if(T&&T.match(directUrl)){T.loadFrame(f,directUrl).catch(function(e){fail('kernel channel: '+((e&&e.message)||e));});}"
        "else if(location.protocol==='vscode-webview:'){"
        "(function probe(n){fetch(origin+'/info/'+sid,{mode:'no-cors',cache:'no-store'})"
        ".then(function(){f.src=directUrl;},function(){if(n<6){setTimeout(function(){probe(n+1);},500);}else{vsfail();}});})(0);}"
        "else if(local){f.src=directUrl;}else{"
        "(function tryNext(i,last,attempt){"
        "if(i>=bases.length){"
        "if((attempt||0)<6){setTimeout(function(){tryNext(0,last,(attempt||0)+1);},500);return;}"
        "fail(last);return;}"
        "fetch(bases[i]+'/info/'+sid,{credentials:'same-origin'})"
        ".then(function(r){if(r.ok){f.src=bases[i]+pathabs;}else{tryNext(i+1,r.status,attempt);}})"
        ".catch(function(){tryNext(i+1,0,attempt);});})(0,0,0);}"
        # Spectra tooltip portal: the viewer iframe clips its own #sgtip at the
        # frame box, so it postMessages the hover (local coords + html) and WE draw
        # it on our document.body — offset by the iframe's position — so it escapes
        # the frame and overlays the whole notebook. One shared portal div; each
        # iframe's listener filters to its own contentWindow.
        "window.addEventListener('message',function(ev){"
        "if(ev.source!==f.contentWindow)return;"
        "if(ev.data&&ev.data.__ocdFigAspect){f.style.aspectRatio=ev.data.__ocdFigAspect;return;}"
        "var d=ev.data&&ev.data.__ocdSgTip;if(!d)return;"
        "var t=document.getElementById('ocd-sgtip-portal');"
        "if(!t){t=document.createElement('div');t.id='ocd-sgtip-portal';"
        "t.style.cssText='position:fixed;pointer-events:none;z-index:2147483647;display:none;background:rgba(20,20,22,0.55);backdrop-filter:blur(24px);-webkit-backdrop-filter:blur(24px);color:#eee;font:11px/1.35 system-ui,sans-serif;padding:4px 8px;border-radius:6px;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,0.4)';"
        "document.body.appendChild(t);}"
        "if(d.hide){t.style.display='none';return;}"
        "var r=f.getBoundingClientRect();t.innerHTML=d.html;t.style.display='block';"
        "t.style.left=(r.left+d.x+14)+'px';t.style.top=(r.top+d.y+14)+'px';"
        "});"
        "})();</script>"
    )
    return HTML(
        f'<div style="line-height:0">'
        f'<iframe id="{_iid}" src="about:blank" scrolling="no" frameborder="0" allowtransparency="true" '
        f'allow="webgpu; clipboard-write" '
        f'style="display:block;border:0;width:100%;height:auto;color-scheme:dark;'
        f'background:{_bg};aspect-ratio:{wref:.0f} / {full_h:.1f};"></iframe></div>'
        f'{_script}')
