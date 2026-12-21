"""Browser side of the kernel-channel tile transport (see :mod:`.bridge`).

``TRANSPORT_JS`` installs ``window.__ocdTransport``: a small router that sends
any request for the kernel's tile server (``http://127.0.0.1:<port>/...``) over
a Jupyter widget comm instead of the network, for pages that cannot reach the
kernel's loopback (VS Code Remote-SSH / Tunnels / WSL / Dev Containers /
Codespaces, where the kernel runs on another machine than the output webview).

It is transparent to the figure code: every existing ``fetch(url)``,
``img.src = url``, ``setAttribute('href', url)`` and already-parsed
``<img src>`` / ``<image href>`` keeps using the kernel's URLs unchanged; the
router recognises them by origin and resolves them through the comm (fetches
become ``Response`` objects, image loads become ``blob:`` URLs). The tile-grid
viewer iframe is loaded through the same channel as ``srcdoc`` with a
``<base href>`` and a virtual ``location`` (``window.__OCD_LOC``), and its own
requests are routed by the same router (``srcdoc`` is same-origin with the
output, so it shares the parent's instance).

Only origins that a kernel has announced (``expect``) are intercepted, and only
in outputs the kernel marked for the comm transport, so a page served normally
(local VS Code, JupyterLab, the Jupyter proxy) is untouched.

Idempotent: safe to include in every output and in the bridge widget's ESM.
"""

TRANSPORT_JS = r"""
(function (root) {
  if (root.__ocdTransport) return;
  var routes = {};            // origin -> {token, request(path)->Promise, waiters[]}
  var blobs = new Map();      // absolute url -> Promise<blob: url> (insertion-ordered LRU)
  var BLOB_MAX = 400;
  var WAIT_MS = 20000;        // a request issued before the bridge connects waits this long
                              // (a reopened notebook whose kernel is gone fails after this)
  var ERR_SRC = 'data:image/x-ocd-unavailable,';  // undecodable -> the element's error event fires

  function parse(url, base) {
    if (typeof url !== 'string' || !url || url.slice(0, 5) === 'blob:' || url.slice(0, 5) === 'data:') return null;
    try { var u = new URL(url, base); } catch (e) { return null; }
    if (!routes[u.origin]) return null;
    return { origin: u.origin, href: u.href, path: u.pathname + u.search };
  }

  function route(origin) {
    return routes[origin] || (routes[origin] = { token: null, request: null, waiters: [] });
  }

  var stats = { requests: 0, bytes: 0, errors: 0 };   // observability (tests, debugging)
  function request(o) {
    var r = route(o.origin);
    var go = function () {
      stats.requests++;
      return r.request(o.path).then(function (res) {
        stats.bytes += res.body ? res.body.byteLength : 0;
        if (res.status >= 400) stats.errors++;
        return res;
      });
    };
    if (r.request) return go();
    return new Promise(function (resolve, reject) {
      var t = setTimeout(function () { reject(new TypeError('ocdkit: kernel channel not connected for ' + o.origin)); }, WAIT_MS);
      r.waiters.push(function () { clearTimeout(t); go().then(resolve, reject); });
    });
  }

  function blobURL(o) {
    var p = blobs.get(o.href);
    if (p) { blobs.delete(o.href); blobs.set(o.href, p); return p; }
    p = request(o).then(function (res) {
      if (res.status !== 200) throw new Error('status ' + res.status);
      var type = (res.headers && (res.headers['content-type'] || res.headers['Content-Type'])) || '';
      return URL.createObjectURL(new Blob([res.body], { type: type }));
    });
    p.catch(function () { blobs.delete(o.href); });   // failures are retried by the caller, not cached
    blobs.set(o.href, p);
    while (blobs.size > BLOB_MAX) {
      var k = blobs.keys().next().value, old = blobs.get(k);
      blobs.delete(k);
      old.then(function (u) { URL.revokeObjectURL(u); }, function () {});
    }
    return p;
  }

  // Resolve a routed image URL to a blob: URL, then call set(url). The element
  // remembers the URL it is waiting for, so a newer src wins over a slower one.
  function swapIn(el, o, set) {
    el.__ocdWant = o.href;
    blobURL(o).then(function (u) { if (el.__ocdWant === o.href) set(u); },
                    function () { if (el.__ocdWant === o.href) set(ERR_SRC); });
  }

  function isImg(win, el) {
    return el instanceof win.HTMLImageElement || (win.SVGImageElement && el instanceof win.SVGImageElement);
  }

  function rewrite(win, el) {
    var attrs = el instanceof win.HTMLImageElement ? ['src'] : ['href', 'xlink:href'];
    for (var i = 0; i < attrs.length; i++) {
      var v = el.getAttribute(attrs[i]);
      var o = v && parse(v, el.ownerDocument.baseURI);
      if (o && el.__ocdWant !== o.href) {
        (function (name) {
          swapIn(el, o, function (u) { win.__ocdNativeSetAttr.call(el, name, u); });
        })(attrs[i]);
      }
    }
  }

  function scan(win, node) {
    if (!node || node.nodeType !== 1) return;
    if (isImg(win, node)) rewrite(win, node);
    if (node.querySelectorAll) {
      var els = node.querySelectorAll('img[src], image[href], image');
      for (var i = 0; i < els.length; i++) rewrite(win, els[i]);
    }
  }

  var T = {
    version: 1,
    stats: stats,
    // A kernel announces its tile-server origin; requests to it are routed from now on.
    expect: function (origin, token) { var r = route(origin); if (token && !r.request) r.token = token; return T; },
    // The bridge widget connects: request(path) -> Promise<{status, headers, body: ArrayBuffer}>.
    register: function (origin, token, req) {
      var r = route(origin);
      r.token = token; r.request = req;
      var w = r.waiters.splice(0);
      for (var i = 0; i < w.length; i++) w[i]();
      for (var j = 0; j < T._wins.length; j++) { try { scan(T._wins[j], T._wins[j].document.documentElement); } catch (e) {} }
    },
    match: function (url, base) { return parse(url, base || root.document.baseURI); },
    request: request,
    blobURL: blobURL,
    _wins: [],
    // Patch a window (the output document, or a srcdoc viewer frame) so its
    // fetch / image loads of routed origins go through the kernel channel.
    install: function (win, opts) {
      if (opts && opts.location) { try { win.__OCD_LOC = new URL(opts.location); } catch (e) {} }
      if (win.__ocdTransportInstalled) return T;
      win.__ocdTransportInstalled = true;
      win.__ocdTransport = T;
      T._wins.push(win);

      var nativeFetch = win.fetch.bind(win);
      win.fetch = function (input, init) {
        var url = typeof input === 'string' ? input : (input && input.url);
        if (input && typeof input === 'object' && typeof input.href === 'string' && !input.url) url = input.href;  // URL object
        var o = parse(url, win.document.baseURI);
        if (!o) return nativeFetch(input, init);
        var signal = init && init.signal;
        var abortErr = function () { return new win.DOMException('The operation was aborted.', 'AbortError'); };
        if (signal && signal.aborted) return Promise.reject(abortErr());
        var p = request(o).then(function (res) {
          var empty = res.status === 204 || res.status === 304 || res.status < 200;
          return new win.Response(empty ? null : res.body, { status: res.status, headers: res.headers || {} });
        });
        if (signal) {
          p = Promise.race([p, new Promise(function (_, reject) {
            signal.addEventListener('abort', function () { reject(abortErr()); }, { once: true });
          })]);
        }
        return p;
      };

      var d = Object.getOwnPropertyDescriptor(win.HTMLImageElement.prototype, 'src');
      if (d && d.set) {
        Object.defineProperty(win.HTMLImageElement.prototype, 'src', {
          configurable: true, enumerable: d.enumerable,
          get: function () { return d.get.call(this); },
          set: function (v) {
            var el = this, o = parse(String(v), el.ownerDocument.baseURI);
            if (!o) { el.__ocdWant = null; return d.set.call(el, v); }
            swapIn(el, o, function (u) { d.set.call(el, u); });
          },
        });
      }
      var sa = win.Element.prototype.setAttribute;
      win.__ocdNativeSetAttr = sa;
      win.Element.prototype.setAttribute = function (name, value) {
        if ((name === 'src' || name === 'href' || name === 'xlink:href') && isImg(win, this)) {
          var el = this, o = parse(String(value), el.ownerDocument.baseURI);
          if (o) { swapIn(el, o, function (u) { sa.call(el, name, u); }); return; }
          el.__ocdWant = null;
        }
        return sa.call(this, name, value);
      };
      var sans = win.Element.prototype.setAttributeNS;
      win.Element.prototype.setAttributeNS = function (ns, name, value) {
        if ((name === 'href' || name === 'xlink:href') && isImg(win, this)) {
          var el = this, o = parse(String(value), el.ownerDocument.baseURI);
          if (o) { swapIn(el, o, function (u) { sans.call(el, ns, name, u); }); return; }
          el.__ocdWant = null;
        }
        return sans.call(this, ns, name, value);
      };

      // Markup parsed before (or without) a setter call: rewrite it in place.
      var mo = new win.MutationObserver(function (muts) {
        for (var i = 0; i < muts.length; i++) {
          var m = muts[i];
          if (m.type === 'attributes') { if (isImg(win, m.target)) rewrite(win, m.target); continue; }
          for (var j = 0; j < m.addedNodes.length; j++) scan(win, m.addedNodes[j]);
        }
      });
      mo.observe(win.document.documentElement || win.document, { subtree: true, childList: true,
        attributes: true, attributeFilter: ['src', 'href', 'xlink:href'] });
      scan(win, win.document.documentElement);
      return T;
    },
    // Load a tile-server page (the grid viewer) into an iframe through the channel.
    loadFrame: function (iframe, url) {
      var o = parse(url, root.document.baseURI);
      if (!o) return Promise.reject(new Error('not a routed url: ' + url));
      return request(o).then(function (res) {
        if (res.status !== 200) throw new Error('status ' + res.status);
        var html = new TextDecoder().decode(res.body);
        var boot = '<base href="' + o.href.replace(/"/g, '&quot;') + '">'
          + '<script>parent.__ocdTransport.install(window,{location:' + JSON.stringify(o.href) + '});<\/script>';
        html = /<head[^>]*>/i.test(html) ? html.replace(/<head[^>]*>/i, function (m) { return m + boot; }) : boot + html;
        iframe.srcdoc = html;
      });
    },
  };
  root.__ocdTransport = T;
})(window);
""".strip()
