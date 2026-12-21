'use strict';
// ocdkit live figures: forward each kernel's tile server port to this computer.
//
// Live figures load pixels from a tile server inside the kernel at
// http://127.0.0.1:<port>. When VS Code's remote server runs the kernel
// (Remote-SSH, Tunnels, WSL, Dev Containers, Codespaces), notebook outputs are
// drawn on the user's computer, where 127.0.0.1 is not the kernel's machine.
// This extension runs NEXT TO THE KERNEL (extensionKind "workspace") and asks
// VS Code to forward the port with the official asExternalUri API, then tells
// the kernel which local address the forward got (usually the same port; a
// different one when that port is already taken on the user's computer, e.g.
// by a second window connected to another machine).
//
// Handshake, through files in ~/.cache/ocdkit/vscode/ (OCDKIT_VSCODE_DIR); the
// Python side is ocdkit/tileserve/vscode.py. Home directories can be shared
// between machines (NFS), so every name carries the hostname:
//   ext-<host>-<pid>.json         written here on activation: "this extension
//                                 host forwards for kernels it launched"
//   req-<host>-<kpid>-<port>.json written by the kernel: {pid, port, ext_pid}
//   resp-<host>-<kpid>-<port>.json written here: {url} (or {error})
const vscode = require('vscode');
const fs = require('fs');
const os = require('os');
const path = require('path');

const VERSION = require('./package.json').version;

function writeAtomic(file, obj) {
  const tmp = file + '.' + process.pid + '.tmp';
  fs.writeFileSync(tmp, JSON.stringify(obj), { mode: 0o600 });
  fs.renameSync(tmp, file);
}

function alive(pid) {
  try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; }
}

function activate(context) {
  const log = vscode.window.createOutputChannel('ocdkit live figures', { log: true });
  context.subscriptions.push(log);
  context.subscriptions.push(vscode.commands.registerCommand('ocdkit-tiles.showLog', () => log.show()));
  setupZoom(context, log);
  if (!vscode.env.remoteName) {
    log.info('local window: notebook outputs already reach the kernel loopback, no forwarding needed');
    return;
  }
  if (process.platform === 'win32') {
    log.info('Windows remote: port forwarding not supported yet');
    return;
  }
  setupForwarding(context, log);
}

function setupForwarding(context, log) {
  const dir = process.env.OCDKIT_VSCODE_DIR || path.join(os.homedir(), '.cache', 'ocdkit', 'vscode');
  try {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  } catch (e) {
    log.error('cannot create ' + dir + ': ' + e.message);
    return;
  }
  const host = os.hostname();
  const me = process.pid;
  const reqPrefix = 'req-' + host + '-';

  // Clear what dead processes on THIS host left behind (never another host's).
  // Names are <kind>-<host>-<pid>[-<port>].json and hostnames contain '-', so
  // match this host's prefix literally and read the pid after it.
  for (const name of safeList(dir)) {
    for (const kind of ['ext', 'req', 'resp']) {
      const pre = kind + '-' + host + '-';
      if (!name.startsWith(pre) || !name.endsWith('.json')) continue;
      const pid = Number(name.slice(pre.length, -5).split('-')[0]);
      if (Number.isInteger(pid) && pid > 0 && !alive(pid)) {
        try { fs.unlinkSync(path.join(dir, name)); } catch (e) { /* raced */ }
      }
    }
  }

  const beat = path.join(dir, 'ext-' + host + '-' + me + '.json');
  writeAtomic(beat, { host, pid: me, version: VERSION, remote: vscode.env.remoteName });
  log.info('ready: ' + vscode.env.remoteName + ' on ' + host + ', extension host pid ' + me + ', ' + dir);

  const seen = new Set();   // request files already handled or not ours
  async function handle(name) {
    seen.add(name);
    const file = path.join(dir, name);
    let req;
    try { req = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (e) { seen.delete(name); return; }  // half-written: next scan
    if (req.ext_pid !== me) return;               // another window's kernel
    const port = Number(req.port);
    const resp = path.join(dir, name.replace(/^req-/, 'resp-'));
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
      writeAtomic(resp, { error: 'bad port ' + req.port });
      return;
    }
    try {
      const t0 = Date.now();
      const ext = await vscode.env.asExternalUri(vscode.Uri.parse('http://127.0.0.1:' + port));
      const url = ext.toString(true).replace(/\/+$/, '');
      writeAtomic(resp, { url, port, ms: Date.now() - t0 });
      log.info('kernel ' + req.pid + ': port ' + port + ' -> ' + url + ' (' + (Date.now() - t0) + ' ms)');
    } catch (e) {
      writeAtomic(resp, { error: String((e && e.message) || e) });
      log.error('kernel ' + req.pid + ': forwarding port ' + port + ' failed: ' + e);
    }
  }

  function scan() {
    const names = safeList(dir);
    const present = new Set(names);
    for (const n of seen) if (!present.has(n)) seen.delete(n);
    for (const n of names) {
      if (n.startsWith(reqPrefix) && n.endsWith('.json') && !seen.has(n)) handle(n);
    }
  }

  let watcher = null;
  try { watcher = fs.watch(dir, () => scan()); } catch (e) { log.warn('fs.watch unavailable, polling only'); }
  const timer = setInterval(scan, 2000);   // backstop for filesystems without change events
  scan();
  context.subscriptions.push({
    dispose() {
      clearInterval(timer);
      if (watcher) watcher.close();
      try { fs.unlinkSync(beat); } catch (e) { /* already gone */ }
    },
  });
}

// ── full-tab figure zoom ─────────────────────────────────────────────────────
// Notebook outputs share one webview drawn BEHIND the code cells, so a figure's
// zoom popup cannot cover the notebook there (ocdkit confines it to the output
// box). Figures post {type:'zoom', uid, tile} through renderer.js instead; the
// figure's HTML is looked up in the notebook and shown in its own editor tab,
// opened straight into the zoom. The page's tile URLs are forwarded loopback
// addresses, which this tab (also drawn on the user's computer) reaches the
// same way the notebook output does.
function figureHtml(notebook, uid) {
  const needle = 'data-uid="' + uid + '"';
  const dec = new TextDecoder();
  for (const cell of notebook.getCells()) {
    for (const out of cell.outputs) {
      for (const item of out.items) {
        if (item.mime !== 'text/html') continue;
        const html = dec.decode(item.data);
        if (html.includes(needle)) return { html, cell };
      }
    }
  }
  return null;
}

function zoomPage(figHtml, uid, tile) {
  return '<!DOCTYPE html><html><head><meta charset="utf-8">'
    + '<style>html,body{margin:0;padding:0;background:var(--vscode-editor-background);'
    + 'color:var(--vscode-editor-foreground);}body{padding:12px;}</style>'
    + '<script>(function(){var api=acquireVsCodeApi();window.__ocdFullPage='
    + JSON.stringify({ uid, tile })
    + ';window.__ocdFullPage.close=function(){api.postMessage({type:"close"});};})();</script>'
    + '</head><body>' + figHtml + '</body></html>';
}

function setupZoom(context, log) {
  if (!vscode.notebooks || !vscode.notebooks.createRendererMessaging) return;
  const messaging = vscode.notebooks.createRendererMessaging('ocdkit-tiles.bridge');
  context.subscriptions.push(messaging.onDidReceiveMessage(({ editor, message }) => {
    if (!message || message.type !== 'zoom' || typeof message.uid !== 'string') return;
    const hit = figureHtml(editor.notebook, message.uid);
    if (!hit) {
      log.warn('zoom: figure ' + message.uid + ' is not in ' + editor.notebook.uri.toString());
      return;
    }
    const tile = Number.isInteger(message.tile) ? message.tile : 0;
    const panel = vscode.window.createWebviewPanel(
      'ocdkitZoom', 'Figure ' + (hit.cell.index + 1) + ' (zoom)',
      { viewColumn: editor.viewColumn || vscode.ViewColumn.Active, preserveFocus: false },
      { enableScripts: true, retainContextWhenHidden: true });
    panel.webview.onDidReceiveMessage((m) => { if (m && m.type === 'close') panel.dispose(); });
    panel.webview.html = zoomPage(hit.html, message.uid, tile);
    log.info('zoom: figure ' + message.uid + ' tile ' + tile + ' (cell ' + (hit.cell.index + 1) + ')');
  }));
}

function safeList(dir) {
  try { return fs.readdirSync(dir); } catch (e) { return []; }
}

function deactivate() {}

module.exports = { activate, deactivate };
