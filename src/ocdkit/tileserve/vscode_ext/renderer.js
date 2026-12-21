// Notebook renderer that extends VS Code's built-in HTML renderer only to give
// ocdkit figure scripts in notebook outputs a line to the ocdkit extension
// (window.__ocdVscode.post). Rendering itself stays with the built-in renderer.
export function activate(ctx) {
  if (!ctx.postMessage) return;   // messaging unavailable (extension not running)
  window.__ocdVscode = {
    version: 1,
    post: (msg) => ctx.postMessage(msg),
  };
}
