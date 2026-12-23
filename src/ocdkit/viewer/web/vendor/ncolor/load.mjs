// The viewer's loader for ncolor.mjs: always the one-thread engine beside it.
export async function loadCore() {
  const { default: createCore } = await import('./core.mjs');
  return createCore();
}
