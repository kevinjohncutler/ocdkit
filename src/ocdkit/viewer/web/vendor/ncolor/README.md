# ncolor engine

The [ncolor](https://github.com/kevinjohncutler/ncolor) C++ engine compiled to
WebAssembly. `js/ncolor-worker.js` colors 2D masks with it, and the results
equal those of the Python package.

Built from ncolor commit `d37adac`. To update, run `js/build.sh` in an ncolor
checkout and copy these files:

| file here | file in ncolor |
|---|---|
| `ncolor.mjs` | `js/ncolor.mjs` |
| `core.mjs`, `core.wasm` | `js/dist/core.mjs`, `js/dist/core.wasm` |
| `LICENSE` | `LICENSE` |

`load.mjs` belongs to the viewer. It loads the one-thread engine, which works in
every page. The build with threads needs cross-origin isolation headers.
