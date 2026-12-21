# ocdkit live figures

Makes live [ocdkit](https://github.com/kevinjohncutler/ocdkit) figures work in VS Code notebooks whose kernel runs on another machine: Remote-SSH, Remote Tunnels, WSL, Dev Containers and Codespaces.

## Why it is needed

Live figures stream their pixels from a small tile server inside the kernel, at `http://127.0.0.1:<port>`. With a remote kernel, VS Code draws notebook outputs on your computer, where `127.0.0.1` is your computer, not the kernel's machine, so the figures stay blank. VS Code does not forward that port on its own.

## What it does

The extension runs next to the kernel. When ocdkit starts a tile server in a kernel this VS Code window launched, it asks VS Code to forward that port (the standard `asExternalUri` API) and hands the forwarded address back to the kernel. If the port is already taken on your computer, for example by a second window connected to another machine, VS Code picks a free one and the figures use it.

There is nothing to configure. JupyterLab, local VS Code windows and plain Python are unaffected. Set `OCDKIT_VSCODE_FORWARD=0` in the kernel's environment to turn it off.

## Install

Install it in the remote window (it must run on the machine with the kernel). From a terminal in that window:

```bash
python -m ocdkit.tileserve.vscode install
```

or install the `.vsix` with "Extensions: Install from VSIX...". Kernels started after the install use it; re-run figures in a kernel that was already running after restarting it.

The log is under "ocdkit: Show Live Figure Forwarding Log".
