"""CLI for ``python -m ocdkit.viewer``.

Subcommands:

* ``serve``    — run the FastAPI web server (HTTP/HTTPS).
* ``desktop``  — launch a pywebview desktop window with embedded uvicorn.
* ``page``     — write the viewer as one HTML file that needs no server.
* ``plugins``  — list registered plugins.
* ``describe`` — print one plugin's manifest as JSON.

Entry-point plugins (declared via ``[project.entry-points."ocdkit.plugins"]``)
are auto-discovered. Use ``--plugin module:attr`` to load extras.
"""

from __future__ import annotations

import argparse
import os
import sys

from ..cli.main import add_version_option


def _add_common_plugin_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE:ATTR",
        help="Extra plugin to load (e.g. my_pkg.ocdkit_plugin:plugin). "
        "Repeatable. Entry-point plugins are auto-discovered separately.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Window/tab/docs title (default: 'ocdkit.viewer'). "
        "Also overridable via OCDKIT_VIEWER_TITLE env var.",
    )
    parser.add_argument(
        "--sample",
        choices=["3d"],
        default=None,
        help="Open with a built-in sample instead of the default 2D one: '3d' is a "
        "small synthetic widefield stack with labels, to try the 3D view. Same as "
        "OCDKIT_VIEWER_SAMPLE_IMAGE=3d.",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ocdkit.viewer",
        description="Generic image-viewer + segmentation-editor toolkit.",
    )
    add_version_option(parser)
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # serve
    serve = sub.add_parser("serve", help="Run the viewer HTTP/HTTPS server.")
    serve.add_argument(
        "--host",
        default=None,
        help="Address to listen on. The default is 127.0.0.1, which only this computer "
             "can open (0.0.0.0 with --https-auto). Use 0.0.0.0 to open the viewer from "
             "other devices. It has no login, so everyone on your network can then open it.",
    )
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--ssl-cert", default=None)
    serve.add_argument("--ssl-key", default=None)
    serve.add_argument(
        "--reload", dest="reload", action=argparse.BooleanOptionalAction, default=True,
        help="Watch source files and auto-reload (default: enabled). Use --no-reload to disable.",
    )
    serve.add_argument(
        "--https-dev",
        action="store_true",
        help="Provision a temporary self-signed localhost cert (requires openssl).",
    )
    serve.add_argument(
        "--https-auto",
        nargs="?",
        const=True,
        default=False,
        metavar="HOSTS",
        help="Request a trusted cert from your configured step-ca (see ocdkit.tls). "
             "Optional comma-separated hostnames override; default uses the machine's hostname.",
    )
    _add_common_plugin_arg(serve)

    # desktop
    desktop = sub.add_parser("desktop", help="Launch a pywebview desktop window.")
    desktop.add_argument("--host", default="127.0.0.1")
    desktop.add_argument("--port", type=int, default=0, help="0 = auto-pick a free port")
    desktop.add_argument("--ssl-cert", default=None)
    desktop.add_argument("--ssl-key", default=None)
    desktop.add_argument(
        "--reload", dest="reload", action=argparse.BooleanOptionalAction, default=True,
        help="Watch source files and auto-reload (default: enabled). Use --no-reload to disable.",
    )
    desktop.add_argument(
        "--snapshot",
        metavar="PNG_PATH",
        help="Capture the viewer canvas to the given PNG file and exit.",
    )
    desktop.add_argument("--snapshot-timeout", type=float, default=4.0)
    desktop.add_argument(
        "--eval-js",
        dest="eval_js",
        default=None,
        help="JavaScript snippet to evaluate after the viewer loads (testing).",
    )
    _add_common_plugin_arg(desktop)

    # page
    page = sub.add_parser(
        "page",
        help="Write the viewer as one HTML file that needs no server (2D images, no segmentation).",
    )
    page.add_argument("out", help="The HTML file to write.")
    page.add_argument("--title", default=None, help="Title of the page (default: 'ocdkit.viewer').")

    # plugins / describe
    sub.add_parser("plugins", help="List registered plugins and exit.")
    desc = sub.add_parser("describe", help="Print a plugin's manifest JSON and exit.")
    desc.add_argument("name")

    args = parser.parse_args(argv)
    if args.command == "serve" and args.host is None:
        # --https-auto makes a certificate that other devices can trust
        args.host = "0.0.0.0" if args.https_auto else "127.0.0.1"
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if getattr(args, "sample", None):
        # the env var reaches the server even when it runs in a reload subprocess
        os.environ["OCDKIT_VIEWER_SAMPLE_IMAGE"] = args.sample

    if args.command in (None, "serve"):
        from .app import run_server
        https_auto = getattr(args, "https_auto", False)
        if isinstance(https_auto, str):
            https_auto = [h.strip() for h in https_auto.split(",") if h.strip()]
        run_server(
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8765),
            ssl_cert=getattr(args, "ssl_cert", None),
            ssl_key=getattr(args, "ssl_key", None),
            reload=getattr(args, "reload", False),
            https_dev=getattr(args, "https_dev", False),
            https_auto=https_auto,
            plugins=getattr(args, "plugin", None) or [],
            title=getattr(args, "title", None),
        )
        return

    if args.command == "desktop":
        from .app import run_desktop
        port = getattr(args, "port", 0)
        run_desktop(
            host=getattr(args, "host", "127.0.0.1"),
            port=port if port and port > 0 else None,
            ssl_cert=getattr(args, "ssl_cert", None),
            ssl_key=getattr(args, "ssl_key", None),
            reload=getattr(args, "reload", False),
            plugins=getattr(args, "plugin", None) or [],
            snapshot_path=getattr(args, "snapshot", None),
            snapshot_timeout=getattr(args, "snapshot_timeout", 4.0),
            eval_js=getattr(args, "eval_js", None),
            title=getattr(args, "title", None),
        )
        return

    if args.command == "page":
        from .assets import static_page
        with open(args.out, "w", encoding="utf-8", newline="\n") as file:
            file.write(static_page(args.title))
        return

    if args.command == "plugins":
        from .app import _autoload_plugins
        from .plugins.registry import REGISTRY
        _autoload_plugins()
        if not REGISTRY.names():
            print("(no plugins registered)")
            return
        for p in REGISTRY.all():
            print(f"{p.name}  {p.version}  — {p.description}")
        return

    if args.command == "describe":
        import json
        from .app import _autoload_plugins
        from .plugins.registry import REGISTRY
        _autoload_plugins()
        try:
            plugin = REGISTRY.get(args.name)
        except KeyError:
            print(f"plugin {args.name!r} not registered", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(plugin.manifest(), indent=2))
        return


def gui_main(argv: list[str] | None = None) -> None:
    """Entry point of ``ocdkit-viewer-gui``, which the app icons start without
    arguments: that opens the desktop window. With arguments it is :func:`main`."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            # Windows gives an app without a console no streams, and uvicorn needs them.
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    argv = sys.argv[1:] if argv is None else argv
    main(argv or ["desktop", "--no-reload"])
