"""Settings that every test needs, made before the package is imported."""

import os

# The viewer answers only to the names of this computer (see OriginGuardMiddleware),
# and Starlette's TestClient calls its server "testserver".
os.environ.setdefault("OCDKIT_VIEWER_ALLOWED_HOSTS", "testserver")
