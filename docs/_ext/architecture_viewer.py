"""Load the documentation integrations in the standalone Archify page."""

from pathlib import Path

from sphinx.errors import ExtensionError

VIEWER = Path("_static/architecture/spectral-basis.html")
VIEWER_ASSETS = (
    b'<link rel="stylesheet" href="viewport.css">\n'
    b'<script defer src="viewport.js"></script>\n'
    b'<script defer src="../rtd-flyout.js"></script>\n'
)


def _publish_viewer(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    raw = (Path(app.srcdir) / VIEWER).read_bytes()
    if raw.count(b"</head>") != 1:
        raise ExtensionError("Expected one head in the generated Archify viewer")
    # Always start from the checked-in export so incremental builds never add
    # the integration tags twice.
    published = raw.replace(b"</head>", VIEWER_ASSETS + b"</head>", 1)
    (Path(app.outdir) / VIEWER).write_bytes(published)


def setup(app):
    app.connect("build-finished", _publish_viewer)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
