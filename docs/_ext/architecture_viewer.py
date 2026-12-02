"""Load the documentation integrations in the standalone Archify page."""

from pathlib import Path

from sphinx.errors import ExtensionError

VIEWER = Path("_static/architecture/spectral-basis.html")
VIEWER_ASSETS = (
    b'<link rel="stylesheet" href="viewport.css">\n'
    b'<script defer src="viewport.js"></script>\n'
    b'<script defer src="../rtd-flyout.js"></script>\n'
)
DOCUMENT_OVERFLOW = b"""          var overflow = Math.max(
            document.documentElement.scrollHeight,
            document.body.scrollHeight
          ) - window.innerHeight;"""
VIEWER_OVERFLOW = b"""          var overflow = shell.getBoundingClientRect().height +
            chromeMetrics().bodyY - window.innerHeight;"""


def _publish_viewer(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    raw = (Path(app.srcdir) / VIEWER).read_bytes()
    if raw.count(b"</head>") != 1:
        raise ExtensionError("Expected one head in the generated Archify viewer")
    if raw.count(DOCUMENT_OVERFLOW) != 1:
        raise ExtensionError("Expected one Archify document overflow check")

    published = raw.replace(b"</head>", VIEWER_ASSETS + b"</head>", 1)
    # Fit the same viewer region in both passes. Read the Docs can append
    # content below the viewer that still needs to be reachable by scrolling.
    published = published.replace(DOCUMENT_OVERFLOW, VIEWER_OVERFLOW, 1)
    (Path(app.outdir) / VIEWER).write_bytes(published)


def setup(app):
    app.connect("build-finished", _publish_viewer)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
