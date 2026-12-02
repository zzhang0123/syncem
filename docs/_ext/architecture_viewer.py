"""Load the documentation integrations in the standalone Archify page."""

from hashlib import sha256
from pathlib import Path

from sphinx.errors import ExtensionError

VIEWER = Path("_static/architecture/spectral-basis.html")
VIEWER_BOOTSTRAP = b"""<script>
(() => {
  const root = document.documentElement;
  if (!matchMedia("screen and (min-width: 1024px)").matches ||
      root.dataset.present === "true" || root.dataset.embed === "true") return;
  root.setAttribute("data-syncem-opening", "");
  root.inert = true;

  function reveal() {
    clearTimeout(timeout);
    document.removeEventListener("syncem-viewer-ready", reveal);
    root.inert = false;
    root.removeAttribute("data-syncem-opening");
  }
  // Keep the viewer available if its deferred script fails to run.
  const timeout = setTimeout(reveal, 1500);
  document.addEventListener("syncem-viewer-ready", reveal);
})();
</script>
"""
VIEWER_ASSETS = (
    ("viewport.css", '<link rel="stylesheet" href="{url}">\n'),
    ("viewport.js", '<script defer src="{url}"></script>\n'),
    ("../rtd-flyout.js", '<script defer src="{url}"></script>\n'),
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

    output = Path(app.outdir) / VIEWER
    tags = []
    for name, template in VIEWER_ASSETS:
        asset = output.parent / name
        # Keep the bootstrap and its assets in sync with browser caches.
        digest = sha256(asset.read_bytes()).hexdigest()[:12]
        tags.append(template.format(url=f"{name}?v={digest}"))
    integration = VIEWER_BOOTSTRAP + "".join(tags).encode("utf-8")
    published = raw.replace(b"</head>", integration + b"</head>", 1)
    # Fit the same viewer region in both passes. Read the Docs can append
    # content below the viewer that still needs to be reachable by scrolling.
    published = published.replace(DOCUMENT_OVERFLOW, VIEWER_OVERFLOW, 1)
    output.write_bytes(published)


def setup(app):
    app.connect("build-finished", _publish_viewer)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
