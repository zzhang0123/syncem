"""Sphinx configuration for the SyncEM documentation (Read the Docs)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

import syncem  # noqa: E402  (enables float64; provides the version)

project = "SyncEM"
author = "Zheng Zhang, Jens Chluba, and Robert Watson"
copyright = "2026, Zheng Zhang, Jens Chluba, and Robert Watson"
release = syncem.__version__
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "viewcode_links",
    "architecture_viewer",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

autodoc_default_options = {"members": True, "member-order": "bysource"}
autodoc_typehints = "description"
autodoc_class_signature = "separated"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

html_theme = "furo"
html_title = f"SyncEM {release}"
html_static_path = ["_static"]
html_css_files = ["architecture.css"]
html_js_files = [("rtd-flyout.js", {"defer": "defer"})]
html_favicon = "_static/syncem-icon.svg"
html_theme_options = {
    "light_logo": "syncem-logo-light.svg",
    "dark_logo": "syncem-logo-dark.svg",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/zzhang0123/syncem/",
    "source_branch": "main",
    "source_directory": "docs/",
}
