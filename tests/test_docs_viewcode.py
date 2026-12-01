"""Exercise source links for alias, unindexed, and generated API objects."""

from pathlib import Path

import pytest


def test_viewcode_links_follow_documented_signatures(tmp_path, monkeypatch):
    pytest.importorskip("sphinx")
    from sphinx.application import Sphinx

    source = tmp_path / "docs"
    source.mkdir()
    extension = Path(__file__).resolve().parents[1] / "docs" / "_ext"
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.syspath_prepend(str(extension))
    (source / "conf.py").write_text(
        "extensions = ['sphinx.ext.autodoc', 'viewcode_links']\n",
        encoding="utf-8",
    )
    (source / "viewcode_test_impl.py").write_text(
        "def alpha():\n    return 1\n\n"
        "def beta():\n    return 2\n\n"
        "def unlisted():\n    return 3\n",
        encoding="utf-8",
    )
    (source / "viewcode_test_public.py").write_text(
        "from collections import namedtuple\n"
        "from viewcode_test_impl import alpha\n\n"
        "RuntimeRecord = namedtuple('RuntimeRecord', 'value', "
        "module='namedtuple_RuntimeRecord')\n",
        encoding="utf-8",
    )
    (source / "index.rst").write_text(
        "Test\n====\n\n.. toctree::\n\n   aliases\n   actual\n",
        encoding="utf-8",
    )
    alias = ".. autofunction:: viewcode_test_public.alpha\n\n"
    aliases = "Aliases\n=======\n\n.. autoclass:: viewcode_test_public.RuntimeRecord\n"
    actual = (
        "Definitions\n===========\n\n"
        ".. autofunction:: viewcode_test_impl.beta\n\n"
        ".. autofunction:: viewcode_test_impl.unlisted\n"
        "   :no-index:\n"
    )
    (source / "aliases.rst").write_text(aliases + "\n" + alias, encoding="utf-8")
    canonical = "\n.. autofunction:: viewcode_test_impl.alpha\n"
    (source / "actual.rst").write_text(actual + canonical, encoding="utf-8")

    output = tmp_path / "html"
    app = Sphinx(
        source, source, output, tmp_path / "doctrees", "html", warningiserror=True
    )
    app.build()
    assert app.statuscode == 0
    code_page = output / "_modules" / "viewcode_test_impl.html"
    code = code_page.read_text(encoding="utf-8")
    assert 'href="../actual.html#viewcode_test_impl.alpha"' in code
    assert 'href="../actual.html#viewcode_test_impl.beta"' in code
    unlisted_anchor = "viewcode-actual.viewcode_test_impl.unlisted"
    assert f'href="../actual.html#{unlisted_anchor}"' in code
    actual_html = (output / "actual.html").read_text(encoding="utf-8")
    assert f'id="{unlisted_anchor}"' in actual_html
    assert "viewcode_test_impl.unlisted" not in app.env.get_domain("py").objects
    module_index = (output / "_modules" / "index.html").read_text(encoding="utf-8")
    assert "namedtuple_RuntimeRecord.html" not in module_index
    assert 'href="viewcode_test_impl.html"' in module_index

    # The unchanged alias still needs a backlink after its canonical API
    # entry is removed, even though the Python implementation did not change.
    (source / "actual.rst").write_text(actual, encoding="utf-8")
    app.build()
    assert app.statuscode == 0
    code = code_page.read_text(encoding="utf-8")
    assert 'href="../aliases.html#viewcode_test_public.alpha"' in code
    assert 'href="../actual.html#viewcode_test_impl.alpha"' not in code
