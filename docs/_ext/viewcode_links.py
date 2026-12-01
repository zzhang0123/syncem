"""Resolve Sphinx viewcode backlinks from the documented signatures."""

from html import escape

from sphinx.application import Sphinx
from sphinx.ext import viewcode
from sphinx.pycode import ModuleAnalyzer
from sphinx.util import logging
from sphinx.util.nodes import make_id

logger = logging.getLogger(__name__)


def _targets_by_document(env):
    if not hasattr(env, "_syncem_viewcode_by_document"):
        env._syncem_viewcode_by_document = {}
    return env._syncem_viewcode_by_document


def _record_document_targets(app, doctree):
    docname = app.env.docname
    references = []
    for source_link in doctree.findall(viewcode.viewcode_anchor):
        signature = source_link.parent
        unindexed = not signature["ids"]
        if unindexed:
            # no-index omits the target while leaving the signature visible.
            # Add an ID without registering another Python-domain object.
            name = f"{docname}.{signature['module']}.{signature['fullname']}"
            anchor = make_id(app.env, doctree, "viewcode", name)
            signature["ids"].append(anchor)
            doctree.ids[anchor] = signature
        module = source_link["reftarget"].removeprefix("_modules/").replace("/", ".")
        symbol = source_link["refid"]
        anchor = signature["ids"][0]
        # Prefer an indexed target, then the spelling in the source module.
        rank = (unindexed, anchor != f"{module}.{symbol}", docname, anchor)
        references.append((module, symbol, rank))
    _targets_by_document(app.env)[docname] = references


def _forget_document(_app, env, docname):
    _targets_by_document(env).pop(docname, None)


def _merge_documents(_app, env, docnames, worker_env):
    main = _targets_by_document(env)
    worker = _targets_by_document(worker_env)
    for docname in docnames:
        main[docname] = worker[docname]


def _collect_targets(env):
    ranked = {}
    for references in _targets_by_document(env).values():
        for module, symbol, rank in references:
            module_targets = ranked.setdefault(module, {})
            module_targets[symbol] = min(rank, module_targets.get(symbol, rank))
    return {
        module: {symbol: rank[2:] for symbol, rank in objects.items()}
        for module, objects in ranked.items()
    }


def _prepare_source_pages(app):
    if not viewcode.is_supported_builder(app.builder):
        return ()

    # The Sphinx 8 collector indexes every cache key, including failed source
    # lookups. Build the index from modules with real source links instead.
    source_cache = getattr(app.env, "_viewcode_modules", {})
    modules = {}
    targets = _collect_targets(app.env)
    for module, objects in targets.items():
        source = source_cache.get(module)
        if source:
            code, tags, _, refname = source
        else:
            # A partial rebuild can purge the cache entry for an edited page
            # while an unchanged page still links to the same source module.
            analyzer = ModuleAnalyzer.for_module(module)
            tags = analyzer.find_tags()
            code, refname = analyzer.code, module
        used = {symbol: docname for symbol, (docname, _) in objects.items()}
        modules[module] = code, tags, used, refname

    app.env._viewcode_modules = modules
    app._syncem_viewcode_targets = targets
    return ()


def _cached_source_for_output(app, module):
    if getattr(app, "_syncem_viewcode_targets", None) is None:
        return None
    # Supplying source via this event makes viewcode regenerate the page.
    # Backlinks can change even when the Python file's mtime stays the same.
    entry = app.env._viewcode_modules.get(module)
    return entry[:2] if entry else None


def _write_backlinks(app, pagename, _template, context, _doctree):
    if not pagename.startswith("_modules/"):
        return
    module = pagename.removeprefix("_modules/").replace("/", ".")
    objects = (getattr(app, "_syncem_viewcode_targets", None) or {}).get(module)
    if not objects:
        return

    # The upstream template context has one prefix for the entire module.
    # Bind each source block to its actual API target before rendering it.
    _, _, _, refname = app.env._viewcode_modules[module]
    body = context["body"]
    for symbol, (docname, anchor) in objects.items():
        page = app.builder.get_relative_uri(pagename, docname)
        old = f'class="viewcode-back" href="{page}#{refname}.{symbol}"'
        uri = escape(f"{page}#{anchor}", quote=True)
        new = f'class="viewcode-back" href="{uri}"'
        if old not in body and new not in body:
            logger.warning(
                "Could not locate viewcode backlink for %s.%s", module, symbol
            )
        body = body.replace(old, new, 1)
    context["body"] = body


def _finish(app, _exception):
    app._syncem_viewcode_targets = None


def setup(app: Sphinx):
    app.setup_extension("sphinx.ext.viewcode")
    app.connect("doctree-read", _record_document_targets, priority=600)
    app.connect("env-purge-doc", _forget_document)
    app.connect("env-merge-info", _merge_documents)
    app.connect("html-collect-pages", _prepare_source_pages, priority=400)
    app.connect("viewcode-find-source", _cached_source_for_output)
    app.connect("html-page-context", _write_backlinks)
    app.connect("build-finished", _finish)
    return {"env_version": 1, "parallel_read_safe": True, "parallel_write_safe": True}
