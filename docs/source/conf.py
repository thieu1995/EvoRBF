"""Sphinx configuration for both local and hosted builds."""

from pathlib import Path
import sys

source = Path(__file__).resolve().parent
sys.path.insert(0, str(source.parents[1]))

import evorbf  # noqa: E402

project = "EvoRBF"
author = "Thieu"
copyright = "2026, Thieu"
release = version = evorbf.__version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode", "sphinx.ext.doctest"]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"exclude-members": "set_score_request, set_fit_request"}
templates_path = ["_templates"]
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["versions.css"]
html_context = {"archive_versions": sorted((p.stem for p in (source / "versions").glob("*.rst")), reverse=True)}
html_theme_options = {"navigation_depth": 3, "version_selector": False}
