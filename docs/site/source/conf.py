"""Sphinx configuration for the tangara documentation (pydata theme, like scikit-learn, pandas and seaborn)."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath("../../../src"))
import tangara  # noqa: E402

project = "tangara"
author = "Marcos Salvador"
copyright = f"{date.today().year}, {author}"
version = release = tangara.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
autosummary_generate = True
autodoc_default_options = {"members": True, "inherited-members": False, "show-inheritance": False,
                           "exclude-members": "set_fit_request,set_score_request,set_predict_request,"
                                              "set_predict_proba_request,set_transform_request,set_params,get_params"}
numpydoc_show_class_members = False
numpydoc_validation_checks = set()
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
templates_path = ["_templates"]
exclude_patterns = ["_build"]
suppress_warnings = ["myst.header", "autosummary", "docutils"]

html_theme = "pydata_sphinx_theme"
html_title = f"tangara {version}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "navbar_align": "left",
    "header_links_before_dropdown": 7,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
    "icon_links": [{"name": "GitHub", "url": "https://github.com/MarcosSalvadorWeb/tangara", "icon": "fa-brands fa-github"}],
}
html_sidebars = {"index": []}
html_context = {"default_mode": "light"}
mathjax3_config = {"tex": {"macros": {"R": r"\mathbb{R}", "P": r"\mathbb{P}", "E": r"\mathbb{E}",
                                      "ind": r"\mathbf{1}"}}}

html_copy_source = False
html_show_sourcelink = False
