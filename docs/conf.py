# SPDX-License-Identifier: Apache-2.0
"""Sphinx configuration of the documentation site."""

project = "χ₀"
author = "χ₀ authors"
copyright = "2026, χ₀ authors"

extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

root_doc = "index"
exclude_patterns = ["_build", "_templates", "precision.md", "requirements.txt"]

html_baseurl = "https://ask-berkeley.github.io/chi/docs/"
html_theme = "pydata_sphinx_theme"
html_title = "χ₀"
html_static_path = ["_static"]
html_css_files = [
    "https://fonts.googleapis.com/css?family=Google+Sans|Noto+Sans:400,600,700|Castoro",
    "custom.css",
]
html_theme_options = {
    "logo": {"text": "χ₀"},
    "navbar_start": ["navbar-logo"],
    "navbar_center": [],
    "navbar_end": ["search-button", "theme-switcher", "navbar-icon-links"],
    "navbar_persistent": [],
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/ASK-Berkeley/chi", "icon": "fa-brands fa-github"},
        {"name": "Paper", "url": "https://arxiv.org/abs/2612.35451", "icon": "fa-solid fa-file-lines"},
        {"name": "Project page", "url": "https://ask-berkeley.github.io/chi", "icon": "fa-solid fa-house"},
    ],
    "primary_sidebar_end": [],
    "show_nav_level": 1,
    "navigation_depth": 4,
    "collapse_navigation": False,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["copyright"],
    "footer_end": [],
}
templates_path = ["_templates"]
html_sidebars = {"**": ["global-nav.html"]}
html_context = {"default_mode": "light"}

# Diagrams: mermaid.js is loaded in the reader's browser from cdn.jsdelivr.net at the pinned version; the build needs no network.
mermaid_version = "11.12.1"
mermaid_light_theme = "neutral"
mermaid_dark_theme = "dark"
mermaid_init_config = {"startOnLoad": False, "flowchart": {"useMaxWidth": False, "htmlLabels": True, "nodeSpacing": 40, "rankSpacing": 50}, "themeVariables": {"fontSize": "16px"}}

suppress_warnings = ["myst.header"]
