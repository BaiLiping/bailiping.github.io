#!/usr/bin/env python3
"""Build clean category routes from the homepage's shared header and sections."""

import argparse
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
SITE = "https://bailiping.com"
STYLE_VERSION = "category-routes-3"
SCRIPT_VERSION = "category-routes-2"
CATEGORIES = {
    "work": (
        "Work",
        "Research publications and presentations by Bai Liping on multitarget tracking, radio SLAM, sensing, and communication.",
    ),
    "tools": (
        "Tools",
        "Interactive tools and calculators by Bai Liping.",
    ),
    "slam": (
        "SLAM",
        "Explore radio SLAM, signal models, graph optimization, radar, LiDAR and Gaussian splatting through interactive labs, slides and lectures selected by Bai Liping.",
    ),
    "career": (
        "Career",
        "Career opportunities and weekly industry analysis on robot localization, radio sensing, integrated sensing and communication, and next-generation networks, collected by Bai Liping.",
    ),
    "ideas": (
        "Ideas",
        "Ideas and reflections by Bai Liping on information, uncertainty, decision making, and everyday life in Sweden.",
    ),
    "random-thoughts": (
        "Random thoughts",
        "Research notes, presentations and interactive explanations on estimation, probabilistic inference and multitarget tracking by Bai Liping.",
    ),
    "life": (
        "Life",
        "Pictures, films, books, podcasts, and personal collections by Bai Liping.",
    ),
}


def attribute(tag, name):
    match = re.search(rf'\b{re.escape(name)}\s*=\s*([\"\'])(.*?)\1', tag, re.S)
    return match.group(2) if match else None


def element(source, tag_name, *, element_id=None, class_name=None):
    """Extract one complete element, including any nested elements of its type."""
    candidates = []
    for match in re.finditer(rf'<{tag_name}\b[^>]*>', source, re.I):
        opening = match.group()
        if element_id is not None and attribute(opening, "id") != element_id:
            continue
        if class_name is not None and class_name not in (attribute(opening, "class") or "").split():
            continue
        candidates.append(match)
    if len(candidates) != 1:
        raise ValueError(f"Expected one {tag_name} with id={element_id!r}, class={class_name!r}")
    start = candidates[0].start()
    depth = 0
    for match in re.finditer(rf'</?{tag_name}\b[^>]*>', source[start:], re.I):
        token = match.group()
        depth += -1 if token.startswith("</") else 1
        if depth == 0:
            return source[start:start + match.end()]
    raise ValueError(f"Unclosed {tag_name} with id={element_id!r}")


class RootAbsoluteLinks(HTMLParser):
    """Reject copied local links that would resolve differently on a nested route."""

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name not in {"href", "src", "poster", "action"} or value is None:
                continue
            if not value.startswith("/") and not urlsplit(value).scheme:
                raise ValueError(f"Use a root-absolute local URL in the homepage: {name}={value!r}")


def selected_header(header, category):
    selected = 0

    def mark_tab(match):
        nonlocal selected
        anchor = match.group()
        if "category-tab" not in (attribute(anchor, "class") or "").split():
            return anchor
        anchor = re.sub(r'\s+aria-current\s*=\s*([\"\']).*?\1', "", anchor)
        if attribute(anchor, "id") == f"tab-{category}":
            selected += 1
            anchor = anchor[:-1] + ' aria-current="page">'
        return anchor

    result = re.sub(r'<a\b[^>]*>', mark_tab, header)
    if selected != 1:
        raise ValueError(f"Expected one navigation link for {category!r}")
    return result


def build_pages(home):
    header = element(home, "header", class_name="site-header")
    footer = element(home, "footer", class_name="site-footer")
    pages = {}
    for category, (label, description) in CATEGORIES.items():
        section = element(home, "section", element_id=category, class_name="group")
        selected = selected_header(header, category)
        RootAbsoluteLinks().feed(selected + section + footer)
        url = f"{SITE}/{category}/"
        title = escape(f"{label} | Bai Liping", quote=True)
        summary = escape(description, quote=True)
        pages[Path(category) / "index.html"] = f'''<!doctype html>
<!-- Generated from the homepage by scripts/build-category-pages.py. -->
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{title}</title>
    <meta name="description" content="{summary}">
    <link rel="canonical" href="{url}">
    <meta property="og:type" content="website">
    <meta property="og:site_name" content="Bai Liping">
    <meta property="og:title" content="{title}">
    <meta property="og:description" content="{summary}">
    <meta property="og:url" content="{url}">
    <meta name="twitter:card" content="summary">
    <meta name="twitter:title" content="{title}">
    <meta name="twitter:description" content="{summary}">
    <link rel="icon" href="/favicon.ico">
    <link rel="preload" href="/assets/fonts/source-serif-4-400-700-latin.woff2" as="font" type="font/woff2" crossorigin>
    <link rel="stylesheet" href="/assets/home.css?v={STYLE_VERSION}">
  </head>
  <body>
    {selected}
    <main>
      {section}
      {footer}
    </main>
    <script src="/assets/home.js?v={SCRIPT_VERSION}"></script>
  </body>
</html>
'''
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if generated category pages are missing or stale")
    args = parser.parse_args()
    pages = build_pages((ROOT / "index.html").read_text(encoding="utf-8"))
    stale = []
    for relative, content in pages.items():
        target = ROOT / relative
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                stale.append(str(relative))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    if stale:
        parser.exit(1, "Stale category pages: " + ", ".join(stale) + "\nRun python3 scripts/build-category-pages.py\n")
    print(f"Category pages: {len(pages)} {'verified' if args.check else 'generated'}")


if __name__ == "__main__":
    main()
