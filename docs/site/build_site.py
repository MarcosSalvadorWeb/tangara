"""Build the documentation site and refresh docs/site/published (the folder GitHub Pages serves).

    python docs/site/build_site.py            # Sphinx build + post-processing
    python docs/site/build_site.py --assets   # also re-run make_assets.py first (slow)

The published copy is plain static HTML: no Sphinx sources, no build info, and no folders whose name starts
with an underscore (they are renamed, and every reference to them is rewritten), so it can be served by any
static host. Images are part of the published copy and must be committed with it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
SOURCE = SITE / "source"
BUILD = SITE / "_build" / "html"
PUBLISHED = SITE / "published"
RENAME = {"_static": "static", "_images": "images", "_modules": "modules"}
DROP = {"_sources", ".buildinfo", "objects.inv", ".doctrees"}
TEXT = {".html", ".js", ".css", ".json", ".svg"}


def build() -> None:
    if "--assets" in sys.argv:
        subprocess.run([sys.executable, str(SITE / "make_assets.py")], check=True, cwd=SITE.parents[1])
    shutil.rmtree(BUILD, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "sphinx", "-b", "html", "-q", "-W", "--keep-going",
                    str(SOURCE), str(BUILD)], check=True)


def publish() -> None:
    shutil.rmtree(PUBLISHED, ignore_errors=True)
    shutil.copytree(BUILD, PUBLISHED, ignore=shutil.ignore_patterns(*DROP, "*.map", "*.txt"))
    for old, new in RENAME.items():
        if (PUBLISHED / old).exists():
            (PUBLISHED / old).rename(PUBLISHED / new)
    renamed_pages = {}
    for page in PUBLISHED.rglob("_*.html"):
        target = page.with_name(page.name.lstrip("_"))
        page.rename(target)
        renamed_pages[page.name] = target.name
    pattern = re.compile(r"(?<![\w.-])(" + "|".join(map(re.escape, RENAME)) + r")/")
    for path in PUBLISHED.rglob("*"):
        if path.suffix not in TEXT:
            continue
        text = path.read_text(encoding="utf-8")
        new = pattern.sub(lambda m: RENAME[m.group(1)] + "/", text)
        for old, target in renamed_pages.items():
            new = new.replace(f"/{old}", f"/{target}").replace(f'"{old}', f'"{target}')
        if new != text:
            path.write_text(new, encoding="utf-8")
    (PUBLISHED / ".nojekyll").write_text("")
    images = sum(1 for _ in PUBLISHED.rglob("*.png"))
    pages = sum(1 for _ in PUBLISHED.rglob("*.html"))
    print(f"published: {pages} pages, {images} images -> {PUBLISHED.relative_to(SITE.parents[1])}")


if __name__ == "__main__":
    build()
    publish()
