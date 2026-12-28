"""Check internal links, fragments and version navigation in a built Sphinx tree."""

from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit


class Links(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.urls = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.add(values["id"])
        for attr in ("href", "src"):
            if values.get(attr):
                self.urls.append(values[attr])


def check(root):
    pages = {path: Links(path) for path in root.rglob("*.html")}
    releases = {root / "versions" / f"{v}.html" for v in ("1.0.0", "2.0.0", "2.1.0")}
    if not releases.issubset(pages):
        raise SystemExit("Missing one or more archived releases")
    failures = []
    for path, links in pages.items():
        linked = {path}
        for url in links.urls:
            parts = urlsplit(url)
            if parts.scheme or parts.netloc:
                continue
            target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            linked.add(target)
            if not target.is_file() or (target in pages and parts.fragment and unquote(parts.fragment) not in pages[target].ids):
                failures.append(f"{path.relative_to(root)} -> {url}")
        if not releases.issubset(linked):
            failures.append(f"Missing version links in {path.relative_to(root)}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Checked {len(pages)} HTML pages including {len(releases)} archived releases.")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
