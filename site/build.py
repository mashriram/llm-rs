"""Builds the website: the download page, and the documentation from docs/*.md.

    pip install markdown-it-py==4.3.0
    python site/build.py OUT

docs/index.md decides what is published: its headings and links become the menu,
in that order. Files it does not link to stay out. A link that leads nowhere
stops the build.
"""

import html
import json
import re
import shutil
import sys
from pathlib import Path

from markdown_it import MarkdownIt

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
DOCS = ROOT / "docs"
REPO = "https://github.com/mashriram/llm-rs"


def slug(text, seen):
    """The anchor GitHub gives a heading, so that links work in both places."""
    base = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")
    n = seen[base] = seen.get(base, -1) + 1
    return f"{base}-{n}" if n else base


def plain(token):
    return "".join(t.content for t in token.children or [] if t.type in ("text", "code_inline"))


class Page:
    def __init__(self, path, md):
        self.path = path
        self.url = "./" if path.stem == "index" else f"{path.stem}.html"
        self.tokens = md.parse(path.read_text(encoding="utf-8"))
        self.title, self.heads, self.anchors, seen = path.stem, [], set(), {}
        for t, inline in zip(self.tokens, self.tokens[1:]):
            if t.type == "heading_open":
                text = plain(inline)
                at = slug(text, seen)
                t.attrSet("id", at)
                self.anchors.add(at)
                if t.tag == "h1":
                    self.title = text
                else:
                    self.heads.append((t.tag, at, text))
        for t in self.tokens:
            if t.type == "html_block":
                self.anchors |= set(re.findall(r'id="([^"]+)"', t.content))

    def fix_links(self, pages):
        for t in (c for t in self.tokens for c in t.children or [] if c.type == "link_open"):
            href = t.attrGet("href")
            if re.match(r"[a-z]+:", href):
                continue
            file, _, anchor = href.partition("#")
            target = (self.path.parent / file).resolve() if file else self.path
            if not target.exists():
                sys.exit(f"{self.path.name}: {href} leads nowhere")
            page = pages.get(target)
            if page is None:
                kind = "tree" if target.is_dir() else "blob"
                t.attrSet("href", f"{REPO}/{kind}/master/{target.relative_to(ROOT).as_posix()}")
                continue
            if anchor and anchor not in page.anchors:
                sys.exit(f"{self.path.name}: {page.path.name} has no heading #{anchor}")
            t.attrSet("href", (page.url if file else "") + (f"#{anchor}" if anchor else ""))

    def parts(self):
        """`(anchor, heading, text)` of each section, for the search."""
        out = [["", self.title, ""]]
        ids = iter(self.heads)
        for t, before in zip(self.tokens, [None, *self.tokens]):
            if before is not None and before.type == "heading_open":
                if before.tag != "h1":
                    _, at, text = next(ids)
                    out.append([at, text, ""])
            elif t.type == "inline":
                out[-1][2] += plain(t) + " "
            elif t.type == "fence":
                out[-1][2] += t.content + " "
        return out


def menu(index, pages):
    """`[(group, [page, ...]), ...]` from the headings and links of index.md."""
    groups, after = [], False
    for t in index.tokens:
        if t.type == "heading_open":
            after = t.tag == "h2"
        elif t.type == "inline" and after:
            groups.append((plain(t), []))
            after = False
        elif t.type == "inline" and groups:
            for link in (c for c in t.children if c.type == "link_open" and c.attrGet("href").endswith(".md")):
                groups[-1][1].append(pages[(DOCS / link.attrGet("href")).resolve()])
    return groups


def published(md):
    index = Page(DOCS / "index.md", md)
    pages = {index.path: index}
    for name in re.findall(r"\]\(([\w-]+\.md)\)", index.path.read_text(encoding="utf-8")):
        path = (DOCS / name).resolve()
        if not path.exists():
            sys.exit(f"index.md: {name} does not exist")
        pages.setdefault(path, Page(path, md))
    return index, pages


def main():
    out = Path(sys.argv[1])
    shutil.copytree(SITE, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.py", "docs.html", "__pycache__"))
    (out / "docs").mkdir(exist_ok=True)

    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    md.add_render_rule("table_open", lambda *_: '<div class="table"><table>')
    md.add_render_rule("table_close", lambda *_: "</table></div>")
    index, pages = published(md)
    groups = menu(index, pages)
    order = [index, *(p for _, ps in groups for p in ps)]
    # The colours and the logo have one home, the download page.
    front = (SITE / "index.html").read_text(encoding="utf-8")
    shared = {
        "COLORS": re.search(r"^:root\{.*$", front, re.M)[0],
        "ICON": re.search(r'^<link rel="icon".*$', front, re.M)[0],
        "LOGO": re.search(r'<svg viewBox="0 0 32 32".*?</svg>', front)[0],
    }
    template = (SITE / "docs.html").read_text(encoding="utf-8")
    link = lambda p, now: f'<a href="{p.url}"{" aria-current=page" if p is now else ""}>{html.escape(p.title)}</a>'

    for i, page in enumerate(order):
        page.fix_links(pages)
        nav = link(index, page) + "".join(
            f"<h2>{html.escape(name)}</h2>" + "".join(link(p, page) for p in ps) for name, ps in groups
        )
        heads = [h for h in page.heads if h[0] == "h2"]
        fill = {
            **shared,
            "TITLE": html.escape(page.title),
            "NAV": nav,
            "BODY": md.renderer.render(page.tokens, md.options, {}),
            "TOC": "".join(f'<a href="#{at}">{html.escape(text)}</a>' for _, at, text in heads) if len(heads) > 1 else "",
            "PREV": f'<a rel="prev" href="{order[i - 1].url}"><small>Previous</small>{html.escape(order[i - 1].title)}</a>' if i else "",
            "NEXT": f'<a rel="next" href="{order[i + 1].url}"><small>Next</small>{html.escape(order[i + 1].title)}</a>' if i + 1 < len(order) else "",
            "EDIT": f"{REPO}/edit/master/docs/{page.path.name}",
        }
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m[1]], template)
        (out / "docs" / f"{page.path.stem}.html").write_text(text, encoding="utf-8")

    found = [[p.url + (f"#{at}" if at else ""), p.title, head, " ".join(text.split())] for p in order for at, head, text in p.parts()]
    (out / "docs/search.json").write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    print(f"{len(order)} documentation pages")


main()
