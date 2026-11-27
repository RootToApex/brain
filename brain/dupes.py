"""메모리 중복 묶음 탐지 → data/dupes.md"""
import json
import os

from . import DATA, load_config, short
from .text import jaccard, parse_frontmatter, trigrams


def load_memory_docs(on_skip=None):
    from .indexer import document_generation
    with open(os.path.join(document_generation(DATA), "index.json"), encoding="utf-8") as f:
        recs = json.load(f)["records"]
    docs = []
    for r in recs:
        if not r["axis"].startswith("memory:") or os.path.basename(r["path"]) == "MEMORY.md":
            continue
        try:
            with open(r["path"], encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            if on_skip is not None:
                on_skip(r["path"])
            continue
        fm, start = parse_frontmatter(text)
        body = "\n".join(text.split("\n")[start:])
        docs.append({"path": r["path"], "axis": r["axis"], "dir": r["axis"][7:],
                     "name": fm.get("name") or os.path.basename(r["path"])[:-3],
                     "description": r["description"], "type": r["type"],
                     "tg_desc": trigrams(r["description"]), "tg_body": trigrams(body)})
    return docs


def find_groups(docs, thr=0.5):
    """같은 name 이거나 description/본문 trigram Jaccard >= thr 인 쌍을 union-find 로 묶는다."""
    n = len(docs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            a, b = docs[i], docs[j]
            same = a["name"] == b["name"] and a["name"] != ""
            if not same:
                la, lb = len(a["tg_body"]), len(b["tg_body"])
                sim = False
                if a["tg_desc"] and b["tg_desc"] and jaccard(a["tg_desc"], b["tg_desc"]) >= thr:
                    sim = True
                elif la and lb and min(la, lb) / max(la, lb) >= thr \
                        and jaccard(a["tg_body"], b["tg_body"]) >= thr:
                    sim = True
                same = sim
            if same:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(docs[i])
    return sorted([g for g in groups.values() if len(g) > 1],
                  key=lambda g: (-len({d["dir"] for d in g}), -len(g)))


def run(cfg=None):
    cfg = cfg or load_config()
    docs = load_memory_docs()
    groups = find_groups(docs, cfg["dupe_jaccard"])
    L = ["# 메모리 중복 묶음 (자동 생성)", "",
         "메모리 파일 %d개 중 %d개 묶음 (같은 name 또는 trigram Jaccard ≥ %s)" %
         (len(docs), len(groups), cfg["dupe_jaccard"]), ""]
    for n, g in enumerate(groups, 1):
        dirs = sorted({d["dir"] for d in g})
        L.append("## %d. %s — 폴더 %d곳 (%s)" % (n, g[0]["name"], len(dirs), ", ".join(dirs)))
        for d in g:
            L.append("- %s [%s] — %s" % (short(d["path"]), d["type"] or "?", d["description"][:100]))
        L.append("")
    with open(os.path.join(DATA, "dupes.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return groups
