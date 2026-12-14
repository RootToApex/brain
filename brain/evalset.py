"""검색 평가: 메모리 파일 N개 → claude -p 로 '핵심어를 피한 사용자식 질문' 생성 → recall@5·MRR 표."""
import json
import os
import random

from . import DATA, load_config
from .embed import content_key, query_vector
from .llm import extract_json, require_llm_enabled, run_claude
from .record.check import mask_secrets
from .search import load_chunks, search

PATH = os.path.join(DATA, "eval_queries.json")
WEIGHTS = [("1:1", [1, 1]), ("1:0.5", [1, 0.5]), ("0.5:1", [0.5, 1])]


def pick_files(chunks, n=30, seed=42):
    """메모리 feedback/project 파일 중 내용이 다른 n개 (시드 고정)."""
    from .indexer import document_generation
    with open(os.path.join(document_generation(DATA), "index.json"), encoding="utf-8") as f:
        recs = json.load(f)["records"]
    by_path = {}
    for c in chunks:
        by_path.setdefault(c["path"], []).append(c)
    cand, seen = [], set()
    for r in sorted(recs, key=lambda r: r["path"]):
        if not r["axis"].startswith("memory:") or r["type"] not in ("feedback", "project"):
            continue
        if os.path.basename(r["path"]) == "MEMORY.md" or r["path"] not in by_path:
            continue
        k = content_key(by_path[r["path"]][0])
        if k in seen:
            continue
        seen.add(k)
        cand.append((r, by_path[r["path"]]))
    random.Random(seed).shuffle(cand)
    return cand[:n]


def generate(n=30, seed=42, chunks=None):
    require_llm_enabled()
    chunks = chunks or load_chunks()
    picked = pick_files(chunks, n, seed)
    items = []
    for i, (r, cs) in enumerate(picked):
        items.append("[%d]\n%s\n%s" % (i, mask_secrets(r["description"]), mask_secrets(cs[0]["text"])[:500]))
    prompt = ("아래는 사용자의 메모 파일 %d개다. 각 메모에 대해, 사용자가 그 메모를 찾으려고 검색창에 칠 법한 "
              "한국어 질문 1개를 만들어라. 규칙: 메모에 나온 핵심 단어·고유명사·파일명을 거의 쓰지 말고 "
              "일상적인 다른 표현으로 돌려 말할 것. 한 문장.\n"
              "출력은 JSON 배열만: [{\"id\":0,\"q\":\"...\"}, ...]\n\n" % len(items)) + "\n\n".join(items)
    out = extract_json(run_claude(prompt, "sonnet", 600))
    qs = {int(o["id"]): o["q"] for o in out}
    res = []
    for i, (r, cs) in enumerate(picked):
        if i in qs:
            res.append({"path": r["path"], "desc": r["description"][:80], "q": qs[i],
                        "keys": sorted({content_key(c) for c in cs})})
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return res


def load_or_generate(regen=False):
    if not regen and os.path.exists(PATH):
        with open(PATH, encoding="utf-8") as f:
            return json.load(f)
    return generate()


def evaluate(regen=False, k=5, log=print):
    qs = load_or_generate(regen)
    cfg, chunks = load_config(), load_chunks()
    configs = [("bm25", "bm25", None), ("vec", "vec", None)] + \
              [("hybrid " + n, "hybrid", w) for n, w in WEIGHTS]
    rows = []
    qvecs = [query_vector(q["q"], cfg) for q in qs]
    for name, mode, w in configs:
        hits, file_hits, rr = 0, 0, 0.0
        for q, qv in zip(qs, qvecs):
            rs = search(q["q"], k, chunks=chunks, cfg=cfg, mode=mode, qvec=qv, weights=w)
            pos = next((i for i, r in enumerate(rs, 1) if r["key"] in q["keys"]), None)
            if pos:
                hits += 1
                rr += 1.0 / pos
            file_hits += any(r['path'] == q['path'] for r in rs)
        rows.append((name, hits / len(qs), file_hits / len(qs), rr / len(qs)))
        log("  %s 완료" % name)
    lines = ["| 방식 | 해시 recall@%d | 파일 recall@%d | MRR |" % (k, k), "|---|---|---|---|"]
    for name, rc, file_rc, m in rows:
        lines.append("| %s | %.3f | %.3f | %.3f |" % (name, rc, file_rc, m))
    return "\n".join(lines), len(qs)
