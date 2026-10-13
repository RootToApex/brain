"""검색 시험: 질문 20개 상위 5 적중. 질문셋은 저장소에 없으므로 --qs 로 준다.

갈래: 대화/기록 원본(로컬 결정·할 일) · 최근(30일)/과거 · 원문 낱말(keyword)/바꾼 표현(para). 방식: rg(키워드) · bm25 · hybrid(임베딩 있을 때만).
판정은 정답 위치(메시지 UUID·기록 표시 ID)가 상위 5 안에 있나(strict). answer_rx 는 참고(상위 5 원문에 답 문구가 있나).
"""
import json
import os
import re
import time

from . import DATA, ROOT
from . import conv

QPATH = os.path.join(ROOT, "tests", "t4_questions.json")


def load_questions(path=QPATH):
    if not os.path.isfile(path):
        raise SystemExit("질문셋 파일이 없다(--qs 로 준다): " + path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)["questions"]


def record_search(query, k=5, mode="bm25", chunks=None):
    from .indexer import record_chunks
    from .search import search
    from . import load_config
    chunks = chunks if chunks is not None else record_chunks(load_config())
    return search(query, k, axis="기록", chunks=chunks, mode=mode, per_file=1)


def record_kw(query, k=5, chunks=None):
    """기록 원본 쪽 키워드 기준선: 키워드 종류 수 → 횟수."""
    from .indexer import record_chunks
    from . import load_config
    chunks = chunks if chunks is not None else record_chunks(load_config())
    kws = conv.keywords(query)
    sc = []
    for i, ch in enumerate(chunks):
        low = (ch["heading"] + "\n" + ch["text"]).lower()
        hit = [w for w in kws if w in low]
        if hit:
            sc.append(((len(hit), sum(low.count(w) for w in hit)), i))
    sc.sort(key=lambda x: x[0], reverse=True)
    return [dict(chunks[i], score=s[0]) for s, i in sc[:k]]


WINDOW_MIN = 15  # 같은 세션에서 정답 메시지 앞뒤 15분 = 같은 논의(일괄 규칙, 문항마다 손대지 않음)


def gold_windows(qs, corpus):
    """정답 UUID → (세션, 시각). 창 판정용."""
    from .record import parse_ts
    want = {g for q in qs for g in (q.get("gold") or [])}
    pos = {}
    for pc in corpus.pieces:
        if pc["uuid"] in want and pc["uuid"] not in pos:
            t = parse_ts(pc["ts"])
            pos[pc["uuid"]] = (pc["session_id"], t.timestamp() if t else None)
    return pos


def _hit_conv(q, rs, gw=None):
    from .record import parse_ts
    gold = set(q.get("gold") or [])
    pos = next((i for i, r in enumerate(rs, 1) if r["uuid"] in gold), None)
    rx = q.get("answer_rx")
    loose = bool(rx and any(re.search(rx, r["text"], re.I) for r in rs))
    win = None
    if gw:
        spots = [gw[g] for g in gold if g in gw and gw[g][1]]
        for i, r in enumerate(rs, 1):
            t = parse_ts(r["ts"])
            if t and any(r["session_id"] == s and abs(t.timestamp() - ts) <= WINDOW_MIN * 60 for s, ts in spots):
                win = i
                break
    return pos, loose, win


def _hit_record(q, rs):
    gold = q.get("gold_display") or []
    pos = next((i for i, r in enumerate(rs, 1) if any(r["heading"].startswith(g + " ") for g in gold)), None)
    return pos, None, pos


def conv_mode(m, query, k, corpus, days=30):
    """시험 방식 하나로 대화 검색. rg·bm25·vec·hybrid · rerank(haiku 상위 20) · mq(질문 넓히기) ·
    ce(혼합 상위 40 교차 재정렬, 앞 순위와 섞음) · mqce(넓히기 + 교차, `--ce`). 기본 검색 = mq(넓히기만)."""
    if m == "rg":
        return conv.rg_search(query, k, days=days)
    if m == "rerank":
        return conv.rerank(query, conv.search(query, 20, mode="hybrid", corpus=corpus, fresh=False))[:k]
    if m == "mq":
        return conv.deep_search(query, k, corpus=corpus, ce=False, fresh=False)
    if m == "ce":
        return conv.deep_search(query, k, corpus=corpus, expand_q=False, ce=True, keep_server=True, fresh=False)
    if m == "mqce":
        return conv.deep_search(query, k, corpus=corpus, ce=True, keep_server=True, fresh=False)
    return conv.search(query, k, mode=m, corpus=corpus, fresh=False)


def run(*a, **kw):
    """시험 실행. 교차 재정렬(ce·mqce) 방식을 쓴 시험은 끝나면 띄운 서버를 내린다.
    no_cache=True 면 질문 넓히기 캐시를 이번 실행용 빈 파일로 바꿔(끝나면 버린다) 넓히기를 새로 받는다 — 흔들림 측정용.
    그때 보고서에 넓히기 모델 호출 수(expand_calls)를 남긴다."""
    modes = kw.get("modes") or (a[2] if len(a) > 2 else ())
    no_cache = kw.pop("no_cache", False)
    old = conv.MQ_CACHE
    tmp = None
    if no_cache:
        import tempfile
        tmp = tempfile.mkdtemp(prefix="t4-mq-")
        conv.MQ_CACHE = os.path.join(tmp, "mq.json")
    try:
        rep, md = _run(*a, **kw)
        if no_cache:
            try:
                with open(conv.MQ_CACHE, encoding="utf-8") as f:
                    rep["expand_calls"] = len(json.load(f))
            except (OSError, ValueError):
                rep["expand_calls"] = 0
        return rep, md
    finally:
        conv.MQ_CACHE = old
        if tmp:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        if any(m in ("ce", "mqce") for m in modes):
            conv.ce_server_stop()


def _run(days=30, k=5, modes=("rg", "bm25"), with_all=True, out_dir=None, corpus=None, all_corpus=None, log=print,
         qpath=None, tag=""):
    qs = load_questions(qpath or QPATH)
    t0 = time.time()
    corpus = corpus or conv.Corpus()
    if with_all and all_corpus is None:
        d = os.path.join(DATA, "conv_all")
        if not os.path.exists(os.path.join(d, "meta.json")) or \
                time.time() - os.path.getmtime(os.path.join(d, "meta.json")) > 3600:
            conv.build(days=None, out_dir=d)
        all_corpus = conv.Corpus(d)
    from .indexer import record_chunks
    from . import load_config
    nch = record_chunks(load_config())
    gw = gold_windows(qs, all_corpus or corpus)
    rows = []
    for q in qs:
        rec = {"id": q["id"], "src": q["src"], "when": q["when"], "style": q["style"], "q": q["q"], "res": {}}
        for m in modes:
            t1 = time.time()
            if q["src"] == "conv":
                rs = conv_mode(m, q["q"], k, corpus, days)
                pos, loose, win = _hit_conv(q, rs, gw)
                top = [(r["uuid"][:8], r["session_id"][:8], (r["ts"] or "")[:16], r.get("via")) for r in rs]
            else:
                rs = record_kw(q["q"], k, nch) if m == "rg" else record_search(q["q"], k, m if m in ("bm25", "vec", "hybrid") else "hybrid", nch)
                pos, loose, win = _hit_record(q, rs)
                top = [r["heading"][:30] for r in rs]
            rec["res"][m] = {"pos": pos, "loose": loose, "win": win, "top": top, "sec": round(time.time() - t1, 2)}
        if with_all and q["src"] == "conv":
            rs = conv.search(q["q"], k, mode="bm25", corpus=all_corpus)
            pos, loose, win = _hit_conv(q, rs, gw)
            rec["res"]["bm25_all"] = {"pos": pos, "loose": loose, "win": win}
        rows.append(rec)
    rep = {"made_at": time.strftime("%Y-%m-%d %H:%M"), "k": k, "days": days, "corpus": corpus.meta,
           "questions": os.path.relpath(qpath or QPATH, ROOT),
           "corpus_all": all_corpus.meta if all_corpus else None, "record_rows": len(nch), "rows": rows,
           "sec": round(time.time() - t0, 1)}
    rep["summary"] = summarize(rows, list(modes) + (["bm25_all"] if with_all else []))
    out_dir = out_dir or os.path.join(DATA, "t4")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + (("-" + tag) if tag else "")
    with open(os.path.join(out_dir, "t4-%s.json" % stamp), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    md = render(rep)
    with open(os.path.join(out_dir, "t4-%s.md" % stamp), "w", encoding="utf-8") as f:
        f.write(md)
    return rep, md


def summarize(rows, modes):
    groups = {"전체": lambda r: True, "대화": lambda r: r["src"] == "conv", "기록 원본": lambda r: r["src"] == "record",
              "최근": lambda r: r["when"] == "recent", "과거": lambda r: r["when"] == "past",
              "원문 낱말": lambda r: r["style"] == "keyword", "바꾼 표현": lambda r: r["style"] == "para"}
    out = {}
    for g, f in groups.items():
        sel = [r for r in rows if f(r)]
        out[g] = {"n": len(sel)}
        for m in modes:
            have = [r for r in sel if m in r["res"]]
            out[g][m] = ("%d/%d (창 %d · 답 문구까지 %d)" % (
                sum(1 for r in have if r["res"][m]["pos"]), len(have),
                sum(1 for r in have if r["res"][m]["pos"] or r["res"][m].get("win")),
                sum(1 for r in have if r["res"][m]["pos"] or r["res"][m].get("win") or r["res"][m].get("loose")))) if have else "-"
    return out


def latency(rows, m):
    ts = [r["res"][m]["sec"] for r in rows if r["src"] == "conv" and m in r["res"] and "sec" in r["res"][m]]
    return "%.1f · %.1f" % (sum(ts) / len(ts), max(ts)) if ts else "-"


def render(rep):
    modes = [m for m in ("rg", "bm25", "hybrid", "rerank", "mq", "ce", "mqce", "bm25_all") if any(m in r["res"] for r in rep["rows"])]
    L = ["# 검색 시험 %s (%s · 상위 %d, 대화 색인 %s · 범위 %s · 조각 %d · rg 는 최근 %s일)" % (
        rep["made_at"], rep.get("questions", "tests/t4_questions.json"), rep["k"], rep["corpus"]["built_at"],
        ("최근 %s일" % rep["corpus"]["days"]) if rep["corpus"].get("days") else "남은 대화 전부", rep["corpus"]["pieces"], rep["days"]), "",
        "| 갈래 | 문항 | " + " | ".join(modes) + " |", "|---|---|" + "---|" * len(modes)]
    for g, v in rep["summary"].items():
        L.append("| %s | %d | %s |" % (g, v["n"], " | ".join(str(v.get(m, "-")) for m in modes)))
    L.append("| 대화 질문당 지연(평균·최대 초) | | %s |" % " | ".join(latency(rep["rows"], m) for m in modes))
    L += ["", "| # | 갈래 | 질문 | " + " | ".join(modes) + " |", "|---|---|---|" + "---|" * len(modes)]
    for r in rep["rows"]:
        cells = []
        for m in modes:
            x = r["res"].get(m)
            if not x:
                cells.append("-")
            elif x["pos"]:
                cells.append("%d위" % x["pos"])
            elif x.get("win"):
                cells.append("창 %d위" % x["win"])
            elif x.get("loose"):
                cells.append("답 문구")
            else:
                cells.append("✗")
        L.append("| %s | %s·%s·%s | %s | %s |" % (r["id"], r["src"], r["when"], r["style"], r["q"], " | ".join(cells)))
    L += ["", "적중 = 정답 메시지 UUID 가 상위 5 안. 창 = 정답 메시지와 같은 세션 앞뒤 %d분(같은 논의) 메시지까지. 답 문구 = 상위 5 원문에 정답 문구(answer_rx)까지 — 참고." % WINDOW_MIN,
          "bm25_all = 남아 있는 대화 전부(참고). 과거 문항은 최근 30일 색인에 원문이 없어 30일 방식에선 못 찾는 게 정상이다."]
    return "\n".join(L) + "\n"
