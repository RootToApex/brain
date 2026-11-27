"""BM25 검색 (한글 bigram 토큰화, 최근 문서 가중)."""
import json
import math
import os
import time
from collections import Counter

from . import DATA, load_config, short
from .embed import rrf
from .text import record_query, tokenize

K1, B = 1.5, 0.75


def load_chunks(directory=None):
    from .indexer import document_generation
    p = os.path.join(directory or document_generation(DATA), "chunks.jsonl")
    if not os.path.exists(p):
        raise SystemExit("data/chunks.jsonl 없음 — 먼저 `brain index`")
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def bm25_rank(query, docs_tokens, *, check_budget=None):
    """docs_tokens: list[list[str]] → [(점수, idx)] 내림차순(0점 제외)."""
    q = list(dict.fromkeys(tokenize(query)))
    n = len(docs_tokens)
    if not n or not q:
        return []
    tfs = []
    for i, tokens in enumerate(docs_tokens):
        if check_budget and i % 64 == 0:
            check_budget()
        tfs.append(Counter(tokens))
    avg = sum(len(t) for t in docs_tokens) / n or 1
    df = Counter()
    for i, tf in enumerate(tfs):
        if check_budget and i % 64 == 0:
            check_budget()
        for w in q:
            if w in tf:
                df[w] += 1
    res = []
    for i, tf in enumerate(tfs):
        if check_budget and i % 64 == 0:
            check_budget()
        dl = len(docs_tokens[i])
        s = 0.0
        for w in q:
            f = tf.get(w, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / avg))
        if s > 0:
            res.append((s, i))
    res.sort(key=lambda x: -x[0])
    return res


class _VectorRanking(list):
    """벡터 순위와 상위 후보에서 잘리기 전의 벡터 보유 행."""
    __slots__ = ('available',)


def _vec_ranked(query, pool, cfg, store, qvec, include_closed=False, *, document_sources=None):
    """[(코사인, pool_idx)] 또는 None(임베딩 없음/쿼리 임베딩 실패)."""
    from .embed import document_hash, document_hashes, load_store, query_vector, text_hash, vec_rank
    from .record.vectors import load_record_store, matching_rows, options, project_row, record_input
    generation = next((c.get('document_generation') for c in pool if c.get('document_generation')), None)
    if any(not c["path"].startswith("rec:") for c in pool):
        model = cfg.get("embed", {}).get("model", "bge-m3")
        if not store:
            store = (load_store(os.path.join(generation, 'vectors.f32'), os.path.join(generation, 'vectors_meta.json'),
                                model=model) if generation else load_store(model=model))
        if document_sources is not None:
            document_sources.update(store=store, generation=generation)
    records = []
    if not include_closed and options(cfg)["vectors"]:
        for i, c in enumerate(pool):
            if not c["path"].startswith("rec:"):
                continue
            meta = c.get("record") or {}
            db, key = c["path"][4:].split("/", 1)
            title = c["heading"]
            did = meta.get("id") or title.split(" ", 1)[0]
            if title.startswith(did + " "):
                title = title[len(did) + 1:]
            row = project_row(dict(page_id=key, db=meta.get("raw_db") or db, title=title,
                                   props=meta.get("props") or {}, status=meta.get("status")))
            if row:
                row["pool_idx"] = i
                records.append(row)
    record_store = load_record_store(cfg) if records else None
    if not store and not record_store:
        return None
    qv = qvec or query_vector(query, cfg)
    if not qv:
        return None
    topn = cfg.get("embed", {}).get("topn", 100)
    rows = {r["pool_idx"]: r for r in records}
    # 기존 주입 store 시험에도 현재 입력 해시를 노출하되 범용 저장소의 rec: 점수는 채택하지 않는다.
    lookup = document_hashes(store) if store else None
    document_rows = {id(c): document_hash(c, cfg, lookup) for c in pool
                     if lookup and not c["path"].startswith("rec:")}
    if document_sources is not None:
        document_sources['hashes'] = document_rows
    hs = [(i, text_hash(record_input(rows[i])) if i in rows else document_rows[id(c)])
          for i, c in enumerate(pool) if i in rows or id(c) in document_rows]
    ranked = [(s, i) for s, i in vec_rank(qv, store, hs, topn)
              if not pool[i]["path"].startswith("rec:")] if store else []
    available = {i for i, c in enumerate(pool) if id(c) in document_rows and document_rows[id(c)] in lookup[0]
                 and store['dim'] == len(qv)}
    if record_store:
        matched = matching_rows(records, record_store)
        ranked.extend(vec_rank(qv, record_store, [(r["pool_idx"], r["input_hash"]) for r in matched], topn))
        if record_store['dim'] == len(qv):
            hashes = set(record_store['hashes'])
            available.update(r['pool_idx'] for r in matched if r['input_hash'] in hashes)
    ranked.sort(key=lambda x: (-x[0], x[1]))
    result = _VectorRanking(ranked[:topn])
    result.available = available
    return result or None


def axis_ok(axis, want):
    return not want or axis == want or axis.startswith(want + ":")


class SearchResults(list):
    """기본 관련 보기가 같은 요청의 문서 조각과 벡터를 재사용할 수 있게 한다."""
    __slots__ = ('document_sources',)


def search(query, k=8, axis=None, per_file=2, chunks=None, cfg=None, now=None,
           mode="hybrid", store=None, qvec=None, weights=None, include_closed=False):
    """mode: bm25 | vec | hybrid. 임베딩이 없거나 실패하면 bm25 로 폴백.
    운영 기록 읽기 실패는 예외로 전달한다. chunks/store/qvec 는 테스트용 주입."""
    cfg = cfg or load_config()
    document_sources = None
    if chunks is None:
        chunks = load_chunks()
        document_sources = dict(chunks=chunks)
        if axis_ok("기록", axis):
            from .indexer import record_chunks
            latest = record_chunks(cfg, strict=True)
            chunks = [c for c in chunks if not c["path"].startswith("rec:")] + latest
    from .record.rows import current_search_body, is_active
    pool = []
    for c in chunks:
        if not axis_ok(c["axis"], axis):
            continue
        if c["path"].startswith("rec:"):
            meta = c.get("record") or {}
            r = {"db": meta.get("raw_db") or c["path"][4:].split("/", 1)[0], "status": meta.get("status")}
            p = meta.get("props") or {}
            body = meta.get("history_text", c["text"])
            if not include_closed:
                if not is_active(r, p):
                    continue
                if r["status"] == "일부 대체":
                    body = current_search_body(r, p)
                    if body is None:
                        continue
            c = dict(c, text=body)
        pool.append(c)
    # 제목(heading)·경로도 검색 대상에 넣는다(heading 은 2배)
    toks = [tokenize(c["heading"] + " " + c["heading"] + " " + os.path.basename(c["path"])
                     + " " + c["text"]) for c in pool]
    now = now or time.time()
    win = cfg["recency_days"] * 86400
    scored = []
    for s, i in bm25_rank(record_query(query) if axis == "기록" else query, toks):
        if now - pool[i]["mtime"] <= win:
            s *= 1 + cfg["recency_boost"]
        scored.append((s, i))
    scored.sort(key=lambda x: -x[0])
    via = "bm25"
    semantic_ids = set()
    lexical_only = {}
    if mode in ("vec", "hybrid"):
        try:
            if document_sources is None:
                vr = _vec_ranked(query, pool, cfg, store, qvec, include_closed)
            else:
                vr = _vec_ranked(query, pool, cfg, store, qvec, include_closed, document_sources=document_sources)
        except Exception:
            vr = None
        if vr:
            via = mode
            semantic_ids = {i for _, i in vr}
            if mode == "vec":
                scored = vr + [(s, i) for s, i in scored if pool[i]["path"].startswith("rec:") and i not in semantic_ids]
            else:
                topn = cfg.get("embed", {}).get("topn", 100)
                rrf_k = cfg.get("embed", {}).get("rrf_k", 60)
                lexical = [i for _, i in scored[:topn]]
                scored = rrf([lexical, [i for _, i in vr[:topn]]], rrf_k,
                             weights or cfg.get("embed", {}).get("weights", [1, 1]))
                available = getattr(vr, 'available', semantic_ids)
                lexical_only = {i: 1.0 / (rrf_k + rank) for rank, i in enumerate(lexical, 1) if i not in available}
    # 복사본(내용 해시 동일)은 한 칸으로 접고 가장 최신 것만 보인다
    from .embed import content_key
    groups, order = {}, []
    adjusted = {}
    for s_, i in scored:
        key = content_key(pool[i])
        if lexical_only:
            adjusted[key] = max(adjusted.get(key, float('-inf')), lexical_only.get(i, s_))
        if key not in groups:
            groups[key] = [s_, i, 0]
            order.append(key)
        else:
            g = groups[key]
            g[2] += 1
            if pool[i]["mtime"] > pool[g[1]]["mtime"]:
                g[1] = i
    if lexical_only:
        # 복사본 중 벡터가 있는 대표 행은 기존 점수와 동점 순서를 보존한다.
        for key, group in groups.items():
            if group[1] not in available:
                group[0] = adjusted[key]
        order.sort(key=lambda key: -groups[key][0])
    out, cnt = SearchResults(), Counter()
    out.document_sources = document_sources
    for key in order:
        s_, i, extra = groups[key]
        c = pool[i]
        if cnt[c["path"]] >= per_file:
            continue
        if 'start_char' in c and any(r['path'] == c['path'] and 'start_char' in r and
                                    c['start_char'] < r['end_char'] and r['start_char'] < c['end_char'] for r in out):
            continue
        cnt[c["path"]] += 1
        row_via = "bm25" if c["path"].startswith("rec:") and i not in semantic_ids else via
        out.append(dict(c, score=s_, via=row_via, dups=extra, key=key))
        if len(out) >= k:
            break
    return out


def excerpt(text, n=60):
    if text.startswith("---"):
        from .text import parse_frontmatter
        d = parse_frontmatter(text)[0].get("description")
        if d:
            return d[:n]
    for ln in text.split("\n"):
        t = ln.strip()
        if t.startswith(("name:", "metadata:", "type:", "node_type:")):
            continue
        if t and not t.startswith(("---", "#")) and len(t) > 3:
            return t[:n]
    return text.strip().replace("\n", " ")[:n]


def index_time():
    """문서 색인 시각(index.json generated) — 결과가 얼마나 낡았는지 보이게."""
    try:
        from .indexer import document_generation
        with open(os.path.join(document_generation(DATA), "index.json"), encoding="utf-8") as f:
            g = json.load(f).get("generated")
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(g)) if g else None
    except (OSError, ValueError):
        return None


def fmt(r):
    value = _fmt(r)
    if 'related' in r:
        from .related import fmt_related
        value += '\n' + fmt_related(r['related'], r.get('reason'))
    return value


def _fmt(r):
    if r["path"].startswith("rec:"):
        n = r.get("record") or {}
        remaining = (n.get("props") or {}).get("남은 범위")
        scope = " · 남은 범위: %s" % remaining if n.get("status") == "일부 대체" and remaining else ""
        return "기록 %s %s [%s·%s]  %.2f  로컬 원본(갱신 %s) · bin/brain-rec show %s%s  — %s" % (
            n.get("db", ""), r["heading"], n.get("status") or "-", n.get("axis") or "-", r["score"],
            (r.get("indexed_at") or "?")[:16], n.get("id", ""), scope, excerpt(r["text"], 80))
    more = "  (+%d곳)" % r["dups"] if r.get("dups") else ""
    return "%s:%d-%d  [%s]  %.2f  %s%s" % (short(r["path"]), r["start"], r["end"],
                                          r["heading"], r["score"], excerpt(r["text"]), more)
