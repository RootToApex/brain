"""BM25 검색 (한글 bigram 토큰화, 최근 문서 가중)."""
import hashlib
import json
import math
import os
import sqlite3
import time
import zlib
from collections import Counter
from contextlib import closing
from pathlib import Path

from . import DATA, load_config, short, text
from .embed import rrf
from .text import record_query

K1, B = 1.5, 0.75


class _Chunks(list):
    __slots__ = ('terms', 'term_index')


class _TermIndex:
    """조각은 같은 세대의 낱말 빈도 중 질문에 있는 낱말만 읽는다."""
    def __init__(self, path, digest, count):
        self.uri = Path(path).absolute().as_uri() + '?mode=ro'
        self.digest = digest
        with closing(sqlite3.connect(self.uri, uri=True)) as con:
            version, saved_digest, lengths, variants = con.execute('SELECT * FROM snapshot').fetchone()
        self.lengths = text.read_term_numbers(lengths)
        self.variants = {int(k): v for k, v in json.loads(variants).items()}
        if ((version, saved_digest) != (text.TERMS_VERSION, digest)
                or len(self.lengths) != (count + len(self.variants)) * 3
                or any(not 0 <= i < count or not count <= j < len(self.lengths) // 3
                       for i, j in self.variants.items())):
            raise ValueError('낱말 통계 세대 불일치')

    def select(self, words, positions, heading, basename, check_budget=None):
        if not positions:
            return {}
        stats = {i: (self.lengths[i * 3] + heading * self.lengths[i * 3 + 1]
                     + basename * self.lengths[i * 3 + 2], {}) for i in positions}
        try:
            with closing(sqlite3.connect(self.uri, uri=True)) as con:
                if con.execute('SELECT version, digest FROM snapshot').fetchone() != (text.TERMS_VERSION, self.digest):
                    return {}
                for word in words:
                    if check_budget:
                        check_budget()
                    row = con.execute('SELECT hits FROM postings WHERE word=?', (word,)).fetchone()
                    if row is None:
                        continue
                    raw = zlib.decompress(row[0])
                    if len(raw) % 16:
                        return {}
                    values = iter(text.read_term_numbers(raw))
                    for i, body, title, path in zip(values, values, values, values):
                        freq = body + heading * title + basename * path
                        if freq and i in stats:
                            stats[i][1][word] = freq
        except (OSError, sqlite3.Error, zlib.error, ValueError, TypeError, IndexError):
            return {}
        return stats


def load_chunks(directory=None, *, with_terms=False):
    from .indexer import document_generation
    directory = directory or document_generation(DATA)
    p = os.path.join(directory, 'chunks.jsonl')
    if not os.path.exists(p):
        raise SystemExit("data/chunks.jsonl 없음 — 먼저 `brain index`")
    if not with_terms:
        with open(p, encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    rows, raw = text.read_jsonl(p)
    chunks = _Chunks(rows)
    digest = hashlib.sha256(raw).hexdigest()
    chunks.term_index = None
    chunks.terms = {}
    try:
        chunks.term_index = _TermIndex(os.path.join(directory, text.TERMS_FILE), digest, len(chunks))
    except (OSError, ValueError, sqlite3.Error, TypeError, AttributeError):
        chunks.terms = _load_terms(directory, chunks, digest)
    return chunks


def _load_terms(directory, chunks, digest):
    try:
        with open(os.path.join(directory, text.LEGACY_TERMS_FILE), encoding='utf-8') as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(saved, dict) or saved.get('version') != text.TERMS_VERSION or saved.get('chunks_sha256') != digest:
        return {}
    rows = saved.get('rows')
    if not isinstance(rows, list) or len(rows) != len(chunks):
        return {}
    return {id(chunk): row for chunk, row in zip(chunks, rows) if row is not None}


def bm25_rank(query, docs_tokens, *, check_budget=None, term_stats=False, query_words=None):
    """낱말 목록 또는 (길이, 빈도) 행 → [(점수, idx)] 내림차순(0점 제외)."""
    q = list(dict.fromkeys(text.tokenize(query))) if query_words is None else query_words
    n = len(docs_tokens)
    if not n or not q:
        return []
    stats = docs_tokens
    if not term_stats:
        stats = []
        for i, tokens in enumerate(docs_tokens):
            if check_budget and i % 64 == 0:
                check_budget()
            stats.append((len(tokens), Counter(tokens)))
    avg = sum(length for length, _ in stats) / n or 1
    df = Counter()
    for i, (_, tf) in enumerate(stats):
        if check_budget and i % 64 == 0:
            check_budget()
        for w in q:
            if w in tf:
                df[w] += 1
    res = []
    for i, (dl, tf) in enumerate(stats):
        if check_budget and i % 64 == 0:
            check_budget()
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
    saved_terms = {}
    term_index = None
    document_positions, recorded = {}, {}
    if chunks is None:
        chunks = load_chunks(with_terms=True)
        saved_terms = getattr(chunks, 'terms', {})
        term_index = getattr(chunks, 'term_index', None)
        document_sources = dict(chunks=chunks, terms=saved_terms, term_index=term_index)
        if term_index:
            for i, c in enumerate(chunks):
                if c['path'].startswith('rec:'):
                    recorded[c['path']] = (i, c)
                else:
                    document_positions[id(c)] = i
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
    bm25_query = record_query(query) if axis == '기록' else query
    words = list(dict.fromkeys(text.tokenize(bm25_query))) if term_index else None
    positions = []
    for c in pool:
        pos = document_positions.get(id(c))
        if pos is None and c['path'] in recorded:
            i, old = recorded[c['path']]
            if c['heading'] == old['heading']:
                if c['text'] == old['text']:
                    pos = i
                elif i in term_index.variants and c['text'] == (old.get('record') or {}).get('current_text'):
                    pos = term_index.variants[i]
        positions.append(pos)
    sparse = term_index.select(words, {p for p in positions if p is not None}, 2, 1) if term_index else {}
    stats = []
    for c, pos in zip(pool, positions):
        if pos in sparse:
            stats.append(sparse[pos])
            continue
        saved = saved_terms.get(id(c))
        if saved is None:
            stats.append(text.term_counts(c["heading"] + " " + c["heading"] + " " + os.path.basename(c["path"])
                                          + " " + c["text"]))
        else:
            body, heading, basename = saved
            stats.append(text.add_terms(body, (heading, 2), (basename, 1)))
    now = now or time.time()
    win = cfg["recency_days"] * 86400
    scored = []
    for s, i in bm25_rank(bm25_query, stats, term_stats=True, query_words=words):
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
