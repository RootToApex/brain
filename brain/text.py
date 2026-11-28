"""토큰화·trigram·frontmatter·heading 청크 (순수 함수)."""
import math
import os
import re
import sys
from array import array
from collections import Counter

_WORD = re.compile(r"[0-9A-Za-z_]+|[가-힣]+")
_HANGUL = re.compile(r"^[가-힣]+$")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_FM_FIELD = re.compile(r"^\s*(name|description|type)\s*:\s*(.*)$")
TERMS_FILE = 'terms.sqlite3'
LEGACY_TERMS_FILE = 'terms.json'
TERMS_VERSION = 1
K1, B = 1.5, 0.75


def record_query(query):
    """기록 질문의 독립 보조어만 제거한다. 인용·식별자·의도 어절은 원형 보존."""
    stop = {"뭐로", "뭘로", "뭐라고", "하기로", "했지", "했었지", "하자고", "어떻게", "이었지", "였지"}
    # 인용 안의 공백도 그대로 둔다. 닫히지 않은 인용은 끝까지 보존한다.
    parts = re.findall(r'''(?:"(?:\\.|[^"\\])*(?:"|$)|'(?:\\.|[^'\\])*(?:'|$)|“[^”]*(?:”|$)|‘[^’]*(?:’|$)|`[^`]*(?:`|$)|[^\s"'“‘`]+)+''', query)
    kept = [p for p in parts if p.rstrip("?!") not in stop]
    return " ".join(kept) if len(kept) != len(parts) and kept else query


def tokenize(text):
    """공백/구두점 단어 + 한글 단어의 글자 bigram."""
    out = []
    for w in _WORD.findall(text.lower()):
        out.append(w)
        if _HANGUL.match(w) and len(w) >= 2:
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
    return out


def term_counts(text):
    tokens = tokenize(text)
    return len(tokens), Counter(tokens)


def chunk_terms(chunk):
    return [term_counts(chunk['text']), term_counts(chunk.get('heading', '')),
            term_counts(os.path.basename(chunk['path']))]


def add_terms(body, *fields):
    """공백으로 연결한 필드의 길이와 낱말 빈도를 합친다."""
    length, counts = body
    counts = counts.copy()
    for (size, frequencies), weight in fields:
        length += size * weight
        for word, count in frequencies.items():
            counts[word] = counts.get(word, 0) + count * weight
    return length, counts


def bm25_rank(query, docs_tokens, *, check_budget=None, term_stats=False, query_words=None):
    """낱말 목록 또는 (길이, 빈도) 행 → [(점수, idx)] 내림차순(0점 제외)."""
    q = list(dict.fromkeys(tokenize(query))) if query_words is None else query_words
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


def pack_term_numbers(numbers):
    values = array('I', numbers)
    if sys.byteorder != 'little':
        values.byteswap()
    return values.tobytes()


def read_term_numbers(raw):
    values = array('I')
    values.frombytes(raw)
    if sys.byteorder != 'little':
        values.byteswap()
    return values


def read_jsonl(path):
    """줄 단위 색인을 한 번에 파싱한다. 빈 줄은 예전과 같이 건너뛴다."""
    import json
    with open(path, 'rb') as f:
        raw = f.read()
    rows = []
    start = 0
    while start < len(raw):
        boundary = raw.find(b'\n', start + 4 * 1024 ** 2)
        end = len(raw) if boundary < 0 else boundary + 1
        block = raw[start:end].strip()
        try:
            rows.extend(json.loads(b'[' + block.replace(b'\n', b',') + b']'))
        except json.JSONDecodeError:
            rows.extend(json.loads(line) for line in block.splitlines() if line.strip())
        start = end
    return rows, raw


def read_document_chunks(directory, *, with_raw=False):
    """정해진 문서 세대의 조각을 읽고, 요청하면 통계 검증용 원본 바이트도 반환한다."""
    import json
    p = os.path.join(directory, 'chunks.jsonl')
    if not os.path.exists(p):
        raise SystemExit("data/chunks.jsonl 없음 — 먼저 `brain index`")
    if not with_raw:
        with open(p, encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    return read_jsonl(p)


def trigrams(text):
    s = re.sub(r"\s+", "", text.lower())
    if len(s) < 3:
        return {s} if s else set()
    return {s[i:i + 3] for i in range(len(s) - 2)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def parse_frontmatter(text):
    """(dict(name, description, type), body_start_line0). 없으면 ({}, 0)."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, 0
    end = None
    for i in range(1, min(len(lines), 60)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, 0
    fm = {}
    for ln in lines[1:end]:
        m = _FM_FIELD.match(ln)
        if m and m.group(1) not in fm:
            v = m.group(2).strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            fm[m.group(1)] = v
    return fm, end + 1


def clean_body(text):
    """frontmatter 키 줄(name/metadata/...)은 빼고 description 문장만 맨 앞에 둔다."""
    if not text.startswith("---"):
        return text
    fm, start = parse_frontmatter(text)
    if not start:
        return text
    body = "\n".join(text.split("\n")[start:]).strip()
    d = fm.get("description", "")
    return (d + "\n" + body) if d else body


def _description_start(lines, fm_end):
    offset = len(lines[0]) + 1
    for line in lines[1:fm_end - 1]:
        field = _FM_FIELD.match(line)
        if field and field.group(1) == 'description':
            value = field.group(2).strip()
            quoted = len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'"
            return offset + field.start(2) + quoted
        offset += len(line) + 1


def headings(lines):
    """[(줄번호1기반, 레벨, 텍스트)] — 코드펜스 안은 제외."""
    out, fence = [], False
    for i, ln in enumerate(lines, 1):
        if _FENCE.match(ln):
            fence = not fence
            continue
        if fence:
            continue
        m = _HEADING.match(ln)
        if m:
            out.append((i, len(m.group(1)), m.group(2)))
    return out


def chunk_lines(lines, max_lines=80, preamble_title=""):
    """heading 단위 청크, 길면 max_lines 단위로 자름.
    반환 [(start, end, heading, text)] 1기반 포함구간."""
    hs = headings(lines)
    bounds = []
    first = hs[0][0] if hs else len(lines) + 1
    if first > 1:
        bounds.append((1, first - 1, preamble_title))
    for idx, (ln, _lvl, txt) in enumerate(hs):
        nxt = hs[idx + 1][0] - 1 if idx + 1 < len(hs) else len(lines)
        bounds.append((ln, nxt, txt))
    chunks = []
    for s, e, h in bounds:
        if e < s:
            continue
        n = e - s + 1
        parts = (n + max_lines - 1) // max_lines
        for p in range(parts):
            ps = s + p * max_lines
            pe = min(e, ps + max_lines - 1)
            label = h if parts == 1 else "%s (%d/%d)" % (h, p + 1, parts)
            text = "\n".join(lines[ps - 1:pe])
            if text.strip():
                chunks.append((ps, pe, label, text))
    return chunks


def chunk_id(c):
    if 'vector_id' in c:
        return c['vector_id']
    key = "%s:%d-%d" % (c["path"], c["start"], c["end"])
    if 'start_char' in c:
        key += '@%d-%d' % (c['start_char'], c['end_char'])
    return key


def split_to_budget(chunk, cfg=None, overlap=None):
    """문서만 재분할한다. offset은 문자 단위이며 표시 좌표는 원문 줄이다."""
    import os
    cfg = cfg or {}
    limit = cfg.get('embed', {}).get('max_chars', 2000)
    prefix = chunk['heading'] + '\n' + os.path.basename(chunk['path']) + '\n'
    body = clean_body(chunk['text'])
    if len(prefix + body) <= limit:
        return [dict(chunk, input_version='docs-v2')]
    if limit < 2:
        raise ValueError('문자 예산은 2 이상이어야 함')
    prefix = prefix[:min(256, limit - 1)]
    budget = limit - len(prefix)
    overlap = min(cfg.get('chunk_overlap', 100) if overlap is None else overlap, budget // 4)
    if overlap < 0:
        raise ValueError('겹침은 음수일 수 없음')
    raw = chunk['text']
    fm, fm_end = parse_frontmatter(raw)
    description = fm.get('description', '')
    coordinate_shift = 0
    if fm_end:
        lines = raw.split('\n')
        raw_body = '\n'.join(lines[fm_end:])
        start = sum(len(s) + 1 for s in lines[:fm_end])
        start += len(raw_body) - len(raw_body.lstrip())
        positions = list(range(start, start + len(raw_body.strip())))
        if description:
            ds = _description_start(lines, fm_end)
            coordinate_shift = ds - raw.find(description)
            positions = list(range(ds, ds + len(description))) + [max(0, start - 1)] + positions
    else:
        positions = list(range(len(raw)))
    out, a = [], 0
    origin = chunk.get('doc_start_char', 0)
    while a < len(body):
        b = min(len(body), a + budget)
        if b < len(body):
            for boundary in ('\n\n', '\n'):
                cut = body.rfind(boundary, a + max(overlap + 1, budget // 2), b)
                if cut >= 0:
                    b = cut + len(boundary)
                    break
        coords = positions[a:b]
        out.append(dict(chunk, text=body[a:b], embed_prefix=prefix, input_version='docs-v2',
                        start_char=origin + min(coords), end_char=origin + max(coords) + 1,
                        body_start_char=a, body_end_char=b,
                        start=chunk['start'] + raw.count('\n', 0, min(coords)),
                        end=chunk['start'] + raw.count('\n', 0, max(coords))))
        if coordinate_shift and a < len(description):
            # 이전 좌표로 저장된 대기 조각도 기존 벡터를 찾을 수 있게 한다.
            old_start = min(coords) - coordinate_shift
            old_end = max(coords) - (coordinate_shift if b <= len(description) else 0)
            out[-1]['vector_id'] = chunk_id(dict(chunk, start_char=origin + old_start,
                                                end_char=origin + old_end + 1,
                                                start=chunk['start'] + raw.count('\n', 0, old_start),
                                                end=chunk['start'] + raw.count('\n', 0, old_end)))
        if b == len(body):
            break
        a = b - overlap
    for i, part in enumerate(out, 1):
        part['part'], part['parts'] = i, len(out)
    return out
