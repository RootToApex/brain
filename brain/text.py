"""토큰화·trigram·frontmatter·heading 청크 (순수 함수)."""
import re

_WORD = re.compile(r"[0-9A-Za-z_]+|[가-힣]+")
_HANGUL = re.compile(r"^[가-힣]+$")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def tokenize(text):
    """공백/구두점 단어 + 한글 단어의 글자 bigram."""
    out = []
    for w in _WORD.findall(text.lower()):
        out.append(w)
        if _HANGUL.match(w) and len(w) >= 2:
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
    return out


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
        m = re.match(r"^\s*(name|description|type)\s*:\s*(.*)$", ln)
        if m and m.group(1) not in fm:
            v = m.group(2).strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            fm[m.group(1)] = v
    return fm, end + 1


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
