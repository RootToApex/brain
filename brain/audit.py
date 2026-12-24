"""audit: 세션 트랜스크립트에서 확정 판단을 뽑아 문서 반영 여부를 판정.

흐름: 트랜스크립트 전체 → 구간 분할 → 구간별 항목 추출(병렬) → 중복 정리(기계 + LLM 1회, 검증해서 적용)
→ 항목마다 후보 수집(최근 N일 수정 문서 직접 grep + 하이브리드 검색) → 묶음 판정(병렬, 공통 문서 전문 첨부)
→ 1차 '누락'만 2차 확인(1회) → data/audit-<ts>.md + .json
"""
import glob
import json
import math
import os
import re
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import DATA, expand, load_config, short
from .indexer import build, collect
from .llm import extract_json
from .record.check import mask_secrets
from .search import load_chunks, search
from .text import jaccard, trigrams

DEFAULTS = {
    "segment_chars": 40000,   # 구간 하나의 대화 글자 수(기본). 구간이 max_segments 를 넘으면 늘린다
    "segment_overlap": 2000,  # 앞 구간 끝을 맥락으로 붙이는 글자 수(여기선 항목을 뽑지 않음)
    "max_segments": 12,       # 구간 수 상한(비용 상한). 넘으면 구간 크기를 키운다
    "segment_hard_max": 100000,
    "items_per_segment": 15,
    "turn_max_chars": 6000,   # 턴 하나 상한(붙여넣기 하나가 구간을 독차지하지 않게, 앞뒤 절반씩)
    "shell_max_chars": 1500,  # 오너가 ! 로 돌린 명령의 출력 상한
    "dedupe_jaccard": 0.6,    # 기계 중복 정리: 내용 trigram Jaccard 이 이상이면 같은 항목
    "grep_days": 7,           # 직접 grep 대상 = 이 일수 안에 수정된 문서
    "grep_hits": 5,           # 항목당 grep 후보 창 수
    "grep_per_file": 2,
    "grep_max_df": 200,       # 이보다 많은 줄에 나오는 검색어는 너무 흔해서 버림
    "search_k": 4,
    "judge_batch": 4,         # 판정 호출 1회당 항목 수(claude -p 1회 고정비 ≈ $0.09 를 나눠 쓴다)
    "max_llm_calls": 24,      # 추출 12 + 중복 정리 1 + 40항목 판정 10 + 2차 확인 1
    "shared_docs": 2,         # 판정 묶음마다 전문을 붙일 인계·메모리 문서 수(grep 점수 합 상위)
    "shared_doc_max_bytes": 16384,
    "shared_max_chars": 30000,
    "workers": 4,             # claude -p 동시 호출 수
}

_SR = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
_FRAME = re.compile(r"The report follows:\n(.*?)(?:\n</agent-message>|\Z)", re.S)
LABEL = {"user": "오너", "assistant": "클로드", "agent": "서브에이전트 보고", "meta": "클로드→스킬 호출 인자"}


def acfg(cfg=None):
    c = dict(DEFAULTS)
    c.update((cfg or {}).get("audit", {}))
    return c


def _cap(t, n):
    if len(t) <= n:
        return t
    h = n // 2
    return t[:h] + "\n…(중간 %d자 생략)…\n" % (len(t) - 2 * h) + t[-h:]


def _skill_args(txt):
    """스킬 본문(isMeta)에서 호출 인자만. 없으면 ''."""
    best = -1
    for mk in ("## User Request", "ARGUMENTS:"):
        i = txt.rfind(mk)
        if i > best:
            best, tag = i, mk
    return txt[best + len(tag):].strip() if best >= 0 else ""


def parse_transcript(path, since=None, turn_max=DEFAULTS["turn_max_chars"],
                     shell_max=DEFAULTS["shell_max_chars"]):
    """[(role, text)] — role: user(오너) / assistant / agent(서브에이전트 보고) / meta(스킬 호출 인자).
    text 블록만(tool_use·tool_result 제외). 스킬 본문·작업 알림은 버린다. since(ISO)가 있으면 그 이후 줄만."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                o = json.loads(ln)
            except ValueError:
                continue
            typ = o.get("type")
            if typ not in ("user", "assistant"):
                continue
            if since and o.get("timestamp") and o["timestamp"] < since:
                continue
            c = (o.get("message") or {}).get("content")
            if isinstance(c, str):
                txt = c
            elif isinstance(c, list):
                txt = "\n".join(b.get("text", "") for b in c
                                if isinstance(b, dict) and b.get("type") == "text")
            else:
                continue
            txt = mask_secrets(_SR.sub("", txt).strip())  # 자르기 전에 턴 단위로 가린다
            if not txt:
                continue
            role = typ
            kind = (o.get("origin") or {}).get("kind")
            if typ == "user":
                if kind == "task-notification" or txt.startswith("<task-notification>"):
                    continue
                if kind == "peer" or txt.startswith("Another Claude session sent a message"):
                    m = _FRAME.search(txt)
                    txt, role = textwrap.dedent(m.group(1) if m else txt).strip(), "agent"
                elif o.get("isMeta"):
                    txt, role = _skill_args(txt), "meta"
                elif txt.startswith(("<bash-stdout>", "<bash-stderr>")):
                    txt = _cap(txt, shell_max)
            txt = _cap(txt, turn_max)
            if txt:
                out.append((role, txt))
    return out


def render_turn(role, text):
    return "[%s] %s" % (LABEL.get(role, role), text)


def render(turns, limit=None):
    s = "\n\n".join(render_turn(r, t) for r, t in turns)
    return s[-limit:] if limit and len(s) > limit else s


def plan_segment_size(total, a):
    size = max(a["segment_chars"], int(math.ceil(total / float(a["max_segments"]))))
    return max(min(size, a["segment_hard_max"]), 2 * a["turn_max_chars"])


def segments(turns, size, overlap=0):
    """턴 경계로 대화를 size 글자 이하 구간으로 나눈다. [(맥락, 본문)] — 맥락 = 앞 구간 끝 overlap 글자."""
    segs, cur, n = [], [], 0
    for r, t in turns:
        b = render_turn(r, t)
        if cur and n + len(b) + 2 > size:
            segs.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(b)
        n += len(b) + 2
    if cur:
        segs.append("\n\n".join(cur))
    return [((segs[i - 1][-overlap:] if i and overlap else ""), s) for i, s in enumerate(segs)]


def latest_transcript(files=None, now=None, window=600, root="~/.claude/projects", record=None):
    """가장 최근 트랜스크립트. 최근 window 초 안에 수정된 게 2개 이상이면(세션 여러 개 동시 진행)
    엉뚱한 세션을 집을 수 있으므로 거부한다. record 설정의 수집 제외 폴더는 고르지 않는다."""
    from .record.collect import excluded_project
    fs = files if files is not None else glob.glob(os.path.join(expand(root), "*", "*.jsonl"))
    fs = [f for f in fs if not excluded_project(record or {}, f)]
    if not fs:
        return None
    now = now or time.time()
    recent = [f for f in fs if now - os.path.getmtime(f) <= window]
    if len(recent) >= 2:
        raise SystemExit("최근 %d분 안에 수정된 트랜스크립트가 %d개 — 다른 세션을 집을 수 있어 --latest 를 거부한다. "
                         "--transcript 로 경로를 지정하라:\n  %s" % (
                             window // 60, len(recent),
                             "\n  ".join(sorted(recent, key=os.path.getmtime, reverse=True)[:5])))
    return max(fs, key=os.path.getmtime)


def rules_section1(cfg):
    try:
        t = mask_secrets(open(expand(cfg["rules_doc"]), encoding="utf-8").read())  # 자르기 전에 가린다
    except OSError:
        return ""
    m = re.search(r"## 1\..*?(?=\n## 2\.)", t, re.S)
    return m.group(0) if m else t[:3000]


def canonical_files(cfg):
    """축별 정본(인계 <축>.md / <축>_결정.md / <축>_운영법.md)을 실제 존재하는 것만."""
    dirs = set()
    for r in cfg["roots"]:
        base = expand(r["path"])
        dirs.add(base if os.path.basename(base) == "HANDOFF" else os.path.join(base, "HANDOFF"))
        dirs.add(os.path.join(os.path.dirname(base), "HANDOFF"))
    out = []
    for d in sorted(dirs):
        for p in sorted(glob.glob(os.path.join(d, "*.md"))):
            n = os.path.basename(p)
            if not n.startswith("_") and not re.search(r"_\d{4}|원본|대조표", n):
                out.append(p)
    return out


def resolve_target(target, allowed):
    """(표시 문자열, 허용된 기존 파일 여부)."""
    t = target.strip() if isinstance(target, str) else ""
    if t:
        path = os.path.abspath(expand(t))
        if any(path == os.path.abspath(expand(p)) for p in allowed) and os.path.isfile(path):
            return short(path), True
    return "새 파일 필요(확인): %s" % (t or "?"), False


# ───────────────────────── 중복 정리 ─────────────────────────
KIND_ORDER = {"결정": 0, "지적": 1, "할일": 2, "사실": 3}
KEEP_KINDS = ("결정", "지적")


def _merge_into(rep, others):
    kws = []
    for it in [rep] + others:
        for k in it.get("keywords") or []:
            if isinstance(k, str) and k.strip() and k.strip() not in kws:
                kws.append(k.strip())
    rep = dict(rep)
    rep["keywords"] = kws[:10]
    return rep


def mech_dedupe(items, thr=DEFAULTS["dedupe_jaccard"]):
    """내용 trigram Jaccard ≥ thr 이면 같은 항목 — 뒤쪽(나중 구간) 것을 대표로 남긴다."""
    out = []
    for it in items:
        tg = trigrams(it["content"])
        for j, o in enumerate(out):
            if jaccard(tg, trigrams(o["content"])) >= thr:
                out[j] = _merge_into(it, [o])
                break
        else:
            out.append(it)
    return out


def apply_plan(items, plan):
    """LLM 정리안을 검증해 적용. (items, 제외 수)
    plan = {"same": [{"keep": k, "remove": [r, ..]}], "drop": [{"id": n, "by": m}]}
    - same: remove 의 정보가 keep 에 다 들어 있는 경우만(검색어는 keep 으로 합침)
    - drop: 뒤쪽 항목 m(> n)이 n 을 철회·완료시킨 경우만. by 가 없거나 앞쪽이면 무시(남긴다).
      결정·지적은 drop 하지 않는다(LLM 이 엉뚱한 m 을 대며 결정을 지울 수 있음 — 중복이면 same 으로만 걷힌다)."""
    n = len(items)

    def ok(i):
        return isinstance(i, int) and 0 <= i < n
    gone, drop = set(), set()
    for d in (plan or {}).get("drop") or []:
        if isinstance(d, dict) and ok(d.get("id")) and ok(d.get("by")) and d["by"] > d["id"] \
                and items[d["id"]].get("kind") not in KEEP_KINDS:
            drop.add(d["id"])
    merged = {}
    for g in (plan or {}).get("same") or []:
        if not isinstance(g, dict) or not ok(g.get("keep")):
            continue
        k = g["keep"]
        if k in gone or k in drop:
            continue
        for r in g.get("remove") or []:
            if ok(r) and r != k and r not in gone and r not in merged:
                gone.add(r)
                merged.setdefault(k, []).append(r)
    out = []
    for i, it in enumerate(items):
        if i in gone or i in drop:
            continue
        out.append(_merge_into(it, [items[r] for r in merged.get(i, [])]) if i in merged else it)
    return out, len(drop - gone)


# ───────────────────────── 직접 grep ─────────────────────────
_BACKTICK = re.compile(r"`([^`\n]{2,80})`")
_ASCII = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]{2,}(?:\([^)\s]{1,30}\))?")
_COUNT = re.compile(r"\d{2,}(?:개|건|줄|회|자|일)")  # "69개" "65줄" 같은 수량 — 흔하면 grep_max_df 가 버린다
_STOP = {"the", "and", "for", "with", "from", "this", "that", "user", "scope", "true", "false", "none",
         "md", "json", "claude", "bash", "run", "add", "file", "files", "doc", "docs"}


def keywords_of(it):
    """LLM 이 준 검색어 + 본문·인용의 `코드`·영문 식별자. 소문자 비교용."""
    out = []

    def add(k):
        k = (k or "").strip().strip("\"'")
        if len(k) >= 2 and k.lower() not in _STOP and k.lower() not in out:
            out.append(k.lower())
    for k in it.get("keywords") or []:
        if isinstance(k, str):
            add(k)
    for src in (it.get("content", ""), it.get("quote", "")):
        for m in _BACKTICK.findall(src):
            add(m)
        for m in _ASCII.findall(src):
            add(m)
        for m in _COUNT.findall(src):
            add(m)
    return out


class GrepCorpus:
    """최근 days 일 안에 수정된 audit 대상 문서(색인 범위와 같음)를 디스크에서 직접 읽어 부분문자열 검색."""

    def __init__(self, cfg, days, now=None, files=None):
        now = now or time.time()
        fs = files if files is not None else [p for p, _ in collect(cfg)]
        self.docs = []
        self._texts = {}
        for p in fs:
            try:
                if now - os.path.getmtime(p) > days * 86400:
                    continue
                lines = self.texts(p)[1].split("\n")
            except OSError:
                continue
            self.docs.append((p, lines, [l.lower() for l in lines]))
        self.nlines = sum(len(d[1]) for d in self.docs) or 1

    def texts(self, p):
        """문서의 (원문, 통째로 가린 글) — 글자 수가 같다. 문서마다 한 번만 읽는다. 읽을 수 없으면 OSError."""
        if p not in self._texts:
            with open(p, encoding="utf-8", errors="replace") as f:
                raw = f.read()
            self._texts[p] = raw, mask_secrets(raw)
        return self._texts[p]

    def masked_piece(self, p, piece):
        """색인 조각의 가린 글. 조각 경계에 걸친 시크릿은 조각만 봐서는 못 가리므로 원본에서 그 자리를 찾아 쓴다.
        파일이 아니거나(rec:) 그사이 바뀌어 못 찾으면 조각 자체를 가린다."""
        try:
            raw, masked = self.texts(p)
        except OSError:
            return mask_secrets(piece)
        i = raw.find(piece)
        return masked[i:i + len(piece)] if i >= 0 else mask_secrets(piece)

    def hits(self, kws, top=5, per_file=2, max_df=200, ctx=3):
        """[(path, start, end, matched_kws, text, score)] — 검색어 여러 개가 가까이 모인 곳 우선."""
        occ = {}
        for k in kws:
            locs = [(di, li) for di, (_, _, low) in enumerate(self.docs) for li, l in enumerate(low) if k in l]
            if 0 < len(locs) <= max_df:
                occ[k] = locs
        if not occ:
            return []
        idf = {k: math.log(1 + self.nlines / float(len(v))) for k, v in occ.items()}
        line_kws = {}
        for k, locs in occ.items():
            for loc in locs:
                line_kws.setdefault(loc, set()).add(k)
        cands = []
        for (di, li) in line_kws:
            win = set()
            for d in range(-2, 3):
                win |= line_kws.get((di, li + d), set())
            p = self.docs[di][0]
            boost = 1.5 if ("/HANDOFF/" in p or "/memory/" in p or p.endswith("CLAUDE.md")) else 1.0
            cands.append((sum(idf[k] for k in win) * boost, di, li, win))
        cands.sort(key=lambda x: (-x[0], x[1], x[2]))
        out, per, taken = [], {}, []
        for s, di, li, win in cands:
            if per.get(di, 0) >= per_file or any(di == d and abs(li - l) <= 2 * ctx for d, l in taken):
                continue
            p, lines, _ = self.docs[di]
            a, b = max(0, li - ctx), min(len(lines), li + ctx + 1)
            text = "\n".join("%d| %s" % (a + 1 + n, l[:600]) for n, l in enumerate(lines[a:b]))
            out.append((p, a + 1, b, sorted(win), text, s))
            per[di] = per.get(di, 0) + 1
            taken.append((di, li))
            if len(out) >= top:
                break
        return out


# ───────────────────────── 프롬프트 ─────────────────────────
EXTRACT = """아래는 Claude Code 세션 대화의 %d/%d 구간이다. '맥락' 부분은 앞 구간의 끝이라 참고만 하고 거기서는 항목을 뽑지 마라.
화자: [오너]=사용자 본인, [클로드]=메인 에이전트, [서브에이전트 보고]=위임받은 에이전트의 결과 보고, [클로드→스킬 호출 인자]=메인이 스킬에 넘긴 지시.
이 중 **문서(인계·메모리)에 남아야 하는** 항목만 뽑아라: 오너의 확정 결정(오너가 지시·승인한 것), 오너의 지적(실수 교훈), 실행·검증으로 확정된 사실, 남은 할 일(누가/무엇).
제외: 잡담, 중간 추측, 이미 철회·번복된 것, 클로드가 제안만 하고 오너가 받지 않은 것, '지금 돌고 있다·결과 대기' 같은 진행 중 상태(결과가 이 구간에 나오면 그 결과만, 안 나오면 남은 할 일로).
같은 결정의 이유·실행·확인은 쪼개지 말고 한 항목으로 합쳐라.
JSON 배열만 출력(없으면 []): [{"kind":"결정|지적|사실|할일","content":"한 문장","quote":"근거가 되는 대화 원문 짧게","keywords":["문서에 그대로 적혔을 법한 검색어 2~5개 — 파일명·명령·설정 키·고유명사 우선, 일반어 금지"]}]
최대 %d개.

=== 맥락(앞 구간 끝) ===
%s

=== 대화 ===
%s"""

CONSOLIDATE = """아래는 한 세션 대화를 구간별로 나눠 뽑은 항목 목록이다. 번호가 클수록 대화 뒤쪽이다. 중복만 걷어내라 — 정보를 잃는 것보다 중복이 남는 게 낫다.
1) same: 항목 r 의 정보가 항목 k 에 **전부** 들어 있을 때만 {"keep":k,"remove":[r]}. 주제가 같아도 r 에만 있는 사실·수치·결정이 하나라도 있으면 합치지 마라. 애매하면 합치지 마라.
2) drop: 앞쪽 [할일]·[사실] 항목 n 이 '진행 중·결과 대기·미확인' 상태이고 뒤쪽 항목 m 이 바로 그 일의 최종 결과일 때만 {"id":n,"by":m}. [결정]·[지적]은 drop 하지 마라. 아직 남은 할 일·미확인 사항은 drop 하지 마라.
JSON 객체만 출력: {"same":[{"keep":번호,"remove":[번호,...]}],"drop":[{"id":번호,"by":번호}]}

%s"""

JUDGE = """문서 갱신 누락을 검사한다. 세션에서 나온 항목 %d개 각각이 그 항목의 후보 문서 조각(또는 공통 문서 전문) 어딘가에 이미 적혀 있는지 판정하라.
판정 기준:
- 반영됨: 표현·위치가 달라도 항목의 핵심(무엇을 정했나 / 무엇이 사실인가 / 무슨 일이 남았나)이 후보 어딘가에 적혀 있다. 어느 문서든(인계·메모리·세션기록·블로그 자료 포함) 적혀 있으면 반영됨이다 — 위치가 마음에 안 든다는 이유로 누락으로 판정하지 마라.
  · 이유·배경·세부 수치·설정값·구현 세부가 덜 적혔다는 것만으로는 누락이 아니다(세부는 프로젝트 README·코드가 정본이다).
  · 단, 항목 안의 미확인·위험·한계(예: "과적합 가능성", "한 번 실패, 재현 안 됨", "근거가 약함")는 세부가 아니라 핵심이다 — 그것이 어디에도 없으면 그 부분은 누락이다.
  · 세션 중간의 '진행 중·결과 대기·아직 안 함' 상태는 그 최종 결과가 문서에 있으면 반영됨이다. '이 세션에서 뽑힌 전체 항목'의 뒤쪽 구간에서 그 일이 끝났거나 다른 방식으로 처리됐으면 낡은 상태이니 누락이 아니다(최종 결과가 문서에 있으면 반영됨, 아니면 그 최종 결과 항목이 따로 판정된다 → 불필요).
  · '[직접 grep]' 조각은 최근 7일 안에 고친 문서에서 핵심어로 찾은 것이니 특히 꼼꼼히 봐라.
- 불필요: 문서에 남길 대상이 아니다 — 같은 세션 뒤쪽에서 낡아진 진행 상태, 세션 안에서 끝난 일회성 실행·확인·검토 과정(리뷰가 n건 지적해 고쳤다 등), 문서·파일을 만들었다/고쳤다는 사실 자체, 결과물(코드·설정 파일)이 곧 기록인 것, 잡담성.
- 누락: 위 둘이 아니고, 핵심이 어느 후보에도 없으며, 다음 세션이 그 내용 없이 일하면 틀리거나 오너에게 다시 물어야 하는 경우만.
missing 에는 항목 안의 내용 중 빠진 부분만 적는다. 항목에 없는 후속 일·제안을 지어내지 마라.
reason 을 먼저 쓰고, verdict 는 reason 과 일치하게 고른다.
문서 배치 규칙:
%s

=== 넣을 수 있는 파일(이 목록에서만 target_file 을 골라라) ===
%s

%s

JSON 배열만 출력(항목마다 하나, id 는 항목 번호, 키 순서 그대로): [{"id":번호,"reason":"판정 근거 한 줄","verdict":"반영됨|누락|불필요","evidence":"반영됨이면 근거의 경로:줄(조각 앞의 'N|' 가 줄 번호), 아니면 빈 문자열","target_file":"누락이면 위 '넣을 수 있는 파일' 목록 중 하나의 경로 그대로. 맞는 게 없으면 빈 문자열","missing":"누락이면 빠진 내용 한 줄"}]"""


VERIFY = """문서 갱신 누락 검사의 2차 확인이다. 1차 판정이 '누락'이라고 한 항목 %d개를 다시 본다. 목적은 오판(이미 적혀 있는데 누락이라 한 것)을 걸러내는 것이다.
각 항목마다 후보 문서에서 그 핵심이 적힌 줄을 직접 찾아라.
- 반영됨: 핵심(무엇을 정했나/무엇이 사실인가/무슨 일이 남았나)이 어느 줄에든 적혀 있다. 일반론 속 예시로 적혀 있어도, 표현이 달라도 반영됨. 단 1차가 짚은 미확인·위험·한계(과적합 가능성 등)가 정말 어디에도 없으면 누락 유지. 1차 판정의 missing 문장이 항목에 없는 내용(후속 일·제안)을 덧붙였다면 그 덧붙인 부분은 무시한다.
- 불필요: 같은 세션 뒤쪽에서 낡아진 진행 상태, 세션 안에서 끝난 일회성 실행·검토 과정, 결과물 자체가 기록인 것.
- 누락: 핵심이 정말 어디에도 없고 다음 세션이 알아야 한다.
reason 을 먼저 쓰고 verdict 는 reason 과 일치하게.

%s

JSON 배열만 출력(키 순서 그대로): [{"id":번호,"reason":"찾은 줄 또는 못 찾은 이유 한 줄","verdict":"반영됨|누락|불필요","evidence":"반영됨이면 경로:줄"}]"""


def verify_missing(rows, corpus, a, meter, shared, session_list):
    """1차 '누락'만 모아 1회 재확인. rows = [(item, verdict)] → [새 verdict 또는 None(유지)]."""
    if not rows:
        return []
    blocks = []
    for n, (it, v) in enumerate(rows):
        kws = keywords_of({"content": v.get("missing", ""), "keywords": (it.get("keywords") or [])})
        hs = corpus.hits(kws + keywords_of(it), a["grep_hits"] + 3, a["grep_per_file"] + 1, a["grep_max_df"])
        ctx = "\n\n".join("--- [직접 grep] %s:%d-%d (일치: %s)\n%s" % (short(p), s_, e, ", ".join(k), t)
                           for p, s_, e, k, t, _ in hs)
        blocks.append("=== 항목 %d ===\n%s\n1차 판정 missing: %s\n1차 판정 reason: %s\n\n=== 항목 %d 의 후보 ===\n%s" % (
            n, json.dumps({k: it.get(k) for k in ("kind", "content", "quote")}, ensure_ascii=False),
            v.get("missing", ""), v.get("reason", ""), n, ctx or "(grep 결과 없음)"))
    head = ""
    if session_list:
        head += "=== 이 세션에서 뽑힌 전체 항목(최종 상태 판단용) ===\n%s\n\n" % session_list
    if shared:
        head += "=== 공통 문서 전문 ===\n%s\n\n" % "\n\n".join(shared)
    try:
        out = _verdicts(meter.ask(VERIFY % (len(rows), head + "\n\n".join(blocks))))
    except Exception:  # noqa
        return [None] * len(rows)
    by_id = _by_verdict_id(out, len(rows), meter)
    res = []
    for n in range(len(rows)):
        v = by_id.get(n)
        res.append(v if v and v.get("verdict") in ("반영됨", "불필요") else None)
    return res


# ───────────────────────── 실행 ─────────────────────────
class CallLimitReached(RuntimeError):
    pass


class Meter:
    def __init__(self, runner, max_calls=DEFAULTS["max_llm_calls"]):
        self.runner, self.calls, self.cost, self.lock = runner, 0, 0.0, threading.Lock()
        self.max_calls = max(0, int(max_calls))
        self.budget_skips = 0
        self.invalid_verdict_ids = 0

    def ask(self, prompt):
        with self.lock:
            if self.calls >= self.max_calls:
                self.budget_skips += 1
                raise CallLimitReached("모델 호출 상한 %d회 도달" % self.max_calls)
            self.calls += 1
        text, cost = self.runner(prompt)
        with self.lock:
            self.cost += cost or 0.0
        return text


def _pmap(fn, xs, workers):
    if workers <= 1 or len(xs) <= 1:
        return [fn(x) for x in xs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, xs))


def extract_items(turns, a, meter, max_items):
    """구간별 추출 → 기계 중복 정리 → (구간 2개 이상이거나 항목이 많으면) LLM 묶기. (items, stats)"""
    total = len(render(turns))
    size = plan_segment_size(total, a)
    segs = segments(turns, size, a["segment_overlap"])

    def one(i_seg):
        i, (ctx, body) = i_seg
        try:
            r = extract_json(meter.ask(EXTRACT % (i + 1, len(segs), a["items_per_segment"], ctx or "(없음)", body)))
        except Exception as e:  # noqa
            return [], "구간 %d 추출 실패: %s" % (i + 1, e)
        if not isinstance(r, list):
            return [], "구간 %d 추출 실패(JSON 아님)" % (i + 1)
        return [dict(x, seg=i + 1) for x in r if isinstance(x, dict) and x.get("content")], None

    res = _pmap(one, list(enumerate(segs)), a["workers"])
    raw = [it for its, _ in res for it in its]
    errors = [e for _, e in res if e]
    items = mech_dedupe(raw, a["dedupe_jaccard"])
    n_mech, mech_items = len(items), list(items)
    dropped, plan = 0, None
    if len(items) > 1 and (len(segs) > 1 or len(items) > max_items):
        listing = "\n".join("%d. [%s] %s" % (i, it.get("kind", "?"), it["content"]) for i, it in enumerate(items))
        try:
            plan = extract_json(meter.ask(CONSOLIDATE % listing))
            if isinstance(plan, dict):
                items, dropped = apply_plan(items, plan)
        except Exception as e:  # noqa
            errors.append("중복 묶기 실패(기계 정리만 적용): %s" % e)
    cut = 0
    if len(items) > max_items:
        order = sorted(range(len(items)), key=lambda i: (KIND_ORDER.get(items[i].get("kind"), 9), i))
        keep = set(order[:max_items])
        cut = len(items) - max_items
        items = [it for i, it in enumerate(items) if i in keep]
    return items, {"chars": total, "turns": len(turns), "segments": len(segs), "segment_chars": size,
                   "raw": len(raw), "mech": n_mech, "dropped": dropped, "cut": cut, "errors": errors,
                   "mech_items": mech_items, "plan": plan}


def _fail(it, why):
    return {"verdict": "누락", "target_file": "?", "missing": it["content"], "reason": why, "failed": True}


def _verdicts(text):
    """응답 속 verdict 객체를 모두. 배열이 깨져 있어도 객체 단위로 건진다."""
    out = extract_json(text)
    if isinstance(out, dict):
        out = [out]
    good = [v for v in out if isinstance(v, dict) and "verdict" in v] if isinstance(out, list) else []
    if good:
        return good
    dec, i, res = json.JSONDecoder(), 0, []
    while True:
        i = text.find("{", i)
        if i < 0:
            return res
        try:
            v, end = dec.raw_decode(text[i:])
        except ValueError:
            i += 1
            continue
        if isinstance(v, dict) and "verdict" in v:
            res.append(v)
        i += max(end, 1)


def _by_verdict_id(out, count, meter):
    by_id, invalid = {}, 0
    for v in out:
        raw = v.get("id")
        try:
            n = int(raw) if type(raw) is int or isinstance(raw, str) else -1
        except ValueError:
            n = -1
        if 0 <= n < count:
            if v.get("verdict") in ("반영됨", "누락", "불필요"):
                by_id[n] = v
        else:
            invalid += 1
    with meter.lock:
        meter.invalid_verdict_ids += invalid
    return by_id


def judge_batch(batch, allowed, rules, meter, shared=None, session_list="", retry=True):
    """batch = [(item, ctx_parts)] → [verdict dict] (같은 순서). 호출 1회(파싱이 빠진 항목만 단건 재시도)."""
    blocks = []
    for n, (it, parts) in enumerate(batch):
        blocks.append("=== 항목 %d ===\n%s\n\n=== 항목 %d 의 후보 조각 ===\n%s" % (
            n, json.dumps({k: it.get(k) for k in ("kind", "content", "quote")}, ensure_ascii=False),
            n, "\n\n".join(parts) or "(후보 없음)"))
    sh = "=== 공통 문서 전문(이 세션이 고친 메모 + 이 묶음 항목들의 핵심어가 많이 나온 인계·메모리 문서 — 모든 항목의 후보) ===\n%s" % (
        "\n\n".join(shared)) if shared else ""
    if session_list:
        sh = "=== 이 세션에서 뽑힌 전체 항목(최종 상태 판단용 — 판정 대상 아님. 구간 번호가 클수록 뒤) ===\n%s\n\n%s" % (
            session_list, sh)
    try:
        text = meter.ask(JUDGE % (len(batch), rules, "\n".join(short(x) for x in allowed),
                                  sh + "\n\n" + "\n\n".join(blocks)))
        out = _verdicts(text)
    except CallLimitReached as e:
        return [dict(_fail(it, str(e)), verdict="미판정") for it, _ in batch]
    except Exception as e:  # noqa
        return [_fail(it, "판정 호출 실패: %s" % e) for it, _ in batch]
    by_id = _by_verdict_id(out, len(batch), meter)
    res = []
    for n, (it, parts) in enumerate(batch):
        if n in by_id:
            res.append(by_id[n])
        elif retry and len(batch) > 1:
            res.append(judge_batch([(it, parts)], allowed, rules, meter, shared, session_list, retry=False)[0])
        else:
            res.append(_fail(it, "판정 파싱 실패"))
    return res


def candidates(it, corpus, chunks, cfg, a):
    """(후보 조각 문자열 목록, 후보 경로 목록, 검색어). 직접 grep 이 먼저, 그다음 하이브리드 검색."""
    parts, paths, fscore = [], [], {}
    kws = keywords_of(it)
    for p, s, e, hit_kws, text, sc in corpus.hits(kws, a["grep_hits"], a["grep_per_file"], a["grep_max_df"]):
        parts.append("--- [직접 grep] %s:%d-%d (일치: %s)\n%s" % (short(p), s, e, ", ".join(hit_kws), text))
        paths.append(p)
        fscore[p] = fscore.get(p, 0.0) + sc
    try:
        hs = search(it["content"], a["search_k"], chunks=chunks, cfg=cfg)
    except Exception:  # noqa
        hs = []
    for h in hs:
        text = corpus.masked_piece(h["path"], h["text"])
        body = "\n".join("%d| %s" % (h["start"] + n, l) for n, l in enumerate(text[:1500].split("\n")))
        parts.append("--- [검색] %s:%d-%d [%s]\n%s" % (short(h["path"]), h["start"], h["end"], h["heading"], body))
        paths.append(h["path"])
    return parts, paths, kws, fscore


def is_record_doc(p):
    return ("/HANDOFF/" in p or "/memory/" in p) and os.path.basename(p) != "MEMORY.md"


def _doc_body(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        lines = mask_secrets(f.read()).split("\n")
    return "\n".join("%d| %s" % (n, l) for n, l in enumerate(lines, 1))


def session_memory_files(transcript, since_ts):
    """세션 기록과 같은 프로젝트의 메모리 폴더에서 세션 시작 뒤 수정된 메모(MEMORY.md 제외) — 이 세션이 쓴 곳일 가능성이 높다."""
    d = os.path.join(os.path.dirname(os.path.abspath(transcript)), "memory")
    if since_ts is None or not os.path.isdir(d):
        return []
    fs = [p for p in glob.glob(os.path.join(d, "*.md"))
          if os.path.basename(p) != "MEMORY.md" and os.path.getmtime(p) >= since_ts]
    return sorted(fs, key=os.path.getmtime, reverse=True)


def first_timestamp(path):
    """트랜스크립트 첫 timestamp(epoch 초) 또는 None."""
    import datetime
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            try:
                ts = json.loads(ln).get("timestamp")
            except ValueError:
                continue
            if ts:
                try:
                    return datetime.datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S").replace(
                        tzinfo=datetime.timezone.utc).timestamp()
                except ValueError:
                    return None
    return None


def shared_docs(fscores, a, first=()):
    """공통 후보 문서 전문(줄 번호 포함): first(이 세션이 고친 메모) + 묶음 항목들의 grep 점수 합 상위 인계·메모리 문서."""
    tot = {}
    for fs in fscores:
        for p, sc in fs.items():
            if is_record_doc(p):
                tot[p] = tot.get(p, 0.0) + sc
    picks = list(first) + [p for p in sorted(tot, key=lambda x: -tot[x])[:a["shared_docs"]] if p not in first]
    out, used = [], 0
    for p in picks:
        try:
            if os.path.getsize(p) > a["shared_doc_max_bytes"]:
                continue
            body = _doc_body(p)
        except OSError:
            continue
        if used + len(body) > a["shared_max_chars"]:
            continue
        used += len(body)
        out.append("--- [문서 전문] %s\n%s" % (short(p), body))
    return out


def run(transcript, since=None, max_items=40, runner=None, now=None):
    t0 = time.time()
    cfg = load_config()
    if not cfg.get("record", {}).get("llm_extract", False):
        print("전체 추출 꺼짐(설정) — audit Claude 추출 생략")
        return 0
    a = acfg(cfg)
    model, to = cfg["claude_model"], cfg["claude_timeout_sec"]
    if runner is None:
        from .llm import call_claude
        runner = lambda pr: call_claude(pr, model, to, kind="audit")  # noqa: E731
    meter = Meter(runner, a["max_llm_calls"])
    turns = parse_transcript(transcript, since, a["turn_max_chars"], a["shell_max_chars"])
    if not turns:
        print("트랜스크립트에 대화 텍스트가 없다.")
        return 0
    from .indexer import document_generation
    if not os.path.exists(os.path.join(document_generation(DATA), "chunks.jsonl")):
        build(cfg)
    items, st = extract_items(turns, a, meter, max_items)
    if not items and st["errors"] and not meter.budget_skips:
        raise SystemExit("항목 추출 실패: " + "; ".join(st["errors"]))
    chunks = load_chunks()
    corpus = GrepCorpus(cfg, a["grep_days"], now=now)
    rules = rules_section1(cfg)
    canon = canonical_files(cfg)

    cands = [candidates(it, corpus, chunks, cfg, a) for it in items]
    sess_mem = session_memory_files(transcript, first_timestamp(transcript))
    if sess_mem:  # 색인에서 빠진 메모는 전문도 보내지 않는다
        indexed = {os.path.realpath(p) for p, _ in collect(cfg)}
        sess_mem = [p for p in sess_mem if os.path.realpath(p) in indexed]
    session_list = "\n".join("- (구간 %s) [%s] %s" % (it.get("seg", "?"), it.get("kind", "?"), it["content"])
                             for it in items)
    bs = max(1, int(a["judge_batch"]))
    batches = [list(range(i, min(i + bs, len(items)))) for i in range(0, len(items), bs)]

    def one(idx):
        allowed = []
        for i in idx:
            for pth in cands[i][1]:
                if pth not in allowed:
                    allowed.append(pth)
        for pth in canon:
            if pth not in allowed:
                allowed.append(pth)
        vs = judge_batch([(items[i], cands[i][0]) for i in idx], allowed, rules, meter,
                         shared_docs([cands[i][3] for i in idx], a, sess_mem), session_list)
        for v in vs:
            if not v.get("failed"):
                v["target_file"] = resolve_target(v.get("target_file"), allowed)[0]
        return vs

    verdicts = [v for vs in _pmap(one, batches, a["workers"]) for v in vs]
    # 2차 확인: 1차 '누락'(판정 실패 제외)만 다시 본다 — 이미 적힌 것을 누락이라 한 오판 거르기
    miss_idx = [i for i, v in enumerate(verdicts) if v["verdict"] == "누락" and not v.get("failed")]
    overturned = []
    if miss_idx:
        fs = {}
        for i in miss_idx:
            for pth, sc in cands[i][3].items():
                fs[pth] = fs.get(pth, 0.0) + sc
        re_v = verify_missing([(items[i], verdicts[i]) for i in miss_idx], corpus, a, meter,
                              shared_docs([fs], a, sess_mem), session_list)
        for i, nv in zip(miss_idx, re_v):
            if nv:
                overturned.append((items[i], dict(verdicts[i]), nv))
                verdicts[i] = dict(nv, first_pass=verdicts[i])
    results = [(it, v, sorted({short(p) for p in c[1]}), c[2]) for it, v, c in zip(items, verdicts, cands)]
    missing = [r for r in results if r[1]["verdict"] == "누락"]
    unjudged = [r for r in results if r[1]["verdict"] == "미판정"]
    done = [r for r in results if r[1]["verdict"] == "반영됨"]
    noneed = [r for r in results if r[1]["verdict"] == "불필요"]
    failed = sum(1 for r in missing if r[1].get("failed"))
    sec = time.time() - t0

    ts = time.strftime("%Y%m%d-%H%M%S")
    L = ["# 문서 갱신 누락 검사 (%s)" % ts, "",
         "트랜스크립트: %s" % transcript,
         "대화 %d자(턴 %d개) → 구간 %d개(구간당 ≤%d자) → 원항목 %d → 기계 중복 정리 %d → LLM 묶기 후 %d(철회·낡은 진행상태 제외 %d, 상한 초과 제외 %d)" % (
             st["chars"], st["turns"], st["segments"], st["segment_chars"], st["raw"], st["mech"],
             len(items) + st["cut"], st["dropped"], st["cut"]),
         "추출 %d건 / 반영됨 %d / 누락 %d / 불필요 %d / 미판정 %d (판정 실패 %d — 누락에 포함)" % (
             len(items), len(done), len(missing), len(noneed), len(unjudged), failed),
         "직접 grep 범위: 최근 %d일 수정 문서 %d개" % (a["grep_days"], len(corpus.docs)),
         "2차 확인: 1차 누락 %d건 중 %d건 뒤집힘" % (len(miss_idx), len(overturned)),
         "소요 %.1f초 · Claude 요청 시도 %d회 (호출 상한 %d회, 상한으로 생략 %d회) · total_cost_usd $%.4f" % (
             sec, meter.calls, meter.max_calls, meter.budget_skips, meter.cost),
         "판정 ID 오류 %d건" % meter.invalid_verdict_ids, ""]
    for e in st["errors"]:
        L.append("- ⚠ %s" % e)
    if unjudged:
        L += ["", "## 미판정"]
        for it, v, _, _ in unjudged:
            L.append("- [%s] %s — %s" % (it.get("kind", "?"), it["content"], v["reason"]))
    L += ["", "## 누락"]
    for it, v, cp, kws in missing:
        L.append("- **%s** — %s" % (v.get("target_file", "?"), v.get("missing") or it["content"]))
        L.append("  - 종류: %s · 판정 근거: %s" % (it.get("kind", "?"), v.get("reason", "")))
        L.append("  - 근거 대화: \"%s\"" % (it.get("quote") or "").replace("\n", " ")[:200])
        L.append("  - 검색어: %s" % ", ".join(kws))
        L.append("  - 확인한 후보: %s" % ", ".join(cp))
    if overturned:
        L += ["", "## 2차 확인에서 뒤집힌 1차 '누락' (확인용)"]
        for it, v1, v2 in overturned:
            L.append("- [%s] %s → **%s** — %s %s" % (it.get("kind", "?"), it["content"], v2["verdict"],
                                                    v2.get("reason", ""), v2.get("evidence") or ""))
    L += ["", "## 불필요(문서 대상 아님 판정 — 맞는지 훑어볼 것)"]
    for it, v, _, _ in noneed:
        L.append("- [%s] %s — %s" % (it.get("kind", "?"), it["content"], v.get("reason", "")))
    L += ["", "## 반영됨"]
    for it, v, _, _ in done:
        L.append("- [%s] %s — %s" % (it.get("kind", "?"), it["content"], v.get("evidence") or v.get("reason", "")))
    path = os.path.join(DATA, "audit-%s.md" % ts)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    dump = {"transcript": transcript, "stats": {k: v for k, v in st.items() if k not in ("mech_items", "plan")},
            "mech_items": st["mech_items"], "plan": st["plan"],
            "results": [{"item": it, "verdict": v, "candidates": cp, "keywords": kws} for it, v, cp, kws in results],
            "overturned": [{"item": it, "first": v1, "second": v2} for it, v1, v2 in overturned],
            "sec": sec, "calls": meter.calls, "cost_usd": meter.cost,
            "max_llm_calls": meter.max_calls, "budget_skips": meter.budget_skips,
            "invalid_verdict_ids": meter.invalid_verdict_ids}
    with open(path[:-3] + ".json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)
    print("구간 %d · 추출 %d · 반영됨 %d · 누락 %d · 불필요 %d · 미판정 %d · %.0f초 · 호출 시도 %d회 $%.2f → %s" % (
        st["segments"], len(items), len(done), len(missing), len(noneed), len(unjudged), sec, meter.calls, meter.cost, path))
    return 1 if missing or meter.budget_skips else 0
