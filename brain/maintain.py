"""주 1회 정리 담당: 중복 메모·규칙 승격·깨진 참조 → data/maintain/<날짜>/{report.md,proposals.json}

원본 문서·메모리·~/.claude 는 읽기만 한다. 쓰는 곳은 data/ 아래뿐.
실행: python3 -m brain.maintain [--dry-run] [--max-calls N]
"""
import argparse
import datetime
import fcntl
import glob
import hashlib
import json
import os
import re
import shlex
import sys
import time
import unicodedata
from contextlib import contextmanager

from . import DATA, HOME, HOME_PROJECT, ROOT, expand, load_config, project_dir_name, short
from .dupes import find_groups, load_memory_docs
from .llm import LLM_DISABLED, extract_json
from .record.check import mask_secrets
from .text import jaccard

DEFAULTS = {
    "max_llm_calls": 8,           # 한 번 실행당 claude 호출 상한
    "promote_candidates": 16,     # 날짜 점수 상위 몇 묶음을 LLM 에 보여줄지
    "promote_batch": 8,           # 호출 1회당 묶음 수
    "rules_per_week": 5,          # 주당 승격 제안 최대
    "merges_per_week": 5,         # 주당 합침 문안 최대
    "merge_batch": 3,
    "merge_max_chars": 12000,     # 묶음 전문이 이보다 길면 수동 검토
    "passages": 3,                # 묶음마다 brain 검색으로 붙일 규칙 문서 청크 수
    "active_days": 30,            # 이 안에 수정된 문서는 '현역'
    "report_max_bytes": 3072,
    "auto_new_threshold": 10,     # --auto: 새 합침+승격 후보가 이 이상이면 정식 실행
    "auto_days": 7,               # --auto: 마지막 정식 실행 후 이 일수가 지나면 정식 실행
    "auto_deferred": 10,          # --auto: 이월(미처리) 묶음이 이 이상이면 정식 실행
    "auto_min_days": 2,           # --auto: 마지막 정식 실행 후 이 일수 안에는 어떤 경우도 조용히 종료(연쇄 실행 방지)
    "rule_line_max": 120,         # report 의 규칙 한 줄 최대 글자 수(잘라내지 않고 요약본 사용)
    "project_aliases": ["webapp", "testdemo", "acme"],
    "ended_projects": ["testdemo"],  # 규칙 승격 제안에서 제외할 프로젝트 목록
    "global_keys": ["", "~", "developer", "docs", "notes", "project", "projects", "archive"],
    "sessions_base": "~/.claude/projects",
    "copy_body_jaccard": 0.9,     # 본문 trigram Jaccard 이 이상이면 단순 복사본
    "index_max_age_hours": 24,
    "timeout_sec": 400,
    "other_home_paths": [],  # 다른 계정 홈의 경로. 이 계정에선 볼 수 없어 깨짐으로 세지 않는다
    "global_skills_glob": "~/.claude/skills/*/SKILL.md",
    "global_claude_md": "~/.claude/CLAUDE.md",
    "themes_file": "~/skill-loop/data/themes_merged.json",
}


def mcfg(cfg=None):
    c = dict(DEFAULTS)
    c.update((cfg or load_config()).get("maintain", {}))
    return c


# ───────────────────────── LLM (호출 수·비용 집계, 상한) ─────────────────────────
class BudgetExceeded(Exception):
    pass


def claude_json(prompt, model="sonnet", timeout=400, c=None):
    """claude -p --model sonnet (llm.call_claude — 사용량 관문·기록·구독 인증 환경). (text, cost_usd). 관문에 막히면 BudgetExceeded."""
    from .llm import BudgetBlocked, call_claude
    try:
        return call_claude(prompt, model, timeout, kind="maintain", c=c)
    except BudgetBlocked as e:
        raise BudgetExceeded(str(e))


class Budget:
    def __init__(self, max_calls, runner=None, timeout=400):
        self.max_calls = max_calls
        self.calls = 0
        self.cost = 0.0
        self.errors = []
        self.runner = runner or (lambda pr: claude_json(pr, "sonnet", timeout))

    def left(self):
        return self.max_calls - self.calls

    def ask(self, prompt):
        if self.calls >= self.max_calls:
            raise BudgetExceeded("호출 상한 %d 도달" % self.max_calls)
        self.calls += 1
        text, cost = self.runner(prompt)
        self.cost += cost
        return text


# ───────────────────────── 1. 중복 분류 ─────────────────────────
def classify_group(docs, thr=0.9):
    """중복 묶음을 본문 유사도로 클러스터링.
    - 본문 trigram Jaccard >= thr 인 것끼리 한 클러스터(= 폴더 이동 등으로 생긴 단순 복사본).
    - 클러스터가 1개면 kind='copy'(보관 후보), 2개 이상이면 kind='distinct'(같은 지적이 따로 저장됨 → 합침).
    각 클러스터의 대표 = 수정시각이 가장 최근인 것."""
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
            if (not a["tg_body"] and not b["tg_body"]) or jaccard(a["tg_body"], b["tg_body"]) >= thr:
                parent[find(i)] = find(j)
    cl = {}
    for i in range(n):
        cl.setdefault(find(i), []).append(docs[i])
    clusters = [sorted(c, key=lambda d: -d.get("mtime", 0)) for c in cl.values()]
    clusters.sort(key=lambda c: -c[0].get("mtime", 0))
    return {"kind": "copy" if len(clusters) == 1 else "distinct", "clusters": clusters}


def _day(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def _group_key(docs):
    return hashlib.sha1("\n".join(sorted(d["path"] for d in docs)).encode()).hexdigest()[:12]


def attach_mtime(docs):
    for d in docs:
        try:
            d["mtime"] = os.stat(d["path"]).st_mtime
        except OSError:
            d["mtime"] = 0
    return docs


def build_dupe_proposals(docs, cfg):
    thr = cfg["copy_body_jaccard"]
    groups = find_groups(docs, load_config()["dupe_jaccard"])
    archive, merges = [], []
    for g in groups:
        c = classify_group(g, thr)
        for cl in c["clusters"]:
            if len(cl) > 1:
                archive.append({"key": _group_key(cl), "name": cl[0]["name"],
                                "keep": cl[0]["path"], "keep_mtime": _day(cl[0]["mtime"]),
                                "archive": [{"path": d["path"], "mtime": _day(d["mtime"])} for d in cl[1:]],
                                "reason": "본문 동일(≥%.2f) — 폴더 이동 등으로 생긴 복사본" % thr})
        if c["kind"] == "distinct":
            reps = [cl[0] for cl in c["clusters"]]
            merges.append({"key": _group_key(g), "name": g[0]["name"],
                           "dirs": sorted({d["dir"] for d in g}),
                           "members": [{"path": d["path"], "mtime": _day(d["mtime"]), "type": d["type"]}
                                       for d in reps],
                           "merged": None, "status": "pending"})
    merges.sort(key=lambda m: (-len(m["dirs"]), -len(m["members"])))
    return archive, merges


# ───────────────────────── 4. 깨진 참조 ─────────────────────────
_TAIL = re.compile(r"[^\s`'\"<>()\[\]{}|,;*?$\\]+")
_PATH = re.compile(r"(?<![\w/.])(?:~|" + re.escape(HOME) + ")/" + _TAIL.pattern)


def _real(p, home=None):
    return os.path.expanduser(p) if home is None else p.replace("~", home, 1)


def _through_spaces(text, m, home=None):
    """이름에 공백이 든 폴더·파일이 실제로 있으면 그 이름을 지나 경로를 끝까지 잇는다."""
    start, end = m.start(), m.end()
    while text[end:end + 1] == " ":
        cut = text.rfind("/", start, end) + 1
        try:
            names = [unicodedata.normalize("NFC", n) for n in os.listdir(_real(text[start:cut], home))]  # 맥은 한글을 자모로 나눠 저장하기도 한다
        except OSError:
            break
        names = [n for n in names if len(n) > end - cut and " " in n and text.startswith(n, cut)]
        if not names:
            break
        end = cut + len(max(names, key=len))
        rest = _TAIL.match(text, end)
        end = rest.end() if rest else end
    return text[start:end]


def extract_paths(text, home=None):
    out = []
    for m in _PATH.finditer(text):
        p = _through_spaces(text, m, home).rstrip(".:…)」』,;")
        p = re.sub(r"#.*$", "", p)
        p = re.sub(r":\d+(-\d+)?$", "", p)
        if "..." in p or "…" in p or p in ("~", "~/"):
            continue
        if p.endswith(("-", "_")) or "·" in p:
            continue
        out.append(p)
    return out


_PARTICLES = ("에서", "으로", "에는", "에도", "에", "의", "를", "을", "은", "는", "이", "가", "로", "와", "과", "도", "만")


def path_exists(p, home=None):
    """있으면 True. 경로 뒤에 한국어 조사가 붙은 경우('~/Developer에서')는 조사를 떼고 다시 본다."""
    def ex(x):
        q = _real(x, home)
        return os.path.exists(q) or os.path.exists(q.rstrip("/"))
    if ex(p):
        return True
    return any(p.endswith(s) and len(p) > len(s) and ex(p[:-len(s)]) for s in _PARTICLES)


def broken_refs(text, home=None, other_home=()):
    """본문에서 존재하지 않는 경로를 찾는다. other_home 아래는 다른 계정의 홈이라 판정하지 않는다."""
    bp, seen = [], set()
    for p in extract_paths(text, home):
        if p in seen or any((p + "/").startswith(o + "/") for o in other_home):
            continue
        seen.add(p)
        if not path_exists(p, home):
            bp.append(p)
    return bp


def broken_ref_proposals():
    """인계 문서를 제외한 메모의 경로를 점검한다."""
    from .indexer import document_generation
    with open(os.path.join(document_generation(DATA), "index.json"), encoding="utf-8") as f:
        recs = json.load(f)["records"]
    mem = [r["path"] for r in recs if r["axis"].startswith("memory:")]
    files = sorted({p for p in mem if "HANDOFF" not in p.split(os.sep)})
    other_home = mcfg()["other_home_paths"]
    out = []
    for p in files:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                t = f.read()
                mtime = os.fstat(f.fileno()).st_mtime
        except OSError:
            continue
        paths = broken_refs(t, other_home=other_home)
        if paths:
            out.append({"file": p, "paths": paths, "mtime": mtime})
    return out


# ───────────────────────── 2. 규칙 승격 ─────────────────────────
def _read(p, n=None):
    try:
        with open(expand(p), encoding="utf-8", errors="replace") as f:
            t = f.read()
        return t[:n] if n else t
    except OSError:
        return ""


def _norm(s):
    return re.sub(r"[\s*`>\-#|]+", "", s)


def quote_in_corpus(quote, corpus):
    """LLM 이 댄 인용이 실제로 규칙 문서에 있는지(공백·마크다운 기호 무시) 확인 → 출처이름 또는 None."""
    q = _norm(quote or "")
    if len(q) < 8:
        return None
    for name, t in corpus.items():
        if q in _norm(t):
            return name
    return None


def load_themes(cfg):
    try:
        with open(expand(cfg["themes_file"]), encoding="utf-8") as f:
            return json.load(f)["themes"]
    except (OSError, ValueError, KeyError):
        return []



# ───────────────────────── 2-1. 복사본 보관 스크립트 (기계로 끝남) ─────────────────────────
def _workspace_missing(namespace):
    """세션 기록에서 네임스페이스에 해당하는 작업 경로 하나를 확인한 경우만 판정한다."""
    name = os.path.basename(namespace)
    paths = set()
    try:
        for filename in os.listdir(namespace):
            if not filename.endswith(".jsonl"):
                continue
            with open(os.path.join(namespace, filename), encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    cwd = row.get("cwd") if isinstance(row, dict) else None
                    if isinstance(cwd, str) and os.path.isabs(cwd) and project_dir_name(cwd) == name:
                        paths.add(cwd)
                    if len(paths) > 1:
                        return False
    except OSError:
        return False
    if not paths:
        return False
    try:
        os.lstat(next(iter(paths)))
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def plan_archive(archive):
    """작업 경로가 사라졌음을 확인한 복사본만 보관 후보로 삼는다."""
    moves, kept_active = [], 0
    missing = {}
    for a in archive:
        for x in a["archive"]:
            namespace = os.path.dirname(os.path.dirname(x["path"]))
            if namespace not in missing:
                missing[namespace] = _workspace_missing(namespace)
            if missing[namespace]:
                moves.append({"path": x["path"], "keep": a["keep"], "name": a["name"]})
            else:
                kept_active += 1
    return moves, kept_active


def _memory_index_lines(path):
    idx = os.path.join(os.path.dirname(path), "MEMORY.md")
    name = re.compile(r"(?<![\w.-])" + re.escape(os.path.basename(path)) + r"(?![\w.-])")
    try:
        with open(idx, encoding="utf-8", errors="replace") as f:
            return [ln.strip() for ln in f if name.search(ln)]
    except OSError:
        return []


def write_archive_scripts(moves, out_dir, date):
    from .indexer import atomic_write
    q = shlex.quote
    A = ["#!/bin/sh", "# 복사본 보관(%d개): 각 memory 폴더의 _보관/%s/ 로 mv. 되돌리기 = undo-archive.sh" % (len(moves), date),
         "# 보관 위치에 이미 있거나 계획 뒤 내용이 바뀐 메모는 옮기지 않고 알린다(끝에 종료 코드 1).",
         "rc=0"]
    U = ["#!/bin/sh", "# apply-archive.sh 되돌리기. 원래 위치에 새 메모가 있으면 옮기지 않고 알린다(끝에 종료 코드 1).", "rc=0"]
    todo = []
    for m in moves:
        d = os.path.join(os.path.dirname(m["path"]), "_보관", date)
        dst = os.path.join(d, os.path.basename(m["path"]))
        try:
            with open(m["path"], "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            digest = ""
        src_q, dst_q = q(m["path"]), q(dst)
        A += ["if [ -e %s ]; then" % src_q,
              "  if [ -e %s ]; then echo \"충돌: 보관 위치에 이미 있어 건너뜀: \"%s; rc=1" % (dst_q, src_q),
              "  elif [ \"$(shasum -a 256 < %s | cut -d' ' -f1)\" != %s ]; then echo \"건너뜀: 계획 뒤 내용이 바뀜: \"%s; rc=1" % (src_q, q(digest), src_q),
              "  else mkdir -p %s && mv %s %s || rc=1; fi" % (q(d), src_q, dst_q),
              "fi"]
        U += ["if [ -e %s ]; then" % dst_q,
              "  if [ -e %s ]; then echo \"충돌: 원래 위치에 새 파일이 있어 건너뜀: \"%s; rc=1" % (src_q, dst_q),
              "  else mv %s %s || rc=1; fi" % (dst_q, src_q),
              "fi"]
        for ln in _memory_index_lines(m["path"]):
            todo.append("%s: %s" % (short(os.path.join(os.path.dirname(m["path"]), "MEMORY.md")), ln[:120]))
    A += ["echo '보관 %d개 처리 끝. MEMORY.md 에서 아래 줄은 지우지 않았다 — 직접 정리(%d줄):'" % (len(moves), len(todo))]
    A += ["echo %s" % q(t) for t in todo]
    A.append("exit $rc")
    U.append("exit $rc")
    for name, lines in (("apply-archive.sh", A), ("undo-archive.sh", U)):
        p = os.path.join(out_dir, name)
        atomic_write(p, "\n".join(lines) + "\n")
        os.chmod(p, 0o755)
    return len(todo)


# ───────────────────────── 2-2. 규칙 승격 (진짜 반복만) ─────────────────────────
_ISO = re.compile(r"(?<!\d)(20\d\d)-(\d{2})-(\d{2})(?!\d)")
_MD = re.compile(r"(?<![\d-])(\d{1,2})-(\d{2})(?![\d-])")


def body_dates(text, default_year):
    out = set()
    for y, m, d in _ISO.findall(text):
        if 1 <= int(m) <= 12 and 1 <= int(d) <= 31:
            out.add("%s-%s-%s" % (y, m, d))
    stripped = _ISO.sub(" ", text)
    for m, d in _MD.findall(stripped):
        if 1 <= int(m) <= 12 and 1 <= int(d) <= 31:
            out.add("%d-%02d-%02d" % (default_year, int(m), int(d)))
    return out


def repeat_score(clusters, texts=None):
    """복사본(같은 클러스터)은 1개로 센다. 대표 메모 본문의 날짜를 모아 '서로 다른 날짜 수'가 점수.
    본문에 날짜가 없는 대표는 수정시각 날짜를 쓴다. (점수, 날짜 목록)"""
    dates = set()
    for cl in clusters:
        rep = cl[0]
        txt = texts[rep["path"]] if texts else _read(rep["path"])
        ds = body_dates(txt, datetime.datetime.fromtimestamp(rep.get("mtime", 0)).year or 2026)
        dates |= ds or {_day(rep.get("mtime", 0))}
    return len(dates), sorted(dates)


def promote_groups(docs, thr=0.9):
    fb = [d for d in docs if d["type"] == "feedback"]
    out = []
    for g in find_groups(fb, load_config()["dupe_jaccard"]):
        if len({d["dir"] for d in g}) < 2:
            continue
        cl = classify_group(g, thr)["clusters"]
        score, dates = repeat_score(cl)
        out.append({"docs": g, "clusters": cl, "score": score, "dates": dates})
    out.sort(key=lambda x: (-x["score"], -len(x["clusters"])))
    return out


class RuleIndex:
    """CLAUDE.md·rules·SKILL.md 를 청크로 쪼개 BM25 로 묶음과 가까운 몇 조각만 뽑는다(brain.search 의 bm25_rank)."""

    def __init__(self, cfg):
        from .text import chunk_lines, tokenize
        self.items = []
        files = {"CLAUDE.md": expand(cfg["global_claude_md"])}
        for p in sorted(glob.glob(expand(cfg["global_skills_glob"]))):
            files["skill:" + os.path.basename(os.path.dirname(p))] = p
        rules_dir = load_config().get("rules_dir")
        if rules_dir:
            for p in sorted(glob.glob(os.path.join(expand(rules_dir), "*.md"))):
                files["rule:" + os.path.basename(p)] = p
        self.corpus = {}
        for name, p in files.items():
            t = mask_secrets(_read(p))  # 조각으로 자르기 전에 가린다
            self.corpus[name] = t
            for s, e, h, tx in chunk_lines(t.split("\n"), 30, name):
                self.items.append((name, h, tx))
        self.toks = [tokenize(h + " " + tx) for _, h, tx in self.items]

    def top(self, query, k=3, maxc=500):
        from .search import bm25_rank
        return [(self.items[i][0], self.items[i][2][:maxc]) for _, i in bm25_rank(query, self.toks)[:k]]


def project_key(dirname, cfg=DEFAULTS):
    """메모 폴더 이름(예: Developer-webapp-web-app-project) → 프로젝트 키. 축 폴더·홈이면 전역 키."""
    s = dirname
    for pre in ("Desktop-", "Developer--archive-", "Developer-archive-",
                "Developer-projects-", "Developer-"):
        if s.startswith(pre):
            s = s[len(pre):]
            break
    flat = re.sub(r"[^a-z0-9]", "", s.lower())
    for al in cfg["project_aliases"]:
        if al in flat:
            return al
    return re.split(r"-", s)[0].lower() if re.sub(r"-", "", s) else ""


def scope_of(dirs, cfg=DEFAULTS):
    """('전역', None) 또는 ('프로젝트', 키). 출처 폴더가 한 프로젝트에만 있으면 프로젝트 범위."""
    keys = {project_key(d, cfg) for d in dirs}
    if len(keys) == 1:
        k = next(iter(keys))
        if k not in cfg["global_keys"]:
            return "프로젝트", k
    return "전역", None


def recent_session(dirs, days, base, now=None):
    """그 프로젝트 폴더들의 세션 기록(*.jsonl)이 최근 days 일 안에 있으면 True."""
    now = now or time.time()
    for d in dirs:
        full = HOME_PROJECT if d == "~" else HOME_PROJECT + "-" + d
        for f in glob.glob(os.path.join(expand(base), full, "*.jsonl")):
            try:
                if now - os.stat(f).st_mtime <= days * 86400:
                    return True
            except OSError:
                pass
    return False


PROMOTE_PROMPT = """너는 사용자의 전역 규칙 관리자다. 아래 [묶음]은 서로 다른 프로젝트 폴더의 auto-memory 에 흩어져 있는 같은 종류의 피드백(사용자 지적)이다. 각 묶음에는 현재 전역 규칙 문서에서 검색한 [가까운 규칙 조각]이 붙어 있다.
묶음마다 판정하라.
1) 규칙으로 올릴 **rule**(한국어, 메모에 있는 내용만. 새 사실 금지), **rule_short**(rule 을 의미 그대로 **한 문장, 100자 이내, 마침표로 끝**나게 요약. 문장을 중간에 끊지 마라), **근거 요약 2문장 이내**.
2) 그 규칙이 [가까운 규칙 조각]에 **이미 있는지**. 있으면 covered=true, covered_quote 에 그 조각의 문장을 **원문 그대로** 복사하고 covered_where 에 조각의 출처 이름(CLAUDE.md / skill:<이름> / rule:<파일>).
3) [주제 목록]에서 가장 가까운 id 를 theme_id 로(없으면 null).
출력은 JSON 배열만: [{"id":"g1","rule":"...","rule_short":"...","evidence":"...","covered":false,"covered_where":null,"covered_quote":null,"theme_id":null}]

[주제 목록]
%(themes)s

[묶음]
%(groups)s
"""

MERGE_PROMPT = """아래 [묶음]은 같은 주제를 다른 시점/폴더에서 따로 저장한 auto-memory 들이다(내용이 완전히 같지는 않다). 각 메모는 전문이다(잘리지 않았다).
묶음마다 **합친 메모 문안 1개**를 한국어로 써라. 각 메모에 있는 내용만 쓰고 새 사실을 지어내지 마라. 충돌하면 수정시각이 더 최근인 쪽을 따르고 충돌 사실을 한 줄로 적어라. 원문이 잘렸다는 말은 쓰지 마라.
형식은 메모 파일 본문(마크다운)만. 출력은 JSON 배열만: [{"id":"m1","merged":"..."}]

[묶음]
%(groups)s
"""

_TRUNC = re.compile(r"(잘려|잘렸|잘린|옮기지\s*못|못\s*옮|원본이\s*중간|내용이\s*없다|누락되어\s*있)")


def _group_text(gid, docs, per=900, extra=""):
    parts = ["### %s" % gid]
    for d in docs:
        parts.append("- 경로: %s (수정 %s)\n%s" % (short(d["path"]), _day(d.get("mtime", 0)),
                                                  mask_secrets(_read(d["path"]))[:per].strip()))
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def _closed_project(scope, project, dirs, cfg):
    return scope == "프로젝트" and (project in cfg.get("ended_projects", []) or
                                  not recent_session(dirs, cfg["active_days"], cfg["sessions_base"]))


def _batch_answers(text, ids, field):
    def expected(value):
        return (isinstance(value, list) and
                all(isinstance(a, dict) and isinstance(a.get("id"), str) for a in value) and
                any(a["id"] in ids and isinstance(a.get(field), str) for a in value))

    answers = extract_json(text, expected)
    if answers is None:
        raise ValueError("요청한 ID와 %s 항목을 담은 JSON 배열을 찾지 못했습니다" % field)
    return {a["id"]: a for a in answers if a["id"] in ids and isinstance(a.get(field), str)}


def run_promote(cands, budget, cfg, state_done, ridx=None):
    """cands: promote_groups() 결과(점수 내림차순). 날짜 점수 >=2 만 LLM 에 보내고, 규칙 문서에 없는 것 중 상위 N개만 제안."""
    ridx = ridx or RuleIndex(cfg)
    themes = load_themes(cfg)
    theme_ids = {t["id"] for t in themes}
    themes_txt = "\n".join("%s: %s" % (t["id"], t["topic"]) for t in themes)
    pool, closed = [], []
    for c in cands:
        if c["score"] < 2:
            continue
        dirs = sorted({d["dir"] for d in c["docs"]})
        c["scope"], c["project"] = scope_of(dirs, cfg)
        if _closed_project(c["scope"], c["project"], dirs, cfg):
            closed.append({"name": c["docs"][0]["name"], "project": c["project"], "score": c["score"],
                           "paths": [d["path"] for d in c["docs"]][:3]})
            continue
        pool.append(c)
    pool.sort(key=lambda c: (_group_key(c["docs"]) in state_done, -c["score"]))
    pool = pool[:cfg["promote_candidates"]]
    stats = {"total": len(cands), "score_ok": len([c for c in cands if c["score"] >= 2]), "sent": 0,
             "closed": closed}
    stats["sent"] = len(pool)
    results = []
    for bi in range(0, len(pool), cfg["promote_batch"]):
        batch = pool[bi:bi + cfg["promote_batch"]]
        ids = {"g%d" % (k + 1): c for k, c in enumerate(batch)}
        blocks = []
        for i, c in ids.items():
            reps = [cl[0] for cl in c["clusters"]]
            q = " ".join([c["docs"][0]["name"], c["docs"][0]["description"]] +
                         [_read(r["path"], 250) for r in reps[:2]])
            ps = ridx.top(q, cfg["passages"])
            extra = "[가까운 규칙 조각]\n" + "\n".join("(%s) %s" % (n, t.replace("\n", " ")) for n, t in ps)
            blocks.append(_group_text(i, reps, 700, extra))
        try:
            prompt = PROMOTE_PROMPT % {"themes": themes_txt, "groups": "\n\n".join(blocks)}
            by = _batch_answers(budget.ask(prompt), ids, "rule")
        except BudgetExceeded:
            break
        except Exception as e:  # noqa
            budget.errors.append("promote 배치: %s" % e)
            continue
        for i, c in ids.items():
            a = by.get(i)
            if not a:
                continue
            where = quote_in_corpus(a.get("covered_quote"), ridx.corpus) if a.get("covered") else None
            if c["scope"] == "프로젝트":
                where = None  # 프로젝트 범위 지적은 전역 문서 유무로 '이미 있음' 판정하지 않는다
                a["covered"] = False
            covered = bool(a.get("covered")) and where is not None
            tid = a.get("theme_id") if a.get("theme_id") in theme_ids else None
            results.append({
                "key": _group_key(c["docs"]), "name": c["docs"][0]["name"], "rule": a.get("rule", ""),
                "rule_short": a.get("rule_short", ""), "scope": c["scope"], "project": c["project"],
                "evidence": a.get("evidence", ""), "score": c["score"], "dates": c["dates"],
                "sources": [{"path": d["path"], "dir": d["dir"], "mtime": _day(d.get("mtime", 0))}
                            for cl in c["clusters"] for d in cl[:1]],
                "covered": covered, "covered_where": where, "theme_id": tid,
                "check_note": ("'이미 있음' 인용을 규칙 문서에서 못 찾음 — 직접 확인" if a.get("covered") and not covered else None)})
    new = sorted([r for r in results if not r["covered"]], key=lambda r: -r["score"])
    stats["covered"] = len([r for r in results if r["covered"]])
    return new[:cfg["rules_per_week"]], [r for r in results if r["covered"]], stats


def _merge_too_large(merge, cfg):
    return sum(len(_read(m["path"])) for m in merge["members"]) > cfg["merge_max_chars"]


def run_merges(merges, budget, cfg, state_done, docs_by_path):
    ordered = sorted(merges, key=lambda m: (m["key"] in state_done,))
    take, deferred = [], []
    for m in ordered:
        if _merge_too_large(m, cfg):
            m["status"] = "too-large"
            continue
        (take if len(take) < cfg["merges_per_week"] else deferred).append(m)
    rejected = 0
    bs = cfg["merge_batch"]
    for i in range(0, len(take), bs):
        batch = take[i:i + bs]
        ids = {"m%d" % (k + 1): m for k, m in enumerate(batch)}
        txt = "\n\n".join(_group_text(i2, [docs_by_path[x["path"]] for x in m["members"]], cfg["merge_max_chars"])
                          for i2, m in ids.items())
        try:
            by = _batch_answers(budget.ask(MERGE_PROMPT % {"groups": txt}), ids, "merged")
        except BudgetExceeded:
            deferred.extend(batch)
            continue
        except Exception as e:  # noqa
            budget.errors.append("merge 배치: %s" % e)
            deferred.extend(batch)
            continue
        for i2, m in ids.items():
            merged = by.get(i2, {}).get("merged", "")
            if not merged.strip():
                budget.errors.append("merge 배치: %s 합침 문안 누락" % m["key"])
                deferred.append(m)
            elif _TRUNC.search(merged):
                m["status"] = "rejected-truncation"
                rejected += 1
                deferred.append(m)
            else:
                m["merged"], m["status"] = merged, "written"
                m["masked"] = any(mask_secrets(t) != t for t in (_read(x["path"]) for x in m["members"]))
    return deferred, rejected


# ───────────────────────── 상태(다음 주 이월) ─────────────────────────
def _state_path():
    return os.path.join(DATA, "maintain", "state.json")


def load_state():
    return _load(_state_path())


def _save_json(path, value):
    from .indexer import atomic_write
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=1))


def save_state(st):
    _save_json(_state_path(), st)


@contextmanager
def _exclusive_lock(path):
    with open(path, "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


class MaintainBusy(RuntimeError):
    pass


# ───────────────────────── 깨진 참조 분류 ─────────────────────────
def split_broken(B, now=None, active_days=30):
    """현역(HANDOFF 또는 최근 active_days 일 내 수정 메모) vs 옛 문서(보관 메모)."""
    now = now or time.time()
    act, old = [], []
    for b in B:
        (act if b.get("handoff") or now - b.get("mtime", 0) <= active_days * 86400 else old).append(b)
    return act, old


def _n(b):
    return len(b["paths"])


# ───────────────────────── 리포트 ─────────────────────────
def one_line_rule(r, maxlen=120):
    """report 용 규칙 한 줄: 전체 문장만 쓴다(자르지 않음). 못 만들면 None → details 에만 둔다."""
    for cand in (r.get("rule_short"), r.get("rule")):
        t = (cand or "").strip().replace("\n", " ")
        if cand is r.get("rule") and re.search(r"[.!?]\s+\S", t):
            continue  # 여러 문장이면 한 문장 요약(rule_short)이나 첫 문장만 쓴다
        if t and len(t) <= maxlen and re.search(r"[.!?다요음임]$|다\.$", t):
            return t
    t = (r.get("rule") or "").strip()  # 첫 문장이 완결이고 짧으면 사용
    m = re.match(r"^(.+?[.!?])(\s|$)", t)
    if m and len(m.group(1)) <= maxlen:
        return m.group(1)
    return None


def render_report(date, dry, P, stats, cfg=None, mechanical_only=False):
    """report.md: 오너가 1분에 읽는 결정 3~5개만(3KB 이내). 상세는 details.md."""
    cfg = cfg or DEFAULTS
    A = P["archive_plan"]
    mw = [m for m in P["merges"] if m["status"] == "written"]
    R, C = P["rules"], P["rules_covered"]
    act, old = split_broken(P["broken_refs"], active_days=cfg["active_days"])
    od = "data/maintain/%s%s" % (date, "-dry" if dry else "")
    RG = [r for r in R if r.get("scope", "전역") == "전역"]
    RP = [r for r in R if r.get("scope") == "프로젝트"]
    D = []  # (결정 한 줄, 규칙 문장 후보)
    if RG:
        D.append(("**전역 규칙 승격 %d개** — 서로 다른 날짜에 반복된 지적. 채택하면 `~/.claude/CLAUDE.md` 에 한 줄씩 추가(내가 쓰지 않음)" % len(RG), RG))
    if RP:
        D.append(("**프로젝트 규칙 %d개** — 한 프로젝트(%s)에서만 나온 지적. 전역이 아니라 그 프로젝트의 CLAUDE.md 또는 메모리에 반영" % (
            len(RP), ", ".join(sorted({r["project"] for r in RP}))), RP))
    if mw:
        D.append(("**합친 메모 %d개** — 같은 주제가 따로 저장된 것. 채택하면 대표 메모를 합친 문안으로 교체(%s%s)" % (
            len(mw), ", ".join(m["name"] for m in mw[:3]), " 외 %d" % (len(mw) - 3) if len(mw) > 3 else ""), None))
    if sum(_n(b) for b in act):
        D.append(("**현역 문서 깨진 참조 %d건**(파일 %d개) — 경로가 사라짐. 고치거나 지울지는 `details.md` §4" % (
            sum(_n(b) for b in act), len(act)), None))
    D = D[:cfg.get("max_decisions", 5)]  # 결정은 항상 5개 이하
    L = ["# 정리 리포트 %s%s" % (date, " (dry-run)" if dry else ""), ""]
    if mechanical_only:
        L.extend(["기계 판정만 실행했습니다. 모델 단계는 건너뛰었습니다.", ""])
    L.append("## 이번 주 결정")
    sub = []
    for i, (txt, rs) in enumerate(D, 1):
        L.append("%d. %s" % (i, txt))
        if rs:
            sub.append((len(L), rs))
    if not D:
        L.append("(결정 없음)")
    L.append("")
    if C:
        tc = {}
        for r in C:
            tc[r["theme_id"] or "(주제 미연결)"] = tc.get(r["theme_id"] or "(주제 미연결)", 0) + 1
        L.append("규칙은 있는데 안 지켜지는 중이면 skill-loop 대상 %d건: %s" % (len(C), ", ".join(
            "`%s`×%d" % kv for kv in sorted(tc.items(), key=lambda kv: -kv[1])[:3])))
    L.append("옛 인계 문서는 읽기 전용이라 점검하지 않는다.")
    L.append("옛 문서의 깨진 참조 %d건(보관 메모 %d개)은 무시해도 됨." % (sum(_n(b) for b in old), len(old)))
    if stats.get("memory_skipped"):
        L.append("건너뛴 메모 파일 %d개(사라졌거나 읽을 수 없음)." % stats["memory_skipped"])
    if A["moves"]:
        L.append("실행만 하면 되는 것: 복사본 %d개 보관(되돌리기 `undo-archive.sh`) — `bash %s`" % (
            len(A["moves"]), shlex.quote(os.path.join(ROOT, od, "apply-archive.sh"))))
    nx = stats.get("deferred") or ""
    L.append("실행: %.0f초 · 호출 %d/%d · $%.2f%s · 상세 `%s/details.md`" % (
        stats["sec"], stats["calls"], stats["max_calls"], stats["cost"], (" · 이월 " + nx) if nx else "", od))
    L.append("다 보면 `brain notify --ack`")
    def build(k):
        LL = list(L)
        shown = 0
        inserts = []
        for pos, rs in sub:
            lines = []
            for r in rs:
                t = one_line_rule(r, cfg["rule_line_max"])
                if t and shown < k:
                    lines.append("   - " + t)
                    shown += 1
            inserts.append((pos, lines))
        for pos, lines in reversed(inserts):
            LL[pos:pos] = lines
        return "\n".join(LL) + "\n"
    out = build(10)
    k = 10
    while len(out.encode("utf-8")) > cfg["report_max_bytes"] and k > 0:
        k -= 1
        out = build(k)
    return out


def render_details(date, dry, P, stats, cfg=None):
    cfg = cfg or DEFAULTS
    A = P["archive_plan"]
    M, R, C = P["merges"], P["rules"], P["rules_covered"]
    act, old = split_broken(P["broken_refs"], active_days=cfg["active_days"])
    L = ["# 주간 정리 상세 %s%s" % (date, " (dry-run)" if dry else ""), ""]
    L.append("## 1-a. 복사본 보관 (스크립트 apply-archive.sh)")
    L.append("- 보관 대상 %d개 · 작업 경로가 살아 있거나 확인할 수 없는 복사본 %d개 제외 · MEMORY.md 에 남는 줄 %d개(직접 정리)" % (
        len(A["moves"]), A["kept_active"], A["index_lines"]))
    for a in P["archive"]:
        L.append("- **%s** 유지 `%s` / 후보 %s" % (a["name"], short(a["keep"]), len(a["archive"])))
    L.append("")
    L.append("## 1-b. 합침 (이번 주 문안 %d / 후보 %d묶음)" % (len([m for m in M if m["status"] == "written"]), len(M)))
    for m in M:
        status = "too-large · 길이 초과로 수동 검토" if m["status"] == "too-large" else m["status"]
        L.append("#### %s — 폴더 %s [%s]" % (m["name"], ", ".join(m["dirs"]), status))
        for x in m["members"]:
            L.append("- `%s` (%s, %s)" % (short(x["path"]), x["mtime"], x["type"] or "?"))
        if m["status"] == "written":
            L.append("")
            if m.get("masked"):
                L.append("> (가려진 값이 있으니 `*` 로 바뀐 부분은 원본에서 옮길 것)")
            L.extend("> " + ln for ln in m["merged"].split("\n"))
        L.append("")
    L.append("## 2. 규칙 승격 (같은 지적이 서로 다른 날짜 2회+, 복사본은 1개로 계산)")
    ps = P["promote_stats"]
    L.append("- feedback 묶음 %s개 중 날짜 점수 ≥2 %s개 → LLM 판정 %s개 → 규칙 문서에 없음 %d개 제안(주당 최대 %d)" % (
        ps.get("total", 0), ps.get("score_ok", 0), ps.get("sent", 0), len(R), cfg["rules_per_week"]))
    for r in R:
        L.append("- **규칙**[%s%s]: %s" % (r.get("scope", "전역"), "·" + r["project"] if r.get("project") else "", r["rule"]))
        L.append("  - 근거: %s (날짜 %d개: %s)" % (r["evidence"], r["score"], ", ".join(r["dates"][:6])))
        L.append("  - 출처: " + "; ".join("`%s`(%s)" % (short(s["path"]), s["mtime"]) for s in r["sources"][:4]))
        if r["check_note"]:
            L.append("  - ⚠ %s" % r["check_note"])
    L.append("")
    cl = ps.get("closed", [])
    L.append("### 끝난 프로젝트의 반복 지적 %d건 (종료 목록 또는 최근 %d일 세션 없음, 참고용)" %
             (len(cl), cfg["active_days"]))
    for c in cl:
        L.append("- [%s] %s (날짜 %d개) `%s`" % (c["project"], c["name"], c["score"], short(c["paths"][0])))
    L.append("")
    L.append("### 규칙 있음 → skill-loop 대상 %d건" % len(C))
    for r in C:
        L.append("- %s → %s · skill-loop 주제 `%s`" % (r["rule"], r["covered_where"], r["theme_id"] or "(연결 못 찾음)"))
    L.append("")
    L.append("옛 인계 문서는 읽기 전용이라 점검하지 않는다.")
    L.append("")
    L.append("## 4. 깨진 참조 — 현역 문서 %d개(최근 %d일 수정 메모)" % (len(act), cfg["active_days"]))
    for b in act:
        items = ["`%s`" % p for p in b["paths"][:8]]
        more = _n(b) - len(items)
        L.append("- `%s`: %s%s" % (short(b["file"]), ", ".join(items), " … 외 %d건" % more if more > 0 else ""))
    L.append("")
    L.append("옛 문서(%d일 넘게 안 고친 보관 메모) %d개 / %d건 — 목록은 proposals.json 의 broken_refs" %
             (cfg["active_days"], len(old), sum(_n(b) for b in old)))
    L.append("")
    L.append("## 실행 기록")
    L.append("- 소요 %.1f초 · claude 호출 %d회(상한 %d) · total_cost_usd 합 $%.4f%s" % (
        stats["sec"], stats["calls"], stats["max_calls"], stats["cost"],
        " · 오류: " + " | ".join(stats["errors"]) if stats["errors"] else ""))
    return "\n".join(L) + "\n"


# ───────────────────────── 실행 ─────────────────────────
def ensure_index(cfg):
    from .indexer import document_generation
    ip = os.path.join(document_generation(DATA), "index.json")
    age_h = (time.time() - os.stat(ip).st_mtime) / 3600 if os.path.exists(ip) else 1e9
    if age_h > cfg["index_max_age_hours"]:
        from .indexer import atomic_write, build
        rec = {"checked": datetime.datetime.now().isoformat(timespec="seconds")}
        try:
            result = build(embed=True, daytime=True)
            rec["result"] = result
            rec["index"] = "skipped" if result.get("skipped") else "success"
            emb = result.get("embed", {})
            rec["embed"] = ("failed" if result.get("embed_error") else
                            "skipped" if result.get("skipped") or "embed" not in result or emb.get("skipped") else "success")
            rec["detail"] = result.get("embed_error") or result.get("skipped") or emb.get("skipped") or ""
        except Exception as e:
            rec.update(index="failed", embed="skipped", detail="%s: %s" % (type(e).__name__, e))
        path = os.path.join(DATA, "maintain", "index_refresh.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_write(path, json.dumps(rec, ensure_ascii=False, indent=1))


def index_refresh_warning():
    """최근 문서 갱신의 미해결 실패·건너뜀: 다음 성공까지 시작 주입·상태 점검에 표시."""
    rec = _load(os.path.join(DATA, "maintain", "index_refresh.json"))
    if (rec.get("index") == "success" and rec.get("embed") == "skipped"
            and "야간 처리 대기" in (rec.get("detail") or "")):
        from .indexer import DAYTIME_DOCS_COMPLETE, document_generation
        if os.path.isfile(os.path.join(document_generation(DATA), DAYTIME_DOCS_COMPLETE)):
            return None
    if rec.get("index") in ("failed", "skipped") or rec.get("embed") in ("failed", "skipped"):
        return "⚠ 문서 갱신 %s: 색인 %s · 임베딩 %s · %s" % (
            rec.get("checked", ""), rec["index"], rec["embed"], rec.get("detail") or "임베딩 결과 없음")
    return None


def run(dry_run=False, max_calls=None, runner=None, today=None):
    state_path = _state_path()
    base = os.path.dirname(state_path)
    os.makedirs(base, exist_ok=True)
    with _exclusive_lock(os.path.join(base, ".maintain.lock")) as locked:
        if not locked:
            raise MaintainBusy("다른 정리 작업이 실행 중입니다.")
        return _run(dry_run, max_calls, runner, today, state_path)


def _run(dry_run, max_calls, runner, today, state_path):
    from .indexer import atomic_write

    t0 = time.time()
    source_cfg = load_config()
    use_llm = not dry_run and source_cfg.get("record", {}).get("llm_extract", False)
    cfg = mcfg(source_cfg)
    if max_calls is not None:
        cfg["max_llm_calls"] = max_calls
    today = today or datetime.date.today()
    date = today.isoformat()
    ensure_index(cfg)
    out_dir = os.path.join(os.path.dirname(state_path), date + ("-dry" if dry_run else ""))
    os.makedirs(out_dir, exist_ok=True)
    budget = Budget(cfg["max_llm_calls"] if use_llm else 0, runner, cfg["timeout_sec"])
    state = _load(state_path)
    done = set(state.setdefault("done", {}))

    skipped = []
    docs = attach_mtime(load_memory_docs(on_skip=skipped.append))
    by_path = {d["path"]: d for d in docs}
    archive, merges = build_dupe_proposals(docs, cfg)
    moves, kept_active = plan_archive(archive)
    idx_lines = write_archive_scripts(moves, out_dir, date)
    broken = broken_ref_proposals()
    rules, covered, pstats, rejected = [], [], {}, 0
    if use_llm:
        cands = promote_groups(docs, cfg["copy_body_jaccard"])
        rules, covered, pstats = run_promote(cands, budget, cfg, done)
        _, rejected = run_merges(merges, budget, cfg, done, by_path)
        for r in rules + covered:
            state["done"][r["key"]] = date
        for m in merges:
            if m["status"] == "written":
                state["done"][m["key"]] = date
    else:
        for m in merges:
            if _merge_too_large(m, cfg):
                m["status"] = "too-large"
    nd = sum(m["status"] not in ("written", "too-large") for m in merges)
    stats = {"calls": budget.calls, "max_calls": budget.max_calls, "cost": budget.cost,
             "errors": budget.errors, "memory_skipped": len(skipped),
             "llm_disabled": not dry_run and not use_llm,
             "deferred": "" if dry_run or not nd else "합침 %d묶음" % nd}
    P = {"date": date, "dry_run": dry_run, "archive": archive, "merges": merges,
         "archive_plan": {"moves": moves, "kept_active": kept_active, "index_lines": idx_lines},
         "rules": rules, "rules_covered": covered, "promote_stats": pstats,
         "broken_refs": broken, "merge_rejected_truncation": rejected}
    stats["sec"] = time.time() - t0
    _save_json(os.path.join(out_dir, "proposals.json"), dict(P, stats=stats))
    atomic_write(os.path.join(out_dir, "details.md"), render_details(date, dry_run, P, stats, cfg))
    atomic_write(os.path.join(out_dir, "report.md"), render_report(date, dry_run, P, stats, cfg, mechanical_only=not use_llm))
    if use_llm:
        cutoff = (today - datetime.timedelta(days=56)).isoformat()
        state["done"] = {k: v for k, v in state["done"].items() if v >= cutoff}
        state["seen"] = {"merge": [m["key"] for m in merges if m["status"] != "too-large"],
                         "promote": _promote_keys(cands, cfg)}
    if not dry_run:
        state["last_run"] = datetime.datetime.now().isoformat(timespec="seconds")
        _save_json(state_path, state)
    return P, stats, out_dir


# ───────────────────────── --auto: 기계 점검 → 기준 넘을 때만 정식 실행 ─────────────────────────
def _promote_keys(cands, cfg):
    """승격 후보 키: 날짜 점수 ≥2, 끝난 프로젝트(최근 세션 없음)는 제외."""
    out = []
    for c in cands:
        if c["score"] < 2:
            continue
        dirs = sorted({d["dir"] for d in c["docs"]})
        scope, project = scope_of(dirs, cfg)
        if _closed_project(scope, project, dirs, cfg):
            continue
        out.append(_group_key(c["docs"]))
    return out


def mechanical_check(cfg, today, state):
    """LLM 없이 새 후보 수를 센다. 반환 숫자 dict. seen 이 없으면(첫 점검) 현재 후보로 시드하고 새 것은 0."""
    skipped = []
    docs = attach_mtime(load_memory_docs(on_skip=skipped.append))
    _, merges = build_dupe_proposals(docs, cfg)
    pk = _promote_keys(promote_groups(docs, cfg["copy_body_jaccard"]), cfg)
    mk = [m["key"] for m in merges if not _merge_too_large(m, cfg)]
    seeded = "seen" not in state
    seen = state.get("seen") or {"merge": mk, "promote": pk}
    act, _old = split_broken(broken_ref_proposals(), active_days=cfg["active_days"])
    done = set(state.get("done", {}))
    return {"new_merge": len(set(mk) - set(seen["merge"])), "new_promote": len(set(pk) - set(seen["promote"])),
            "deferred": len([k for k in mk + pk if k not in done]),
            "broken_active": sum(_n(b) for b in act), "memory_skipped": len(skipped),
            "seeded": seeded, "_seed": {"merge": mk, "promote": pk}}


def days_since_last_run(state, path, now=None):
    now = now or time.time()
    lr = state.get("last_run")
    try:
        t = datetime.datetime.fromisoformat(lr).timestamp() if lr else os.stat(path).st_mtime
    except (OSError, ValueError):
        return None
    return (now - t) / 86400


def auto_decide(c, days, cfg):
    """(정식 실행 여부, 사유). days=None 이면 한 번도 안 돌린 것."""
    if days is None:
        return True, "정식 실행 기록 없음"
    if days < cfg["auto_min_days"]:
        return False, "마지막 정식 실행 %.1f일 전 — 최소 간격 %s일 미만" % (days, cfg["auto_min_days"])
    new = c["new_merge"] + c["new_promote"]
    if new >= cfg["auto_new_threshold"]:
        return True, "새 합침·승격 후보 %d ≥ %d" % (new, cfg["auto_new_threshold"])
    if days >= cfg["auto_days"]:
        return True, "마지막 정식 실행 후 %.1f일 ≥ %d" % (days, cfg["auto_days"])
    if c["deferred"] >= cfg["auto_deferred"]:
        return True, "이월 묶음 %d ≥ %d" % (c["deferred"], cfg["auto_deferred"])
    return False, "기준 미달(새 후보 %d, %.1f일, 이월 %d)" % (new, days, c["deferred"])


def auto(cfg=None, check_fn=None, run_fn=None, today=None, state_path=None, now=None):
    """매일 색인·임베딩 갱신 후 기계 점검. 기준을 넘을 때만 정식 실행(run_fn)."""
    state_path = state_path or _state_path()
    base = os.path.dirname(state_path)
    os.makedirs(base, exist_ok=True)
    with _exclusive_lock(os.path.join(base, ".maintain.lock")) as locked:
        if not locked:
            return False, "다른 정리 작업이 실행 중입니다.", {}, None
        return _auto(cfg, check_fn, run_fn, today, state_path, now)


def _auto(cfg, check_fn, run_fn, today, state_path, now):
    cfg = cfg or mcfg(load_config())
    ensure_index(cfg)
    today = today or datetime.date.today()
    state = _load(state_path)
    c = (check_fn or mechanical_check)(cfg, today, state)
    days = days_since_last_run(state, state_path, now)
    go, why = auto_decide(c, days, cfg)
    if c.get("seeded") and not go and "seen" not in state:  # 첫 점검 시드 저장
        state["seen"] = c["_seed"]
        _save_json(state_path, state)
    rec = {k: v for k, v in c.items() if k != "_seed"}
    rec.update({"checked": datetime.datetime.now().isoformat(timespec="seconds"), "days_since_last_run": days,
                "ran": False, "reason": why})
    check_path = os.path.join(os.path.dirname(state_path), "last_check.json")
    _save_json(check_path, rec)
    res = None
    if go:
        try:
            res = run_fn() if run_fn is not None else _run(False, None, None, today, state_path)
        except Exception as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
            _save_json(check_path, rec)
            raise
        rec["ran"] = True
        _save_json(check_path, rec)
    return go, why, rec, res


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"done": {}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain.maintain", description="정리 담당(제안 파일만 만든다)")
    ap.add_argument("--dry-run", action="store_true", help="LLM 없이 기계 판정만 실행")
    ap.add_argument("--auto", action="store_true", help="기계 점검 후 기준을 넘을 때만 정식 실행(매일 launchd 용)")
    ap.add_argument("--max-calls", type=int, help="LLM 호출 상한(기본 maintain.max_llm_calls=8)")
    a = ap.parse_args(argv)
    if a.auto:
        go, why, rec, res = auto()
        warning = index_refresh_warning()
        if warning:
            print(warning, file=sys.stderr)
        if not go:
            if warning:
                return 1
            print("조용히 종료: %s | %s" % (why, json.dumps(
                {k: rec[k] for k in ("new_merge", "new_promote", "deferred", "broken_active", "memory_skipped") if k in rec},
                ensure_ascii=False)))
            return 0
        P, st, d = res
        print("정식 실행(%s) → %s/report.md  (%.1fs · 호출 %d회 · $%.4f)" % (why, short(d), st["sec"], st["calls"], st["cost"]))
        return 1 if warning else 0
    try:
        P, st, d = run(a.dry_run, a.max_calls)
    except MaintainBusy as e:
        print(str(e), file=sys.stderr)
        return 1
    if st["llm_disabled"]:
        print(LLM_DISABLED, file=sys.stderr)
    print("→ %s/report.md  (%.1fs · 호출 %d회 · $%.4f)" % (short(d), st["sec"], st["calls"], st["cost"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
