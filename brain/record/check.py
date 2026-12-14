"""노션으로 보낼 대상과 내용의 쓰기 직전 검사.

시크릿: 노션에 안 보냄. 원문은 로컬에만, 행에 '원문 생략(시크릿)' + 원문 위치.
단어(codex|코덱스): 바꾼 문장을 '요약'으로 표시 + '원문 생략(단어)' + 원문 위치.
필수 칸: 저장 거부.
허용 목록: 대상 ID 가 목록 밖이면 '대상 거부'(호출 안 함).
"""
import datetime
import re

# 비밀 탐지 패턴 일부는 gitleaks(https://github.com/gitleaks/gitleaks)의 기본 규칙에서 옮겼다. 허가 고지:
#
# MIT License
#
# Copyright (c) 2019 Zachary Rice
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
_PEM_HEAD = r"-----BEGIN[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----"
_PEM_END = r"-----END[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----"
_PEM_NEAR = r"(?:(?!-----(?:BEGIN|END))[\s\S]){0,200}?"  # 줄마다 붙은 파일명·로그 시각·주석, '(중략)' 같은 끼어든 글
_PEM_LINE = r"(?![-_+/]{4})(?:[A-Za-z0-9+/]{60,}|[A-Za-z0-9_-]{60,})"
_PEM_GAP = r"(?:\\[nrt]|[^A-Za-z가-힣])"
_PEM_FIELD = r"(?:Proc-Type|DEK-Info|Version|Comment|Charset|Hash|Cipher)[ \t]*:[ \t]*[\x20-\x21\x23-\x5b\x5d-\x7e]*"
_PEM_SHORT = r"[A-Za-z0-9+/]{16,}={0,2}"
_PEM_TAIL = r"[A-Za-z0-9+/]{1,15}={0,2}(?=[ \t>]*(?:\r?\n|\\[nrt]|[\"']|\Z))"
_PEM_REST = "(?:%s*(?:%s|%s))*(?:%s*%s)?(?:%s*%s)?" % (_PEM_GAP, _PEM_FIELD, _PEM_SHORT, _PEM_GAP, _PEM_TAIL, _PEM_GAP, _PEM_END)
# 머리줄 뒤 가까이에 열쇠 한 줄(60자 넘게 이어진 글자)이 나오면 이어지는 데까지, 아니면 바로 붙은 짧은 열쇠 모양까지.
# 머리줄·끝줄을 말로만 언급한 글은 열쇠 줄이 없어 뒤가 남는다
_PEM = "%s(?:(?:%s%s)+(?:%s%s|%s[A-Za-z0-9+/]{20,}={0,2}|%s)|%s)" % (
    _PEM_HEAD, _PEM_NEAR, _PEM_LINE, _PEM_NEAR, _PEM_END, _PEM_NEAR.replace("200", "60"), _PEM_REST, _PEM_REST)

SECRET_PATTERNS = [
    ("aws-access-key", r"\b(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b"),
    ("github-pat", r"\bghp_[0-9A-Za-z]{36}\b"),
    ("github-fine-grained", r"\bgithub_pat_[0-9A-Za-z_]{82}\b"),
    ("github-oauth", r"\bgh[ousr]_[0-9A-Za-z]{36}\b"),
    ("slack-token", r"\bxox[baprs]-[0-9A-Za-z-]{10,}"),
    ("slack-webhook", r"https://hooks\.slack\.com/services/[A-Za-z0-9+/]{40,}"),
    ("anthropic-key", r"\bsk-ant-(?:api|admin)\d{2}-[A-Za-z0-9_-]{80,}"),
    ("openai-key", r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}T3BlbkFJ[A-Za-z0-9_-]{20,}"),
    ("openai-key-generic", r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}\b"),
    ("gcp-api-key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("stripe-key", r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{24,}\b"),
    ("notion-token", r"\b(?:secret_[A-Za-z0-9]{43}|ntn_[A-Za-z0-9]{40,})\b"),
    # PEM 개인키: 머리줄만이 아니라 본문까지, 뒤에 오는 보통 문장은 남긴다
    ("private-key", _PEM),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ("generic-assignment", r"(?i)\b(?:api[_-]?key|secret|token|passw(?:or)?d|access[_-]?key)\b[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-+/=]{16,}"),
    # 한국어 키워드 할당: "비번: …", "비밀번호는 …", "토큰 = …", "API 키: …". 값은 영숫자·기호 한 덩어리(비번류 6자+·숫자 포함, 키·토큰 12자+)
    ("ko-password", r"(?:비번|비밀번호|패스워드|암호)\s*(?:(?:은|는|이|가)\s*)?(?:[:=：]\s*)?[\"'`]?(?=[!-~]*\d)[A-Za-z0-9_\-+/=!@#$%^&*.]{6,}"),
    ("ko-token-key", r"(?:토큰|(?:API|api|시크릿|비밀|액세스|접근|인증|개인|서비스)\s*키)\s*(?:(?:은|는|이|가)\s*)?[:=：]\s*[\"'`]?[A-Za-z0-9_\-+/=.]{12,}"),
    # 단독 '키:'·'키=' 할당. 앞에 낱말이 붙은 식별자('기록 키'·'요청 키'·'정렬 키' 등 — 같은 줄 낱말 + 공백 0~2칸)는 뺀다.
    # 수식어가 키 이름인 경우('API 키')는 위 ko-token-key 가 잡는다.
    ("ko-bare-key", r"(?<![\w])(?<![\w][ \t])(?<![\w][ \t][ \t])키\s*(?:(?:은|는|이|가)\s*)?[:=：]\s*[\"'`]?[A-Za-z0-9_\-+/=.]{12,}"),
]
_SECRET_RX = [(n, re.compile(p)) for n, p in SECRET_PATTERNS]
WORD_RX = re.compile(r"codex|코덱스", re.I)  # 밖으로 나가는 사본에는 검토 도구 이름 대신 역할을 적는다

TEXT_PROPS_SKIP = {"기록 키"}


def find_secrets(text):
    if not text:
        return []
    return [n for n, rx in _SECRET_RX if rx.search(text)]


def mask_secrets(text):
    """밖(모델)으로 보낼 본문용 — 시크릿 패턴에 걸린 구간을 같은 글자 수의 '*' 로 바꾼다(공백·줄바꿈은 둔다).
    글자 수와 위치가 그대로라 원문 위치로 인용을 검증하는 쪽이 어긋나지 않는다. 로컬 원문은 건드리지 않는다.
    끝 표시 없는 개인키 머리줄은 넘겨 준 글 끝까지 가리므로, 메시지·문서 한 덩어리씩 자르기 전에 부른다."""
    if not text:
        return text
    for _, rx in _SECRET_RX:
        text = rx.sub(lambda m: re.sub(r"\S", "*", m.group(0)), text)
    return text


def find_masked(texts, quote, lo=0, hi=None, loose_ws=False):
    """가린 본문에서 모델이 옮긴 인용을 찾는다. texts = [(가린 글, 원문)](글자 수가 같다). lo 이상·hi 미만에서 시작하는 것만 본다.
    → (글 번호, 시작, 끝, 그 위치의 원문) 또는 None. loose_ws 면 공백 모양이 달라도 같은 말로 본다.
    맞은 구간에 가려진 글자가 하나라도 있으면 별표와 공백을 뺀 글자가 4자 이상이고, 후보 전체에서 맞는 원문이 한 가지뿐일 때만 인정한다
    (모양이 같은 별표가 다른 비밀이 든 자리에 맞는 것을 막는다). 가려진 글자가 없으면 첫 번째를 그대로 돌려준다."""
    q = (quote or "").strip()
    if not q:
        return None
    rx = re.compile(r"\s+".join(re.escape(w) for w in q.split()) if loose_ws else re.escape(q))
    hits = []
    for n, (masked, raw) in enumerate(texts):
        for m in rx.finditer(masked, lo):
            if hi is not None and m.start() >= hi:
                break
            a, b = m.span()
            hits.append((n, a, b, raw[a:b], masked[a:b] != raw[a:b]))
    if not hits:
        return None
    if any(h[4] for h in hits):
        letters = sum(1 for ch in q if ch != "*" and not ch.isspace())
        if letters < 4 or len({h[3] for h in hits}) != 1:
            return None
    return hits[0][:4]


def _norm_id(s):
    return re.sub(r"[^0-9a-f]", "", (s or "").lower().split("#")[0])


def load_allowlist(path, extra=()):
    ids = set()
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.split("#", 1)[0].strip()
                if ln:
                    ids.add(_norm_id(ln))
    except OSError:
        pass
    ids.update(_norm_id(x) for x in extra)
    return ids


def allowed(target, allow_ids):
    return _norm_id(target) in allow_ids


REQUIRED = {
    # db → [(조건 함수, 칸 이름)]
    "decision": [
        (lambda p: True, "근거"),
        (lambda p: p.get("상태") == "일부 대체", "남은 범위"),
        (lambda p: p.get("상태") == "철회됨" and p.get("_new_row"), "철회 근거"),
    ],
    "todo": [
        (lambda p: True, "근거"),
        (lambda p: True, "다음 행동"),
        (lambda p: True, "끝남 기준"),
        (lambda p: p.get("상태") == "기다림" and not
         ((p.get("시작 날짜") or "").strip() or (p.get("시작 조건") or "").strip()), "시작 날짜 또는 시작 조건"),
        (lambda p: p.get("상태") == "끝남", "끝남 근거"),
        (lambda p: p.get("상태") in ("미실행 종결", "중복", "대체됨"), "종결 사유"),
    ],
    "knowledge": [(lambda p: True, "근거")],
}
REVIEW_REQ = ["검토 담당", "검토 다음 행동"]


def missing_fields(db, props, op="create"):
    miss = []
    if op == "create" or (db == "todo" and props.get("상태") == "기다림"):
        for cond, name in REQUIRED.get(db, []):
            if cond(props) and not (props.get(name) or "").strip():
                miss.append(name)
    else:  # 갱신: 바꾸는 값에 따라
        if props.get("상태") == "끝남" and not (props.get("끝남 근거") or "").strip():
            miss.append("끝남 근거")
        if props.get("상태") in ("미실행 종결", "중복") and not (props.get("종결 사유") or "").strip():
            miss.append("종결 사유")
        if props.get("상태") == "일부 대체" and not (props.get("남은 범위") or "").strip():
            miss.append("남은 범위")
    if db == "todo" and props.get("상태") == "기다림":
        date = (props.get("시작 날짜") or "").strip()
        if date:
            try:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
                    raise ValueError
                datetime.date.fromisoformat(date)
            except ValueError:
                miss.append("시작 날짜(YYYY-MM-DD)")
        condition = (props.get("시작 조건") or "").strip()
        if len(condition.splitlines()) > 1:
            miss.append("시작 조건(한 줄)")
    if props.get("검토") == "확인 필요":
        for n in REVIEW_REQ:
            if not (props.get(n) or "").strip():
                miss.append(n)
    return miss


def _summarize_word(text):
    """단어가 든 문장을 바꿔 '요약' 표시. 원문은 로컬에만."""
    out = []
    for sent in re.split(r"(?<=[.!?。\n])", text):
        if WORD_RX.search(sent):
            out.append(WORD_RX.sub("외부 검토", sent).rstrip() + " (요약)" + ("\n" if sent.endswith("\n") else ""))
        else:
            out.append(sent)
    return "".join(out)


def scrub(props, content, location, source_text=None):
    """(props, content, flags) — 시크릿·단어 처리 후. flags = {'secret': [...], 'word': bool}.
    source_text: 원문 메시지 전체. 인용이 키를 빼먹었어도 원문에 시크릿이 있으면 원문 생략(시크릿)으로 본다."""
    location = WORD_RX.sub('외부 검토', location)
    flags = {"secret": [], "word": False}
    texts = [v for k, v in props.items() if isinstance(v, str) and k not in TEXT_PROPS_SKIP] + [content or "", source_text or ""]
    sec = sorted({n for t in texts for n in find_secrets(t)})
    if sec:
        flags["secret"] = sec
        for k, v in list(props.items()):
            # 시크릿이 탐지된 칸은 통째로 뺀다(부분 가림은 PEM 본문 같은 나머지를 남겼다) — 원문은 로컬에만
            if isinstance(v, str) and k not in TEXT_PROPS_SKIP and find_secrets(v):
                props[k] = "[시크릿 의심 — 이 칸 원문 생략(%s). 원문 위치: %s]" % (", ".join(find_secrets(v)), location)
        content = "원문 생략(시크릿 의심: %s). 원문은 로컬에만 있다.\n\n원문 위치: %s" % (", ".join(sec), location)
    if WORD_RX.search(content or "") or any(
            WORD_RX.search(v) for k, v in props.items() if k not in TEXT_PROPS_SKIP and isinstance(v, str)):
        flags["word"] = True
        for k, v in list(props.items()):
            if isinstance(v, str) and k not in TEXT_PROPS_SKIP and WORD_RX.search(v):
                props[k] = _summarize_word(v)
        if content and WORD_RX.search(content):
            content = "원문 생략(단어). 아래는 바꾼 요약이다. 원문 위치: %s\n\n%s" % (location, _summarize_word(content))
    reasons = []
    if flags["secret"]:
        reasons.append("시크릿")
    if flags["word"]:
        reasons.append("단어")
    if reasons:
        props["원문 생략"] = "__YES__"
        props["원문 생략 사유"] = "%s · 원문 위치 %s" % ("·".join(reasons), location)
    return props, content, flags


def check_payload(db, props, content, location, op="create", source_text=None):
    """쓰기 직전 검사. 반환 (ok, props, content, flags, missing)."""
    props = dict(props)
    props, content, flags = scrub(props, content, location, source_text)
    miss = missing_fields(db, props, op)
    # 내부 표시는 내보내지 않는다
    props = {k: v for k, v in props.items() if not k.startswith("_")}
    # 마지막 방어: 남은 시크릿이 있으면 거부
    rest = [n for v in list(props.values()) + [content or ""] if isinstance(v, str) for n in find_secrets(v)]
    if rest:
        miss.append("시크릿 잔존:" + ",".join(sorted(set(rest))))
    if WORD_RX.search(content or "") or any(
            WORD_RX.search(v) for k, v in props.items() if k not in TEXT_PROPS_SKIP and isinstance(v, str)):
        miss.append("단어 잔존")
    return (not miss), props, content, flags, miss
