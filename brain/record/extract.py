"""새 추출 계약. brain audit 와 별개.

추출 방식(재현율 우선 → 기본 mode='full' + sonnet). mode='slim' 은 선택지로 남김:
- 결정·할 일: 구간 전체 대신 '오너 발화 중심 조각'(오너 메시지 + 바로 앞 허브 응답 꼬리 + 직전 미해결)만 넣는다.
  오너 메시지가 없는 구간은 모델을 부르지 않는다(허브 혼자 낸 제안·조사·질문은 뽑지 않음).
- 트러블슈팅: 허브 응답에 '문제' 신호와 '원인·해결' 신호가 함께 있는 구간만 따로 한 번(증상+원인 없는 항목은 버림).
- mode='full' 은 구간 전체에서 모든 종류를 뽑는다.

- 생략 없음(긴 메시지는 collect 에서 나눔). 겹침은 맥락 전용(c 번호) — 항목 귀속 금지.
- 개수 상한 없음. 번복·철회도 항목. UUID·범위 보존. 직전 미해결 맥락 입력. --json-schema.
- 실패(모델·스키마·파싱·잘림·맥락 귀속)는 '실패'(0건 아님). 처리 지점 그대로.
- 성공: 후보 저장 + 구간 성공(처리 지점 전진)을 한 트랜잭션으로.
"""
import hashlib
import json
import os

from . import EXTRACT_VER, KINDS, now_iso, parse_ts, today
from .check import find_masked, mask_secrets
from .claude import ClaudeError, run_extract
from .db import bump, meta_get, meta_set, tx
from .search_text import CONTRACT as SEARCH_TEXT_CONTRACT, MAX_CHARS as SEARCH_TEXT_MAX_CHARS

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items", "unresolved"],
    "properties": {
        "items": {"type": "array", "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "msg", "quote", "speaker", "decider", "certainty", "axis", "title", "content", "lasting", "search_text"],
            "properties": {
                "kind": {"type": "string", "enum": KINDS},
                "msg": {"type": "string", "description": "항목의 근거가 되는 본문 메시지 번호(m로 시작). c 번호(맥락 전용) 금지"},
                "quote": {"type": "string", "description": "그 메시지에서 그대로 복사한 인용(전문, 줄이지 말 것)"},
                "proposal_msg": {"type": "string", "description": "승인 대상인 직전 제안 메시지 번호(m 또는 c 또는 u), 없으면 빈 문자열"},
                "proposal_quote": {"type": "string"},
                "speaker": {"type": "string", "enum": ["오너", "허브", "서브에이전트", "타인 인용"]},
                "decider": {"type": "string", "enum": ["오너", "허브", "없음"]},
                "certainty": {"type": "string", "enum": ["승인", "소감", "제안", "미응답"]},
                "axis": {"type": "string"},
                "title": {"type": "string"},
                "content": {"type": "string"},
                "search_text": {"type": "string", "maxLength": SEARCH_TEXT_MAX_CHARS},
                "lasting": {"type": "boolean", "description": "결정이면: 다음 세션·다음 작업에서도 지켜야 하는 규칙·방침·선택이면 true, "
                            "그 자리 진행 지시·이번 작업 순서·이번 PR 처리·일회성 승인이면 false. 결정 아닌 종류는 false"},
                "scope": {"type": "string"},
                "reason": {"type": "string"},
                "alternatives": {"type": "string"},
                "related": {"type": "string", "description": "번복·철회 대상 기존 결정의 표시 ID 또는 설명 / 할 일 끝남이면 대상 TSK 표시 ID"},
                "remaining_scope": {"type": "string"},
                "withdraw_reason": {"type": "string"},
                "partial": {"type": "boolean", "description": "번복이 일부만 바꾸면 true"},
                "next_action": {"type": "string"},
                "done_criteria": {"type": "string"},
                "knowledge_type": {"type": "string", "enum": ["트러블슈팅", "TIL", "방법·운영법", "조사", "정책", ""]},
                "symptom": {"type": "string"}, "cause": {"type": "string"},
                "fix": {"type": "string"}, "result": {"type": "string"},
            }}},
        "unresolved": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["msg", "text"],
            "properties": {"msg": {"type": "string"}, "text": {"type": "string"}}}},
    },
}

PROMPT = """너는 대화 기록에서 '정한 것·논의한 것'을 빠짐없이 뽑는 추출기다. 판단·요약으로 줄이지 말고 아래 계약을 지켜라.

계약
1. [m..] 은 본문, [c..] 는 앞 구간 꼬리(맥락 전용), [u..] 는 직전 미해결 제안·질문(맥락 전용)이다. 항목의 msg 는 반드시 m 번호. c·u 는 '응, 그걸로' 같은 답을 이해하는 데만 쓴다.
2. 개수 상한 없음. 생략 없음. 같은 메시지에 결정이 여럿이면 각각 따로.
3. kind: 결정 / 번복(이전 결정을 바꿈, 무엇을 바꿨는지 related·content 에) / 철회(이전 결정을 거둠, withdraw_reason) / 할 일 / 할 일 끝남(아래 '관련 열린 할 일' 중 하나가 끝났다고 오너가 말했거나, 허브의 완료 보고를 오너가 확인한 것. related 에 그 TSK 표시 ID, content 에 끝난 근거. GitHub 이슈·PR 이 닫혔다는 것만으로는 아님) / 지식(문제 해결 경위·배운 것) / 미결 논의(정하지 못하고 남은 것) / 허브 질문(허브가 오너에게 정해 달라고 물은 것).
3-1. 결정 = 이후에도 지켜야 할 규칙·방침·선택(나중에 같은 걸 다시 물으면 안 되는 것). 그 자리의 진행 지시·일회성 승인·요청은 결정이 아니다(그 자리에서 끝나는 일이면 할 일도 아니다).
  결정인 예: "날짜는 모두 UTC 로 저장한다" · "오류 응답 형식은 한 가지로 통일한다" · "로그에는 개인 정보를 남기지 않는다" · "설정 파일 이름은 app.toml".
  결정이 아닌 예: "저장하고 검색 화면 작업으로 넘어가" · "지금 파일은 그대로 두고 진행해" · "바뀐 내용 전부 보여줘" · "이어서 해" · "그거 먼저 해봐" · "정리해서 보고해" · "응 그걸로 진행"(승인 대상 제안이 규칙·방침이면 그 제안 내용이 결정이고, 단순 진행이면 아무것도 아님).
  이번 작업에만 걸린 처리 방식도 결정이 아니다(남은 일이면 할 일): "이 오타는 지금 작업에 같이 넣어" · "남은 화면 두 개는 동시에 진행해" · "시험을 먼저 돌리고 설명서는 그다음에" · "표 정리는 에이전트에 맡기고 너는 문구를 다듬어" · "이번 목록은 세 번에 나눠 처리해".
  정하지 않고 미룬 것은 결정이 아니라 미결 논의: "색상 이름은 지금 정하지 말고 나중에 고르자".
  판단이 서지 않으면: 다음 세션에서도 지켜야 하나? 아니면 결정으로 뽑지 않는다. 결정으로 뽑았으면 lasting 에 그 답(true/false)을 적는다 — false 면 유효로 쓰지 않는다.
4. certainty: 승인 = 오너가 확정·지시(짧은 '해','ㅇㅇ','진행해','맞아' 도 직전 제안에 대한 승인. 오너가 허브 제안을 이유를 대며 반박·거절하고 '그건 이렇게 둔다/안 한다'로 정리한 것도 오너 확정이므로 승인) / 소감 = '괜찮을 것 같은데?' 같은 느낌 / 제안 = 허브·서브에이전트의 제안 / 미응답 = 물었는데 답이 없음.
5. speaker: [오너] 메시지라도 남의 지시를 붙여 넣은 인용이면 '타인 인용'. decider 는 실제로 정한 사람(제안만 했으면 없음).
6. quote 는 해당 메시지에서 글자 그대로 복사(줄이지 말 것). 승인이면 proposal_msg·proposal_quote 에 승인 대상 제안을 그대로.
7. axis 는 {axes} 중 하나. 판단이 안 되면 '미정'. 모든 축 공통 규칙이면 '전역'. 축 설명: {axis_hints}
8. 이미 있는 관련 결정(아래 목록)을 바꾸는 말이면 번복/철회로, related 에 그 표시 ID. 이 대화 안의 앞 결정을 바꾸면 related 에 그 m 번호와 바뀐 결정 제목.
9. 끝에 아직 답을 못 받은 허브 제안·질문을 unresolved 로(다음 구간의 맥락).
10. 단순 진행 보고·도구 출력 해석·잡담은 뽑지 않는다. 오너 발언의 결정·지적·할 일은 놓치지 않는다.{hints}

관련 기존 결정(사본, 참고):
{related}

관련 열린 할 일(참고, '할 일 끝남' 의 대상):
{todos}

대화 ({session}):
{body}
"""


SLIM_KINDS = ["결정", "번복", "철회", "할 일", "할 일 끝남", "미결 논의"]
SCHEMA_SLIM = json.loads(json.dumps(SCHEMA))
SCHEMA_SLIM["properties"]["items"]["items"]["properties"]["kind"]["enum"] = SLIM_KINDS
SCHEMA_TS = json.loads(json.dumps(SCHEMA))
SCHEMA_TS["properties"]["items"]["items"]["properties"]["kind"]["enum"] = ["지식"]
SCHEMA_TS["properties"]["items"]["items"]["required"] = SCHEMA["properties"]["items"]["items"]["required"] + ["symptom", "cause", "fix"]

PROMPT_SLIM = """너는 대화에서 '오너가 정한 것·시킨 것·남긴 논의'만 빠짐없이 뽑는 추출기다.

입력은 오너 발화 중심 조각이다: [m..·오너] 는 오너 메시지(본문), [m..·허브 직전 응답] 은 그 오너 말 바로 앞 허브 응답의 끝부분(승인 대상 제안을 이해하는 용도), [u..] 는 직전 미해결 제안(맥락 전용).
계약
1. 항목의 msg 는 오너 메시지 번호. 허브 응답 번호는 proposal_msg 로만 쓴다. 허브가 혼자 낸 제안·조사·질문은 뽑지 않는다.
2. kind: 결정 / 번복(이전 결정을 바꿈, related·content 에 무엇을) / 철회(withdraw_reason) / 할 일(오너가 시킨 일) / 할 일 끝남(아래 열린 할 일이 끝났다고 오너가 말하거나 허브 완료 보고를 오너가 확인 — related 에 TSK 표시 ID. GitHub 닫힘만으로는 아님) / 미결 논의(오너가 낀 논의 중 정하지 못한 것).
2-1. 결정 = 이후에도 지켜야 할 규칙·방침·선택(나중에 다시 물으면 안 되는 것). 그 자리의 진행 지시·일회성 승인·요청은 결정 아님(그 자리에서 끝나면 할 일도 아님).
  예: "날짜는 모두 UTC 로 저장한다" = 결정 / "저장하고 검색 화면 작업으로 넘어가"·"지금 파일은 그대로 두고 진행해"·"바뀐 내용 전부 보여줘"·"이어서 해" = 결정 아님.
  이번 작업에만 걸린 처리("이 오타는 지금 작업에 같이 넣어"·"시험 먼저, 설명서는 그다음"·"표 정리는 에이전트에 맡겨"·"세 번에 나눠 처리해"·"동시에 진행해") = 결정 아님(남은 일이면 할 일). "지금 정하지 말고 나중에" = 미결 논의.
  결정으로 뽑았으면 lasting = 다음 세션에도 지켜야 하나(true/false). false 면 유효로 쓰지 않는다.
3. certainty: 승인 = 오너 확정·지시('해','ㅇㅇ','진행해','맞아' 도 직전 제안에 대한 승인. 오너가 반박하며 '그건 이렇게 둔다/안 한다'로 정리한 것도 승인) / 소감 = 느낌 / 미응답 = 오너가 물었는데 답 없음.
4. 같은 메시지에 결정이 여럿이면 각각. 개수 상한 없음. 단순 잡담·진행 확인('어디까지 했어')은 뽑지 않는다.
5. speaker 는 오너(남의 지시를 붙여 넣은 인용이면 '타인 인용'). decider 는 실제로 정한 사람.
6. quote 는 오너 메시지에서 글자 그대로. 승인이면 proposal_msg·proposal_quote 에 승인 대상 제안을 그대로(짧게 핵심 문장).
7. axis 는 {axes} 중 하나, 모르면 '미정', 모든 축 공통 규칙이면 '전역'. 축 설명: {axis_hints}
8. 이미 있는 결정(아래 목록)을 바꾸는 말이면 번복/철회, related 에 그 표시 ID.
9. 끝에 오너가 아직 답하지 않은 허브 제안이 있으면 unresolved 로.{hints}

관련 기존 결정(로컬 원본):
{related}

관련 열린 할 일:
{todos}

조각 ({session}):
{body}
"""

PROMPT_TS = """너는 대화에서 '문제 해결 경위(트러블슈팅)'만 뽑는다. 증상(무엇이 안 됐나)·원인(왜)·해결법(어떻게 고쳤나)이
모두 드러난 경우만 항목으로. 원인을 모르거나 추측뿐이면 뽑지 않는다. kind=지식, knowledge_type=트러블슈팅.
msg 는 원인·해결이 적힌 메시지 번호. quote 는 그 메시지에서 그대로. speaker 는 그 메시지의 발화자.
axis 는 {axes} 중 하나. unresolved 는 빈 목록.

대화 ({session}):
{body}
"""

PROMPT += '\n' + SEARCH_TEXT_CONTRACT
PROMPT_SLIM += '\n' + SEARCH_TEXT_CONTRACT
PROMPT_TS += '\n' + SEARCH_TEXT_CONTRACT

# 트러블슈팅 신호(문제·원인·해결이 다 있는 응답만)
TS_PROBLEM = r"(오류|에러|\berror\b|실패했|실패한|traceback|exception|버그|깨졌|멈췄|죽었)"
TS_CAUSE = r"(원인은|원인이|원인:|\*\*원인|근본 원인)"
TS_FIX = r"(고쳤|해결했|해결됨|수정했|바로잡았|고친 뒤|수정 후)"


def _text(con, uuid, cache):
    """프롬프트에 넣을 메시지 본문 — 자르기 전에 메시지 단위로 시크릿을 같은 글자 수로 가린다."""
    if uuid not in cache:
        r = con.execute("SELECT text, role, ts FROM messages WHERE uuid=?", (uuid,)).fetchone()
        cache[uuid] = (mask_secrets(r["text"]), r["role"], r["ts"]) if r else ("", "", "")
    return cache[uuid]


def render_slim(con, seg, hub_tail=1500):
    """오너 메시지 + 바로 앞 허브 응답 꼬리만. → (본문, 번호→단위, 오너 메시지 수)."""
    from .collect import LABEL
    units = json.loads(seg["units"])
    cache, idmap, lines = {}, {}, []
    unres = con.execute("SELECT items FROM unresolved WHERE session_id=?", (seg["session_id"],)).fetchone()
    for i, u in enumerate(json.loads(unres["items"]) if unres else [], 1):
        k = "u%d" % i
        idmap[k] = {"uuid": u.get("uuid"), "start": 0, "end": 0, "context": True}
        lines.append("[%s · 미해결 · 맥락 전용] %s" % (k, u.get("text", "")[:hub_tail]))
    n, owners = 0, 0
    last_hub = None
    for u in units:
        if u["role"] == "assistant":
            last_hub = u
            continue
        if u["role"] != "user":
            continue
        owners += 1
        if last_hub is None:  # 구간 첫 오너 말 — 앞 구간의 마지막 허브 응답
            r = con.execute("""SELECT uuid, ts, length(text) n FROM messages WHERE session_id=? AND role='assistant' AND ts<?
                               ORDER BY ts DESC LIMIT 1""", (seg["session_id"], u["ts"])).fetchone()
            if r:
                last_hub = {"uuid": r["uuid"], "role": "assistant", "ts": r["ts"], "start": 0, "end": r["n"], "_ctx": True}
        if last_hub is not None:
            t = _text(con, last_hub["uuid"], cache)[0]
            a = max(last_hub["start"], last_hub["end"] - hub_tail)
            n += 1
            k = "m%d" % n
            idmap[k] = {"uuid": last_hub["uuid"], "role": "assistant", "ts": last_hub["ts"], "start": a,
                        "end": last_hub["end"], "context": bool(last_hub.get("_ctx"))}
            lines.append("[%s · 허브 직전 응답 · %s] …%s" % (k, (last_hub["ts"] or "")[:16], t[a:last_hub["end"]]))
            last_hub = None
        n += 1
        k = "m%d" % n
        idmap[k] = dict(u, context=False)
        t = _text(con, u["uuid"], cache)[0][u["start"]:u["end"]]
        lines.append("[%s · %s · %s] %s" % (k, LABEL.get("user"), (u["ts"] or "")[:16], t))
    return "\n\n".join(lines), idmap, owners


def ts_units(con, seg):
    """트러블슈팅 신호가 있는 허브 응답(문제 + 원인 + 해결 신호가 한 응답에 다 있음)."""
    import re as _re
    cache, out = {}, []
    for u in json.loads(seg["units"]):
        if u["role"] not in ("assistant", "agent"):
            continue
        t = _text(con, u["uuid"], cache)[0][u["start"]:u["end"]]
        if _re.search(TS_PROBLEM, t, _re.I) and _re.search(TS_CAUSE, t) and _re.search(TS_FIX, t):
            out.append((u, t))
    return out


def render(con, seg):
    """구간을 번호 붙은 텍스트로. 반환 (본문 문자열, 번호→단위 dict)."""
    units = json.loads(seg["units"])
    ctx = json.loads(seg["context"] or "[]")
    idmap, lines = {}, []
    texts = {}

    def text_of(uuid):
        if uuid not in texts:
            r = con.execute("SELECT text FROM messages WHERE uuid=?", (uuid,)).fetchone()
            texts[uuid] = mask_secrets(r["text"]) if r else ""
        return texts[uuid]

    from .collect import LABEL
    unres = con.execute("SELECT items FROM unresolved WHERE session_id=?", (seg["session_id"],)).fetchone()
    for i, u in enumerate(json.loads(unres["items"]) if unres else [], 1):
        k = "u%d" % i
        idmap[k] = {"uuid": u.get("uuid"), "start": 0, "end": 0, "context": True}
        lines.append("[%s · 미해결 · 맥락 전용] %s" % (k, u.get("text", "")))
    for i, u in enumerate(ctx, 1):
        k = "c%d" % i
        idmap[k] = dict(u, context=True)
        lines.append("[%s · %s · %s · 맥락 전용] …%s" % (k, LABEL.get(u["role"], u["role"]), u["ts"][:16],
                                                    text_of(u["uuid"])[u["start"]:u["end"]]))
    from .collect import CONTEXT_ROLES
    for i, u in enumerate(units, 1):
        k = "m%d" % i
        ctx_only = u["role"] in CONTEXT_ROLES  # 셸 입출력·압축 요약·시스템 표시 — 오너 말 아님, 항목 귀속 금지
        idmap[k] = dict(u, context=ctx_only)
        t = text_of(u["uuid"])[u["start"]:u["end"]]
        part = "" if (u["start"] == 0 and u["end"] >= len(text_of(u["uuid"]))) else " · 조각 %d-%d" % (u["start"], u["end"])
        lines.append("[%s · %s · %s%s%s] %s" % (k, LABEL.get(u["role"], u["role"]), u["ts"][:16], part,
                                               " · 맥락 전용(오너 말 아님)" if ctx_only else "", t))
    return "\n\n".join(lines), idmap


def locate(con, unit, quote):
    """인용의 메시지 안 범위와 저장할 인용. 모델은 가려진 본문을 봤으므로 가린 본문에서 찾고, 찾으면 그 위치의 원문을 돌려준다.
    못 찾으면 단위 전체 + 표시(인용은 모델이 준 그대로)."""
    r = con.execute("SELECT text FROM messages WHERE uuid=?", (unit["uuid"],)).fetchone()
    raw = r["text"] if r else ""
    texts = [(mask_secrets(raw), raw)]
    q = (quote or "").strip()
    hit = find_masked(texts, q, unit["start"], unit["end"])
    if hit:
        return hit[1], hit[2], True, hit[3]
    hit = find_masked(texts, q[:40], unit["start"], unit["end"])
    if hit:
        return hit[1], min(len(raw), hit[1] + len(q)), False, quote or ""
    return unit["start"], unit["end"], False, quote or ""


def req_key(src_uuid, a, b, kind, n, ver=EXTRACT_VER, gen=0):
    """요청 키 = 메시지 UUID + 원문 범위 + 항목 순번(세션 ID 제외) + 추출 계약 판(2 부터) + 재추출 차수(구간별, 1 부터).
    같은 판·같은 차수의 재시도는 같은 키(중복 0), 계약 개정·재추출은 새 키(거둔 행과 섞이지 않게)."""
    raw = "%s:%d-%d:%s:%d" % (src_uuid, a, b, kind, n)
    if ver and ver > 1:
        raw += ":v%d" % ver
    if gen:
        raw += ":g%d" % gen
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def seg_end_ts(seg):
    """구간 원문의 마지막 메시지 시각(units 의 ts 최대) 또는 None."""
    try:
        ts = [u.get("ts") for u in json.loads(seg["units"] or "[]") if u.get("ts")]
    except (ValueError, TypeError, KeyError):
        return None
    return max(ts) if ts else None


def related_rows(con, text, k=8, before=None):
    """관련 기존 결정(BM25). before(구간 원문 끝 시각)를 주면 그보다 뒤에 생긴 결정(원문 ts·결정 날짜 기준 하한이 뒤)은 뺀다.
    과거 구간 추출이 더 나중 결정을 번복 대상으로 고르지 않게 한다."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .rows import origin_bounds, retired
    rows = [r for r in (dict(x) for x in con.execute(
        "SELECT page_id, display_id, title, status, axis, props, record_key, created_at FROM records WHERE db='decision'"))
        if not retired(r)]
    cut = parse_ts(before) if before else None
    if cut is not None:
        rows = [r for r in rows if not ((origin_bounds(con, r)[0] or cut) > cut)]
    if not rows:
        return "(없음)"
    docs = []
    for r in rows:
        p = json.loads(r["props"] or "{}")
        docs.append(tokenize("%s %s" % (r["title"], p.get("내용", ""))))
    rank = bm25_rank(text[:4000], docs)[:k]
    if not rank:
        return "(없음)"
    return "\n".join("- %s [%s · %s] %s" % (rows[i]["display_id"], rows[i]["status"],
                                            rows[i]["axis"], rows[i]["title"]) for _, i in rank)


def related_todos(con, text, k=8):
    """열린 할 일 중 구간과 겹치는 것(BM25) — '할 일 끝남' 대상 후보."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .rows import OPEN_TODO
    rows = [dict(r) for r in con.execute("SELECT display_id, title, status, axis, props FROM records WHERE db='todo' AND status IN (%s)"
                                         % ",".join("?" * len(OPEN_TODO)), OPEN_TODO)]
    if not rows:
        return "(없음)"
    docs = [tokenize("%s %s" % (r["title"], json.loads(r["props"] or "{}").get("다음 행동", ""))) for r in rows]
    rank = bm25_rank(text[:4000], docs)[:k]
    if not rank:
        return "(없음)"
    return "\n".join("- %s [%s · %s] %s" % (rows[i]["display_id"], rows[i]["status"], rows[i]["axis"], rows[i]["title"])
                     for _, i in rank)


def retract_segments(con, seg_ids, reason, clear_unresolved=True, meta_del=()):
    """재추출 준비: 구간들이 낸 행을 지우지 않고 거둔다(결정 철회됨 · 할 일 미실행 종결 · 지식 반려, 사유 = reason),
    그 후보들이 이미 있던 행에 가한 전이(대체·철회·할 일 끝남)는 나중 것부터 되돌린다 — 그 뒤 사람이 손댄 행은 두고 '확인 필요'로.
    후보는 '재추출 철회', 구간은 '대기'(시도 0), 그 세션들의 미해결 맥락은 비운다(clear_unresolved=False 면 둔다 — 앞 구간을 막
    처리한 맥락을 이어 쓸 때). meta_del 의 meta 키도 같은 트랜잭션에서 지운다. 한 트랜잭션. → 건수 dict."""
    from . import local
    from .rows import RETRACT_MARK, undo_done, undo_replacements
    st = {"결정": 0, "할 일": 0, "지식": 0, "후보": 0, "구간": 0, "되돌림": 0, "확인 필요": 0}
    clear = {k: None for k in ("검토", "검토 사유", "검토 담당", "검토 다음 행동", "date:검토 올린 날:start",
                               "date:검토 올린 날:is_datetime")}
    with tx(con):
        segs = [s for s in (con.execute("SELECT * FROM segments WHERE id=?", (i,)).fetchone() for i in dict.fromkeys(seg_ids)) if s]
        cands = [dict(cd) for seg in segs for cd in con.execute(
            "SELECT * FROM candidates WHERE seg_id=? AND status NOT IN ('재추출 철회')", (seg["id"],))]
        for cd in sorted(cands, key=lambda x: x["id"], reverse=True):  # 나중 전이부터 되돌린다
            r = con.execute("SELECT * FROM records WHERE record_key=?", (cd["req_key"],)).fetchone()
            if r:
                up = dict(clear)
                up[RETRACT_MARK] = today()
                if r["db"] == "decision":
                    back, held = undo_replacements(con, r)
                    if back:
                        up["대체한 결정"] = [x for x in local.props(r)["대체한 결정"] if x not in back] or None
                    st["되돌림"] += len(back)
                    st["확인 필요"] += len(held)
                    up.update({"상태": "철회됨", "철회 근거": reason})
                    st["결정"] += 1
                elif r["db"] == "todo":
                    up.update({"상태": "미실행 종결", "종결 사유": reason})
                    st["할 일"] += 1
                else:
                    up.update({"검증": "반려", "주간 검토 판정": "반려: " + reason})
                    st["지식"] += 1
                local.update(con, r["page_id"], up, "재추출 철회")
            elif cd["kind"] == "할 일 끝남" and cd["status"] == "행됨":
                undone = undo_done(con, cd)
                if undone is not None:
                    st["되돌림" if undone else "확인 필요"] += 1
            con.execute("UPDATE candidates SET status='재추출 철회', note=? WHERE id=?", (reason, cd["id"]))
            st["후보"] += 1
        for seg in segs:
            con.execute("UPDATE segments SET status='대기', attempts=0, reason=?, updated_at=? WHERE id=?",
                        ("재추출 대기: " + reason, now_iso(), seg["id"]))
            meta_set(con, "seg_gen:%d" % seg["id"], str(int(meta_get(con, "seg_gen:%d" % seg["id"]) or 0) + 1))
            st["구간"] += 1
        for s_ in ({seg["session_id"] for seg in segs} if clear_unresolved else ()):
            con.execute("DELETE FROM unresolved WHERE session_id=?", (s_,))
        for k in meta_del:
            con.execute("DELETE FROM meta WHERE k=?", (k,))
    return st


def hints_for(con, seg, idmap):
    """훅이 잡은 승인 신호·선택지 답이 이 구간에 있으면 놓치지 말라고 알려 준다."""
    uu = {v["uuid"]: k for k, v in idmap.items() if not v.get("context")}
    hs = []
    for r in con.execute("SELECT path, answer_uuid FROM captures WHERE session_id=? AND status='대기' AND answer_uuid IS NOT NULL",
                         (seg["session_id"],)):
        if r["answer_uuid"] in uu:
            hs.append("%s 는 %s 로 포착된 오너 답이다 — 직전 제안과 함께 반드시 판단해 항목으로" % (uu[r["answer_uuid"]], r["path"]))
    return ("\n11. " + "; ".join(hs)) if hs else ""


def session_label(c, seg):
    """프롬프트에 넘길 세션 표시: 세션 ID + 작업 폴더 이름(+ 폴더가 가리키는 축 힌트)."""
    sid = seg["session_id"]
    try:
        folder = os.path.basename(os.path.dirname(seg["file"] or ""))
    except (KeyError, IndexError, TypeError):
        folder = ""
    if not folder:
        return sid
    ax = (c.get("folder_axes") or {}).get(folder)
    hint = " → 이 폴더의 일이면 축 '%s' 가능성이 큼(내용이 다르면 따른다)" % ax if ax in c["axes"] else ""
    return "%s · 작업 폴더 %s%s" % (sid, folder, hint)


def extract_segment(con, c, seg, mode=None):
    """구간 하나 추출. 성공이면 (후보 수, meta), 실패면 예외(ClaudeError/ValueError) — 처리 지점은 그대로.
    mode(생략하면 설정 extract_mode): full(기본 — 구간 전체, 모든 종류) / slim(오너 발화 중심 + 트러블슈팅 따로)."""
    if not c.get("llm_extract", False):
        raise ClaudeError("설정", "전체 추출 꺼짐(설정)")
    mode = mode or c.get("extract_mode", "full")
    hints_ax = "; ".join("%s = %s" % (k, v) for k, v in (c.get("axis_hints") or {}).items() if k in c["axes"]) or "-"
    axes = " / ".join(c["axes"] + ["미정"])
    model = c["extract_model"] if mode == "full" else c.get("slim_model", c["extract_model"])
    cut = seg_end_ts(seg)  # 관련 결정 목록은 이 구간 원문 시각까지 있던 결정만
    if mode == "full":
        body, idmap = render(con, seg)
        jobs = [(PROMPT.format(axes=axes, axis_hints=hints_ax, related=related_rows(con, body, before=cut), todos=related_todos(con, body),
                               session=session_label(c, seg), body=body, hints=hints_for(con, seg, idmap)), SCHEMA, idmap)]
    else:
        body, idmap, owners = render_slim(con, seg, c.get("slim_hub_chars", 1500))
        jobs = []
        if owners:
            jobs.append((PROMPT_SLIM.format(axes=axes, axis_hints=hints_ax, related=related_rows(con, body, before=cut),
                                            todos=related_todos(con, body), session=session_label(c, seg), body=body,
                                            hints=hints_for(con, seg, idmap)),
                         SCHEMA_SLIM, idmap))
        tsu = ts_units(con, seg) if c.get("ts_path", True) else []
        if tsu:
            tmap, tl = {}, []
            for i, (u, t) in enumerate(tsu, 1):
                tmap["t%d" % i] = dict(u, context=False)
                tl.append("[t%d · 허브 · %s] %s" % (i, (u["ts"] or "")[:16], t[:c.get("ts_max_chars", 6000)]))
            jobs.append((PROMPT_TS.format(axes=axes, session=session_label(c, seg), body="\n\n".join(tl)), SCHEMA_TS, tmap))
    with tx(con):
        con.execute("UPDATE segments SET status='추출 중', attempts=attempts+1, updated_at=? WHERE id=?", (now_iso(), seg["id"]))
        if jobs:
            bump(con, today(), "extract_calls", len(jobs))
    meta = {"cost": 0, "in_tokens": 0, "out_tokens": 0, "calls": len(jobs), "mode": mode}
    items, unres_raw = [], []
    update_unresolved = False
    for prompt, schema, jm in jobs:
        out, m = run_extract(prompt, schema, model, c["claude_timeout_sec"])
        for k in ("cost", "in_tokens", "out_tokens"):
            meta[k] += m.get(k) or 0
        if m.get("rate"):
            meta["rate"] = m["rate"]
        its = out.get("items")
        if not isinstance(its, list):
            raise ClaudeError("스키마 실패", "items 없음")
        for it in its:
            if schema is SCHEMA_TS and not ((it.get("symptom") or "").strip() and (it.get("cause") or "").strip()):
                continue  # 증상+원인 없는 트러블슈팅은 버린다
            if schema is SCHEMA_TS:
                it["knowledge_type"] = "트러블슈팅"
            it["_map"] = jm
            items.append(it)
        if schema is not SCHEMA_TS:
            update_unresolved = True
            unres_raw += [dict(x, _map=jm) for x in (out.get("unresolved") or [])]
    out = {"items": items, "unresolved": unres_raw}
    items = out.get("items")
    if not isinstance(items, list):
        raise ClaudeError("스키마 실패", "items 없음")
    rows, seen, meta_drop = [], {}, []
    for it in items:
        idmap = it.pop("_map")
        u = idmap.get(it.get("msg", ""))
        if not u:
            raise ClaudeError("파싱 실패", "모르는 메시지 번호 %r" % it.get("msg"))
        if u.get("context"):  # 겹침 영역은 맥락 전용 — 귀속하지 않고 버린다(앞 구간에서 본문으로 처리됨)
            meta_drop.append(it.get("msg"))
            continue
        a, b, exact, it["quote"] = locate(con, u, it.get("quote"))
        pu = idmap.get(it.get("proposal_msg") or "")
        n = seen.get((u["uuid"], a, b, it["kind"]), 0)
        seen[(u["uuid"], a, b, it["kind"])] = n + 1
        rows.append((it, u, a, b, exact, pu, n, idmap))
    unres = []
    for x in out.get("unresolved") or []:
        uu = x.pop("_map").get(x.get("msg", ""))
        unres.append({"uuid": uu["uuid"] if uu else None, "text": x.get("text", "")})
    gen = int(meta_get(con, "seg_gen:%d" % seg["id"]) or 0)
    with tx(con):
        for it, u, a, b, exact, pu, n, idmap in rows:
            axis = it.get("axis") if it.get("axis") in c["axes"] else "미정"
            data = {k: v for k, v in it.items() if k not in ("kind", "msg", "quote", "proposal_msg", "proposal_quote",
                                                             "speaker", "decider", "certainty", "axis")}
            if not exact:
                data["_quote_mismatch"] = True
            import re as _re
            rm = _re.search(r"\bm(\d+)\b", it.get("related") or "")
            if rm and idmap.get("m" + rm.group(1)):
                data["_related_uuid"] = idmap["m" + rm.group(1)]["uuid"]
            if it.get("axis") not in c["axes"]:
                data["_axis_raw"] = it.get("axis")
            con.execute("""INSERT OR IGNORE INTO candidates(seg_id,req_key,kind,quote,src_uuid,src_start,src_end,proposal_uuid,
              proposal_quote,speaker,decider,certainty,axis,data,paths,session_id,ts,status,created_at)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (seg["id"], req_key(u["uuid"], a, b, it["kind"], n, gen=gen), it["kind"], it.get("quote", ""),
                         u["uuid"], a, b, pu["uuid"] if pu else None, it.get("proposal_quote") or "",
                         it.get("speaker"), it.get("decider"), it.get("certainty"), axis,
                         json.dumps(data, ensure_ascii=False), json.dumps(["정산"]), seg["session_id"], u["ts"],
                         "대기", now_iso()))
        if update_unresolved:
            con.execute("INSERT INTO unresolved(session_id,items,updated_at) VALUES(?,?,?) ON CONFLICT(session_id) DO UPDATE SET items=excluded.items, updated_at=excluded.updated_at",
                        (seg["session_id"], json.dumps(unres, ensure_ascii=False), now_iso()))
        con.execute("UPDATE segments SET status='성공', reason=?, updated_at=?, cost=cost+? WHERE id=?",
                    (None if jobs else "오너 발화·문제 해결 신호 없음 — 모델 안 부름", now_iso(), meta["cost"], seg["id"]))
    meta["context_dropped"] = len(meta_drop)
    return len(rows), meta
