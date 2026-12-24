"""기록 체계 작업자 — SQLite 하나 + 작업자 하나 + 입구(rec·recall) + 훅.

설정: config.json 의 "record" 키. 환경변수 BRAIN_REC_CONFIG 가 가리키는 JSON 이 있으면 그 위에 덮는다(시험용).
"""
import datetime
import json
import os
import re

from .. import HOME_PROJECT, ROOT, ConfigError, load_config, read_config

DEFAULTS = {
    "llm_extract": False,                             # 전체 재독 추출·정기 모델 검토는 명시적으로 켤 때만
    "db": "~/.local/state/brain/record.db",
    "lock": "~/.local/state/brain/record.lock",
    "log": "~/.local/state/brain/record.log",
    "projects_glob": "~/.claude/projects/*/*.jsonl",   # 서브에이전트(<세션>/subagents/*.jsonl)는 이 glob 에 안 걸린다
    "exclude_project_regex": "^-private-|brain-claude-cwd$",           # 임시 폴더에서 돈 claude -p(기존 brain 호출 등)
    "since": None,                                     # 수집 시작 기준 시각(전역 하나, ISO). 없으면 첫 실행 시각으로 정함
    "segment_chars": 24000,
    "overlap_chars": 1500,                             # 겹침 = 맥락 전용
    "daily_extract_cap": 48,                           # cap_mode=segments 일 때만: 하루 추출 호출 상한(초과분은 밀린 분량)
    "cap_mode": "budget",                              # budget = 사용량 예산(usage.py, 5시간·주간 %)으로 / segments = 호출 수로
    "budget": {"enabled": True, "five_hour_max": 60, "weekly_max": 85, "max_age_min": 30, "retro_hours": [1, 7],
               "probe_stale": True},
    "daily_update_cap": 60,                            # 하루 노션 갱신(GitHub 사본·번복 옛 행) 상한
    "max_attempts": 5,
    "retry_sec": 600,
    "run_max_sec": 1500,                               # 한 번 실행 최대 시간
    "daytime_docs": True,                              # 야간 창 밖에서 문서 색인·밀린 변환 실행
    "daytime_docs_max_sec": 90,                         # 낮 문서 변환의 회차당 시간 상한
    "extract_model": "sonnet",                         # 놓침 가장 적은 것 = 전체 구간 + sonnet
    "slim_model": "haiku",                             # extract_mode=slim 일 때(사용량을 줄여야 할 때의 선택지)
    "extract_mode": "full",                            # full = 구간 전체(재현율 기준) / slim = 오너 발화 중심 + 트러블슈팅 따로(놓침이 더 많음)
    "slim_hub_chars": 1500,                            # 오너 말 앞 허브 응답에서 넣는 끝부분 길이
    "ts_path": True,
    "ts_max_chars": 6000,
    "notion_model": "haiku",
    "claude_timeout_sec": 600,
    "notion_batch": 20,
    "notion_skip_axes": ["testDemo"],                   # 노션 발행에서 제외하는 축
    "uncertain_wait_sec": 20,
    "uncertain_max_rounds": 6,                         # 결과 미확인 자동 조회 회차 상한
    "sent_stale_sec": 900,                             # '보냄' 이 이보다 오래면 결과 미확인
    "axes": ["전역", "ACME", "backend", "frontend", "tools", "blog", "notes", "research", "testDemo"],
    "axis_hints": {
        "전역": "모든 프로젝트·세션 공통 작업 규칙(커밋·훅·보고 방식 등)",
        "ACME": "예시 제품 ACME(화면·API·배포)",
        "backend": "서버와 API",
        "frontend": "화면과 부품",
        "tools": "개발 도구와 작업 방식",
        "blog": "개발 블로그",
        "notes": "메모와 문서",
        "research": "자료 조사",
        "testDemo": "예시 쇼핑몰",
    },
    # 대화 작업 폴더 이름(~/.claude/projects/ 아래) → 축 힌트. 추출 프롬프트에 폴더 이름과 함께 넘긴다
    "folder_axes": {
        HOME_PROJECT + "-Developer-projects-ACME": "ACME",
        HOME_PROJECT + "-Developer-projects-brain": "tools",
        HOME_PROJECT + "-Developer-notes": "notes",
        HOME_PROJECT + "-Developer-projects-testDemo": "testDemo",
    },
    "title_prefix": "",                                # 시험 때 "[시험] "
    "test_only_prefix": "",                            # 비어 있지 않으면 이 접두어로 시작하는 행만 갱신(시험용)
    "allowlist": "~/.claude/hooks/notion-allow-permanent.txt",
    "allowlist_append": True,
    "notion": {
        "decision_ds": "00000000-0000-4000-8000-0000000000a1",
        "todo_ds": "00000000-0000-4000-8000-0000000000c1",
        "knowledge_ds": "00000000-0000-4000-8000-0000000000b1",
        "decision_view": "view://00000000-0000-4000-8000-0000000000a2",   # 각 DB 기본 보기(필터 없음)
        "todo_view": "view://00000000-0000-4000-8000-0000000000c2",
        "knowledge_view": "view://00000000-0000-4000-8000-0000000000b2",
        "decision_recent_view": "view://00000000-0000-4000-8000-0000000000a3",  # '작업자: 최근 편집순'
        "todo_recent_view": "view://00000000-0000-4000-8000-0000000000c3",
        "knowledge_recent_view": "view://00000000-0000-4000-8000-0000000000b3",
    },
    "sync_every_hours": 24,                            # 결정 사본·GitHub 사본 갱신 주기(새 대화와 무관한 유일한 호출)
    "approval_signals": os.path.join(ROOT, "ops", "approval-signals.txt"),
    "approval_max_chars": 60,
    "inject_max": 5,
    "inject_min_score": 3.0,
    "inject_mode": "semantic",
    "inject_candidate": "B",                            # 기본 후보
    "inject_threshold": 0.55,
    "inject_deadline_sec": 1.0,
    "start_inject_chars": 6000,
    "copy_stale_hours": 48,
    "review_overdue_days": 7,
    "config_git": {
        "dir": "~/.claude",
        "window_min": 30,
        "author": "brain-record <brain-record@localhost>",
    },
    "launchd_label": "com.dev.brain-record",
    # 노션 사본: 변경분은 '작업자: 최근 편집순' 보기(마지막 편집 내림차순), 야간은 기본 보기 전체
    "mirror": {"page_size": 25, "slack_sec": 300, "max_pages": 4, "every_min": 30, "night": [2, 6],
               "full_max_hours": 36, "body_cap": 30, "body_batch": 5},
    "backup": {"dir": "~/.local/state/brain/backup", "keep": {"keep_daily": 7, "keep_weekly": 5, "keep_monthly": 12}},
    "policy": {"enabled": True, "path": "~/docs/POLICY.md", "axis": "ACME", "chunk_chars": 8000, "model": "sonnet"},
    "conv_days": None,                                 # 대화 색인 범위(None = 남은 대화 전부)
    "conv_embed": True,                                # 야간 대화 색인 뒤 새 조각만 bge-m3 임베딩
    "vectors": True,                                   # 현재 기록 의미 검색 기본 켬
    "vector_dir": "~/.local/state/brain/record_vectors",
    "semantic_tick": False,                            # 설정에서 켬
    "semantic_dir": os.path.join(ROOT, 'data', 'conv'),
    "review_model": "haiku",                           # 주간 검토 판정 모델
    "search_text": {"enabled": False, "model": "haiku", "batch_size": 8, "max_input_chars": 24000,
                    "hours": [1, 7], "nightly_calls": 25, "weekly_calls": 100},
    "rec_quote_recent": 30,                            # rec 인용 대조: --session 의 최근 오너 메시지 몇 개에서 찾나
    "rec_near_min": 20,                                # 정산 행에 '중복 의심' 표시만(흡수 안 함): 같은 세션 이 분 안의 rec 행이면서
    "rec_near_sim": 0.1,                               # 유사도(trigram jaccard) 이 값 이상이거나, 같은 원문 메시지일 때
}

KINDS = ["결정", "번복", "철회", "할 일", "할 일 끝남", "지식", "미결 논의", "허브 질문"]
EXTRACT_VER = 2                                        # 추출 계약 판(일회성 진행 승인은 결정 아님). 요청 키에 들어간다


def _merge_config(dst, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge_config(dst[key], value)
        else:
            dst[key] = value


def cfg():
    """기본값 + 설정 파일. 파일이 없으면 기본값이고, 있는데 못 읽으면 ConfigError(꺼 둔 발행·호출이 기본값으로 켜지지 않게)."""
    c = json.loads(json.dumps(DEFAULTS))
    try:
        record = load_config().get("record", {})
    except FileNotFoundError:
        record = {}
    if not isinstance(record, dict):
        raise ConfigError("config.json 의 record 가 JSON 객체가 아님")
    _merge_config(c, record)
    over = os.environ.get("BRAIN_REC_CONFIG")
    if over:
        try:
            _merge_config(c, read_config(over))
        except FileNotFoundError:
            pass
    for k in ("db", "lock", "log", "projects_glob", "allowlist", "approval_signals"):
        c[k] = os.path.expanduser(c[k])
    c["config_git"]["dir"] = os.path.expanduser(c["config_git"]["dir"])
    return c


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def today():
    return datetime.datetime.now().strftime("%Y-%m-%d")


_TS = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(?:Z|([+-]\d\d):?(\d\d))?")


def parse_ts(s):
    """ISO 시각 → UTC datetime(소수 초는 마이크로초까지, 오프셋이 없으면 UTC). 형식이 다르면 None."""
    m = _TS.fullmatch(s or "")
    if not m:
        return None
    sec, frac, hours, minutes = m.groups()
    try:
        return datetime.datetime.fromisoformat("%s.%s%s:%s" % (
            sec, (frac or "")[:6].ljust(6, "0"), hours or "+00", minutes or "00")).astimezone(datetime.timezone.utc)
    except (ValueError, OverflowError):
        return None


def log(c, msg):
    try:
        os.makedirs(os.path.dirname(c["log"]), exist_ok=True)
        with open(c["log"], "a", encoding="utf-8") as f:
            f.write("%s %s\n" % (now_iso(), msg))
    except OSError:
        pass
