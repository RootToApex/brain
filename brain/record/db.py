"""SQLite 하나. 결정·할 일·지식의 원본(records)이 여기 있고 노션은 사본이다. 그 밖에 대기열·처리 지점·변경 로그·노션 사본·조회 기록·설정 변경 기록·작업자 상태를 담는다."""
import json
import os
import sqlite3

from . import now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
-- 처리 지점: 파일마다(바이트 위치 + 마지막 메시지 UUID). 메시지 UUID 는 전역 표(messages)로 중복 없이 한 번만 처리
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, offset INTEGER, last_uuid TEXT, size INTEGER,
  parse_errors INTEGER DEFAULT 0, updated_at TEXT);
CREATE TABLE IF NOT EXISTS messages(uuid TEXT PRIMARY KEY, file TEXT, line INTEGER, session_id TEXT, ts TEXT,
  role TEXT, text TEXT, seg_id INTEGER, extra TEXT);
-- 구간: 대기 / 추출 중 / 성공 / 실패(+사유)
CREATE TABLE IF NOT EXISTS segments(id INTEGER PRIMARY KEY, file TEXT, session_id TEXT, units TEXT, context TEXT,
  status TEXT, reason TEXT, attempts INTEGER DEFAULT 0, created_at TEXT, updated_at TEXT, cost REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS candidates(id INTEGER PRIMARY KEY, seg_id INTEGER, req_key TEXT UNIQUE, kind TEXT,
  quote TEXT, src_uuid TEXT, src_start INTEGER, src_end INTEGER, proposal_uuid TEXT, proposal_quote TEXT,
  speaker TEXT, decider TEXT, certainty TEXT, axis TEXT, data TEXT, paths TEXT, session_id TEXT, ts TEXT,
  status TEXT, note TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS cand_src ON candidates(src_uuid);
-- 승인 신호·선택지 답 훅이 잡은 것. 정산이 구조화한다
CREATE TABLE IF NOT EXISTS captures(id INTEGER PRIMARY KEY, path TEXT, session_id TEXT, transcript TEXT,
  ts TEXT, proposal_uuid TEXT, proposal_text TEXT, answer_text TEXT, answer_uuid TEXT, tool_use_id TEXT,
  status TEXT, cand_id INTEGER, created_at TEXT);
-- 미해결 맥락: 세션별 직전 제안·질문("응, 그걸로" 판단용)
CREATE TABLE IF NOT EXISTS unresolved(session_id TEXT PRIMARY KEY, items TEXT, updated_at TEXT);
-- 대기열: 요청 키 고유. 성공해도 지우지 않는다
CREATE TABLE IF NOT EXISTS queue(id INTEGER PRIMARY KEY, req_key TEXT UNIQUE, op TEXT, db TEXT, target TEXT,
  payload TEXT, status TEXT, notion_id TEXT, attempts INTEGER DEFAULT 0, last_error TEXT, cand_id INTEGER,
  flags TEXT, created_at TEXT, updated_at TEXT, sent_at TEXT);
CREATE TABLE IF NOT EXISTS changelog(id INTEGER PRIMARY KEY, ts TEXT, kind TEXT, page_id TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS notion_copy(page_id TEXT PRIMARY KEY, db TEXT, title TEXT, axis TEXT, status TEXT,
  kind TEXT, always_read INTEGER, review TEXT, review_owner TEXT, review_date TEXT, record_key TEXT,
  props TEXT, ai_last TEXT, copied_at TEXT, display_id TEXT);
CREATE TABLE IF NOT EXISTS lookups(id INTEGER PRIMARY KEY, ts TEXT, axis TEXT, ok INTEGER, count INTEGER,
  complete INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS config_changes(id INTEGER PRIMARY KEY, ts TEXT, session_id TEXT, source TEXT,
  file_path TEXT, commit_hash TEXT);
CREATE TABLE IF NOT EXISTS worker_state(stage TEXT PRIMARY KEY, last_ok TEXT, last_err TEXT, err_kind TEXT,
  detail TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS counters(day TEXT, key TEXT, n INTEGER, PRIMARY KEY(day, key));
CREATE TABLE IF NOT EXISTS allowed_targets(id TEXT PRIMARY KEY, note TEXT, created_at TEXT);
-- 로컬 원본: 결정·할 일·미결 논의·설정 변경, 지식 중 조사·방법·운영법·초안. 노션에 올리지 않는다.
-- page_id = 표시 ID(DEC-n / TSK-n / KNW-n). props = 노션 속성 이름 그대로. 관계는 표시 ID 목록
CREATE TABLE IF NOT EXISTS records(page_id TEXT PRIMARY KEY, db TEXT, display_id TEXT UNIQUE, title TEXT, axis TEXT,
  status TEXT, kind TEXT, always_read INTEGER DEFAULT 0, review TEXT, review_owner TEXT, review_date TEXT,
  record_key TEXT UNIQUE, props TEXT, body TEXT, notion_page_id TEXT, source TEXT, created_at TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS records_db ON records(db, status);
-- 모델 호출마다 구독 사용률(rate_limit_event). 라이브·소급 몫 주간 사용량 집계용
CREATE TABLE IF NOT EXISTS usage_log(id INTEGER PRIMARY KEY, ts TEXT, kind TEXT, seg_id INTEGER, w_util REAL,
  f_util REAL, w_rst INTEGER);
-- 노션 사본에서 사라진 행(야간 전체 순회가 끝까지 읽었을 때만). 백업·복원용으로 남긴다
CREATE TABLE IF NOT EXISTS notion_deleted(page_id TEXT, db TEXT, title TEXT, props TEXT, deleted_at TEXT, last_seen TEXT);
-- 페이지 본문 사본(백업용). 작업자가 만든 행은 보낸 본문, 그 밖은 '마지막 편집'이 바뀐 행을 상한 안에서 fetch
CREATE TABLE IF NOT EXISTS bodies(page_id TEXT PRIMARY KEY, db TEXT, content TEXT, source TEXT, edited TEXT, fetched_at TEXT);
"""
# 이미 있는 표에 뒤에 생긴 열(ALTER 는 멱등이 아니라 있는지 보고 더한다)
MIGRATE = [("notion_copy", "last_edited", "TEXT"), ("notion_copy", "owner_edited", "INTEGER DEFAULT 0"),
           ("files", "ident", "TEXT"), ("files", "tail_hash", "TEXT")]  # 파일 정체(inode·수정 시각)와 처리 지점 앞 조각의 지문


def is_operating_db(path, c=None):
    """path 가 운영 기록 DB(설정의 db 와 기본 위치)와 같은 파일인가 — 심볼릭·하드 링크 별칭도 같은 파일로 본다."""
    default = os.path.expanduser("~/.local/state/brain/record.db")
    for op in {default, os.path.expanduser((c or {}).get("db") or default)}:
        try:
            if os.path.samefile(path, op):
                return True
        except OSError:  # 둘 중 하나가 없으면 같은 파일일 수 없다
            continue
    return False


def connect(path, timeout=5, *, readonly=False):
    if readonly:
        from pathlib import Path
        uri = Path(os.path.abspath(path)).as_uri() + "?mode=ro"
        con = sqlite3.connect(uri, timeout=timeout, isolation_level=None, uri=True)
    else:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        # 대화 원문이 들어가므로 주인만 읽게 둔다. -wal·-shm 은 SQLite 가 DB 와 같은 권한으로 만든다.
        os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
        if os.stat(path).st_mode & 0o077:
            os.chmod(path, 0o600)
        con = sqlite3.connect(path, timeout=timeout, isolation_level=None)  # 자동 커밋, 트랜잭션은 BEGIN 으로 명시
    try:
        con.row_factory = sqlite3.Row
        if readonly:
            return con
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
        for t, col, typ in MIGRATE:
            have = {r[1] for r in con.execute("PRAGMA table_info(%s)" % t)}
            if col not in have:
                try:
                    con.execute("ALTER TABLE %s ADD COLUMN %s %s" % (t, col, typ))
                except sqlite3.OperationalError:  # 다른 프로세스가 먼저 더함
                    pass
    except BaseException:
        con.close()
        raise
    return con


class tx:
    """with tx(con): ... — BEGIN IMMEDIATE / COMMIT / ROLLBACK."""

    def __init__(self, con):
        self.con = con

    def __enter__(self):
        self.con.execute("BEGIN IMMEDIATE")
        return self.con

    def __exit__(self, et, ev, tb):
        self.con.execute("ROLLBACK" if et else "COMMIT")
        return False


def meta_get(con, k, default=None):
    r = con.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return r["v"] if r else default


def meta_set(con, k, v):
    con.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))


def stage_ok(con, stage, detail=None):
    t = now_iso()
    con.execute("""INSERT INTO worker_state(stage,last_ok,detail,updated_at,err_kind,last_err) VALUES(?,?,?,?,NULL,NULL)
      ON CONFLICT(stage) DO UPDATE SET last_ok=excluded.last_ok, detail=excluded.detail,
      updated_at=excluded.updated_at, err_kind=NULL, last_err=NULL""", (stage, t, detail, t))


def stage_err(con, stage, kind, detail):
    t = now_iso()
    con.execute("""INSERT INTO worker_state(stage,last_err,err_kind,detail,updated_at) VALUES(?,?,?,?,?)
      ON CONFLICT(stage) DO UPDATE SET last_err=excluded.last_err, err_kind=excluded.err_kind,
      detail=excluded.detail, updated_at=excluded.updated_at""", (stage, t, kind, str(detail)[:500], t))


def bump(con, day, key, n=1):
    con.execute("""INSERT INTO counters(day,key,n) VALUES(?,?,?)
      ON CONFLICT(day,key) DO UPDATE SET n=n+excluded.n""", (day, key, n))


def counter(con, day, key):
    r = con.execute("SELECT n FROM counters WHERE day=? AND key=?", (day, key)).fetchone()
    return r["n"] if r else 0


def changelog(con, kind, page_id, detail):
    con.execute("INSERT INTO changelog(ts,kind,page_id,detail) VALUES(?,?,?,?)",
                (now_iso(), kind, page_id, json.dumps(detail, ensure_ascii=False) if not isinstance(detail, str) else detail))
