"""claude -p 호출 두 종류. 기존 run_claude 는 그대로 두고 여기서 공식 플래그로 부른다.

추출용: --safe-mode + 훅 끔 + 도구 없음 + MCP 금지 + --json-schema + --no-session-persistence
노션용: 훅 끔 + 내장 도구 없음 + --allowedTools(그 호출의 노션 도구만) + --permission-mode dontAsk
       + --no-session-persistence. --safe-mode 금지(MCP 를 끈다). 모델은 페이로드를 그대로 호출만.
       쓰기는 훅을 끄는 대신 쓰기 직전 관문(write_guard.py)만 남긴다 — 사용자·프로젝트 설정은 읽지 않는다.
두 호출 모두 자식 환경에서 ANTHROPIC_API_KEY·ANTHROPIC_AUTH_TOKEN 을 뺀다(구독 인증만).
"""
import json
import os
import re
import subprocess
import sys

from .write_guard import fingerprint

from .check import mask_secrets

NO_HOOKS = '{"disableAllHooks":true}'
STRIP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")


class ClaudeError(Exception):
    def __init__(self, kind, msg):
        super().__init__("%s: %s" % (kind, msg))
        self.kind = kind


CWD = os.path.expanduser("~/.local/state/brain/claude-cwd")  # 고정 작업 폴더 — 호출마다 ~/.claude/projects 에 빈 폴더가 생기지 않게

# 노션 연결은 뒤에서 붙는다. 다 붙기 전에 첫 요청이 나가면 모델이 쓸 도구가 없으므로 시작할 때 기다리게 한다
RELAY_ENV = {"MCP_CONNECTION_NONBLOCKING": "0", "MCP_CONNECT_TIMEOUT_MS": "30000"}


def child_env():
    env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV}
    env["MAX_MCP_OUTPUT_TOKENS"] = env.get("BRAIN_REC_MCP_TOKENS", "120000")  # 큰 보기 응답이 파일로 잘려 나가지 않게
    return env


def auth_method():
    """구독 인증인지(launchd 환경 확인용). 실패면 None."""
    try:
        p = subprocess.run(["claude", "auth", "status"], capture_output=True, text=True, timeout=20, env=child_env())
        return json.loads(p.stdout).get("authMethod")
    except Exception:
        return None


def extract_cmd(model, schema):
    return ["claude", "-p", "--model", model, "--safe-mode", "--settings", NO_HOOKS,
            "--no-session-persistence", "--tools", "", "--disallowedTools", "mcp__*",
            "--output-format", "stream-json", "--verbose", "--json-schema", json.dumps(schema, ensure_ascii=False)]


def notion_cmd(model, tools, approved=None):
    """approved = 쓰기 호출 하나의 지문. 주면 그 호출이 아닌 도구 실행을 실행 전에 막는다(훅이 못 떠도 막힘: onFailure)."""
    settings = ["--settings", NO_HOOKS]
    if approved:
        guard = {"type": "command", "command": sys.executable, "timeout": 30, "onFailure": "block",
                 "args": ["-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "write_guard.py"), approved]}
        settings = ["--settings", json.dumps({"hooks": {"PreToolUse": [{"hooks": [guard]}]}}), "--setting-sources", ""]
    return ["claude", "-p", "--model", model] + settings + [
        "--no-session-persistence", "--tools", "", "--allowedTools", ",".join(tools), "--permission-mode", "dontAsk",
        "--output-format", "stream-json", "--verbose"]


def _run(cmd, prompt, timeout, env=None):
    os.makedirs(CWD, exist_ok=True)
    try:
        p = subprocess.run(cmd, input=prompt, cwd=CWD, env=dict(child_env(), **(env or {})), capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ClaudeError("시간 초과", "%ds" % timeout)
    except UnicodeError:
        raise ClaudeError("모델 출력 해독 실패", "UTF-8 스트림을 읽을 수 없음")
    except OSError as e:
        raise ClaudeError("실행 실패", str(e))
    return p


LIMIT_RX = re.compile(r"hit your (?:session|usage|weekly) limit[^\"\n]*|usage limit reached[^\"\n]*", re.I)


def limit_hit(final, stdout):
    """구독 사용 한도에 걸리면 '도구 안 부름'이 아니라 '사용 한도'로("You've hit your session limit · resets …")."""
    if (final or {}).get("terminal_reason") == "api_error" or (final or {}).get("is_error"):
        m = LIMIT_RX.search(stdout or "")
        if m:
            raise ClaudeError("사용 한도", m.group(0)[:120])


RATE_FILE = os.path.expanduser("~/.local/state/brain/usage-last.json")
RATE_WINDOWS = (("f", "five_hour"), ("w", "seven_day"))


def valid_usage(value):
    return type(value) in (int, float) and 0 <= value < float("inf")


def rate_window(info, name):
    windows = info.get("unifiedWindows") if isinstance(info, dict) else None
    window = windows.get(name) if isinstance(windows, dict) else None
    return window if isinstance(window, dict) else {}


def rate_usage(info):
    d = {"status": info.get("status")}
    for prefix, name in RATE_WINDOWS:
        window = rate_window(info, name)
        util = window.get("utilization")
        if not valid_usage(util):
            util = None
        d[prefix + "_util"] = util
        d[prefix + "_pct"] = round(100 * util) if util is not None else None
        d[prefix + "_rst"] = window.get("resetsAt") if util is not None else None
        if "status" in window:
            d[prefix + "_status"] = window["status"]
    return d


def save_rate(info):
    """stream-json 의 rate_limit_event(5시간·주간 사용률)를 남긴다 — 사용량 예산(worker)과 측정 스크립트가 읽는다."""
    try:
        d = rate_usage(info)
        d["saved_at"] = int(__import__("time").time())
        os.makedirs(os.path.dirname(RATE_FILE), exist_ok=True)
        tmp = RATE_FILE + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as f:
            json.dump(d, f)
        os.replace(tmp, RATE_FILE)
    except Exception:
        pass


def _stream(stdout):
    final, rate = None, None
    for ln in (stdout or "").splitlines():
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        if ev.get("type") == "result":
            final = ev
        elif ev.get("type") == "rate_limit_event":
            rate = ev.get("rate_limit_info")
    if isinstance(rate, dict):
        save_rate(rate)
    return final, rate


GUARD_C = None  # 시험·특수 호출이 관문에 쓸 설정을 바꿀 때(기본: 기록 체계 설정)


def logged_probe(c):
    """관문이 값이 낡아 부르는 작은 probe 호출도 usage_log 에 남기는 probe 함수. 실패(값 못 받음)도 'probe-실패'로 남긴다."""
    def f():
        from .usage import LAST, _load, probe, record_call
        p = probe()
        rate = None
        if p:
            last = _load(LAST) or {}  # probe 의 rate_limit_event 는 save_rate 가 리셋 시각과 함께 남긴다
            rate = {"unifiedWindows": {"five_hour": {"utilization": p.get("f_util"), "resetsAt": last.get("f_rst")},
                                       "seven_day": {"utilization": p.get("w_util"), "resetsAt": last.get("w_rst")}}}
        record_call(c, "probe", rate, ok=bool(p))
        return p
    return f


def _guard(kind):
    """모델 호출 직전 사용량 관문(모든 claude 호출이 한 곳을 지난다). 막히면 ClaudeError('사용량 예산').
    값이 낡아 probe 를 부르면 그 호출도 usage_log 에 남긴다."""
    if not kind:
        return None
    from . import cfg
    from .usage import gate
    c = GUARD_C or cfg()
    ok, why = gate(c, probe_fn=logged_probe(c))
    if not ok:
        raise ClaudeError("사용량 예산", why)
    return c


def _note(c, kind, rate, ok):
    if kind and c is not None:
        from .usage import record_call
        record_call(c, kind, rate, ok=ok)


def run_extract(prompt, schema, model, timeout, kind=None):
    """→ (structured dict, meta). 실패는 예외(0건이 아니다).
    kind 를 주면 관문(사용량 예산)을 지나고 usage_log 에 남긴다(실패한 호출도). 작업자 추출은 호출부가 따로 하므로 주지 않는다."""
    gc = _guard(kind)
    try:
        r = _run_extract(prompt, schema, model, timeout)
    except Exception as e:
        _note(gc, kind, getattr(e, "rate", None), False)
        raise
    _note(gc, kind, r[1].get("rate"), True)
    return r


def _run_extract(prompt, schema, model, timeout):
    p = _run(extract_cmd(model, schema), mask_secrets(prompt), timeout)
    d, rate = _stream(p.stdout)
    try:
        return _check_extract(p, d, rate)
    except ClaudeError as e:
        e.rate = rate  # 실패한 호출도 사용률과 함께 기록되게
        raise


def _check_extract(p, d, rate):
    if d is None:
        raise ClaudeError("모델 출력 파싱 실패", (p.stderr or p.stdout)[-300:])
    limit_hit(d, p.stdout)
    if p.returncode != 0 or d.get("is_error"):
        raise ClaudeError("모델 실패", (d.get("result") or p.stderr or "")[:300])
    if d.get("stop_reason") == "max_tokens" or d.get("terminal_reason") not in (None, "completed"):
        raise ClaudeError("출력 잘림", str(d.get("stop_reason")) + "/" + str(d.get("terminal_reason")))
    so = d.get("structured_output")
    if not isinstance(so, dict):
        raise ClaudeError("스키마 실패", "structured_output 없음")
    u = d.get("usage") or {}
    return so, {"cost": d.get("total_cost_usd") or 0, "session_id": d.get("session_id"),
                "in_tokens": (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0),
                "out_tokens": u.get("output_tokens") or 0, "rate": rate}


def run_notion(tool, args, model, timeout, paginate=False, write=False):
    """노션 MCP 도구 하나를 페이로드 그대로 호출시키고, 모델 말이 아니라 실제 tool_use 입력·tool_result 를 돌려준다.
    write=True 면 인자가 args 와 다른 호출은 실행 전에 막힌다.
    → {"calls": [(input, result_text, is_error)], "cost": x}"""
    prompt = ("You are a relay. Call the tool `%s` with EXACTLY the JSON arguments below — do not change, "
              "translate, reorder or add anything. %s Do not call any other tool. After the tool returns, reply only DONE.\n\n"
              "ARGUMENTS:\n%s") % (
        tool,
        "If the result has has_more=true, call the same tool again with the same arguments plus start_cursor=next_cursor until has_more is false." if paginate else "Call it once.",
        json.dumps(args, ensure_ascii=False))
    return _guarded_relay(notion_cmd(model, [tool], fingerprint(tool, args) if write else None), prompt, timeout)


def run_notion_multi(items, model, timeout):
    """여러 노션 호출을 claude -p 한 번에(고정비 한 번). items = [(도구, 인자)] — 순서대로 각각 한 번, 인자 그대로.
    → run_notion 과 같은 모양. 어느 호출이 됐는지는 호출부가 인자로 맞춘다."""
    lines = ["%d. tool `%s` with arguments: %s" % (i + 1, t, json.dumps(a, ensure_ascii=False)) for i, (t, a) in enumerate(items)]
    prompt = ("You are a relay. Make the following tool calls in order, each exactly once, with EXACTLY the given JSON "
              "arguments — do not change, translate, reorder or add anything, and do not paginate. Do not call any other "
              "tool. After the last call returns, reply only DONE.\n\n" + "\n".join(lines))
    tools = sorted({t for t, _ in items})
    return _guarded_relay(notion_cmd(model, tools), prompt, timeout)


def _guarded_relay(cmd, prompt, timeout, kind="notion"):
    gc = _guard(kind)
    try:
        r = _relay_stream(_run(cmd, prompt, timeout, RELAY_ENV))
    except Exception:
        _note(gc, kind, None, False)
        raise
    _note(gc, kind, r.get("rate"), True)
    return r


def _relay_stream(p):
    calls, pending, cost, final, rate = [], {}, 0, None, None
    uses = []
    incomplete = p.returncode != 0
    for ln in p.stdout.splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except ValueError:
            incomplete = True
            continue
        if not isinstance(ev, dict):
            incomplete = True
            continue
        t = ev.get("type")
        if t in ("assistant", "user"):
            msg = ev.get("message") or {}
            blocks = msg.get("content", []) if isinstance(msg, dict) else None
            if t == "user" and isinstance(blocks, str):
                continue
            if not isinstance(blocks, list):
                incomplete = True
                continue
            for b in blocks:
                if not isinstance(b, dict):
                    incomplete = True
                    continue
                if t == "assistant" and b.get("type") == "tool_use":
                    uses.append(b.get("name"))
                    uid = b.get("id")
                    if not isinstance(uid, str) or not uid or uid in pending:
                        incomplete = True
                        continue
                    pending[uid] = (b.get("name"), b.get("input"))
                elif t == "user" and b.get("type") == "tool_result":
                    uid = b.get("tool_use_id")
                    if not isinstance(uid, str) or uid not in pending:
                        incomplete = True
                        continue
                    name, inp = pending.pop(uid)
                    c = b.get("content")
                    if isinstance(c, list):
                        c = "\n".join(x["text"] for x in c if isinstance(x, dict) and isinstance(x.get("text"), str))
                    if c is not None and not isinstance(c, str):
                        incomplete = True
                        c = ""
                    calls.append({"name": name, "input": inp, "result": c or "", "is_error": bool(b.get("is_error"))})
        elif t == "result":
            final = ev
            cost = ev.get("total_cost_usd") or 0
        elif t == "rate_limit_event":
            rate = ev.get("rate_limit_info")
            save_rate(rate)
    if final is None:
        raise ClaudeError("노션 호출 결과 없음", (p.stderr or p.stdout)[-300:])
    limit_hit(final, p.stdout)
    incomplete = (incomplete or bool(pending) or bool(final.get("is_error")) or
                  final.get("stop_reason") == "max_tokens" or final.get("terminal_reason") not in (None, "completed"))
    return {"calls": calls, "cost": cost, "denials": final.get("permission_denials") or [],
            "is_error": final.get("is_error"), "rate": rate, "uses": uses, "incomplete": incomplete}
