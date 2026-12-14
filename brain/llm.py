"""claude -p 호출 + JSON 추출."""
import json
import os
import subprocess


LLM_DISABLED = ("언어 모델 호출이 꺼져 있습니다(config.json의 record.llm_extract=false). "
                "다시 켜려면 config.json에서 record.llm_extract=true로 설정하세요.")


class BudgetBlocked(RuntimeError):
    """사용량 예산 관문에 막힘(호출하지 않았다)."""


class LLMDisabled(BudgetBlocked):
    """설정으로 모델 호출이 꺼져 있다."""


def require_llm_enabled(c=None):
    from .record import cfg
    c = cfg() if c is None else c
    if not c.get("llm_extract", False):
        raise LLMDisabled(LLM_DISABLED)
    return c


def call_claude(prompt, model="sonnet", timeout=300, kind="brain", c=None):
    """claude -p 한 번 → (본문, 목록가 비용). 기록 체계와 같은 관문(사용량 예산)·기록(usage_log)을 지나고,
    자식 환경에서 ANTHROPIC_API_KEY·AUTH_TOKEN·CLAUDECODE 를 뺀다(구독 인증만). 막히면 BudgetBlocked, 실패는 RuntimeError(기록은 '<kind>-실패').
    c = 관문·기록에 쓸 기록 체계 설정(없으면 전역 cfg()) — 시험·사본 실행은 임시 설정을 줘서 운영 usage_log 에 쓰지 않게 한다."""
    from .record.check import mask_secrets
    from .record.claude import CWD, NO_HOOKS, ClaudeError, _stream, child_env
    from .record.usage import guard_call, record_call
    c = require_llm_enabled(c)
    try:
        guard_call(c, kind)
    except ClaudeError as e:
        raise BudgetBlocked(str(e))
    try:
        os.makedirs(CWD, exist_ok=True)
        p = subprocess.run(["claude", "-p", "--model", model, "--safe-mode", "--settings", NO_HOOKS,
                            "--no-session-persistence", "--tools", "", "--disallowedTools", "mcp__*",
                            "--output-format", "stream-json", "--verbose"],
                           input=mask_secrets(prompt), cwd=CWD, env=child_env(), capture_output=True, text=True, timeout=timeout)
    except Exception:
        record_call(c, kind, None, ok=False)
        raise
    final, rate = _stream(p.stdout)
    if p.returncode != 0 or final is None or final.get("is_error"):
        record_call(c, kind, rate, ok=False)
        raise RuntimeError("claude -p 실패(%d): %s" % (p.returncode, (p.stderr or (final or {}).get("result") or p.stdout)[:300]))
    record_call(c, kind, rate)
    return str(final.get("result", "")), float(final.get("total_cost_usd") or 0.0)


def run_claude(prompt, model="sonnet", timeout=300, kind="brain", c=None):
    return call_claude(prompt, model, timeout, kind, c)[0].strip()


def extract_json(text, accept=None):
    """응답 속 첫 JSON 배열/객체를 찾는다. accept가 있으면 그 조건을 만족해야 한다."""
    dec = json.JSONDecoder()
    i = 0
    while i < len(text):
        if text[i] in "[{":
            try:
                value, end = dec.raw_decode(text, i)
            except ValueError:
                i += 1
                continue
            if accept is None or accept(value):
                return value
            i = end
        else:
            i += 1
    return None
