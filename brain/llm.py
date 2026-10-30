"""claude -p 호출 + JSON 추출."""
import json
import os
import shutil
import subprocess
import tempfile


class BudgetBlocked(RuntimeError):
    """사용량 예산 관문에 막힘(호출하지 않았다)."""


def call_claude(prompt, model="sonnet", timeout=300, kind="brain", c=None):
    """claude -p 한 번 → (본문, 목록가 비용). 기록 체계와 같은 관문(사용량 예산)·기록(usage_log)을 지나고,
    자식 환경에서 ANTHROPIC_API_KEY·AUTH_TOKEN·CLAUDECODE 를 뺀다(구독 인증만). 막히면 BudgetBlocked, 실패는 RuntimeError(기록은 '<kind>-실패').
    c = 관문·기록에 쓸 기록 체계 설정(없으면 전역 cfg()) — 시험·사본 실행은 임시 설정을 줘서 운영 usage_log 에 쓰지 않게 한다."""
    from .record import cfg as record_cfg
    from .record.claude import ClaudeError, _stream, child_env
    from .record.usage import guard_call, record_call
    c = c if c is not None else record_cfg()
    if kind == "maintain" and not c.get("llm_extract", False):
        raise BudgetBlocked("전체 추출 꺼짐(설정)")
    try:
        guard_call(c, kind)
    except ClaudeError as e:
        raise BudgetBlocked(str(e))
    cwd = tempfile.mkdtemp()
    try:
        p = subprocess.run(["claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose"],
                           input=prompt, cwd=cwd, env=child_env(), capture_output=True, text=True, timeout=timeout)
    except Exception:
        record_call(c, kind, None, ok=False)
        raise
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    final, rate = _stream(p.stdout)
    if p.returncode != 0 or final is None or final.get("is_error"):
        record_call(c, kind, rate, ok=False)
        raise RuntimeError("claude -p 실패(%d): %s" % (p.returncode, (p.stderr or (final or {}).get("result") or p.stdout)[:300]))
    record_call(c, kind, rate)
    return str(final.get("result", "")), float(final.get("total_cost_usd") or 0.0)


def run_claude(prompt, model="sonnet", timeout=300, kind="brain", c=None):
    return call_claude(prompt, model, timeout, kind, c)[0].strip()


def extract_json(text):
    """응답 속 첫 JSON 값(배열/객체) 추출. 없으면 None."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                return dec.raw_decode(text[i:])[0]
            except ValueError:
                continue
    return None
