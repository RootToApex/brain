"""claude -p 호출 + JSON 추출."""
import json
import os
import shutil
import subprocess
import tempfile


def run_claude(prompt, model="sonnet", timeout=300):
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    cwd = tempfile.mkdtemp()
    try:
        p = subprocess.run(["claude", "-p", "--model", model], input=prompt, cwd=cwd, env=env,
                           capture_output=True, text=True, timeout=timeout)
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    if p.returncode != 0:
        raise RuntimeError("claude -p 실패(%d): %s" % (p.returncode, p.stderr[:300]))
    return p.stdout.strip()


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
