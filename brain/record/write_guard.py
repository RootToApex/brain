"""노션 쓰기 직전 관문: claude -p 의 PreToolUse 훅으로 떠서, 승인한 도구·인자의 지문과 같을 때만 호출을 통과시킨다.

쓰는 법(claude.notion_cmd 가 만든다): python3 -I write_guard.py <승인 지문>. 표준 입력은 훅 입력 JSON.
다르거나 입력을 못 읽으면 종료 2(도구 실행 전 차단). 통과는 종료 0 에 출력 없음 — 허용 도구 판정은 그대로 남는다.
"""
import hashlib
import json
import sys


def fingerprint(tool, args):
    return hashlib.sha256(json.dumps([tool, args], sort_keys=True).encode("ascii")).hexdigest()


def main():
    try:
        call = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        approved = fingerprint(call["tool_name"], call["tool_input"]) == sys.argv[1]
    except Exception as e:
        print("훅 입력을 읽지 못함 — 실행하지 않음: %r" % e, file=sys.stderr)
        return 2
    if not approved:
        print("승인한 인자와 달라 실행하지 않음. 다시 호출하지 말고 DONE 으로 끝낼 것", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
