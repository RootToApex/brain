"""세컨드 브레인 CLI (표준 라이브러리만)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


class ConfigError(ValueError):
    """설정 파일이 있는데 읽지 못했다."""


def read_config(path):
    """설정 JSON 객체. 없으면 FileNotFoundError, 있는데 못 읽거나 객체가 아니면 ConfigError."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as e:
        raise ConfigError("설정을 읽지 못함(%s): %s" % (path, e)) from e
    if not isinstance(data, dict):
        raise ConfigError("설정이 JSON 객체가 아님(%s)" % path)
    return data


def load_config():
    return read_config(os.path.join(ROOT, "config.json"))


def expand(p):
    return os.path.expanduser(p)


def short(p):
    home = os.path.expanduser("~")
    return "~" + p[len(home):] if p.startswith(home + os.sep) else p
