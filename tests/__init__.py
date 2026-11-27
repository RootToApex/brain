"""시험의 기본 저장 경로와 호출 세션을 격리하고 HOME은 보존한다."""
import atexit
import fcntl
import os
import sys
import tempfile

import brain


os.environ.pop('CLAUDE_CODE_SESSION_ID', None)

REAL_HOME = os.path.realpath(os.path.expanduser('~'))
REAL_STATE = os.path.join(REAL_HOME, '.local', 'state', 'brain')
REAL_DATA = os.path.join(brain.ROOT, 'data')
_temporary = tempfile.TemporaryDirectory(prefix='brain-tests-')
TEST_ROOT = _temporary.name
_home = os.environ.get('HOME')
_data = brain.DATA
_bytecode = sys.dont_write_bytecode
sys.dont_write_bytecode = True
brain.DATA = os.path.join(TEST_ROOT, 'data')
os.makedirs(brain.DATA)

# ROOT에서 직접 조합한 기본 경로도 시험용 DATA로 돌린다.
from brain.record import DEFAULTS


def _temporary_paths(value):
    if isinstance(value, dict):
        return {key: _temporary_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_temporary_paths(item) for item in value]
    if isinstance(value, str) and value.startswith(REAL_DATA + os.sep):
        return brain.DATA + value[len(REAL_DATA):]
    return value


_defaults = DEFAULTS.copy()
DEFAULTS.update(_temporary_paths(DEFAULTS))
DEFAULTS['vector_dir'] = os.path.join(TEST_ROOT, 'record_vectors')

# vectors.options에는 DEFAULTS와 별개인 기본 경로가 있다. 명시한 경로는 보존한다.
from brain.record import vectors

_vector_options = vectors.options


def _temporary_vector_options(cfg):
    options = _vector_options(cfg)
    if 'vector_dir' not in cfg.get('record', {}):
        options['vector_dir'] = DEFAULTS['vector_dir']
    return options


vectors.options = _temporary_vector_options


class RealPathWrite(AssertionError):
    """시험이 실제 brain 상태 폴더나 저장소 data에 쓰려고 했다."""


def _check_write(path, dir_fd=None):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    path = os.fsdecode(path)
    if not os.path.isabs(path) and dir_fd is not None and dir_fd != -1:
        if hasattr(fcntl, 'F_GETPATH'):
            base = os.fsdecode(fcntl.fcntl(dir_fd, fcntl.F_GETPATH, bytes(1024)).split(b'\0', 1)[0])
        else:
            base = os.readlink('/proc/self/fd/' + str(dir_fd))
        path = os.path.join(base, path)
    path = os.path.realpath(path)
    if os.path.commonpath((path, TEST_ROOT)) == TEST_ROOT:
        return
    for protected in (REAL_STATE, REAL_DATA):
        if os.path.commonpath((path, protected)) == protected:
            raise RealPathWrite('시험의 실제 경로 쓰기: ' + path)


def _audit(event, args):
    if event == 'open':
        path, mode, flags = args
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            _check_write(path)
    elif event in ('os.mkdir', 'os.chmod'):
        _check_write(args[0], args[2])
    elif event in ('os.remove', 'os.rmdir'):
        _check_write(args[0], args[1])
    elif event in ('os.truncate', 'os.utime'):
        _check_write(args[0])
    elif event in ('os.rename', 'os.link'):
        _check_write(args[0], args[2])
        _check_write(args[1], args[3])
    elif event == 'os.symlink':
        _check_write(args[1], args[2])
    elif event == 'sqlite3.connect':
        path = os.fsdecode(args[0])
        if path != ':memory:' and not (path.startswith('file:') and 'mode=ro' in path):
            _check_write(path.removeprefix('file:').split('?')[0])


sys.addaudithook(_audit)


def _restore():
    brain.DATA = _data
    vectors.options = _vector_options
    DEFAULTS.clear()
    DEFAULTS.update(_defaults)
    sys.dont_write_bytecode = _bytecode
    _temporary.cleanup()


atexit.register(_restore)
