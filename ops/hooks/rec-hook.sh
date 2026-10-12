#!/bin/sh
# 기록 체계 훅. 로컬만·빠르게·실패해도 세션을 막지 않는다.
PYTHONPATH=/Users/dev/Developer/projects/brain /usr/bin/python3 -m brain.record.hooks "$1" 2>/dev/null
exit 0
