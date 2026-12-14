#!/bin/sh
# plist 틀의 @ROOT@·@HOME@ 을 채워 표준출력으로 낸다: render-plist.sh <틀> <모듈 루트> <홈>
set -eu
esc() { printf '%s' "$1" | sed 's/[&|\\]/\\&/g'; }
sed -e "s|@ROOT@|$(esc "$2")|g" -e "s|@HOME@|$(esc "$3")|g" "$1"
