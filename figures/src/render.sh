#!/usr/bin/env bash
# 把本目录的 M*_*.html 用无头 Chrome 渲染成上一级目录的同名 PNG（2 倍像素密度，白底）。
# 图的尺寸写在每个 html 的 <body data-size="宽x高">；数字来源见 ../../M1_图表.md。
set -euo pipefail
cd "$(dirname "$0")"
for f in M*_*.html; do
  name="${f%.html}"
  size=$(sed -n 's/.*data-size="\([0-9]*x[0-9]*\)".*/\1/p' "$f" | head -1)
  w=${size%x*}; h=${size#*x}
  google-chrome --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size="$w,$h" --screenshot="$PWD/../$name.png" "file://$PWD/$f" >/dev/null 2>&1
  echo "rendered ../$name.png (${w}x${h} @2x)"
done
