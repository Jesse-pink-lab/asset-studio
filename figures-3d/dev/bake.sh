#!/usr/bin/env bash
# Bakes the named scripts, three at a time. Usage: dev/bake.sh models/inn models/barn
cd "$(dirname "$0")/.."
printf '%s\n' "$@" | xargs -P 3 -I{} bash -c './dev/clay.sh bake {}.ts 2>&1 | grep -v "^Models\|^  primitives" | cut -c1-240 | head -12'
