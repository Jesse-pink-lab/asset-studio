#!/usr/bin/env bash
# Rebuilds trees, plants and ground maps in the order they need each other. Usage: sh dev/plants.sh [land | trees | all]
#   land   after moving paths, fields, houses or fences: planting, ground maps, terrain, meadow (default)
#   trees  after changing models/trees.ts: trees, the pictures of distant trees
#   all    both. The leaf pictures themselves come from art/twigs.py; its first lines say how to run it.
cd "$(dirname "$0")/.." || exit 1
bake() { for f in "$@"; do ./dev/clay.sh bake "$f" 2>&1 | grep -E "rror|Baked|trees [0-9]|if all were" | cut -c1-200 || exit 1; done; }
what="${1:-land}"
if [ "$what" != land ]; then bake models/trees.ts textures/faraway.png.ts textures/faraway_n.png.ts; fi
if [ "$what" != trees ]; then bake models/planting.ts textures/ground.png.ts textures/lanes.png.ts textures/floor.png.ts textures/height.png.ts models/terrain.ts models/meadow.ts; fi
