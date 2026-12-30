#!/bin/sh
# Drapes garments, three people at a time: dev/drape.sh NAME ...
for n in "$@"; do
  "/c/Program Files/Blender Foundation/Blender 5.2/blender.exe" -b --factory-startup -P art/drape.py -- $n 2>&1 | grep "DRAPED\|Error\|error\|Traceback" &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 0.5; done
done
wait
