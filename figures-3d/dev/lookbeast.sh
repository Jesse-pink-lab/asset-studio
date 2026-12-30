#!/bin/sh
"/c/Program Files/Blender Foundation/Blender 5.2/blender.exe" -b --factory-startup -P art/look_beast.py -- "$@" 2>&1 | grep "^saved\|Error\|Traceback" || true
