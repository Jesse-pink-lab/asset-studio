#!/bin/sh
# Rebuilds villagers from their fitted heads and photographs, three at a time: dev/people.sh NAME ...
P=third_party/venv/Scripts/python.exe; $P art/body.py "$@" > art/logs/body.log 2>&1
for n in "$@"; do ( $P art/outfit.py $n > art/logs/o_$n.log 2>&1; $P art/bake.py $n 2>&1 | tail -2 ) & while [ $(jobs -r | wc -l) -ge ${LANES:-3} ]; do sleep 1; done; done; wait
