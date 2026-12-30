#!/bin/sh
# Runs image jobs two at a time. Each argument is "NAME|PROMPT_FILE|ref.png,ref.png"
for j in "$@"; do
  n=${j%%|*}; r=${j#*|}; p=${r%%|*}; refs=$(echo "${r#*|}" | tr ',' ' ')
  third_party/venv/Scripts/python.exe art/astra.py $n $p $refs &
  while [ $(jobs -r | wc -l) -ge ${LANES:-2} ]; do sleep 1; done
done
wait
