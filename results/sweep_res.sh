#!/bin/bash
cd /home/nbaktygali/AE-gram
for KM in "32 129" "64 129" "32 513" "128 513" "256 513" "256 129"; do
  set -- $KM
  .venv/bin/python -m training.train --config training/configs/base.yaml --set name=res_K$1_M$2 K=$1 M=$2 threads=5 2>&1 | grep -E "^(data|epoch)" | sed "s/^/[K$1 M$2] /"
done
