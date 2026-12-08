#!/bin/bash
cd /home/nbaktygali/AE-gram
for KM in "64 129" "32 513" "128 513" "256 513" "256 129"; do
  set -- $KM
  .venv/bin/python -m training.train --config training/configs/base.yaml --set name=res_K$1_M$2 K=$1 M=$2 threads=6 2>&1 | grep -E "^(data|epoch)" | sed "s/^/[K$1 M$2] /"
done
.venv/bin/python -c "
import sys, pickle, json; sys.path.insert(0,'.')
from training import valsets
from aegram import EquiWidthHistogram as EW
items = pickle.load(open('corpus/valset_v2.pkl','rb'))
r = valsets.evaluate_histograms(items, lambda it: EW.build(it['sample'], it['B'], table_rows=it['N'], shape='directfit'))
print('[baseline] directfit-sample', json.dumps(r))
"
