#!/bin/bash
cd /home/nbaktygali/AE-gram
until grep -q "=== done" results/sweep_qres3_log.txt; do sleep 20; done
R='select_routing={tau_j: 0.5, m_min: 2}'
run() {
  name=$1; shift
  if [ -f runs/$name/result.json ]; then echo "skip $name"; return; fi
  echo "=== $name $(date +%T)"
  .venv/bin/python -m training.train --config training/configs/base.yaml --set name=$name "$@" \
    > results/logs/$name.log 2>&1
  grep -E "^epoch 0|\*$|Error" results/logs/$name.log | tail -1
}
run qresR_K32_a1_r0.1      model=qres K=32 atoms=true anchor_mu=1.0 rho=0.1  "$R"
run qresR_K32_a1_r0.03_s1  model=qres K=32 atoms=true anchor_mu=1.0 rho=0.03 seed=1 "$R"
run qresR_K32_a1_r0.03_s2  model=qres K=32 atoms=true anchor_mu=1.0 rho=0.03 seed=2 "$R"
echo "=== done $(date +%T)"
