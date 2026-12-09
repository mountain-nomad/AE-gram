#!/bin/bash
# Quantile-residual encoders selected behind the router (validation only), anchored loss (corpus v4).
cd /home/nbaktygali/AE-gram
mkdir -p results/logs
R='select_routing={tau_j: 0.5, m_min: 2}'
run() {
  name=$1; shift
  if [ -f runs/$name/result.json ]; then echo "skip $name"; return; fi
  echo "=== $name $(date +%T)"
  .venv/bin/python -m training.train --config training/configs/base.yaml --set name=$name "$@" \
    > results/logs/$name.log 2>&1
  grep -E "^epoch 0|\*$|Error" results/logs/$name.log | tail -2
}
run qresR_K32_a1_r0      model=qres K=32 atoms=true anchor_mu=1.0 rho=0.0  "$R"
run qresR_K32_a1_r0.03   model=qres K=32 atoms=true anchor_mu=1.0 rho=0.03 "$R"
run qresR_K128_a1_r0.03  model=qres K=128 atoms=true anchor_mu=1.0 rho=0.03 "$R"
run qresR_K32_a0_r0.03   model=qres K=32 atoms=false anchor_mu=1.0 rho=0.03 "$R"
run qresR_K32_a1_r0.03_drop model=qres K=32 atoms=true anchor_mu=1.0 rho=0.03 "$R" 'train_drop_routed={tau_j: 0.5, m_min: 2}'
run freeAR_K32           model=free K=32 anchor_mu=1.0 "$R"
echo "=== done $(date +%T)"
