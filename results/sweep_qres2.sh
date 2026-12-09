#!/bin/bash
# Quantile-residual sweep with the data-anchored loss (corpus v4). Selection on validation only.
cd /home/nbaktygali/AE-gram
mkdir -p results/logs
run() {
  name=$1; shift
  if [ -f runs/$name/result.json ]; then echo "skip $name"; return; fi
  echo "=== $name $(date +%T)"
  .venv/bin/python -m training.train --config training/configs/base.yaml --set name=$name "$@" \
    > results/logs/$name.log 2>&1
  grep -E "^epoch 0|\*$" results/logs/$name.log | tail -2
}
run qresA_K32_a1_r0       model=qres K=32 M=129 atoms=true  anchor_mu=1.0 rho=0.0
run qresA_K32_a1_r0.03    model=qres K=32 M=129 atoms=true  anchor_mu=1.0 rho=0.03
run qresA_K32_a1_r0.1     model=qres K=32 M=129 atoms=true  anchor_mu=1.0 rho=0.1
run qresA_K32_a1_r0.03_g100 model=qres K=32 M=129 atoms=true anchor_mu=1.0 rho=0.03 gamma=100
run qresA_K32_a1_r0.3     model=qres K=32 M=129 atoms=true  anchor_mu=1.0 rho=0.3
run qresA_K32_a0_r0.03    model=qres K=32 M=129 atoms=false anchor_mu=1.0 rho=0.03
run freeA_K32             model=free K=32 M=129 anchor_mu=1.0
echo "=== done $(date +%T)"
