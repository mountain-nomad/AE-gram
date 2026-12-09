#!/bin/bash
# Quantile-residual encoder sweep (validation-selected; test set untouched).
cd /home/nbaktygali/AE-gram
run() {
  name=$1; shift
  if [ -f runs/$name/result.json ]; then echo "skip $name"; return; fi
  echo "=== $name $(date +%T)"
  .venv/bin/python -m training.train --config training/configs/base.yaml --set name=$name model=qres "$@" 2>&1 \
    | grep -v -i warning | grep -E "^epoch|^data|Error|Traceback" | tail -n 100
}
run qres_K32_M129_a1_r0      K=32 M=129 atoms=true  rho=0.0
run qres_K32_M129_a1_r0.03   K=32 M=129 atoms=true  rho=0.03
run qres_K32_M129_a1_r0.1    K=32 M=129 atoms=true  rho=0.1
run qres_K32_M129_a0_r0.03   K=32 M=129 atoms=false rho=0.03
run qres_K128_M513_a1_r0.03  K=128 M=513 atoms=true rho=0.03
run qres_K32_M513_a1_r0.03   K=32 M=513 atoms=true  rho=0.03
echo "=== done $(date +%T)"
