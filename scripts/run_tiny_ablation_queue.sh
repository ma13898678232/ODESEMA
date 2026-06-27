#!/usr/bin/env bash
set -euo pipefail

GPU_IDS="${GPU_IDS:-0 1}"
LOG_DIR="${LOG_DIR:-logs/run_queue}"
mkdir -p "${LOG_DIR}"

CONFIGS=(
  "exps/ablations/full_odesema_tin.json"
  "exps/ablations/wo_ode_tin.json"
  "exps/ablations/wo_learned_controller_tin.json"
  "exps/ablations/wo_enhanced_rd_tin.json"
  "exps/ablations/wo_expansion_tin.json"
  "exps/ablations/sema_style_threshold_tin.json"

  "exps/ablations/rd_vanilla_tin.json"
  "exps/ablations/rd_multiscale_conv_tin.json"
  "exps/ablations/rd_self_attention_tin.json"
  "exps/ablations/rd_adversarial_tin.json"
  "exps/ablations/rd_full_enhanced_tin.json"

  "exps/ablations/ode_no_ode_tin.json"
  "exps/ablations/ode_euler_tin.json"
  "exps/ablations/ode_rk4_tin.json"
  "exps/ablations/ode_adaptive_solver_tin.json"
  "exps/ablations/ode_latent_state_tin.json"
  "exps/ablations/ode_full_weight_tin.json"

  "exps/ablations/layers_1_3_tin.json"
  "exps/ablations/layers_4_6_tin.json"
  "exps/ablations/layers_7_9_tin.json"
  "exps/ablations/layers_10_12_tin.json"
  "exps/ablations/layers_11_12_tin.json"
  "exps/ablations/layers_12_tin.json"
  "exps/ablations/layers_1_12_tin.json"
)

run_on_gpu() {
  local gpu_id="$1"
  shift
  for config in "$@"; do
    local name
    name="$(basename "${config}" .json)"
    echo "[$(date '+%F %T')] GPU ${gpu_id}: start ${config}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" deepspeed --num_gpus=1 main.py --deepspeed --config "${config}" \
      > "${LOG_DIR}/${name}.gpu${gpu_id}.out" 2>&1
    echo "[$(date '+%F %T')] GPU ${gpu_id}: done ${config}"
  done
}

configs_gpu0=()
configs_gpu1=()
idx=0
for config in "${CONFIGS[@]}"; do
  if (( idx % 2 == 0 )); then
    configs_gpu0+=("${config}")
  else
    configs_gpu1+=("${config}")
  fi
  idx=$((idx + 1))
done

set -- ${GPU_IDS}
gpu0="${1:-0}"
gpu1="${2:-1}"

run_on_gpu "${gpu0}" "${configs_gpu0[@]}" &
pid0=$!
run_on_gpu "${gpu1}" "${configs_gpu1[@]}" &
pid1=$!

wait "${pid0}"
wait "${pid1}"

echo "All TinyImageNet ablation jobs finished."
