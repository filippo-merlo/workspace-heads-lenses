#!/usr/bin/env bash
# Stage 2 worker: pull fit shards from a shared queue and run them on one GPU.
#
# Usage: scripts/stage2_worker.sh GPU_INDEX N_SHARDS [--clusters-first]
#
# Tasks, in order: J shards 0..N-1, R shards 0..N-1, then a second run of the last J
# shard and of the last R shard (the repeat check). A task is claimed with an atomic
# mkdir under artifacts/stage2/claims, so each runs once whatever the number of workers.
# R tasks wait for the routers. A finished shard is never run again.
set -euo pipefail
cd "$(dirname "$0")/.."

gpu=$1
n_shards=$2
clusters_first=${3:-}

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu
export HF_HOME=/home/users/fmerlo/data/huggingface HF_HUB_CACHE=/data/huggingface_cache HF_HUB_OFFLINE=1
out=artifacts/stage2
logs=results/stage2/logs
mkdir -p "$out/shards" "$out/claims" "$logs"
python=.venv/bin/python

if [[ $clusters_first == --clusters-first ]]; then
  echo "$(date -Is) gpu $gpu: clusters"
  $python scripts/stage2_clusters.py --device cuda:0 --out "$out" > "$logs/clusters.log" 2>&1
fi

last=$((n_shards - 1))
tasks=()
for i in $(seq 0 $last); do tasks+=("j $i j_$i"); done
for i in $(seq 0 $last); do tasks+=("r $i r_$i"); done
tasks+=("j $last j_${last}_repeat" "r $last r_${last}_repeat")

for task in "${tasks[@]}"; do
  read -r run shard name <<< "$task"
  [[ -f $out/shards/$name.safetensors ]] && continue
  mkdir "$out/claims/$name" 2>/dev/null || continue
  extra=()
  if [[ $run == r ]]; then
    until [[ -f $out/routers.safetensors ]]; do sleep 30; done
    extra=(--routers "$out/routers.safetensors")
  fi
  echo "$(date -Is) gpu $gpu: start $name"
  if $python scripts/stage2_fit.py --run "$run" --shard "$shard" --n-shards "$n_shards" --device cuda:0 \
      --out "$out/shards/$name.safetensors" "${extra[@]}" > "$logs/$name.log" 2>&1; then
    echo "$(date -Is) gpu $gpu: done $name"
  else
    echo "$(date -Is) gpu $gpu: FAILED $name (see $logs/$name.log)"
    exit 1
  fi
done
echo "$(date -Is) gpu $gpu: queue empty"
