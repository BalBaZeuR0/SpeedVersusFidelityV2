#!/bin/bash
# Analytic-to-PhysX transfer study, runs T13 (external mock review of 2026-11-29). Reading rules
# written before the runs: paper/acta_astronautica V2/paper/ars_review_round6/reading_rules_t13.md
#
#   Factorial split of C3 on the lagged point mass of step (5), training only:
#     t13_b5_no_tilt_rate_reward_share   tilt-rate check kept, its share of the touchdown term set to 0
#     t13_b5_no_tilt_rate_success_check  tilt-rate check dropped from success, its touchdown share kept
#   Second evaluation set: the 20 final Q1 policies flown in PhysX on 4,096 starts of seed 2000.
# Waits for the T12 queue (transfer_study_revision_round7.sh) to finish, so the GPU runs one job.
#
# Runs on noron, only on DISK02. From the repository root:
#   setsid nohup bash scripts/noron/transfer_study_revision_round8.sh > runs/_jobs/transfer_study_revision_round8.log 2>&1 < /dev/null &
set -u
REPOSITORY=/media/noron/DISK02/Speed_Versus_Fidelity/lunarsimv2
cd "$REPOSITORY" || exit 1
source /media/noron/DISK02/isaac-lab-native/env_isaaclab/bin/activate
export PYTHONPATH=$REPOSITORY/src OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
clean_shm() { for f in /dev/shm/sem.carb-RStringInternals-* /dev/shm/carb-RStringInternals-*; do [ -e "$f" ] || continue; pid=${f##*-}; kill -0 "$pid" 2>/dev/null || rm -f "$f"; done; }

until grep -q "\[revision7\] done" runs/_jobs/transfer_study_revision_round7.log 2>/dev/null; do sleep 60; done

LAGGED_POINT_MASS="plant=analytic_point_mass metrics.end_at_first_contact=true plant.attitude_time_constant_s=1.3"
declare -A TRAINING_OVERRIDES=(
  [b5_no_tilt_rate_reward_share]="$LAGGED_POINT_MASS training.reward.touchdown_tilt_rate_weight=0"
  [b5_no_tilt_rate_success_check]="$LAGGED_POINT_MASS metrics.judge_tilt_rate_at_contact=false"
)
MODELS="b5_no_tilt_rate_reward_share b5_no_tilt_rate_success_check"
TRAIN="python scripts/train_ppo.py scenario=s1_terminal_truth num_envs=4096 agent.ppo.save_interval=25"
EVAL="python scripts/evaluate_agent.py scenario=s1_terminal_truth agent=ppo_mlp num_envs=4096 episodes_per_env=1 logged_envs=256"
success_of() { grep '\[lunarsim\] episodes' "$1" | sed 's/.*success rate: \([0-9.]*\).*/\1/'; }

echo "[revision8] commit $(git rev-parse --short HEAD), start $(date -Is)"
for model in $MODELS; do
  for seed in 0 1 2 3 4; do
    name=t13_${model}_seed$seed
    if [ ! -f "runs/$name/policy.pt" ]; then
      $TRAIN seed=$seed ${TRAINING_OVERRIDES[$model]} run_name="$name" > "runs/_jobs/train_$name.log" 2>&1
      grep "\[lunarsim\] trained" "runs/_jobs/train_$name.log" || { echo "[revision8] WARNING: $name did not finish"; continue; }
    fi
    run=t13_eval_${model}_policy_in_physx_seed$seed
    if [ ! -f "runs/$run/episodes.parquet" ]; then
      clean_shm
      $EVAL seed=1000 agent.policy_path="runs/$name/policy.pt" run_name="$run" > "runs/_jobs/$run.log" 2>&1
    fi
    echo "[revision8] $name in PhysX: $(success_of runs/_jobs/$run.log)  (training success $(grep -o 'success_rate: [0-9.]*' "runs/_jobs/train_$name.log" | tail -1 | cut -d' ' -f2))"
  done
done
for route in analytic physx; do
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    run=t13_eval_q1_${route}_policy_in_physx_seed${seed}_starts2000
    if [ ! -f "runs/$run/episodes.parquet" ]; then
      clean_shm
      $EVAL seed=2000 agent.policy_path="runs/transfer_ppo_${route}_seed${seed}/policy.pt" run_name="$run" > "runs/_jobs/$run.log" 2>&1
    fi
    echo "[revision8] Q1 $route seed $seed on starts of seed 2000: $(success_of runs/_jobs/$run.log)"
  done
done
echo "[revision8] done $(date -Is)"
