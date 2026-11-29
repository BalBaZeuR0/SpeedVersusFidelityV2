#!/bin/bash
# Analytic-to-PhysX transfer study, runs T12 asked for before submission (user decision
# 2026-11-29, "Proceed"). Reading rules written before the runs:
# paper/acta_astronautica V2/paper/ars_review_round6/reading_rules_t12.md
#
#   Actuator split of step (2):
#     t12_b2e_ideal_engine   step (1) + actuators.ideal_engine_response=true (engine ideal, jets standard)
#     t12_b2j_ideal_jets     step (1) + actuators.ideal_jet_response=true    (jets ideal, engine standard)
#   Latched engine cut-off at probe contact (Apollo contact-light stop), in training and evaluation:
#     t12_full_latched       full model + actuators.engine_cutoff_latched_at_probe_contact=true
#     t12_b1_latched         step (1)   + the same latch
# Same training (600 iterations, 4,096 envs) and PhysX evaluation (4,096 held-out starts of seed 1000,
# standard success rule) as T8-T11, seeds 0-4.
#
# Runs on noron, only on DISK02. From the repository root:
#   setsid nohup bash scripts/noron/transfer_study_revision_round7.sh > runs/_jobs/transfer_study_revision_round7.log 2>&1 < /dev/null &
set -u
REPOSITORY=/media/noron/DISK02/Speed_Versus_Fidelity/lunarsimv2
cd "$REPOSITORY" || exit 1
source /media/noron/DISK02/isaac-lab-native/env_isaaclab/bin/activate
export PYTHONPATH=$REPOSITORY/src OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
clean_shm() { for f in /dev/shm/sem.carb-RStringInternals-* /dev/shm/carb-RStringInternals-*; do [ -e "$f" ] || continue; pid=${f##*-}; kill -0 "$pid" 2>/dev/null || rm -f "$f"; done; }

RIGID_BODY_ENDING_AT_CONTACT="plant=analytic_rigid_body metrics.end_at_first_contact=true"
LATCH="actuators.engine_cutoff_latched_at_probe_contact=true"
declare -A TRAINING_OVERRIDES=(
  [b2e_ideal_engine]="$RIGID_BODY_ENDING_AT_CONTACT actuators.ideal_engine_response=true"
  [b2j_ideal_jets]="$RIGID_BODY_ENDING_AT_CONTACT actuators.ideal_jet_response=true"
  [full_latched]="plant=analytic_rigid_body $LATCH"
  [b1_latched]="$RIGID_BODY_ENDING_AT_CONTACT $LATCH"
)
declare -A EVALUATION_OVERRIDES=(
  [b2e_ideal_engine]=""
  [b2j_ideal_jets]=""
  [full_latched]="$LATCH"
  [b1_latched]="$LATCH"
)
MODELS="b2e_ideal_engine b2j_ideal_jets full_latched b1_latched"
TRAIN="python scripts/train_ppo.py scenario=s1_terminal_truth num_envs=4096 agent.ppo.save_interval=25"
EVAL="python scripts/evaluate_agent.py scenario=s1_terminal_truth agent=ppo_mlp num_envs=4096 seed=1000 episodes_per_env=1 logged_envs=256"
success_of() { grep '\[lunarsim\] episodes' "$1" | sed 's/.*success rate: \([0-9.]*\).*/\1/'; }

echo "[revision7] commit $(git rev-parse --short HEAD), start $(date -Is)"
for model in $MODELS; do
  for seed in 0 1 2 3 4; do
    name=t12_${model}_seed$seed
    if [ ! -f "runs/$name/policy.pt" ]; then
      $TRAIN seed=$seed ${TRAINING_OVERRIDES[$model]} run_name="$name" > "runs/_jobs/train_$name.log" 2>&1
      grep "\[lunarsim\] trained" "runs/_jobs/train_$name.log" || { echo "[revision7] WARNING: $name did not finish (runs/_jobs/train_$name.log)"; continue; }
    fi
    run=t12_eval_${model}_policy_in_physx_seed$seed
    if [ ! -f "runs/$run/episodes.parquet" ]; then
      clean_shm
      $EVAL agent.policy_path="runs/$name/policy.pt" ${EVALUATION_OVERRIDES[$model]} run_name="$run" > "runs/_jobs/$run.log" 2>&1
    fi
    echo "[revision7] $name in PhysX: $(success_of runs/_jobs/$run.log)  (training success $(grep -o 'success_rate: [0-9.]*' "runs/_jobs/train_$name.log" | tail -1 | cut -d' ' -f2))"
  done
done
echo "[revision7] done $(date -Is)"
