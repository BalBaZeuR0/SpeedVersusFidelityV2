#!/bin/bash
# Analytic-to-PhysX transfer study, experiments for the fourth revision of the paper (simulated
# Acta Astronautica review with a new panel, 2026-11-28; decision package, revision plan and the
# reading rules written before these runs in
# paper/acta_astronautica V2/paper/ars_review_round4/revizyon_hedefleri.md).
#
#   Turn rates (roadmap R6): the body rate of every control step until first contact, for
#   the step (5) policies in their own lagged point mass and in the analytic rigid body, and for the
#   full-model policies of Q1 in the analytic rigid body (scripts/measure_turn_rates_in_closed_loop.py).
#   Single-channel controls (roadmap R3, R4): step (5) reports its turn rate to the policy input,
#   the reward's rate penalty, the tilt-rate check at contact (with its share of the touchdown
#   term) and the critic. 5h (round 2) removed the policy input; each control removes one more:
#     t11_b5_no_rate_penalty          b5 + training.reward.rate_weight_per_s=0
#     t11_b5h_critic_without_rate     5h + training.critic_observation=none (critic gets the masked policy input)
#     t11_b5_no_tilt_rate_check       b5 + metrics.judge_tilt_rate_at_contact=false
#                                        + training.reward.touchdown_tilt_rate_weight=0 (training only)
#   Rate-limited lag (roadmap R5, R6): the lag of step (5) with its turn capped at the attitude
#   controller's 5 deg/s, with the rate and with a zero rate (flown with a zero rate input):
#     t11_b5_rate_limited             b5 + plant.attitude_rate_limit_deg_per_s=5
#     t11_b5_rate_limited_zero_rate   as above + plant.body_rate_report=zero
# Same training (600 iterations, 4,096 envs) and PhysX evaluation (4,096 held-out starts of seed
# 1000, standard success rule) as T8-T10, seeds 0-4. Training-only options are never used in an
# evaluation; a policy trained with an input option is flown with the same option.
#
# Runs on noron, only on DISK02. From the repository root:
#   setsid nohup bash scripts/noron/transfer_study_revision_round4.sh > runs/_jobs/transfer_study_revision_round4.log 2>&1 < /dev/null &
set -u
REPOSITORY=/media/noron/DISK02/Speed_Versus_Fidelity/lunarsimv2
cd "$REPOSITORY" || exit 1
source /media/noron/DISK02/isaac-lab-native/env_isaaclab/bin/activate
export PYTHONPATH=$REPOSITORY/src OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
clean_shm() { for f in /dev/shm/sem.carb-RStringInternals-* /dev/shm/carb-RStringInternals-*; do [ -e "$f" ] || continue; pid=${f##*-}; kill -0 "$pid" 2>/dev/null || rm -f "$f"; done; }

LAGGED_POINT_MASS="plant=analytic_point_mass metrics.end_at_first_contact=true plant.attitude_time_constant_s=1.3"
declare -A TRAINING_OVERRIDES=(
  [b5_no_rate_penalty]="$LAGGED_POINT_MASS training.reward.rate_weight_per_s=0"
  [b5h_critic_without_rate]="$LAGGED_POINT_MASS agent.zero_body_rate_in_policy_input=true training.critic_observation=none"
  [b5_no_tilt_rate_check]="$LAGGED_POINT_MASS metrics.judge_tilt_rate_at_contact=false training.reward.touchdown_tilt_rate_weight=0"
  [b5_rate_limited]="$LAGGED_POINT_MASS plant.attitude_rate_limit_deg_per_s=5"
  [b5_rate_limited_zero_rate]="$LAGGED_POINT_MASS plant.attitude_rate_limit_deg_per_s=5 plant.body_rate_report=zero"
)
declare -A EVALUATION_OVERRIDES=(
  [b5_no_rate_penalty]=""
  [b5h_critic_without_rate]="agent.zero_body_rate_in_policy_input=true"
  [b5_no_tilt_rate_check]=""
  [b5_rate_limited]=""
  [b5_rate_limited_zero_rate]="agent.zero_body_rate_in_policy_input=true"
)
CONTROLS="b5_no_rate_penalty b5h_critic_without_rate b5_no_tilt_rate_check b5_rate_limited b5_rate_limited_zero_rate"
TRAIN="python scripts/train_ppo.py scenario=s1_terminal_truth num_envs=4096 agent.ppo.save_interval=25"
EVAL="python scripts/evaluate_agent.py scenario=s1_terminal_truth agent=ppo_mlp num_envs=4096 seed=1000 episodes_per_env=1 logged_envs=256"
success_of() { grep '\[lunarsim\] episodes' "$1" | sed 's/.*success rate: \([0-9.]*\).*/\1/'; }

echo "[revision4] commit $(git rev-parse --short HEAD), start $(date -Is)"

# ---- turn rates (analytic only, minutes) ----
LAG_POLICIES=$(for s in 0 1 2 3 4; do printf 'runs/t8_b5_point_mass_lag_seed%s/policy.pt ' $s; done)
FULL_POLICIES=$(for s in 0 1 2 3 4; do printf 'runs/transfer_ppo_analytic_seed%s/policy.pt ' $s; done)
if [ ! -f runs/_analysis/turn_rates_lag_in_training_model.json ]; then
  python scripts/measure_turn_rates_in_closed_loop.py --label lag_in_training_model --policies $LAG_POLICIES \
    --overrides $LAGGED_POINT_MASS --output runs/_analysis/turn_rates_lag_in_training_model.json > runs/_jobs/t11_turn_rates_lag_in_training_model.log 2>&1
fi
if [ ! -f runs/_analysis/turn_rates_lag_policies_in_rigid_body.json ]; then
  python scripts/measure_turn_rates_in_closed_loop.py --label lag_policies_in_rigid_body --policies $LAG_POLICIES \
    --overrides plant=analytic_rigid_body metrics.end_at_first_contact=true --output runs/_analysis/turn_rates_lag_policies_in_rigid_body.json > runs/_jobs/t11_turn_rates_lag_policies_in_rigid_body.log 2>&1
fi
if [ ! -f runs/_analysis/turn_rates_full_model_policies_in_rigid_body.json ]; then
  python scripts/measure_turn_rates_in_closed_loop.py --label full_model_policies_in_rigid_body --policies $FULL_POLICIES \
    --overrides plant=analytic_rigid_body metrics.end_at_first_contact=true --output runs/_analysis/turn_rates_full_model_policies_in_rigid_body.json > runs/_jobs/t11_turn_rates_full_model_policies_in_rigid_body.log 2>&1
fi
echo "[revision4] turn rates done $(date -Is)"

# ---- single-channel controls and rate-limited lag: trainings, then PhysX evaluation ----
for control in $CONTROLS; do
  for seed in 0 1 2 3 4; do
    name=t11_${control}_seed$seed
    if [ ! -f "runs/$name/policy.pt" ]; then
      $TRAIN seed=$seed ${TRAINING_OVERRIDES[$control]} run_name="$name" > "runs/_jobs/train_$name.log" 2>&1
      grep "\[lunarsim\] trained" "runs/_jobs/train_$name.log" || { echo "[revision4] WARNING: $name did not finish (runs/_jobs/train_$name.log)"; continue; }
    fi
    run=t11_eval_${control}_policy_in_physx_seed$seed
    if [ ! -f "runs/$run/episodes.parquet" ]; then
      clean_shm
      $EVAL agent.policy_path="runs/$name/policy.pt" ${EVALUATION_OVERRIDES[$control]} run_name="$run" > "runs/_jobs/$run.log" 2>&1
    fi
    echo "[revision4] $name in PhysX: $(success_of runs/_jobs/$run.log)  (training success $(grep -o 'success_rate: [0-9.]*' "runs/_jobs/train_$name.log" | tail -1 | cut -d' ' -f2))"
  done
done
echo "[revision4] done $(date -Is)"
