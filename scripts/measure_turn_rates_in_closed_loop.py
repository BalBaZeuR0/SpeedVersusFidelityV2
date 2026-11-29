# SPDX-License-Identifier: BSD-3-Clause
"""Measure the turn rates that trained policies produce in the analytic plants (transfer study).

Asked for by the fourth simulated review of the paper (2026-11-28): the lagged point mass of
ablation step (5) reports the turn of its first-order lag as the body rate. That rate has no cap,
so for large commanded turns it can exceed the rate that the rigid body reaches under the attitude
controller (rate limit 5 deg/s). This script flies trained policies, deterministically (mean
action), for one episode per environment, in an analytic plant, and records the body rate of
every control step (50 Hz) until the first contact, together with the tilt rate judged at the
first contact. It steps the environment as ``LanderVectorEnvironment.step`` does (one decision
held for ``policy_period_steps`` control steps) so that no control step is skipped.

Typical use: the step (5) policies in their own training model (the lagged point mass) and in the
analytic rigid body (the full model, standard actuators), so the two rate distributions come from
the same policies and the same start states:

    python scripts/measure_turn_rates_in_closed_loop.py --label lag_in_training_model \\
        --policies runs/t8_b5_point_mass_lag_seed{0,1,2,3,4}/policy.pt \\
        --overrides plant=analytic_point_mass metrics.end_at_first_contact=true plant.attitude_time_constant_s=1.3 \\
        --output runs/_analysis/turn_rates_lag_in_training_model.json
    python scripts/measure_turn_rates_in_closed_loop.py --label lag_policies_in_rigid_body \\
        --policies runs/t8_b5_point_mass_lag_seed{0,1,2,3,4}/policy.pt \\
        --overrides plant=analytic_rigid_body metrics.end_at_first_contact=true \\
        --output runs/_analysis/turn_rates_lag_policies_in_rigid_body.json

The start states are drawn with ``seed`` (default 1000, the seed of the held-out evaluations).
Runs on the GPU when there is one; no Isaac Sim is started.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from lunarsim.agents.rsl_rl.lander_vector_environment import LanderVectorEnvironment
from lunarsim.core.message_types import MessageKey
from lunarsim.env.analytic_lander_environment import AnalyticLanderEnvironment
from lunarsim.env.scenario_loader import load_scenario

PERCENTILES = (50.0, 90.0, 95.0, 99.0, 100.0)


class TruthReader:
    """Reader that may look at TruthState and the episode events on the bus (measurement only)."""

    requires = frozenset({MessageKey.TRUTH_STATE, MessageKey.EPISODE_EVENTS})
    provides = frozenset()
    reads_truth = True


def percentile_summary(values: torch.Tensor) -> dict[str, float]:
    """Return the given percentiles and the mean of a 1-D tensor of rates in deg/s."""
    if values.numel() == 0:
        return {"count": 0}
    summary = {f"p{int(level)}": float(torch.quantile(values, level / 100.0)) for level in PERCENTILES[:-1]}
    summary["maximum"] = float(values.max())
    summary["mean"] = float(values.mean())
    summary["count"] = int(values.numel())
    summary["share_above_5_deg_per_s"] = float((values > 5.0).float().mean())
    return summary


def fly_one_policy(policy_path: Path, overrides: list[str], number_of_environments: int, seed: int, device: str) -> dict:
    """Fly one exported policy for one episode per environment and return its rate samples, deg/s.

    Returns the in-flight body rate of every control step before the first contact (all
    environments pooled), the largest in-flight rate of each episode and the tilt rate judged at
    the first contact.
    """
    scenario = load_scenario(
        "s1_terminal_truth",
        [*overrides, "agent=ppo_mlp", "training=landing_ppo", f"num_envs={number_of_environments}", f"seed={seed}"],
    )
    environment = AnalyticLanderEnvironment(scenario, device=device)
    agent_parameters = environment.scenario.slots["agent"].parameters
    vector_environment = LanderVectorEnvironment(environment, agent_parameters)
    policy = torch.jit.load(str(policy_path), map_location=device)
    policy.eval()
    reader = TruthReader()

    count = number_of_environments
    in_first_episode = torch.ones(count, dtype=torch.bool, device=device)
    episode_peak = torch.zeros(count, device=device)
    contact_rate = torch.full((count,), float("nan"), device=device)
    in_flight_samples = []
    observations = vector_environment.get_observations()
    degrees = 180.0 / math.pi
    maximum_decisions = vector_environment.max_episode_length + 1
    control_step_duration = vector_environment.control_step_duration
    with torch.no_grad():
        for _ in range(maximum_decisions):
            actions = policy(observations["policy"])
            ended_in_period = torch.zeros(count, dtype=torch.bool, device=device)
            # The decision is held for policy_period_steps control steps, as in
            # LanderVectorEnvironment.step; every control step is sampled here.
            for _ in range(vector_environment.policy_period_steps):
                environment_actions = vector_environment.adapter.environment_actions(
                    actions, vector_environment._raw_policy_observation, control_step_duration
                )
                if getattr(environment, "accepts_commanded_thrust_direction", False):
                    environment.set_commanded_thrust_direction(vector_environment.adapter.last_thrust_direction)
                raw_observations, _, terminated, truncated, _ = environment.step(environment_actions)
                vector_environment._raw_policy_observation = raw_observations["policy"]
                ended = terminated | truncated
                truth = environment.bus.read(MessageKey.TRUTH_STATE, reader)
                events = environment.bus.read(MessageKey.EPISODE_EVENTS, reader)
                rate = truth.angular_velocity.norm(dim=1) * degrees
                first_contact = events.first_contact if events.first_contact is not None else torch.zeros_like(ended)
                active = in_first_episode & ~ended_in_period
                flying = active & ~first_contact & ~ended
                in_flight_samples.append(rate[flying])
                episode_peak = torch.where(flying, torch.maximum(episode_peak, rate), episode_peak)
                if events.touchdown_values is not None:
                    judged = active & first_contact
                    contact_rate = torch.where(judged, events.touchdown_values["tilt_rate"] * degrees, contact_rate)
                ended_in_period |= ended
            vector_environment.last_actions = actions.detach().clone()
            observations = vector_environment._to_tensor_dictionary(raw_observations, restarted=ended_in_period)
            in_first_episode &= ~ended_in_period
            if not bool(in_first_episode.any()):
                break
    environment.close()
    return {
        "in_flight": torch.cat(in_flight_samples).cpu(),
        "episode_peak": episode_peak.cpu(),
        "at_first_contact": contact_rate[~torch.isnan(contact_rate)].cpu(),
    }


def main() -> None:
    """Fly every given policy, pool the rate samples and write their percentiles as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="name of this measurement in the output")
    parser.add_argument("--policies", nargs="+", required=True, help="exported policy files (policy.pt)")
    parser.add_argument("--overrides", nargs="*", default=[], help="scenario overrides of the analytic plant")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", required=True, help="JSON file for the summary")
    arguments = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pooled = {"in_flight": [], "episode_peak": [], "at_first_contact": []}
    per_policy = {}
    for policy in arguments.policies:
        samples = fly_one_policy(Path(policy), arguments.overrides, arguments.num_envs, arguments.seed, device)
        per_policy[policy] = {name: percentile_summary(values) for name, values in samples.items()}
        for name, values in samples.items():
            pooled[name].append(values)
        print(f"[turn rates] {arguments.label} {policy}: in-flight p99 {per_policy[policy]['in_flight'].get('p99', math.nan):.2f} deg/s")

    summary = {
        "label": arguments.label,
        "overrides": arguments.overrides,
        "seed": arguments.seed,
        "number_of_environments": arguments.num_envs,
        "pooled": {name: percentile_summary(torch.cat(values)) for name, values in pooled.items()},
        "per_policy": per_policy,
    }
    Path(arguments.output).parent.mkdir(parents=True, exist_ok=True)
    with open(arguments.output, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary["pooled"], indent=2))


if __name__ == "__main__":
    main()
