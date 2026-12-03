"""Print a task's reward / command / curriculum / observation config as tables.

    uv run scripts/show_cfg.py                       # Mjlab-MyWalk-Flat-MicroDuck
    uv run scripts/show_cfg.py Mjlab-Velocity-Flat-MicroDuck
"""

import sys

from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)


def _short(v, n=70):
    s = repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "Mjlab-MyWalk-Flat-MicroDuck"
    cfg = load_env_cfg(task)

    print(f"\n=== {task} ===")
    print(f"episode {cfg.episode_length_s}s, decimation {cfg.decimation}, "
          f"sim dt {cfg.sim.mujoco.timestep}s -> policy {1 / (cfg.decimation * cfg.sim.mujoco.timestep):.0f} Hz")

    print("\n--- Rewards (weight, function, key params) ---")
    for name, t in cfg.rewards.items():
        sign = "+" if t.weight > 0 else ("-" if t.weight < 0 else "0")
        params = {k: v for k, v in t.params.items() if k not in ("asset_cfg", "command_name", "sensor_name")}
        print(f" {sign} {name:22s} {t.weight:+7.3f}  {t.func.__name__:32s} {_short(params)}")

    print("\n--- Commands ---")
    tw = cfg.commands["twist"]
    print(f" twist  vx {tw.ranges.lin_vel_x}  vy {tw.ranges.lin_vel_y}  wz {tw.ranges.ang_vel_z}")
    print(f"        standing {tw.rel_standing_envs:.0%}  turn-in-place {getattr(tw, 'rel_turn_in_place_envs', 0):.0%}"
          f"  resample {tw.resampling_time_range}s")
    for name in ("head_pose", "body_pose"):
        if name in cfg.commands:
            print(f" {name:10s} {cfg.commands[name].ranges}")

    print("\n--- Curricula ---")
    for name, t in cfg.curriculum.items():
        stages = t.params.get("weight_stages") or t.params.get("range_stages") or t.params.get("standing_stages")
        if stages:
            pretty = ", ".join(
                f"it{s['step'] // 24}:{s.get('weight', s.get('range', s.get('rel_standing_envs', '...')))}"
                if not isinstance(s.get("ranges"), tuple) else f"it{s['step'] // 24}"
                for s in stages
            )
            print(f" {name:22s} {pretty}")
        else:
            print(f" {name:22s} {t.func.__name__}")

    print("\n--- Actor observations (order = ONNX input order) ---")
    for name, t in cfg.observations["actor"].terms.items():
        noise = f" noise±{t.noise.n_max}" if getattr(t, "noise", None) is not None else ""
        delay = f" delay{t.delay_min_lag}-{t.delay_max_lag}" if getattr(t, "delay_max_lag", 0) else ""
        print(f"  {name:20s}{noise}{delay}")

    print("\n--- Events (DR / resets / pushes) ---")
    for name, t in cfg.events.items():
        print(f"  [{t.mode:8s}] {name}")

    print("\n--- Terminations ---")
    for name, t in cfg.terminations.items():
        print(f"  {name:20s} {_short(t.params, 50)}")


if __name__ == "__main__":
    main()
