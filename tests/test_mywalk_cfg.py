from mjlab_microduck.tasks.microduck_mywalk_env_cfg import (
    ACTION_RATE_STAGES,
    make_microduck_mywalk_env_cfg,
)

POSITIVE = {"track_lin_vel", "track_ang_vel", "upright", "posture", "air_time", "head_pose_tracking"}


def test_reward_signs():
    # mjlab cost functions return >= 0: every non-task term must carry a weight <= 0.
    cfg = make_microduck_mywalk_env_cfg()
    for name, term in cfg.rewards.items():
        if name in POSITIVE:
            assert term.weight > 0, name
        else:
            assert term.weight <= 0, name


def test_curricula_only_reference_existing_rewards():
    cfg = make_microduck_mywalk_env_cfg()
    for name, term in cfg.curriculum.items():
        reward = term.params.get("reward_name")
        if reward is not None:
            assert reward in cfg.rewards, (name, reward)
    assert all(w <= 0 for _, w in ACTION_RATE_STAGES)


def test_obs_contract_kept():
    # 61D actor layout: the three command blocks must all still be there, in order.
    cfg = make_microduck_mywalk_env_cfg()
    terms = list(cfg.observations["actor"].terms)
    i = terms.index("command")
    assert terms[i + 1 : i + 3] == ["head_command", "body_command"]
    assert "expand_bam_friction_fields" in cfg.events
    assert "nan_state" in cfg.terminations


def test_zero_command_is_trained():
    cfg = make_microduck_mywalk_env_cfg()
    assert cfg.commands["twist"].rel_standing_envs > 0
