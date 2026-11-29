import json

import pytest

torch = pytest.importorskip("torch")

from cube_rl.davi import DaviConfig, DaviTrainer, compute_targets, greedy_solve  # noqa: E402
from cube_rl.encoding import input_dim, one_hot  # noqa: E402
from cube_rl.engine import CubeEngine  # noqa: E402
from cube_rl.model import CostToGoNet  # noqa: E402
from cube_rl.train import build_parser  # noqa: E402


class ConstantNet(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = float(value)

    def forward(self, x):
        return torch.full((x.shape[0],), self.value)


def tiny(tmp_path, **overrides):
    config = dict(
        n=2, device="cpu", batch_size=64, max_scramble=4,
        hidden1=32, hidden2=16, num_blocks=1, iterations=6,
        update_check_interval=2, update_threshold=1e9,
        log_interval=2, eval_interval=0, eval_per_depth=4,
        checkpoint_interval=0, run_dir=str(tmp_path / "run"),
    )
    config.update(overrides)
    return DaviConfig(**config)


def quiet(*_):
    pass


def states_from(engine, *sequences):
    return torch.cat([engine.apply_sequence(engine.solved(1), s.split()) for s in sequences])


# --- encoding and model ----------------------------------------------------------

def test_one_hot_marks_exactly_one_colour_per_sticker():
    engine = CubeEngine(3, device="cpu")
    states = states_from(engine, "", "R U")
    encoded = one_hot(states)
    assert encoded.shape == (2, input_dim(54))
    per_sticker = encoded.view(2, 54, 6)
    assert torch.all(per_sticker.sum(-1) == 1)
    assert torch.equal(per_sticker.argmax(-1), states.long())


def test_one_hot_preserves_leading_dimensions():
    engine = CubeEngine(2, device="cpu")
    assert one_hot(engine.expand(engine.solved(3))).shape == (3, engine.num_moves, 24 * 6)


def test_network_maps_a_batch_to_scalars():
    net = CostToGoNet(input_dim(24), hidden1=32, hidden2=16, num_blocks=2)
    assert net(torch.randn(5, input_dim(24))).shape == (5,)


# --- Bellman targets -------------------------------------------------------------

def test_targets_on_hand_computable_states():
    """Goal -> 0 and one-move -> 1 whatever the network says; otherwise 1 + J."""
    engine = CubeEngine(2, device="cpu")
    states = states_from(engine, "", "R L'", "R", "R U")
    targets = compute_targets(engine, ConstantNet(7.0), states)
    # "R L'" is a whole-cube rotation of a 2x2, so it counts as solved.
    assert targets.tolist() == [0.0, 0.0, 1.0, 8.0]


def test_negative_network_outputs_are_clamped():
    engine = CubeEngine(2, device="cpu")
    targets = compute_targets(engine, ConstantNet(-5.0), states_from(engine, "R U"))
    assert targets.tolist() == [1.0]


def test_chunked_targets_match_a_single_pass():
    engine = CubeEngine(2, device="cpu")
    torch.manual_seed(0)
    net = CostToGoNet(input_dim(24), hidden1=32, hidden2=16, num_blocks=1)
    states, _ = engine.random_scrambles(50, 8, generator=torch.Generator().manual_seed(1))
    whole = compute_targets(engine, net, states)
    chunked = compute_targets(engine, net, states, chunk=7)
    assert torch.allclose(whole, chunked)


def test_target_computation_leaves_the_net_in_its_previous_mode():
    engine = CubeEngine(2, device="cpu")
    net = CostToGoNet(input_dim(24), hidden1=32, hidden2=16, num_blocks=1).train()
    compute_targets(engine, net, engine.solved(4))
    assert net.training


# --- greedy evaluation -----------------------------------------------------------

def test_greedy_takes_a_goal_successor_whenever_one_exists():
    engine = CubeEngine(2, device="cpu")
    states = states_from(engine, "", "R", "U'", "F2")
    solved, steps = greedy_solve(engine, ConstantNet(3.0), states, max_steps=5)
    assert solved.tolist() == [True] * 4
    assert steps.tolist() == [0, 1, 1, 1]


def test_greedy_reports_failure_when_out_of_steps():
    engine = CubeEngine(2, device="cpu")
    solved, steps = greedy_solve(engine, ConstantNet(3.0), states_from(engine, "R U F"), max_steps=1)
    assert solved.tolist() == [False]
    assert steps.tolist() == [1]


# --- trainer ---------------------------------------------------------------------

def test_short_run_writes_logs_and_a_checkpoint(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path))
    trainer.train(echo=quiet)

    run = tmp_path / "run"
    records = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    losses = [r["loss"] for r in records if "loss" in r]
    assert len(losses) == 3 and all(l == l and l >= 0 for l in losses)
    assert (run / "checkpoint.pt").exists()
    assert json.loads((run / "config.json").read_text())["n"] == 2
    assert trainer.iteration == 6


def test_target_net_syncs_every_check_when_threshold_is_permissive(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path, update_check_interval=1))
    trainer.train(echo=quiet)
    assert trainer.target_updates == 6
    for a, b in zip(trainer.net.state_dict().values(), trainer.target_net.state_dict().values()):
        assert torch.equal(a, b)


def test_target_net_stays_frozen_when_loss_never_clears_threshold(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path, update_threshold=-1.0))
    initial = {k: v.clone() for k, v in trainer.target_net.state_dict().items()}
    trainer.train(echo=quiet)
    assert trainer.target_updates == 0
    for key, value in trainer.target_net.state_dict().items():
        assert torch.equal(value, initial[key])


@pytest.mark.parametrize("rule", [{}, {"update_rel_threshold": 0.5}])
def test_resumed_run_is_identical_to_an_uninterrupted_one(tmp_path, rule):
    """Checkpoint at iteration 3 lands mid target-check window (interval 2)."""
    straight = DaviTrainer(tiny(tmp_path, run_dir=str(tmp_path / "straight"), **rule))
    straight.train(echo=quiet)

    first = DaviTrainer(tiny(tmp_path, run_dir=str(tmp_path / "split"), **rule))
    first.train(iterations=3, echo=quiet)
    resumed = DaviTrainer.from_checkpoint(tmp_path / "split" / "checkpoint.pt")
    assert resumed.iteration == 3
    resumed.train(echo=quiet)

    assert resumed.iteration == straight.iteration == 6
    assert resumed.target_updates == straight.target_updates
    for net in ("net", "target_net"):
        a, b = getattr(straight, net).state_dict(), getattr(resumed, net).state_dict()
        for key in a:
            assert torch.equal(a[key], b[key]), f"{net}.{key} diverged after resume"


@pytest.mark.parametrize("threshold,expected_updates", [(1e9, 6), (0.0, 0)])
def test_relative_threshold_replaces_the_absolute_rule(tmp_path, threshold, expected_updates):
    # update_threshold=-1 would block every update on its own, so any updates
    # that happen here can only have come from the relative rule.
    trainer = DaviTrainer(tiny(tmp_path, update_check_interval=1, update_threshold=-1.0,
                               update_rel_threshold=threshold))
    trainer.train(echo=quiet)
    assert trainer.target_updates == expected_updates


def test_target_checks_log_relative_error(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path, update_rel_threshold=0.5))
    trainer.train(echo=quiet)
    records = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]

    checks = [r["target_check"] for r in records if "target_check" in r]
    assert len(checks) == 3
    for check in checks:
        assert check["mean_target"] > 0
        assert check["relative_error"] == pytest.approx(check["check_loss"] ** 0.5 / check["mean_target"])
        assert check["updated"] == (check["relative_error"] < 0.5)
    assert all("mean_target" in r for r in records if "loss" in r)


def test_checkpoint_from_before_a_config_field_existed_still_loads(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path))
    trainer.train(iterations=2, echo=quiet)
    path = tmp_path / "run" / "checkpoint.pt"

    state = torch.load(path)
    del state["config"]["update_rel_threshold"]
    del state["check_target_sum"]
    torch.save(state, path)

    resumed = DaviTrainer.from_checkpoint(path)
    assert resumed.config.update_rel_threshold is None
    assert resumed.iteration == 2


def test_resume_refuses_overrides_that_change_what_was_learned(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path))
    trainer.train(iterations=2, echo=quiet)
    path = tmp_path / "run" / "checkpoint.pt"

    DaviTrainer.from_checkpoint(path, iterations=10, device="cpu")
    with pytest.raises(ValueError, match="cannot override"):
        DaviTrainer.from_checkpoint(path, hidden1=64)


def test_evaluation_reports_every_depth(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path))
    report = trainer.evaluate()
    assert report["depth"] == [1, 2, 3, 4]
    assert len(report["mean_cost_to_go"]) == len(report["greedy_solved"]) == 4
    assert 0.0 <= report["overall_solved"] <= 1.0


def test_eval_set_is_independent_of_the_training_stream(tmp_path):
    a = DaviTrainer(tiny(tmp_path))
    a.train(iterations=2, echo=quiet)
    b = DaviTrainer(tiny(tmp_path, run_dir=str(tmp_path / "other")))
    assert torch.equal(a.eval_states, b.eval_states)


# --- CLI -------------------------------------------------------------------------

def test_cli_passes_only_explicit_flags():
    args = vars(build_parser().parse_args(["--n", "2", "--tokens", "U", "R", "F", "--lr", "0.01"]))
    assert args == {"resume": None, "n": 2, "tokens": ["U", "R", "F"], "lr": 0.01}
    assert DaviConfig(**{k: v for k, v in args.items() if k != "resume"}).tokens == ("U", "R", "F")


def test_cli_types_options_whose_default_is_none():
    args = vars(build_parser().parse_args(["--update-rel-threshold", "0.08", "--device", "cpu"]))
    assert args["update_rel_threshold"] == 0.08
    assert args["device"] == "cpu"


# --- 4x4 stage 1 (centers) -------------------------------------------------------

def test_stage_config_validation():
    with pytest.raises(ValueError, match="unsupported stage"):
        DaviConfig(n=4, stage="unknown")
    with pytest.raises(ValueError, match="N=4"):
        DaviConfig(n=3, stage="centers")


def test_stage1_centers_targets_use_center_goal_and_view():
    from cube_rl import stages

    engine = CubeEngine(4, device="cpu")
    # Outer turns ("R U") and whole-cube rotations ("Uw Dw'") preserve solved centers.
    states = states_from(engine, "", "R U", "Uw Dw'", "Rw", "Rw Uw")
    targets = compute_targets(
        engine, ConstantNet(7.0), states,
        goal=stages.centers_solved, view=stages.center_view,
    )
    assert targets.tolist() == [0.0, 0.0, 0.0, 1.0, 8.0]


def test_stage1_centers_trains_evaluates_and_resumes(tmp_path):
    cfg = dict(
        n=4, stage="centers", device="cpu", batch_size=32, max_scramble=4,
        hidden1=32, hidden2=16, num_blocks=1, iterations=4,
        update_check_interval=2, update_threshold=1e9,
        log_interval=2, eval_interval=4, eval_per_depth=2,
        checkpoint_interval=0, run_dir=str(tmp_path / "stage1"),
    )
    trainer = DaviTrainer(DaviConfig(**cfg))
    assert trainer.net.stem[0].in_features == input_dim(24)
    trainer.train(iterations=2, echo=quiet)

    resumed = DaviTrainer.from_checkpoint(tmp_path / "stage1" / "checkpoint.pt")
    assert resumed.config.stage == "centers"
    assert resumed.iteration == 2
    resumed.train(echo=quiet)
    assert resumed.iteration == 4


def test_cli_parses_stage_flag():
    args = vars(build_parser().parse_args(["--n", "4", "--stage", "centers"]))
    assert args == {"resume": None, "n": 4, "stage": "centers"}
    cfg = DaviConfig(**{k: v for k, v in args.items() if k != "resume"})
    assert cfg.n == 4 and cfg.stage == "centers"


# --- 4x4 stage 2 (edges) ---------------------------------------------------------

def test_stage2_edges_targets_use_reduced_goal_and_edge_view():
    from cube_rl import stages

    engine = CubeEngine(4, device="cpu")
    # Outer turns ("R U") preserve reduction; "Uw" breaks it (1 move away).
    states = states_from(engine, "", "R U", "Uw", "Rw Uw")
    targets = compute_targets(
        engine, ConstantNet(7.0), states,
        goal=stages.is_reduced, view=stages.edge_view,
    )
    assert targets.tolist() == [0.0, 0.0, 1.0, 8.0]


def test_stage2_edges_trains_evaluates_and_resumes(tmp_path):
    cfg = dict(
        n=4, stage="edges", device="cpu", batch_size=32, max_scramble=4,
        hidden1=32, hidden2=16, num_blocks=1, iterations=4,
        update_check_interval=2, update_threshold=1e9,
        log_interval=2, eval_interval=4, eval_per_depth=2,
        checkpoint_interval=0, run_dir=str(tmp_path / "stage2"),
    )
    trainer = DaviTrainer(DaviConfig(**cfg))
    assert trainer.net.stem[0].in_features == input_dim(72)
    trainer.train(iterations=2, echo=quiet)

    resumed = DaviTrainer.from_checkpoint(tmp_path / "stage2" / "checkpoint.pt")
    assert resumed.config.stage == "edges"
    assert resumed.iteration == 2
    resumed.train(echo=quiet)
    assert resumed.iteration == 4


def test_stage2_edges_samples_mix_of_solved_and_unsolved_centers():
    from cube_rl import stages

    trainer = DaviTrainer(DaviConfig(n=4, stage="edges", device="cpu", batch_size=64, max_scramble=6))
    batch = trainer._sample_training_states()
    assert batch.shape == (64, 96)
    # The second half comes from _stage2_scrambles, which always preserves centers.
    assert stages.centers_solved(batch[32:]).all()


def test_stage2_max_scramble_deepens_only_the_centers_solved_half():
    import numpy as np
    from cube_rl import stages

    def paired_fraction(stage2_max_scramble):
        trainer = DaviTrainer(DaviConfig(n=4, stage="edges", device="cpu", batch_size=400, max_scramble=4,
                                         stage2_max_scramble=stage2_max_scramble, eval_per_depth=1))
        half = trainer._sample_training_states()[200:].numpy()
        assert stages.centers_solved(half).all()
        return (half[:, stages.wing_indices()] == half[:, stages.wing_partners()]).mean()

    assert paired_fraction(None) > 0.7     # falls back to max_scramble=4
    assert paired_fraction(100) < 0.4


def _edges_trainer(tmp_path=None, **overrides):
    cfg = dict(n=4, stage="edges", device="cpu", batch_size=40, max_scramble=4,
               hidden1=32, hidden2=16, num_blocks=1, iterations=4,
               update_check_interval=2, update_threshold=1e9,
               log_interval=2, eval_interval=0, eval_per_depth=2, checkpoint_interval=0,
               search_eval_count=2, search_eval_max_nodes=500,
               run_dir=str(tmp_path / "edges") if tmp_path else "unused-run-dir")
    cfg.update(overrides)
    return DaviTrainer(DaviConfig(**cfg))


def test_stage2_fraction_sets_the_share_of_centers_solved_states():
    from cube_rl import stages

    trainer = _edges_trainer(batch_size=40, stage2_fraction=0.75, max_scramble=6)
    batch = trainer._sample_training_states()
    assert stages.centers_solved(batch[10:]).all()
    # The first quarter is all-move scrambles of 1-6 moves; nearly all break centers.
    assert stages.centers_solved(batch[:10]).float().mean() < 0.5


def test_default_stage2_fraction_keeps_the_old_split_for_odd_batches():
    from cube_rl import stages

    trainer = _edges_trainer(batch_size=33, max_scramble=6, stage2_max_scramble=1)
    batch = trainer._sample_training_states()
    assert stages.centers_solved(batch[16:]).all()   # old code: s1 = 33 // 2 = 16


def test_edges_evaluation_reports_post_centers_cubes_by_length():
    from cube_rl.davi import STAGE2_EVAL_LENGTHS

    trainer = _edges_trainer()
    post = trainer.evaluate()["post_centers"]
    assert post["length"] == list(STAGE2_EVAL_LENGTHS)
    for key in ("mean_cost_to_go", "p10", "p90", "greedy_solved"):
        assert len(post[key]) == len(STAGE2_EVAL_LENGTHS)


def test_post_centers_eval_cubes_have_solved_centers_and_mostly_unpaired_wings():
    from cube_rl import stages

    trainer = _edges_trainer(eval_per_depth=20)
    longest = trainer.stage2_eval_states[trainer.stage2_eval_lengths == 1000]
    assert stages.centers_solved(longest).all()
    paired = (longest[:, stages.wing_indices()] == longest[:, stages.wing_partners()]).float().mean()
    assert paired < 0.3
    assert stages.centers_solved(trainer.search_eval_states).all()


def test_post_centers_eval_set_is_independent_of_the_training_stream():
    a, b = _edges_trainer(), _edges_trainer()
    a._sample_training_states()
    assert torch.equal(a.stage2_eval_states, _edges_trainer().stage2_eval_states)
    assert torch.equal(b.search_eval_states, _edges_trainer().search_eval_states)


def test_search_evaluation_counts_cubes(tmp_path):
    report = _edges_trainer(tmp_path).search_evaluate()
    assert report["cubes"] == 2
    assert 0 <= report["solved"] <= 2


def test_search_eval_is_logged_during_training(tmp_path):
    trainer = _edges_trainer(tmp_path, search_eval_interval=2)
    trainer.train(echo=quiet)
    lines = [json.loads(l) for l in (tmp_path / "edges" / "log.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in lines if "search_eval" in r] == [2, 4]


def test_stop_request_checkpoints_and_resume_matches_an_uninterrupted_run(tmp_path):
    full = _edges_trainer(tmp_path / "full")
    full.train(echo=quiet)

    stopped = _edges_trainer(tmp_path / "stopped")
    original_step = stopped.step

    def step_then_stop():
        out = original_step()
        if stopped.iteration == 3:
            stopped.stop_requested = True
        return out

    stopped.step = step_then_stop
    stopped.train(echo=quiet)
    assert stopped.iteration == 3

    resumed = DaviTrainer.from_checkpoint(tmp_path / "stopped" / "edges" / "checkpoint.pt")
    assert resumed.iteration == 3
    resumed.train(echo=quiet)
    for p, q in zip(full.net.parameters(), resumed.net.parameters()):
        assert torch.allclose(p, q)


def test_search_eval_settings_may_change_on_resume(tmp_path):
    trainer = _edges_trainer(tmp_path)
    trainer.train(iterations=2, echo=quiet)
    resumed = DaviTrainer.from_checkpoint(tmp_path / "edges" / "checkpoint.pt",
                                          search_eval_interval=1000, search_eval_count=3)
    assert resumed.config.search_eval_interval == 1000


def test_edges_target_sets_the_goal_and_is_validated(tmp_path):
    from cube_rl import stages

    trainer = _edges_trainer(edges_target=4)
    four_paired = stages.stage2_starts(50, 30, __import__("numpy").random.default_rng(0))
    states = torch.as_tensor(four_paired)
    assert torch.equal(trainer.goal(states), torch.as_tensor(stages.edges_at_least(4)(four_paired)))
    assert _edges_trainer().goal is stages.is_reduced
    with pytest.raises(ValueError):
        DaviConfig(n=4, stage="centers", edges_target=4)
    with pytest.raises(ValueError):
        DaviConfig(n=4, stage="edges", edges_target=13)


def test_edges_target_is_kept_on_resume_and_parsed_by_the_cli(tmp_path):
    trainer = _edges_trainer(tmp_path, edges_target=8)
    trainer.train(iterations=2, echo=quiet)
    resumed = DaviTrainer.from_checkpoint(tmp_path / "edges" / "checkpoint.pt")
    assert resumed.config.edges_target == 8
    assert vars(build_parser().parse_args(["--edges-target", "8"]))["edges_target"] == 8


def test_search_eval_runs_for_an_unstaged_cube(tmp_path):
    trainer = DaviTrainer(tiny(tmp_path, search_eval_interval=3, search_eval_count=2,
                               search_eval_max_nodes=200))
    assert trainer.search_eval_states.shape == (2, 24)
    trainer.train(echo=quiet)
    lines = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    reports = [r["search_eval"] for r in lines if "search_eval" in r]
    assert [r["iteration"] for r in lines if "search_eval" in r] == [3, 6]
    assert all(r["cubes"] == 2 for r in reports)
