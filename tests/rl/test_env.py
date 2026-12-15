"""RLVE (objdel.rl.env): generated problems with exact answers, the adaptive difficulty rule, the mixed rows TRL reads,
and the wiring through TRLReward, FastGRPO's loader and train_rl. No model, no GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("datasets")
from datasets import Dataset, Image  # noqa: E402
from test_train_rewards import CACHES, EOS, PAD, batch, call_all  # noqa: E402

from objdel.data.targets.build import build_target, min_areas  # noqa: E402
from objdel.rl import env as E  # noqa: E402
from objdel.rl import reward as rl_reward  # noqa: E402
from objdel.verify.reward.cache import ExpertCache  # noqa: E402
from objdel.verify.reward.score import score_completion  # noqa: E402

NAMES = ("nodule",)


def holes(mask: np.ndarray) -> int:
    """Background components that do not touch the frame (4-connected, as the checker's holes)."""
    lab, n = ndimage.label(~mask)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    return sum(1 for i in range(1, n + 1) if i not in edge)


# ---------------------------------------------------------------- levels and problems


def test_levels_get_harder_monotonically():
    ls = [E.level(n) for n in range(E.LEVELS)]
    pairs = list(zip(ls, ls[1:], strict=False))
    assert all(b.offset >= a.offset and b.noise >= a.noise and b.lobes >= a.lobes for a, b in pairs)
    assert all(b.radius <= a.radius and b.contrast <= a.contrast and b.side >= a.side for a, b in pairs)
    assert all(b.distractors >= a.distractors and b.hole_p >= a.hole_p and b.parts_p >= a.parts_p for a, b in pairs)
    assert (ls[0].offset, ls[0].hole_p, ls[0].parts_p, ls[0].jitter) == (0.0, 0.0, 0.0, 0)
    for bad in (-1, E.LEVELS):
        with pytest.raises(ValueError):
            E.level(bad)


@pytest.mark.parametrize("n", range(E.LEVELS))
def test_problems_are_reproducible_and_inside_the_frame(n):
    for seed in range(5):
        a, b = E.make_problem(n, np.random.default_rng(seed)), E.make_problem(n, np.random.default_rng(seed))
        assert np.array_equal(a.image, b.image) and np.array_equal(a.raters, b.raters) and a.level == n
        side = E.level(n).side
        assert a.image.shape == (side, side) and a.image.dtype == np.float32
        assert 0 <= a.image.min() <= a.image.max() <= 1
        assert a.raters.shape == (E.RATERS, side, side) and a.raters.dtype == bool and all(r.any() for r in a.raters)
        true = a.raters[0]
        assert not (true[0].any() or true[-1].any() or true[:, 0].any() or true[:, -1].any())
        if E.level(n).jitter == 0:
            assert all(np.array_equal(r, true) for r in a.raters)


def test_the_object_is_brighter_than_its_surroundings():
    p = E.make_problem(0, np.random.default_rng(1))
    ring = ndimage.binary_dilation(p.raters[0], iterations=3) & ~p.raters[0]
    assert p.image[p.raters[0]].mean() > p.image[ring].mean() + 0.3


def test_holes_and_second_parts_appear_only_at_the_top_levels():
    def shapes(n):
        ms = [E.make_problem(n, np.random.default_rng(s)).raters[0] for s in range(60)]
        return sum(holes(m) > 0 for m in ms), sum(ndimage.label(m)[1] > 1 for m in ms)

    assert shapes(0) == (0, 0) and shapes(5) == (0, 0)
    with_holes, two_parts = shapes(E.LEVELS - 1)
    assert with_holes > 0 and two_parts > 0


def test_rgb_is_the_model_input_size():
    im = E.rgb(E.make_problem(5, np.random.default_rng(0)).image, 512)
    assert im.size == (512, 512) and im.mode == "RGB"


# ---------------------------------------------------------------- the answer is verifiable


@pytest.mark.parametrize("n", [0, 4, 9])
def test_the_true_outline_earns_iou_one_and_a_wrong_one_does_not(n):
    p = E.make_problem(n, np.random.default_rng(3))
    cache = ExpertCache.build(p.raters)
    side = p.raters.shape[1]
    stacks = {"nodule": p.raters}
    right = build_target({"nodule": p.raters[0]}, NAMES, None, min_areas(stacks)).text
    s = score_completion(right, False, NAMES, {"nodule": cache}, side, side)
    assert s["legal"] == 1.0 and s["iou_tc"] == pytest.approx(1.0)
    wrong = build_target({"nodule": np.roll(p.raters[0], side // 3, axis=1)}, NAMES, None, min_areas(stacks)).text
    assert score_completion(wrong, False, NAMES, {"nodule": cache}, side, side)["iou_tc"] < 0.5


# ---------------------------------------------------------------- adaptive difficulty


def test_difficulty_rises_on_solved_top_level_and_the_window_follows():
    d = E.Difficulty(window=2, need=4, pass_rate=0.75, top=3)
    for _ in range(4):
        d.record(0, True)
    assert (d.lo, d.hi) == (0, 1)
    for _ in range(4):
        d.record(0, True)  # below hi: not counted
    assert (d.lo, d.hi, d.seen) == (0, 1, 0)
    for solved in (True, True, True, False):
        d.record(1, solved)  # 3 of 4 = pass_rate
    assert (d.lo, d.hi) == (1, 2)
    for solved in (True, False, False, True):
        d.record(2, solved)  # 2 of 4: stays, counts restart
    assert (d.lo, d.hi, d.seen, d.solved) == (1, 2, 0, 0)
    for _ in range(8):
        d.record(d.hi, True)
    assert (d.lo, d.hi) == (2, 3)  # capped at top
    assert {d.sample(np.random.default_rng(s)) for s in range(50)} == {2, 3}
    assert d.state() == {"lo": 2, "hi": 3, "seen": 0, "solved": 0}


@pytest.mark.parametrize("kw", [{"window": 0}, {"need": 0}, {"pass_rate": 0}, {"pass_rate": 1.5}, {"top": E.LEVELS}])
def test_difficulty_refuses_bad_settings(kw):
    with pytest.raises(ValueError):
        E.Difficulty(**kw)


# ---------------------------------------------------------------- mixed rows


def real_rows(tmp_path, n=6, extra=("kind", "cell")):
    from PIL import Image as PILImage

    rows = []
    for i in range(n):
        path = tmp_path / f"r{i}.png"
        PILImage.new("RGB", (8, 8), (i, 0, 0)).save(path)
        row = {"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "p"}]}],
               "image": str(path), "key": f"lidc/real/{i}", "W": 50, "H": 50, "names": ["nodule"]}
        rows.append(row | {c: "x" for c in extra})
    return Dataset.from_list(rows).cast_column("image", Image())


def test_rows_mix_generated_and_real_and_repeat_like_open_once(tmp_path):
    rows = real_rows(tmp_path)
    env = E.RlveRows(rows, share=0.5, seed=3)
    kinds = [env.is_env(i) for i in range(len(rows))]
    assert any(kinds) and not all(kinds) and kinds == [env.is_env(i) for i in range(len(rows))]
    stack = [i for i in range(len(rows)) for _ in range(8)]  # each prompt G = 8 times in a row
    out = env.__getitems__(stack)
    assert env.__getitems__(list(stack)) is out  # TRL's 16 fetches of one step: the same rows
    for i in range(len(rows)):
        group = out[8 * i:8 * i + 8]
        assert len({r["key"] for r in group}) == 1
        assert group[0]["key"].startswith("rlve/L0/") == kinds[i]
        assert set(group[0]) == set(rows.column_names)
    gen = next(r for r in out if r["key"].startswith("rlve/"))
    assert (gen["kind"], gen["cell"], gen["names"], gen["W"]) == ("rlve-L0", "rlve", ["nodule"], 50)
    assert gen["image"].size == (512, 512)
    again = env.__getitems__(stack[::-1])
    assert {r["key"] for r in again if r["key"].startswith("rlve/")}.isdisjoint({r["key"] for r in out})
    assert env[0]["key"] and len(env) == len(rows)


def test_rows_refuse_a_column_they_cannot_fill_and_a_zero_share(tmp_path):
    with pytest.raises(ValueError, match="cap"):
        E.RlveRows(real_rows(tmp_path, extra=("cap",)), share=1)
    with pytest.raises(ValueError):
        E.RlveRows(real_rows(tmp_path), share=0)


def test_caches_serve_generated_keys_and_fall_back_for_the_rest(tmp_path):
    env = E.RlveRows(real_rows(tmp_path, extra=()), share=1, keep=2)
    rows = [env.generate() for _ in range(3)]
    look = env.caches(lambda k: {"fallback": k})
    assert isinstance(look(rows[-1]["key"])["nodule"], ExpertCache)
    assert look(rows[0]["key"]) == {"fallback": rows[0]["key"]}  # evicted (keep=2)
    assert look("lidc/real/0") == {"fallback": "lidc/real/0"}


def test_observe_moves_the_difficulty_and_logs_the_window(tmp_path):
    env = E.RlveRows(real_rows(tmp_path, extra=()), share=1, difficulty=E.Difficulty(window=3, need=2))
    keys = [env.generate()["key"] for _ in range(2)]
    logged = {}
    env.observe([*keys, "lidc/real/0"], [0.9, E.SOLVED_IOU, 0.0], lambda k, v: logged.__setitem__(k, v))
    assert (env.difficulty.lo, env.difficulty.hi) == (0, 1) and logged == {"rlve/lo": 0, "rlve/hi": 1}
    env.observe([env.generate()["key"]], [0.1])  # no log_metric: fine
    assert env.count == 3


# ---------------------------------------------------------------- wiring


def test_trl_reward_reports_each_prompt_once_per_scored_call():
    seen = []
    rw = rl_reward.TRLReward(CACHES.__getitem__, {EOS, PAD}, observe=lambda k, v, log: seen.append((k, v)))
    kw, _, _ = batch()
    call_all(rw, kw)  # every reward function: one scored call
    assert len(seen) == 1 and seen[0][0] == ["a", "b"] and seen[0][1] == rw.by_prompt


def test_fast_grpo_loader_keeps_rlve_rows_and_wraps_the_rest(tmp_path, monkeypatch):
    pytest.importorskip("trl")
    from trl import GRPOTrainer

    from objdel.rl.rows import OpenOnce
    from objdel.rl.trl_adapter import FastGRPO

    monkeypatch.setattr(GRPOTrainer, "get_train_dataloader", lambda self: self.train_dataset)
    t = FastGRPO.__new__(FastGRPO)
    t.args = SimpleNamespace(dataloader_num_workers=0)
    rows = real_rows(tmp_path, extra=())
    env = E.RlveRows(rows, share=1)
    t.train_dataset = env
    assert t.get_train_dataloader() is env and t.train_dataset is env
    t.train_dataset = rows
    assert isinstance(t.get_train_dataloader(), OpenOnce) and t.train_dataset is rows


def test_rlve_and_runaway_cap_exclude_each_other():
    from pydantic import ValidationError

    from objdel.core.spec import RlStage

    base = {"model": "qwen3-vl-2b", "ckpt": "c", "train": "t", "out": "o", "steps": 10}
    assert RlStage(**base).rlve_share == 0 and RlStage(**base, rlve_share=0.5).rlve_seed == 0
    with pytest.raises(ValidationError, match="runaway_cap"):
        RlStage(**base, rlve_share=0.5, runaway_cap=1.5)


def test_train_rl_passes_the_rlve_rows_and_records_the_difficulty(tmp_path, monkeypatch):
    import gc

    from objdel.cli.train import rl as TR
    from objdel.rl import build
    from objdel.rl import rows as rl_rows
    from objdel.verify import store as serve

    rows = real_rows(tmp_path, extra=())
    seen = []
    monkeypatch.setattr(serve, "preload", lambda root, ds: None)
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(rl_rows, "grpo_rows", lambda *a, **k: rows)
    saver = SimpleNamespace(save_pretrained=lambda p: None)
    trainer = SimpleNamespace(train=lambda resume_from_checkpoint=None: None, model=saver,
                              accelerator=SimpleNamespace(unwrap_model=lambda m: m),
                              state=SimpleNamespace(global_step=2, log_history=[]),
                              args=SimpleNamespace(beta=0.0, mask_truncated_completions=True,
                                                   max_completion_length=1536, off_policy_mask_threshold=None))
    monkeypatch.setattr(build, "build_trainer", lambda *a, **k: seen.append((a, k)) or (trainer, saver, 5e-5))
    root = tmp_path / "root"
    root.mkdir()
    (root / "manifest.json").write_text('{"sets": {"lidc/train": {}}}')
    out = tmp_path / "out"
    assert TR.main(["--model", "qwen3-vl-2b", "--ckpt", str(tmp_path / "c"), "--out", str(out), "--train", str(root),
                    "--steps", "20", "--rlve-share", "0.5", "--rlve-seed", "7"]) == 0
    (args, kw), = seen
    assert isinstance(args[2], E.RlveRows) and kw["env"] is args[2] and args[2].rows is rows and args[2].seed == 7
    doc = json.loads((out / "rl.json").read_text())
    assert doc["rlve"] == {"share": 0.5, "seed": 7, "generated": 0, "lo": 0, "hi": 0, "seen": 0, "solved": 0}
    assert doc["train_rows"] == len(rows)
