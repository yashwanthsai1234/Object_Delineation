"""RLVE for the outline task: adaptive verifiable environments (Zeng et al., "RLVE: Scaling Up Reinforcement Learning
for Language Models with Adaptive Verifiable Environments", arXiv 2511.07317).

An environment makes new problems while training runs, and the GPU checker grades every answer, as for the dataset
rows. Here a problem is a synthetic CT-like crop with one nodule-like object whose mask is known exactly, so the
reward is verifiable: the expert stack is the true mask (and, at higher levels, raters one pixel wider or narrower).
Each level makes the task harder in the ways the LIDC exams are hard: the object moves off centre and shrinks, the
contrast falls, the noise rises, bright distractors (vessel-like discs) appear, and at the top levels holes and
second parts appear.

Difficulty adapts to the policy, by the RLVE rule: problems are drawn uniformly from the levels [lo, hi]; once `need`
prompts at level hi are graded and at least `pass_rate` of them are solved, hi rises by one, and lo follows so the
window holds at most `window` levels. A prompt is solved when its group's mean gated IoU_tc (illegal answers 0) is at
least SOLVED_IOU: the number TRLReward already computes per prompt (`by_prompt`).

    env = RlveRows(real_rows, share=0.5, seed=0)    # half the prompts generated, half from the dataset rows
    build_trainer(..., rows=env, env=env)           # env.caches feeds the reward, env.observe the difficulty

RlveRows keeps the dataset rows' columns, so TRL hands the reward one column set: `kind` becomes rlve-L<level>
(TRLReward then logs kind/rlve-L<n>/iou_tc), `cell` becomes rlve. Like OpenOnce, a repeated index stack (TRL fetches
the same 256 indices once per micro-batch) returns the same rows, and a repeated index within a stack (a prompt's G
answers) is one problem.
"""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from objdel.core import datasets
from objdel.policy.prompt import _user
from objdel.rl.rows import OpenOnce
from objdel.verify.reward.cache import ExpertCache

LEVELS = 10  # levels 0..9
SOLVED_IOU = 0.7  # a prompt is solved when its group's mean gated IoU_tc reaches this
RATERS = 3
BASE_COLUMNS = ("prompt", "image", "key", "W", "H", "names")
FILLERS: dict[str, Callable[[int], object]] = {"kind": lambda n: f"rlve-L{n}", "cell": lambda n: "rlve"}


@dataclass(frozen=True)
class Level:
    """The generator's settings at one difficulty level (lengths as fractions of the crop side)."""
    side: int  # crop side, pixels (the LIDC crops are 50 or 100)
    radius: float  # object radius
    offset: float  # largest distance of the object centre from the crop centre
    contrast: float  # object minus background, image units 0..1
    noise: float  # white-noise sigma
    lobes: float  # shape irregularity: amplitude of the radial harmonics
    distractors: int  # bright vessel-like discs
    hole_p: float  # chance of a hole
    parts_p: float  # chance of a second part
    jitter: int  # rater disagreement: each extra rater is the mask grown or shrunk by up to this many pixels


def level(n: int) -> Level:
    """The settings of level n (0 = easiest); every setting moves monotonically with n."""
    if not 0 <= n < LEVELS:
        raise ValueError(f"level {n} outside 0..{LEVELS - 1}")
    t = n / (LEVELS - 1)

    def lerp(a, b):
        return a + (b - a) * t

    return Level(side=50 if n < 5 else 100, radius=lerp(0.28, 0.07), offset=lerp(0.0, 0.32),
                 contrast=lerp(0.55, 0.2), noise=lerp(0.01, 0.06), lobes=lerp(0.05, 0.3),
                 distractors=round(lerp(0, 5)), hole_p=0.0 if n < 6 else 0.3, parts_p=0.0 if n < 7 else 0.3,
                 jitter=0 if n < 3 else 1)


@dataclass(frozen=True)
class Problem:
    """One generated problem: the crop (H, W) in 0..1, the rater masks (k, H, W) and its level."""
    image: np.ndarray
    raters: np.ndarray
    level: int


def _blob(side: int, cy: float, cx: float, r: float, lobes: float, rng) -> np.ndarray:
    """Pixels whose centres lie inside a star-shaped blob: radius r (1 + sum_k a_k cos(k theta + phase_k)), k = 2..5,
    a_k <= lobes / k, so the radius stays within r (1 +- 1.29 lobes)."""
    yy, xx = np.mgrid[0:side, 0:side] + 0.5
    dy, dx = yy - cy, xx - cx
    k = np.arange(2, 6)[:, None, None]
    a = rng.uniform(0, lobes, (4, 1, 1)) / k
    phase = rng.uniform(0, 2 * np.pi, (4, 1, 1))
    bound = r * (1 + (a * np.cos(k * np.arctan2(dy, dx) + phase)).sum(0))
    return np.hypot(dy, dx) <= bound


def _place(side: int, reach: float, offset: float, rng) -> tuple[float, float]:
    """A centre within `offset` of the crop centre, moved inward so a blob of reach `reach` stays 1 px inside."""
    angle, dist = rng.uniform(0, 2 * np.pi), offset * side * np.sqrt(rng.uniform())
    lo, hi = reach + 1, side - reach - 1
    return (float(np.clip(side / 2 + dist * np.sin(angle), lo, hi)),
            float(np.clip(side / 2 + dist * np.cos(angle), lo, hi)))


def make_problem(n: int, rng: np.random.Generator) -> Problem:
    """A problem at level n from rng: one object (with a hole or a second part at the top levels), distractors that
    never touch it, and RATERS rater masks (the true mask first)."""
    s = level(n)
    side = s.side
    r = max(3.0, s.radius * side)
    reach = r * (1 + 1.3 * s.lobes)
    cy, cx = _place(side, reach, s.offset, rng)
    mask = _blob(side, cy, cx, r, s.lobes, rng)
    if rng.uniform() < s.hole_p and r >= 6:
        mask &= ~_blob(side, cy, cx, 0.3 * r, 0.0, rng)
    if rng.uniform() < s.parts_p:
        r2 = 0.6 * r
        reach2 = r2 * (1 + 1.3 * s.lobes)
        for _ in range(20):
            y2, x2 = _place(side, reach2, 0.45, rng)
            if np.hypot(y2 - cy, x2 - cx) > reach + reach2 + 2:
                mask |= _blob(side, y2, x2, r2, s.lobes, rng)
                break
    image = 0.12 + 0.05 * ndimage.gaussian_filter(rng.standard_normal((side, side)), 2.0)
    image[mask] += s.contrast
    keep_out = ndimage.binary_dilation(mask, iterations=3)
    yy, xx = np.mgrid[0:side, 0:side] + 0.5
    for _ in range(s.distractors):
        dy, dx, dr = rng.uniform(2, side - 2), rng.uniform(2, side - 2), rng.uniform(1.0, 2.0)
        disc = np.hypot(yy - dy, xx - dx) <= dr
        if not (disc & keep_out).any():
            image[disc] += s.contrast * rng.uniform(0.7, 1.0)
    image = ndimage.gaussian_filter(image, 0.6) + s.noise * rng.standard_normal((side, side))
    return Problem(np.clip(image, 0, 1).astype(np.float32), _raters(mask, s.jitter, rng), n)


def _raters(mask: np.ndarray, jitter: int, rng) -> np.ndarray:
    """RATERS masks: the true mask, then each grown or shrunk by 0..jitter pixels (never emptied)."""
    out = [mask]
    for _ in range(RATERS - 1):
        d = int(rng.integers(-jitter, jitter + 1)) if jitter else 0
        m = mask if d == 0 else (ndimage.binary_dilation(mask, iterations=d) if d > 0
                                 else ndimage.binary_erosion(mask, iterations=-d))
        out.append(m if m.any() else mask)
    return np.stack(out)


def rgb(image: np.ndarray, side: int):
    """The crop as the model sees a dataset image: 8-bit RGB, upscaled to the dataset's image side."""
    from PIL import Image

    return Image.fromarray((image * 255).round().astype(np.uint8)).convert("RGB").resize((side, side),
                                                                                        Image.Resampling.BILINEAR)


class Difficulty:
    """The adaptive difficulty of one environment (module docstring): levels drawn from [lo, hi]."""

    def __init__(self, window: int = 4, need: int = 32, pass_rate: float = 0.8, top: int = LEVELS - 1):
        if not (window >= 1 and need >= 1 and 0 < pass_rate <= 1 and 0 <= top < LEVELS):
            raise ValueError("window >= 1, need >= 1, 0 < pass_rate <= 1 and top in the levels")
        self.window, self.need, self.pass_rate, self.top = window, need, pass_rate, top
        self.lo = self.hi = self.seen = self.solved = 0

    def sample(self, rng: np.random.Generator) -> int:
        """A level drawn uniformly from [lo, hi]."""
        return int(rng.integers(self.lo, self.hi + 1))

    def record(self, n: int, solved: bool) -> None:
        """One graded prompt at level n; only level hi counts toward raising hi."""
        if n != self.hi:
            return
        self.seen += 1
        self.solved += bool(solved)
        if self.seen < self.need:
            return
        if self.solved >= self.pass_rate * self.seen and self.hi < self.top:
            self.hi += 1
            self.lo = max(self.lo, self.hi - self.window + 1)
        self.seen = self.solved = 0

    def state(self) -> dict:
        """lo, hi and the count at hi so far (rl.json)."""
        return {"lo": self.lo, "hi": self.hi, "seen": self.seen, "solved": self.solved}


class RlveRows:
    """Training rows that mix generated problems into the dataset rows (module docstring). share: the chance that a
    row index is a generated problem (decided once per index from seed); 1: every row. keep: how many generated
    problems the reward can still look up (a step holds 32 prompts)."""

    def __init__(self, rows, share: float, seed: int = 0, difficulty: Difficulty | None = None, dataset: str = "lidc",
                 keep: int = 4096):
        if not 0 < share <= 1:
            raise ValueError(f"share must be in (0, 1], got {share}")
        extra = [c for c in rows.column_names if c not in BASE_COLUMNS]
        if unknown := [c for c in extra if c not in FILLERS]:
            raise ValueError(f"RLVE rows cannot fill the column(s) {unknown} (e.g. runaway_cap's cap)")
        self.rows, self.real = rows, OpenOnce(rows)
        self.share, self.seed, self.extra, self.keep = share, seed, extra, keep
        self.difficulty = difficulty or Difficulty()
        self.dataset, self.names = datasets.get(dataset), list(datasets.get(dataset).names)
        self.rng = np.random.default_rng([seed, 1])
        self.count = 0
        self.registry: OrderedDict[str, tuple[dict, int]] = OrderedDict()
        self.last: tuple[tuple, list] = ((), [])

    def __len__(self) -> int:
        return len(self.rows)

    def is_env(self, i: int) -> bool:
        """Whether row index i is a generated problem (fixed per index by seed)."""
        return self.share == 1 or np.random.default_rng([self.seed, 0, i]).uniform() < self.share

    def __getitem__(self, i: int) -> dict:
        return self.__getitems__([i])[0]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        key = tuple(indices)
        if key and key == self.last[0]:
            return self.last[1]
        real = [i for i in indices if not self.is_env(i)]
        fetched = iter(self.real.__getitems__(real) if real else [])
        made: dict[int, dict] = {}
        out = []
        for i in indices:
            if self.is_env(i):
                if i not in made:
                    made[i] = self.generate()
                out.append(made[i])
            else:
                out.append(next(fetched))
        self.last = (key, out)
        return out

    def generate(self) -> dict:
        """A new problem at a level drawn from the difficulty window, as a row; its expert caches go to the registry."""
        n = self.difficulty.sample(self.rng)
        p = make_problem(n, self.rng)
        key = f"rlve/L{n}/{self.seed}-{self.count}"
        self.count += 1
        self.registry[key] = ({self.names[0]: ExpertCache.build(p.raters)}, n)
        while len(self.registry) > self.keep:
            self.registry.popitem(last=False)
        side = p.image.shape[0]
        return {"prompt": [_user(self.dataset.name)], "image": rgb(p.image, self.dataset.frame.image_side or side),
                "key": key, "W": side, "H": side, "names": self.names, **{c: FILLERS[c](n) for c in self.extra}}

    def caches(self, fallback: Callable[[str], Mapping]) -> Callable[[str], Mapping]:
        """The reward's cache lookup: generated problems from the registry, every other key from `fallback`."""
        def lookup(key: str) -> Mapping:
            hit = self.registry.get(key)
            return hit[0] if hit else fallback(key)
        return lookup

    def observe(self, keys, ious, log_metric=None) -> None:
        """TRLReward's per-prompt hook: each generated prompt's group mean gated IoU_tc moves the difficulty."""
        for k, iou in zip(keys, ious, strict=True):
            hit = self.registry.get(k)
            if hit:
                self.difficulty.record(hit[1], iou >= SOLVED_IOU)
        if log_metric is not None:
            log_metric("rlve/lo", self.difficulty.lo)
            log_metric("rlve/hi", self.difficulty.hi)
