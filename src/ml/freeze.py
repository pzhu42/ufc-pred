import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import model as v1
from .baseline import DEBUT_DIFF, ELO_COLUMNS, FEATURES_PATH, design, load_features, logistic

log = logging.getLogger(__name__)

FIT_END = "2026-12-12"
ELO_C = 0.01
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / f"{v1.VERSION}.json"


@dataclass(frozen=True)
class FrozenLogistic:
    """A fitted no-intercept logistic regression on scaled inputs, stored as plain numbers."""

    inputs: tuple[str, ...]
    scales: tuple[float, ...]
    coefs: tuple[float, ...]

    @classmethod
    def from_pipeline(cls, pipeline: Pipeline, inputs: list[str]) -> "FrozenLogistic":
        return cls(tuple(inputs), tuple(map(float, pipeline[0].scale_)), tuple(map(float, pipeline[-1].coef_[0])))

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Probability that side A wins."""
        missing = [c for c in self.inputs if c not in features.columns and c != DEBUT_DIFF]
        if missing:
            raise ValueError(f"features lack model inputs: {', '.join(missing)}")
        X = design(features, list(self.inputs)).to_numpy()
        return 1 / (1 + np.exp(-(X / np.array(self.scales)) @ np.array(self.coefs)))


@dataclass(frozen=True)
class Frozen:
    version: str
    fit_end: str
    models: dict[str, FrozenLogistic]
    hash: str


def content_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def freeze(features: pd.DataFrame, fit_end: str = FIT_END) -> dict:
    """Fit v1 and elo_lr once on every fight up to `fit_end`, with v1's fixed inputs and C."""
    fit = features[features.event_date <= fit_end]
    if fit.empty or fit.event_date.max() != fit_end:
        latest = fit.event_date.max() if not fit.empty else "nothing"
        raise ValueError(f"feature table reaches {latest}, not {fit_end}; backfill and rebuild the features first")
    elo = logistic(ELO_C).fit(design(fit, ELO_COLUMNS), fit.a_win)
    models = {
        v1.VERSION: FrozenLogistic.from_pipeline(v1.fit(fit), list(v1.INPUTS)),
        "elo_lr": FrozenLogistic.from_pipeline(elo, ELO_COLUMNS),
    }
    payload = {
        "version": v1.VERSION,
        "fit_end": fit_end,
        "fit_fights": len(fit),
        "C": {v1.VERSION: v1.C, "elo_lr": ELO_C},
        "models": {name: {"inputs": list(m.inputs), "scales": list(m.scales), "coefs": list(m.coefs)}
                   for name, m in models.items()},
    }
    return payload | {"sha256": content_hash(payload)}


def save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def load(path: Path = MODEL_PATH) -> Frozen:
    """Load a frozen model file, refusing it if its content doesn't match its hash or v1's definition."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m src.ml.freeze first")
    payload = json.loads(path.read_text())
    stored = payload.pop("sha256", None)
    if stored != content_hash(payload):
        raise ValueError(f"{path} doesn't match its content hash; it has been modified")
    if payload["version"] != v1.VERSION or payload["models"][v1.VERSION]["inputs"] != list(v1.INPUTS):
        raise ValueError(f"{path} isn't model {v1.VERSION} as defined in src/ml/model.py")
    models = {
        name: FrozenLogistic(tuple(m["inputs"]), tuple(m["scales"]), tuple(m["coefs"]))
        for name, m in payload["models"].items()
    }
    return Frozen(payload["version"], payload["fit_end"], models, stored)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ml.freeze", description=f"Fit model {v1.VERSION} and elo_lr once and save them"
    )
    parser.add_argument("--features", type=Path, default=FEATURES_PATH, help="feature table CSV")
    parser.add_argument("--out", type=Path, default=MODEL_PATH, help="model file, never overwritten")
    args = parser.parse_args(argv)

    if args.out.exists():
        print(f"Refusing to run: {args.out} already exists and won't be overwritten.", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        payload = freeze(load_features(args.features))
    except ValueError as e:
        print(f"Refusing to run: {e}", file=sys.stderr)
        return 1
    save(payload, args.out)
    print(f"Saved {args.out}: {payload['version']} fitted on {payload['fit_fights']} fights up to "
          f"{payload['fit_end']}, sha256 {payload['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
