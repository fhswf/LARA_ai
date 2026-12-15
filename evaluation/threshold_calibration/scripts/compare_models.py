"""Modellvergleich 3-small vs 3-large über die kalibrierten Artefakte.

Liest die Ergebnisse beider Kalibrierungen (`recommendation.json`, `splits.json`,
`stability.json`), berechnet zusätzlich den gepaarten Session-Bootstrap der
Session-ARIs bei den final empfohlenen τ (MaxiMin-Alternative, vorab fixierte
Entscheidungsregel) und schreibt `comparison.json` + `comparison.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluation.threshold_calibration.scripts.calib_common import load_dataset
from evaluation.threshold_calibration.scripts.stability import (
    bootstrap_ci,
    paired_bootstrap_p,
)
from evaluation.threshold_calibration.scripts.sweep import (
    evaluate_sessions,
    prepare_session_data,
)

CAL_DIR = Path(__file__).resolve().parents[1]
SMALL_DIR = CAL_DIR / "embeddings_small"
LARGE_DIR = CAL_DIR / "embeddings_large"
OUT_DIR = CAL_DIR / "compare" / "results"

SMALL_NAME = "text-embedding-3-small"
LARGE_NAME = "text-embedding-3-large"

DECISION_RULE = (
    "Primär: Test-mean-ARI (70/30-Holdout + 5-Fold) bei τ*(Train) aus "
    "results/splits (τ* ausschließlich auf Train selektiert). Sekundär: "
    "gepaarter Session-Bootstrap bei den final empfohlenen τ "
    "(MaxiMin-Alternative) inkl. 95%-CI sowie ND/HN. Tertiär: Kosten/Speicher. "
    "Vorab fixiert vor Sichtung der Vergleichszahlen."
)


def final_tau(recommendation: dict) -> float:
    """Final empfohlenes τ: MaxiMin-Alternative, sonst Plateau-Mitte."""
    for alt in recommendation.get("alternatives", []):
        if alt.get("metric") == "maximin_band_ari":
            return float(alt["tau"])
    return float(recommendation["tau_star"])


def session_aris(messages: list[dict], cache_path: Path, tau: float) -> list[float]:
    """Session-ARIs (sortierte Session-Reihenfolge) bei festem τ."""
    session_data = prepare_session_data(messages, cache_path)
    rows = evaluate_sessions(session_data, sorted(session_data), [tau])[tau]
    return [row["ari"] or 0.0 for row in rows]


def paired_delta(
    a_values: list[float],
    b_values: list[float],
    n: int = 1000,
    seed: int = 42,
) -> dict:
    """p_better = P(Mittel(b) > Mittel(a)); mean_delta = mean(b - a); 95%-CI."""
    p_better, mean_delta = paired_bootstrap_p(a_values, b_values, n=n, seed=seed)
    deltas = [b - a for a, b in zip(a_values, b_values, strict=True)]
    lo, hi = bootstrap_ci(deltas, n=n, seed=seed)
    return {"p_better": p_better, "mean_delta": mean_delta, "ci_lo": lo, "ci_hi": hi}


def _load_artifacts(model_dir: Path) -> dict:
    return {
        "recommendation": json.loads(
            (model_dir / "results" / "sweep" / "recommendation.json").read_text(encoding="utf-8")
        ),
        "splits": json.loads(
            (model_dir / "results" / "splits" / "splits.json").read_text(encoding="utf-8")
        ),
        "stability": json.loads(
            (model_dir / "results" / "stability" / "stability.json").read_text(encoding="utf-8")
        ),
    }


def build_comparison(
    small_dir: Path,
    large_dir: Path,
    dataset_path: Path,
    small_cache: Path,
    large_cache: Path,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    messages = load_dataset(dataset_path)
    models: dict[str, dict] = {}
    aris: dict[str, list[float]] = {}
    for name, model_dir, cache in (
        (SMALL_NAME, small_dir, small_cache),
        (LARGE_NAME, large_dir, large_cache),
    ):
        artifacts = _load_artifacts(model_dir)
        recommendation = artifacts["recommendation"]
        tau_final = final_tau(recommendation)
        aris[name] = session_aris(messages, cache, tau_final)
        ci_lo, ci_hi = bootstrap_ci(aris[name], n=n_bootstrap, seed=seed)
        splits = artifacts["splits"]
        models[name] = {
            "tau_star": recommendation["tau_star"],
            "final_tau_maximin": tau_final,
            "alternatives": recommendation["alternatives"],
            "peak_ari": recommendation["plateau"]["peak_value"],
            "constraints_at_tau_star": recommendation["constraints"],
            "splits": {
                "tau_star_train": splits["tau_star_train"],
                "test_at_train_tau": splits["test_at_train_tau"],
                "test_at_global_tau": splits["test_at_global_tau"],
                "tau_star_fold_distribution": splits["tau_star_fold_distribution"],
            },
            "stability_at_tau_star": artifacts["stability"]["ci_at_tau_star"],
            "session_ari_at_final_tau": {
                "mean": float(np.mean(aris[name])),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "n_sessions": len(aris[name]),
            },
        }
    paired = paired_delta(aris[SMALL_NAME], aris[LARGE_NAME], n=n_bootstrap, seed=seed)
    winner = max(
        models,
        key=lambda name: models[name]["splits"]["test_at_train_tau"]["mean_ari"],
    )
    return {
        "decision_rule": DECISION_RULE,
        "primary_metric": "test_at_train_tau.mean_ari (splits)",
        "winner_primary": winner,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "models": models,
        "paired_at_final_taus": {"large_minus_small": paired},
    }


def _model_row(name: str, model: dict) -> dict:
    test = model["splits"]["test_at_train_tau"]
    stab = model["stability_at_tau_star"]
    sess = model["session_ari_at_final_tau"]
    return {
        "model": name,
        "tau_star": model["tau_star"],
        "final_tau_maximin": model["final_tau_maximin"],
        "peak_ari": model["peak_ari"],
        "test_tau_star_train": model["splits"]["tau_star_train"],
        "test_mean_ari": test["mean_ari"],
        "test_nd_recall": test["pooled_nd_recall"],
        "test_hn_merge_rate": test["pooled_hn_merge_rate"],
        "stability_mean_ari": stab["mean_ari"],
        "stability_ci_lo": stab["ci_lo"],
        "stability_ci_hi": stab["ci_hi"],
        "session_mean_ari_final_tau": sess["mean"],
        "session_ci_lo_final_tau": sess["ci_lo"],
        "session_ci_hi_final_tau": sess["ci_hi"],
        "paired_mean_delta_large_minus_small": "",
        "paired_p_better_large": "",
        "paired_ci_lo": "",
        "paired_ci_hi": "",
    }


def write_csv(path: Path, comparison: dict) -> None:
    rows = [_model_row(name, model) for name, model in comparison["models"].items()]
    paired = comparison["paired_at_final_taus"]["large_minus_small"]
    rows.append(
        {
            "model": "paired(large-minus-small)@final_taus",
            "paired_mean_delta_large_minus_small": paired["mean_delta"],
            "paired_p_better_large": paired["p_better"],
            "paired_ci_lo": paired["ci_lo"],
            "paired_ci_hi": paired["ci_hi"],
        }
    )
    fieldnames = list(rows[0].keys())
    for row in rows:
        for field in fieldnames:
            row.setdefault(field, "")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modellvergleich der Kalibrierungen")
    parser.add_argument("--small-dir", type=Path, default=SMALL_DIR)
    parser.add_argument("--large-dir", type=Path, default=LARGE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    dataset_path = args.dataset or (args.small_dir / "data" / "datensatz_A.json")
    small_cache = args.small_dir / "data" / "datensatz_A_embeddings.json"
    large_cache = args.large_dir / "data" / "datensatz_A_embeddings.json"
    for cache in (small_cache, large_cache):
        if not cache.exists():
            print(f"Cache fehlt: {cache} — restore_embeddings/prepare_large_cache ausführen.")
            return 1

    comparison = build_comparison(
        args.small_dir,
        args.large_dir,
        dataset_path,
        small_cache,
        large_cache,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_csv(args.out_dir / "comparison.csv", comparison)

    print("=== Modellvergleich (datensatz_A) ===")
    for name, model in comparison["models"].items():
        test = model["splits"]["test_at_train_tau"]
        stab = model["stability_at_tau_star"]
        print(
            f"  {name}: τ*={model['tau_star']} | final(τ)={model['final_tau_maximin']} | "
            f"Test-ARItrain={test['mean_ari']:.6f} | "
            f"Stability={stab['mean_ari']:.6f} [{stab['ci_lo']}, {stab['ci_hi']}]"
        )
    paired = comparison["paired_at_final_taus"]["large_minus_small"]
    print(
        f"  gepaart Δ(large−small) @final: {paired['mean_delta']:+.6f} "
        f"(p={paired['p_better']:.3f}, CI [{paired['ci_lo']:+.6f}, {paired['ci_hi']:+.6f}])"
    )
    print(f"  Sieger (Primärkriterium): {comparison['winner_primary']}")
    print(f"  Outputs: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
