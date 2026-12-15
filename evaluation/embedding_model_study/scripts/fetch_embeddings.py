"""Embeddings für die Studienkandidaten erzeugen (Subprozess mit EMBEDDING_MODEL-Override).

Nutzt die bestehende Kalibrierungs-Pipeline (`embed_and_cache`) unverändert; das
Modell wird ausschließlich über die Umgebungsvariable `EMBEDDING_MODEL` gesetzt.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from evaluation.threshold_calibration.scripts.calib_common import (
    load_dataset,
    load_embedding_cache,
)

from .restore_embeddings import ensure_restored
from .study_common import (
    CANDIDATES,
    DATASET_PATH,
    EMBED_DIR,
    Candidate,
    cache_path,
)


def build_command(candidate: Candidate, cache_path_value: Path) -> tuple[list[str], dict[str, str]]:
    """Baut den Embedding-Aufruf (argv ohne Env) und das Env-Delta je Kandidat."""
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "evaluation.threshold_calibration.scripts.embed_and_cache",
        "--dataset",
        str(DATASET_PATH),
        "--cache",
        str(cache_path_value),
    ]
    env = {"EMBEDDING_MODEL": candidate.model_id}
    return cmd, env


def cache_is_valid(cache_path_value: Path, candidate: Candidate) -> tuple[bool, str]:
    """Prüft einen Cache: lesbar, Modell-Feld, Zeilenzahl gegen das Dataset."""
    if not cache_path_value.exists():
        return False, "Cache fehlt"
    try:
        model, dim, ids, matrix = load_embedding_cache(cache_path_value)
    except (OSError, ValueError, KeyError) as exc:
        return False, f"unlesbar: {exc}"
    n_expected = len(load_dataset(DATASET_PATH))
    if model != candidate.model_id:
        return False, f"model={model!r} != {candidate.model_id!r}"
    if len(ids) != n_expected or matrix.shape[0] != n_expected:
        return False, f"n={len(ids)}/{matrix.shape[0]}, erwartet {n_expected}"
    return True, f"ok (n={len(ids)}, dim={dim})"


def main() -> int:
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for slug, status in ensure_restored():
            if status != "skipped":
                print(f"[{slug}] Archiv-Restore: {status}")
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"❌ Cache-Restore fehlgeschlagen: {exc}")
        return 1

    failures = 0

    for candidate in CANDIDATES:
        path = cache_path(candidate)
        tag = f"{candidate.slug}{' (Referenz)' if candidate.reference else ''}"
        ok, detail = cache_is_valid(path, candidate)
        if ok:
            print(f"[{tag}] cached: {detail}")
            continue
        if candidate.reference:
            print(f"[{tag}] FEHLER: Referenz-Cache invalid: {detail}")
            failures += 1
            continue

        cmd, env = build_command(candidate, path)
        print(f"[{tag}] embed ({env['EMBEDDING_MODEL']}) …")
        result = subprocess.run(cmd, env={**os.environ, **env}, check=False)
        if result.returncode != 0:
            print(f"[{tag}] FEHLER: exit {result.returncode}")
            failures += 1
            continue

        ok, detail = cache_is_valid(path, candidate)
        print(f"[{tag}] verify: {detail}")
        if not ok:
            failures += 1
            continue
        _, dim, _, _ = load_embedding_cache(path)
        if dim != candidate.expected_dim:
            print(f"[{tag}] WARNUNG: dim={dim}, erwartet {candidate.expected_dim}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
