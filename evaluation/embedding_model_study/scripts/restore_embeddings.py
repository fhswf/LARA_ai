"""xz-Archiv der Studien-Embedding-Caches — Wiederherstellung der JSON-Caches.

Die großen Cache-JSONs (ada-002, 3-large) werden nicht direkt versioniert
(GitHub-Limit), sondern als xz-Archiv unter ``data/embeddings_archiv/`` samt
SHA256-Manifest. ``restore`` entpackt fehlende Ziele byte-identisch nach
``data/embeddings/`` (gitignored), danach laufen alle übrigen Skripte
unverändert.

Usage:
    uv run python -m evaluation.embedding_model_study.scripts.restore_embeddings            # fehlende wiederherstellen
    uv run python -m evaluation.embedding_model_study.scripts.restore_embeddings --check    # Ziele gegen Manifest prüfen
    uv run python -m evaluation.embedding_model_study.scripts.restore_embeddings --build    # Archiv aus lokalen JSONs bauen
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path

from .study_common import CANDIDATES, EMBED_DIR, STUDY_DIR

ARCHIVE_DIR = STUDY_DIR / "data" / "embeddings_archiv"
MANIFEST_PATH = ARCHIVE_DIR / "manifest.json"

ARCHIVED_SLUGS: list[str] = [c.slug for c in CANDIDATES if not c.reference]


def archive_path(slug: str, archive_dir: Path = ARCHIVE_DIR) -> Path:
    return archive_dir / f"{slug}.json.xz"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_manifest(archive_dir: Path) -> dict:
    manifest_file = archive_dir / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"Manifest fehlt: {manifest_file} — Archiv noch nicht gebaut? (--build)"
        )
    return json.loads(manifest_file.read_text(encoding="utf-8"))


def build_archives(
    embed_dir: Path = EMBED_DIR,
    archive_dir: Path = ARCHIVE_DIR,
    slugs: list[str] | None = None,
) -> dict:
    """Baut xz-Archive + Manifest aus vorhandenen lokalen Cache-JSONs."""
    slugs = list(slugs if slugs is not None else ARCHIVED_SLUGS)
    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}
    for slug in slugs:
        source = embed_dir / f"{slug}.json"
        if not source.exists():
            raise FileNotFoundError(f"Quell-Cache fehlt: {source}")
        data = source.read_bytes()
        archive_path(slug, archive_dir).write_bytes(
            lzma.compress(data, format=lzma.FORMAT_XZ, preset=6)
        )
        manifest[slug] = {"sha256": _sha256(data), "bytes": len(data)}
    (archive_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def restore_cache(slug: str, target: Path, archive_dir: Path, manifest: dict) -> str:
    """Stellt einen Cache her: ``restored`` | ``skipped`` | ``mismatch`` (kein Überschreiben)."""
    if slug not in manifest:
        raise KeyError(f"Kein Manifest-Eintrag für {slug!r}")
    expected = manifest[slug]
    if target.exists():
        if _sha256(target.read_bytes()) == expected["sha256"]:
            return "skipped"
        return "mismatch"

    source = archive_path(slug, archive_dir)
    if not source.exists():
        raise FileNotFoundError(f"Archiv fehlt: {source}")
    try:
        data = lzma.decompress(source.read_bytes())
    except lzma.LZMAError as exc:
        raise ValueError(f"Archiv korrupt: {source} ({exc})") from exc
    if _sha256(data) != expected["sha256"]:
        raise ValueError(f"Archiv korrupt: {source} (SHA256 weicht vom Manifest ab)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return "restored"


def restore_all(archive_dir: Path = ARCHIVE_DIR, embed_dir: Path = EMBED_DIR) -> list[dict]:
    """Alle archivierten Caches abgleichen; Rückgabe je Slug mit Status."""
    manifest = _load_manifest(archive_dir)
    results: list[dict] = []
    for slug in ARCHIVED_SLUGS:
        target = embed_dir / f"{slug}.json"
        status = restore_cache(slug, target, archive_dir, manifest)
        results.append({"slug": slug, "status": status, "target": str(target)})
    return results


def ensure_restored() -> list[tuple[str, str]]:
    """Convenience für fetch_embeddings: (slug, status)-Paare."""
    return [(row["slug"], row["status"]) for row in restore_all()]


def check_caches(archive_dir: Path = ARCHIVE_DIR, embed_dir: Path = EMBED_DIR) -> list[dict]:
    """Byte-Verifikation: SHA256 der Ziel-Caches gegen das Manifest."""
    manifest = _load_manifest(archive_dir)
    rows: list[dict] = []
    for slug in ARCHIVED_SLUGS:
        target = embed_dir / f"{slug}.json"
        expected = manifest[slug]["sha256"]
        if not target.exists():
            actual, status = None, "missing"
        else:
            actual = _sha256(target.read_bytes())
            status = "ok" if actual == expected else "mismatch"
        rows.append({"slug": slug, "status": status, "expected": expected, "actual": actual})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Archiv + Manifest aus lokalen JSONs bauen")
    parser.add_argument("--check", action="store_true", help="Ziel-Caches gegen Manifest verifizieren")
    args = parser.parse_args(argv)

    try:
        if args.build:
            manifest = build_archives()
            for slug, entry in sorted(manifest.items()):
                size = archive_path(slug).stat().st_size
                print(f"✅ {slug}: Archiv {size:,} Bytes (Original {entry['bytes']:,} Bytes)")
            return 0

        if args.check:
            rows = check_caches()
            failures = 0
            for row in rows:
                marker = {"ok": "✅", "missing": "❌", "mismatch": "❌"}[row["status"]]
                print(f"{marker} {row['slug']}: {row['status']}")
                failures += 0 if row["status"] == "ok" else 1
            return 1 if failures else 0

        for row in restore_all():
            print(f"[{row['slug']}] {row['status']}: {row['target']}")
        return 0
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"❌ {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
