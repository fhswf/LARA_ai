#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "Fehler: uv ist nicht installiert."
  echo "Installation: https://docs.astral.sh/uv/"
  exit 1
fi

if [[ ! -f config/.env.example ]]; then
  echo "Fehler: config/.env.example fehlt."
  exit 1
fi

if [[ ! -f config/.env ]]; then
  cp config/.env.example config/.env
  echo "config/.env aus config/.env.example erstellt."
  echo "Bitte ADMIN_PASSWORD_HASH, JWT_SECRET_KEY und LITELLM_API_KEY eintragen."
else
  echo "config/.env existiert bereits und bleibt unverändert."
fi

echo "Aktualisiere Lockfile..."
uv lock

echo "Synchronisiere Workspace..."
uv sync --all-groups

echo
echo "Workspace ist eingerichtet."
echo
echo "Virtuelle Umgebung aktivieren:"
echo "  source .venv/bin/activate"
echo
echo "Tests ausführen:"
echo "  uv run pytest -q"
echo
echo "Anwendung starten (nach dem Ausfüllen von config/.env):"
echo "  uv run python run.py"
