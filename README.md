# LARAai - Live Audience Response Analyzer AI

LARAai ist ein KI-gestütztes Live-Feedback-System für Vorlesungen und
Präsentationen. Studierende senden anonyme Nachrichten in den Chat. Dabei klassifiziert
das System die Nachrichten, erkennt Spam, clustert thematisch
zusammengehörige Beiträge und erzeugt Cluster-Zusammenfassungen
für das Dozenten-Dashboard.

Das Repository ist das Implementierungsartefakt der Masterarbeit von
**Adrianna Klaja** im Studiengang **Angewandte Künstliche Intelligenz an der
FHSWF**.

> **Status:** Masterarbeitprototyp

## Inhalt

- [Features](#features)
- [Lokales Setup](#lokales-setup)
- [Voraussetzungen](#voraussetzungen)
- [Konfiguration](#konfiguration)
- [Setup im Detail](#setup-im-detail)
- [Docker](#docker)
- [Architektur](#architektur)
- [Projektstruktur](#projektstruktur)
- [API-Überblick](#api-überblick)
- [Evaluation](#evaluation)
- [Tests und Coverage](#tests-und-coverage)
- [Datenschutz und Anonymität](#datenschutz-und-anonymität)
- [Bekannte Einschränkungen](#bekannte-einschränkungen)
- [Troubleshooting](#troubleshooting)
- [Lizenz](#lizenz)

## Features

| Bereich            | Funktion                                                           |
|--------------------|--------------------------------------------------------------------|
| Studierende        | Anonymer Beitritt des Chats per Session-Link oder QR-Code          |
| Feedback           | Fragen, Kommentare und Upvotes                                     |
| KI-Verarbeitung    | Spam-Erkennung, Frage-/Kommentar-Klassifikation, Cluster-Summaries |
| Clustering         | HAC Complete Linkage auf Embeddings                                |
| Dozenten-Dashboard | Live-Cluster, Nachrichten, Spam-Reiter, Votes                      |
| Nachbereitung      | „Bereits besprochen“-Haken pro Nachricht                           |
| Live-Updates       | SSE-Streams für Studierende und Dozierende                         |

## Lokales Setup

Voraussetzung: `uv` ist installiert. Falls nicht, siehe
[Voraussetzungen](#voraussetzungen).

```bash
cd LARA_ai
./bin/setup-workspace.sh
```

Danach:

1. `config/.env` öffnen und die erforderlichen Secrets eintragen (siehe
   [Konfiguration](#konfiguration))
2. Anwendung starten:

```bash
uv run python run.py
```

3. Im Browser öffnen:

```text
http://localhost:8000
```

Der Login-Bildschirm ist für Dozierende gedacht. Nach dem Login kann eine
Session erstellt und der Beitrittslink bzw. QR-Code an Studierende
weitergegeben werden.

## Voraussetzungen

LARAai nutzt **uv** für Python-Version, virtuelle Umgebung, Abhängigkeiten
und Lockfile. Eine manuelle `.venv`-Erstellung mit `python -m venv` ist nicht
erforderlich.

Prüfen, ob uv installiert ist:

```bash
uv --version
```

Falls uv fehlt:

**Linux / macOS / WSL:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Danach das Terminal neu öffnen und erneut prüfen:

```bash
uv --version
```

Offizielle Installationshinweise:
<https://docs.astral.sh/uv/getting-started/installation/>

Weitere Voraussetzungen:

| Voraussetzung | Zweck |
|---|---|
| Python `>=3.14` | Laufzeit; uv kann die passende Version verwalten |
| LiteLLM-/OpenAI-kompatibler Proxy | LLM-Aufrufe und Embeddings |
| Docker + Docker Compose | optionaler Betrieb |
| Bash/WSL oder Git Bash | Ausführung von `bin/setup-workspace.sh` unter Windows |

## Konfiguration

Die lokale Konfiguration liegt in `config/.env`. Beim ersten Setup wird sie
bei Bedarf aus `config/.env.example` erzeugt.

| Variable | Pflicht | Bedeutung |
|---|---|---|
| `ADMIN_PASSWORD_HASH` | ja | bcrypt-Hash des Dozenten-Passworts |
| `JWT_SECRET_KEY` | ja | Signatur der Login-Tokens |
| `LITELLM_API_KEY` | ja | API-Zugang zum LiteLLM-Proxy |
| `LITELLM_BASE_URL` | ja | URL des OpenAI-kompatiblen Proxys |
| `ADMIN_USERNAME` | nein | Default: `admin` |
| `LLM_MODEL_NAME` | nein | Default: `openai/gpt-6-luna` |
| `LLM_REASONING_EFFORT` | nein | Default: `none` |
| `EMBEDDING_MODEL` | nein | Default: `openai/text-embedding-3-large` |
| `EMBEDDING_DIMENSION` | nein | Default: `3072` |
| `CLUSTER_ALGORITHM` | nein | Default: `hac` |
| `CLUSTER_SIMILARITY_THRESHOLD` | nein | Default: `0.275` |

Sichere Werte erzeugen und in `config/.env` eintragen:

1. **JWT-Secret erzeugen:**

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Die Ausgabe kopieren und in `config/.env` eintragen:

```env
JWT_SECRET_KEY=<hier-die-ausgabe-einfügen>
```

2. **bcrypt-Hash für das Dozenten-Passwort erzeugen:**

```bash
uv run python -c "import bcrypt, getpass; p=getpass.getpass(); print(bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode())"
```

Die Ausgabe kopieren und in `config/.env` eintragen:

```env
ADMIN_PASSWORD_HASH=<hier-die-ausgabe-einfügen>
```

3. **LiteLLM-Zugang eintragen:** `LITELLM_API_KEY` und `LITELLM_BASE_URL`
   werden nicht von den obigen Befehlen erzeugt, sondern vom verwendeten
   LiteLLM-/OpenAI-Proxy bereitgestellt.

Nach dem Ausführen der Befehle muss die jeweilige Ausgabe also manuell in
`config/.env` kopiert werden. Die Werte nicht in Anführungszeichen setzen.
`config/.env` ist bereits in `.gitignore` eingetragen und darf nicht committed
werden.

> Der bcrypt-Hash enthält `$`-Zeichen. In Docker-Compose wird deshalb
> `env_file` mit `format: raw` verwendet, damit die Zeichen nicht als
> Variablen interpretiert werden.

## Setup im Detail

Der Ein-Befehl-Weg ist im Abschnitt [Lokales Setup](#lokales-setup)
beschrieben.

Das Script:

- prüft, ob `uv` verfügbar ist,
- legt bei Bedarf `config/.env` aus `config/.env.example` an,
- aktualisiert `uv.lock`,
- synchronisiert alle Laufzeit- und Dev-Abhängigkeiten.

Alternativ kann die Umgebung manuell eingerichtet werden:

```bash
uv lock
uv sync --all-groups
```

Virtuelle Umgebung aktivieren:

```bash
source .venv/bin/activate
```

`uv run ...` funktioniert auch ohne aktivierte `.venv`. Die Aktivierung ist
nur für direkte `python`-, `pytest`- oder ähnliche Aufrufe nötig.

Die vollständige Testsuite kann anschließend mit
`uv run pytest -q` ausgeführt werden; Details stehen unter
[Tests und Coverage](#tests-und-coverage).

## Docker

Das Docker-Image enthält nur die Laufzeitabhängigkeiten sowie Backend,
Frontend und `run.py`. Tests, Evaluation, Dokumentation, lokale
Konfiguration und das große lokale Modellverzeichnis werden nicht ins Image
kopiert.

Mit Docker Compose starten:

```bash
docker compose up --build
```

Ohne Compose:

```bash
docker build -t laraai:local .

docker run --rm --name laraai \
  -p 8000:8000 \
  --env-file config/.env \
  -v laraai-data:/data \
  laraai:local
```

Danach ist die Anwendung unter <http://localhost:8000/> erreichbar.

Wichtig:

- `config/.env` wird nicht ins Image gebacken.
- Secrets werden zur Laufzeit über Environment-Variablen geliefert.
- `/data` enthält die SQLite-Datenbank und sollte persistent gemountet werden.
- SQLite ist für einen einzelnen App-Container ausgelegt. Für mehrere
  Kubernetes-Replicas wäre eine zentrale Datenbank erforderlich.
- Unter Windows benötigt Docker Desktop die WSL-2-Integration.

## Architektur

```text
Studierende
   │  POST /api/sessions/{id}/messages
   ▼
FastAPI Backend
   ├── SQLite
   ├── Batch Scheduler
   │      ├── LLM-Klassifikation
   │      ├── Embedding-Erzeugung
   │      ├── HAC-Clustering
   │      └── Cluster-Summaries
   └── SSE-Streams
          ├── Studierenden-Stream
          └── Dozenten-Dashboard
```

Der Batch-Scheduler verarbeitet unverarbeitete Nachrichten, klassifiziert sie
über den LLM-Proxy, erzeugt Embeddings, clustert Frage- und Kommentar-
Nachrichten getrennt und aktualisiert anschließend die Cluster und
Summaries. Änderungen werden per SSE an die Clients gesendet.

## Projektstruktur

```text
.
├── src/backend/       FastAPI-App, Datenbank, Scheduler, LLM, Clustering, SSE
├── src/frontend/      Login, Studierenden-Chat, Dozenten-Dashboard
├── evaluation/        Studien, Kalibrierung und Golden Runs
├── tests/             Backend-, API- und Evaluationstests
├── config/            lokale Konfiguration und .env-Vorlage
├── bin/               Setup-Script
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── run.py
```

## API-Überblick

| Methode | Pfad | Zweck |
|---|---|---|
| `POST` | `/api/auth/login` | Dozenten-Login |
| `POST` | `/api/sessions` | Neue Session erstellen |
| `DELETE` | `/api/sessions/{id}` | Session beenden und Daten löschen |
| `POST` | `/api/sessions/{id}/messages` | Nachricht senden |
| `PATCH` | `/api/sessions/{id}/messages/{mid}/addressed` | Nachricht als besprochen markieren |
| `POST` | `/api/sessions/{id}/messages/{mid}/vote` | Nachricht upvoten |
| `GET` | `/s/{session_id}` | Studierenden-Chat |
| `GET` | `/api/sessions/{id}/stream` | SSE-Stream für Studierende |
| `GET` | `/api/sessions/{id}/dashboard/stream` | SSE-Stream für das Dashboard |

Die Dozenten-Endpunkte benötigen ein Bearer-Token aus dem Login. Votes
verwenden einen anonymen Client-Token und sind pro Client und Nachricht
idempotent.

## Evaluation

Aktueller Produktionsstand:

| Bereich | Konfiguration                                     |
|---|---------------------------------------------------|
| Embedding | `openai/text-embedding-3-large`, 3072-Dimensionen |
| Clustering | HAC Complete Linkage, `τ = 0.275`                 |
| Klassifikation | Prompt V3, `openai/gpt-6-luna`, Reasoning `none`  |
| Summaries | Prompt V3                                         |
| Golden Runs | bio20, bio50 und IT50 als Entwicklungsdatensätze  |

Zentrale Ergebnisse:

| Datensatz | Ergebnis |
|---|---|
| bio20 | HAC live: 6 Cluster, ARI/F1 `1.000` |
| bio50 | HAC live: 7 Cluster, ARI `.845`, F1 `.864`; Topic 5/6 gemischt |
| IT50 | HAC live: 6 Cluster, ARI `.798`, F1 `.825`; Topic 1/3/4 überlappen |

## Tests und Coverage

Die Testabhängigkeiten werden durch das Setup-Script bzw.
`uv sync --all-groups` installiert. `uv run` verwendet automatisch die
Projekt-Umgebung; eine aktivierte `.venv` ist nicht erforderlich.

Alle Tests ausführen:

```bash
uv run pytest -q
```

Nur die Evaluationstests ausführen:

```bash
uv run pytest tests/evaluation -q
```

Eine einzelne Testdatei ausführen:

```bash
uv run pytest tests/test_clustering.py -q
```

Coverage für das Backend:

```bash
uv run pytest --cov=backend --cov-report=term-missing
```

- Coverage-Schwelle: **95 %**
- Die Tests laufen offline mit Fakes und Mocks.
- Es werden keine echten LLM-/Embedding-API-Aufrufe in der Testsuite
  ausgeführt.
- Der Coverage-Lauf bricht automatisch ab, wenn die Schwelle unterschritten
  wird.

## Datenschutz und Anonymität

- Studierende nutzen das System ohne Identitätserfassung
- Es werden keine personenbezogenen Profildaten gespeichert
- Die während einer Session gesammelten Daten werden nach dem Beenden der
  Session gelöscht
- Vor der Nutzung wird auf die externe KI-Verarbeitung hingewiesen
- Studierende werden aufgefordert, keine persönlichen, vertraulichen oder
  rechtlich geschützten Daten zu senden
- Die Verarbeitung dient ausschließlich der anonymisierten Auswertung der
  Lehrveranstaltung

## Troubleshooting

| Problem                                | Lösung                                                                           |
|----------------------------------------|----------------------------------------------------------------------------------|
| Login schlägt fehl                     | `config/.env`, bcrypt-Hash und eingegebenes Passwort prüfen                      |
| Docker-Login liefert `401`             | `env_file` mit `format: raw` verwenden, damit `$` im bcrypt-Hash erhalten bleibt |
| App startet nicht                      | Pflichtvariablen in `config/.env` prüfen                                         |
| Port 8000 belegt                       | anderen Host-Port verwenden, z. B. `-p 8001:8000`                                |
| Datenbank nach Container-Neustart leer | Volume auf `/data` mounten                                                       |
| `uv: command not found`                | uv gemäß [Voraussetzungen](#voraussetzungen) installieren                        |
| Tests schlagen fehl                    | `uv sync --all-groups` ausführen und Abhängigkeiten prüfen                       |
