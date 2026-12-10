#!/usr/bin/env bash
# PHASOR local CI/CD — use when hosted CI (GitHub Actions / CodeRabbit) is rate-limited or unavailable.
#
#   scripts/ci_local.sh              # CI: lint, compile, infra, migrations, tests, bootstrap idempotency
#   scripts/ci_local.sh --smoke      # + agent HITL end-to-end smoke (writes a work order + label to the DB)
#   scripts/ci_local.sh --deploy     # + CD: build images, docker compose up, health-gate the API
#
# Exit code is non-zero on the first failing stage. A summary table is printed at the end.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="$ROOT/backend"
PY="$BACKEND/.venv/bin/python"
RUN_SMOKE=0
RUN_DEPLOY=0
for arg in "$@"; do
  case "$arg" in
    --smoke) RUN_SMOKE=1 ;;
    --deploy) RUN_DEPLOY=1 ;;
    -h|--help) sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

declare -a RESULTS=()
LOG_DIR="$(mktemp -d -t phasor-ci-XXXXXX)"

stage() {
  local name="$1"; shift
  local log="$LOG_DIR/${name// /_}.log"
  local start=$SECONDS
  printf '\n\033[1;34m▶ %s\033[0m\n' "$name"
  if "$@" >"$log" 2>&1; then
    tail -n 5 "$log"
    RESULTS+=("PASS  $(printf '%-28s' "$name") $((SECONDS - start))s")
  else
    tail -n 40 "$log"
    RESULTS+=("FAIL  $(printf '%-28s' "$name") $((SECONDS - start))s  (log: $log)")
    summary
    exit 1
  fi
}

summary() {
  printf '\n\033[1m==== PHASOR local CI/CD summary ====\033[0m\n'
  printf '%s\n' "${RESULTS[@]}"
}

table_counts() {
  docker exec phasor_timescaledb psql -U "${POSTGRES_USER:-phasor}" -d "${POSTGRES_DB:-phasor_db}" -At -c \
    "SELECT (SELECT count(*) FROM weather_readings), (SELECT count(*) FROM sop_documents),
            (SELECT count(*) FROM parsed_maintenance_signals)"
}

# ---------------------------------------------------------------- stages
ensure_env() {
  # Local secrets live in a git-ignored .env; generate random ones on first run.
  if [ -f "$ROOT/.env" ]; then echo ".env present"; return 0; fi
  (umask 077 && python3 - "$ROOT/.env" <<'PY'
import secrets, sys
rp = secrets.token_urlsafe(24)
open(sys.argv[1], "w").write(
    f"AUTH_TOKEN_SECRET={secrets.token_urlsafe(48)}\nREDIS_PASSWORD={rp}\nREDIS_URL=redis://:{rp}@localhost:6389/0\n"
)
PY
  ) && echo "generated .env with random secrets"
}

lint() {
  cd "$BACKEND" && .venv/bin/ruff check app tests scripts --select F,E9,B0,PLE --ignore B008
}

compile_all() {
  cd "$BACKEND" && "$PY" -m compileall -q app scripts && "$PY" -c "import app.main, app.workers.ml_worker; print('imports ok')"
}

infra() {
  cd "$ROOT" && docker compose config -q && docker compose up -d timescaledb redis \
    && for _ in $(seq 1 30); do
         docker exec phasor_timescaledb pg_isready -q -U "${POSTGRES_USER:-phasor}" && docker exec phasor_redis redis-cli -a "$REDIS_PASSWORD" --no-auth-warning ping | grep -q PONG && { echo "postgres + redis healthy"; return 0; }
         sleep 2
       done
  echo "infra did not become healthy" >&2; return 1
}

migrations() {
  cd "$BACKEND" && .venv/bin/alembic upgrade head && test "$(.venv/bin/alembic current 2>/dev/null | awk '{print $1}')" = "$(.venv/bin/alembic heads 2>/dev/null | awk '{print $1}')" && echo "at head"
}

tests() {
  cd "$BACKEND" && LLM_PROVIDER=none .venv/bin/pytest -q
}

bootstrap_idempotency() {
  cd "$BACKEND" || return 1
  LLM_PROVIDER=none "$PY" -m app.modules.ingestion.loaders >/dev/null || return 1
  local first; first="$(table_counts)"
  LLM_PROVIDER=none "$PY" -m app.modules.ingestion.loaders >/dev/null || return 1
  local second; second="$(table_counts)"
  echo "counts run1=$first run2=$second"
  [ "$first" = "$second" ]
}

post_deploy_smoke() {
  # Exercise the ML stack *inside* the containers (catches missing deps / unpicklable artifacts).
  local api="http://localhost:${API_HOST_PORT:-8088}/api/v1"
  docker compose exec -T api python -m app.modules.ingestion.loaders >/dev/null || { echo "container bootstrap failed" >&2; return 1; }
  local token auth
  token="$(curl -fsS -X POST "$api/auth/login" -H 'Content-Type: application/json' \
    -d "{\"username\":\"${SMOKE_USER:-ops_head}\",\"password\":\"${SMOKE_PASSWORD:-phasor123}\"}" \
    | python3 -c 'import json,sys;print(json.load(sys.stdin)["access_token"])')" || { echo "login failed" >&2; return 1; }
  auth="Authorization: Bearer $token"
  # Unauthenticated access must be rejected in the deployed container.
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$api/transformers/priority-queue")" = "401" ] && echo "anonymous request rejected (401)" \
    && curl -fsS -X POST -H "$auth" "$api/risk/score-batch" -o /dev/null && echo "container scoring ok" \
    && curl -fsS -H "$auth" "$api/risk/model-card" | head -c 120 && echo \
    && curl -fsS -H "$auth" "$api/transformers/priority-queue?limit=3" | head -c 200 && echo \
    && docker compose exec -T ml-worker python -c "import app.workers.ml_worker, pyarrow, lightgbm; print('worker deps ok')"
}

deploy() {
  cd "$ROOT" && docker compose build api ml-worker && docker compose up -d api ml-worker \
    && for _ in $(seq 1 60); do
         curl -fsS "http://localhost:${API_HOST_PORT:-8088}/health" && { echo; echo "API healthy"; post_deploy_smoke; return; }
         sleep 3
       done
  docker compose logs --tail 60 api >&2; return 1
}

stage "local secrets (.env)" ensure_env
set -a; . "$ROOT/.env"; set +a
stage "lint (correctness rules)" lint
stage "compile + import" compile_all
stage "infra (postgres, redis)" infra
stage "migrations" migrations
stage "pytest" tests
stage "bootstrap idempotency" bootstrap_idempotency
if [ "$RUN_SMOKE" = 1 ]; then
  stage "agent HITL e2e smoke" bash -c "cd '$BACKEND' && '$PY' scripts/smoke_agent_e2e.py"
fi
if [ "$RUN_DEPLOY" = 1 ]; then
  stage "deploy (docker compose)" deploy
fi
summary
