#!/usr/bin/env bash

# This file must be sourced so that the activated virtual environment and
# exported variables remain available in the current interactive shell.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'Please source this file instead of executing it:\n' >&2
  printf '  source scripts/activate_project.sh\n' >&2
  exit 2
fi

_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || return 1
cd "$_project_root" || return 1

if [[ ! -f .venv/bin/activate ]]; then
  printf 'Missing virtual environment: %s/.venv\n' "$_project_root" >&2
  unset _project_root
  return 1
fi

# Avoid stacking prompts. If another Python venv is active, deactivate it
# before activating this project's venv. Re-sourcing in the correct venv is a
# no-op.
if [[ "${VIRTUAL_ENV:-}" != "$_project_root/.venv" ]]; then
  if declare -F deactivate >/dev/null 2>&1; then
    deactivate
  fi
  source .venv/bin/activate || {
    unset _project_root
    return 1
  }
fi

if [[ ! -f .env ]]; then
  printf 'Missing %s/.env; create it from .env.example first.\n' "$_project_root" >&2
  unset _project_root
  return 1
fi

# Preserve the caller's allexport setting. PWD is the project root while .env
# is loaded, so ${PWD}-based cache paths expand deterministically.
case $- in
  *a*) _project_allexport_was_on=1 ;;
  *)   _project_allexport_was_on=0; set -a ;;
esac

source .env
_project_env_status=$?

if (( !_project_allexport_was_on )); then
  set +a
fi
unset _project_allexport_was_on

if (( _project_env_status != 0 )); then
  printf 'Failed to load %s/.env (status %d).\n' \
    "$_project_root" "$_project_env_status" >&2
  unset _project_env_status _project_root
  return 1
fi
unset _project_env_status

_project_missing=0
for _project_name in MODEL_ID MODELSCOPE_CACHE HF_HOME; do
  if [[ -z "${!_project_name:-}" ]]; then
    printf 'Required variable is empty: %s\n' "$_project_name" >&2
    _project_missing=1
  fi
done

if (( _project_missing )); then
  unset _project_missing _project_name _project_root
  return 1
fi

printf 'Project environment loaded:\n'
printf '  project=%s\n' "$_project_root"
printf '  python=%s\n' "$(command -v python)"
printf '  VIRTUAL_ENV=%s\n' "$VIRTUAL_ENV"
printf '  MODEL_ID=%s\n' "$MODEL_ID"
printf '  MODELSCOPE_CACHE=%s\n' "$MODELSCOPE_CACHE"
printf '  HF_HOME=%s\n' "$HF_HOME"

unset _project_missing _project_name _project_root
