#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v hermes >/dev/null 2>&1; then
  curl -fsSL https://hermes-agent.nousresearch.com/install.sh \
    | bash -s -- --skip-setup --skip-browser
  export PATH="${HOME}/.local/bin:${PATH}"
fi

for profile in drugtrace-planner drugtrace-reviewer; do
  if ! hermes profile show "${profile}" >/dev/null 2>&1; then
    hermes profile create "${profile}" --no-alias
  fi
done

mkdir -p "${HOME}/.hermes/profiles/drugtrace-planner"
mkdir -p "${HOME}/.hermes/profiles/drugtrace-reviewer"
cp "${REPO_ROOT}/hermes/planner/SOUL.md" \
  "${HOME}/.hermes/profiles/drugtrace-planner/SOUL.md"
cp "${REPO_ROOT}/hermes/reviewer/SOUL.md" \
  "${HOME}/.hermes/profiles/drugtrace-reviewer/SOUL.md"

hermes --version
hermes profile show drugtrace-planner
hermes profile show drugtrace-reviewer

echo "Hermes profiles are ready. Configure their model/provider credentials with:"
echo "  hermes -p drugtrace-planner model"
echo "  hermes -p drugtrace-reviewer model"
