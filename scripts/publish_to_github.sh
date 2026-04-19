#!/usr/bin/env bash
# After: gh auth login
# Creates https://github.com/<you>/claims-encounters-rag and pushes main.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! gh auth status >/dev/null 2>&1; then
  echo "Not logged in. Run: gh auth login"
  exit 1
fi

REPO_NAME="${GITHUB_REPO_NAME:-claims-encounters-rag}"
USER_LOGIN="$(gh api user -q .login)"

if git remote get-url origin >/dev/null 2>&1; then
  echo "Remote origin already set; pushing main..."
  git push -u origin main
  exit 0
fi

if gh repo view "${USER_LOGIN}/${REPO_NAME}" >/dev/null 2>&1; then
  echo "Repo already exists on GitHub; adding origin and pushing..."
  git remote add origin "https://github.com/${USER_LOGIN}/${REPO_NAME}.git"
  git push -u origin main
  exit 0
fi

echo "Creating github.com/${USER_LOGIN}/${REPO_NAME} and pushing..."
gh repo create "${REPO_NAME}" \
  --public \
  --source=. \
  --remote=origin \
  --push \
  --description "Hybrid semantic search & RAG for synthetic claims (Solr + Postgres/pgvector)"

echo "Done: https://github.com/${USER_LOGIN}/${REPO_NAME}"
