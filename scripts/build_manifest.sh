#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="${1:-${ROOT_DIR}/submission-repo}"

if [ ! -d "${REPO_DIR}" ]; then
  echo "[ERROR] Repository directory not found: ${REPO_DIR}" >&2
  exit 1
fi

echo "=== Pre-manifest Hygiene Checks on ${REPO_DIR} ==="
FAIL=0

# 1. Forbidden image/ directory
if [ -d "${REPO_DIR}/image" ]; then
  echo "[FAIL] Forbidden directory 'image/' found inside Wenyon repo!" >&2
  FAIL=1
fi

# 2. Forbidden symlinks
SYMLINKS="$(find "${REPO_DIR}" -type l || true)"
if [ -n "${SYMLINKS}" ]; then
  echo "[FAIL] Forbidden symlinks found inside Wenyon repo:" >&2
  echo "${SYMLINKS}" >&2
  FAIL=1
fi

# 3. Forbidden large archives (.tar / .tar.gz / .tgz / .zip)
ARCHIVES="$(find "${REPO_DIR}" -type f \( -name '*.tar' -o -name '*.tar.gz' -o -name '*.tgz' -o -name '*.zip' \) || true)"
if [ -n "${ARCHIVES}" ]; then
  echo "[FAIL] Forbidden archive files found inside Wenyon repo:" >&2
  echo "${ARCHIVES}" >&2
  FAIL=1
fi

# 4. CRLF check in shell scripts
while IFS= read -r shfile; do
  if LC_ALL=C grep -q $'\r' "${shfile}"; then
    echo "[FAIL] CRLF detected in ${shfile} — convert to LF!" >&2
    FAIL=1
  fi
done < <(find "${REPO_DIR}" -type f -name '*.sh')

# 5. Leak check for host paths or obvious secret tokens
LEAKS="$(grep -rnE 'C:\\Users\\|/home/[a-zA-Z0-9_-]+/|/mnt/[a-z]/|BOHR_ACCESS_KEY|BEGIN PRIVATE KEY|sk-[A-Za-z0-9]{20,}' "${REPO_DIR}" --exclude='manifest.sha256' 2>/dev/null || true)"
if [ -n "${LEAKS}" ]; then
  echo "[WARN] Potential host path or secret leak detected:" >&2
  echo "${LEAKS}" >&2
  FAIL=1
fi

# 6. Repo total size check
TOTAL_SIZE="$(du -sh "${REPO_DIR}" | awk '{print $1}')"
echo "[INFO] Total Wenyon repo size: ${TOTAL_SIZE} (should remain lightweight, tens of MB)"

if [ "${FAIL}" -ne 0 ]; then
  echo "[ABORT] Fix the hygiene errors above before generating manifest.sha256." >&2
  exit 1
fi

echo "=== Generating ${REPO_DIR}/manifest.sha256 ==="
(
  cd "${REPO_DIR}"
  FILES="$(find . -type f ! -name 'manifest.sha256' ! -name '.DS_Store' | LC_ALL=C sort | sed 's|^\./||')"
  if [ -z "${FILES}" ]; then
    echo "[ERROR] No files found in ${REPO_DIR}" >&2
    exit 1
  fi
  printf '%s\n' "${FILES}" | xargs -d '\n' sha256sum > manifest.sha256
  MANIFEST_HASH="$(sha256sum manifest.sha256 | awk '{print $1}')"
  echo "[OK] Generated manifest.sha256 ($(wc -l < manifest.sha256) files)"
  echo "[OK] Fill into submission.json -> \"manifest_sha256\": \"sha256:${MANIFEST_HASH}\""
)
