#!/usr/bin/env bash
# Scan this repository for private infrastructure details, paths, emails, and credentials
# before publishing.
#
#   scripts/check-public.sh             precise patterns; exit 1 on any finding
#   scripts/check-public.sh --broad     informational scan of secret/password/key mentions
#   scripts/check-public.sh --history [RANGE]
#                                       also verify commit author/committer emails and
#                                       historical diffs via scripts/check_secrets.py
{ set +x; } 2>/dev/null
check_public_dir="${BASH_SOURCE[0]%/*}"
[[ "$check_public_dir" != "${BASH_SOURCE[0]}" ]] || check_public_dir=.
if [[ "${TF_SAFE_EXEC_PARENT:-}" != "$PPID" ]]; then
    exec python3 "$check_public_dir/safe_exec.py" --command "$BASH" "${BASH_SOURCE[0]}" "$@"
fi
unset TF_SAFE_EXEC_PARENT
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2

SELF="scripts/check-public.sh"
LOCAL_LIST=".check-public.local"
ALLOWED_AUTHORS="${ALLOWED_AUTHORS:-58495321+jayleaton@users.noreply.github.com}"
ALLOWED_COMMITTERS="${ALLOWED_COMMITTERS:-$ALLOWED_AUTHORS noreply@github.com}"

PATTERNS=(
    'private IPv4 192.168/16|\b192\.168\.[0-9]{1,3}\.[0-9]{1,3}\b|'
    'private IPv4 10/8|\b10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b|'
    'private IPv4 172.16/12|\b172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}\b|'
    'CGNAT / Tailscale IPv4|\b100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}\b|'
    'Tailscale IPv6|fd7a:|'
    'Tailscale names|\.ts\.net\b|tailnet|tailscale|'
    'gmail address|[a-z0-9._%+-]+@gmail\.com|'
    'MAC address|\b([0-9a-f]{2}:){5}[0-9a-f]{2}\b|'
    'SSH public key|ssh-(ed25519|rsa|dss) AAAA|'
    'home directories|/home/[a-z0-9_-]+/|'
    'root home paths|(^|[^a-z0-9_.-])/root/|'
    'private hostnames|\b(dgx-?[0-9]{1,2}|node0[0-9]|dev-box|amd-ubuntu)\b|'
    'private workspace paths|spark-work/|\.cache/tf[0-9]+-port|~[/]ai/|\.prod-stack|'
    'agent tooling|\bt3[-_ ]?(code|gateway|agent)|agent-storage|claude[ -]code|'
    'GPU / board identifiers|\bGPU-[0-9a-f]{8}-[0-9a-f]{4}|\bMIG-[0-9a-f]{8}|'
)

if [[ -f "$LOCAL_LIST" ]]; then
    while IFS= read -r line; do
        [[ -z "${line//[[:space:]]/}" || "$line" == \#* ]] && continue
        re="${line%%$'\t'*}"
        skip=""
        [[ "$line" == *$'\t'* ]] && skip="${line#*$'\t'}"
        PATTERNS+=("local list ($LOCAL_LIST)|$re|$skip")
    done < "$LOCAL_LIST"
fi
if [[ -n "${CHECK_PUBLIC_EXTRA:-}" ]]; then
    PATTERNS+=("CHECK_PUBLIC_EXTRA|$CHECK_PUBLIC_EXTRA|")
fi

FILES=()
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    while IFS= read -r -d '' f; do
        case "$f" in "$SELF"|"$LOCAL_LIST") continue ;; esac
        [[ -f "$f" ]] && FILES+=("$f")
    done < <(git ls-files -z -co --exclude-standard 2>/dev/null)
else
    while IFS= read -r -d '' f; do
        f="${f#./}"
        case "$f" in "$SELF"|"$LOCAL_LIST"|.git/*|__pycache__/*|*/__pycache__/*|.pytest_cache/*) continue ;; esac
        [[ -f "$f" ]] && FILES+=("$f")
    done < <(find . -type f -not -path './.git/*' -not -path '*/__pycache__/*' -not -path './.pytest_cache/*' -print0)
fi

if [[ "${#FILES[@]}" -eq 0 ]]; then
    echo "check-public: no files to scan" >&2
    exit 2
fi

HOME_OK='/home/(user|you|<you>|<user>|ubuntu)/'
fail=0

for entry in "${PATTERNS[@]}"; do
    name="${entry%%|*}"
    rest="${entry#*|}"
    skip="${rest##*|}"
    re="${rest%|*}"
    scan_files=()
    for f in "${FILES[@]}"; do
        skipped=0
        if [[ -n "$skip" ]]; then
            read -ra globs <<< "$skip"
            for g in "${globs[@]}"; do
                # shellcheck disable=SC2053
                [[ "$f" == $g ]] && { skipped=1; break; }
            done
        fi
        [[ "$skipped" -eq 1 ]] || scan_files+=("$f")
    done
    hits=""
    if [[ "${#scan_files[@]}" -gt 0 ]]; then
        hits="$(grep -HnIiE -- "$re" "${scan_files[@]}" 2>/dev/null || true)"
    fi
    if [[ "$name" == "home directories" && -n "$hits" ]]; then
        hits="$(grep -viE "$HOME_OK" <<< "$hits" || true)"
    fi
    if [[ -n "$hits" ]]; then
        fail=1
        echo "== $name"
        cut -c1-220 <<< "$hits"
    fi
done

secrets="$(python3 scripts/check_secrets.py "${FILES[@]}" 2>&1)"
rc=$?
if [[ "$rc" -ne 0 ]]; then
    fail=1
    echo "== credentials (scripts/check_secrets.py)"
    echo "$secrets"
fi

author_filters=()
for a in $ALLOWED_AUTHORS; do
    author_filters+=(-e ":$a")
done
emails="$(grep -HnoIiE '[a-z0-9][a-z0-9._%+-]*@[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}' "${FILES[@]}" 2>/dev/null | \
    grep -viE '@(([a-z0-9-]+\.)*example(\.(com|org|net))?)$' | \
    grep -vF "${author_filters[@]}" | cut -c1-200 || true)"
if [[ -n "$emails" ]]; then
    fail=1
    echo "== e-mail addresses (not on allowlist)"
    echo "$emails"
fi

bad="$(printf '%s\n' "${FILES[@]}" | grep -E '\.(log|out|pem|key)$|(^|/)\.env$|^config/[^/]+\.env$|id_(rsa|ed25519)|^\.claude/' || true)"
if [[ -n "$bad" ]]; then
    fail=1
    echo "== files that should not be published"
    echo "$bad"
fi

if [[ "${1:-}" == "--history" ]]; then
    range="${2:---all}"
    commits="$(git rev-list "$range" 2>/dev/null)" || { echo "check-public: bad revision range $range" >&2; exit 2; }
    echo "== history ($range): $(wc -w <<< "$commits") commit(s)"
    bad_auth="$(git log "$range" --format='%h %ae %ce' | awk -v ok_a=" $ALLOWED_AUTHORS " -v ok_c=" $ALLOWED_COMMITTERS " 'index(ok_a, " " $2 " ") == 0 || index(ok_c, " " $3 " ") == 0')"
    if [[ -n "$bad_auth" ]]; then
        fail=1
        echo "== commits not authored / committed as one of: $ALLOWED_AUTHORS"
        echo "$bad_auth"
    fi
    hsecrets="$(python3 scripts/check_secrets.py --history "$range" 2>&1)"
    hrc=$?
    if [[ "$hrc" -ne 0 ]]; then
        fail=1
        echo "== history: credentials (scripts/check_secrets.py)"
        echo "$hsecrets"
    fi
fi

if [[ "${1:-}" == "--broad" ]]; then
    echo "== broad keyword list (manual review; informational)"
    for f in "${FILES[@]}"; do
        grep -HnIiE 'secret|password|api[_-]?key|bearer|authorization' "$f" 2>/dev/null || true
    done | cut -c1-200
fi

if [[ "$fail" -ne 0 ]]; then
    echo
    echo "check-public: FINDINGS above (${#FILES[@]} files scanned)"
    exit 1
fi

suffix=""
[[ -f "$LOCAL_LIST" ]] && suffix=", plus $LOCAL_LIST"
echo "check-public: clean (${#FILES[@]} files scanned${suffix})"
