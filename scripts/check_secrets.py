#!/usr/bin/env python3
"""Fail on credentials in tracked/untracked files or git history (Apache-2.0, stdlib only).

Usage:
  check_secrets.py               scan tracked and non-ignored untracked files
  check_secrets.py PATH...       scan explicit files or directories
  check_secrets.py --history [RANGE]
                                 scan added lines and commit messages in git history

Findings mask values to their first four characters; secrets are never printed.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safe_exec import PEM_BEGIN, TOKEN_PATTERNS, child_environment

ROOT = Path(__file__).resolve().parents[1]
ALLOW = Path(__file__).resolve().with_name("check-secrets-allow.txt")
NAMES = (
    r"api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|secret[_-]?key|client[_-]?secret"
    r"|(?:hf|github|gh|slack|openai|anthropic)[_-]?(?:token|key)|password|passwd|secret|token"
)
PATTERNS = (
    *TOKEN_PATTERNS,
    ("PEM private key", PEM_BEGIN),
    ("Bearer token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}")),
    (
        "credential assignment",
        re.compile(r"""(?i)(?<![A-Za-z0-9_-])(?:""" + NAMES + r""")["']?\s*[:=]\s*(["'])([^"'\s]{6,})\1"""),
    ),
)
PLACEHOLDER = re.compile(
    r"(?i)^(?:[<${%].*|x{4,}|\*{4,}|\.{3,}.*|changeme|change[-_]me|your[-_].*|.*example.*"
    r"|dummy.*|fake.*|placeholder.*|redacted|test[-_].*|none|null)$"
)


def allowlist(path: Path = ALLOW) -> list[tuple[re.Pattern[str], str]]:
    rules: list[tuple[re.Pattern[str], str]] = []
    if not path.exists():
        return rules
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            regex, _, glob = line.partition("\t")
            rules.append((re.compile(regex), glob.strip()))
    return rules


def mask(value: str) -> str:
    return f"{value[:4]}...({len(value)} chars)"


def findings(text: str, where: str, rules: list[tuple[re.Pattern[str], str]]):
    if not any(pattern.search(text) for _, pattern in PATTERNS):
        return
    for lineno, line in enumerate(text.splitlines(), 1):
        for kind, pattern in PATTERNS:
            for match in pattern.finditer(line):
                if kind == "credential assignment" and PLACEHOLDER.match(match[2]):
                    continue
                if any(r.search(match[0]) and (not glob or fnmatch.fnmatch(where, glob)) for r, glob in rules):
                    continue
                yield (
                    f"{where}:{lineno}",
                    kind,
                    mask(match[2] if kind == "credential assignment" else match[0]),
                )


def tree_files(paths: list[str]) -> list[tuple[Path, str]]:
    if paths:
        out: list[tuple[Path, str]] = []
        for raw in paths:
            p = Path(raw)
            if p.is_dir():
                out.extend((f, str(f)) for f in sorted(p.rglob("*")) if f.is_file())
            else:
                out.append((p, str(p)))
        return out
    names = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=ROOT,
        env=child_environment(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [(ROOT / n, n) for n in names if (ROOT / n).is_file()]


def scan_tree(paths: list[str], rules: list[tuple[re.Pattern[str], str]]) -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for path, name in tree_files(paths):
        if path.resolve() == ALLOW.resolve():
            continue
        data = path.read_bytes()
        if b"\0" not in data[:8192]:
            found.extend(findings(data.decode("utf-8", "replace"), name, rules))
    return found


def scan_history(rules: list[tuple[re.Pattern[str], str]], revisions: str = "--all") -> list[tuple[str, str, str]]:
    res = subprocess.run(
        ["git", "log", revisions, "-p", "--no-color", "--no-ext-diff", "--format=%x00commit %h%n%B", "--", "."],
        cwd=ROOT,
        env=child_environment(),
        capture_output=True,
        check=True,
    )
    found: list[tuple[str, str, str]] = []
    commit, path = "?", "?"
    allow_rel = ALLOW.relative_to(ROOT).as_posix()
    for raw in res.stdout.decode("utf-8", "replace").splitlines():
        if raw.startswith("\0commit "):
            commit, path = raw.split()[1], "(message)"
        elif raw.startswith("diff --git "):
            path = "?"
        elif raw.startswith("+++ "):
            path = raw[6:] if raw.startswith("+++ b/") else raw[4:]
        elif path == allow_rel:
            continue
        elif path == "(message)" or (raw.startswith("+") and not raw.startswith("+++")):
            line = raw if path == "(message)" else raw[1:]
            found.extend((f"{commit} {path}", kind, masked) for _, kind, masked in findings(line, path, rules))
    return sorted(set(found))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if any(a in ("-h", "--help") for a in args):
        print(__doc__)
        return 0
    rules = allowlist()
    if args[:1] == ["--history"] and len(args) <= 2:
        if len(args) == 2 and args[1].startswith("-") and args[1] != "--all":
            print("check_secrets: --history takes a revision range", file=sys.stderr)
            return 2
        found = scan_history(rules, args[1] if len(args) == 2 else "--all")
    else:
        found = scan_tree(args, rules)
    for where, kind, masked in found:
        print(f"{where}: {kind}: {masked}")
    if found:
        sys.stdout.flush()
        print(f"check_secrets: {len(found)} credential finding(s); values masked above", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
