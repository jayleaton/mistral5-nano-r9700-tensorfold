#!/usr/bin/env python3
"""Credential-free child process launcher for diagnostic and hygiene scripts (Apache-2.0, stdlib only)."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping

SHELL_STARTUP_NAMES = frozenset({"BASH_ENV", "ENV", "PROMPT_COMMAND", "SHELLOPTS", "BASHOPTS", "PS4"})
SECRET_WORDS = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "authorization",
        "auth",
        "bearer",
        "credential",
        "credentials",
        "cookie",
    }
)
POINTER_WORDS = frozenset({"file", "path", "dir"})
DIAGNOSTIC_WORDS = frozenset({"error", "exception"})
POINTER_NAMES = frozenset({"SSH_AUTH_SOCK"})

TOKEN_PATTERNS = (
    ("OpenAI / Anthropic key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)
PEM_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")


def secret_name(name: str) -> bool:
    """Return True when an environment variable name denotes a credential."""
    if name in POINTER_NAMES or re.fullmatch(r"(?:bytes|bits)_(?:a|per)_token", name, re.IGNORECASE):
        return False
    parts = [p.lower() for p in re.split(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])", name.lstrip("-")) if p]
    return bool(parts) and parts[-1] not in (POINTER_WORDS | DIAGNOSTIC_WORDS) and any(p in SECRET_WORDS for p in parts)


def looks_like_secret_value(value: str) -> bool:
    if PEM_BEGIN.search(value):
        return True
    return any(pattern.search(value) for _, pattern in TOKEN_PATTERNS)


def child_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of `env` stripped of credential variables, shell startup hooks, and token values."""
    source = dict(os.environ if env is None else env)
    clean: dict[str, str] = {}
    for name, value in source.items():
        if name in SHELL_STARTUP_NAMES or name.startswith("BASH_FUNC_") or secret_name(name):
            continue
        if looks_like_secret_value(str(value)):
            continue
        clean[name] = value
    return clean


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--command"]:
        args = args[1:]
    if not args:
        print("usage: safe_exec.py --command CMD [ARG...]", file=sys.stderr)
        return 2
    env = child_environment()
    env["TF_SAFE_EXEC_PARENT"] = str(os.getppid())
    os.execvpe(args[0], args, env)
    return 127


if __name__ == "__main__":
    raise SystemExit(main())
