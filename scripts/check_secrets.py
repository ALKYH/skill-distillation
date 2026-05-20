from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".css",
    ".env",
    ".example",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".jsonl",
    ".md",
    ".ps1",
    ".py",
    ".sh",
    ".toml",
    ".ts",
    ".tsv",
    ".txt",
    ".xml",
    ".xsd",
    ".yaml",
    ".yml",
}

PLACEHOLDER_VALUES = {
    "",
    "...",
    "<api-key>",
    "<api_key>",
    "<key>",
    "<secret>",
    "<token>",
    "api_key",
    "changeme",
    "dummy",
    "example",
    "fake",
    "none",
    "null",
    "placeholder",
    "redacted",
    "test",
    "todo",
    "xxx",
    "your_api_key",
    "your_api_key_here",
    "your-key-here",
    "your-token-here",
}

EXAMPLE_VALUES = {
    "mypassword",
    "password",
    "secret123",
}

HIGH_CONFIDENCE_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{24,}"),
]

ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|secret|token|password|access[_-]?key|private[_-]?key)\b\s*[:=]\s*[\"']?([^\"'\s#]+)"
)


def git_lines(args: list[str]) -> list[str]:
    result = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def candidate_files(staged: bool) -> list[Path]:
    if staged:
        names = git_lines(["diff", "--cached", "--name-only", "--diff-filter=ACMR"])
    else:
        names = git_lines(["ls-files", "--cached", "--others", "--exclude-standard"])
    return [Path(name) for name in names]


def is_text_candidate(path: Path) -> bool:
    if path.name.startswith(".env"):
        return True
    if path.name in {".gitignore", ".gitattributes"}:
        return True
    return path.suffix.lower() in TEXT_SUFFIXES


def is_placeholder(value: str) -> bool:
    clean = value.strip().strip("\"'").strip()
    lower = clean.lower()
    if lower in PLACEHOLDER_VALUES or lower in EXAMPLE_VALUES:
        return True
    if lower.startswith(("<", "${", "$env:", "%")):
        return True
    if "your" in lower and any(word in lower for word in ("key", "token", "secret", "password")):
        return True
    return False


def looks_like_real_secret(value: str) -> bool:
    clean = value.strip().strip("\"'").strip()
    if is_placeholder(clean):
        return False
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", clean):
        return False
    if clean.startswith(("os.environ", "self.", "cls.", "args.", "config.", "env:")):
        return False
    if len(clean) < 12:
        return False
    return bool(re.search(r"[A-Za-z]", clean) and re.search(r"[0-9]", clean))


def scan_file(path: Path) -> list[str]:
    if not path.exists() or not path.is_file() or not is_text_candidate(path):
        return []
    if path.stat().st_size > 2_000_000:
        return []

    text = path.read_text(encoding="utf-8", errors="replace")
    findings: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for pattern in HIGH_CONFIDENCE_PATTERNS:
            if pattern.search(line):
                findings.append(f"{path}:{line_number}: high-confidence secret-like token")
        for match in ASSIGNMENT_PATTERN.finditer(line):
            value = match.group(2)
            if looks_like_real_secret(value):
                findings.append(f"{path}:{line_number}: possible secret assignment `{match.group(1)}`")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan git candidate files for obvious secrets.")
    parser.add_argument("--staged", action="store_true", help="Scan only staged files.")
    args = parser.parse_args()

    findings: list[str] = []
    for path in candidate_files(staged=args.staged):
        findings.extend(scan_file(path))

    if findings:
        print("Secret scan failed. Review or redact these lines before committing:", file=sys.stderr)
        for item in findings:
            print(f"  {item}", file=sys.stderr)
        return 1

    print("Secret scan passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
