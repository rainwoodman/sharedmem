#!/usr/bin/env python3
"""TLC model-checking, action-coverage, and spec-freshness verifier for sharedmem.

Usage:
    python3 tla/check.py                     # Run freshness check + all TLC models + coverage check
    python3 tla/check.py --freshness-only    # Verify Python-to-TLA+ AST freshness only (no Java needed)
    python3 tla/check.py --update-freshness  # Refresh AST digests in tla/freshness.json after spec review
    python3 tla/check.py --download          # Download pinned tla2tools.jar if missing, then run checks
    python3 tla/check.py --summary-md PATH   # Append a Markdown report (e.g., $GITHUB_STEP_SUMMARY)
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TLA_DIR = REPO_ROOT / "tla"
SPEC_FILE = TLA_DIR / "MapReduce.tla"
FRESHNESS_FILE = TLA_DIR / "freshness.json"

# Pinned TLA+ Tools release for reproducible local & CI verification
TLA_VERSION = "v1.8.0"
TLA_JAR_URL = f"https://github.com/tlaplus/tlaplus/releases/download/{TLA_VERSION}/tla2tools.jar"
TLA_JAR_SHA256 = "b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7"
DEFAULT_CACHE_JAR = Path.home() / ".cache" / "tlaplus" / "tla2tools.jar"

# Model configurations and actions intentionally disabled by each config's CONSTANTS
MODEL_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "MapReduceProcess",
        "cfg": "MapReduceProcess.cfg",
        "disabled_actions": {"WorkerOrdEnter", "WorkerOrdExit"},
    },
    {
        "name": "MapReduceThread",
        "cfg": "MapReduceThread.cfg",
        "disabled_actions": {
            "ErrorQueueFlush",
            "WorkerOrdEnter",
            "WorkerOrdExit",
            "WorkerSigKill",
        },
    },
    {
        "name": "MapReduceProcessOrdered",
        "cfg": "MapReduceProcessOrdered.cfg",
        "disabled_actions": set(),
    },
    {
        "name": "MapReduceThreadOrdered",
        "cfg": "MapReduceThreadOrdered.cfg",
        "disabled_actions": {"ErrorQueueFlush", "WorkerSigKill"},
    },
]

ACTION_COV_RE = re.compile(
    r"^<(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+line\s+\d+,\s+col\s+\d+\s+to\s+line\s+\d+,\s+col\s+\d+\s+of\s+module\s+(?P<mod>[A-Za-z0-9_]+)>:\s*(?P<distinct>\d+):(?P<total>\d+)\s*$"
)
STATES_RE = re.compile(
    r"(?P<generated>\d+)\s+states generated,\s+(?P<distinct>\d+)\s+distinct states found,\s+(?P<left>\d+)\s+states left on queue\."
)
DEPTH_RE = re.compile(r"The depth of the complete state graph search is (?P<depth>\d+)\.")
FINISHED_RE = re.compile(r"Finished in (?P<elapsed>\S+) at")


def _strip_docstrings(node: ast.AST) -> ast.AST:
    """Return a deep copy of an AST node with all docstrings removed."""
    cloned = copy.deepcopy(node)
    for sub in ast.walk(cloned):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(sub, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body.pop(0)
                if not body:
                    body.append(ast.Pass())
    return cloned


def compute_python_symbol_digests(py_path: Path) -> dict[str, str]:
    """Compute docstring-insensitive normalized AST SHA-256 digests for all top-level and class methods."""
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    digests: dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            normalized = ast.unparse(_strip_docstrings(node))
            digests[node.name] = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualname = f"{node.name}.{item.name}"
                    normalized = ast.unparse(_strip_docstrings(item))
                    digests[qualname] = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return digests


def parse_tla_definitions_and_next_actions(spec_path: Path) -> tuple[set[str], set[str]]:
    """Extract defined operator names and actions referenced in Next from a TLA+ spec."""
    text = spec_path.read_text(encoding="utf-8")
    defined = set(re.findall(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\([^)]*\))?\s*==", text, re.MULTILINE))

    next_match = re.search(r"^Next\s*==\s*(.*?)(?=^[A-Za-z_][A-Za-z0-9_]*\s*==|\Z)", text, re.MULTILINE | re.DOTALL)
    if not next_match:
        raise RuntimeError(f"Could not find Next == definition in {spec_path}")
    next_body = next_match.group(1)
    # Match action invocations like `\/ ActionName` or `\/ ActionName(w)`
    next_actions = set(re.findall(r"\\/\s+([A-Za-z_][A-Za-z0-9_]*)\b", next_body))
    return defined, next_actions


def check_freshness(update: bool = False) -> tuple[bool, list[str], set[str]]:
    """Verify (or update) AST-based freshness between sharedmem.py and tla/MapReduce.tla."""
    manifest = json.loads(FRESHNESS_FILE.read_text(encoding="utf-8"))
    source_rel = manifest["source_file"]
    source_path = REPO_ROOT / source_rel
    py_digests = compute_python_symbol_digests(source_path)
    tla_defs, next_actions = parse_tla_definitions_and_next_actions(SPEC_FILE)

    errors: list[str] = []
    mapped_tla_actions: set[str] = set()
    changed_symbols: list[tuple[str, list[str]]] = []

    for sym, entry in manifest["symbols"].items():
        if sym not in py_digests:
            errors.append(f"Mapped Python symbol missing from {source_rel}: {sym}")
            continue
        actual_sha = py_digests[sym]
        expected_sha = entry.get("ast_sha256", "")
        tla_actions = entry.get("tla_actions", [])
        mapped_tla_actions.update(tla_actions)

        for act in tla_actions:
            if act not in tla_defs:
                errors.append(f"Symbol {sym} references unknown TLA+ definition '{act}' in {SPEC_FILE.name}")

        if actual_sha != expected_sha:
            if update:
                entry["ast_sha256"] = actual_sha
            else:
                changed_symbols.append((sym, tla_actions))

    env_actions = set(manifest.get("environment_actions", []))
    for act in env_actions:
        if act not in tla_defs:
            errors.append(f"environment_actions references unknown TLA+ definition '{act}'")

    unmapped_next = sorted(next_actions - mapped_tla_actions - env_actions)
    if unmapped_next:
        errors.append(
            f"Unmapped Next actions in {SPEC_FILE.name} (add to {FRESHNESS_FILE.name}): {', '.join(unmapped_next)}"
        )

    if update:
        if errors:
            return False, errors, next_actions
        FRESHNESS_FILE.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {FRESHNESS_FILE.relative_to(REPO_ROOT)} ({len(manifest['symbols'])} symbols).")
        return True, [], next_actions

    for sym, tla_actions in changed_symbols:
        errors.append(
            f"STALE SPEC: {source_rel}::{sym} changed since last TLA+ verification "
            f"(review TLA+ actions: {', '.join(tla_actions)}; then run `python3 tla/check.py --update-freshness`)."
        )

    return len(errors) == 0, errors, next_actions


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_tla_jar(explicit_path: str | None, allow_download: bool) -> Path:
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_jar = os.environ.get("TLA2TOOLS_JAR")
    if env_jar:
        candidates.append(Path(env_jar))
    candidates.append(DEFAULT_CACHE_JAR)

    for cand in candidates:
        if cand.is_file():
            return cand

    if not allow_download:
        raise FileNotFoundError(
            f"tla2tools.jar not found (checked {', '.join(str(c) for c in candidates)}). "
            f"Pass --download or set TLA2TOOLS_JAR."
        )

    target = Path(explicit_path) if explicit_path else DEFAULT_CACHE_JAR
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".jar.tmp")
    print(f"Downloading tla2tools.jar ({TLA_VERSION}) to {target} ...")
    urllib.request.urlretrieve(TLA_JAR_URL, tmp)
    digest = sha256_file(tmp)
    if digest != TLA_JAR_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {TLA_JAR_URL}: expected {TLA_JAR_SHA256}, got {digest}"
        )
    tmp.replace(target)
    return target


def run_tlc_config(
    jar: Path,
    cfg_entry: dict[str, Any],
    next_actions: set[str],
    workers: str,
) -> dict[str, Any]:
    cfg_path = TLA_DIR / cfg_entry["cfg"]
    cmd = [
        "java",
        "-XX:+UseParallelGC",
        "-cp",
        str(jar),
        "tlc2.TLC",
        "-workers",
        workers,
        "-cleanup",
        "-coverage",
        "1",
        "-config",
        str(cfg_path),
        str(SPEC_FILE),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(TLA_DIR),
        capture_output=True,
        text=True,
    )
    output = proc.stdout + "\n" + proc.stderr

    action_hits: dict[str, tuple[int, int]] = {}
    for line in output.splitlines():
        m = ACTION_COV_RE.match(line.strip())
        if m and m.group("mod") == SPEC_FILE.stem:
            action_hits[m.group("name")] = (int(m.group("distinct")), int(m.group("total")))

    states_m = STATES_RE.search(output)
    depth_m = DEPTH_RE.search(output)
    fin_m = FINISHED_RE.search(output)
    no_error = "Model checking completed. No error has been found." in output

    disabled = set(cfg_entry["disabled_actions"])
    expected_enabled = sorted(next_actions - disabled)
    zero_hit_actions = [
        act for act in expected_enabled if action_hits.get(act, (0, 0))[1] == 0
    ]

    ok = proc.returncode == 0 and no_error and not zero_hit_actions
    return {
        "name": cfg_entry["name"],
        "cfg": cfg_entry["cfg"],
        "ok": ok,
        "returncode": proc.returncode,
        "no_error": no_error,
        "generated": int(states_m.group("generated")) if states_m else 0,
        "distinct": int(states_m.group("distinct")) if states_m else 0,
        "depth": int(depth_m.group("depth")) if depth_m else 0,
        "elapsed": fin_m.group("elapsed") if fin_m else "?",
        "action_hits": action_hits,
        "expected_enabled": expected_enabled,
        "zero_hit_actions": zero_hit_actions,
        "output": output,
    }


def format_markdown_summary(
    freshness_ok: bool,
    freshness_errors: list[str],
    results: list[dict[str, Any]],
    next_actions: set[str],
    aggregate_hits: dict[str, int],
) -> str:
    lines: list[str] = ["## TLA+ Verification Summary", ""]
    lines.append(
        f"- **Spec freshness (`sharedmem/sharedmem.py` ↔ `tla/MapReduce.tla`):** "
        f"{'PASS' if freshness_ok else 'FAIL'}"
    )
    if freshness_errors:
        for err in freshness_errors:
            lines.append(f"  - {err}")

    if results:
        covered = sum(1 for a in next_actions if aggregate_hits.get(a, 0) > 0)
        lines.append(
            f"- **Aggregate TLC action coverage:** {covered}/{len(next_actions)} "
            f"({100.0 * covered / max(len(next_actions), 1):.1f}%)"
        )
        lines.append("")
        lines.append("| Config | Status | Generated States | Distinct States | Depth | Time | Action Coverage |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in results:
            enabled = len(r["expected_enabled"])
            hit = enabled - len(r["zero_hit_actions"])
            status = "PASS" if r["ok"] else "FAIL"
            lines.append(
                f"| `{r['cfg']}` | {status} | {r['generated']:,} | {r['distinct']:,} | "
                f"{r['depth']} | {r['elapsed']} | {hit}/{enabled} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TLA+ freshness, model checking, and action coverage checks.")
    parser.add_argument("--tla2tools", help="Path to tla2tools.jar")
    parser.add_argument("--download", action="store_true", help=f"Download pinned tla2tools.jar ({TLA_VERSION}) if missing")
    parser.add_argument("--freshness-only", action="store_true", help="Only run AST-based freshness verification")
    parser.add_argument("--tlc-only", action="store_true", help="Only run TLC model checking and action coverage")
    parser.add_argument("--update-freshness", action="store_true", help="Update AST hashes in tla/freshness.json")
    parser.add_argument("--workers", default="auto", help="TLC -workers value (default: auto)")
    parser.add_argument("--summary-md", help="Write/append Markdown summary to this path")
    args = parser.parse_args()

    if args.update_freshness:
        ok, errs, _ = check_freshness(update=True)
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 0 if ok else 1

    freshness_ok = True
    freshness_errors: list[str] = []
    _, next_actions = parse_tla_definitions_and_next_actions(SPEC_FILE)

    if not args.tlc_only:
        freshness_ok, freshness_errors, next_actions = check_freshness(update=False)
        if freshness_ok:
            print("Freshness check: PASS (all mapped Python protocol symbols match tla/freshness.json)")
        else:
            print("Freshness check: FAIL", file=sys.stderr)
            for e in freshness_errors:
                print(f"  - {e}", file=sys.stderr)

    results: list[dict[str, Any]] = []
    aggregate_hits: dict[str, int] = {a: 0 for a in next_actions}
    tlc_ok = True

    if not args.freshness_only:
        if shutil.which("java") is None:
            print("ERROR: 'java' not found on PATH; Java is required to run TLC.", file=sys.stderr)
            return 1
        jar = resolve_tla_jar(args.tla2tools, allow_download=args.download)
        print(f"Running TLC using {jar} ...", flush=True)
        for cfg_entry in MODEL_CONFIGS:
            res = run_tlc_config(jar, cfg_entry, next_actions, workers=args.workers)
            results.append(res)
            for act, (_, total) in res["action_hits"].items():
                if act in aggregate_hits:
                    aggregate_hits[act] += total
            enabled = len(res["expected_enabled"])
            hit = enabled - len(res["zero_hit_actions"])
            status = "PASS" if res["ok"] else "FAIL"
            print(
                f"  [{status}] {res['cfg']:28s}  "
                f"generated={res['generated']:>8,}  distinct={res['distinct']:>7,}  "
                f"depth={res['depth']:>2}  time={res['elapsed']:>4s}  "
                f"actions={hit}/{enabled}",
                flush=True,
            )
            if not res["ok"]:
                tlc_ok = False
                if res["zero_hit_actions"]:
                    print(
                        f"    Zero-hit expected actions: {', '.join(res['zero_hit_actions'])}",
                        file=sys.stderr,
                    )
                if not res["no_error"]:
                    print("    TLC reported an error (tail of output):", file=sys.stderr)
                    for line in res["output"].splitlines()[-30:]:
                        print(f"      {line}", file=sys.stderr)

        uncovered = sorted(a for a, c in aggregate_hits.items() if c == 0)
        if uncovered:
            tlc_ok = False
            print(
                f"Aggregate action coverage FAIL: uncovered actions: {', '.join(uncovered)}",
                file=sys.stderr,
            )
        else:
            print(
                f"Aggregate action coverage: PASS ({len(next_actions)}/{len(next_actions)} "
                f"actions in Next exercised across suite)"
            )

    if args.summary_md:
        md = format_markdown_summary(freshness_ok, freshness_errors, results, next_actions, aggregate_hits)
        with open(args.summary_md, "a", encoding="utf-8") as f:
            f.write(md)

    return 0 if (freshness_ok and tlc_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
