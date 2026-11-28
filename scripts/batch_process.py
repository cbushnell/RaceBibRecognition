#!/usr/bin/env python3
"""
Run bib recognition over several directories, one after another.

Cross-platform replacement for the old process_directories.ps1.

Any arguments not recognised here are forwarded to main.py unchanged.

Examples:
    uv run python scripts/batch_process.py photos/part_0 photos/part_1 \\
        --min-face-confidence 0.4 --min-bib-confidence 0.4 --bib-range 0-10000

    uv run python scripts/batch_process.py --dirs-file dirs.txt --overwrite-metadata
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN = REPO_ROOT / "main.py"
RULE = "-" * 40
BANNER = "=" * 40


def read_dirs_file(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Process multiple directories with main.py. Unrecognised options are passed through.",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("directories", nargs="*", help="Directories to process")
    parser.add_argument("--dirs-file", help="Text file with one directory per line (# comments allowed)")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop at the first failing directory")
    args, passthrough = parser.parse_known_args(argv)

    dirs = list(args.directories)
    if args.dirs_file:
        dirs += read_dirs_file(args.dirs_file)
    if not dirs:
        parser.error("no directories given (pass them as arguments or via --dirs-file)")
    return args, dirs, passthrough


def run(argv=None, command=None):
    """
    Args:
        argv: CLI args (default: sys.argv[1:])
        command: base command list to run per directory (default: [python, main.py])

    Returns:
        process exit code (0 if every directory succeeded)
    """
    args, dirs, passthrough = parse_args(argv)
    command = command or [sys.executable, str(MAIN)]

    print(BANNER)
    print("Bib Recognition Batch Processor")
    print(BANNER)
    print(f"Total directories to process: {len(dirs)}\n")

    results = {}
    for i, d in enumerate(dirs, 1):
        print(f"\n[{i}/{len(dirs)}] Processing: {d}")
        print(RULE)
        if not Path(d).is_dir():
            print(f"[WARNING] Directory not found: {d} -- skipping")
            results[d] = "missing"
            continue

        cmd = [*command, d, *passthrough]
        print(f"Command: {subprocess.list2cmdline(cmd)}\n", flush=True)
        code = subprocess.call(cmd)
        results[d] = code
        if code == 0:
            print(f"\n[SUCCESS] Completed processing: {d}")
        else:
            print(f"\n[ERROR] Failed to process: {d} (exit code: {code})")
            if args.stop_on_error:
                break
        print(RULE)

    ok = sum(1 for r in results.values() if r == 0)
    failed = [d for d, r in results.items() if r != 0]
    print(f"\n{BANNER}\nBatch Processing Complete!\n{BANNER}")
    print(f"Succeeded: {ok}/{len(dirs)}")
    for d in failed:
        print(f"  - {d}: {results[d]}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(run())
