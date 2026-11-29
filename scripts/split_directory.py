#!/usr/bin/env python3
"""
Split a directory of photos into subdirectories of N files, re-split existing
subdirectories into a new size, or combine them back.

Cross-platform replacement for the old split_directory.ps1.
Subdirectories are named <dirname>_0, <dirname>_1, ...

Examples:
    python scripts/split_directory.py split   photos --per 200
    python scripts/split_directory.py resplit photos --per 500 --yes
    python scripts/split_directory.py combine photos
    python scripts/split_directory.py split   photos --per 200 --ext "" --dry-run   # all files
"""

import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_EXTENSIONS = ".jpg,.jpeg,.png,.tif,.tiff"
PROGRESS_EVERY = 50


def parse_extensions(value):
    exts = [e.strip().lower() for e in value.split(",") if e.strip()]
    return {e if e.startswith(".") else f".{e}" for e in exts}


def list_files(directory, extensions):
    files = sorted(p for p in Path(directory).iterdir() if p.is_file() and not p.name.startswith("."))
    if extensions:
        files = [p for p in files if p.suffix.lower() in extensions]
    return files


def subdirectories(directory):
    """Photo subfolders; hidden ones such as the .bibcache detection cache are never touched."""
    return sorted(p for p in Path(directory).iterdir() if p.is_dir() and not p.name.startswith("."))


def confirm(message, assume_yes):
    if assume_yes:
        return True
    return input(f"{message} (y/n) ").strip().lower() == "y"


def _progress(moved, total):
    if moved % PROGRESS_EVERY == 0:
        print(f"[PROGRESS] Moved {moved}/{total} files ({moved / total * 100:.1f}%)")


def remove_empty_dirs(dirs, dry_run):
    removed = 0
    for d in dirs:
        if not d.exists():
            continue
        remaining = list(d.iterdir())
        if remaining:
            print(f"[WARNING] Subdirectory not empty, keeping: {d.name} ({len(remaining)} items remain)")
            continue
        if not dry_run:
            d.rmdir()
        print(f"[REMOVED] Deleted empty subdirectory: {d.name}")
        removed += 1
    return removed


def distribute(target, files, per, dry_run):
    """Move files into <target>/<name>_<i> buckets of size `per`. Returns {subdir: count}."""
    name = target.name
    counts = {}
    total = len(files)
    for idx, f in enumerate(files):
        sub = target / f"{name}_{idx // per}"
        if sub not in counts:
            if not dry_run:
                sub.mkdir(exist_ok=True)
            print(f"[CREATE] Subdirectory: {sub.name}")
            counts[sub] = 0
        dest = sub / f.name
        if dest.resolve() != f.resolve():
            if dest.exists():
                print(f"[WARNING] {dest} already exists -- skipping {f}")
                continue
            if not dry_run:
                shutil.move(str(f), str(dest))
        counts[sub] += 1
        _progress(idx + 1, total)
    return counts


def cmd_split(target, per, extensions, assume_yes, dry_run):
    files = list_files(target, extensions)
    return _split(target, files, per, assume_yes, dry_run, old_dirs=[])


def cmd_resplit(target, per, extensions, assume_yes, dry_run):
    old_dirs = subdirectories(target)
    if not old_dirs:
        print("[WARNING] No subdirectories found to re-split")
        return 0
    files = []
    for d in old_dirs:
        sub_files = list_files(d, extensions)
        print(f"  {d.name}: {len(sub_files)} files")
        files += sub_files
    return _split(target, files, per, assume_yes, dry_run, old_dirs=old_dirs)


def _split(target, files, per, assume_yes, dry_run, old_dirs):
    if not files:
        print("[WARNING] No files found to process")
        return 0
    n_sub = -(-len(files) // per)
    print(f"Total files: {len(files)}  |  per subdirectory: {per}  |  subdirectories: {n_sub}")
    if not confirm(f"Move {len(files)} files into {n_sub} subdirectories?", assume_yes):
        print("Operation cancelled.")
        return 0

    if old_dirs:
        # Stage through a temporary folder so new bucket names can reuse old ones safely.
        staging = target / ".resplit_staging"
        if not dry_run:
            staging.mkdir(exist_ok=True)
            staged = []
            for f in files:
                dest = staging / f.name
                if dest.exists():
                    print(f"[WARNING] Duplicate file name {f.name} -- leaving {f} in place")
                    continue
                shutil.move(str(f), str(dest))
                staged.append(dest)
            remove_empty_dirs(old_dirs, dry_run)
            files = staged

    counts = distribute(target, files, per, dry_run)

    if old_dirs and not dry_run:
        staging.rmdir()

    print("\nFile distribution:")
    for sub, c in counts.items():
        print(f"  {sub.name}: {c} files")
    print(f"\nDone. Moved {sum(counts.values())} files{' (dry run)' if dry_run else ''}.")
    return 0


def cmd_combine(target, extensions, assume_yes, dry_run):
    subs = subdirectories(target)
    if not subs:
        print("[WARNING] No subdirectories found to combine")
        return 0
    files = []
    for d in subs:
        sub_files = list_files(d, extensions)
        print(f"  {d.name}: {len(sub_files)} files")
        files += sub_files
    if not files:
        print("[WARNING] No files found in subdirectories")
        return 0
    if not confirm(f"Move {len(files)} files back into {target}? Empty subdirectories will be removed.",
                   assume_yes):
        print("Operation cancelled.")
        return 0

    moved = 0
    for f in files:
        dest = target / f.name
        if dest.exists():
            print(f"[WARNING] File already exists in target directory: {f.name} -- skipping")
            continue
        if not dry_run:
            shutil.move(str(f), str(dest))
        moved += 1
        _progress(moved, len(files))

    removed = remove_empty_dirs(subs, dry_run)
    print(f"\nDone. Moved {moved} files, removed {removed} subdirectories{' (dry run)' if dry_run else ''}.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["split", "resplit", "combine"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--per", type=int, default=200, help="Files per subdirectory (split/resplit; default 200)")
    parser.add_argument("--ext", default=DEFAULT_EXTENSIONS,
                        help=f'Comma-separated extensions to include (default "{DEFAULT_EXTENSIONS}"; "" = all files)')
    parser.add_argument("-y", "--yes", action="store_true", help="Do not ask for confirmation")
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen without moving files")
    args = parser.parse_args(argv)

    target = args.directory.resolve()
    if not target.is_dir():
        print(f"[ERROR] Target directory not found: {target}")
        return 1
    if args.per < 1:
        parser.error("--per must be >= 1")

    extensions = parse_extensions(args.ext)
    print(f"Mode: {args.mode.upper()}  |  Directory: {target}  |  "
          f"Filter: {', '.join(sorted(extensions)) if extensions else 'all files'}")

    if args.mode == "combine":
        return cmd_combine(target, extensions, args.yes, args.dry_run)
    fn = cmd_split if args.mode == "split" else cmd_resplit
    return fn(target, args.per, extensions, args.yes, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
