"""Check that no file outside this folder was added, removed or changed since step 0.

Compares the current (path, size, mtime) of every file under ~/tinyml, except this folder,
with logs/baseline_manifest_before.tsv (taken at the start). Writes logs/untouched_check.txt.
Usage: verify_untouched.py
"""
import os

from caba_config import TINYML, WORK


def snapshot():
    out = {}
    for root, dirs, files in os.walk(TINYML):
        if os.path.abspath(root) == str(TINYML):
            dirs[:] = [d for d in dirs if d != WORK.name]
        for name in dirs + files:
            path = os.path.join(root, name)
            st = os.lstat(path)
            rel = "./" + os.path.relpath(path, TINYML)
            out[rel] = (st.st_size, st.st_mtime)
    return out


def main():
    before = {}
    with open(WORK / "logs" / "baseline_manifest_before.tsv") as f:
        for line in f:
            path, size, mtime = line.rstrip("\n").split("\t")
            if path in (".", f"./{WORK.name}"):
                continue
            before[path] = (int(size), float(mtime))
    now = snapshot()
    added = sorted(set(now) - set(before))
    removed = sorted(set(before) - set(now))
    changed = sorted(p for p in set(now) & set(before)
                     if now[p][0] != before[p][0] or abs(now[p][1] - before[p][1]) > 1e-3
                     and not os.path.isdir(TINYML / p[2:]))
    lines = [f"files/folders outside {WORK.name}: {len(before)} at start, {len(now)} now",
             f"added: {len(added)}", *[f"  + {p}" for p in added],
             f"removed: {len(removed)}", *[f"  - {p}" for p in removed],
             f"changed (size or modification time; folders ignored): {len(changed)}",
             *[f"  * {p}" for p in changed]]
    verdict = "UNTOUCHED" if not (added or removed or changed) else "DIFFERENCES FOUND"
    lines.append(f"verdict: {verdict}")
    (WORK / "logs" / "untouched_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
