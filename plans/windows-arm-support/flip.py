#!/usr/bin/env python3
"""Surgically flip "passes" fields in feature_list.json (run with `uv run`).

Usage: uv run plans/windows-arm-support/flip.py <index> [<index> ...]

Only the "passes": false -> true text of the named entries is rewritten; the file
is otherwise byte-identical (CRLF, indent, order preserved). Verifies afterwards
via a JSON diff that exactly the intended entries changed and nothing else.
"""
import json
import re
import sys

PATH = "plans/windows-arm-support/feature_list.json"


def main() -> int:
    indices = [int(a) for a in sys.argv[1:]]
    if not indices:
        print("usage: flip.py <index> [<index> ...]")
        return 2

    with open(PATH, encoding="utf-8", newline="") as f:
        text = f.read()
    features = json.loads(text)

    todo = []
    for i in indices:
        if features[i]["passes"]:
            print(f"[{i}] already passing, skipped: {features[i]['description'][:80]}")
            continue
        todo.append(i)

    for i in todo:
        desc = features[i]["description"]
        needle = json.dumps(desc, ensure_ascii=False)
        start = text.find(f'"description": {needle}')
        if start == -1:
            print(f"[{i}] DESCRIPTION NOT FOUND: {desc[:80]}")
            return 1
        m = re.search(r'"passes": false', text[start:])
        if not m:
            print(f"[{i}] no '\"passes\": false' after description: {desc[:80]}")
            return 1
        pos = start + m.start()
        text = text[:pos] + '"passes": true' + text[pos + len('"passes": false') :]
        print(f"[{i}] flipped: {desc[:80]}")

    with open(PATH, "w", encoding="utf-8", newline="") as f:
        f.write(text)

    # Verify: JSON still parses, only the intended entries changed, passes-only.
    with open(PATH, encoding="utf-8", newline="") as f:
        new_features = json.loads(f.read())
    assert len(new_features) == len(features), "entry count changed!"
    changed = [i for i, (a, b) in enumerate(zip(features, new_features)) if a != b]
    unexpected = [i for i in changed if i not in todo]
    for i in changed:
        a, b = features[i], new_features[i]
        diff_keys = [k for k in a if a[k] != b[k]]
        assert diff_keys == ["passes"] and b["passes"] is True, (
            f"entry {i} changed beyond passes: {diff_keys}"
        )
    if unexpected:
        print(f"UNEXPECTED changes in entries {unexpected}")
        return 1
    print(f"OK: flipped {len(todo)} entries, verified passes-only diff")
    return 0


if __name__ == "__main__":
    sys.exit(main())
