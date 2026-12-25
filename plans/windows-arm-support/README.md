# Windows on ARM64 — long-running contract

This folder is the contract for porting Vibe to native Windows on ARM64
(`aarch64-pc-windows-msvc`). It follows the longrunning-init/longrunning-code skill
structure, adapted to this existing repo (plan files live under `plans/` per AGENTS.md).

## Files

- `app_spec.txt` — the spec: goal, verified research, scope, verification strategy, done criteria
- `feature_list.json` — 207 end-to-end tests (55 passing as of session 3). **Append-only in
  spirit: never remove or edit entries; only flip `passes` to `true` with evidence.**
- `init.sh` — idempotent environment setup; run at the start of every session (prints port
  progress + the next unimplemented feature)
- `claude-progress.txt` — append-only progress log; every `passes: true` needs an evidence line here
- `flip.py` — surgical `passes` flipper (`uv run plans/windows-arm-support/flip.py <idx>...`);
  rewrites only the passes field and verifies a passes-only JSON diff
- `channel_mock_test.py` — local mock verification of the updater channel keys (feature 98)
- `windows-arm-support_001.py` — session-1 generator of feature_list.json (kept as documentation;
  re-running it would overwrite progress, so don't)
- `windows-arm-support_001.md` — session-1 research notes

## How to continue (next agent)

1. Load the **longrunning-code** skill and work from this folder.
2. Run `bash plans/windows-arm-support/init.sh` from the repo root.
3. Read `app_spec.txt` and the tail of `claude-progress.txt`.
4. Pick the highest-priority entry in `feature_list.json` with `"passes": false`
   (list order = priority; the ggml SPIKE gates everything).
5. Implement ONE feature, verify it with the steps in the entry, flip `passes`,
   append evidence to `claude-progress.txt`, commit.
6. Tags: `[ci-arm]` = runnable on a GitHub-hosted `windows-11-arm` runner;
   `[woa-device]` = needs a physical Windows-on-ARM device (or self-hosted ARM64 runner).
   Never mark a test passing without evidence.

Branch: `feature/windows-arm-support` (from `cohere-transcribe`, includes the native
Cohere Transcribe 2.0 engine).
