# GPU smoke of the submission (user-run, 2026-11-19)

Pod: RTX 5070 Ti, Ryzen 9 7950X. Files: prepare.sh, serve.sh, pyproject.toml,
uv.lock, submission.yaml, scripts/smoke_submission.py from the working tree (model
revlze/smollm2-135m-round07 @ 2882c0566c82c67114b0c83909221d9f2dc13348).

`bash prepare.sh` synced the locked env and fetched 7 files; `bash serve.sh` came up.

/v1/models: id "submission", root "revlze/smollm2-135m-round07", max_model_len 4096.
scripts/smoke_submission.py: "smoke check passed: model metadata and streaming chat endpoint".
