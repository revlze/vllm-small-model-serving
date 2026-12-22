"""Upload one checkpoint to a PUBLIC Hugging Face model repo and print the immutable revision.

Run on the pod after `hf auth login` (write token), with the server venv python:
  /workspace/speed-screen-cache/venv-server/bin/python upload_hf.py <checkpoint_dir> <user>/<repo>
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi


def main(folder, repo_id):
    folder = Path(folder)
    if not (folder / "model.safetensors").exists() and not list(folder.glob("model-*.safetensors")):
        raise SystemExit(f"{folder} has no safetensors weights")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    commit = api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model",
                               commit_message=f"upload {folder.name}",
                               ignore_patterns=["fit-checkpoint.json", "*.tmp"])
    print("repo:", repo_id)
    print("revision:", commit.oid)


if __name__ == "__main__":
    main(*sys.argv[1:3])
