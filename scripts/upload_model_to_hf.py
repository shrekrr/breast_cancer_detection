"""
scripts/upload_model_to_hf.py
─────────────────────────────────────────────────────────────────────────────
One-time script to upload best_model.pth to Hugging Face Hub.

Usage:
    python scripts/upload_model_to_hf.py --repo YOUR_HF_USERNAME/mammogram-model

Requirements:
    pip install huggingface_hub
    huggingface-cli login   (or set HF_TOKEN env var)
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import os
from huggingface_hub import HfApi, create_repo

def upload(repo_id: str, ckpt_path: str):
    api = HfApi()

    print(f"Creating / verifying repo: {repo_id}")
    create_repo(repo_id, repo_type="model", exist_ok=True, private=False)

    print(f"Uploading {ckpt_path} → {repo_id}/best_model.pth  (this may take a few minutes for large files)")
    api.upload_file(
        path_or_fileobj = ckpt_path,
        path_in_repo    = "best_model.pth",
        repo_id         = repo_id,
        repo_type       = "model",
    )
    print(f"\n✅ Done! Model available at:")
    print(f"   https://huggingface.co/{repo_id}/resolve/main/best_model.pth")
    print(f"\nSet this in your app config:")
    print(f"   HF_MODEL_REPO = \"{repo_id}\"")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo",  required=True, help="HF repo id, e.g. shreyXXX/mammogram-model")
    parser.add_argument("--ckpt",  default="checkpoints/best_model.pth", help="Path to checkpoint")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        print(f"❌ Checkpoint not found: {args.ckpt}")
        raise SystemExit(1)

    upload(args.repo, args.ckpt)
