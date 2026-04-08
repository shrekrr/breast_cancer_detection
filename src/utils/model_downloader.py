"""
src/utils/model_downloader.py
─────────────────────────────────────────────────────────────────────────────
Auto-download best_model.pth from Hugging Face Hub if not present locally.
Used by Streamlit pages so the deployed app works without checking in .pth files.

Set HF_MODEL_REPO in .streamlit/secrets.toml (or Streamlit Cloud secrets):
    [model]
    hf_repo = "your-username/mammogram-model"
─────────────────────────────────────────────────────────────────────────────
"""

import os
import streamlit as st


# ── Default fallback repo — override via st.secrets or env var ────────────
_DEFAULT_REPO = os.environ.get("HF_MODEL_REPO", "")


def get_hf_repo() -> str:
    """
    Return the HF repo id from (in priority order):
      1. st.secrets["model"]["hf_repo"]
      2. HF_MODEL_REPO environment variable
      3. Empty string (no download possible)
    """
    try:
        return st.secrets["model"]["hf_repo"]
    except Exception:
        return _DEFAULT_REPO


def ensure_model_downloaded(ckpt_path: str = "checkpoints/best_model.pth") -> bool:
    """
    Download best_model.pth from Hugging Face Hub if it does not exist locally.

    Args:
        ckpt_path: Local path where the checkpoint should live.

    Returns:
        True  — file is present (already existed or just downloaded)
        False — file is missing and download was skipped/failed
    """
    if os.path.exists(ckpt_path):
        return True

    repo_id = get_hf_repo()
    if not repo_id:
        st.warning(
            "⚠️ **Model checkpoint not found.**  \n"
            "Set `[model] hf_repo` in Streamlit secrets or the "
            "`HF_MODEL_REPO` environment variable to enable auto-download."
        )
        return False

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        st.error("❌ `huggingface_hub` is not installed. Add it to requirements.txt.")
        return False

    os.makedirs(os.path.dirname(ckpt_path) or "checkpoints", exist_ok=True)

    with st.spinner(f"⬇️ Downloading model from `{repo_id}` (first run only, ~430 MB)…"):
        try:
            local_path = hf_hub_download(
                repo_id   = repo_id,
                filename  = "best_model.pth",
                local_dir = os.path.dirname(ckpt_path) or "checkpoints",
            )
            # hf_hub_download may put the file in a subfolder; move if needed
            if os.path.abspath(local_path) != os.path.abspath(ckpt_path):
                import shutil
                shutil.move(local_path, ckpt_path)

            st.success("✅ Model downloaded successfully.")
            return True

        except Exception as e:
            st.error(f"❌ Failed to download model from Hugging Face Hub: {e}")
            return False
