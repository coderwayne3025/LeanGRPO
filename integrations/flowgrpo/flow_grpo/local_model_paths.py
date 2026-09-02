from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODELS_DIR = REPO_ROOT / "local_models"


def resolve_model_path(repo_id, local_dir_name):
    local_path = LOCAL_MODELS_DIR / local_dir_name
    if local_path.exists():
        return str(local_path)
    return repo_id
