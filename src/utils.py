import os
import yaml
from pathlib import Path

def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for key in ["papers_dir", "processed_dir", "vector_db_dir", "models_dir"]:
        if key in config["paths"]:
            os.makedirs(config["paths"][key], exist_ok=True)
    return config
