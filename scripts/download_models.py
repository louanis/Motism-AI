import zipfile
import urllib.request
import os

MODEL_URL = "https://your-cloud-link/model_checkpoint_001999.zip"
DEST = "experiments/multi_agent_ppo/2026-01-01_02-37-37"

os.makedirs(DEST, exist_ok=True)

zip_path = "model.zip"
urllib.request.urlretrieve(MODEL_URL, zip_path)

with zipfile.ZipFile(zip_path, "r") as z:
    z.extractall(DEST)

os.remove(zip_path)

print("✅ Model downloaded and extracted")
