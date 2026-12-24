"""Pinned local evaluation models. Only --download contacts Hugging Face."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "weights" / "evaluation"
ECAPA = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
WHISPER = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
FILES = [
    ("speechbrain/spkrec-ecapa-voxceleb", ECAPA, ("embedding_model.ckpt",)),
    ("Systran/faster-whisper-base.en", WHISPER, ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")),
]


def ready():
    return all((MODELS / name).is_file() for _, _, names in FILES for name in names)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", required=True)
    parser.parse_args()
    from huggingface_hub import hf_hub_download
    for repo, revision, files in FILES:
        for filename in files:
            print("Downloading", filename, flush=True)
            hf_hub_download(repo, filename, revision=revision, local_dir=MODELS)
