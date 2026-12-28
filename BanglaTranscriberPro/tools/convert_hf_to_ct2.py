"""Convert a Hugging Face Transformers Whisper model to CTranslate2 INT8.

Example (Bengali):
  python tools/convert_hf_to_ct2.py \
      --model mozilla-ai/whisper-large-v3-turbo-bn \
      --output "%LOCALAPPDATA%/BanglaTranscriberPro/models/bn"

Example (pre-quantized English model from the upstream Transformers repo):
  python tools/convert_hf_to_ct2.py \
      --model openai/whisper-large-v3-turbo \
      --output "%LOCALAPPDATA%/BanglaTranscriberPro/models/en"

Requires requirements-conversion.txt and internet access. Conversion should be
performed on a build workstation, not on an 8 GB customer laptop.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mozilla-ai/whisper-large-v3-turbo-bn")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quantization", default="int8", choices=("int8", "int8_float16", "float16", "float32"))
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    converter = shutil.which("ct2-transformers-converter")
    if not converter:
        print("ct2-transformers-converter not found. Install requirements-conversion.txt first.", file=sys.stderr)
        return 2

    source = Path(args.model).expanduser()
    if not source.is_dir():
        source_name = str(args.model)
        try:
            source = Path(snapshot_download(repo_id=source_name, revision=args.revision))
        except Exception as exc:
            print(f"Could not download source model '{source_name}': {exc}", file=sys.stderr)
            return 3

    # Some Whisper fine-tunes (including Mozilla.ai's Bengali repository) do
    # not publish tokenizer.json. faster-whisper expects it, so materialize it
    # from the Transformers tokenizer before running the CT2 converter.
    try:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(str(source), local_files_only=True)
        processor.tokenizer.save_pretrained(str(source))
    except Exception as exc:
        print(f"Could not prepare Whisper tokenizer files: {exc}", file=sys.stderr)
        return 4

    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        converter, "--model", str(source), "--output_dir", str(args.output),
        "--quantization", args.quantization, "--copy_files",
        "tokenizer.json", "preprocessor_config.json", "--force",
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        return completed.returncode
    if not (args.output / "model.bin").is_file() or not (args.output / "config.json").is_file():
        print("Conversion completed but CTranslate2 model files are missing.", file=sys.stderr)
        return 5
    print(f"CTranslate2 {args.quantization} model created at: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
