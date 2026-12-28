"""Add, select, inspect and pre-download models without editing Python code."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.model_manager import ModelManager, ModelManagerError


def progress(fraction: float, message: str) -> None:
    percent = max(0, min(100, round(fraction * 100)))
    print(f"[{percent:3d}%] {message}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage BanglaTranscriber Pro ASR models")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="List registered models")
    listing.add_argument("--language", help="Filter by language code, e.g. bn or en")

    add = sub.add_parser("add", help="Register a Hugging Face model")
    add.add_argument("--id", required=True, help="Local unique model ID, e.g. my-bangla-v2")
    add.add_argument("--name", required=True, help="Display name")
    add.add_argument("--repo-id", required=True, help="Hugging Face owner/repository")
    add.add_argument("--backend", required=True, help="Installed backend ID (built-in or plugin)")
    add.add_argument("--languages", nargs="+", required=True, help="Language codes, e.g. bn en")
    add.add_argument("--revision", help="Pinned commit hash/tag (recommended for reproducibility)")
    add.add_argument("--compute-type", default="int8", help="Backend-specific compute type")
    add.add_argument("--local-dir", help="Model folder name under LocalAppData models directory")
    add.add_argument("--default-for", help="Set as default for a supported language")

    select = sub.add_parser("select", help="Set the preferred model for one language")
    select.add_argument("--language", required=True)
    select.add_argument("--model-id", required=True)

    prepare = sub.add_parser("prepare", help="Download and validate a model without loading RAM")
    prepare.add_argument("--model-id", required=True)
    prepare.add_argument("--force-download", action="store_true", help="Refresh from the configured Hugging Face revision")

    rollback = sub.add_parser("rollback", help="Restore the previous downloaded model version")
    rollback.add_argument("--model-id", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manager = ModelManager()
    try:
        if args.command == "list":
            selected_language = args.language
            for backend_id, error in manager.backends.plugin_errors().items():
                print(f"Plugin warning: {backend_id}: {error}", file=sys.stderr)
            for spec in manager.list_models(selected_language):
                try:
                    ready = manager.backends.get(spec.backend).validate_model(spec.model_dir, spec)
                except ValueError:
                    ready = False
                defaults = []
                for lang in spec.languages:
                    try:
                        if manager.registry.get_default_model_id(lang) == spec.id:
                            defaults.append(lang)
                    except Exception:
                        pass
                print(
                    f"{spec.id}\n  Name: {spec.display_name}\n  Backend: {spec.backend}"
                    f"\n  Languages: {', '.join(spec.languages)}\n  Repo: {spec.repo_id or '(local only)'}"
                    f"\n  Ready: {'yes' if ready else 'no'}"
                    f"\n  Default for: {', '.join(defaults) or '-'}"
                )
            return 0

        if args.command == "add":
            if args.backend not in manager.available_backends():
                raise ModelManagerError(
                    f"Backend '{args.backend}' is not installed. Available: {', '.join(manager.available_backends())}"
                )
            definition = {
                "id": args.id,
                "display_name": args.name,
                "repo_id": args.repo_id,
                "revision": args.revision,
                "backend": args.backend,
                "languages": args.languages,
                "task": "transcribe",
                "compute_type": args.compute_type,
                "device": "cpu",
                "local_dir": args.local_dir or args.id,
                "backend_options": {},
            }
            spec = manager.add_model(definition)
            if args.default_for:
                manager.select_model(args.default_for, spec.id)
            print(f"Registered model: {spec.id}")
            return 0

        if args.command == "select":
            manager.select_model(args.language, args.model_id)
            print(f"Default {args.language} model set to {args.model_id}")
            return 0

        if args.command == "prepare":
            path = manager.prepare_model(
                args.model_id, progress, force_download=args.force_download
            )
            print(f"Model is ready for offline use: {path}")
            return 0

        if args.command == "rollback":
            path = manager.rollback_model(args.model_id)
            print(f"Previous model version restored: {path}")
            return 0
    except (ModelManagerError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
