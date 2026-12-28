# Model-independent ASR architecture

## Responsibility boundaries

- `model_catalog.json` / user `model_catalog.json`: model metadata, repository,
  revision, languages, backend ID, prompt and backend settings.
- `core/model_registry.py`: validates catalog entries, persists language model
  preferences, and safely confines local model paths below LocalAppData.
- `core/model_manager.py`: resolves profiles, downloads and validates local
  snapshots, switches the one resident model, tracks model manifests, and rolls
  back the previous downloaded revision.
- `core/backends/registry.py`: built-in adapter registry plus Python entry-point
  plugin discovery.
- `core/backends/base_backend.py`: stable adapter contract and normalized
  backend metadata/segment structures.
- `core/transcriber.py`: language/model selection, media conversion, trial/license
  entitlement, stable segment result and callbacks. It does not know which AI
  library performs inference.

## Model metadata lifecycle

1. Parse and validate the user catalog.
2. Resolve the selected model for the requested language.
3. Resolve its backend and validate any existing local model.
4. If absent/stale, download to a staging directory.
5. Validate the staging directory with the selected backend.
6. Write `.btp-model.json`, atomically promote it and preserve one previous
   directory.
7. Load from local storage only; never require network access during inference.

## Memory invariant

`ModelManager.using_model()` owns an exclusive re-entrant lock for the entire
inference iterator. It yields a short-lived session that is invalidated on
context exit, preventing a retained caller variable from pinning an old runtime
model. A model switch invokes backend release and garbage collection before
loading the next runtime model. `Transcriber` also drops its lazy segment
iterator before leaving the context. The default manager is process-wide so
ordinary service instances share the same resident-model owner.

The guarantee applies to model objects managed by this application process; an
external Python caller retaining a direct object returned by `ModelManager.load`
can of course keep that reference alive. Application code should prefer
`using_model()`.

## Compatibility boundary

A repository works without Python changes only when it is compatible with an
already-installed backend. An unrelated model family needs a new adapter and
any corresponding runtime dependency. No generic loader can safely run every
Hugging Face repository by repository ID alone. The adapter must be tested
against the actual model and its tokenizer/processor files.
