# Models

Runtime models are stored per-user under `%LOCALAPPDATA%\BanglaTranscriberPro\models\`
(not inside the install folder). The `bn` and `en` folders must contain
CTranslate2 model files, including `model.bin`, `config.json`, `tokenizer.json`,
and `preprocessor_config.json`. All four are required so first-run inference is
fully offline after model setup.

The English repository is downloaded on first use. The Bengali Transformers
repository must first be converted with `tools/convert_hf_to_ct2.py`, or the
application must be configured with a different already-converted CTranslate2
repository through `BTP_BN_MODEL_REPO_ID`.
