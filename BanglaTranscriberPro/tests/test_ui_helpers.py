from types import SimpleNamespace

from ui.main_window import model_display_map, parse_drop_data


def test_parse_drop_data_with_braced_paths():
    assert parse_drop_data(r"{C:/Audio Files/meeting one.mp3} {D:/clip.mp4}") == [
        "C:/Audio Files/meeting one.mp3", "D:/clip.mp4"
    ]


def test_parse_drop_data_uses_tcl_splitlist_when_available():
    def splitlist(value):
        assert value == "payload"
        return ("C:/One File.wav", "D:/two.mp3")

    assert parse_drop_data("payload", splitlist) == ["C:/One File.wav", "D:/two.mp3"]


def test_model_display_map_uses_backend_and_disambiguates_duplicates():
    specs = [
        SimpleNamespace(display_name="Whisper Turbo", backend="faster_whisper", id="bn-v1"),
        SimpleNamespace(display_name="Whisper Turbo", backend="faster_whisper", id="bn-v2"),
        SimpleNamespace(display_name="Seamless", backend="transformers_asr", id="multi"),
    ]
    labels = model_display_map(specs)
    assert len(labels) == 3
    assert labels["Seamless  ·  transformers_asr"] == "multi"
    assert len(set(labels.values())) == 3
