from core.exporter import export_srt, export_txt
from core.transcriber import TranscriptionSegment


def test_txt_and_srt_export(tmp_path):
    segments = (
        TranscriptionSegment(0.0, 1.25, "হ্যালো world"),
        TranscriptionSegment(61.234, 63.0, "Second segment"),
    )
    txt = export_txt(segments, tmp_path / "out.txt")
    srt = export_srt(segments, tmp_path / "out.srt")
    assert "হ্যালো world" in txt.read_text(encoding="utf-8-sig")
    content = srt.read_text(encoding="utf-8-sig")
    assert "00:00:00,000 --> 00:00:01,250" in content
    assert "00:01:01,234 --> 00:01:03,000" in content


def test_export_edited_text_and_docx(tmp_path):
    from docx import Document
    from core.exporter import export_text, export_text_docx

    txt = tmp_path / "edited.txt"
    docx = tmp_path / "edited.docx"
    export_text("Edited transcript\nSecond line", txt)
    export_text_docx("Edited transcript\nSecond line", docx)
    assert "Edited transcript" in txt.read_text(encoding="utf-8-sig")
    content = "\n".join(p.text for p in Document(docx).paragraphs)
    assert "Second line" in content
