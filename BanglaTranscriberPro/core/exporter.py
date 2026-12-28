"""Export transcription segments to TXT, DOCX, and SubRip SRT."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from docx import Document

from core.transcriber import TranscriptionResult, TranscriptionSegment

_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class ExportError(RuntimeError):
    """Raised when a transcript cannot be exported."""


def _segments(value: TranscriptionResult | Iterable[TranscriptionSegment]) -> tuple[TranscriptionSegment, ...]:
    result = value.segments if isinstance(value, TranscriptionResult) else tuple(value)
    return tuple(result)


def _timestamp(seconds: float) -> str:
    milliseconds = max(0, round(float(seconds) * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{millis:03d}"



def export_text(text: str, output_path: str | Path) -> Path:
    """Export the user's edited transcript as UTF-8 text."""
    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text.rstrip() + ("\n" if text.strip() else ""), encoding="utf-8-sig")
        return target
    except OSError as exc:
        raise ExportError(f"Could not write TXT file: {exc}") from exc


def _sanitize_xml_text(text: str) -> str:
    return _XML_ILLEGAL_RE.sub("", text)


def export_text_docx(text: str, output_path: str | Path) -> Path:
    """Export the user's edited transcript as a Word document."""
    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        document = Document()
        document.add_heading("BanglaTranscriber Pro — Transcript", level=1)
        for line in text.splitlines():
            document.add_paragraph(_sanitize_xml_text(line))
        document.save(target)
        return target
    except Exception as exc:
        raise ExportError(f"Could not write DOCX file: {exc}") from exc

def export_txt(transcript: TranscriptionResult | Iterable[TranscriptionSegment], output_path: str | Path) -> Path:
    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(segment.text.strip() for segment in _segments(transcript) if segment.text.strip())
        target.write_text(text + ("\n" if text else ""), encoding="utf-8-sig")
        return target
    except OSError as exc:
        raise ExportError(f"Could not write TXT file: {exc}") from exc


def export_docx(transcript: TranscriptionResult | Iterable[TranscriptionSegment], output_path: str | Path) -> Path:
    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        document = Document()
        document.add_heading("BanglaTranscriber Pro — Transcript", level=1)
        if isinstance(transcript, TranscriptionResult):
            document.add_paragraph(f"Language: {transcript.language.upper()}")
        for segment in _segments(transcript):
            if segment.text.strip():
                document.add_paragraph(_sanitize_xml_text(segment.text.strip()))
        document.save(target)
        return target
    except Exception as exc:
        raise ExportError(f"Could not write DOCX file: {exc}") from exc


def export_srt(transcript: TranscriptionResult | Iterable[TranscriptionSegment], output_path: str | Path) -> Path:
    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        entries: list[str] = []
        for index, segment in enumerate(_segments(transcript), start=1):
            text = segment.text.strip()
            if not text:
                continue
            start = max(0.0, float(segment.start))
            end = max(start, float(segment.end))
            entries.append(
                f"{len(entries) + 1}\n{_timestamp(start)} --> {_timestamp(end)}\n{text}"
            )
        target.write_text("\n\n".join(entries) + ("\n" if entries else ""), encoding="utf-8-sig")
        return target
    except (OSError, TypeError, ValueError) as exc:
        raise ExportError(f"Could not write SRT file: {exc}") from exc
