"""Pure helpers used by the main window."""
from __future__ import annotations


def parse_drop_data(raw: str, splitlist=None) -> list[str]:
    """Parse TkDND's Tcl-list payload, including paths containing spaces."""
    if not raw:
        return []
    if splitlist:
        values = splitlist(raw)
    else:
        # Tcl braces protect paths with spaces; this fallback handles the
        # common Windows DND payload while respecting quoted/braced entries.
        values, current, depth, in_quote = [], [], 0, False
        for char in raw:
            if char == "{" and not in_quote:
                depth += 1
                if depth > 1:
                    current.append(char)
            elif char == "}" and not in_quote:
                depth -= 1
                if depth > 0:
                    current.append(char)
            elif char == '"' and depth == 0:
                in_quote = not in_quote
            elif char.isspace() and depth == 0 and not in_quote:
                if current:
                    values.append("".join(current))
                    current = []
            else:
                current.append(char)
        if current:
            values.append("".join(current))
    result = []
    for value in values:
        path = str(value).strip()
        if path:
            result.append(path)
    return result


def model_display_map(specs) -> dict[str, str]:
    """Build stable display-label to model-ID mapping for option menus."""
    mapping = {}
    for spec in specs:
        label = f"{spec.display_name}  ·  {spec.backend}"
        if label in mapping:
            label = f"{label}  [{spec.id}]"
        mapping[label] = spec.id
    return mapping


SUPPORTED_FILETYPES = [
    ("Audio and video", "*.mp3 *.wav *.m4a *.ogg *.mp4 *.mkv *.mov"),
    ("All files", "*.*"),
]
