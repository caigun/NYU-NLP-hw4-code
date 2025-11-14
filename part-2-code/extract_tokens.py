# schema_tokens.py
# -*- coding: utf-8 -*-

import json, re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

def _read_schema_file(path: str) -> Dict[str, Any]:
    """Read a JSON or YAML schema file into a dict."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Schema file not found: {p}")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml  # requires pyyaml
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    return json.loads(p.read_text(encoding="utf-8"))

def _iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_strings(v)

def _extract_identifiers(schema_dict: Dict[str, Any]) -> Set[str]:
    """Collect identifier-like strings from typical sections; fallback to full sweep."""
    ids: Set[str] = set()
    for key in ("ents", "types", "links", "defaults"):
        if key in schema_dict:
            for s in _iter_strings(schema_dict[key]):
                ids.update(m.group(0) for m in IDENT_RE.finditer(s))
    # fallback sweep
    for s in _iter_strings(schema_dict):
        ids.update(m.group(0) for m in IDENT_RE.finditer(s))
    return ids

def _make_variants(
    names: Iterable[str],
    case_mode: str = "mixed",
    include_quoted: bool = False,
    min_token_len: int = 2,
) -> List[str]:
    """Build case variants; quoted variants are off by default."""
    out: Set[str] = set()
    for n in names:
        if case_mode == "lower":
            bases = [n.lower()]
        elif case_mode == "upper":
            bases = [n.upper()]
        else:  # "mixed"
            bases = [n, n.lower(), n.upper()]
        for b in bases:
            out.add(b)
            if include_quoted:
                out.add(f"`{b}`")
                out.add(f"\"{b}\"")
    return [t for t in sorted(out) if len(t) >= min_token_len]

def load_schema(
    schema_path: str,
    case_mode: str = "mixed",          # "mixed" | "lower" | "upper"
    include_quoted: bool = False,      # keep False to avoid symbols
    min_token_len: int = 2,            # keep 'id' but drop 1-char tokens
) -> List[str]:
    """
    Public API: load a schema file and return a list of identifier tokens.
    """
    schema = _read_schema_file(schema_path)
    base_ids = _extract_identifiers(schema)
    tokens = _make_variants(base_ids, case_mode, include_quoted, min_token_len)
    return tokens

# Optional helper for pretty-printing as a Python list assignment
def format_as_assignment(var_name: str, items: List[str]) -> str:
    lines = [f"{var_name} = ["]
    for i, tok in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        lines.append(f'    "{tok}"{comma}')
    lines.append("]")
    return "\n".join(lines)
