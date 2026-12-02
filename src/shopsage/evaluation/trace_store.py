"""
Saved retrieval traces of evaluation runs.

Kept apart from the run files: a run `evaluation/results/<stamp>-<kind>.json` gets its
traces in `<RETRIEVAL_TRACE_DIR>/<stamp>-<kind>.traces.jsonl` (default
`evaluation/traces/`), one JSON trace per line. Run files are never changed, so every
existing run still loads exactly as before; a run without a trace file simply has no
traces (runs saved before tracing existed are not re-run to reconstruct one).
"""

from __future__ import annotations

import json
from pathlib import Path

from shopsage.settings import get_settings

SUFFIX = ".traces.jsonl"


def trace_dir() -> Path:
    return get_settings().retrieval_trace_dir


def trace_path_for(run_name: str, directory: Path | None = None) -> Path:
    """Where the traces of a run file (e.g. '2026...-retrieval.json') live."""
    return (directory or trace_dir()) / f"{Path(run_name).stem}{SUFFIX}"


def save_traces(run_path: Path, traces: list, directory: Path | None = None) -> Path | None:
    """Write one trace per line next to (not inside) the run. Returns None if there are none."""
    if not traces:
        return None
    path = trace_path_for(run_path.name, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:  # "x": never overwrite a trace file
        for trace in traces:
            data = trace.to_dict() if hasattr(trace, "to_dict") else trace
            handle.write(json.dumps(data, ensure_ascii=False) + "\n")
    return path


def load_traces(path: Path) -> tuple[list[dict], int]:
    """Read a trace file: (traces, number of unreadable lines skipped)."""
    traces, skipped = [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(data, dict) and "question" in data:
                traces.append(data)
            else:
                skipped += 1
    return traces, skipped


def trace_files(directory: Path | None = None) -> list[Path]:
    folder = directory or trace_dir()
    return sorted(folder.glob(f"*{SUFFIX}"), reverse=True) if folder.is_dir() else []
