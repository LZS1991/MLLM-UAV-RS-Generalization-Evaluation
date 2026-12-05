# -*- coding: utf-8 -*-
"""Path resolution shared by the manuscript figure and table scripts.

Every location is taken from an environment variable and falls back to a
directory inside the repository, so no machine-specific absolute path appears
anywhere in the code base. The two directories that this module exposes are

    PAPER_DATA_DIR     curated table exports consumed by the figure scripts
    MANUSCRIPT_DIR     LaTeX manuscript tree, used only when a script writes a
                       figure PDF straight into the paper folder
    LEGACY_MANUSCRIPT_DIR  earlier manuscript tree that still holds one layer-wise
                       table some scripts read; set MLLM_MANUSCRIPT_LEGACY to it

Import pattern used by every script in this folder

    from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _resolve(var_name: str, default_rel: str) -> str:
    raw = os.environ.get(var_name) or os.path.join(_ROOT, default_rel)
    path = os.path.abspath(os.path.expanduser(raw))
    return path if path.endswith(os.sep) else path + os.sep


PAPER_DATA_DIR = _resolve("MLLM_PAPER_DATA", "paper_data")
MANUSCRIPT_DIR = _resolve("MLLM_MANUSCRIPT", "manuscript")
LEGACY_MANUSCRIPT_DIR = _resolve("MLLM_MANUSCRIPT_LEGACY", "manuscript_legacy")
RESULT_DIR = _resolve("MLLM_RESULT_DIR", "results")
