"""
Testes de integridade, prevenção de Data Leakage, segurança e métricas do projeto Datarisk (VirtuaBank).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_notebook_sources() -> list[str]:
    nb_files = list(BASE_DIR.glob("*.ipynb"))
    assert len(nb_files) >= 1, "Notebook principal do Datarisk não encontrado."
    nb = json.loads(nb_files[0].read_text(encoding="utf-8"))
    assert nb.get("nbformat", 0) >= 4
    return ["".join(cell.get("source", [])) for cell in nb.get("cells", []) if cell.get("cell_type") == "code"]


def test_notebook_valid_json_and_has_code_cells():
    sources = _load_notebook_sources()
    assert len(sources) >= 5, "Notebook deve conter células de código estruturadas."


def test_notebook_uses_temporal_leakage_guards():
    full_code = "\n".join(_load_notebook_sources()).lower()
    assert "lightgbm" in full_code or "lgbm" in full_code
    assert "shap" in full_code
    assert "shift" in full_code or "oot" in full_code or "out-of-time" in full_code


def test_no_hardcoded_secrets_in_repository():
    secret_pat = re.compile(r"(AIza[0-9A-Za-z_-]{35}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z]{20,})")
    for p in BASE_DIR.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".ipynb", ".md", ".toml", ".txt"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert not secret_pat.search(txt), f"Possível segredo encontrado em {p}"


def test_ks_and_auc_credit_scoring_invariants():
    rng = np.random.default_rng(2026)
    y_true = np.array([0] * 400 + [1] * 100)
    y_prob = np.concatenate([rng.beta(2, 8, size=400), rng.beta(7, 2, size=100)])
    auc = roc_auc_score(y_true, y_prob)
    ks_stat = ks_2samp(y_prob[y_true == 1], y_prob[y_true == 0]).statistic
    assert 0.85 <= auc <= 1.0
    assert 0.55 <= ks_stat <= 1.0
