"""Pruebas unitarias de selección MMR, métricas, recorte y limpieza de texto."""

import numpy as np

from escritor.data import clean_text, split_corpus
from escritor.diversity import (
    deduplicate,
    distinct_n,
    mean_pairwise_similarity,
    mmr_select,
    project_2d,
    random_select,
)
from escritor.generation import trim_continuation


def _unit(v):
    """Normaliza un vector a norma L2 igual a 1.

    Args:
        v (Sequence[float]): Componentes del vector.

    Returns:
        np.ndarray: Vector float32 unitario.
    """
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_mmr_prefers_diverse_over_near_duplicates():
    """MMR prefiere un candidato distinto sobre un casi duplicado del primero."""
    query = _unit([1, 0, 0])
    cands = np.stack(
        [
            _unit([0.95, 0.31, 0.0]),  # 0: muy relevante
            _unit([0.94, 0.33, 0.0]),  # 1: casi igual a 0
            _unit([0.80, 0.0, 0.60]),  # 2: relevante y distinto
            _unit([0.0, 0.0, 1.0]),  # 3: irrelevante
        ]
    )
    sel = mmr_select(cands, query, k=2, lambda_=0.5, dedup_threshold=None)
    assert sel[0] == 0
    assert sel[1] == 2


def test_lambda_one_is_pure_relevance():
    """Con lambda = 1, MMR ordena solo por similitud con el contexto."""
    query = _unit([1, 0])
    cands = np.stack([_unit([0.9, 0.1]), _unit([0.89, 0.11]), _unit([0.2, 1.0])])
    assert mmr_select(cands, query, k=2, lambda_=1.0, dedup_threshold=None) == [0, 1]


def test_dedup_removes_identical():
    """La deduplicación descarta vectores idénticos a uno anterior."""
    e = np.stack([_unit([1, 0]), _unit([1, 0]), _unit([0, 1])])
    assert deduplicate(e, 0.99) == [0, 2]


def test_mmr_returns_at_most_pool_size():
    """MMR no devuelve más índices que candidatos únicos."""
    e = np.stack([_unit([1, 0]), _unit([1, 0])])
    assert len(mmr_select(e, _unit([1, 0]), k=3)) == 1


def test_metrics():
    """Las métricas y la proyección devuelven valores y formas esperados."""
    e = np.stack([_unit([1, 0]), _unit([0, 1])])
    assert abs(mean_pairwise_similarity(e)) < 1e-6
    assert distinct_n(["a b c", "a b d"], 2) == 3 / 4
    assert project_2d(np.random.rand(5, 8)).shape == (5, 2)
    assert (
        sorted(random_select(5, 3, seed=1)) != []
        and len(random_select(5, 3, seed=1)) == 3
    )


def test_trim_continuation():
    """El recorte corta en el fin de oración y antes de un nuevo título."""
    assert (
        trim_continuation(" Ella abrió la puerta. Luego vio algo que no")
        == "Ella abrió la puerta."
    )
    assert trim_continuation("Fin del cuento.\n\nTítulo: Otro") == "Fin del cuento."
    assert trim_continuation("sin punto final") == "sin punto final"
    # puntos suspensivos y comillas latinas escritos como escapes ASCII
    texto = "La puerta se abrió y ella dijo: \u00abYa voy\u2026\u00bb y salió"
    assert (
        trim_continuation(texto)
        == "La puerta se abrió y ella dijo: \u00abYa voy\u2026\u00bb"
    )


def test_clean_and_split():
    """La limpieza normaliza espacios y la partición no mezcla documentos."""
    assert clean_text("Hola\r\n\n\n\nmundo  \u00a0 x") == "Hola\n\nmundo x"
    rows = [{"title": str(i), "text": "x"} for i in range(100)]
    train, val = split_corpus(rows, 0.1)
    assert len(val) == 10 and len(train) == 90
    assert not {r["title"] for r in train} & {r["title"] for r in val}
