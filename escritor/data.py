"""Carga, limpieza y partición del corpus de cuentos.

Fuentes aceptadas en ``--data``:
    hf:<repo_id>          dataset de Hugging Face (p. ej. hf:Fernandoefg/cuentos_es)
    ruta/a/archivo.csv    CSV / TSV / JSONL / Parquet local
    ruta/a/carpeta/       carpeta con archivos .txt (un cuento por archivo)

Las columnas de texto y título se detectan automáticamente si no se indican.
"""

from __future__ import annotations

import hashlib
import random
import re
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd

from .config import TITLE_TEMPLATE, UNTITLED

TEXT_HINTS = (
    "cuento",
    "text",
    "texto",
    "content",
    "contenido",
    "story",
    "historia",
    "body",
)
TITLE_HINTS = ("titulo", "título", "title", "nombre", "name")


# lectura


def _read_table(path: Path) -> pd.DataFrame:
    """Lee un archivo tabular local como DataFrame.

    Soporta CSV, TSV, JSON/JSONL, Parquet, pickle y archivos ZIP que contengan
    cualquiera de los anteriores.

    Args:
        path (Path): Ruta del archivo.

    Raises:
        ValueError: Si el formato no está soportado, si un pickle tiene un tipo
            inesperado o si un ZIP no contiene tablas.

    Returns:
        pd.DataFrame: Contenido del archivo.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=suffix == ".jsonl")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".pkl", ".pickle"):
        obj = pd.read_pickle(path)
        if isinstance(obj, pd.DataFrame):
            return obj
        if isinstance(obj, pd.Series):
            return obj.to_frame(name=obj.name or "text")
        if isinstance(obj, dict):
            return (
                pd.DataFrame(obj)
                if all(isinstance(v, list) for v in obj.values())
                else pd.DataFrame(
                    {"title": list(obj.keys()), "text": list(obj.values())}
                )
            )
        if isinstance(obj, list):
            return (
                pd.DataFrame(obj)
                if obj and isinstance(obj[0], dict)
                else pd.DataFrame({"text": obj})
            )
        raise ValueError(f"Pickle con tipo inesperado: {type(obj)}")
    if suffix == ".zip":
        frames = []
        with zipfile.ZipFile(path) as zf, tempfile.TemporaryDirectory() as tmpdir:
            for name in zf.namelist():
                inner = Path(name)
                if (
                    inner.name.startswith(".")
                    or "__MACOSX" in name
                    or name.endswith("/")
                ):
                    continue
                if inner.suffix.lower() in (
                    ".csv",
                    ".tsv",
                    ".jsonl",
                    ".json",
                    ".parquet",
                    ".pkl",
                    ".pickle",
                ):
                    tmp = Path(tmpdir) / inner.name
                    tmp.write_bytes(zf.read(name))
                    frames.append(_read_table(tmp))
        if not frames:
            raise ValueError(f"No encontré tablas dentro de {path}")
        return pd.concat(frames, ignore_index=True)
    raise ValueError(f"Formato no soportado: {path}")


def _load_hf(repo_id: str) -> pd.DataFrame:
    """Carga un dataset de Hugging Face como DataFrame.

    Intenta ``datasets.load_dataset``; si falla, descarga los archivos crudos del
    repositorio y los lee con ``_read_table``.

    Args:
        repo_id (str): Identificador del dataset (por ejemplo "Fernandoefg/cuentos_es").

    Raises:
        FileNotFoundError: Si el repositorio no contiene archivos tabulares reconocibles.

    Returns:
        pd.DataFrame: Filas del split "train" (o del primero disponible).
    """
    try:
        from datasets import load_dataset

        ds = load_dataset(repo_id)
        split = "train" if "train" in ds else list(ds.keys())[0]
        return ds[split].to_pandas()
    except Exception as err:  # noqa: BLE001 - queremos el fallback ante cualquier fallo
        print(
            f"[data] load_dataset falló ({type(err).__name__}: {err}); descargando archivos crudos..."
        )
        from huggingface_hub import snapshot_download

        local = Path(snapshot_download(repo_id, repo_type="dataset"))
        files = [
            p
            for p in local.rglob("*")
            if p.is_file()
            and p.suffix.lower()
            in (
                ".csv",
                ".tsv",
                ".jsonl",
                ".json",
                ".parquet",
                ".zip",
                ".pkl",
                ".pickle",
            )
        ]
        if not files:
            raise FileNotFoundError(
                f"El dataset {repo_id} no tiene archivos tabulares reconocibles"
            )
        return pd.concat([_read_table(p) for p in files], ignore_index=True)


def _guess_column(
    df: pd.DataFrame, hints: tuple[str, ...], longest: bool
) -> str | None:
    """Adivina qué columna de texto corresponde a un campo.

    Args:
        df (pd.DataFrame): Tabla a inspeccionar.
        hints (tuple[str, ...]): Fragmentos de nombre que identifican la columna.
        longest (bool): Si ningún nombre coincide, devolver la columna con el texto
            promedio más largo.

    Returns:
        str | None: Nombre de la columna, o None si no se encontró.
    """
    str_cols = [
        c
        for c in df.columns
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])
    ]
    if not str_cols:
        return None
    for col in str_cols:
        norm = _strip_accents(str(col).lower())
        if any(_strip_accents(h) in norm for h in hints):
            return col
    if longest:  # la columna con el texto promedio más largo
        return max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())
    return None


def load_corpus(
    source: str, text_column: str | None = None, title_column: str | None = None
) -> list[dict]:
    """Carga el corpus desde Hugging Face, un archivo tabular o una carpeta de .txt.

    Args:
        source (str): "hf:<repo_id>", ruta de un archivo tabular o carpeta con .txt.
        text_column (str | None, optional): Columna con el texto; None la detecta.
            Defaults to None.
        title_column (str | None, optional): Columna con el título; None la detecta.
            Defaults to None.

    Raises:
        FileNotFoundError: Si ``source`` no existe.
        ValueError: Si no se puede detectar la columna de texto.

    Returns:
        list[dict]: Cuentos sin limpiar como ``{"title": str, "text": str}``.
    """
    path = Path(source)
    if source.startswith("hf:"):
        df = _load_hf(source[3:])
    elif path.is_dir():
        rows = [
            {
                "title": p.stem.replace("_", " "),
                "text": p.read_text(encoding="utf-8", errors="ignore"),
            }
            for p in sorted(path.rglob("*.txt"))
        ]
        return rows
    elif path.exists():
        df = _read_table(path)
    else:
        raise FileNotFoundError(source)

    text_column = text_column or _guess_column(df, TEXT_HINTS, longest=True)
    if text_column is None:
        raise ValueError(
            f"No pude detectar la columna de texto. Columnas: {list(df.columns)}"
        )
    if title_column is None:
        title_column = _guess_column(
            df.drop(columns=[text_column]), TITLE_HINTS, longest=False
        )
    print(f"[data] {len(df)} filas | texto='{text_column}' | título='{title_column}'")

    rows = []
    for _, r in df.iterrows():
        text = r[text_column]
        if not isinstance(text, str):
            continue
        title = r[title_column] if title_column else None
        rows.append(
            {"title": title if isinstance(title, str) else UNTITLED, "text": text}
        )
    return rows


# limpieza


def _strip_accents(s: str) -> str:
    """Elimina acentos y diacríticos de una cadena.

    Args:
        s (str): Cadena de entrada.

    Returns:
        str: Cadena sin marcas diacríticas.
    """
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def clean_text(text: str) -> str:
    """Normaliza Unicode, saltos de línea y espacios de un texto.

    Args:
        text (str): Texto de entrada.

    Returns:
        str: Texto en NFC, sin espacios no separables, con espacios simples y como
        máximo una línea en blanco seguida.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_corpus(
    rows: list[dict], min_chars: int = 300, max_chars: int = 30_000
) -> list[dict]:
    """Limpia el corpus completo.

    Normaliza espacios, filtra textos muy cortos o muy largos y elimina duplicados
    exactos (comparando los primeros 2000 caracteres).

    Args:
        rows (list[dict]): Cuentos como ``{"title": str, "text": str}``.
        min_chars (int, optional): Longitud mínima en caracteres. Defaults to 300.
        max_chars (int, optional): Longitud máxima en caracteres. Defaults to 30_000.

    Returns:
        list[dict]: Cuentos limpios y sin duplicados.
    """
    seen, out = set(), []
    for r in rows:
        text = clean_text(r["text"])
        if not (min_chars <= len(text) <= max_chars):
            continue
        key = hashlib.md5(text[:2000].encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append({"title": clean_text(r["title"]) or UNTITLED, "text": text})
    print(f"[data] {len(out)} cuentos tras limpieza (de {len(rows)})")
    return out


def format_story(title: str, text: str) -> str:
    """Da formato de entrenamiento a un cuento.

    El título funciona como condicionamiento temático.

    Args:
        title (str): Título del cuento.
        text (str): Texto del cuento.

    Returns:
        str: Encabezado "Título: ..." seguido del texto.
    """
    return TITLE_TEMPLATE.format(title=title or UNTITLED) + text


def split_corpus(
    rows: list[dict], val_frac: float = 0.05, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Divide el corpus en entrenamiento y validación por documento.

    La partición es por documento (no por bloque) para evitar fuga entre train y val.

    Args:
        rows (list[dict]): Cuentos a dividir.
        val_frac (float, optional): Fracción para validación. Defaults to 0.05.
        seed (int, optional): Semilla del barajado. Defaults to 42.

    Returns:
        tuple[list[dict], list[dict]]: Cuentos de entrenamiento y de validación.
    """
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_val = max(1, int(len(rows) * val_frac))
    return rows[n_val:], rows[:n_val]


def make_prompts_from_stories(
    rows: list[dict], n: int = 20, chars: int = 400, seed: int = 0
) -> list[dict]:
    """Toma el inicio de algunos cuentos como fragmentos de prueba.

    Normalmente se usa con cuentos de validación. Cada fragmento se corta en el último
    fin de oración si este queda después del primer tercio.

    Args:
        rows (list[dict]): Cuentos de los que se toman los fragmentos.
        n (int, optional): Número de fragmentos. Defaults to 20.
        chars (int, optional): Longitud máxima de cada fragmento. Defaults to 400.
        seed (int, optional): Semilla del muestreo. Defaults to 0.

    Returns:
        list[dict]: Fragmentos como ``{"title": str, "text": str}``.
    """
    rng = random.Random(seed)
    picked = rng.sample(rows, min(n, len(rows)))
    prompts = []
    for r in picked:
        cut = r["text"][:chars]
        last = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if last > chars // 3:
            cut = cut[: last + 1]
        prompts.append({"title": r["title"], "text": cut})
    return prompts
