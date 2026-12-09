"""Generación de continuaciones con un Transformer autorregresivo (+ LoRA opcional)."""

from __future__ import annotations

import contextlib
import re
from dataclasses import asdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .config import DEFAULT_BASE_MODEL, TITLE_TEMPLATE, UNTITLED, GenerationParams

# Fin de oración: . ! ? o puntos suspensivos (\u2026), seguido opcionalmente de una
# comilla de cierre (", \u00bb, \u201d) o un paréntesis.
SENTENCE_END = re.compile(r'[.!?\u2026]["\u00bb\u201d)]?(?=\s|$)')


def pick_device_and_dtype(device: str | None = None) -> tuple[str, torch.dtype]:
    """Elige el dispositivo y el tipo de dato de los pesos.

    Args:
        device (str | None, optional): Dispositivo a usar; None elige "cuda" si está
            disponible y si no "cpu". Defaults to None.

    Returns:
        tuple[str, torch.dtype]: Dispositivo y dtype (bf16 o fp16 en GPU, fp32 en CPU).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        # Turing (RTX 4000) no tiene bf16 nativo -> fp16.
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16
        )
    else:
        dtype = torch.float32
    return device, dtype


def load_model(
    model_name: str = DEFAULT_BASE_MODEL,
    adapter_path: str | None = None,
    device: str | None = None,
    load_4bit: bool = False,
):
    """Carga el tokenizer y el modelo base y, si se indica, el adaptador LoRA.

    Args:
        model_name (str, optional): Nombre o ruta del modelo base. Defaults to DEFAULT_BASE_MODEL.
        adapter_path (str | None, optional): Carpeta del adaptador LoRA. Defaults to None.
        device (str | None, optional): Dispositivo a usar; None lo elige automáticamente.
            Defaults to None.
        load_4bit (bool, optional): Si se cuantiza el modelo base a 4 bits (QLoRA).
            Defaults to False.

    Returns:
        tuple: Tokenizer y modelo en modo evaluación (``PeftModel`` si hay adaptador).
    """
    device, dtype = pick_device_and_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict = {"dtype": dtype}
    if load_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not load_4bit:
        model.to(device)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tokenizer, model


def build_prompt(title: str | None, text: str) -> str:
    """Construye el prompt con el mismo formato usado en el entrenamiento.

    Args:
        title (str | None): Título o tema; si está vacío se usa UNTITLED.
        text (str): Texto que el modelo debe continuar.

    Returns:
        str: Prompt con el encabezado de título seguido del texto.
    """
    return TITLE_TEMPLATE.format(title=(title or "").strip() or UNTITLED) + text


def trim_continuation(text: str, min_frac: float = 0.4) -> str:
    """Recorta una continuación generada.

    Corta donde el modelo empieza otro cuento y en el último fin de oración, siempre
    que este no deje menos de ``min_frac`` del texto.

    Args:
        text (str): Continuación generada.
        min_frac (float, optional): Fracción mínima del texto que debe conservarse al
            cortar en un fin de oración. Defaults to 0.4.

    Returns:
        str: Continuación recortada y sin espacios en los extremos.
    """
    text = text.split("Título:")[0]
    text = text.rstrip()
    ends = [m.end() for m in SENTENCE_END.finditer(text)]
    if ends and ends[-1] >= len(text) * min_frac:
        text = text[: ends[-1]]
    return text.strip()


class StoryGenerator:
    """Genera continuaciones de texto con un LLM y un adaptador LoRA opcional."""

    def __init__(
        self,
        model_name: str = DEFAULT_BASE_MODEL,
        adapter_path: str | None = None,
        device: str | None = None,
        load_4bit: bool = False,
        max_context_tokens: int = 768,
    ):
        """Carga el modelo y el tokenizer.

        Args:
            model_name (str, optional): Nombre o ruta del modelo base. Defaults to DEFAULT_BASE_MODEL.
            adapter_path (str | None, optional): Carpeta del adaptador LoRA. Defaults to None.
            device (str | None, optional): Dispositivo a usar; None lo elige automáticamente.
                Defaults to None.
            load_4bit (bool, optional): Si se cuantiza el modelo base a 4 bits. Defaults to False.
            max_context_tokens (int, optional): Tokens máximos del prompt (título + texto).
                Defaults to 768.
        """
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.tokenizer, self.model = load_model(
            model_name, adapter_path, device, load_4bit
        )
        self.device = next(self.model.parameters()).device
        self.max_context_tokens = max_context_tokens

    @property
    def has_adapter(self) -> bool:
        """Indica si el modelo tiene un adaptador LoRA cargado.

        Returns:
            bool: True si el modelo es un ``PeftModel``.
        """
        return hasattr(self.model, "disable_adapter")

    def _context(self, use_adapter: bool):
        """Devuelve el contexto que activa o desactiva el adaptador.

        Args:
            use_adapter (bool): Si se usa el adaptador LoRA.

        Returns:
            contextlib.AbstractContextManager: Contexto que desactiva el adaptador, o uno
            vacío si no hay adaptador o se quiere usar.
        """
        if self.has_adapter and not use_adapter:
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def _encode(self, title: str | None, text: str) -> torch.Tensor:
        """Tokeniza el prompt, conservando el final del texto si excede el límite.

        Args:
            title (str | None): Título o tema.
            text (str): Texto que se va a continuar.

        Returns:
            torch.Tensor: Ids de entrada de forma (1, L) en el dispositivo del modelo.
        """
        header_ids = self.tokenizer(build_prompt(title, ""), add_special_tokens=False)[
            "input_ids"
        ]
        body_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        budget = self.max_context_tokens - len(header_ids)
        body_ids = body_ids[
            -budget:
        ]  # conservamos el final del texto: es lo que se continúa
        return torch.tensor([header_ids + body_ids], device=self.device)

    @torch.inference_mode()
    def generate(
        self,
        title: str | None,
        text: str,
        n: int = 10,
        params: GenerationParams | None = None,
        use_adapter: bool = True,
    ) -> list[str]:
        """Muestrea varias continuaciones del texto.

        Args:
            title (str | None): Título o tema.
            text (str): Texto que se va a continuar.
            n (int, optional): Número de continuaciones. Defaults to 10.
            params (GenerationParams | None, optional): Parámetros de muestreo. Defaults to None.
            use_adapter (bool, optional): Si se usa el adaptador LoRA. Defaults to True.

        Returns:
            list[str]: ``n`` continuaciones ya recortadas.
        """
        p = params or GenerationParams()
        if p.seed is not None and p.seed >= 0:
            set_seed(p.seed)
        input_ids = self._encode(title, text)
        gen_kwargs = dict(
            do_sample=True,
            max_new_tokens=p.max_new_tokens,
            temperature=max(p.temperature, 1e-3),
            top_k=p.top_k if p.top_k and p.top_k > 0 else None,
            top_p=p.top_p,
            repetition_penalty=p.repetition_penalty,
            no_repeat_ngram_size=p.no_repeat_ngram_size or None,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        with self._context(use_adapter):
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                **gen_kwargs,
            )
        new_tokens = out[:, input_ids.shape[1] :]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [trim_continuation(t) for t in texts]

    @torch.inference_mode()
    def perplexity(
        self, texts: list[str], use_adapter: bool = True, max_tokens: int = 512
    ) -> float:
        """Calcula la perplejidad media por token sobre una lista de textos.

        Args:
            texts (list[str]): Textos a evaluar.
            use_adapter (bool, optional): Si se usa el adaptador LoRA. Defaults to True.
            max_tokens (int, optional): Tokens máximos por texto (se trunca). Defaults to 512.

        Returns:
            float: Perplejidad ponderada por número de tokens.
        """
        total_nll, total_tok = 0.0, 0
        with self._context(use_adapter):
            for t in texts:
                ids = self.tokenizer(
                    t, return_tensors="pt", truncation=True, max_length=max_tokens
                )["input_ids"].to(self.device)
                if ids.shape[1] < 2:
                    continue
                loss = self.model(input_ids=ids, labels=ids).loss
                total_nll += loss.item() * (ids.shape[1] - 1)
                total_tok += ids.shape[1] - 1
        return float(torch.exp(torch.tensor(total_nll / max(total_tok, 1))))

    def describe(self) -> dict:
        """Resume la configuración del generador.

        Returns:
            dict: Modelo, adaptador, dispositivo y parámetros de muestreo por defecto.
        """
        return {
            "model": self.model_name,
            "adapter": self.adapter_path,
            "device": str(self.device),
            "defaults": asdict(GenerationParams()),
        }
