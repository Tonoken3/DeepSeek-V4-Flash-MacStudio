"""DeepSeek-V4-Flash-0731 MLX loader."""

import os
from pathlib import Path

from mlx_lm.utils import load_model
from transformers import PreTrainedTokenizerFast


def load_bundle():
    model_path = Path(os.environ["MODEL_PATH"]).expanduser()
    if not model_path.is_dir():
        raise FileNotFoundError(f"MODEL_PATH does not exist: {model_path}")

    model, _config = load_model(model_path, lazy=False)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_path / "tokenizer.json"),
        bos_token="<｜begin▁of▁sentence｜>",
        eos_token="<｜end▁of▁sentence｜>",
        pad_token="<｜end▁of▁sentence｜>",
    )
    return model, tokenizer
