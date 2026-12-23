"""The four models, read from env (LiteLLM model strings). How they are accessed is fixed report text, not config."""
import os
from collections.abc import Mapping
from dataclasses import dataclass

ACCESS = {"llm": "H100 with vLLM", "img": "OpenRouter API"}
DEFAULTS = {"GEN_MODEL": "openai/Qwen4-35B-A3B", "JUDGE_MODEL": "openai/gpt-oss-120b",
            "TEXT_EMBED_MODEL": "openai/bge-m3", "IMG_EMBED_MODEL": "openrouter/mongodb/voyage-multimodal-3.5"}
_ROWS = [("gen", "GEN_MODEL", "answers, rerank and image captions (all three methods)", "llm"),
         ("judge", "JUDGE_MODEL", "judge (answer extraction)", "llm"),
         ("text-embed", "TEXT_EMBED_MODEL", "text embedding", "llm"),
         ("img-embed", "IMG_EMBED_MODEL", "image and text+image embedding", "img")]
_PROVIDERS = ("openai/", "openrouter/")


@dataclass
class ModelSpec:
    alias: str
    role: str
    model: str
    access: str

    @property
    def display(self) -> str:
        for prefix in _PROVIDERS:
            if self.model.startswith(prefix):
                return self.model[len(prefix):]
        return self.model


def model_specs(env: Mapping[str, str] = os.environ) -> list[ModelSpec]:
    return [ModelSpec(alias, role, env.get(var) or DEFAULTS[var], ACCESS[access])
            for alias, var, role, access in _ROWS]
