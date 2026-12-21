from rag_api.models import model_specs


def test_defaults():
    specs = model_specs({})
    assert [s.display for s in specs] == ["Qwen4-35B-A3B", "gpt-oss-120b", "bge-m3", "mongodb/voyage-multimodal-3.5"]
    assert [s.access for s in specs] == ["H100 with vLLM"] * 3 + ["OpenRouter API"]
    assert [s.alias for s in specs] == ["gen", "judge", "text-embed", "img-embed"]


def test_env_overrides():
    gen = model_specs({"GEN_MODEL": "openai/my-model"})[0]
    assert gen.display == "my-model" and gen.access == "H100 with vLLM"


def test_unprefixed_model():
    assert model_specs({"GEN_MODEL": "gpt-oss-120b"})[0].display == "gpt-oss-120b"
