"""Throwaway spike: can PixelRAG's Qwen3-VL-Embedding-2B run on this CPU box? Measures peak RAM,
seconds per page, and whether retrieval finds the expected page. Mirrors PixelRAG's embed_cpu.py /
serve api.py (prompts, last-token pooling, 875px width clamp, LoRA key remap) but loads in bf16.

Run: scratch/.venv/bin/python -I scratch/spike_pixelrag.py <pdf> [--lora]
"""
import re, resource, sys, time

import faiss
import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

MODEL = "Qwen/Qwen3-VL-Embedding-2B"
LORA_REPO, LORA_SUB = "Chrisyichuan/wiki-screenshot-embedding-lora", "lora_vit/ckpt200"
DOC_INSTR = "Represent the user's input."                              # pixelrag_embed.embed.DEFAULT_INSTRUCTION
QUERY_INSTR = "Retrieve images or text relevant to the user's query."  # pixelrag_serve.api.DEFAULT_INSTRUCTION
MAX_W, ALIGN = 875, 28                                                 # embed_cpu._MAX_CHUNK_WIDTH / _RESIZE_FACTOR


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def clamp_width(img):
    w, h = img.size
    if w <= MAX_W:
        return img
    s = MAX_W / w
    return img.resize((max(round(w * s / ALIGN) * ALIGN, ALIGN), max(round(h * s / ALIGN) * ALIGN, ALIGN)), Image.LANCZOS)


def render(pdf_path):
    # shortcut: pypdfium2 instead of poppler (no sudo here); the real service uses PixelRAG render_pdf in docker.
    pdf = pdfium.PdfDocument(pdf_path)
    return [clamp_width(pdf[i].render(scale=200 / 72).to_pil().convert("RGB")) for i in range(len(pdf))]


def load(lora):
    t = time.time()
    processor = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
    if lora:
        from huggingface_hub import snapshot_download
        from peft import PeftModel, set_peft_model_state_dict
        from safetensors.torch import load_file

        path = snapshot_download(LORA_REPO, allow_patterns=f"{LORA_SUB}/*") + "/" + LORA_SUB
        # Adapter was trained on Qwen3VLModel; ConditionalGeneration nests it under .model (pixelrag embed.py).
        sd = {re.sub(r"^(base_model\.model\.)(language_model\.|visual\.)", r"\1model.\2", k): v
              for k, v in load_file(path + "/adapter_model.safetensors").items()}
        model = PeftModel.from_pretrained(model, path)
        set_peft_model_state_dict(model, sd)
        model = model.merge_and_unload()
    print(f"load: {time.time() - t:.1f}s  peak RSS {rss_gb():.2f} GB  lora={lora}", flush=True)
    return processor, model.eval()


@torch.no_grad()
def embed(processor, model, instr, user_content, image):
    msgs = [{"role": "system", "content": [{"type": "text", "text": instr}]}, {"role": "user", "content": user_content}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image] if image else None, return_tensors="pt", padding=True)
    hidden = model.model(**inputs).last_hidden_state
    v = hidden[0, inputs["attention_mask"].sum(dim=1)[0] - 1].float()
    return (v / v.norm()).numpy()


def main():
    pdf_path, lora = sys.argv[1], "--lora" in sys.argv
    torch.set_num_threads(16)
    pages = render(pdf_path)
    print(f"rendered {len(pages)} pages, size of page 1: {pages[0].size}", flush=True)
    processor, model = load(lora)

    vecs, times = [], []
    for i, img in enumerate(pages, 1):
        t = time.time()
        vecs.append(embed(processor, model, DOC_INSTR, [{"type": "image"}], img))
        times.append(time.time() - t)
        print(f"  page {i:2d}: {times[-1]:.1f}s  peak RSS {rss_gb():.2f} GB", flush=True)
    print(f"embed: median {np.median(times):.1f}s/page, total {sum(times):.0f}s for {len(pages)} pages")

    index = faiss.IndexFlatIP(len(vecs[0]))
    index.add(np.stack(vecs).astype(np.float32))

    top_half_p2 = pages[1].crop((0, 0, pages[1].width, pages[1].height // 2))
    queries = [  # (label, user content, image, expected page) - README says the overview diagram is on page 2
        ("text  'Overview of PixelRAG and the diagram'", [{"type": "text", "text": "Overview of PixelRAG and the diagram"}], None, 2),
        ("image top half of page 2", [{"type": "image"}], top_half_p2, 2),
        ("text+image 'find this figure' + top half p2", [{"type": "image"}, {"type": "text", "text": "find this figure"}], top_half_p2, 2),
    ]
    for label, content, img, gold in queries:
        t = time.time()
        q = embed(processor, model, QUERY_INSTR, content, img)
        ms = (time.time() - t) * 1000
        scores, ids = index.search(q[None].astype(np.float32), 5)
        ranked = [int(i) + 1 for i in ids[0]]
        print(f"query {label}: {ms:.0f}ms  top5 pages {ranked}  scores {np.round(scores[0], 3).tolist()}  "
              f"{'HIT@1' if ranked[0] == gold else 'hit@5' if gold in ranked else 'MISS'}")
    print(f"final peak RSS {rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
