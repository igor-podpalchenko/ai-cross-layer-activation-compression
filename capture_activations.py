#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Capture samples of the activations that cross between the layers of a transformer, as raw float32 files.

The model answers a set of prompts (greedy). From all the token positions read (prompt + answer), --samples positions
are drawn at random (seed fixed); for every layer boundary b the hidden state of those tokens is saved:

    samples/boundary_00.f32 ... boundary_L.f32     each (samples, n) little-endian IEEE float32, C order
                                                    b = 0: entering layer 1 (after the word table); b = L: after the last layer
    samples/manifest.json                           model, shapes, and for every sample: prompt, position, token

The hidden state is the matrix that crosses a layer boundary (the residual stream: every layer's attention and MLP
output added up); Qwen2.5-1.5B: n = 1,536 values, 6,144 bytes a token. Default 100 samples: ~0.6 MB a boundary file.
No encoding, no compression. Works with any Hugging Face causal LM (the decoder layer list is found by itself); runs on the Mac's GPU (mps), an
NVIDIA GPU (cuda) or the CPU (--device; auto picks the GPU).

    python3 capture_activations.py                                       # Qwen2.5-1.5B-Instruct, 100 samples
    python3 capture_activations.py --model Qwen/Qwen2.5-0.5B-Instruct --samples 500 --out samples_05b
Reading back:  np.fromfile("samples/boundary_14.f32", "<f4").reshape(100, 1536)"""
import argparse, datetime, json, os, platform
import numpy as np, torch

TOPICS = ["the sky", "the Moon", "volcanoes", "photosynthesis", "black holes", "the French Revolution", "Python lists", "binary search", "the human heart", "rainbows",
          "coffee", "chess", "the Roman Empire", "electric cars", "honey bees", "the Amazon river", "prime numbers", "jazz", "glaciers", "the internet"]
TEMPLATES = ["Explain {t} in simple words.", "Give three facts about {t}.", "Why is {t} important?", "Write a short poem about {t}.", "What is a common misconception about {t}?"]

def find_layers(m):
    L = getattr(m.config, "num_hidden_layers", None) or getattr(m.config.get_text_config(), "num_hidden_layers", None)
    best = None
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == L and (best is None or len(name) < len(best[0])): best = (name, mod)
    if best is None: raise RuntimeError("no decoder layer list found")
    return best

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(here, "..", "models", "Qwen2.5-1.5B-Instruct")); ap.add_argument("--samples", type=int, default=100, help="token vectors per boundary")
    ap.add_argument("--prompts", type=int, default=20); ap.add_argument("--answer", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32"); ap.add_argument("--out", default=os.path.join(here, "samples"))
    ap.add_argument("--device", default="auto", help="auto (the Mac's GPU, an NVIDIA GPU, else the CPU), mps, cuda, cpu")
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); torch.set_num_threads(8)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = A.device if A.device != "auto" else ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = AutoTokenizer.from_pretrained(A.model); m = AutoModelForCausalLM.from_pretrained(A.model, dtype=getattr(torch, A.dtype)).to(dev).eval(); lname, layers = find_layers(m); L = len(layers)
    print(f"{os.path.basename(os.path.normpath(A.model))} on {dev}, {A.dtype}", flush=True)
    cfg = m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
    prompts = [tp.format(t=t) for tp in TEMPLATES for t in TOPICS][:A.prompts]          # mixed kinds of request
    H, meta = [], []
    for i, p in enumerate(prompts):
        try: ids = tok.apply_chat_template([dict(role="user", content=p)], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
        except Exception: ids = tok(p, return_tensors="pt")["input_ids"]
        ids = ids.to(dev)
        with torch.no_grad(): g = m.generate(ids, max_new_tokens=A.answer, do_sample=False); out = m(g, output_hidden_states=True)
        H.append(torch.stack([h[0] for h in out.hidden_states]).float().cpu().numpy())  # (L + 1, T, n)
        if (i + 1) % 10 == 0: print(f"   {i + 1} of {len(prompts)} prompts", flush=True)
        meta += [dict(prompt=i, position=j, token=tok.decode([int(t)]), in_answer=j >= ids.shape[1]) for j, t in enumerate(g[0].tolist())]
    allH = np.concatenate(H, axis=1)                                                    # (L + 1, all tokens, n)
    pick = np.sort(np.random.default_rng(A.seed).choice(allH.shape[1], size=min(A.samples, allH.shape[1]), replace=False))
    files = []
    for b in range(L + 1):
        X = np.ascontiguousarray(allH[b, pick]).astype("<f4"); name = f"boundary_{b:02d}.f32"; X.tofile(os.path.join(A.out, name)); files.append(dict(boundary=b, file=name, shape=list(X.shape)))
    man = dict(model=os.path.basename(os.path.normpath(A.model)) if os.path.isdir(A.model) else A.model, model_type=cfg.model_type, layers=L, hidden_size=cfg.hidden_size, dtype_computed=A.dtype, samples=len(pick), tokens_read=int(allH.shape[1]), seed=A.seed,
               stored_as="little-endian IEEE float32, C order: np.fromfile(file, '<f4').reshape(shape)",
               boundary_meaning="b = 0: the hidden state entering layer 1 (after the word table); b = k: leaving layer k (entering layer k + 1); b = L: after the last layer",
               files=files, prompts=prompts, sampled=[meta[k] for k in pick], device=dev, created=datetime.datetime.now().isoformat(timespec="seconds"), torch=torch.__version__, platform=platform.platform())
    json.dump(man, open(os.path.join(A.out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    size = sum(os.path.getsize(os.path.join(A.out, f["file"])) for f in files)
    print(f"{len(pick)} samples of {allH.shape[1]} token positions, {L + 1} boundaries x ({len(pick)}, {allH.shape[2]}) float32: {size / 1e6:.1f} MB in {A.out}")

if __name__ == "__main__":
    main()
