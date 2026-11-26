"""F.1 - One web app, four tabs, all running the trained models.

Run: python -m app.app            (add --share for a public link, e.g. on Kaggle/Colab)
Models load lazily per tab, so a tab works as soon as its own checkpoint exists.
"""

import sys
from functools import lru_cache

import gradio as gr
import numpy as np
import torch
from eurosat import patchify

from common.data import EUROSAT_CLASSES, load_eurosat, load_uhat
from common.paths import CKPT
from common.utils import get_device, load_ckpt
from part_a_mae.config import CFG as MAE_CFG
from part_a_mae.config import PROBE_NAME
from part_a_mae.reconstruct import load_mae, reconstruct
from part_b_vae.visualize import first_of_class, interpolate, load_vae
from part_c_diffusion.config import CFG as DDPM_CFG
from part_c_diffusion.sample import generate, load_unet
from part_c_diffusion.schedule import DDPM, to_unit
from part_d_rag.config import NOTICE

DEVICE = get_device()


def to_np(img: torch.Tensor, scale: int) -> np.ndarray:
    """(C,H,W) in [0,1] -> uint8 (H*scale, W*scale, 3), nearest-neighbour upscaled."""
    img = img.detach().float().cpu().clamp(0, 1)
    img = img.repeat(3, 1, 1) if img.shape[0] == 1 else img
    img = img.repeat_interleave(scale, 1).repeat_interleave(scale, 2)
    return (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def tile(images: torch.Tensor, nrow: int, scale: int, pad: int = 2) -> np.ndarray:
    tiles = [to_np(x, scale) for x in images]
    h, w, _ = tiles[0].shape
    rows = (len(tiles) + nrow - 1) // nrow
    canvas = np.full((rows * (h + pad) - pad, nrow * (w + pad) - pad, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, nrow)
        canvas[r * (h + pad) : r * (h + pad) + h, c * (w + pad) : c * (w + pad) + w] = t
    return canvas


# ------------------------------------------------------------------------------ MAE
@lru_cache(maxsize=1)
def mae_bundle():
    x_test, y_test = load_eurosat("test")
    model = load_mae(DEVICE)
    probe = torch.nn.Linear(MAE_CFG.enc_dim, MAE_CFG.n_classes).to(DEVICE)
    probe.load_state_dict(load_ckpt(CKPT / PROBE_NAME, DEVICE)["probe"])
    return model, probe.eval(), x_test, y_test


@torch.no_grad()
def mae_run(index: int, seed: int):
    model, probe, x_test, y_test = mae_bundle()
    torch.manual_seed(int(seed))
    img = x_test[int(index)][None].to(DEVICE)
    masked, recon, _ = reconstruct(model, img)
    prob = probe(model.features(patchify(img))).softmax(-1)[0].cpu()
    pred = {EUROSAT_CLASSES[i]: float(p) for i, p in enumerate(prob)}
    true = f"True class: **{EUROSAT_CLASSES[int(y_test[int(index)])]}**"
    return to_np(masked[0], 4), to_np(recon[0], 4), to_np(img[0], 4), pred, true


# ------------------------------------------------------------------------------ VAE
@lru_cache(maxsize=1)
def vae_bundle():
    model, names = load_vae(DEVICE)
    x_test, y_test, _ = load_uhat("test")
    return model, names, x_test.to(DEVICE), y_test


def vae_samples(seed: int):
    model, *_ = vae_bundle()
    g = torch.Generator(device=DEVICE).manual_seed(int(seed))
    return tile(model.sample(16, DEVICE, generator=g), nrow=4, scale=5)


def vae_interp(name_a: str, name_b: str, w: float):
    model, names, x_test, y_test = vae_bundle()
    xa = x_test[first_of_class(y_test, names.index(name_a))]
    xb = x_test[first_of_class(y_test, names.index(name_b))]
    strip = interpolate(model, xa, xb)
    with torch.no_grad():
        mu_a, _ = model.encode(xa[None])
        mu_b, _ = model.encode(xb[None])
        point = torch.sigmoid(model.decode((1 - w) * mu_a + w * mu_b))[0]
    return to_np(point, 8), tile(strip, nrow=len(strip), scale=3)


# ------------------------------------------------------------------------------ Diffusion
@lru_cache(maxsize=1)
def ddpm_bundle():
    unet, names = load_unet(DEVICE)
    return unet, names, DDPM(DDPM_CFG, DEVICE)


def ddpm_run(name: str, seed: int, progress=gr.Progress(track_tqdm=False)):
    unet, names, ddpm = ddpm_bundle()
    progress(0, desc="denoising 1000 steps ...")
    labels = torch.full((8,), names.index(name), device=DEVICE)
    x, _ = generate(unet, ddpm, labels, seed=int(seed))
    return tile(to_unit(x), nrow=8, scale=5)


# ------------------------------------------------------------------------------ RAG
@lru_cache(maxsize=1)
def rag_bundle():
    from part_d_rag.generate import RAG

    return RAG(DEVICE)


def rag_run(question: str):
    from part_d_rag.generate import parse_citations

    if not question.strip():
        return "Please type a question.", []
    answers, passages = rag_bundle().answer([question.strip()])
    answer, ps = answers[0], passages[0]
    cited = set(parse_citations(answer))
    md = f"### Answer\n{answer}\n\n> **{NOTICE}**"
    rows = [
        [i, p["pid"], round(p["score"], 3), "yes" if i in cited else "", p["text"]] for i, p in enumerate(ps, start=1)
    ]
    return md, rows


# ------------------------------------------------------------------------------ UI
def build() -> gr.Blocks:
    uhat_names = load_uhat("train")[2]
    n_test = len(load_eurosat("test")[1])
    with gr.Blocks(title="GenAI A04 - four ways to generate") as demo:
        gr.Markdown("# Four ways to generate\nMAE Â· VAE Â· DDPM Â· RAG - all models trained/run for Assignment 04.")
        with gr.Tab("MAE - satellite tiles"):
            with gr.Row():
                idx = gr.Slider(0, n_test - 1, value=0, step=1, label="EuroSAT test tile")
                seed_a = gr.Number(value=0, precision=0, label="mask seed")
            with gr.Row():
                rnd = gr.Button("Random tile")
                go_a = gr.Button("Mask 75% & reconstruct", variant="primary")
            with gr.Row():
                im1 = gr.Image(label="masked input (grey = masked)")
                im2 = gr.Image(label="reconstruction")
                im3 = gr.Image(label="original")
            with gr.Row():
                cls = gr.Label(num_top_classes=3, label="predicted land cover (frozen encoder + linear probe)")
                true = gr.Markdown()
            outs = [im1, im2, im3, cls, true]
            go_a.click(mae_run, [idx, seed_a], outs)
            rnd.click(lambda: int(np.random.randint(n_test)), None, idx).then(mae_run, [idx, seed_a], outs)

        with gr.Tab("VAE - Urdu characters"):
            with gr.Row():
                seed_b = gr.Number(value=0, precision=0, label="seed")
                new = gr.Button("New random characters", variant="primary")
            grid_b = gr.Image(label="16 samples from N(0, I)")
            new.click(vae_samples, seed_b, grid_b)
            with gr.Row():
                ca = gr.Dropdown(uhat_names, value=uhat_names[0], label="character A")
                cb = gr.Dropdown(uhat_names, value=uhat_names[min(20, len(uhat_names) - 1)], label="character B")
            w = gr.Slider(0, 1, value=0.5, step=1 / 9, label="interpolation A -> B")
            with gr.Row():
                point = gr.Image(label="decoded point")
                strip = gr.Image(label="10 equally spaced points")
            for comp in (ca, cb, w):
                comp.change(vae_interp, [ca, cb, w], [point, strip])

        with gr.Tab("Diffusion - write a character"):
            with gr.Row():
                ch = gr.Dropdown(uhat_names, value=uhat_names[0], label="character to write")
                seed_c = gr.Number(value=0, precision=0, label="seed")
                go_c = gr.Button("Generate 8 samples", variant="primary")
            grid_c = gr.Image(label="8 new handwritten samples (DDPM, 1000 steps)")
            go_c.click(ddpm_run, [ch, seed_c], grid_c)

        with gr.Tab("RAG - biomedical Q&A"):
            gr.Markdown(f"**{NOTICE}**")
            q = gr.Textbox(
                label="Research question",
                placeholder="e.g. Is Hirschsprung disease a mendelian or a multifactorial disorder?",
            )
            go_d = gr.Button("Answer", variant="primary")
            ans = gr.Markdown()
            tab = gr.Dataframe(
                headers=["#", "abstract id", "score", "cited", "passage"],
                wrap=True,
                label="retrieved passages (top 5 chunks)",
            )
            go_d.click(rag_run, q, [ans, tab])
            q.submit(rag_run, q, [ans, tab])
    return demo


if __name__ == "__main__":
    build().queue().launch(share="--share" in sys.argv)
