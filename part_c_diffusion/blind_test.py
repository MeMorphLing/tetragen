"""Section 3.3 - blind recognisability test of the diffusion model.

  python -m part_c_diffusion.blind_test make    # 40 shuffled samples (one per character) + label sheet
  python -m part_c_diffusion.blind_test score   # after filling the label sheet

Workflow (do it without looking at diffusion_answer_key.json):
  1. open results/human_eval/diffusion_reference.png to see what each class name looks like
  2. open results/human_eval/diffusion_blind_sheet.png and write the class name of every numbered image
     into results/human_eval/diffusion_blind_labels_member1.csv
  3. run `score`
"""

import sys

import torch

from common.data import load_uhat
from common.human_eval import MEMBERS, read_labels, write_label_template, write_section
from common.paths import HUMAN
from common.plots import image_grid, image_rows
from common.utils import get_device, read_json, seed_everything, update_metrics, write_json
from part_c_diffusion.config import CFG
from part_c_diffusion.sample import generate, load_unet
from part_c_diffusion.schedule import DDPM, to_unit

SECTION = "diffusion_blind"
KEY = HUMAN / "diffusion_answer_key.json"
BLIND_SEED = 2024


def make():
    seed_everything(CFG.seed)
    device = get_device()
    unet, names = load_unet(device)
    labels = torch.arange(len(names), device=device)
    samples, _ = generate(unet, DDPM(CFG, device), labels, seed=BLIND_SEED)
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(BLIND_SEED))
    shuffled = to_unit(samples[order.to(device)])
    image_grid(
        shuffled, HUMAN / "diffusion_blind_sheet.png", nrow=8, titles=[f"#{i + 1}" for i in range(len(names))], cell=1.6
    )
    write_json({str(i + 1): names[int(c)] for i, c in enumerate(order)}, KEY)

    # reference: 6 real training examples per class, labelled, so the rater knows every class name
    x_train, y_train, _ = load_uhat("train")
    ref = [x_train[torch.nonzero(y_train == c)[:6, 0]] for c in range(len(names))]
    image_rows(ref, HUMAN / "diffusion_reference.png", row_labels=names, cell=0.8, label_size=8)
    write_label_template(SECTION, list(range(1, len(names) + 1)), ["label"])


def norm(s: str) -> str:
    return s.strip().lower().replace(" ", "")


def score():
    key = read_json(KEY)
    labels = {m: read_labels(SECTION, m) for m in MEMBERS}
    rows, correct = [], {m: 0 for m in MEMBERS}
    agree, missed = 0, {}
    for item, truth in key.items():
        row = {"item": item, "truth": truth}
        given = []
        for m in MEMBERS:
            lab = labels[m][item]["label"]
            ok = norm(lab) == norm(truth)
            correct[m] += ok
            row |= {f"{m}_label": lab, f"{m}_correct": int(ok)}
            given.append(norm(lab))
            if not ok:
                missed.setdefault(truth, []).append(lab)
        agree += len(MEMBERS) > 1 and len(set(given)) == 1
        rows.append(row)
    write_section(SECTION, rows)
    result = {f"blind_{m}_correct": correct[m] for m in MEMBERS}
    result["blind_agreement"] = agree if len(MEMBERS) > 1 else None
    result["blind_missed"] = missed  # truth -> what it was read as
    update_metrics("part_c", **result)
    for m in MEMBERS:
        print(f"{m}: {correct[m]}/40 correct ({correct[m] / 40:.1%})")
    print("misread characters:", missed)


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
