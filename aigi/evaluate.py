"""Testing on seen and unseen generators, robustness, figures and Grad-CAM."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .data import list_items
from .images import DEGRADATIONS, recompress
from .metrics import bootstrap_facc, cutoff_from_validation, scores_to_metrics
from .models import MEAN, STD, device, test_transform
from .train import load_run, predict

COLORS = ["#257de0", "#8dbbf2", "#c2470f", "#f9b48e"]


class MatchQuality:
    """Re-encode both classes at one JPEG quality."""

    def __init__(self, quality):
        self.quality = quality

    def __call__(self, img, i):
        return recompress(img, self.quality)


def evaluate_run(name, run, cfg):
    """All tests of one model. Scores are saved per image so any figure can be recomputed."""
    model = load_run(name, cfg)
    cutoff = cutoff_from_validation(
        *predict(model, list_items(os.path.join(cfg["data_dir"], "val", run["data"])), cfg))
    conditions = {**DEGRADATIONS, "matched": MatchQuality(cfg["matched_test_quality"])}
    rows = []
    for test_set in cfg["data"]["test_sets"]:
        items = list_items(os.path.join(cfg["data_dir"], "test", test_set))
        for condition, change in conditions.items():
            y, p = predict(model, items, cfg, change)
            np.savez(os.path.join(cfg["out_dir"], f"scores_{name}_{test_set}_{condition}.npz"), y=y, p=p)
            for kind, value in (("0.5", 0.5), ("validation", cutoff)):
                low, high = bootstrap_facc(y, p, value, cfg["bootstrap_samples"], cfg["seed"])
                rows.append({"run": name, "test_set": test_set, "condition": condition, "cutoff": kind,
                             "cutoff_value": value, **scores_to_metrics(y, p, value),
                             "FAcc_low": low, "FAcc_high": high})
    return rows


def evaluate_all(cfg):
    rows = [row for name, run in cfg["runs"].items() for row in evaluate_run(name, run, cfg)]
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(cfg["out_dir"], "test_results.csv"), index=False)
    plot_results(results, cfg)
    return results


def plot_results(results, cfg):
    """F.Acc per test set and condition, one bar per run, with bootstrap intervals."""
    r = results[results["cutoff"] == "0.5"]
    sets, runs = cfg["data"]["test_sets"], list(cfg["runs"])
    conditions = list(dict.fromkeys(r["condition"]))
    fig, axes = plt.subplots(len(sets), 1, figsize=(9, 2.7 * len(sets)), sharex=True, squeeze=False)
    width = 0.8 / len(runs)
    for ax, test_set in zip(axes[:, 0], sets):
        for j, run in enumerate(runs):
            d = r[(r["run"] == run) & (r["test_set"] == test_set)].set_index("condition").loc[conditions]
            errors = [(d["FAcc"] - d["FAcc_low"]).clip(lower=0), (d["FAcc_high"] - d["FAcc"]).clip(lower=0)]
            ax.bar(np.arange(len(conditions)) + (j - (len(runs) - 1) / 2) * width, d["FAcc"], width * 0.92,
                   yerr=errors, color=COLORS[j], label=run, error_kw={"lw": 1})
        ax.set(title=test_set, ylabel="F.Acc (%)", ylim=(0, 105))
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xticks(range(len(conditions)), conditions)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=len(runs), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(cfg["out_dir"], "facc_by_condition.png"), dpi=200)
    plt.close(fig)


def grad_cam(model, x):
    """Grad-CAM (Selvaraju et al., 2017) of the 'generated' logit at the last stage."""
    kept = {}

    def hook(_, __, output):
        kept["maps"] = output
        output.register_hook(lambda g: kept.update(grads=g))

    handle = model.layer4.register_forward_hook(hook)
    out = model(x)
    out.sum().backward()
    handle.remove()
    weights = kept["grads"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * kept["maps"]).sum(1, keepdim=True)).detach()
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear")[:, 0]
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.cpu().numpy(), out.detach().sigmoid().flatten().cpu().numpy()


def choose_by_decision(y, p, per_group=1):
    """Highest-scoring caught fakes and false alarms, lowest-scoring missed fakes.

    December's random choice only found images scored as real, which gave empty maps.
    """
    order = np.argsort(-p)
    groups = {"caught fake": [i for i in order if y[i] == 1 and p[i] > 0.5],
              "false alarm": [i for i in order if y[i] == 0 and p[i] > 0.5],
              "missed fake": [i for i in order[::-1] if y[i] == 1 and p[i] <= 0.5]}
    return [(kind, int(i)) for kind, indexes in groups.items() for i in indexes[:per_group]]


def grad_cam_figure(cfg, test_set="GLIDE", chooser="original"):
    """Maps of every run on the same images, chosen by the decisions of one run."""
    items = list_items(os.path.join(cfg["data_dir"], "test", test_set))
    saved = np.load(os.path.join(cfg["out_dir"], f"scores_{chooser}_{test_set}_clean.npz"))
    chosen = choose_by_decision(saved["y"], saved["p"])
    transform, runs = test_transform(cfg), list(cfg["runs"])
    x = torch.stack([transform(Image.open(items[i][0]).convert("RGB")) for _, i in chosen]).to(device())
    pixels = (x.cpu() * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None])
    pixels = pixels.clamp(0, 1).permute(0, 2, 3, 1).numpy()
    fig, axes = plt.subplots(len(chosen), len(runs) + 1, squeeze=False,
                             figsize=(2.4 * (len(runs) + 1), 2.7 * len(chosen)))
    for i, (kind, _) in enumerate(chosen):
        axes[i, 0].imshow(pixels[i])
        axes[i, 0].set_title(kind, fontsize=10)
    for j, run in enumerate(runs, 1):
        cams, scores = grad_cam(load_run(run, cfg), x)
        for i in range(len(chosen)):
            axes[i, j].imshow(pixels[i])
            axes[i, j].imshow(cams[i], cmap="inferno", alpha=0.5)
            axes[i, j].set_title(f"{run}: {scores[i]:.2f}", fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(cfg["out_dir"], "gradcam.png"), dpi=150)
    plt.close(fig)
