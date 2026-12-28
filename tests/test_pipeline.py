"""Sanity checks on the network and one end-to-end run on synthetic images."""
import os

import pytest
import torch

from aigi.data import list_items, prepare_all
from aigi.evaluate import evaluate_all, grad_cam_figure
from aigi.models import build_model, test_transform as make_test_transform
from aigi.train import ImageList, seed_everything, train_run


@pytest.fixture(autouse=True)
def needs_aigibench(cfg):
    if not os.path.isdir(cfg["aigibench_dir"]):
        pytest.skip("AIGIBench is not cloned")


def test_network_is_the_full_resnet50(cfg):
    assert sum(p.numel() for p in build_model(cfg, pretrained=False).parameters()) == 23_510_081


def test_model_can_overfit_one_batch(cfg, fake_download):
    prepare_all(cfg, fake_download)
    seed_everything(0)
    items = list_items(os.path.join(cfg["data_dir"], "train", "debiased"))
    data = ImageList(items[:4] + items[-4:], make_test_transform(cfg))
    x = torch.stack([data[i][0] for i in range(8)])
    y = torch.tensor([data[i][1] for i in range(8)]).float()
    model = build_model(cfg, pretrained=False).train()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(25):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), y)
        loss.backward()
        optimiser.step()
    assert loss.item() < 0.1


def test_end_to_end(cfg, fake_download):
    prepare_all(cfg, fake_download)
    for name, run in cfg["runs"].items():
        train_run(name, run, cfg, pretrained=False)
    results = evaluate_all(cfg)
    assert len(results) == 4 * 3 * 5 * 2          # runs x test sets x conditions x cut-offs
    assert results[["RAcc", "FAcc", "AP"]].notna().all().all()
    grad_cam_figure(cfg)
    for name in ("test_results.csv", "facc_by_condition.png", "gradcam.png", "original.pth"):
        assert os.path.exists(os.path.join(cfg["out_dir"], name))
