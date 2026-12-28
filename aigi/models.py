"""Networks and augmentation, taken from the AIGIBench code (commit 70d5b75)."""
import os
import sys
import types
from types import SimpleNamespace

import torch
import torch.nn as nn
import torchvision.transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
# "Blur + JPEG (0.5)" of Wang et al. (2020)
AUGMENT = SimpleNamespace(blur_prob=0.5, blur_sig=[0.0, 3.0], jpg_prob=0.5,
                          jpg_method=["cv2", "pil"], jpg_qual=list(range(30, 101)))


def load_aigibench_file(cfg, relative_path, replace=()):
    """Import one file of AIGIBench by path. Its detectors reuse module names such as
    `networks.resnet`, so ordinary imports would mix them up."""
    path = os.path.join(cfg["aigibench_dir"], "detector_codes", relative_path)
    with open(path) as f:
        source = f.read()
    for old, new in replace:
        source = source.replace(old, new)
    module = types.ModuleType("aigibench_" + relative_path.replace("/", "_").replace("-", "_")[:-3])
    module.__file__ = path
    sys.modules[module.__name__] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module


def build_model(cfg, pretrained=True):
    """Full ResNet-50 with one output: the logit of 'generated'."""
    net = load_aigibench_file(cfg, "CNNDetection-master/networks/resnet.py")
    model = net.resnet50(pretrained=pretrained)
    model.fc = nn.Linear(2048, 1)
    nn.init.normal_(model.fc.weight, 0.0, 0.02)
    return model


class Augment:
    """AIGIBench's blur and JPEG augmentation as a transform that worker processes can copy."""

    def __init__(self, cfg):
        self.cfg, self.fn = cfg, None

    def __call__(self, img):
        if self.fn is None:
            self.fn = load_aigibench_file(
                self.cfg, "CNNDetection-master/data/datasets.py",
                [("scipy.ndimage.filters", "scipy.ndimage")]).data_augment   # path moved in new SciPy
        return self.fn(img, AUGMENT)


def train_transform(cfg, aug):
    steps = [Augment(cfg)] if aug else []
    return T.Compose(steps + [T.RandomCrop(224), T.RandomHorizontalFlip(), T.ToTensor(),
                              T.Normalize(MEAN, STD)])


def test_transform(cfg):
    """Same scale as in training (short side 256), then the centre 224 pixels."""
    return T.Compose([T.Resize(cfg["data"]["short_side"]), T.CenterCrop(224), T.ToTensor(),
                      T.Normalize(MEAN, STD)])


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"
