"""UFLDv2 (cfzd/Ultra-Fast-Lane-Detection-v2) CULane ResNet-34 inference.

Mirrors the repo's CULane test path (evaluation/eval_wrapper.run_test, no TTA):
PIL image -> Resize((int(320/0.6), 1600)) -> ToTensor -> ImageNet normalise -> keep the bottom
320 rows; row-anchor lanes [1, 2] (kept if > num_row/2 anchors valid), column-anchor lanes
[0, 3] (kept if > num_col/4 anchors valid), local soft-argmax with width 1.
Lane coordinates are returned in the 1640x590 CULane frame, whatever the input size.
TTA is off (the repo config sets tta=True); the choice is the same for every method.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights", "Ultra-Fast-Lane-Detection-v2"))
WEIGHTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights", "culane_res34.pth"))

# configs/culane_res34.py
CFG = dict(backbone="34", griding_num=200, num_lanes=4, num_row=72, num_col=81, train_width=1600,
           train_height=320, num_cell_row=200, num_cell_col=100, fc_norm=True, crop_ratio=0.6, use_aux=False)
ROW_ANCHOR = np.linspace(0.42, 1, CFG["num_row"])
COL_ANCHOR = np.linspace(0, 1, CFG["num_col"])
W0, H0 = 1640, 590


def _build():
    import types
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    # utils/common.py imports the DALI training loader; inference doesn't need it.
    if "data.dali_data" not in sys.modules:
        stub = types.ModuleType("data.dali_data")
        stub.TrainCollect = None
        sys.modules["data.dali_data"] = stub
    from model.model_culane import parsingNet  # noqa
    c = CFG
    return parsingNet(pretrained=False, backbone=c["backbone"], num_grid_row=c["num_cell_row"],
                      num_cls_row=c["num_row"], num_grid_col=c["num_cell_col"], num_cls_col=c["num_col"],
                      num_lane_on_row=c["num_lanes"], num_lane_on_col=c["num_lanes"], use_aux=c["use_aux"],
                      input_height=c["train_height"], input_width=c["train_width"], fc_norm=c["fc_norm"])


def _decode(loc, exist, lanes, min_frac, along_rows):
    """loc: (grid, cls, lanes), exist: (2, cls, lanes) for one image."""
    num_grid, num_cls, _ = loc.shape
    idx = loc.argmax(0)
    valid = exist.argmax(0)
    out = []
    for i in lanes:
        if valid[:, i].sum() <= num_cls * min_frac:
            continue
        pts = []
        for k in range(num_cls):
            if not valid[k, i]:
                continue
            ind = torch.arange(max(0, int(idx[k, i]) - 1), min(num_grid - 1, int(idx[k, i]) + 1) + 1)
            v = float((loc[ind, k, i].softmax(0) * ind.float()).sum() + 0.5) / (num_grid - 1)
            pts.append((v * W0, ROW_ANCHOR[k] * H0) if along_rows else (COL_ANCHOR[k] * W0, v * H0))
        out.append(np.array(pts))
    return out


class UFLDv2:
    def __init__(self, device="cuda", weights=WEIGHTS):
        import torchvision.transforms as T
        self.net = _build()
        sd = torch.load(weights, map_location="cpu", weights_only=False)["model"]
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        self.net.load_state_dict(sd, strict=True)
        self.net.to(device).eval()
        self.device = device
        c = CFG
        self.tf = T.Compose([T.Resize((int(c["train_height"] / c["crop_ratio"]), c["train_width"])), T.ToTensor(),
                             T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    @torch.no_grad()
    def __call__(self, rgb_uint8):
        """rgb_uint8 (H, W, 3) RGB -> list of (N, 2) lane point arrays in the 1640x590 frame."""
        x = self.tf(Image.fromarray(rgb_uint8))[:, -CFG["train_height"]:, :].unsqueeze(0).to(self.device)
        p = self.net(x)
        lr, er = p["loc_row"][0].cpu(), p["exist_row"][0].cpu()
        lc, ec = p["loc_col"][0].cpu(), p["exist_col"][0].cpu()
        return _decode(lr, er, [1, 2], 0.5, True) + _decode(lc, ec, [0, 3], 0.25, False)


def write_lines(lanes, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for l in lanes:
            f.write(" ".join("%.3f %.3f" % (x, y) for x, y in l) + "\n")
