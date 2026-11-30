"""YOLOP (hustvl/YOLOP, End-to-end.pth) inference on RGB images.

Preprocessing follows YOLOP's training/test pipeline (AutoDriveDataset): RGB, letterbox
to a 32-multiple (long side 640, grey 114 padding), ImageNet normalisation. (YOLOP's
demo.py feeds BGR; we follow the dataset code, which is what the weights were trained on.)

Fixed operating points (chosen before any results):
- mAP@0.5: conf 0.001, NMS IoU 0.6 (YOLOP tools/test.py defaults).
- missed-in-shadow / phantom rate: conf 0.25, NMS IoU 0.45 (YOLOP demo defaults).
Drivable-area output: argmax of the da_seg head, cropped from the padding, resized to the input.
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.join(os.path.dirname(__file__), "..", "weights", "YOLOP")
WEIGHTS = os.path.join(REPO, "weights", "End-to-end.pth")

MAP_CONF, MAP_IOU = 0.001, 0.6
OP_CONF, OP_IOU = 0.25, 0.45
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _import_yolop():
    repo = os.path.abspath(REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from lib.config import cfg  # noqa
    from lib.models import get_net  # noqa
    from lib.core.general import non_max_suppression  # noqa
    return cfg, get_net, non_max_suppression


def letterbox(img, size=640, color=114):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) % 32 / 2, (size - nh) % 32 / 2
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color,) * 3)
    return img, r, (left, top)


class YOLOP:
    def __init__(self, device="cuda", weights=WEIGHTS):
        cfg, get_net, self._nms = _import_yolop()
        self.model = get_net(cfg)
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, rgb_uint8):
        """rgb_uint8: (H, W, 3) uint8 RGB. Returns dict with
        det_map (N,5: x1,y1,x2,y2,score at the mAP operating point),
        det_op  (N,5 at the operating point), drivable (H, W) bool."""
        h0, w0 = rgb_uint8.shape[:2]
        img, r, (pl, pt) = letterbox(rgb_uint8)
        x = (img.astype(np.float32) / 255.0 - _MEAN) / _STD
        x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        det_out, da_out, _ = self.model(x)
        inf = det_out[0]
        out = {}
        for key, (conf, iou) in {"det_map": (MAP_CONF, MAP_IOU), "det_op": (OP_CONF, OP_IOU)}.items():
            d = self._nms(inf.clone(), conf_thres=conf, iou_thres=iou)[0]
            d = d[:, :5].float().cpu().numpy() if d is not None and len(d) else np.zeros((0, 5), np.float32)
            d[:, [0, 2]] = np.clip((d[:, [0, 2]] - pl) / r, 0, w0)
            d[:, [1, 3]] = np.clip((d[:, [1, 3]] - pt) / r, 0, h0)
            out[key] = d
        H, W = x.shape[2:]
        nh, nw = int(round(h0 * r)), int(round(w0 * r))
        da = da_out[:, :, pt:pt + nh, pl:pl + nw]
        da = F.interpolate(da, size=(h0, w0), mode="bilinear", align_corners=False)
        out["drivable"] = (da.argmax(1)[0] == 1).cpu().numpy()
        return out
