"""Foreground masks, original-image DINOv2 descriptors, and instance geometry."""
import hashlib
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
REPLAY = HERE.parents[1] / "baseline_reproduction_1126"
ASSETS = HERE / "assets"
ASSET_HASHES = {
    "dinov2-source.zip": "eebbfa9e4c2c2aa84c6ecd3baef7d4fcbd652431805c460bcf4860c118310497",
    "dinov2_vits14_pretrain.pth": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    "mobile_sam.pt": "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f",
}
BACKENDS = ("grabcut", "mobilesam")
SHAPE_DIM = 12
DINO_DIM = 384


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_asset(filename):
    path = ASSETS / filename
    if sha256(path) != ASSET_HASHES[filename]:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def configure():
    cache = REPLAY / "runtime_cache"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    cv2.setNumThreads(1)


@dataclass
class Region:
    patch: np.ndarray
    window: tuple
    rect: tuple

    @classmethod
    def crop(cls, image, box):
        h, w = image.shape[:2]
        a, b, c, d = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
        margin = max(5, 0.16 * max(c - a, d - b))
        x, y = max(0, int(np.floor(a - margin))), max(0, int(np.floor(b - margin)))
        u, v = min(w, int(np.ceil(c + margin))), min(h, int(np.ceil(d + margin)))
        cut = image[y:v, x:u]
        scale = min(1.0, 280 / max(cut.shape[:2]))
        pw, ph = max(1, round((u - x) * scale)), max(1, round((v - y) * scale))
        patch = cv2.resize(cut, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1 else cut
        sx, sy = pw / (u - x), ph / (v - y)
        rect = (max(0, int(np.floor((a-x)*sx))), max(0, int(np.floor((b-y)*sy))),
                min(pw, int(np.ceil((c-x)*sx))), min(ph, int(np.ceil((d-y)*sy))))
        return cls(patch, (x, y, u, v), rect)

    def foreground(self, proposed):
        """Keep the connected object with the greatest area inside the prompt box."""
        a, b, c, d = self.rect
        num, labels, stats, _ = cv2.connectedComponentsWithStats(proposed.astype(np.uint8), connectivity=8)
        if num < 2:
            return np.zeros_like(proposed, dtype=np.uint8)
        overlap = np.bincount(labels[b:d, a:c].ravel(), minlength=num)
        scores = overlap[1:] ** 2 / np.maximum(stats[1:, cv2.CC_STAT_AREA], 1)
        best = 1 + int(np.argmax(scores))
        if overlap[best] < max(24, 0.055 * (c-a) * (d-b)):
            return np.zeros_like(proposed, dtype=np.uint8)
        return (labels == best).astype(np.uint8)

    def grabcut(self):
        x, y, u, v = self.rect
        h, w = self.patch.shape[:2]
        if u-x < 2 or v-y < 2 or (u-x)*(v-y) >= w*h:
            return np.zeros((h, w), dtype=np.uint8)
        mask = np.zeros((h, w), np.uint8)
        cv2.setRNGSeed(42)
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(self.patch, mask, (x, y, u-x, v-y), bg, fg, 3, cv2.GC_INIT_WITH_RECT)
        return self.foreground(mask % 2)

    def template(self, mask):
        rgb = cv2.cvtColor(self.patch, cv2.COLOR_BGR2RGB)
        if mask.any():
            rgb[mask == 0] = (124, 116, 104)
            x, y, w, h = cv2.boundingRect(mask)
            roi = rgb[y:y+h, x:x+w]
        else:
            x, y, u, v = self.rect
            roi = rgb[y:v, x:u]
        h, w = roi.shape[:2]
        scale = 208 / max(h, w)
        dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
        thumb = np.full((224, 224, 3), (124, 116, 104), dtype=np.uint8)
        x, y = (224-dw)//2, (224-dh)//2
        thumb[y:y+dh, x:x+dw] = cv2.resize(roi, (dw, dh), interpolation=cv2.INTER_LINEAR)
        return thumb

    def touches_image_edge(self, mask, box, size):
        h, w = size
        x, y, u, v = self.window
        near = max(1.5, max(h, w) * 0.0005)
        a, b, c, d = box
        return bool((x == 0 and a < near and mask[:, :2].any()) or
                    (y == 0 and b < near and mask[:2, :].any()) or
                    (u == w and w-c < near and mask[:, -2:].any()) or
                    (v == h and h-d < near and mask[-2:, :].any()))


def silhouette(region, mask):
    """Rotation-normalized width profile, hole structure, and length in source pixels."""
    yy, xx = np.nonzero(mask)
    if len(xx) < 24:
        return np.full(SHAPE_DIM, np.nan, np.float32), np.nan
    x, y, u, v = region.window
    xy = np.column_stack((xx * ((u-x)/mask.shape[1]), yy * ((v-y)/mask.shape[0])))
    xy -= xy.mean(0)
    _, axes = np.linalg.eigh(xy.T @ xy)
    across, along = (xy @ axes).T
    start, end = np.percentile(along, [0.5, 99.5])
    length = max(end-start, 1.0)
    edges = np.linspace(start, end, 9)
    widths = []
    for lo, hi in zip(edges, edges[1:]):
        strip = across[(along >= lo) & (along <= hi)]
        widths.append(max(float(np.ptp(strip)) if len(strip) else 0., 0.01*length))
    widths = np.asarray(widths) / length
    if widths[:3].sum() < widths[-3:].sum():
        widths = widths[::-1]
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer = max(contours, key=cv2.contourArea)
    area = max(cv2.contourArea(outer), 1.0)
    holes = sum(cv2.contourArea(c) for i, c in enumerate(contours) if hierarchy[0, i, 3] >= 0)
    hull_area = max(cv2.contourArea(cv2.convexHull(outer)), 1.0)
    rect = cv2.minAreaRect(outer)[1]
    shape = np.r_[np.log(np.maximum(widths, 0.01)), holes/area, area/hull_area,
                  area/max(rect[0]*rect[1], 1.0), np.log(max(rect)/max(min(rect), 1.0))]
    return shape.astype(np.float32), length


def bbox_ios(a, b):
    """SAHI IoS definition: intersection divided by the smaller box area."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w*h / max(1e-9, min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])))


def mask_ios(first, second, mask1, mask2):
    """Resample the two local masks onto a common grid in original image coordinates."""
    if not mask1.any() or not mask2.any():
        return 0.
    x, y = min(first.window[0], second.window[0]), min(first.window[1], second.window[1])
    w = max(first.window[2], second.window[2]) - x
    h = max(first.window[3], second.window[3]) - y
    scale = min(1., 288/max(w, h))
    xx, yy = np.meshgrid(x + (np.arange(max(1, round(w*scale)), dtype=np.float32)+0.5)/scale,
                         y + (np.arange(max(1, round(h*scale)), dtype=np.float32)+0.5)/scale)
    common = []
    for region, mask in ((first, mask1), (second, mask2)):
        a,b,c,d = region.window
        common.append(cv2.remap(mask, (xx-a)*mask.shape[1]/(c-a)-0.5,
                                (yy-b)*mask.shape[0]/(d-b)-0.5, cv2.INTER_NEAREST))
    return np.count_nonzero(common[0] & common[1]) / max(1, min(m.sum() for m in common))


class Encoders:
    def __init__(self, backends=BACKENDS):
        configure()
        self.backends = backends
        archive = checked_asset("dinov2-source.zip")
        with ZipFile(archive) as z:
            prefix = z.namelist()[0].split("/")[0]
        sys.path.insert(0, str(archive / prefix))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="xFormers is not available.*")
            from dinov2.hub.backbones import dinov2_vits14
        self.dino = dinov2_vits14(pretrained=False)
        state = torch.load(checked_asset("dinov2_vits14_pretrain.pth"), weights_only=True, map_location="cpu")
        self.dino.load_state_dict(state)
        self.dino.eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        if "mobilesam" in backends:
            from ultralytics.models.sam.build import build_mobile_sam
            self.sam = build_mobile_sam()
            self.sam.load_state_dict(torch.load(checked_asset("mobile_sam.pt"), weights_only=True, map_location="cpu"))
            self.sam.eval()

    @torch.inference_mode()
    def mobile_masks(self, image, boxes, regions):
        h, w = image.shape[:2]
        gain = 1024/max(h, w)
        dw, dh = max(1, int(w*gain+0.5)), max(1, int(h*gain+0.5))
        resized = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).permute(2,0,1).float()
        rgb = F.pad((rgb-self.sam.pixel_mean)/self.sam.pixel_std, (0,1024-dw,0,1024-dh))
        embedding = self.sam.image_encoder(rgb[None])
        prompts = torch.as_tensor(boxes, dtype=torch.float32) * torch.tensor([dw/w, dh/h, dw/w, dh/h])
        output = []
        for start in range(0, len(prompts), 16):
            sparse, dense = self.sam.prompt_encoder(points=None, boxes=prompts[start:start+16], masks=None)
            logits, _ = self.sam.mask_decoder(embedding, self.sam.prompt_encoder.get_dense_pe(), sparse, dense, False)
            for low, region in zip(logits[:,0].numpy(), regions[start:start+16], strict=True):
                x,y,u,v = region.window
                ph,pw = region.patch.shape[:2]
                xx, yy = np.meshgrid((x+(np.arange(pw, dtype=np.float32)+.5)*(u-x)/pw)*(dw/w)/4-.5,
                                     (y+(np.arange(ph, dtype=np.float32)+.5)*(v-y)/ph)*(dh/h)/4-.5)
                local = cv2.remap(low, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                output.append(region.foreground(local > 0))
        return output

    @torch.inference_mode()
    def embed(self, crops):
        batches = []
        for start in range(0, len(crops), 16):
            inputs = torch.from_numpy(np.stack(crops[start:start+16])).permute(0,3,1,2).float()/255
            batches.append(F.normalize(self.dino((inputs-self.mean)/self.std), dim=1).numpy())
        return np.concatenate(batches) if batches else np.empty((0,DINO_DIM), dtype=np.float32)

    def describe(self, image, boxes):
        regions = [Region.crop(image, b) for b in boxes]
        descriptor = {}
        for kind in self.backends:
            if kind == "mobilesam" and len(boxes):
                masks = self.mobile_masks(image, boxes, regions)
            else:
                masks = [region.grabcut() for region in regions]
            crops, shapes, lengths, borders = [], [], [], []
            for region, mask, box in zip(regions, masks, boxes, strict=True):
                crops.append(region.template(mask))
                shape, length = silhouette(region, mask)
                shapes.append(shape)
                lengths.append(length)
                borders.append(region.touches_image_edge(mask, box, image.shape[:2]))
            overlaps = np.zeros((len(boxes),len(boxes)), dtype=np.float32)
            for i, box in enumerate(boxes):
                for j in range(i):
                    if bbox_ios(box, boxes[j]) >= 0.90:
                        overlaps[i,j] = overlaps[j,i] = mask_ios(regions[i],regions[j],masks[i],masks[j])
            descriptor.update({
                kind+"_dino": self.embed(crops), kind+"_shape": np.asarray(shapes,np.float32).reshape(-1,SHAPE_DIM),
                kind+"_length": np.asarray(lengths,np.float32), kind+"_edge": np.asarray(borders,bool),
                kind+"_contained": overlaps,
            })
        return descriptor
