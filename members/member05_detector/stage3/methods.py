"""Five-class template matching, silhouette verification, and contained-instance suppression."""
from dataclasses import dataclass
import sys

import numpy as np
from scipy.spatial.distance import cdist

from vision import ASSETS, SHAPE_DIM, bbox_ios


K = 5
CATALOGUE = (1, 2, 3, 4, 5)
SHAPE_FLOORS = np.array([0.12]*8 + [0.04, 0.04, 0.06, 0.10])
BOX_IOS = 0.90
MASK_IOS = 0.75


def nearest_average(distance):
    k = min(K, distance.shape[1])
    if k == 0:
        raise ValueError("Empty catalogue template bank")
    return np.partition(distance, k-1, axis=1)[:, :k].mean(axis=1)


def robust_width(values):
    q25, q75 = np.quantile(values, (0.25,0.75), axis=0)
    return np.maximum((q75-q25)/1.349, SHAPE_FLOORS)


def nut_to_washer_ratio(train, kind):
    differences = []
    for case in train:
        lengths = case[kind+"_length"]
        good = np.isfinite(lengths)
        nuts = lengths[(case["ids"] == 4) & good]
        washers = lengths[(case["ids"] == 5) & good]
        if len(nuts) and len(washers):
            differences.append(np.log(np.median(nuts)/np.median(washers)))
    if not differences:
        raise ValueError("No training image contains both reference part types")
    return float(np.median(differences))


def relative_lengths(case, kind, nut_ratio):
    """Leave-one-object-out scale from at least two independent, agreeing nut/washer anchors."""
    measured = case[kind+"_length"]
    ids, boxes, scores = case["ids"], case["boxes"], case["scores"]
    anchors = []
    for index in np.argsort(-scores, kind="stable"):
        if ids[index] not in (4,5) or scores[index] < 0.8 or not np.isfinite(measured[index]):
            continue
        if all(bbox_ios(boxes[index], boxes[a]) < BOX_IOS for a in anchors):
            anchors.append(index)
    result = np.full(len(ids), np.nan)
    for i, length in enumerate(measured):
        if not np.isfinite(length):
            continue
        others = [a for a in anchors if a != i and bbox_ios(boxes[i], boxes[a]) < BOX_IOS]
        if len(others) < 2:
            continue
        logs = [np.log(measured[a]) - (nut_ratio if ids[a] == 4 else 0.) for a in others]
        center = np.median(logs)
        if np.median(np.abs(logs-center)) <= np.log(1.20):
            result[i] = np.log(length)-center
    return result


@dataclass
class Reference:
    kind: str
    ids: np.ndarray
    groups: np.ndarray
    dino: np.ndarray
    shape: np.ndarray
    shape_scales: np.ndarray
    length_centers: np.ndarray
    nut_ratio: float
    limits: np.ndarray

    @classmethod
    def fit(cls, train, kind):
        ratio = nut_to_washer_ratio(train, kind)
        ids = np.concatenate([c["ids"] for c in train])
        keep = ids != 0
        groups = np.concatenate([np.full(len(c["ids"]),c["scene"],dtype="U64") for c in train])[keep]
        dino = np.concatenate([c[kind+"_dino"] for c in train])[keep]
        shape = np.concatenate([c[kind+"_shape"] for c in train])[keep]
        lengths = np.concatenate([relative_lengths(c,kind,ratio) for c in train])[keep]
        ids = ids[keep]
        scales = np.ones((6,SHAPE_DIM))
        centers = np.zeros(6)
        for cid in CATALOGUE:
            valid = (ids == cid) & np.isfinite(shape).all(axis=1)
            scales[cid] = robust_width(shape[valid])
            centers[cid] = np.nanmedian(lengths[ids == cid])
        return cls(kind,ids,groups,dino,shape,scales,centers,ratio,np.ones((3,5)))

    def distances(self, case, exclude_group=None):
        query = case[self.kind+"_dino"]
        shape = case[self.kind+"_shape"]
        geometry_available = np.isfinite(shape).all(axis=1)
        length = relative_lengths(case,self.kind,self.nut_ratio)
        scores = np.full((len(query),3,5), np.nan)
        for col, cid in enumerate(CATALOGUE):
            members = self.ids == cid
            if exclude_group is not None:
                members &= self.groups != exclude_group
            cosine_dist = 1 - np.clip(query @ self.dino[members].T,-1,1)
            scores[:,0,col] = nearest_average(cosine_dist)
            geometric = members & np.isfinite(self.shape).all(axis=1)
            if geometry_available.any():
                scale = self.shape_scales[cid]
                dist = cdist(shape[geometry_available]/scale, self.shape[geometric]/scale)
                scores[geometry_available,1,col] = nearest_average(dist) / np.sqrt(SHAPE_DIM)
            scores[:,2,col] = np.abs(length-self.length_centers[cid])
        return scores

    def calibrate(self, train, validation, validation_labels):
        """Limits protect correct dev detections and capture variation across training scene groups."""
        train_values = [[] for _ in CATALOGUE]
        val_values = [[] for _ in CATALOGUE]
        for cases, buckets, crossfit in ((train,train_values,True),(validation,val_values,False)):
            for case in cases:
                values = self.distances(case, case["scene"] if crossfit else None)
                labels = case["ids"] if crossfit else validation_labels[case["image_id"]]
                for col,cid in enumerate(CATALOGUE):
                    if np.any(labels == cid):
                        buckets[col].append(values[labels == cid,:,col])
        for col in range(5):
            a = np.concatenate(train_values[col])
            b = np.concatenate(val_values[col])
            for signal in range(3):
                ta = a[:,signal][np.isfinite(a[:,signal])]
                vb = b[:,signal][np.isfinite(b[:,signal])]
                if not len(ta) or not len(vb):
                    raise ValueError(f"Missing calibration support {self.kind} class {col+1}, signal {signal}")
                floor = 0.08 if signal == 2 else 1e-4
                self.limits[signal,col] = max(np.quantile(ta,.975), vb.max(), floor) + 1e-5

    def normalized(self, case):
        scores = self.distances(case) / self.limits[None,:,:]
        template = scores[:,0,:]
        # Absence of a reliable mask/scale supplies no grounds to veto a class.
        geometry = np.maximum(np.nan_to_num(scores[:,1,:],nan=0.),np.nan_to_num(scores[:,2,:],nan=0.))
        return template, geometry

    def save(self, path):
        np.savez_compressed(path, kind=self.kind, ids=self.ids, groups=self.groups, dino=self.dino,
                            shape=self.shape, shape_scales=self.shape_scales, length_centers=self.length_centers,
                            nut_ratio=self.nut_ratio, limits=self.limits)

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as d:
            return cls(str(d["kind"].item()), d["ids"],d["groups"],d["dino"],d["shape"],d["shape_scales"],
                       d["length_centers"],float(d["nut_ratio"]),d["limits"])


def verified_ids(original, ratios):
    """Preserve a supported original label; otherwise choose a supported class or reject to zero."""
    ids = original.copy()
    for i,cid in enumerate(original):
        if cid == 0 or ratios[i,cid-1] <= 1:
            continue
        best = int(np.argmin(ratios[i]))
        ids[i] = best+1 if ratios[i,best] <= 1 else 0
    return ids


def retain_instances(case, kind, dedup, edge):
    available = [i for i in range(len(case["ids"])) if not edge or not case[kind+"_edge"][i]]
    if dedup == "off" or len(available) < 2:
        return available
    if dedup == "box":
        import torch
        runtime = str(ASSETS/"sahi_runtime")
        if runtime not in sys.path:
            sys.path.insert(0,runtime)
        from sahi.postprocess.combine import batched_nms
        items = np.column_stack((case["boxes"],case["scores"],case["ids"])).astype(np.float32)
        kept = batched_nms(torch.from_numpy(items[available]),match_metric="IOS",match_threshold=BOX_IOS)
        return sorted(available[i] for i in kept)
    if dedup != "mask":
        raise ValueError(f"Unknown duplicate filter {dedup}")
    kept = []
    for i in sorted(available,key=lambda i:-case["scores"][i]):
        if any(case["ids"][i] == case["ids"][j] and case[kind+"_contained"][i,j] >= MASK_IOS for j in kept):
            continue
        kept.append(i)
    return sorted(kept)


def classify(case, kind, scores, verifier, dedup="off", edge=False):
    template, geometry = scores
    ids = case["ids"]
    if verifier == "template":
        ids = verified_ids(ids, template)
    elif verifier == "geometry":
        ids = verified_ids(ids, geometry)
    elif verifier == "joint":
        ids = verified_ids(ids, np.maximum(template, geometry))
    elif verifier == "agreement":
        visual = verified_ids(ids,template)
        geometric = verified_ids(ids,geometry)
        ids = np.where(visual == geometric, visual, ids)
    elif verifier != "off":
        raise ValueError(f"Unknown verifier {verifier}")
    kept = retain_instances(case,kind,dedup,edge)
    return [{"source_index": int(i), "original_class_id": int(case["ids"][i]),
             "class_id": int(ids[i]), "bbox": case["boxes"][i].tolist(), "score": float(case["scores"][i])}
            for i in kept]
