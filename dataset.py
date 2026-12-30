"""Prepare 64 x 64 hand crops from the original evaluation archives."""
import argparse
import io
import json
from tempfile import NamedTemporaryFile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path("data")


def project(xyz, K):
    p = xyz @ K.transpose(0, 2, 1)
    assert (p[..., 2] > 0).all()
    return p[..., :2] / p[..., 2:]


def crop(image, box, size=64):
    x, y, side = box
    # PIL uses pixel edges. An image pixel center i has edge coordinate i+0.5.
    return np.asarray(
        image.convert("RGB").transform(
            (size, size),
            Image.Transform.EXTENT,
            (x + 0.5, y + 0.5, x + side + 0.5, y + side + 0.5),
            Image.Resampling.BILINEAR,
        )
    )


def square(xy):
    lo, hi = xy.min(0), xy.max(0)
    side = 1.25 * max(hi - lo)
    return np.r_[(lo + hi - side) / 2, side]


def freihand(data_dir):
    with zipfile.ZipFile(data_dir / "FreiHAND_pub_v2_eval.zip") as z:

        def read(field):
            return np.array(json.loads(z.read(f"evaluation_{field}.json")))

        xy = project(read("xyz"), read("K"))
        boxes = np.array([square(points) for points in xy])
        images = np.empty((len(xy), 64, 64, 3), dtype=np.uint8)
        for i, box in enumerate(boxes):
            raw = z.read(f"evaluation/rgb/{i:08}.jpg")
            with Image.open(io.BytesIO(raw)) as image:
                images[i] = crop(image, box)
    return images, xy, boxes, np.ones(xy.shape[:2], bool)


def wholebody(data_dir):
    with (data_dir / "coco_wholebody_val_v1.0.json").open() as f:
        d = json.load(f)
    names = {a["id"]: a["file_name"] for a in d["images"]}
    samples = []
    for ann in d["annotations"]:
        idx = ann["image_id"]
        for hand in ["lefthand_", "righthand_"]:
            if not ann[hand + "valid"]:
                continue
            xyv = np.array(ann[hand + "kpts"]).reshape(21, 3)
            x, y, w, h = ann[hand + "box"]
            if min(w, h) <= 0 or not (xyv[:, 2] > 0).any():
                continue
            side = 1.25 * max(w, h)
            box = [x + (w - side) / 2, y + (h - side) / 2, side]
            samples.append((idx, xyv, box))
    if not samples:
        raise ValueError("Empty split")
    images = np.empty((len(samples), 64, 64, 3), "u1")
    # Decode each source image once, following ZIP order to avoid random disk seeks.
    by_id = {}
    for k, (idx, _, box) in enumerate(samples):
        by_id.setdefault(idx, []).append((k, box))

    def store(idx, src):
        with Image.open(src) as image:
            for k, box in by_id[idx]:
                images[k] = crop(image, box)

    with zipfile.ZipFile(data_dir / "val2017.zip") as z:
        paths = {i: f"val2017/{names[i]}" for i in by_id}
        for i in sorted(paths, key=lambda i: z.getinfo(paths[i]).header_offset):
            store(i, io.BytesIO(z.read(paths[i])))
    _, xyv, boxes = zip(*samples)
    xyv = np.array(xyv)
    return images, xyv[:, :, :2], np.array(boxes), xyv[:, :, 2] > 0


def load(dataset, data_dir=DATA):
    path = data_dir / f"{dataset}_test.npz"
    if not path.exists():
        prepare(dataset, data_dir)
    with np.load(path) as data:
        return tuple(data[k] for k in ("X", "y", "valid"))


def prepare(dataset, data_dir):
    loader = {"freihand": freihand, "wholebody": wholebody}[dataset]
    try:
        images, xy, boxes, valid = loader(data_dir)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing {exc.filename}. Run bash scripts/download_eval_data.sh {dataset} \"{data_dir}\""
        ) from exc
    target = (xy - boxes[:, None, :2]) / boxes[:, None, 2:]
    path = data_dir / f"{dataset}_test.npz"
    with NamedTemporaryFile(dir=data_dir, suffix=".npz", delete=False) as temp:
        tmp = Path(temp.name)
        try:
            np.savez(temp, X=images, y=target, valid=valid)
            temp.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{path}: {len(images)} crops, {valid.sum()} valid joints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["freihand", "wholebody"])
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    prepare(args.dataset, args.data_dir)
