"""Geographic block holdout with an exclusion buffer between splits."""
import numpy as np
from scipy.ndimage import distance_transform_edt


def block_ids(grid, inside, block_size_m: float) -> np.ndarray:
    """Integer block ID per pixel (-1 outside the study area)."""
    size = round(block_size_m / grid.transform.a)
    rows, cols = np.indices((grid.height, grid.width))
    n_cols = -(-grid.width // size)
    ids = (rows // size) * n_cols + cols // size
    return np.where(inside, ids, -1)


def assign_blocks(ids, fractions: dict, seed: int) -> dict[int, str]:
    """Randomly assign whole blocks to train/val/test."""
    ids = np.sort(np.asarray(ids))
    order = np.random.default_rng(seed).permutation(ids)
    n_train = round(fractions["train"] * len(ids))
    n_val = round(fractions["val"] * len(ids))
    names = ["train"] * n_train + ["val"] * n_val + ["test"] * (len(ids) - n_train - n_val)
    return {int(b): s for b, s in zip(order, names)}


def split_raster(blocks, inside, cfg: dict, pixel_size: float) -> np.ndarray:
    """Split label per pixel; pixels too close to a later split become 'buffer'.

    The delivered 30 m thermal grid is resampled from ~100 m detectors, so pixels
    on either side of a block edge share signal. Train pixels within `buffer_m` of
    any val/test pixel, and val pixels within `buffer_m` of any test pixel, are
    dropped. Test blocks stay whole.
    """
    lookup = assign_blocks(np.unique(blocks[inside]), cfg["fractions"], cfg["seed"])
    labels = np.full(blocks.shape, "outside", dtype="<U7")
    for b, s in lookup.items():
        labels[blocks == b] = s
    out = labels.copy()
    for split, protected in (("train", ("val", "test")), ("val", ("test",))):
        distance = distance_transform_edt(~np.isin(labels, protected)) * pixel_size
        out[(labels == split) & (distance <= cfg["buffer_m"])] = "buffer"
    return out
