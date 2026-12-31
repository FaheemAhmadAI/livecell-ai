"""Segmentation inference: U-Net + watershed, Cellpose baseline wrapper."""
import numpy as np

try:
    from skimage.filters import threshold_otsu
    from skimage.morphology import opening, disk, remove_small_objects
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    from scipy import ndimage as ndi
except ImportError:
    threshold_otsu = None


def otsu_mask(image):
    """Simple Otsu baseline, returns binary mask 0/1."""
    if threshold_otsu is None:
        raise ImportError("scikit-image is required")
    thresh = threshold_otsu(image)
    mask = image > thresh
    mask = opening(mask, disk(2))
    mask = remove_small_objects(mask, min_size=10)
    return mask.astype(np.float32)


def watershed_instances(binary_mask):
    """Split touching cells with watershed. Returns labelled image, 0 background, 1..N cells."""
    if threshold_otsu is None:
        raise ImportError("scikit-image is required")
    distance = ndi.distance_transform_edt(binary_mask)
    coords = peak_local_max(distance, min_distance=5, labels=binary_mask)
    mask = np.zeros(distance.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndi.label(mask)
    labels = watershed(-distance, markers, mask=binary_mask)
    return labels


def cellpose_segment(image, diameter=None):
    """Cellpose baseline, if cellpose is installed. Returns labelled image."""
    try:
        from cellpose import models
    except ImportError:
        raise ImportError("cellpose is not installed. Run: pip install cellpose")
    model = models.Cellpose(model_type="cyto")
    masks, _, _, _ = model.eval(image, diameter=diameter, channels=[0, 0])
    return masks


def count_cells(labelled):
    return int(labelled.max())
