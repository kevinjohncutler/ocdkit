"""Common imports for ocdkit.segmentation subpackage."""

import logging
import time
from typing import Sequence

import numpy as np
import torch
import scipy
from scipy.ndimage import binary_dilation, binary_fill_holes, label, maximum_filter1d, mean, zoom
from scipy.spatial import cKDTree
from skimage import filters, measure
from skimage.segmentation import find_boundaries

import ncolor
import fastremap
import edt
from numba import njit
from tqdm import trange
from ndbscan import DBSCAN as new_DBSCAN

from ..array import get_module, normalize_field, normalize99, divergence, torch_norm
from ..array.morphology import hysteresis_threshold as _hysteresis_threshold_torch
from ..array.spatial import boundary_to_masks, get_neigh_inds, get_neighbors, kernel_setup, masks_to_affinity
from ..array.union_find import cc_union_find as _cc_union_find
from ..io import Result
from ..logging import set_color
from ..utils.gpu import ensure_torch, torch_and, torch_CPU, torch_GPU

# not get_logger, which sets up the log output of the whole process: that is up to the program that imports this
core_logger = logging.getLogger("ocdkit.segmentation")
set_color("ocdkit.segmentation", "#5c9edc")
