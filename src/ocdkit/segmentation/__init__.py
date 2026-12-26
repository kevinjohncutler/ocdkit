"""From flow and distance fields to labeled cells, and back: the N-dimensional core of mask reconstruction.

``compute_masks`` turns a network's flow and distance into labels, ``masks_to_flows`` makes those fields from labels, and
``affinity`` holds the graph of links between neighboring pixels. Everything works on NumPy arrays or torch tensors, on the
processor or a GPU, in any number of dimensions.
"""

from ..load import enable_submodules

enable_submodules(__name__)
