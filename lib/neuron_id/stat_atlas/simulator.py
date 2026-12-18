# -*- coding: utf-8 -*-
"""Atlas loaders (``.mat`` and ``.npz``) and GMM worm simulator.

``load_atlas`` and ``simulate_gmm`` originated in ``amin-nejat/stat-atlas``
(https://github.com/amin-nejat/stat-atlas, Varol et al. 2020, MICCAI);
``simulate_gmm`` was fixed in this repository to apply one rigid rotation per
worm. ``load_atlas_npz`` was added in this repository to load ``.npz``-converted
atlases from ``focolab/NWBelegans`` (https://github.com/focolab/NWBelegans,
``NWB_atlas.ipynb``). Upstream ``amin-nejat/stat-atlas`` does not specify an
explicit license file; copyright for the upstream code remains with the
original authors.

Created on Fri Jul  3 14:13:09 2020

@author: Amin
"""

from os import PathLike
from typing import cast

from scipy.io import loadmat

import numpy as np
from numpy.lib.npyio import NpzFile
import scipy as sp

from .neuron import Neuron
from .image import Image


# %%
def load_atlas(file, bodypart):
    """Load worm's atlas file

    Args:
        file (std): File address of the file to be loaded
        bodypart (str): Worm's body part ('head','tail')

    Returns:
        mu (np.ndarray): Nx(3+C) where N is the number of neurons and C
            is the number of color channles.  Each row corresponds to the
            position and color of one neuron
        sigma (np.ndarray): Nx(3+C)x(3+C) covariances
        names (list): String array containing the names of the neurons
        bodypart (std): Same as the input bodypart
    """

    content = loadmat(file, simplify_cells=True)

    mu = content["atlas"][bodypart]["model"]["mu"]
    sigma = content["atlas"][bodypart]["model"]["sigma"]
    names = content["atlas"][bodypart]["N"]

    mu[:, :3] = mu[:, :3] - 1  # Matlab to Python

    atlas = {"mu": mu, "sigma": sigma, "names": names, "bodypart": bodypart}
    return atlas


def load_atlas_npz(
    file: str | PathLike[str],
) -> dict[str, np.ndarray | list[str] | str]:
    """Load an atlas saved as .npz, e.g. the multi-dataset atlases from
    focolab/NWBElegans (NWB_atlas.ipynb) converted from their pickles.

    Args:
        file (str): File address of the .npz atlas

    Returns:
        atlas (dict): Same layout as load_atlas: mu (Nx(3+C)), sigma
            ((3+C)x(3+C)xN), names (list), bodypart (str). Other arrays in
            the file are passed through, with 0-d string arrays (e.g.
            description, source) returned as str.
    """
    with cast(NpzFile, np.load(file, allow_pickle=False)) as content:
        missing = {"mu", "sigma", "names", "bodypart"} - set(content.files)
        if missing:
            raise ValueError(f"{file!s} is missing atlas arrays: {sorted(missing)}")

        atlas: dict[str, np.ndarray | list[str] | str] = {}
        for key in content.files:
            value: np.ndarray = content[key]
            atlas[key] = (
                str(value) if value.ndim == 0 and value.dtype.kind == "U" else value
            )

    atlas["names"] = [str(n) for n in atlas["names"]]
    return atlas


# %%
def simulate_gmm(atlas, n_samples=10):
    """Simulate worms by sampling each neuron from its Normal distribution in
    the atlas, then rotating each worm by one random rotation about the origin

    Args:
        atlas (dict): Pre-trained statistical atlas
        n_samples (int): Number of worms to be generated

    Returns:
        ims (list): n_samples Images, each with all atlas neurons annotated
    """

    # Sampling data
    C = atlas["mu"].shape[1] - 3  # Number of colors
    K = atlas["mu"].shape[0]  # Number of components

    mu = np.zeros((K, C + 3, n_samples))
    for k in range(K):
        sample = (
            np.asarray(
                sp.stats.multivariate_normal.rvs(
                    mean=atlas["mu"][k], cov=atlas["sigma"][..., k], size=n_samples
                )
            )
            .reshape(n_samples, -1)
            .T
        )
        mu[k, :, :] = sample

    # One rigid rotation per worm, shared by all of its neurons
    for n in range(n_samples):
        R = sp.spatial.transform.Rotation.random().as_matrix()
        mu[:, :3, n] = mu[:, :3, n] @ R.T

    #  Creating Images
    ims = []
    for n in range(n_samples):
        neurons = []
        for k in range(len(atlas["names"])):
            neuron = Neuron()
            # Neuron position & color
            neuron.position = mu[k, :3, n]
            neuron.color = mu[k, 3:, n]
            neuron.color_readout = mu[k, 3:, n]

            # User neuron ID
            neuron.annotation = atlas["names"][k]
            neuron.annotation_confidence = 0.99

            neurons.append(neuron)

        im = Image(atlas["bodypart"], neurons)
        ims.append(im)

    return ims
