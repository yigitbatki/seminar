"""Control for ConRFT's pretrained part: Octo with its weights shuffled inside every tensor.

The architecture and each tensor's weight distribution stay the same, but everything learned in
pretraining is gone. In ConRFT's public code the policy sees the images only through the frozen
Octo embedding, so this tests how much the pretrained model contributes. Turned on with
CONRFT_OCTO_INIT=scrambled (config.py); the shuffle is seeded, so the demo recording, the learner,
the actor and the evaluation all use the same weights.
"""
import zlib

import jax
import numpy as np


def scramble(params, seed=0):
    def shuffle(path, x):
        x = np.asarray(x)
        rng = np.random.default_rng([seed, zlib.crc32(jax.tree_util.keystr(path).encode())])
        return rng.permutation(x.reshape(-1)).reshape(x.shape)
    return jax.tree_util.tree_map_with_path(shuffle, params)


def scramble_loaded_octo():
    """Makes OctoModel.load_pretrained return the scrambled model from now on."""
    from octo.model.octo_model import OctoModel
    load = OctoModel.load_pretrained
    if getattr(load, "scrambled", False):
        return

    def load_scrambled(*args, **kwargs):
        model = load(*args, **kwargs)
        print("Octo's pretrained weights are scrambled (CONRFT_OCTO_INIT=scrambled)", flush=True)
        return model.replace(params=scramble(model.params))

    load_scrambled.scrambled = True
    OctoModel.load_pretrained = load_scrambled
