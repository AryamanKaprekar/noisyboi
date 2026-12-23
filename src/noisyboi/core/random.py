"""Independent random streams, so that changing one stage leaves the others' noise as it was."""

import zlib

import numpy as np


def stream(seed: int, *names: str) -> np.random.Generator:
    key = tuple(zlib.crc32(name.encode()) for name in names)
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
