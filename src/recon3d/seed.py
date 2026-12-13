"""Seed NumPy and OpenCV. OpenCV's RANSAC uses its own generator."""

from __future__ import annotations

import random

import cv2
import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(int(seed))
