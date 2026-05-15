"""Shared test fixtures."""

import sys
from pathlib import Path

import pytest
import numpy as np

# Make package importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
