''' pytest setup: draw figures headlessly and close them after each test'''
from collections.abc import Iterator

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pytest


################################################################################
@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    ''' Close every figure a test (or a docstring example) opens'''
    yield
    plt.close('all')
