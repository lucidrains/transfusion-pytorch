import os
import torch

def pytest_configure(config):
    if os.environ.get('PYTEST_XDIST_WORKER'):
        torch.set_num_threads(1)
