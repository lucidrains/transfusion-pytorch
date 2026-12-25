from __future__ import annotations

import os
import threading
from typing import Any

# lazy optional nim kernels via nimporter_plus (pure-python fallback when unavailable)

_nim_fast_ops: Any = None
_nim_loaded: bool = False
_nim_lock = threading.Lock()

def _use_nim_enabled() -> bool:
    return os.environ.get('TRANSFUSION_USE_NIM', '1').strip().lower() not in ('0', 'false', 'no', 'off')

def get_nim_fast_ops() -> Any:
    global _nim_fast_ops, _nim_loaded

    if not _use_nim_enabled():
        return None

    if _nim_loaded:
        return _nim_fast_ops

    with _nim_lock:
        if _nim_loaded:
            return _nim_fast_ops

        try:
            import numpy # noqa: F401 - tensor_buffer relies on torch.Tensor.numpy()
            os.environ.setdefault('NIMPORTER_COMPILER_ARGS', '-d:release')

            import nimporter_plus # noqa: F401
            from transfusion_pytorch.nim import fast_ops

            _nim_fast_ops = fast_ops
        except Exception:
            _nim_fast_ops = None
        finally:
            _nim_loaded = True

    return _nim_fast_ops

def tensor_buffer(t: Any) -> Any:
    try:
        return t.numpy()
    except Exception:
        return None
