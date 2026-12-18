"""Capabilities of kt-kernel inference methods.

Pure Python: this module must stay importable without torch or the native
``kt_kernel_ext`` extension, because ``kt run`` imports it on machines where
the CLI runs without loading the extension.

``WEIGHT_SCALE_BUFFER_WRITE_METHODS`` is intentionally conservative: it lists a
method only when EVERY backend it can select implements C++ ``write_weight_scale_to_buffer``.

Excluded methods:
- ``AMXINT4``, ``AMXINT8``, ``LLAMAFILE``, ``MOE_INT4``, ``MOE_INT8``: no
  Python wrapper helper exists for them at all.
- ``GPTQ_INT4`` and ``SYCL_GPTQ_INT4``: every backend throws (their C++
  ``write_weight_scale_to_buffer`` is "not yet implemented").
- ``RAWINT4``: AMX/AVX2 backends implement it, but the AVX-VNNI backend that
  ``_select_rawint4_backend`` may auto-select throws
  ("AVX-VNNI-256 RAWINT4 write_weight_scale_to_buffer not yet implemented").
"""

from __future__ import annotations

WEIGHT_SCALE_BUFFER_WRITE_METHODS = frozenset(
    {
        "FP8",
        "BF16",
        "FP8_PERCHANNEL",
        "MXFP4",
        "NVFP4",
        "MXFP8",
    }
)


def supports_weight_scale_buffer_write(method: str) -> bool:
    """Return whether ``method``'s backends can write expert weight scales into GPU buffers."""
    return method in WEIGHT_SCALE_BUFFER_WRITE_METHODS
