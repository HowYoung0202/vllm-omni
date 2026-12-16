# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Apply DIFFUSION_REQUEST_TIMEOUT to aiohttp client sessions in benchmark subprocesses.

run_campaign.sh puts this directory on PYTHONPATH only for the pytest/benchmark
run, so Python imports this sitecustomize at startup. When the environment
variable is unset (or aiohttp is not installed) it does nothing.
"""

from __future__ import annotations

import asyncio
import os

_raw = os.environ.get("DIFFUSION_REQUEST_TIMEOUT")
if _raw:
    try:
        _timeout = float(_raw)
    except ValueError:
        _timeout = 0.0
    if _timeout > 0:
        try:
            import aiohttp

            _orig_init = aiohttp.ClientSession.__init__

            def _patched_init(self, *args, **kwargs):
                if kwargs.get("timeout") is None:
                    kwargs["timeout"] = aiohttp.ClientTimeout(total=_timeout)
                _orig_init(self, *args, **kwargs)

            aiohttp.ClientSession.__init__ = _patched_init  # type: ignore[method-assign]

            _orig_request = getattr(aiohttp.ClientSession, "_request", None)
            if callable(_orig_request):
                _orig_request_fn = _orig_request

                async def _patched_request(self, *args, **kwargs):
                    try:
                        return await _orig_request_fn(self, *args, **kwargs)
                    except asyncio.TimeoutError as exc:
                        raise TimeoutError(f"request timed out after {_timeout:g}s") from exc

                aiohttp.ClientSession._request = _patched_request  # type: ignore[method-assign]
        except Exception:
            pass
