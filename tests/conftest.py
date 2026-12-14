import os
import pytest
import needle as ndl


@pytest.fixture(params=["cpu_numpy", "cpu", "cuda", "metal"])
def device(request):
    """Each needle backend in turn; skipped when unavailable unless NEEDLE_REQUIRE_<NAME>=1."""
    result = getattr(ndl, request.param)()
    if not result.enabled():
        if os.environ.get(f"NEEDLE_REQUIRE_{request.param.upper()}") == "1":
            pytest.fail(f"{request.param} validation required but backend unavailable")
        pytest.skip(f"{request.param} backend unavailable")
    return result
