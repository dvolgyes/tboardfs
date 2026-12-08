"""Hypothesis profiles: ``ci`` by default, ``fuzz`` with ``--hypothesis-profile=fuzz``."""

from hypothesis import HealthCheck, settings

_SLOW = [HealthCheck.too_slow, HealthCheck.data_too_large]
settings.register_profile(
    "ci", max_examples=40, deadline=None, suppress_health_check=_SLOW
)
settings.register_profile(
    "fuzz", max_examples=20_000, deadline=None, suppress_health_check=_SLOW
)
settings.load_profile("ci")
