"""BMD Guest transport relay (separate from the BMD Compute application).

See ``docs/guest_relay.md``. The relay imports only :mod:`compute_api.auth`
from BMD Compute, for token verification, and serves none of Compute's routes.
"""
