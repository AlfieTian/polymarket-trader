"""Read-only Polygon RPC selection. No signing or transaction retry policy.

Web3's default HTTP retry/backoff can multiply a timeout fivefold. Disable it
here: failover is explicit and bounded to one attempt per endpoint per read.
Never log exception strings or URLs (private RPC URLs may contain credentials).
"""
import logging
import time

from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

logger = logging.getLogger(__name__)
# polygon-rpc.com now returns HTTP 401 without credentials.
POLYGON_RPC_URLS = (
    "https://polygon-bor-rpc.publicnode.com",
    "https://polygon.drpc.org",
)
RPC_TIMEOUT = 3
RPC_COOLDOWN = 15


class PolygonRPCPool:
    def __init__(self, urls=POLYGON_RPC_URLS):
        self.urls = tuple(urls)
        self.failed_until = {}
        self.active = None

    def fail(self):
        if self.active is not None:
            self.failed_until[self.active] = time.monotonic() + RPC_COOLDOWN
        self.active = None

    def connect(self):
        for index, url in enumerate(self.urls):
            if self.failed_until.get(index, 0) > time.monotonic():
                continue
            try:
                candidate = Web3(Web3.HTTPProvider(
                    url, request_kwargs={"timeout": RPC_TIMEOUT},
                    exception_retry_configuration=None,
                ))
                candidate.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
                # chain_id is authoritative; web3_clientVersion alone can succeed
                # on a wrong network. Both must pass before exposing contracts.
                if candidate.eth.chain_id != 137:
                    raise ValueError("wrong_chain")
                if not candidate.is_connected():
                    raise ConnectionError("not_connected")
                self.active = index
                return candidate
            except Exception as exc:
                self.failed_until[index] = time.monotonic() + RPC_COOLDOWN
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None)
                logger.warning("Polygon RPC endpoint #%d unavailable (%s, HTTP %s)",
                               index, type(exc).__name__, status)
        raise ConnectionError("All Polygon RPC endpoints unavailable or cooling down")
