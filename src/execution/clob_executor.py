"""
CLOB Order Execution Layer

Places and manages orders on Polymarket's Central Limit Order Book.
Supports dry-run mode for safe testing.
"""

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_CEILING

import httpx

logger = logging.getLogger(__name__)

# Polymarket v2 exchange contracts that settle SELLs of conditional tokens.
# A SELL is rejected ("not enough balance / allowance ... allowance: 0") unless
# the wallet has run ERC-1155 setApprovalForAll for the matching operator.
# Standard markets route through the CTF Exchange; neg-risk through the Neg Risk
# CTF Exchange. Set these via scripts/fix_ctf_approval.py.
CTF_EXCHANGE_V2 = "0xE111180000d2663C0091e4f400237545B87B996B"
NEG_RISK_CTF_EXCHANGE_V2 = "0xe2222d279d744050d28e00520010520000310F59"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


@dataclass
class Order:
    order_id: str
    token_id: str
    side: OrderSide
    price: float
    size: float
    status: OrderStatus = OrderStatus.PENDING
    filled_size: float = 0.0
    filled_avg_price: float = 0.0
    created_at: float = field(default_factory=time.time)
    dry_run: bool = False
    error_reason: str = ""  # set on FAILED orders: "allowance" for missing approval, else ""
    submission_state: str = "not_submitted"  # not_submitted / unknown / accepted / rejected
    fill_quantity_known: bool = False  # certainty of the latest cumulative snapshot

    def __post_init__(self):
        if self.dry_run:
            self.fill_quantity_known = True

    @property
    def is_active(self) -> bool:
        return self.status in (OrderStatus.PENDING, OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)

    @property
    def fill_pct(self) -> float:
        return (self.filled_size / self.size * 100) if self.size > 0 else 0


class CLOBExecutor:
    """Polymarket CLOB executor with full BUY/SELL support, tick_size, neg_risk."""

    # Order statuses that count as "still on the book" — a v2 CLOB order may be
    # reported under any of these. Used for both stale-order cancellation and
    # live-order listing so the two never diverge.
    _LIVE_ORDER_STATUSES = {"LIVE", "OPEN", "PENDING", "PARTIALLY_FILLED"}

    def __init__(
        self,
        clob_url: str = "https://clob.polymarket.com",
        private_key: str = "",
        api_key: str = "",
        api_secret: str = "",
        api_passphrase: str = "",
        wallet_address: str = "",
        dry_run: bool = True,
        max_position_usdc: float = 100.0,
    ):
        self.clob_url = clob_url
        self.private_key = private_key
        self.api_key = api_key
        self.api_secret = api_secret
        self.api_passphrase = api_passphrase
        self.wallet_address = wallet_address
        self.dry_run = dry_run
        self.max_position_usdc = max_position_usdc
        self._orders: dict[str, Order] = {}
        self._clob_client = None
        # Cache: condition_id → {tick_size, neg_risk}
        self._market_meta: dict[str, dict] = {}

    def _parse_amount(self, value) -> float:
        """Best-effort parse for balance/allowance numeric values."""
        try:
            if value is None:
                return 0.0
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                return float(value)
            if isinstance(value, dict):
                # Common nested shapes
                for key in ("balance", "available", "total", "allowance", "approved"):
                    if key in value:
                        return self._parse_amount(value.get(key))
        except Exception:
            return 0.0
        return 0.0

    def get_balance_allowance(self, asset_type: str, token_id: str = "") -> dict:
        """Fetch balance/allowance from CLOB (best-effort).

        Uses update_balance_allowance (which syncs from chain AND returns the value)
        so we never read stale cache. Falls back to get_balance_allowance if needed.
        """
        if self.dry_run:
            return {"balance": float("inf"), "allowance": float("inf")}

        self._init_clob_client()
        if not self._clob_client:
            return {"balance": 0.0, "allowance": 0.0}

        try:
            from py_clob_client_v2 import BalanceAllowanceParams, AssetType

            if asset_type.upper() == "COLLATERAL":
                params = BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=0)
            else:
                params = BalanceAllowanceParams(
                    asset_type=AssetType.CONDITIONAL, token_id=token_id, signature_type=0
                )

            # Prefer update_balance_allowance: syncs CLOB from chain and returns current value
            result = None
            if hasattr(self._clob_client, "update_balance_allowance"):
                try:
                    result = self._clob_client.update_balance_allowance(params=params)
                    if not result:  # empty string or None
                        result = None
                except Exception as ue:
                    logger.debug(f"update_balance_allowance failed, falling back: {ue}")

            if result is None:
                result = self._clob_client.get_balance_allowance(params=params)
            
            logger.debug(f"Balance/allowance raw result: {result}")

            if isinstance(result, dict):
                balance = self._parse_amount(result.get("balance"))
                allowance = self._parse_amount(result.get("allowance"))
            else:
                balance = self._parse_amount(result)
                allowance = self._parse_amount(result)

            return {"balance": balance, "allowance": allowance}
        except Exception as e:
            logger.warning(f"Balance/allowance fetch failed: {e}")
            return {"balance": 0.0, "allowance": 0.0}

    def _reset_web3(self):
        """Reset Web3 connection (call after SSL/connection errors)."""
        if hasattr(self, "_rpc_pool"):
            self._rpc_pool.fail()
        self._w3 = None
        self._w3_checked_at = 0.0
        self._ctf_contract = self._pusd_contract = self._usdc_e_contract = None

    def _ensure_web3(self):
        """Lazily initialize Web3 + contract instances for on-chain reads."""
        if hasattr(self, "_w3") and self._w3 is not None:
            # Verify connection is still alive at most once per 60s
            now = time.monotonic()
            last_check = getattr(self, "_w3_checked_at", 0.0)
            if now - last_check > 60:
                try:
                    if self._w3.eth.chain_id != 137:
                        raise ValueError("Unexpected RPC chain")
                    self._w3_checked_at = now
                except Exception:
                    logger.debug("Web3 connection lost, reconnecting...")
                    self._reset_web3()
        if hasattr(self, "_w3") and self._w3 is not None:
            return
        from web3 import Web3
        from .rpc_health import PolygonRPCPool

        CTF_ADDRESS = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"
        CTF_ABI = [
            {"inputs":[{"name":"account","type":"address"},{"name":"id","type":"uint256"}],"name":"balanceOf","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
            {"inputs":[{"name":"owner","type":"address"},{"name":"operator","type":"address"}],"name":"isApprovedForAll","outputs":[{"name":"","type":"bool"}],"stateMutability":"view","type":"function"},
        ]
        # pUSD: Polymarket's new collateral token (replaced USDC.e)
        PUSD_ADDRESS = "0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB"
        PUSD_ABI = [{"inputs":[{"name":"account","type":"address"}],"name":"balanceOf","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"}]
        # Legacy USDC.e — check as fallback in case funds haven't been migrated
        USDC_E_ADDRESS = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
        USDC_E_ABI = [{"inputs":[{"name":"account","type":"address"}],"name":"balanceOf","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"}]
        if not hasattr(self, "_rpc_pool"):
            self._rpc_pool = PolygonRPCPool()
        self._w3 = self._rpc_pool.connect()
        self._w3_checked_at = time.monotonic()
        self._ctf_contract = self._w3.eth.contract(
            address=Web3.to_checksum_address(CTF_ADDRESS), abi=CTF_ABI
        )
        self._pusd_contract = self._w3.eth.contract(
            address=Web3.to_checksum_address(PUSD_ADDRESS), abi=PUSD_ABI
        )
        self._usdc_e_contract = self._w3.eth.contract(
            address=Web3.to_checksum_address(USDC_E_ADDRESS), abi=USDC_E_ABI
        )

    def _rpc_read(self, read):
        """Retry a failed *read* on the other endpoint, never a transaction.

        Two attempts maximum; failed endpoints cool down across calls. HTTP
        timeouts are finite and provider-level retries are disabled.
        """
        for attempt in range(2):
            try:
                self._ensure_web3()
                return read()
            except Exception:
                self._reset_web3()
                if attempt == 1:
                    raise

    def _onchain_usdc_balance(self, fail_closed: bool = True) -> float | None:
        """Read spendable collateral balance directly from Polygon chain.

        py-clob-client-v2 settles orders in pUSD only, so ONLY the pUSD balance
        is spendable for placing orders. Legacy USDC.e cannot fund a v2 order —
        it must be migrated to pUSD first. We therefore return the pUSD balance
        and merely log USDC.e for visibility (warning if a stale balance lingers).
        Returns balance in USDC (raw / 1e6).
        """
        try:
            from web3 import Web3
            wallet = Web3.to_checksum_address(self.wallet_address)
            pusd_raw = self._rpc_read(lambda: self._pusd_contract.functions.balanceOf(wallet).call())
            balance = pusd_raw / 1e6
            logger.info(f"🔍 On-chain spendable collateral: pUSD=${balance:.4f}")
        except Exception as e:
            logger.warning("On-chain pUSD balance check failed (%s)", type(e).__name__)
            self._reset_web3()  # Force reconnect next call
            return None  # Unknown is never evidence of zero, including BUY checks.

        # USDC.e lookup is informational only (a stale-balance warning). A failure
        # here must NOT fail-close the BUY check — the pUSD balance above stands.
        try:
            usdc_e_raw = self._usdc_e_contract.functions.balanceOf(wallet).call()
            usdc_e_balance = usdc_e_raw / 1e6
            if usdc_e_balance > 0.01 and usdc_e_raw != getattr(self, '_last_legacy_balance_warned', None):
                logger.warning(
                    f"⚠️  ${usdc_e_balance:.4f} legacy USDC.e detected — not spendable "
                    f"on the v2 CLOB. Migrate it to pUSD to make it usable."
                )
            self._last_legacy_balance_warned = usdc_e_raw
        except Exception as e:
            logger.debug("USDC.e (informational) balance check failed (%s)", type(e).__name__)

        return balance

    def _onchain_token_balance(self, token_id: str) -> float | None:
        """Check on-chain ERC-1155 conditional token balance via CTF contract.

        Polymarket's CLOB balance-allowance API is unreliable for conditional tokens
        (returns stale/zero values). We read directly from chain for SELL checks.
        Returns balance in shares (raw / 1e6).
        """
        try:
            from web3 import Web3
            wallet = Web3.to_checksum_address(self.wallet_address)
            token = int(token_id)
            raw = self._rpc_read(lambda: self._ctf_contract.functions.balanceOf(wallet, token).call())
            shares = raw / 1e6
            logger.info(f"🔍 On-chain balance for {token_id[:16]}...: raw={raw}, shares={shares:.4f}")
            return shares
        except Exception as e:
            logger.warning("On-chain token balance check failed (%s)", type(e).__name__)
            self._reset_web3()  # Force reconnect next call
            return None  # RPC failure is unknown, not proof of zero inventory.

    def _onchain_ctf_approved(self, operator: str) -> bool | None:
        """Return whether the wallet has ERC-1155 setApprovalForAll for ``operator``.

        Returns None if the probe itself failed (RPC down) — callers must treat
        None as "unknown", never as "not approved", to avoid false alarms.
        """
        try:
            from web3 import Web3
            wallet = Web3.to_checksum_address(self.wallet_address)
            operator_address = Web3.to_checksum_address(operator)
            return bool(self._rpc_read(lambda:
                self._ctf_contract.functions.isApprovedForAll(wallet, operator_address).call()
            ))
        except Exception as e:
            logger.warning("isApprovedForAll probe failed (%s)", type(e).__name__)
            self._reset_web3()
            return None

    def sell_approval_missing(self, neg_risk: bool = False) -> bool:
        """True ONLY when we positively confirm the exchange lacks ERC-1155
        approval to transfer this wallet's conditional tokens — i.e. every SELL
        of them will be rejected with 'allowance: 0' until setApprovalForAll is
        run. Returns False when approved OR when the probe was inconclusive, so
        a transient RPC failure never parks a healthy position.
        """
        if self.dry_run or not self.wallet_address:
            return False
        operator = NEG_RISK_CTF_EXCHANGE_V2 if neg_risk else CTF_EXCHANGE_V2
        return self._onchain_ctf_approved(operator) is False

    def has_sufficient_balance(
        self,
        side: OrderSide,
        price: float,
        size: float,
        token_id: str = "",
    ) -> bool:
        """Pre-check balance before placing an order.

        BUY: check spendable pUSD balance on-chain (source of truth).
        SELL: check conditional token balance on-chain via CTF contract (CLOB is unreliable here).
        """
        if self.dry_run:
            return True

        if side == OrderSide.BUY:
            needed = size * price
            # Use on-chain spendable pUSD balance as source of truth
            available = self._onchain_usdc_balance(fail_closed=True)
            if available is None or not math.isfinite(available) or available < needed:
                logger.info(
                    f"⏭️  Order skipped: on-chain collateral balance "
                    f"{available!r} < needed ${needed:.4f}"
                )
                return False
            return True

        # SELL: use on-chain CTF balance (CLOB conditional balance is unreliable)
        if not token_id:
            return False  # Cannot prove that the requested tokens are held.

        available = self._onchain_token_balance(token_id)
        logger.info(f"SELL balance check: available={available!r}, needed={size:.4f}, token_id={token_id[:16]}...")
        if available is None or not math.isfinite(available) or available < size:
            logger.warning(
                f"⏭️  Order skipped: on-chain token balance "
                f"{available!r} < needed {size:.4f} shares"
            )
            return False
        return True

    @staticmethod
    def _cancel_confirmed(response, order_id: str) -> bool:
        """Only explicit per-order cancellation acknowledgement is success."""
        if not isinstance(response, dict) or response.get("success") is False:
            return False
        rejected = response.get("not_canceled", response.get("not_cancelled", {}))
        if not isinstance(rejected, (dict, list)) or order_id in rejected:
            return False
        cancelled = response.get("canceled", response.get("cancelled", []))
        return isinstance(cancelled, list) and order_id in cancelled

    def _cancel_remote_ids(self, order_ids: list[str]) -> set[str]:
        if self.dry_run or not self._clob_client:
            return set()
        confirmed = set()
        try:
            response = self._clob_client.cancel_orders(order_ids)
            confirmed = {oid for oid in order_ids if self._cancel_confirmed(response, oid)}
        except Exception as exc:
            logger.warning("Bulk cancellation failed: %s", exc)
        from py_clob_client_v2 import OrderPayload
        for oid in order_ids:
            if oid in confirmed:
                continue
            try:
                if self.dry_run:
                    break
                response = self._clob_client.cancel_order(OrderPayload(orderID=oid))
                if self._cancel_confirmed(response, oid):
                    confirmed.add(oid)
            except Exception as exc:
                logger.warning("Cancellation failed for %s: %s", oid, exc)
        for oid in confirmed:
            if oid in self._orders:
                self._orders[oid].status = OrderStatus.CANCELLED
                # A cancel ACK proves removal, not the final cumulative fill quantity.
                self._orders[oid].fill_quantity_known = False
        return confirmed

    def _cancel_existing_orders(self, token_id: str) -> bool:
        """Fail closed: a replacement requires confirmed cancellation of predecessors."""
        if self.dry_run:
            return True
        if not self._clob_client:
            return False
        try:
            orders = self._clob_client.get_open_orders()
            if not isinstance(orders, list):
                return False
            ids = []
            for order in orders:
                if not isinstance(order, dict):
                    return False
                if str(order.get("asset_id", "")) != token_id:
                    continue
                status = str(order.get("status") or order.get("state") or "").upper()
                if status in {"CANCELLED", "CANCELED", "FILLED", "MATCHED", "FAILED", "REJECTED"}:
                    continue
                oid = order.get("id") or order.get("orderID")
                if not oid:
                    return False
                ids.append(str(oid))
            return not ids or self._cancel_remote_ids(ids) == set(ids)
        except Exception as exc:
            logger.warning("Cannot confirm cancellation of existing orders: %s", exc)
            return False

    def get_live_orders(self) -> list[dict]:
        """Fetch currently live/open orders directly from CLOB."""
        if self.dry_run:
            return []

        self._init_clob_client()
        if not self._clob_client:
            raise RuntimeError("Remote order inventory unavailable")

        try:
            orders = self._clob_client.get_open_orders()
            if not isinstance(orders, list):
                raise RuntimeError("Malformed remote order inventory")
            result = []
            for order in orders:
                status = str(order.get("status") or order.get("state") or "").upper()
                if status in self._LIVE_ORDER_STATUSES:
                    result.append(order)
            return result
        except Exception as e:
            raise RuntimeError("Remote order inventory query failed") from e

    def _require_no_existing_orders(self, token_id: str) -> None:
        """Read-only preflight: never cancel an existing order to make room."""
        if self.dry_run:
            return
        if self._clob_client is None:
            raise ValueError("client_unavailable")
        orders = self._clob_client.get_open_orders()
        if not isinstance(orders, list):
            raise ValueError("order_inventory_unavailable")
        for existing in orders:
            if not isinstance(existing, dict):
                raise ValueError("order_inventory_unavailable")
            asset = existing.get("asset_id") or existing.get("token_id")
            if not asset:
                raise ValueError("order_inventory_unavailable")
            if str(asset) != str(token_id):
                continue
            status = str(existing.get("status") or existing.get("state") or "").upper()
            if status not in {"CANCELLED", "CANCELED", "FILLED", "MATCHED", "FAILED", "REJECTED"}:
                raise ValueError("existing_active_order")

    def cancel_all_live_orders(self) -> int:
        """Cancel all live remote orders to reconcile after crashes/restarts."""
        if self.dry_run:
            return 0

        live_orders = self.get_live_orders()
        if not live_orders:
            return 0

        order_ids = [str(o.get("id") or o.get("orderID") or "") for o in live_orders]
        order_ids = [oid for oid in order_ids if oid]
        if not order_ids:
            return 0
        return len(self._cancel_remote_ids(order_ids))

    def _init_clob_client(self):
        if self.dry_run:
            return
        if self._clob_client is not None:
            return
        if not self.private_key:
            return
        try:
            from py_clob_client_v2 import ClobClient, ApiCreds

            if self.api_key and self.api_secret and self.api_passphrase:
                creds = ApiCreds(api_key=self.api_key, api_secret=self.api_secret,
                                 api_passphrase=self.api_passphrase)
            else:
                # Derivation is read-only; provisioning new keys is an explicit setup task.
                _l1 = ClobClient(host=self.clob_url, chain_id=137, key=self.private_key)
                creds = _l1.derive_api_key()

            self._clob_client = ClobClient(
                host=self.clob_url,
                chain_id=137,
                key=self.private_key,
                creds=creds,
                signature_type=0,
                funder=self.wallet_address,
            )
            logger.info("✅ CLOB client initialized (v2, creds derived)")

            # Sync on-chain balance snapshot on startup
            self._sync_clob_balance()
        except Exception as e:
            logger.error(f"Failed to init CLOB client: {e}")

    def _sync_clob_balance(self):
        """Notify CLOB to refresh on-chain token/pUSD balances."""
        if self.dry_run:
            return
        try:
            from py_clob_client_v2 import BalanceAllowanceParams, AssetType
            from .position_manager import STATE_FILE
            import json
            # Refresh USDC
            self._clob_client.update_balance_allowance(
                params=BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=0)
            )
            # Refresh each conditional token in positions
            try:
                positions = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else []
            except Exception:
                positions = []
            for pos in positions:
                tid = pos.get("token_id", "")
                if tid:
                    self._clob_client.update_balance_allowance(
                        params=BalanceAllowanceParams(
                            asset_type=AssetType.CONDITIONAL,
                            token_id=tid,
                            signature_type=0,
                        )
                    )
                    logger.info(f"🔄 CLOB balance synced for token {tid[:16]}...")
        except Exception as e:
            logger.warning(f"CLOB balance sync failed (non-fatal): {e}")

    def fetch_market_meta(self, condition_id: str) -> dict:
        """Fetch authoritative live specs; fail closed rather than invent defaults."""
        # Live ticks can change; do not trust an indefinitely cached risk specification.
        if self.dry_run and condition_id in self._market_meta:
            return self._market_meta[condition_id]

        if self.dry_run:
            return {"tick_size": "0.01", "neg_risk": False, "min_order_size": 5}
        self._init_clob_client()
        if not self._clob_client:
            raise ValueError("market_specs_unavailable")

        try:
            meta = self._clob_client.get_market(condition_id)
            result = {
                "tick_size": str(meta["minimum_tick_size"]),
                "neg_risk": bool(meta["neg_risk"]),
                "min_order_size": float(meta.get("minimum_order_size", meta.get("min_order_size"))),
            }
            self._market_meta[condition_id] = result
            return result
        except Exception as e:
            raise ValueError("market_specs_unavailable") from e

    def _snap_price(self, price: float, tick_size: str, side: OrderSide = OrderSide.BUY) -> float:
        """Never worsen a limit: BUY rounds down, SELL rounds up; no clamping."""
        p, tick = Decimal(str(price)), Decimal(str(tick_size))
        side = OrderSide(side)
        if not p.is_finite() or not tick.is_finite() or not 0 < tick < 1 or not 0 < p < 1:
            raise ValueError("invalid_price_or_tick")
        rounding = ROUND_FLOOR if side == OrderSide.BUY else ROUND_CEILING
        snapped = (p / tick).to_integral_value(rounding=rounding) * tick
        if not tick <= snapped <= 1 - tick:
            raise ValueError("price_outside_tick_bounds")
        return float(snapped)

    def prepare_order(
        self, token_id: str, side: OrderSide, price: float, size: float,
        condition_id: str = "", *, market_meta: dict | None = None,
    ) -> dict:
        """Return exact order specs for risk preflight; raises ValueError if unsafe.

        No signing/cancellation/balance calls. Live callers must provide a condition
        ID or authoritative market_meta. Size is floored, NEVER raised to minima.
        Run risk validation on returned price/size before place_order; execution
        repeats these checks. Optional market_meta makes this a pure offline check.
        """
        side = OrderSide(side)
        if not token_id:
            raise ValueError("missing_token_id")
        if market_meta is None:
            if condition_id:
                market_meta = self.fetch_market_meta(condition_id)
            elif self.dry_run:
                market_meta = {"tick_size": "0.01", "neg_risk": False, "min_order_size": 5}
            else:
                raise ValueError("market_specs_required")
        try:
            price = self._snap_price(price, market_meta["tick_size"], side)
            amount = Decimal(str(size))
            minimum = Decimal(str(market_meta["min_order_size"]))
            if not amount.is_finite() or not minimum.is_finite() or amount <= 0 or minimum <= 0:
                raise ValueError("invalid_size")
            amount = amount.quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
            if amount < minimum:
                raise ValueError("below_min_order_size")
            cost = amount * Decimal(str(price))
            if side == OrderSide.BUY:
                if cost < 1:
                    raise ValueError("below_min_order_notional")
                if cost > Decimal(str(self.max_position_usdc)):
                    raise ValueError("position_cap")
            return {"token_id": token_id, "side": side, "price": price,
                    "size": float(amount), "tick_size": str(market_meta["tick_size"]),
                    "neg_risk": bool(market_meta["neg_risk"])}
        except (InvalidOperation, KeyError, TypeError) as exc:
            raise ValueError("invalid_market_specs") from exc

    def _send_order(self, order_args, options):
        """Last boundary before SDK signing AND posting; safe even if called directly."""
        if self.dry_run:
            raise RuntimeError("dry_run forbids signing/posting orders")
        if not self._clob_client:
            raise RuntimeError("CLOB client unavailable")
        return self._clob_client.create_and_post_order(order_args, options)

    def place_order(
        self, token_id: str, side: OrderSide, price: float, size: float,
        condition_id: str = "",
    ) -> Order:
        order = Order("", token_id, side, price, size, dry_run=self.dry_run)
        try:
            spec = self.prepare_order(token_id, side, price, size, condition_id)
            order.side, order.price, order.size = spec["side"], spec["price"], spec["size"]
            if self.dry_run:
                order.order_id = "dry-run-" + str(uuid.uuid4())
                order.status = OrderStatus.OPEN
                self._orders[order.order_id] = order
                return order
            self._init_clob_client()
            if not self._clob_client:
                raise ValueError("client_unavailable")
            self._require_no_existing_orders(token_id)
            if not self.has_sufficient_balance(order.side, order.price, order.size, token_id):
                raise ValueError("insufficient_balance")
            from py_clob_client_v2 import OrderArgs, PartialCreateOrderOptions, Side
            args = OrderArgs(token_id=token_id, price=order.price, size=order.size,
                             side=Side.BUY if order.side == OrderSide.BUY else Side.SELL)
            options = PartialCreateOrderOptions(tick_size=spec["tick_size"], neg_risk=spec["neg_risk"])
            order.submission_state = "unknown"  # set before crossing the posting boundary
            result = self._send_order(args, options)
            if not isinstance(result, dict):
                raise ValueError("order_acknowledgement_missing")
            remote_status = str(result.get("status") or result.get("state") or "").upper()
            if result.get("success") is False or result.get("errorMsg") or remote_status in {"FAILED", "REJECTED"}:
                order.submission_state = "rejected"
                raise ValueError("order_rejected")
            remote_id = result.get("orderID") or result.get("id")
            if not isinstance(remote_id, str) or not remote_id.strip():
                raise ValueError("order_acknowledgement_missing")
            order.order_id = remote_id
            order.submission_state = "accepted"
            self._apply_order_update(order, result)
            if order.filled_size > 0:
                order.filled_avg_price = 0.0  # POST acknowledgement isn't settlement evidence
            self._orders[order.order_id] = order
        except Exception as exc:
            order.status = (OrderStatus.FAILED if order.submission_state in {"not_submitted", "rejected"}
                            else OrderStatus.PENDING)
            msg = str(exc).lower()
            order.error_reason = "allowance" if "allowance" in msg and "not enough" in msg else str(exc)
            logger.error("Order failed: %s", exc)
        return order

    def _apply_order_update(self, order: Order, data: dict) -> None:
        """Parse cumulative fills, never confuse the limit price with execution VWAP.

        A zero average means unknown, not a free fill. Consumers must defer fill
        accounting until a confirmed cumulative average is supplied by the venue.
        Missing fields preserve prior data; increased quantity without an average
        invalidates the old average. MATCHED alone does not invent filled shares.
        """
        raw = str(data.get("status") or data.get("state") or data.get("orderStatus") or "").upper()
        statuses = {"LIVE": OrderStatus.OPEN, "OPEN": OrderStatus.OPEN,
                    "PENDING": OrderStatus.PENDING, "DELAYED": OrderStatus.PENDING,
                    "UNMATCHED": OrderStatus.OPEN, "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
                    "FILLED": OrderStatus.FILLED, "MATCHED": OrderStatus.FILLED,
                    "CANCELLED": OrderStatus.CANCELLED, "CANCELED": OrderStatus.CANCELLED,
                    "FAILED": OrderStatus.FAILED, "REJECTED": OrderStatus.FAILED}
        previous_size = order.filled_size
        quantity = None
        for key in ("size_matched", "filled_size", "filledSize", "matchedSize", "sizeFilled"):
            if key in data and data[key] is not None:
                try:
                    if not isinstance(data[key], bool):
                        quantity = float(data[key])
                except (TypeError, ValueError, OverflowError):
                    pass
                break
        if quantity is not None and math.isfinite(quantity) and previous_size <= quantity <= order.size + 1e-9:
            order.filled_size = max(previous_size, min(quantity, order.size))
        else:
            quantity = None
        order.fill_quantity_known = quantity is not None
        if order.filled_size > previous_size:
            order.filled_avg_price = 0.0
        for key in ("avg_fill_price", "avgFillPrice", "avgPrice", "filled_avg_price"):
            if key not in data:
                continue
            try:
                avg = float(data[key])
                if math.isfinite(avg) and 0 < avg < 1 and quantity == order.filled_size and quantity > 0:
                    order.filled_avg_price = avg
            except (TypeError, ValueError):
                pass
            break
        status = statuses.get(raw, order.status)
        if order.status in (OrderStatus.CANCELLED, OrderStatus.FAILED):
            status = order.status  # A stale poll must not resurrect a terminal order.
        if status == OrderStatus.CANCELLED and not order.fill_quantity_known:
            status = OrderStatus.PENDING  # removal label without final quantity is not reconciled
        if status not in (OrderStatus.CANCELLED, OrderStatus.FAILED):
            if order.filled_size >= order.size and order.size > 0:
                status = OrderStatus.FILLED
            elif order.filled_size > 0:
                status = OrderStatus.PARTIALLY_FILLED
            elif status == OrderStatus.FILLED:
                status = OrderStatus.PENDING  # terminal label without matched quantity is ambiguous
        order.status = status

    def refresh_order_status(self, order: Order) -> Order:
        """Refresh order status from CLOB and update filled info."""
        if self.dry_run:
            if not order.is_active:
                return order
            order.status = OrderStatus.FILLED
            order.filled_size = order.size
            order.fill_quantity_known = True
            order.filled_avg_price = order.price
            self._orders[order.order_id] = order
            return order

        self._init_clob_client()
        if not self._clob_client:
            return order

        if not order.order_id:
            return order

        try:
            fetch_fn = (
                getattr(self._clob_client, "get_order", None)
                or getattr(self._clob_client, "get_order_by_id", None)
                or getattr(self._clob_client, "get_order_status", None)
            )
            if not fetch_fn:
                logger.warning("CLOB client missing order-status method")
                return order

            data = fetch_fn(order.order_id)
            if not isinstance(data, dict):
                return order

            self._apply_order_update(order, data)
            if order.filled_size > 0:
                from .fill_ledger import hydrate_order_fill
                evidence = hydrate_order_fill(self._clob_client, order.order_id, data,
                                              order.side, order.token_id, order.filled_size)
                if evidence and evidence["confirmed"]:
                    order.filled_avg_price = evidence["filled_avg_price"]
                    order.fill_evidence = evidence
                else:
                    order.filled_avg_price = 0.0  # unmatched/unsettled evidence is not booked

            self._orders[order.order_id] = order
        except Exception as e:
            logger.warning(f"Order status refresh failed: {e}")

        return order

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a remote ID, including orders recovered after a restart."""
        if not isinstance(order_id, str) or not order_id.strip():
            return False
        order = self._orders.get(order_id)

        if self.dry_run:
            if not order or not order.is_active:
                return False
            order.status = OrderStatus.CANCELLED
            logger.info(f"[DRY RUN] Cancelled {order_id}")
            return True

        self._init_clob_client()
        if not self._clob_client:
            return False

        return order_id in self._cancel_remote_ids([order_id])

    def cancel_all(self) -> int:
        """Cancel all open orders."""
        if self.dry_run:
            count = sum(1 for o in self._orders.values() if o.is_active)
            for o in self._orders.values():
                if o.is_active:
                    o.status = OrderStatus.CANCELLED
            logger.info(f"[DRY RUN] Cancelled {count} orders")
            return count

        self._init_clob_client()
        if not self._clob_client:
            return 0

        return self.cancel_all_live_orders()

    def get_open_orders(self) -> list[Order]:
        return [o for o in self._orders.values() if o.is_active]
