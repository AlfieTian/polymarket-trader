"""Auto-redeem resolved Polymarket positions back to collateral (pUSD/USDC.e).

Checks on-chain payoutDenominator for each held position.
If resolved, calls CTF.redeemPositions (or NegRiskAdapter for neg_risk markets)
to convert conditional tokens back to collateral.

For neg_risk (multi-outcome) markets:
- Individual sub-market conditionIds resolve on CTF (payoutDenominator > 0)
- But redemption requires the NegRiskAdapter to also be "determined"
- NegRiskAdapter.getDetermined(questionID) must return True
- We check both: CTF resolution AND NegRiskAdapter determination
- Receipt-only attribution; no speculative alternate-path broadcasts
"""

import json
import time
import logging
import os
import urllib.request
from pathlib import Path

from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

logger = logging.getLogger("trader")

CTF_ADDRESS = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"
NEG_RISK_ADAPTER = "0xd91E80cF2E7be2e162c6513ceD06f1dD0dA35296"
# pUSD: Polymarket's new collateral token (replaced USDC.e as of March 2026)
PUSD = "0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB"
# Legacy USDC.e — still needed for CTF.redeemPositions collateral parameter
# and legacy receipt attribution
USDC_E = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
RPC_LIST = [
    "https://polygon-bor-rpc.publicnode.com",
    "https://polygon.drpc.org",
    "https://polygon-rpc.com",
]

CTF_ABI = json.loads("""[
  {"inputs":[{"name":"","type":"bytes32"},{"name":"","type":"uint256"}],"name":"payoutNumerators","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
  {"inputs":[{"name":"","type":"bytes32"}],"name":"payoutDenominator","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
  {"inputs":[{"name":"collateralToken","type":"address"},{"name":"parentCollectionId","type":"bytes32"},{"name":"conditionId","type":"bytes32"},{"name":"indexSets","type":"uint256[]"}],"name":"redeemPositions","outputs":[],"stateMutability":"nonpayable","type":"function"},
  {"inputs":[{"name":"account","type":"address"},{"name":"id","type":"uint256"}],"name":"balanceOf","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
  {"inputs":[{"name":"parentCollectionId","type":"bytes32"},{"name":"conditionId","type":"bytes32"},{"name":"indexSet","type":"uint256"}],"name":"getCollectionId","outputs":[{"name":"","type":"bytes32"}],"stateMutability":"view","type":"function"},
  {"inputs":[{"name":"collateralToken","type":"address"},{"name":"collectionId","type":"bytes32"}],"name":"getPositionId","outputs":[{"name":"","type":"uint256"}],"stateMutability":"pure","type":"function"}
]""")

NEG_RISK_ABI = json.loads("""[
  {"inputs":[{"name":"_conditionId","type":"bytes32"},{"name":"_amounts","type":"uint256[]"}],"name":"redeemPositions","outputs":[],"stateMutability":"nonpayable","type":"function"},
  {"inputs":[{"name":"questionID","type":"bytes32"}],"name":"getDetermined","outputs":[{"name":"","type":"bool"}],"stateMutability":"view","type":"function"},
  {"inputs":[{"name":"_questionId","type":"bytes32"},{"name":"_outcome","type":"bool"}],"name":"getPositionId","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"}
]""")

USDC_ABI = json.loads('[{"inputs":[{"name":"","type":"address"}],"name":"balanceOf","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"}]')
PUSD_ABI = json.loads('[{"inputs":[{"name":"","type":"address"}],"name":"balanceOf","outputs":[{"name":"","type":"uint256"}],"stateMutability":"view","type":"function"}]')


def _hex_bytes(value, size=None):
    raw = bytes.fromhex(value.removeprefix("0x")) if isinstance(value, str) else bytes(value)
    if size is not None and len(raw) != size:
        raise ValueError("invalid byte length")
    return raw


def _quantity(value):
    result = int(value, 16) if isinstance(value, str) and value.startswith("0x") else int(value)
    if result < 0:
        raise ValueError("negative quantity")
    return result


def _unknown_evidence(condition_id, wallet, reason="no receipt"):
    return {"status": "unknown", "condition_id": condition_id, "wallet": wallet,
            "amount": 0.0, "amounts_raw": {}, "tx_hash": None,
            "gas_cost_wei": None, "gas_cost_native": None, "reason": reason}


def parse_redemption_receipt(receipt, transaction, *, wallet, condition_id, neg_risk=False):
    """Pure, fail-closed attribution for one direct Polygon redemption call.

    The caller supplies the actual signed transaction (or RPC transaction) and
    its receipt. Only trusted collateral transfers from the called redemption
    contract to the caller count. Batch/proxy calls are intentionally unsupported.
    Amounts are collateral units, NOT USD. Gas is native Polygon currency.
    """
    evidence = _unknown_evidence(condition_id, wallet)
    try:
        tx_hash = _hex_bytes(transaction['hash'], 32)
        evidence['tx_hash'] = '0x' + tx_hash.hex()
        if _hex_bytes(receipt['transactionHash'], 32) != tx_hash:
            raise ValueError("receipt hash mismatch")
        # Preserve transaction gas even for a revert or unsupported attribution.
        if receipt.get('gasUsed') is not None and receipt.get('effectiveGasPrice') is not None:
            cost = _quantity(receipt['gasUsed']) * _quantity(receipt['effectiveGasPrice'])
            evidence.update(gas_cost_wei=cost, gas_cost_native=cost / 10**18)
        status = _quantity(receipt['status'])
        if status == 0:
            evidence.update(status='reverted', reason='transaction reverted')
            return evidence
        if status != 1:
            raise ValueError("unknown receipt status")
        target = NEG_RISK_ADAPTER if neg_risk else CTF_ADDRESS
        addr = lambda value: _hex_bytes(value, 20)
        if (_quantity(transaction['chainId']) != 137 or
                _quantity(transaction.get('value', 0)) != 0 or
                addr(transaction['from']) != addr(wallet) or
                addr(transaction['to']) != addr(target) or
                addr(receipt['from']) != addr(wallet) or addr(receipt['to']) != addr(target)):
            raise ValueError("transaction ownership/chain mismatch")
        contract = Web3().eth.contract(abi=NEG_RISK_ABI if neg_risk else CTF_ABI)
        calldata = transaction.get('input', transaction.get('data'))
        fn, args = contract.decode_function_input(calldata)
        if fn.fn_name != 'redeemPositions':
            raise ValueError("not a redemption call")
        cid_key = '_conditionId' if neg_risk else 'conditionId'
        if _hex_bytes(args[cid_key], 32) != _hex_bytes(condition_id, 32):
            raise ValueError("condition mismatch")
        # Require canonical calldata: reject trailing batch/other payloads.
        encoded = contract.encode_abi('redeemPositions', args=list(args.values()))
        if _hex_bytes(encoded) != _hex_bytes(calldata):
            raise ValueError("noncanonical calldata")
        trusted = {addr(PUSD): PUSD, addr(USDC_E): USDC_E}
        if neg_risk:
            if len(args['_amounts']) != 2:
                raise ValueError("unsupported outcome amounts")
        else:
            collateral = addr(args['collateralToken'])
            if (collateral not in trusted or args['parentCollectionId'] != bytes(32)
                    or list(args['indexSets']) != [1, 2]):
                raise ValueError("unsupported collateral/collection")
            trusted = {collateral: trusted[collateral]}
        transfer_topic = bytes(Web3.keccak(text='Transfer(address,address,uint256)'))
        amounts = {}
        seen = set()
        for log in receipt['logs']:
            token = addr(log['address'])
            if token not in trusted:
                continue
            topics = log['topics']
            if not topics or _hex_bytes(topics[0], 32) != transfer_topic:
                continue
            if len(topics) != 3 or log.get('removed', False):
                raise ValueError("malformed/removed transfer")
            source, destination = (_hex_bytes(t, 32) for t in topics[1:])
            if source[:12] != bytes(12) or destination[:12] != bytes(12):
                raise ValueError("noncanonical transfer address")
            amount = int.from_bytes(_hex_bytes(log['data'], 32), 'big')
            if 'transactionHash' in log and _hex_bytes(log['transactionHash'], 32) != tx_hash:
                raise ValueError("log transaction mismatch")
            index = _quantity(log['logIndex'])
            if index in seen:
                raise ValueError("duplicate transfer log")
            seen.add(index)
            if source[12:] == addr(wallet) and amount:
                raise ValueError("outgoing collateral in redemption receipt")
            if destination[12:] == addr(wallet) and source[12:] == addr(target):
                name = trusted[token]
                amounts[name] = amounts.get(name, 0) + amount
        if not amounts:
            raise ValueError("no attributable collateral transfer")
        evidence.update(status='confirmed', amounts_raw=amounts,
                        amount=sum(amounts.values()) / 10**6, reason=None)
    except Exception as exc:
        # ABI decoders also raise library-specific decoding exceptions. Never
        # let malformed/unavailable receipt evidence turn into booked income.
        evidence['reason'] = str(exc)
    return evidence


class Redeemer:
    """Automatically redeem resolved positions to collateral (pUSD/USDC.e)."""

    def __init__(self, private_key: str, wallet_address: str, dry_run: bool = True):
        self.dry_run = dry_run
        self.private_key = private_key
        self._wallet_address = wallet_address
        # Lazy-init: actual Web3 connection deferred to first use so that
        # temporary RPC outages don't prevent the trader from starting.
        self._w3 = None
        self._w3_checked_at = 0.0
        self._wallet = None
        self._ctf = None
        self._neg_risk_adapter = None
        self._pusd = None
        self._usdc = None
        self.last_redemption_evidence = _unknown_evidence(None, wallet_address)
        # In-memory broadcast journal. Unknown and successful sends are never
        # automatically resent by this instance; durable recovery is external.
        self._redemption_attempts = {}

    def _ensure_connected(self) -> bool:
        """Establish Web3 connection on first use. Returns True if connected."""
        if self._w3 is not None:
            # Verify connection is still alive at most once per 60s
            now = time.time()
            last_check = getattr(self, "_w3_checked_at", 0.0)
            if now - last_check > 60:
                try:
                    self._w3.eth.block_number
                    self._w3_checked_at = now
                except Exception:
                    logger.debug("Redeemer Web3 connection lost, reconnecting...")
                    self._w3 = None
        if self._w3 is not None:
            return True
        for rpc in RPC_LIST:
            try:
                candidate = Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 10}))
                candidate.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
                if candidate.eth.chain_id == 137:
                    self._w3 = candidate
                    self._wallet = Web3.to_checksum_address(self._wallet_address)
                    self._ctf = self._w3.eth.contract(
                        address=Web3.to_checksum_address(CTF_ADDRESS), abi=CTF_ABI
                    )
                    self._neg_risk_adapter = self._w3.eth.contract(
                        address=Web3.to_checksum_address(NEG_RISK_ADAPTER), abi=NEG_RISK_ABI
                    )
                    self._pusd = self._w3.eth.contract(
                        address=Web3.to_checksum_address(PUSD), abi=PUSD_ABI
                    )
                    self._usdc = self._w3.eth.contract(
                        address=Web3.to_checksum_address(USDC_E), abi=USDC_ABI
                    )
                    logger.debug(f"Redeemer Web3 connected via {rpc}")
                    return True
            except Exception as e:
                logger.debug(f"Redeemer RPC {rpc} failed: {e}")
        logger.warning("All Polygon RPC endpoints unavailable for Redeemer — will retry next cycle")
        return False

    @property
    def w3(self):
        return self._w3

    @property
    def wallet(self):
        return self._wallet

    @property
    def ctf(self):
        return self._ctf

    @property
    def neg_risk_adapter(self):
        return self._neg_risk_adapter

    @property
    def pusd(self):
        return self._pusd

    @property
    def usdc(self):
        return self._usdc

    def is_resolved(self, condition_id: str) -> dict | None:
        """Check if a condition is resolved on-chain (CTF level).

        Returns dict with payout info if resolved, None otherwise.
        """
        if not self._ensure_connected():
            return None
        try:
            cid_bytes = bytes.fromhex(condition_id.replace("0x", ""))
            denom = self.ctf.functions.payoutDenominator(cid_bytes).call()
            if denom == 0:
                return None
            p_yes = self.ctf.functions.payoutNumerators(cid_bytes, 0).call()
            p_no = self.ctf.functions.payoutNumerators(cid_bytes, 1).call()
            return {
                "denominator": denom,
                "payout_yes": p_yes,
                "payout_no": p_no,
            }
        except Exception as e:
            logger.debug(f"Failed to check resolution for {condition_id}: {e}")
            return None

    def is_neg_risk_determined(self, question_id: str) -> bool:
        """Check if a neg_risk market's questionID is determined on NegRiskAdapter."""
        if not self._ensure_connected():
            return False
        try:
            qid_bytes = bytes.fromhex(question_id.replace("0x", ""))
            return self.neg_risk_adapter.functions.getDetermined(qid_bytes).call()
        except Exception as e:
            logger.debug(f"getDetermined failed for {question_id}: {e}")
            return False

    @staticmethod
    def _urlopen_json(url: str, timeout: int = 10) -> dict | list | None:
        """Sync HTTP GET that returns parsed JSON."""
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "polymarket-trader/1.0"})
            return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        except Exception:
            return None

    def _lookup_neg_risk_info(self, condition_id: str, token_id: str = "") -> dict | None:
        """Check if a market uses NegRisk via CLOB API.

        NOTE: The Gamma API conditionId filter is broken (returns unrelated markets).
        We use the CLOB /neg-risk endpoint instead, which works correctly.
        Falls back to Gamma API /markets?clob_token_ids= if token_id is provided.
        """
        base_info = None

        # Method 1: CLOB /neg-risk (fast, reliable)
        if token_id:
            try:
                url = f"https://clob.polymarket.com/neg-risk?token_id={token_id}"
                data = self._urlopen_json(url, timeout=10)
                if data and isinstance(data, dict) and data.get("neg_risk"):
                    base_info = {"neg_risk": True}
            except Exception as e:
                logger.debug(f"CLOB neg-risk check failed for {token_id[:16]}...: {e}")

        # Method 2: Gamma API by token_id for questionID enrichment
        if token_id:
            try:
                url = f"https://gamma-api.polymarket.com/markets?clob_token_ids={token_id}"
                data = self._urlopen_json(url, timeout=10)
                if data and isinstance(data, list):
                    item = data[0]
                    if item.get("negRisk") or base_info:
                        return {
                            "neg_risk": True,
                            "question_id": item.get("questionID", ""),
                            "neg_risk_market_id": item.get("negRiskMarketID", ""),
                            "question": item.get("question", ""),
                        }
            except Exception as e:
                logger.debug(f"Gamma API token lookup failed for {token_id[:16]}...: {e}")

        return base_info

    def can_redeem(self, condition_id: str, token_id: str = "") -> tuple[bool, bool]:
        """Check if a position can be redeemed.
        
        Returns (redeemable, is_neg_risk).
        For standard markets: redeemable if CTF payoutDenominator > 0.
        For neg_risk markets: redeemable if CTF resolved AND NegRiskAdapter determined.
        """
        resolved = self.is_resolved(condition_id)
        if not resolved:
            return False, False

        # Check if it's a neg_risk market
        neg_info = self._lookup_neg_risk_info(condition_id, token_id=token_id)
        if neg_info and neg_info["neg_risk"]:
            qid = neg_info.get("question_id", "")
            if qid:
                determined = self.is_neg_risk_determined(qid)
                logger.debug(
                    f"neg_risk market {condition_id[:16]}... "
                    f"CTF resolved=True, NegRisk determined={determined}"
                )
                return determined, True
            # No questionID (Gamma metadata unavailable for older/delisted
            # markets), so getDetermined can't be queried. The CTF condition is
            # already resolved (checked above) and the NegRiskAdapter is the
            # oracle that writes CTF payouts only upon determination — so CTF
            # resolution implies the market is determined. Treat as redeemable
            # and let the redeem path (held-balance fallback + simulation) handle
            # the actual burn; a not-yet-determined market would simply revert.
            logger.info(
                f"neg_risk {condition_id[:16]}... has no questionID but CTF is "
                f"resolved → treating as redeemable (determination implied)"
            )
            return True, True

        return True, False

    def _get_neg_risk_token_balances(
        self, condition_id: str, token_id: str = "", side: str = ""
    ) -> tuple[int, int]:
        """Query on-chain CTF balances for YES and NO tokens of a NegRisk market.

        Uses NegRiskAdapter.getPositionId to derive token IDs, then checks
        CTF.balanceOf for each.

        Falls back to the held token's on-chain balance when the questionID is
        unavailable (Gamma metadata is missing for older/delisted markets). We
        only ever buy a single side, so the opposite outcome's balance is 0; the
        ordering follows ``side`` and is re-validated by simulation before send.

        Returns:
            (yes_balance_raw, no_balance_raw) in raw units (1e6 decimals)
        """
        try:
            # Look up questionID from gamma API
            neg_info = self._lookup_neg_risk_info(condition_id, token_id=token_id)
            if not neg_info or not neg_info.get("question_id"):
                held = self.get_token_balance(token_id) if token_id else None
                if held and held > 0 and side.upper() in ("YES", "NO"):
                    logger.info(
                        f"questionID unavailable for {condition_id[:16]}... — using held "
                        f"on-chain balance fallback (side={side.upper()}, {held / 1e6:.6f} shares)"
                    )
                    return (held, 0) if side.upper() == "YES" else (0, held)
                logger.warning(
                    f"Cannot find questionID for {condition_id[:16]}... and no held-balance "
                    f"fallback (token_bal={held}, side={side or 'unknown'})"
                )
                return 0, 0

            qid_bytes = bytes.fromhex(neg_info["question_id"].replace("0x", ""))
            yes_token_id = self.neg_risk_adapter.functions.getPositionId(qid_bytes, True).call()
            no_token_id = self.neg_risk_adapter.functions.getPositionId(qid_bytes, False).call()

            yes_bal = self.ctf.functions.balanceOf(self.wallet, yes_token_id).call()
            no_bal = self.ctf.functions.balanceOf(self.wallet, no_token_id).call()

            logger.debug(
                f"NegRisk balances for {condition_id[:16]}...: "
                f"YES={yes_bal / 1e6:.6f}, NO={no_bal / 1e6:.6f}"
            )
            return yes_bal, no_bal
        except Exception as e:
            logger.error(f"Failed to get NegRisk token balances: {e}")
            return 0, 0

    def get_token_balance(self, token_id: str) -> int | None:
        """Return on-chain CTF balance for a token ID, or None if the probe failed."""
        if not self._ensure_connected():
            return None
        try:
            tid = int(token_id)
            return self.ctf.functions.balanceOf(self.wallet, tid).call()
        except Exception as e:
            logger.debug(f"balanceOf failed for token {str(token_id)[:16]}...: {e}")
            return None

    def _detect_standard_collateral(self, cid_bytes: bytes, token_id: str = "") -> str | None:
        """Determine which collateral the tracked position's tokens use.

        CTF position-token IDs are derived from (collateralToken, collectionId),
        so the same condition has *distinct* token IDs for pUSD vs. USDC.e — and
        a wallet may hold *both* the pUSD and the legacy USDC.e version.

        When ``token_id`` is given we compute the position IDs for both
        collaterals (index sets 1 and 2) and return the collateral whose
        computed position ID *equals* the tracked token. This unambiguously
        identifies the position even if the wallet also holds the same
        condition under the other collateral.

        Without a token_id (or no exact match) we fall back to whichever
        collateral the wallet holds a YES/NO balance of, preferring pUSD.

        All via read-only eth_calls — no gas. Returns PUSD / USDC_E, or None.
        """
        parent = b"\x00" * 32
        target = None
        if token_id:
            try:
                target = int(token_id)
            except (ValueError, TypeError):
                target = None
        try:
            balance_match = None
            for collateral in (PUSD, USDC_E):
                addr = Web3.to_checksum_address(collateral)
                held = 0
                for index_set in (1, 2):
                    collection_id = self.ctf.functions.getCollectionId(
                        parent, cid_bytes, index_set
                    ).call()
                    position_id = self.ctf.functions.getPositionId(
                        addr, collection_id
                    ).call()
                    # Exact match on the tracked token wins immediately.
                    if target is not None and position_id == target:
                        return collateral
                    held += self.ctf.functions.balanceOf(self.wallet, position_id).call()
                if held > 0 and balance_match is None:
                    balance_match = collateral
            return balance_match
        except Exception as e:
            logger.debug(f"Collateral detection failed: {e}")
            return None

    def _validate_neg_risk_ordering(
        self, cid_bytes: bytes, amounts: list[int], condition_id: str
    ) -> list[int]:
        """Return an amounts ordering that does not revert in simulation.

        ``redeemPositions`` burns ``amounts[i]`` of outcome i's tokens, so if the
        held balance is in the wrong slot the call reverts (we hold 0 of that
        outcome). Simulate via eth_call; if the given ordering reverts but the
        swap succeeds, return the swap. If neither simulates cleanly, return the
        original unchanged (the real send will surface the error).
        """
        swapped = [amounts[1], amounts[0]]
        if swapped == amounts:
            return amounts  # symmetric (e.g. both zero) — nothing to choose
        try:
            self.neg_risk_adapter.functions.redeemPositions(cid_bytes, amounts).call(
                {"from": self.wallet}
            )
            return amounts
        except Exception as primary_err:
            try:
                self.neg_risk_adapter.functions.redeemPositions(cid_bytes, swapped).call(
                    {"from": self.wallet}
                )
                logger.info(
                    f"NegRisk amounts ordering swapped after simulation for {condition_id[:16]}..."
                )
                return swapped
            except Exception:
                logger.debug(
                    f"NegRisk redeem simulation reverted both orderings for "
                    f"{condition_id[:16]}...: {primary_err}"
                )
                return amounts

    def _build_and_send_redeem_tx(
        self,
        condition_id: str,
        neg_risk: bool,
        token_id: str,
        cid_bytes: bytes,
        collateral: str = PUSD,
        side: str = "",
    ) -> tuple[bool, object]:
        """Build, sign, and send a single redeem transaction.

        ``collateral`` selects the ERC-20 collateral for standard CTF redemption
        (ignored for neg_risk). CTF.redeemPositions only burns the position
        tokens derived from the collateral passed in, so it must match the
        collateral the tokens were minted against (pUSD for new, USDC.e legacy).

        Returns (evidence_confirmed, tx_hash_or_zero). Does NOT recurse.
        """
        if getattr(self, "dry_run", True):
            return False, 0.0
        # Pre-flight balance checks before fetching nonce/gas (avoid wasted RPCs)
        if condition_id.lower() in self._redemption_attempts:
            self.last_redemption_evidence = dict(self._redemption_attempts[condition_id.lower()])
            return False, 0.0
        if _hex_bytes(condition_id, 32) != cid_bytes:
            raise ValueError('condition argument mismatch')
        if not neg_risk and token_id:
            bal = self.get_token_balance(token_id)
            if bal is None:
                logger.warning(f"Token balance probe failed for {condition_id[:16]}... (standard)")
                return False, 0.0
            if bal == 0:
                logger.info(f"No tokens to redeem for {condition_id[:16]}... (standard)")
                return False, 0.0

        if neg_risk:
            yes_bal, no_bal = self._get_neg_risk_token_balances(
                condition_id, token_id=token_id, side=side
            )
            if yes_bal == 0 and no_bal == 0:
                logger.info(f"No tokens to redeem for {condition_id[:16]}...")
                return False, 0.0
            amounts = [yes_bal, no_bal]
            # The amounts ordering follows the tracked side / derived balances.
            # When it came from the held-balance fallback the YES/NO index could
            # be flipped for this market, so simulate first and swap on revert —
            # avoids spending gas on a doomed tx.
            amounts = self._validate_neg_risk_ordering(cid_bytes, amounts, condition_id)
            yes_bal, no_bal = amounts
            logger.info(
                f"🔄 NegRisk redeem {condition_id[:16]}... "
                f"amounts=[YES={yes_bal / 1e6:.6f}, NO={no_bal / 1e6:.6f}]"
            )
        nonce = self.w3.eth.get_transaction_count(self.wallet, "pending")
        gas_price = self.w3.eth.gas_price

        if neg_risk:
            tx = self.neg_risk_adapter.functions.redeemPositions(
                cid_bytes, amounts
            ).build_transaction({
                "from": self.wallet,
                "nonce": nonce,
                "gas": 500000,
                "gasPrice": int(gas_price * 1.2),
                "chainId": 137,
            })
        else:
            tx = self.ctf.functions.redeemPositions(
                Web3.to_checksum_address(collateral),
                b'\x00' * 32,  # parentCollectionId = 0 for top-level
                cid_bytes,
                [1, 2],
            ).build_transaction({
                "from": self.wallet,
                "nonce": nonce,
                "gas": 500000,
                "gasPrice": int(gas_price * 1.2),
                "chainId": 137,
            })

        if getattr(self, "dry_run", True):
            return False, 0.0
        signed = self.w3.eth.account.sign_transaction(tx, self.private_key)
        if getattr(self, "dry_run", True):
            return False, 0.0
        # Journal BEFORE send: RPC timeouts can mean accepted-but-response-lost.
        # The deterministic signed hash survives even that ambiguous outcome.
        tx_hash = Web3.keccak(signed.raw_transaction)
        key = condition_id.lower()
        evidence = _unknown_evidence(condition_id, self.wallet, 'broadcast outcome unknown')
        evidence['tx_hash'] = '0x' + bytes(tx_hash).hex()
        self.last_redemption_evidence = evidence
        self._redemption_attempts[key] = evidence
        try:
            returned_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
            if _hex_bytes(returned_hash, 32) != bytes(tx_hash):
                raise ValueError('broadcast hash mismatch')
            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=90)
            evidence = parse_redemption_receipt(
                receipt, {**tx, 'hash': tx_hash}, wallet=self.wallet,
                condition_id=condition_id, neg_risk=neg_risk,
            )
            self.last_redemption_evidence = evidence
            self._redemption_attempts[key] = evidence
            return evidence['status'] == 'confirmed', tx_hash
        except Exception as exc:
            evidence['reason'] = str(exc)
            logger.warning('Redemption requires reconciliation (tx %s): %s', evidence['tx_hash'], exc)
            return False, tx_hash

    def _collateral_balance(self) -> int:
        """Return total collateral balance (pUSD + USDC.e) in raw units."""
        pusd_bal = self.pusd.functions.balanceOf(self.wallet).call()
        usdc_bal = self.usdc.functions.balanceOf(self.wallet).call()
        return pusd_bal + usdc_bal

    def redeem(self, condition_id: str, neg_risk: bool = False, token_id: str = "", side: str = "") -> float:
        """Return only receipt-attributed collateral units; unknown evidence pays 0.

        No wallet balance deltas or automatic fallback broadcasts. A condition
        already broadcast by this instance requires external reconciliation;
        repeated calls return zero rather than booking the same payout twice.
        The journal is not durable across process restarts.
        """
        if getattr(self, "dry_run", True):
            self.last_redemption_evidence = _unknown_evidence(condition_id, self._wallet_address, 'dry run')
            return 0.0
        prior = self._redemption_attempts.get(condition_id.lower())
        if prior is not None:
            self.last_redemption_evidence = dict(prior)
            return 0.0
        self.last_redemption_evidence = _unknown_evidence(condition_id, self._wallet_address)
        try:
            cid_bytes = _hex_bytes(condition_id, 32)
            if not self._ensure_connected():
                return 0.0
            return self._redeem_impl(condition_id, neg_risk, token_id, cid_bytes, side)
        except Exception as exc:
            self.last_redemption_evidence['reason'] = str(exc)
            logger.error("Redeem error for %s: %s", condition_id[:16], exc)
            return 0.0

    def _redeem_impl(
        self, condition_id: str, neg_risk: bool, token_id: str, cid_bytes: bytes, side: str = ""
    ) -> float:
        """One explicitly selected redemption path, never speculative retries."""
        if getattr(self, "dry_run", True):
            return 0.0
        collateral = PUSD
        if not neg_risk:
            collateral = self._detect_standard_collateral(cid_bytes, token_id=token_id)
            if collateral is None:
                self.last_redemption_evidence['reason'] = 'collateral undetermined; no broadcast'
                return 0.0
        self._build_and_send_redeem_tx(
            condition_id, neg_risk=neg_risk, token_id=token_id,
            cid_bytes=cid_bytes, collateral=collateral, side=side,
        )
        evidence = self.last_redemption_evidence
        return float(evidence['amount']) if evidence['status'] == 'confirmed' else 0.0

    def check_and_redeem_all(self, positions: list[dict]) -> list[dict]:
        """Check all positions and redeem any that are resolved.
        
        Args:
            positions: list of dicts with at least 'condition_id' key
            
        Returns:
            list of dicts with redemption results
        """
        results = []
        for pos in positions:
            cid = pos.get("condition_id", "")
            if not cid:
                continue

            token_id = pos.get("token_id", "")
            redeemable, is_neg_risk = self.can_redeem(cid, token_id=token_id)
            if not redeemable:
                continue

            market_id = pos.get("market_id", cid[:16])
            logger.info(f"🔄 Attempting redemption for {market_id} (neg_risk={is_neg_risk})")
            amount = self.redeem(
                cid, neg_risk=is_neg_risk, token_id=token_id, side=pos.get("side", "")
            )
            results.append({
                "market_id": market_id,
                "condition_id": cid,
                "token_id": token_id,
                "amount": amount,
                "neg_risk": is_neg_risk,
            })

        return results
