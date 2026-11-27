# Continued repair results

Verified deployed working tree: 339 passed, one websockets deprecation warning; git diff --check clean. Service inactive, PID 0. No real order or redemption submitted in this continuation.

Added receipt-attributed redemption evidence with wallet/condition/calldata/contract/token checks; native gas is not USD. Redemption intent persisted before broadcast; ambiguous attempts quarantine rather than automatically resend. Automatic redemption remains disabled. Actual token-denominated trade fees and historical basis remain unresolved, so gross closes no longer enter formal risk PnL; new entries blocked pending net reconciliation.

Added terminal order evidence archive, actual normalized preflight size before intent, local rejection vs ambiguous submission state, quantity-certainty guard for cancellations, cancellation without memory cache, prohibition on cancel-and-replace without accounting. Added stop checks at submission, finally cleanup, and audited balance-quarantine clearance only after exact balance match and no pending token orders.

Read-only export /root/polymarket-evidence-continued contains 284 actual remote records (271 CONFIRMED, 11 MATCHED, 1 FAILED, 1 RETRYING), hashes and metadata. All 52 historical close records lack exact identifier matches; do not infer net historical account return. API-owner credential fields were redacted.

Read-only preflight: no remote open orders; pUSD 0.72593; local sizes 5.11 and 5 match chain. Public book inspection obtained bids for both held NO tokens (0.957 and 0.8 at probe time); not execution quotes or realized gains.

Remaining rollout limits: no complete fee/net-token ledger reconstruction; unknown remote orders are quarantined, not automatically adopted; in-flight synchronous SDK calls cannot be force-cancelled by a signal; settlement/dust and prolonged failure recovery require supervised rollout. Unit tests and mocked lifecycle are not a live management soak. New entries, auto-redeem, auto-tuning remain disabled and live service remains stopped pending supervised management-only acceptance.
