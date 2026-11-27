# Safety repair results

Deployed source/config/test changes to the working tree, preserving the pre-existing uncommitted changes via a full source backup at /root/polymarket-repair-backup-20260916-133035. No commit made. Original state snapshot is /root/polymarket-repair-20260916-133035/original-state.

Verified in deployed directory: 255 tests passed; git diff --check clean. All tests block network and use isolated state. One websockets deprecation warning remains.

Implemented: absolute replacement predictions; strict null/nonfinite/schema validation; freshness and abstention gates; context including settlement/date/source; RSS sharing, bounded requests and cooldown; dry-run send guards and separate state; immutable pending size and cumulative fill cursor; cancellation grace/final fills; write-ahead accounting markers; CONFIRMED maker/taker execution VWAP recovery; missing evidence quarantine; conservative minima and tick sizing; pending reserves/event caps/cash budget/net-edge preflight; stop gates and background model work; no automatic risk expansion; legacy ledger exclusion; real-data offline replay tool (synthetic fixtures only for tests).

Live read checks: no open remote orders. Local positions 703257=5.11 and 665513=5.0 match chain balances. Spendable pUSD 0.72593; legacy USDC.e 0.9657 cannot fund v2 orders directly. Model gpt-5.6-luna medium accepted strict schema and parsed in a non-trading probe.

Important unresolved work / rollout gates:
- Historical 52 close records lack execution provenance; not retroactively verified. Gross fill prices can now be recovered, but actual fee amounts and receipt-attributed redemption cashflows are not yet fully automated. They must not be reported as verified net return.
- auto_redeem=false and allow_new_entries=false explicitly set in config. Auto tuning disabled.
- Conservative market weight 0.95 with min_edge=.05 makes fresh entries unlikely/impossible in the normal scanned price range. Do NOT loosen thresholds merely to manufacture trades; calibrate with real point-in-time data first.
- Real replay/calibration has not been run: actual historical forecast/execution/resolution exports are required, not toy prices.
- Read-only preflight initially invoked the old SDK initializer, which attempted API-key creation (400), then derived credentials and refreshed CLOB balance cache. No orders or chain transactions were submitted. The read-only tool was corrected to use existing ApiCreds directly and rerun successfully; runtime initialization was also changed to prefer existing creds.
- Service remains stopped (inactive, MainPID=0). Existing positions therefore have NO automatic stop-loss while stopped. Restart should be an explicitly reviewed management-only rollout; tests are not live trade validation.
