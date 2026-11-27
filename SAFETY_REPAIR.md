# Safety repair acceptance checklist

- [ ] dry-run cannot sign/send chain transactions; dry-run state is separate
- [ ] CANCELLED SELL with zero fills preserves holdings and records no PnL
- [ ] cumulative partial fills are idempotent for both BUY/SELL and final cancelled fills
- [ ] pending original size immutable; reserves include remaining BUY cost
- [ ] cancellation failure preserves tracking/reservation; no blind replacement
- [ ] unknown execution price/chain disappearance creates durable unreconciled event, not invented PnL
- [ ] new entries blocked by unreconciled events; price-based exits remain available
- [ ] malformed/null/nonfinite LLM response abstains and cannot poison probability
- [ ] market=.8, forecast=.6 moves forecast downward; repeat does not accumulate
- [ ] failed/expired forecast and restart prior cannot trigger model entries/exits
- [ ] prompt includes current UTC, expiry and settlement rules; source time/identity retained
- [ ] finite concurrency, RSS cache, failure cooldown and retry backoff
- [ ] entry expiry guard greater than forced-exit guard
- [ ] no minimum-size upward bumps beyond budget; actual execution specs risk checked
- [ ] cash/reserve budget and event exposure limits used, executable price/fees gate
- [ ] signal-stop prevents new entries; async model timeout bounded
- [ ] auto tuning disabled pending verified ledger/calibration
- [ ] full offline suite passes with network disabled and temp state
- [ ] live model probe parses (analysis only, no trade)
- [ ] read-only remote order/position reconciliation and deployment status checked

Legacy performance cannot be retroactively certified by software changes. Real historical replay needs point-in-time forecast, execution and resolution exports; toy fixtures are not evidence of profitability.
