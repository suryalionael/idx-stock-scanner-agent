# New rules to test

This list was committed before any of these rules were run, so the results cannot shape it.

All ideas pick from stocks trading at least Rp500 million that day. "Strong" means ranked by
past return, leaving out the latest month because it tends to reverse.

| Idea | Rule |
|---|---|
| `MOMENTUM_12` | Top 10% by return from 12 months ago to 1 month ago |
| `MOMENTUM_6` | Top 10% by return from 6 months ago to 1 month ago |
| `MOMENTUM_12_UPTREND` | `MOMENTUM_12`, only while the IHSG is above its 200-day average |
| `PRE_MARKUP_UPTREND` | Today's Pre-markup rule, only while the IHSG is above its 200-day average |
| `DIP_IN_LEADER` | Top 20% by 12-month return, above its 200-day average, down 5% or more in 5 days |
| `CALM_UPTREND` | The 20% least volatile stocks (60 days), above their 200-day average |

**Test.** Buy at the next open, sell after 5, 20 or 60 sessions, pay 0.4% costs, compare with the
average liquid stock over the same days. The holding period is chosen on the first 60% of the
dates by t-statistic. The last 40% is then used once.

**Bar.** Positive in both periods and t ≥ 2.39 on the newer one. That is stricter than the usual
2.0 because six ideas are tested at once.

**If one passes** it is tracked on new signals before it reaches the daily list. **If none passes**
the thresholds are not tuned until one does.
