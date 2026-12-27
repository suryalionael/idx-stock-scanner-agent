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

## Results

Run once on 27 December 2026: 830 stocks, prices to 23 December 2026. Average per trade against the
average liquid stock, after costs. Every idea did best with the 60-day holding period.

| Idea | Older data | Newer data | t (newer) | Result |
|---|---|---|---|---|
| `MOMENTUM_12` | +1.30% | +3.78% | 0.4 | Not proven |
| `MOMENTUM_6` | +0.02% | +3.03% | 0.6 | Not proven |
| `MOMENTUM_12_UPTREND` | +1.00% | +11.82% | 1.0 | Not proven |
| `PRE_MARKUP_UPTREND` | −0.04% | +2.82% | 3.9 | Not proven: no gain in the older data |
| `DIP_IN_LEADER` | −0.92% | −0.06% | 0.0 | Lost in both |
| `CALM_UPTREND` | +2.73% | +3.45% | 1.0 | Not proven |

**None passed, so none was added to the daily list.** The large averages with a low t come from a
few stocks that multiplied in price; most of those trades lost money (win rates of 35–41%).

`CALM_UPTREND` is the most interesting: it gained a similar amount in both periods and won about
half its trades. It still needs more new data before it can be told apart from luck.
