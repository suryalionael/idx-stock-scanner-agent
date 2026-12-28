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

## Test on 2010–2021

Written before any result from these years was seen. Every earlier test here used prices from 2022 on,
so these years are new to all rules. The test is run once and nothing is tuned afterwards.

**`CALM_LIST` (decides).** On the last session of each month, take stocks whose median daily turnover over
20 sessions is at least Rp500 million and whose price moved on at least 30 of the last 60 sessions. Keep the
20% least volatile over 60 sessions, then those above their 200-day average, then the 10 calmest. Buy at the
next open, hold 60 sessions, pay 0.4%.

It is *proven* only if all three hold:

1. it beats the average liquid stock in both 2010–2015 and 2016–2021;
2. t ≥ 2.0 over all months;
3. following it returns more per year than the IHSG plus 2% for dividends.

**Cash rule.** Same list, but no new picks when the IHSG closes the month below its 200-day average. Cash earns
nothing. It is *useful* only if the Sharpe ratio is higher and the worst fall is smaller in both halves.

**Also reported, not deciding.** `CALM_UPTREND` as first tested (daily, 60 sessions), and the live
`PRE_MARKUP` and `BREAKOUT` rules at the 20 sessions the backtest chose for them.

**Known flaw.** Yahoo only has stocks that are still listed. Companies that failed are missing, which makes
every result here look better than it was. The comparison with the average liquid stock suffers less,
because both sides miss the same failures. The comparison with the IHSG suffers fully.

### Results

Run once on 27 December 2026 with 592 stocks. Numbers are per trade against the average liquid stock, after costs.

| Rule | 2010–2015 | 2016–2021 | t (all) | Result |
|---|---|---|---|---|
| `CALM_LIST` | +3.49% | −1.83% | 0.9 | **Not proven**: lost in the second half |
| `CALM_UPTREND` | +2.76% | −2.64% | 0.1 | Same pattern |
| `PRE_MARKUP` | +0.53% | +0.37% | 2.2 | Small gain in both halves |
| `BREAKOUT` | +3.02% | +2.74% | 5.1 | Strong gain in both halves |

`CALM_LIST` returned 13.6% a year against 8.2% for the IHSG without dividends, but its picks
beat the average liquid stock by only 0.9% per trade (t 0.9), and missing failed companies flatter all of this.

**Cash rule: not useful by the test above.** It cut the worst fall from −37% to −23% and the yearly return from
13.6% to 11.0%. The ride was smoother only in 2016–2021.

### Looking closer at Breakout (after the fact, so a lead and not proof)

- It beat the average in 11 of 12 years from 2010 to 2021. It has not since: −0.25% per trade from October 2022, t −0.3.
- The gain came from rare big winners. Capping every gain at 30% leaves +0.12%.
- The published target and stop cut those winners off. On the same 2010–2021 signals the plan averaged +1.9% per
  trade and holding for 20 sessions +4.0%. Since 2022 both lost: −0.7% and −0.4%.

Breakout stays off the daily list because it has not worked for four years, not because it never did. Its signals
are still recorded on the Track record page.

## Foreign flow

The rule and the bar were fixed before any flow data was downloaded and have not changed since.

| Idea | Rule |
|---|---|
| `FOREIGN_BUYING` | Every 20 sessions, take the 200 most traded stocks. Buy the 20% with the highest net foreign buying over the last 20 sessions as a share of turnover. Hold for 20 sessions. |

**Bar.** Beats the average of the same 200 stocks after 0.4% costs with t ≥ 2.0, over at least 12
periods. Nothing is tuned, so all periods are used at once.

**Data.** [Dataset-Saham-IDX](https://github.com/wildangunawan/Dataset-Saham-IDX) by wildangunawan, commit
`bc0ac77`, accessed 27 December 2026: 958 stocks, 29 July 2019 to 21 February 2025. The data belongs to PT Bursa
Efek Indonesia (https://idx.co.id) and the dataset is CC BY-NC 4.0, so it is used for this non-commercial test only
and only the summary is published. It replaces the paid Index Alpha data planned at first, which starts in 2025.

**Settled after checking the files for gaps, before computing any return:**

- Opening prices are missing on about 70% of stock-days, so a trade buys at the next session's average price
  instead of its open.
- Daily moves use the dataset's previous close, which is restated for splits. Dividends are not included.
- Net buying is shares bought minus shares sold by foreigners, times that day's average price, on the regular market.

**Also reported, not deciding.** Each half of the period, the 20% with the most foreign selling, and the average
over all 20 possible start days.

**Known flaw.** Only three files end early, so most companies that left the exchange are missing.

**If it passes,** daily flow data is worth paying for. **If not,** it is left out.

### Results

Run once on 27 December 2026: 66 periods from August 2019 to December 2024, 2,636 trades. Average per trade against the
same 200 stocks, after costs.

| Group | All | To April 2022 | From May 2022 | t (all) |
|---|---|---|---|---|
| Most foreign buying | +0.26% | −0.04% | +0.56% | 0.7 |
| Most foreign selling | +0.22% | | | 0.7 |

**Not proven.** It beat the average in 48% of periods. The stocks foreigners sold most did as well as the ones they
bought most, so the direction of foreign flow told us almost nothing over the next 20 sessions. The other start days
agree: +0.21% on average. All 20 were positive, but they share the same months and are not 20 separate confirmations.

Foreign flow is left out, and daily flow data is not worth paying for on this evidence. This covers one rule and one
holding period; it does not show that foreign flow is useless in every form.

## Combined ranking

Written before any result was seen. It differs from everything above: it uses company reports, combines several weak
signals into one score, and holds a basket instead of trusting single signals.

**`RANKING` (decides).** On the last session of each month, take stocks whose median daily turnover over 20 sessions is
at least Rp500 million, whose price moved on at least 30 of the last 60 sessions, and which have positive equity. Each gets
the average of three percentile ranks:

| Part | Measured by |
|---|---|
| Value | Net income / market value and equity / market value, averaged |
| Quality | Net income / equity and net income / assets, averaged |
| Growth | Change in net income from the year before / assets. Without an earlier year: 0.5 |

Buy the best 20 at the next open in equal parts, and replace them after the next month's list. Costs of 0.4% are paid on the share
replaced. Returns include dividends.

**Bar.** Beats the average eligible stock in both halves, with t ≥ 2.0 over all months.

**What may be known when.** Yahoo gives no publication dates. Annual reports are due three months after the year ends,
so a figure is used only after four (from 1 May for most). Market value uses real closing prices: the prices used for
returns are lowered for dividends paid later, which would tell the test who was going to pay them.

**Also reported, not deciding.** Each part alone, and the same score with two price signals added (60-day calm and
12-month momentum). Those two were already tested on these years, so a good result there proves nothing.

**Known flaws.** Yahoo has about four years of reports, so there are only about 42 months and growth is missing for most
stocks before May 2024. Only a large advantage can pass on so little data: failing does not show that the idea is wrong.
Companies that left the exchange are missing, and Yahoo may show restated figures. Quarterly reports go back five quarters, too
few to test.

**What happens next.** If it passes, it is shown and tracked. If it fails but was ahead overall, the list may be
shown marked as unproven, and its picks are recorded from the first day so new months can settle it. If it was behind, it is
not shown. Nothing is tuned.

### Results

Run once on 27 December 2026: 42 months from May 2023 to October 2026, about 275 eligible stocks a month. Per month
against the average eligible stock, after costs.

| List | All | First half | Second half | t (all) |
|---|---|---|---|---|
| `RANKING` | +0.06% | −0.01% | +0.13% | 0.1 |
| Value alone | −0.30% | −0.67% | +0.06% | −0.5 |
| Quality alone | +0.15% | +0.57% | −0.28% | 0.2 |
| Growth alone | −0.40% | −0.21% | −0.58% | −0.7 |
| With calm and momentum added | +0.56% | +0.61% | +0.50% | 0.7 |

**Not proven, and close to zero.** The list returned 12.2% a year against 10.4% for the average eligible stock, but that gap is
noise. With 42 months an advantage had to be around 1.5% a month to pass, so this cannot rule out a small one either.
The version with price signals did best, but those two were chosen knowing these years, so it counts as a lead only.

## Monthly list, tracked from January 2027

Written on 28 December 2026, before the first list. No rule has passed a test, so this one is published as unproven and
settled by months that have not happened yet.

**`MONTHLY_20`.** `RANKING` with the two price signals: the average of five percentile ranks among eligible stocks, namely value,
quality, growth, calm (low volatility over 60 sessions) and momentum (return from 12 months ago to 1 month ago). Without enough history a
price signal counts as 0.5. The best 20 are listed after the last session of each month, bought at the next open in equal parts
and held until the list changes. Costs of 0.4% are paid on the share replaced.

**What is recorded.** Every eligible stock with its rank and five parts, in `data/performance/monthly.csv`, once. Lists are never
rewritten. If a list comes late, its result starts at the open after it was recorded, not earlier. A list waits until reports are in for
95% of the eligible stocks.

**Bar.** Judged once, after 36 finished months: ahead of the average eligible stock in both halves, t ≥ 2.0. The page shows no
buy, stop or target price, because none was tested. The rule is not changed on the way; a new rule starts a new count.

## Earnings surprises, recorded from now on

Written on 28 December 2026, before the first fresh report. Old quarters with publication dates are not available for
free, so this cannot be tested on the past. The daily job notes each quarterly profit on the day Yahoo first
shows it, in `data/performance/earnings.csv`.

**Surprise.** Net income minus net income of the same quarter a year earlier, divided by that quarter's revenue.

**`EARNINGS_JUMP`.** Buy at the open after a fresh report is first seen, if its surprise is positive and at or above the
80th percentile of all surprises recorded for the previous quarter. Only stocks with a median turnover of at least Rp500
million over 20 sessions. Hold 20 sessions, pay 0.4%, compare with the average liquid stock.

**Bar.** Judged once, after four full quarters of fresh reports and at least 100 trades: positive in both halves and
t ≥ 2.0. Until then nothing from it reaches the daily list.

**Known limits.** Yahoo can be days later than the company, so part of the reaction may be over. Revenue is missing
for some companies; they are recorded but not used. Figures stay as first seen, even if restated.
