# Portfolio optimization with reinforcement learning

> The firm should fund an MLOps pipeline because its pre-set, reproducible gate picks the agent, a cheaper rule or today's process, replacing one-off backtests.

## 1. Business case

### Context
Client: hypothetical firm (mid-sized independent wealth manager, about €2bn in client assets) in wealth management, Portfolio Management team (model portfolios desk). Basis: realistic stand-in. Firm size, quarterly rebalancing, ±5% drift rule, Investment Committee approval and human approval of every trade are assumptions, not confirmed facts.

Maturity: data MEDIUM, tools LOW, processes MEDIUM, people LOW.
- Data: daily ETF prices come from a market data vendor and holdings sit in the portfolio management system, but analysts keep their history in Excel exports.
- Tools: Excel and the portfolio management system only. No ML platform, model tracking or cloud analytics environment.
- Processes: quarterly calendar rebalancing plus a manual check when a weight drifts more than ±5% from target. Documented, run by hand.
- People: portfolio managers have no coding background. One quant analyst uses Python for reporting, with no ML engineering experience.

After delivery: the quant analyst runs the weekly batch and monitors the model. Portfolio managers review each recommendation and decide. The Investment Committee approves large changes. IT maintains the infrastructure.

### Problem and baseline
The Portfolio Management team struggles with avoidable client losses in market downturns because model portfolios are rebalanced on a fixed calendar with a wide drift band (cause is a hypothesis), so risk is cut late and some trades add only cost. Today the team rebalances quarterly, plus a check when any weight drifts more than ±5% from target. Large changes go to the monthly Investment Committee.

Balanced model portfolio, target weights (ASSUMPTION): SPY 40%, EFA 20%, IEF 30%, GLD 5%, BIL 5%. "60/40" names this mix: 60% equities (SPY, EFA), 40% defensive (IEF, GLD, BIL).

Baseline: the current rule (quarterly rebalance plus ±5% drift check, back to target, 0.1% trading cost) run on this portfolio. Max drawdown: To be measured, from a backtest on frozen daily prices, run and recorded before any model is trained.

### Goal and success metrics
Move the balanced portfolio's max drawdown from the baseline by a reduction set after the feasibility check (aspiration: at least 20% smaller, for example -20% to -16%) within 12 months of shadow operation alongside the current process.

| Type | Metric (exact name) | Baseline | Target or threshold |
| --- | --- | --- | --- |
| Business KPI | max drawdown | Today's rule: -18.7% (validation 2020 to 2021). Stage 2 model: -19.6%; `max_drawdown_reduction` -0.047, gate not met | Set after the feasibility check (aspiration: at least 20% smaller) |
| ML metric | `max_drawdown_reduction` (higher is better): 1 - agent max drawdown / baseline max drawdown, both as losses, so 0.20 means a 20% smaller worst loss. Quality gate, measured on validation 2020 to 2021 against today's rule | 0 (today's rule) | `>=` 0.20 |
| Guard | annual net return | To be measured | No more than 0.25 percentage points below baseline |
| Guard | annual trading cost | To be measured | No more than 2 x baseline |
| Guard | `tracking_error` to target weights (annualised) | To be measured | No more than X, set from the baseline on 2020 to 2021 |
| Challenger | `max_drawdown` vs selected simple rule | To be measured | Smaller than the selected rule's |

Stage 2: `main.py` checks only the quality gate (`max_drawdown_reduction >= 0.20` on validation 2020-2021); guards are reported, not gated. The release decision on 2022-2025, including the guards, runs once, in Stage 3.

Do not release if, on 2022 to 2025, any of these holds: max drawdown misses the KPI target; annual net return trails the baseline by more than 0.25 percentage points; annual trading cost exceeds 2 x the baseline's; tracking error exceeds X; or max drawdown is not smaller than the selected simple rule's. Then recommend the selected simple rule if it passes the gate against the baseline, otherwise keep the current process.

Reported, not gated: Sharpe ratio (headline), Sortino ratio, volatility, CVaR (expected shortfall) at 95%, turnover, tracking error. Calmar ratio may be shown for reference.

Why tracking error is a guard: rebalancing exists to keep the portfolio close to the allocation the Investment Committee approved. An agent that cuts drawdown by letting the portfolio drift away from target would take it outside its mandate.

Limits (ESTIMATES): weekly decision run under 60 s; compute cost under €0.01 per decision.

### Solution
Every Friday after the close, the portfolio manager receives a one-line recommendation for the balanced portfolio: "do nothing", "rebalance halfway" or "rebalance fully back to target". It shows the current drift, the estimated trading cost and a confidence level, to decide whether to rebalance next week.

The model predicts which of three actions (0%, 50% or 100% of the way back to target) gives the best next-week result after costs. Inputs, all known at Friday's close: current weights and drift per ETF, drop since the portfolio's last high, 4-week and 12-week returns, 20-day volatility per ETF, weeks since last rebalance, estimated cost of a full rebalance. Weekly batch. Target weights stay fixed, so the agent only decides when and how much to rebalance.

Timing rule: decision at the close of Friday t, trade at the close of the next trading day e. The new weights earn returns from the day after e to the next execution day, inclusive. The agent and the baseline share one execution function.

Fallback: if the model is unavailable or unsure, the current process applies unchanged. "Unsure" means the preferred action has less than 60% probability (ESTIMATE), or any input is missing or stale. The portfolio manager approves every trade. A large change (total buys plus sells above 10% of portfolio value in one week, ESTIMATE) also goes to the monthly Investment Committee.

### Data
Source: Yahoo Finance daily prices for SPY, EFA, IEF, GLD and BIL via `yfinance` (listed in `environment.yml`; versions frozen in Stage 3). Yahoo owns the data. Ricardo Arciniegas owns the frozen snapshot. Size: about 4,700 trading days x 5 ETFs, May 2007 to December 2025, with the first ~60 trading days used only to warm up the inputs. First decision date: 2007-09-07. Split by time: train 2007-09-07 to 2019-12-31, validation 2020 to 2021, test 2022 to 2025. Starting in 2007 puts the 2008 crash in the training data.

Label: `best_action`, one of 0.0, 0.5 or 1.0 (the share of the way back to target), the action with the best reward for the coming week. The reward is the next window's portfolio return minus 0.1% of the value traded, minus a penalty for new drops below the previous high. The Stage 2 model is a classifier that predicts this label; the reinforcement learning agent described above is a Stage 3 challenger. Refresh: weekly in operation. For the project, one frozen snapshot, shared directly with the team and not committed to Git (yfinance's documentation notes the Yahoo Finance API is intended for personal use only). Its SHA-256 checksum is recorded in `TEAM_BRIEF.md`. Training never downloads data.

Personal or sensitive data: NO. Public prices only. The client and portfolio are hypothetical. Yahoo Finance is a stand-in for this course project. Operation at a firm would require a licensed market data source.

Tests: every input date is on or before the decision day; the first reward date is after the execution date; reward windows join up with no gaps or overlaps; the agent and baseline use the same execution function.

### Value, cost and risks
Benefit over a non-AI approach: smaller losses in downturns, with net return no more than 0.25 points below the baseline per year, trading cost no more than 2 x the baseline's, and tracking error within the guard. Measured by max drawdown, Sharpe and tracking error against the baseline and the best simple rule on 2022 to 2025.

Simple-rule challengers, checked weekly on Friday. The first four go fully back to target: current rule (quarterly, ±5%); band 2.5 points; band 1.5 points; persistent drift (at least 2 ETFs beyond 2.5 points on each of the last 5 trading days). The last two do not:
- Asymmetric rule: rebalance fully as soon as drift or drawdown passes a threshold, then move back toward target only gradually, with a minimum wait between steps (threshold and wait to be defined, ESTIMATES).
- Matched-exposure fixed mix: constant weights holding the agent's own average equity share over the same dates, rebalanced quarterly. The agent cannot pass just by holding fewer stocks.

The best is selected on 2020 to 2021 by max drawdown, among rules that pass the same guards. Parameters are the team's own assumptions, inspired by public descriptions checked on 9 Nov 2026: Indexa's drift bands of 1.5 and 1.25 percentage points as reported by Finect (secondary source), and Finizens' multi-asset, multi-day trigger as described by Finect on 27 Oct 2026 (company-reported, no numeric parameters given).

Benchmarks (reported, not part of the gate): traditional portfolio optimisation portfolios (mean-variance, maximum Sharpe, minimum variance, risk parity), fitted on 2007 to 2019 only, run through the same execution function and costs.

Robustness checks:
- Holm correction across the challenger comparisons. Log how many agent versions were tried before the final one.
- Cost sensitivity: rerun with higher costs, with exits costing more than entries plus a market impact term that grows with trade size.
- Show the 2022 to 2025 result again with the largest drawdown episode removed. A pass that depends on one episode is reported as fragile.
- A 12-month shadow period with no market drawdown is reported as "inconclusive", not "passed".
- Optional input: a public market-stress indicator (VIX vs VIX3M, or recent volatility vs its normal level), used as a model input or to trigger the fallback. It also gives the drift monitor alert a concrete number.

Rough cost (ALL ESTIMATES): course build by the 4 to 5 person team, part-time, about 6 weeks. At a firm: 1 ML engineer (half-time, 12 weeks) plus the quant analyst (a quarter of their time), then about a tenth of one person's time to run and monitor. Infrastructure: laptop CPU for training, GitHub Actions, W&B, a small self-hosted container, under €50 per month.

| Risk | Mitigation |
| --- | --- |
| Data quality: Yahoo errors (missing days, price spikes, adjustments that change on re-download) | Validation tests on every snapshot (no missing trading days, no extreme daily moves, all 5 tickers present); frozen DVC snapshot with checksum |
| Model error: overfitting, since about 640 training decisions (ESTIMATE) is little for RL | Median of 5 seeds; feasibility ceiling check before training; simple-rule challengers; small model with only 3 actions |
| Model error: regime change (for example 2022, when stocks and bonds fell together) | Monitor input drift and alert above a set limit (limit to be defined); fall back to the current rule when inputs are out of range |
| Operational: Friday batch fails or data arrives late | Automatic fallback to the current rule; alert to the quant analyst; no recommendation without fresh data |
| Operational: portfolio managers trust the agent blindly | Human approval on every trade; log every recommendation, decision and outcome; monthly review of agreement vs overrides |
| Operational: a new model version performs worse | Model registry with versions; one-step rollback to the previous approved version, or to the current rule if no approved version exists |

Scales to (ideas, not findings): the firm's conservative and growth model portfolios, UCITS ETF versions, indexed pension plans, other rule-based rebalancing jobs.

### Open gaps
1. Baseline max drawdown, return, trading cost and tracking error are To be measured over 2007 to 2021 (feasibility check and challenger selection) and 2022 to 2025, before any model is trained.
2. Define `tracking_error` in this README and in `config.yaml` (proposed: annualised standard deviation of the difference between portfolio and target-portfolio weekly returns) and set X from the baseline on 2020 to 2021.
3. Not stated: which weights each action moves toward target (Friday or Monday pre-trade), and which weights the Friday cost estimate uses.
4. Not stated: starting weights on the first decision date and at the start of 2022, and the scope of the "every day in exactly one window" test.
5. `config.yaml` needs fixed meanings for: "±5%" and "±2.5" (percentage points proposed), the quarterly date, daily weights for the persistent rule, simple or compounded weekly reward, the drawdown penalty reference, and a minimum trade size (Finizens uses one).
6. "Confidence" is an action probability, not a calibrated confidence. The 60% and 10% thresholds are estimates. The weekly vs monthly committee cadence is undefined for large changes.
7. Before any training: a timing-only agent with perfect foresight on 2007 to 2021 sets the ceiling for the drawdown reduction. The KPI target is set from it. Rough estimate: timing alone may not reach 20%, because the agent cannot hold fewer stocks than drift already gives it, and in 2022 stocks and bonds fell together so drift was small.
8. Evidence limits: 2020 to 2021 includes the COVID crash, and there are only about 950 weekly decisions in total (ESTIMATE). Not yet in the risk table.
9. "Wide drift band" as the cause is a hypothesis. The band research is not done.
10. The snapshot owner is named (Ricardo Arciniegas). The personal-use claim comes from yfinance's documentation, not from Yahoo's own terms. Still open: name who read Yahoo's terms, with the date.
11. Check the `yfinance` notes for the pinned version (the cited pages were for older versions), confirm the tickers. Confirmed: all five ETFs have Yahoo data from 2007-05-30 (BIL is the latest). Verified by the snapshot download on 11 Nov 2026: 4,679 trading days per ticker, no gaps, no missing values.
12. The drift monitor alert limit has no number. The €0.01 cost limit is compute only. The scaling claims are ideas.
13. Challengers check weekly, whereas Indexa monitors daily. The project name is not chosen.
14. The label is only ever 0.0 (about 55% of decisions) or 1.0 (about 45%), never 0.5, because the reward is nearly linear in the action. Decide whether to keep three actions.

### Stage 3 update
Added in Stage 3. The business case above is unchanged, as submitted. This part says what the live service changes for the desk, what it costs to run, and what became of each commitment. Results come from one run of `python -m src.main` on the official snapshot before the v1.1.0 release (`dev` at `cc40b45` plus #125), with the shipped settings; the RL agent and the grid search are reported from the same run with `rl.enabled` and `selection.enabled` switched on. Validation is 2020 to 2021.

**What changes for the desk.** Before, the Friday batch wrote a CSV. Now the portfolio manager sends their positions (ticker and market value), the portfolio's drawdown, the weeks since the last rebalance and recent prices to a web address. They get back the recommendation (0.0, 0.5 or 1.0), a proposed portfolio, a trades list and one plain sentence saying why. They make two choices, in their own words: the **target weights** (their own policy mix, or a calculated one: minimum variance, maximum Sharpe, mean-variance or risk parity) and the **rebalancing method** (smart, where our model decides; calendar; tolerance band; or calendar and band). The review frequency (daily, weekly or monthly) is a setting, weekly by default. The portfolio manager still approves every trade.

**What it changes in the decisions today: nothing.** No model has passed the gate, so the service answers with today's rule (quarterly, plus the 5-point drift check) and says so in its reply. The desk gets the same answer as before, with a ready trades list instead of a CSV.

**Cost of running it.** GitHub Actions on GitHub-hosted runners (the repository is public), a Weights & Biases team account for tracking and the model registry, the GitHub container registry for the image, and a self-hosted always-on machine behind a Cloudflare tunnel for the service. No paid component is used. The estimate in "Value, cost and risks" (under €50 per month for infrastructure) is unchanged. Time per request, measured locally in rule-only mode: 41 ms, with about 190 MB of memory, against the limits above (under 60 s and under €0.01 per decision); the latency on the host: PENDING, measured at the v1.1.0 release.

**What became of each commitment** (status on 18 Nov 2026):

| Commitment in this section | Where it lives | Result |
| --- | --- | --- |
| Quality gate, `max_drawdown_reduction >= 0.20` on validation 2020 to 2021 | `evaluate.check_gate`, run by `main.py` | Stage 2 classifier: -0.047 (-19.6% against -18.7%). **Not met.** Nothing is saved or shipped |
| Reinforcement learning agent through the same gate, median of 5 seeds | `rl_agent.py`, run by `main.py` (#102) | Median of 5 seeds: +0.019 (seeds 0.019, 0.019, 0.019, 0.024, 0.019). **Not met.** The 60% fallback would hand the decision to today's rule on 22% of validation weeks |
| Simple-rule challengers: current rule, bands of 2.5 and 1.5 points, persistent drift, asymmetric rule, matched-exposure mix; the best is selected on validation | `rules.py`, reported by `main.py` | Persistent drift selected: -18.40% max drawdown and 14.34% annual return against today's rule's -18.74% and 13.72%. The two bands and matched exposure fail the return guard |
| Traditional benchmarks (mean-variance, maximum Sharpe, minimum variance, risk parity), reported and never gated | `benchmarks.py`, reported by `main.py` | Fitted on the train years with a 60% asset cap, covariance shrinkage and zero cash weight. Minimum variance: 25.3% SPY, 60.0% IEF, 14.7% GLD (max drawdown -8.3%); maximum Sharpe: 27.5% SPY, 60.0% IEF, 12.5% GLD (max drawdown -8.5%); mean-variance: 50.3% SPY, 27.8% IEF, 22.0% GLD (max drawdown -16.7%); risk parity: 14.8% SPY, 11.2% EFA, 59.1% IEF, 14.9% GLD (max drawdown -8.9%). These allocations change the policy mix, so they are reported separately from the gate. |
| Guards: annual net return, annual trading cost, tracking error | `evaluate.guard_report`, reported by `main.py` | The tracking-error limit is 0.012, twice today's rule (0.0059). Classifier: return shortfall 0.0063 against a limit of 0.0025 (**failed**), cost ratio 1.12 against 2.0 (passed), tracking error 0.0025 against 0.012 (passed) |
| Release decision on 2022 to 2025, run once | `evaluate.release_decision`, the test audit in `main.py` | **Not run:** no model passed the gate, so the test years stay sealed |
| Robustness checks: Holm correction, cost sensitivity, the largest drawdown episode removed | `robustness.py`, reported by `main.py` | Feasibility ceiling: a perfect-hindsight agent on 2007 to 2021 reduces max drawdown by only 0.0044, so **the 0.20 gate cannot be reached with these three actions**. Cost sensitivity (classifier): -0.047 with flat costs, -0.047 with realistic costs. One version scored on validation with the shipped settings (six with the RL seeds). Holm correction and episode removal run only in the test audit, which stays sealed |
| Walk-forward check and a small grid search on the train years, every try logged | `selection.py`; `selection` in `config.yaml` (off by default) | Seven yearly blocks 2013 to 2019 (table below): median -0.0013. Grid of six trials: best C = 1 without class weights (median -0.0010), -0.031 on validation, gate not met. Review frequency net of costs: daily -0.0094, weekly -0.0010, monthly +0.0015 |
| Drift monitor alert | `monitoring.py`, `scripts/monitor_report.py` (#122) | Largest PSI of SPY, EFA, IEF and GLD daily returns (last 180 days against the train years) above 0.2. On the official snapshot it fires for the week of 26 Dec 2025 (EFA 0.254) |
| 12 months of shadow operation | operation at the firm | **Not done.** It needs a year of running alongside the current process, which is outside the course |
| Optional market-stress input (VIX) | none | **Not built** |

**What became of each open gap** (status on 18 Nov 2026, checked against `dev`). The list above is the submitted text and is not edited.

| Gap | Status |
| --- | --- |
| 1. Baseline measures | **Closed.** Today's rule on 2020 to 2021: max drawdown -18.74%, annual return 13.72%, volatility 13.81%, Sharpe 0.99, trading cost 0.025% a year, tracking error 0.0059 |
| 2. Tracking error | **Closed** (#64): the annualised standard deviation of the difference between portfolio and target-portfolio weekly returns (`evaluate.tracking_error`); X = 0.012 (`guards.max_tracking_error`), twice today's rule on 2020 to 2021 (0.0059) |
| 3. Which weights the actions and costs use | Decision timing **closed**: the state uses the pre-trade Friday weights, and the trade happens at the next trading day's close (`docs/MODULE_SPECS.md`, portfolio). The weights behind the cost estimate are not restated there |
| 4. Starting weights | The simulation starts at target weights on the first decision date (2007-09-07). The start of 2022 and the "every day in one window" test are not checked here |
| 5. Meanings in `config.yaml` | Mostly **closed**: "±5%" is `drift_band: 0.05` in absolute points, the quarterly date is the first Friday of January, April, July and October, `penalty_lambda` is 1.0, `min_trade` is 0.0. Not restated: daily weights for the persistent rule and simple or compounded reward |
| 6. "Confidence" | **Open**, stated as a known limit in the model card |
| 7. Feasibility ceiling | **Closed** (#101): perfect hindsight on 2007 to 2021 reduces max drawdown by 0.0044, far below the 0.20 gate. That window differs from validation, so it is not directly comparable with the validation results |
| 8. Evidence limits | **Open**, stated as a known limit in the model card |
| 9. Wide drift band as the cause | **Open**: the band research is not done |
| 10. Yahoo's terms | **Open**: the snapshot owner is named, who read the terms and when is not |
| 11. `yfinance` and tickers | Tickers and data **confirmed** on 11 Nov. The notes for the pinned `yfinance` version are not rechecked |
| 12. Drift alert limit | **Closed** (#122): PSI above 0.2, see Monitoring |
| 13. Daily or weekly challengers; project name | **Open** |
| 14. Three actions or two | **Answered:** on the train years (643 weeks) the best action is no trade 55.4% and full rebalance 44.6%; the half step is never best (0.0%). Validation (104 weeks): 51.0% / 49.0% / 0.0% |

### Stage 3 finding and the pilot (decision D22, 26 Nov 2026)
Added after the tables above. The business case, the metric, the 0.20 threshold and the data split are unchanged. This part tells what Stage 3 found and the pilot that follows from it.

**The finding: timing is the wrong lever.** The original design gave the model one tool: decide *when* to move back to the fixed approved mix. The gate rejected that model (-0.047: a 4.7% deeper worst loss than today's rule), and a perfect-hindsight agent with the same tool improves the worst loss by only 0.0044. Drawdown risk is not managed by when the portfolio is rebalanced; it is managed by how much risk the portfolio holds. The gate did its job: it kept a model that would have made losses worse away from the desk.

**The pilot: the lever the desk actually uses.** Portfolio managers manage drawdowns by de-risking within the mandate when markets turn. The pilot gives the model that lever and keeps the same target:

- **Actions:** each week, rebalance fully to the approved mix (1.0) or move fully to a committee-approved defensive mix (2.0): SPY 20%, EFA 10%, IEF 30%, GLD 10%, BIL 30% (equities from 60% to 30%). "No trade" and the half step are no longer model actions; today's rule still uses them.
- **Why cash-led:** in a rate shock (late 2016 inside the train years, 2022 in the test years) bonds fall with equities. A bond-heavy defensive mix was tried first and lost in 2016.
- **Scope:** one mandate that has approved the 30% to 60% equity band. A portfolio manager approves every switch; the API's reason names the risk readings the model reacted to.
- **Label:** the best action over the next 13 weeks (`portfolio.reward.horizon`), with `penalty_lambda` raised from 1 to 20 so that new drops below the previous high dominate the reward. One-week labels turned out to be noise. The last 13 training decisions are dropped because their labels reach into validation.
- **Inputs:** five risk readings (`features.model_inputs`): SPY and EFA 20-day volatility, SPY and EFA 12-week return, and the portfolio's drop from its peak.

**How it was chosen.** Every setting was chosen on the train years only, by walk-forward (seven yearly blocks, 2013 to 2019, each scored by a model trained on the years before it). The rule: the highest median `max_drawdown_reduction`, with no year below -0.05.

| Candidate (train years, walk-forward) | Median | Worst year |
| --- | --- | --- |
| Three actions (no trade, rebalance, defensive), one-week label, `penalty_lambda` 1, all inputs, bond-heavy mix | +0.003 | -0.342 |
| Same with a 4, 8 or 13-week label | -0.019 to -0.066 | down to -0.554 |
| Rebalance or defensive, `penalty_lambda` 5 or 20, 4 or 13 weeks, all inputs, bond-heavy mix | +0.003 to +0.100 | -0.342 at best |
| Rebalance or defensive, `penalty_lambda` 20, 13 weeks, cash-led mix, two volatility inputs | +0.103 | -0.097 |
| **Rebalance or defensive, `penalty_lambda` 20, 13 weeks, cash-led mix, five risk inputs (chosen)** | **+0.131** | **-0.012** |
| Same with `penalty_lambda` 5 and 4 weeks | +0.006 to +0.031 | -0.158 at worst |

**What we looked at, and when.** Validation was run twice: first for a three-action version with a one-week label (-0.017, gate not met), which is why longer horizons were tried, then once for the chosen settings. Passing the gate triggered the one-time test audit on 2022 to 2025. No setting was changed after either result.

**Results** (one run of `python -m src.main` on the official snapshot):

| | Today's rule | Pilot model |
| --- | --- | --- |
| Validation 2020 to 2021: max drawdown | -18.7% | **-9.7%** |
| Validation: `max_drawdown_reduction` | | **0.48, gate met** |
| Validation: annual return | 13.7% | 7.9% |
| Validation: annual trading cost | 0.025% | 0.15% |
| Test 2022 to 2025 (audit, run once): max drawdown | -20.1% | -16.5% |
| Test: `max_drawdown_reduction` | | 0.18, below 0.20 |
| Test: annual return | 7.8% | 5.8% |
| Test: annual trading cost | 0.01% | 0.58% |

- **All three guards fail** on validation: return shortfall 0.058 (limit 0.0025), cost ratio 5.9 (limit 2.0), tracking error 0.066 (limit 0.012).
- **The release decision on the test years is "do not release"**, for four reasons: the gate on test (0.18), return shortfall 0.020, cost ratio 39.2 and tracking error 0.033.
- **It behaves like insurance, mostly by holding less equity.** 87% of the training labels are "defensive", so the model is defensive much of the time. It halved the worst loss in the COVID crash and cut it by 18% on 2022 to 2025, for 2 to 6 points of return a year.
- **A simple rule does almost as well.** Going defensive whenever SPY's 20-day volatility is above its 60th percentile on the train years gives +0.47, +0.38 and +0.61 in 2009, 2010 and 2011, +0.23 in 2018, and close to 0 in calm years (worst -0.02). It is the challenger any future model must beat.

**Why it ships as a pilot.** The course gate is the validation gate, and it is met, so the model is saved, registered and can carry the `prod` alias. The test audit and the guards say it is not ready to replace today's rule across the firm, and we do not claim that. The business decision is narrower: run it on one mandate, with a manager approving every switch, and decide after the pilot whether the protection is worth the return given up. The release decision is advisory for this pilot; v1.1.0 (today's rule) stays one rollback away.

**What we do not claim.** Not better risk-adjusted return (the test Sharpe is lower: 0.61 against 0.72), not a market forecast, not autonomous trading, and not a result on any hedge other than the five ETFs.

**Next: pilot B, an optimizer within approved bands.** In a standalone simulation on the train years (not this pipeline, and with the volatility rule above as the "when"), letting an optimizer choose the defensive mix inside committee-approved bands (SPY 15 to 40%, EFA 5 to 20%, IEF 20 to 50%, GLD 0 to 15%, cash 0 to 30%) did better than the fixed mix:

| 2008 to 2019, standalone simulation | Worst loss reduction | Annual return |
| --- | --- | --- |
| Today's rule | | 6.3% |
| Fixed cash-led mix (pilot A) | 0.48 | 5.9% |
| Risk parity within bands | 0.60 | 6.4% |
| Minimum variance within bands | 0.67 | 5.4% |

Both optimizers hold 45% to 48% in IEF when defensive, and the train years were years of falling rates, which flatter bonds. So pilot B would run in shadow (logged next to pilot A, never acted on) with a duration cap, and replace pilot A only after it beats it through the same gate.

---

## 2.6-ML-Ops

### Live links
| What | Where |
| --- | --- |
| Live API (Swagger UI) | https://etf-api.mpholdings.co/docs |
| Health: release, commit and model served | https://etf-api.mpholdings.co/health |
| Data versions (DVC remote) | https://dagshub.com/smiggus/2.6-ML-Ops |
| Experiments and model registry | W&B project `ie-mbds-group-2/etf-rebalancing`, model `rebalance-model` (alias `prod`) |
| Release images | `ghcr.io/ie-mbds-group-2/etf-rebalancing-api` (one tag per release, plus `:release`) |
| Business video | see "Business video" below |

## Project
Weekly rebalancing advice for a balanced 5-ETF portfolio (SPY, EFA, IEF, GLD, BIL). A classifier recommends each Friday whether to rebalance to the approved mix or to move to a committee-approved defensive mix (decision D22, a pilot for one mandate; a portfolio manager approves every switch). If the model is unsure, today's rule applies instead.

The quality gate is `max_drawdown_reduction >= 0.20` on validation (2020 to 2021). The Stage 2 timing model does not meet it; the D22 pilot model does (0.48), at a cost in return. See "Stage 3 finding and the pilot" in section 1.

## Model card

### Purpose and users
At each review (weekly by default) the pilot model (decision D22) recommends one of two actions for the balanced 5-ETF portfolio: rebalance fully to the approved mix (1.0) or move fully to the committee-approved defensive mix (2.0). The Stage 2 model chose among leave it (0.0), rebalance halfway (0.5) and rebalance fully (1.0). Portfolio managers decide and approve every trade. The quant analyst runs the weekly batch and watches the model. The Investment Committee approves large changes. These roles are assumptions of the business case.

The model only decides *when* to de-risk to a mix the committee approved. It does not choose the targets, the defensive mix or the assets; that de-risking is a narrow, pre-approved form of tactical allocation, run as a pilot on one mandate. It is not meant for other tickers or portfolios, for use without human approval, or for real money: the client is hypothetical.

### Data
| Item | Value |
| --- | --- |
| Source | Yahoo Finance daily prices (close and volume) for SPY, EFA, IEF, GLD and BIL, through `yfinance`. The yfinance documentation says the Yahoo Finance API is for personal use only, so a real firm would need a licensed source |
| Snapshot | 4,679 trading days per ticker, 2007-05-30 to 2025-12-31, downloaded on 11 Nov 2026. Versioned with DVC and stored on DagsHub (public: https://dagshub.com/smiggus/2.6-ML-Ops); Git keeps only the small `.dvc` pointer files, never the CSVs |
| Raw file checksum | `data/raw/prices.csv`: SHA-256 `3cce101c20eb1bcd5f453176affaa3c7f4a3f470a89973de47617134d6705526` |
| Inference file checksum | `data/inference/prices_latest.csv`, the last 300 trading days of the same snapshot (2024-10-21 to 2025-12-31): SHA-256 `b5adf3d40afbf760afcb1527c07821064099a7587573b67a8d5ee3f02515e0f3` |
| Split | By date. Train 2007-09-07 to 2019-12-31 (includes the 2008 crash), validation 2020 to 2021, test 2022 to 2025 (sealed: read once, at the release decision) |
| Checks on every run | All five tickers present, the same dates for every ticker, close above 0, no missing values, no daily move above 25%. Any failure stops the run |

A new download gives slightly different prices and so a different checksum. Use the versioned file (`dvc pull`) and do not re-run `scripts/fetch_prices.py` unless you mean to make a new snapshot.

### Model and features
- **Default model** (`model.type: classifier`): a multinomial logistic regression with balanced class weights and a fixed seed (42). It is fast, repeatable and easy to explain to a portfolio manager. Balanced weights stop it defaulting to the most common action.
- **Challenger** (`model.type: fitted_q`): a reinforcement learning agent (fitted Q iteration, scikit-learn only). It is meant to go through the same gate as the classifier. `main.py` runs it when `model.type` is `fitted_q`, or reports it next to the classifier when `rl.enabled` is true (#102). The shipped setting is `classifier`.
- **Inputs** (`features.model_inputs`, decision D22), all known at the close of the review day: SPY and EFA 20-day volatility, SPY and EFA 12-week return, and the portfolio's drop since its last high. The decision table still holds every state column (weights, drift, 4-week returns, weeks since rebalance, cost of a full rebalance); the Stage 2 model used them all.
- **What it learns**: the action with the best reward over the next 13 weeks (`portfolio.reward.horizon`). Reward = that window's portfolio return, minus 0.1% of the value traded, minus 20 times (`penalty_lambda`) the new drop below the previous high. Stage 2 used one week and a penalty of 1.
- **Fallback**: if the model's probability for its preferred action is below 60%, or an input is missing, today's rule applies instead.

### Calculated allocation targets

The four calculated targets are fitted at every retrain on prices through `split.train_end`.
Minimum variance, maximum Sharpe, mean-variance and risk parity share the benchmark optimizer,
Ledoit-Wolf covariance shrinkage and a configurable cap of 60% per risky asset.
The BIL cash ticker receives zero weight. Maximum Sharpe subtracts BIL returns as the risk-free rate.
Changing the cap changes the investment mandate and requires review.

The API and pipeline read the reviewed weights in `target_weights.calculated`.
For a calculated target, `smart` serving falls back to calendar-and-band and explains the reason.
The API reports the training-period tracking-error estimate stored with the fitted weights.
The estimate stays fixed across requests until the next reviewed refit.
Models evaluated with calculated targets are research candidates. Serving calculated targets uses the
rule even if a model is present. The existing policy target keeps its normal smart behavior.
During grid search, calculated targets are refitted inside each training window before its scoring
block so later training prices cannot influence earlier allocation decisions.

Run `python -m scripts.fit_targets` at every retrain and submit the updated configuration for review.
The generated block records the snapshot checksum, return dates, training cut-off, optimizer settings
and training-period tracking errors as machine-readable data. Config loading rejects stale split/settings
metadata, and calculated-target training verifies the actual snapshot checksum before it starts.

Every saved model includes its training target method and weights inside its joblib artifact and W&B
metadata. The API uses a model only when those values match the configured target. Older artifacts
without target metadata fall back to the rule until retrained.

### The gate and the honest result
A model is only saved, registered and served if `max_drawdown_reduction >= 0.20` on validation (2020 to 2021). That is a worst loss at least 20% smaller than today's rule (quarterly rebalance plus a 5-point drift check).

| | Max drawdown, validation 2020 to 2021 |
| --- | --- |
| Today's rule | -18.7% |
| Stage 2 classifier | -19.6% |
| `max_drawdown_reduction` | **-0.047, gate NOT met** (needs 0.20 or more) |
| D22 pilot model (two actions, 13-week label, five risk inputs) | -9.7% |
| `max_drawdown_reduction` | **0.48, gate met** |

The Stage 2 classifier is not saved, not registered and not shipped. The D22 pilot model is: its guards, the test audit and how it was chosen are in section 1, "Stage 3 finding and the pilot". Without a model that passed, the live service answers with today's rule and says so in its reply (release v1.1.0). We did not tune the Stage 2 model on the validation years; the pilot changed the decision the model makes, chose every setting on the train years, and discloses each look at validation and test. Stage 3 adds the reinforcement learning agent, simple-rule challengers and benchmark portfolios, and a release decision on 2022 to 2025 that runs once.

### Why the label serves the gate
The gate asks for one thing: on validation (2020 to 2021) the model's maximum drawdown must be at least 20% smaller than today's rule (`max_drawdown_reduction >= 0.20`). The label is chosen to push in that direction, and it is worth saying how far it can.

- **The link.** Maximum drawdown is the deepest fall from a running peak. A week can only deepen it by ending below the previous high, that is, by making a new low. The reward charges exactly that: it subtracts `penalty_lambda` times the new drop below the previous high. So the label prefers the actions that avoid the steps that build the worst trough.
- **The gap.** The label is picked one week at a time, while maximum drawdown belongs to the whole path. A week that makes no new low gives no drawdown signal at all, and the label there is decided by return and cost alone. The label is therefore a proxy for the gate's measure, not the measure itself.
- **How the proxy was tested.** First, the perfect-hindsight ceiling: an agent that knows the future reduces maximum drawdown by only 0.0044 on 2007 to 2021, so no model that only chooses among the three rebalancing actions can reach 0.20. The limit is the action space, not the model. Second, the reinforcement learning agent, which optimises several weeks at once instead of one: median of 5 seeds +0.019 on validation, best seed +0.024. Third, the gate itself blocked every Stage 2 model, so today's rule served (decision D8); the Stage 3 pilot changes the action and passes (section 1). That is the design working as intended, and we report it as it is.
- **What would close the gap.** Actions that can change the mix itself (dynamic weights within a mandate band), and a gate chosen on the training years instead of fixed in advance. More than three actions is the first step under "A stronger agent" in [Future work](#future-work); the other two come after it.
- **What the pilot changed (D22).** It closes the first two gaps above and keeps the gate as it is. The new action changes how much risk the portfolio holds, which can move the worst loss. The label looks 13 weeks ahead, so it sees a drawdown as the multi-week episode it is. A penalty of 20 makes new lows dominate the reward, so the label is close to "which action avoids the deeper fall". The gate is then met on validation (0.48); the test audit (0.18) and the return given up are reported next to it.

The metric (`max_drawdown_reduction`), the threshold (0.20) and the direction (at least, on validation) are the same here, in `TEAM_BRIEF.md` and in `config.yaml` (`quality_gate`).

### Walk-forward results per year
Train years only, shipped settings; each year scored by a model trained on the years before it.

| Year | Today's rule max drawdown | Model max drawdown | `max_drawdown_reduction` |
| --- | --- | --- | --- |
| 2013 | -6.11% | -6.07% | 0.0058 |
| 2014 | -4.50% | -4.54% | -0.0092 |
| 2015 | -7.63% | -7.49% | 0.0193 |
| 2016 | -3.38% | -3.41% | -0.0079 |
| 2017 | -1.42% | -1.42% | -0.0001 |
| 2018 | -10.60% | -10.96% | -0.0334 |
| 2019 | -2.68% | -2.69% | -0.0013 |
| Median | | | -0.0013 |

### Known limits
- **Little evidence.** Validation contains the COVID crash, one stress episode, and there are only about 950 weekly decisions in total (estimate).
- **Flat costs.** Trading costs are a flat 0.1% of the value traded. Commission, slippage and market impact are a sensitivity check, not the default.
- **The half step never wins.** On the train years the best action is no trade 55.4% and full rebalance 44.6% of the time, and the half step 0.0%; on validation 51.0%, 49.0% and 0.0%. The D22 pilot drops it.
- **The pilot is insurance, not skill.** 87% of its training labels are "defensive"; it gives up 2 to 6 points of annual return, trades more than today's rule, fails all three guards and scores 0.18 on the test audit. It is a pilot on one mandate, not a replacement for today's rule.
- **Rates.** The defensive mix holds 30% IEF. In a year like 2022, when bonds and equities fall together, that part does not protect.
- **"Confidence" is a probability**, the model's probability for its preferred action. It is not a calibrated confidence.
- **Narrow scope.** Five ETFs, long only, fixed target weights. Positions in any other ticker are rejected.
- **Hypothetical client, public prices.** Nothing here has been tested with real money or real client data.
- **Small trades.** `portfolio.min_trade` is 0.0 today, so every trade is kept and buys and sells net to zero. If it is raised, trades below it are dropped and the remaining buys and sells may no longer net exactly to zero.
- **Validation is not the release decision.** A model that passes the gate can still fail the guards on 2022 to 2025 (return, cost, tracking error, the best simple rule).

### What triggers a retrain
One list, used by the monitoring (section "Monitoring") and by the people who run the service. Retrain, and run the quality gate again, when any of these happens:
- **Monitoring:** the fallback rate is above 50% for 4 weeks in a row (the model is rarely confident enough to override today's rule), measured from the predictions the API logs to Weights & Biases; or the drawdown reduction against today's rule is below 0 over a quarter (the model does worse than the rule it replaces), measured from the realised portfolio values in the monthly review. The API logs no portfolio values, so it cannot measure this one.
- **Data:** a new price snapshot is adopted (a new checksum), or the weekly data check fails.
- **Inputs:** the input drift alert fires. Proposed: it has no numeric limit yet (open gap 12 in section 1).
- **Use:** the monthly review shows the portfolio managers overriding the recommendation much more than they follow it.
- **Settings:** the target weights or the rebalancing method change, because the labels depend on them.

A retrained model must pass the gate again before it takes the `prod` alias. If a new version performs worse, roll back to the previous approved version, or to today's rule when there is none.

### Who owns it
At the firm: the quant analyst runs and monitors it, portfolio managers decide, IT keeps the infrastructure running. In this project: the module owners in the table at the end of this file. Ricardo Arciniegas owns the data snapshot and Miguel Palanca owns the release.

### Version served
| Item | Value |
| --- | --- |
| Served now | `GET /health` reports it: `version` (the release tag baked into the image, such as `v1.0.2`), `commit` (the exact commit), and `model_version` (`local:model.joblib`, the concrete W&B version baked in at release, such as `rebalance-model:v0`, or `rule` when no approved model is loaded) |
| Prod model version | `rebalance-model:v0`: the D22 pilot model, alias `prod`, registered from W&B run `613scx7q` (validation 0.48, test audit 0.18), live since release v1.2.3 (2 Dec 2026) |
| Live latency | `POST /predict` with `scripts/sample_request.json` through the public URL: median 0.73 s over 20 calls (0.61 to 1.14 s), measured 2 Dec 2026 on v1.2.3 |
| How it changes | Publishing a release builds the image and moves `:release`; the host pulls it. A rollback moves `:release` back to an earlier tag's image. Both are in "Releases and rollback" below |

## Install
```bash
conda env create -f environment.yml
conda activate mlops-group2
```
This works on macOS, Windows and Linux. CI, Docker and the live service use the exact versions in `conda-lock.yml`. That file is made for Linux only (`linux-64`), so on a Mac or a Windows PC use the command above, or run the Docker image below. On Linux: `conda-lock install -n mlops-group2 conda-lock.yml`.

## Get the data
The pipeline never downloads data. The price snapshot is versioned with DVC and stored on DagsHub, a public repository (https://dagshub.com/smiggus/2.6-ML-Ops), so reading it needs no account or token. The CSVs are not in Git, because Yahoo's API is for personal use only; Git keeps the `.dvc` pointer files and `dvc.lock`.

```bash
dvc pull      # downloads data/raw/prices.csv and data/inference/prices_latest.csv
dvc repro     # runs the pipeline (python -m src.main) only if code, config or data changed, and updates dvc.lock
dvc status    # "Data and pipeline are up to date" when dvc.lock matches code, config and data
```

1. After `dvc pull`, check each file's SHA-256 against the Data table in the Model card above. On Windows: `certutil -hashfile data\raw\prices.csv SHA256`. On Mac or Linux: `shasum -a 256 data/raw/prices.csv`. Expected: `3cce101c...` for the raw file and `b5adf3d4...` for `data/inference/prices_latest.csv` (the last 300 trading days of the same snapshot).
2. Writing to DagsHub (a new snapshot) needs a token: `dvc remote modify dagshub --local auth basic`, then `--local user <name>` and `--local password <token>`. They go in `.dvc/config.local`, which Git ignores; copy `.dvc/config.local.example` and fill in your own values. Never put the token in a tracked file.

Run `python scripts/fetch_prices.py` only to make a new snapshot. Downloads differ over time, so a new file has a different checksum and gives different results.

## Refit calculated allocation targets

At each retrain, run `python -m scripts.fit_targets` against the frozen training snapshot.
The command fits minimum variance, maximum Sharpe, mean-variance and risk parity with the
same optimizer as the benchmark report. It uses prices through `split.train_end` only.
Covariance shrinkage stabilizes the estimates, `benchmarks.max_weight` caps each asset,
and the cash ticker has zero weight in the four risky allocations. Maximum Sharpe uses
cash returns as its risk-free return.

The command updates `target_weights.calculated` in `config.yaml` and records the source
checksum, return dates and machine-readable fit provenance. Submit the changes through a reviewed PR when
retraining so the API reads the same versioned weights.
No access to the snapshot? Make sample data instead: `python -m scripts.make_sample_prices`. The prices are random, every run logs that they are SYNTHETIC, and the unit tests use them (CI runs the pipeline on the real snapshot through `dvc pull`). The script refuses to overwrite a file that already exists unless you pass `--force`, so it cannot replace the real snapshot by accident. Results on sample data mean nothing.

## Run
```bash
python -m src.main
```
One command runs every step and writes these files. Git ignores them.

| File | What it is |
| --- | --- |
| `data/processed/clean.csv` | cleaned prices |
| `models/model.joblib` | the fitted model |
| `reports/predictions.csv` | one recommendation per decision date, with a fallback flag |
| `reports/challengers.csv` | one row per simple rule over the validation years: max drawdown, return, cost, tracking error and guard results |
| `reports/benchmarks.csv` | the four traditional portfolios over the validation years: weights, max drawdown, return, volatility, Sharpe, cost (reported, never gated) |
| `reports/metrics.json` | validation scores, model against today's rule, the gate result, the guards, the chosen challenger and the benchmarks |
| `reports/selection.csv` | parameter trials and median training-period walk-forward scores when `selection.enabled` is true |
| `reports/frequency_comparison.csv` | daily, weekly and monthly review compared on the train years, net of costs, when `selection.enabled` is true |
| `reports/robustness.json` | historical hindsight diagnostic, validation under flat and realistic costs, number of versions scored on validation, and test-audit status |
| `reports/proposed_portfolio.csv`, `reports/trades.csv` | only when `data/inference/positions.csv` exists: the recommendation for that book, its proposed portfolio and the trades |

The robustness report records episode exclusion and Holm-adjusted challenger comparisons when the model passes the validation gate and reaches the test audit. Otherwise the report marks the test period as sealed. With W&B tracking active, the run also logs a robustness table.

The log (`logs/pipeline.log`) says "Quality gate met" or "NOT met". If the data or config is wrong, the run stops with exit code 1 and says what to fix.

The predictions use the inference file, which ends in 2025. They are a demo of the output, not out-of-sample evidence.

## Serve the API
The service has two endpoints: `GET /health` (is it up, which model and release) and `POST /predict` (a portfolio's positions and recent prices in; a recommendation, the reason, a proposed portfolio and a trades list out).

```bash
cp .env.example .env     # first time only (Windows: copy .env.example .env)
uvicorn src.api:app      # from the repository root, with mlops-group2 active
```
Then open `http://127.0.0.1:8000/docs` for the interactive page, where you can try both endpoints.

**Settings** live in `.env` and never go in Git. Running locally needs no key.

| Name | Meaning |
| --- | --- |
| `MODEL_SOURCE` | `local` reads `models/model.joblib`; `wandb` downloads the model with the alias `prod` |
| `WANDB_MODE` | `online`, `offline` or `disabled` |
| `WANDB_API_KEY` | your **own** key, only for `wandb` or `online` (team `ie-mbds-group-2`, ask Miguel for an invite) |
| `WANDB_ENTITY`, `WANDB_MODEL_ALIAS`, `APP_VERSION` | the W&B team, the model alias (`prod`) and the release name shown by `/health` |
| `APP_COMMIT` | the deployed commit, shown by `/health` as `commit`. The release image has it baked in; leave it as `local` on your machine |
| `MODEL_VERSION` | the W&B version of a local model file, shown by `/health` as `model_version` (e.g. `rebalance-model:v7`). The release image has it baked in; leave it empty on your machine, and `/health` shows `local:model.joblib` |

**No model yet?** No model has passed the gate, so none is saved. The service still starts and answers with today's rule, with `fallback: true` and the reason in plain words.

**Call it with `curl`**, using the sample request (`scripts/sample_request.json`, built from sample prices):
```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @scripts/sample_request.json
```

| You send (`/predict`) | |
| --- | --- |
| `as_of` | the review date |
| `positions` | a list of `{ticker, market_value}`; only the configured tickers, values 0 or more, total above 0 |
| `drawdown` | 0 at the portfolio's peak, negative below it |
| `weeks_since_rebalance` | reviews since the last rebalance, 0 or more |
| `prices` | at least 61 trading days of the five ETFs (`api.min_history_days`) |
| `target_method`, `rebalancing_method`, `portfolio_id` | optional; the defaults are the policy mix and our model (`config.yaml`) |

You get back `recommendation` (1.0 = rebalance to the approved mix, 2.0 = move to the defensive mix; today's rule answers 0.0 or 1.0), `fallback` (true when today's rule decided), `reason`, `proposed_portfolio` (ticker, weight, value), `trades` (ticker, side, value, weight before and after) and `model_version`. A field that breaks the request gives HTTP 422 with the allowed values. Data the pipeline cannot use gives HTTP 422 with the pipeline's own message. Prices and positions are never logged.

Check a running service end to end (works on a local run, a Docker run or the live URL):
```bash
python scripts/smoke_test.py --url http://127.0.0.1:8000
```
It exits with 0 when `/health` is ok and `/predict` answers the sample request.

**Live service:** https://etf-api.mpholdings.co (`/health`, `/predict`, `/docs`). Runs, data versions and models are in Weights & Biases: `https://wandb.ai/ie-mbds-group-2/etf-rebalancing`.

## Test
```bash
pytest --cov=src --cov-branch
flake8 --isolated --max-line-length=120 --extend-ignore=E203 src tests
```
GitHub Actions runs both on every pull request and requires at least 90% coverage. Keep code lines at 120 characters or fewer (the flake8 setting).

## Run in Docker
The API runs in one image with the exact package versions from `conda-lock.yml`. Install Docker Desktop first.
```bash
docker build -t etf-advisor .
docker run --rm -p 8000:8000 -e MODEL_SOURCE=local etf-advisor
```
Then open `http://localhost:8000/health` (or `/docs`). Stop it with Ctrl+C.

- **Contents:** only `config.yaml`, `conda-lock.yml`, `src/` and `models/model.joblib` when it exists (`.dockerignore` is an allow-list). `.env`, `data/`, other files in `models/` and `tests/` never enter the image. Locally that is whatever model your last run saved; a release carries the W&B `prod` version (next section). Pass settings as environment variables (`-e NAME=value`), as the host does.
- **Platform:** the image is built for `linux/amd64`, the platform the lock file and the host use. On an Apple Silicon Mac Docker emulates it, which is slower but gives the same result.
- **Size:** about 1.5 GB (the scientific stack, W&B, and the dev tools that share the lock file).
- **Changing packages:** edit `environment.yml`, then run `conda-lock -f environment.yml -p linux-64` and commit both files.

## Retrain
A monthly and manual workflow retrains on the self-hosted runner and logs the run to W&B. A model is registered only when the quality gate passes, and a person moves `prod`. See [docs/RETRAIN.md](docs/RETRAIN.md).

## Release a model
A release ships one image with the code and the model together, so a rollback rolls back both.

1. **Choose the model (a person, in W&B).** Open the model artifact `rebalance-model` in project `etf-rebalancing`, pick the version that passed the quality gate, and move the alias `prod` to it.
2. **Publish the release (a person, on GitHub).** Merge the release PR from `dev` into `main`, then publish a GitHub Release on a tag from `main` (`docs/DEPLOY.md`, "Release").
3. **Automation does the rest.** The deploy workflow runs `scripts/fetch_prod_model.py`, which resolves `prod` to a concrete version (e.g. `rebalance-model:v7`) and downloads it. It builds the image with that model and `MODEL_VERSION`, pushes it to GHCR, and the host switches to it. `/health` then reports `model_version: rebalance-model:v7`.

If no version carries `prod`, the release still goes out: the image has no model and serves today's rule (`model_version: rule`). A wrong W&B key or entity stops the release instead. The fetch is read-only: only a person moves `prod`.

Check by hand before a release: `WANDB_API_KEY=... WANDB_ENTITY=ie-mbds-group-2 python -m scripts.fetch_prod_model` prints the version it would ship.

**One-time setup** (repository Settings > Secrets and variables > Actions; never in the repo):

| Name | Kind | Read by | Purpose |
| --- | --- | --- | --- |
| `WANDB_API_KEY` | Secret | `deploy.yml` (publish) | Resolve and download the `prod` model at release time |
| `WANDB_ENTITY` | Variable (`ie-mbds-group-2`) | `deploy.yml` (publish) | The W&B team that owns the project |
| `DAGSHUB_TOKEN` | Secret | `ci.yml`, passed in by `deploy.yml` | `dvc pull` of the price snapshot (DagsHub refuses anonymous DVC reads) |
| `DAGSHUB_USER` | Variable (`smiggus`) | `ci.yml` | The DagsHub user for `dvc pull` |
| `SERVICE_URL` | Variable | `deploy.yml` (smoke test) | The public address of the service |
| `WANDB_API_KEY` | Environment secret (`retrain`) | `retrain.yml` | Logging the scheduled retrain on the self-hosted runner |

Branch rules: `dev` and `main` require a reviewed pull request and the `lint-and-test` check; `dev` merges through a merge queue. Releases are published from `main` only (`release-guard.yml`).

## Monitoring
The live service sends its answers to Weights & Biases so the team can see when the model stops helping.

- **What is logged:** for each `/predict` answer, `as_of`, `recommendation`, `probability`, `fallback`, `model_version`, the latency in ms and the `correlation_id`. The API keeps the last `api.monitoring_batch_size` answers (20) in memory and logs them as one table (`serve/predictions`) under a W&B run with job type `serve`. The last partial batch is sent when the service shuts down.
- **What is not logged:** the request itself. Positions, prices and `portfolio_id` never leave the service, and the log has one line per request (as_of, recommendation, fallback, latency, correlation ID) plus one access line (method, path, status, `latency_s`, correlation ID). No personal data is involved: the inputs are ETF prices and portfolio weights.
- **Tracing one request:** every response carries an `x-correlation-id` header. Send your own (1 to 64 letters, digits, dots, dashes or underscores) or the API makes one. The same ID is in the server log lines and in the `correlation_id` column of the W&B `serve/predictions` table, so one answer can be followed across all three. Try it: send 20 requests from `/docs`, copy the header from the last response, then find it in the newest `serve` run's table in W&B and in the container log on the host (`docker logs`, search the ID).
- **Lineage:** every W&B run (train, serve, monitor) has a `lineage` section in its config: `git_commit`, `raw_data_path` and `raw_data_md5`. The md5 is the same fingerprint DVC writes in `data/raw/prices.csv.dvc`, so W&B alone answers "which code and which data made this model": open the model artifact, then its run, then Overview > Config, and compare the md5 with the `.dvc` file at that commit on GitHub. Inside the serving image there is no git checkout, so `git_commit` is the release commit baked in (`APP_COMMIT`) and `raw_data_md5` is empty (the image carries no training data).
- **Never breaks serving:** with `WANDB_MODE=disabled` or `tracking.enabled: false` nothing is kept or sent. If W&B cannot be reached, at start-up or later, the error is logged and the request still gets its answer.
- **Weekly monitoring run:** `python -m scripts.monitor_report`, once a week after Friday's close. It writes `reports/monitoring.json` and, with tracking on, logs a W&B run of job type `monitor` with two charts, each with its retrain limit drawn in: the fallback rate per week (from the `serve/predictions` tables) and the input drift per week. W&B view: [etf-rebalancing project](https://wandb.ai/ie-mbds-group-2/etf-rebalancing), runs of job type `monitor`. With W&B off, pass `--answers <csv>` (columns `as_of`, `fallback`) to measure the fallback rate from a file.
- Monitoring view in Weights & Biases: https://wandb.ai/ie-mbds-group-2/etf-rebalancing/runs/f80resps (weekly drift PSI and fallback rate, with the retrain limits drawn in).
- **Drift measure and limit:** the population stability index (PSI) of the daily returns of SPY, EFA, IEF and GLD, comparing the last 180 trading days of the inference data with the train years (2007-09-07 to 2019-12-31), in 10 bins cut at the train years' deciles. The weekly number is the largest PSI over the four tickers; the alert fires above 0.2. Why PSI and 0.2: it is the standard drift measure in credit scoring, read as below 0.1 stable, 0.1 to 0.2 watch, above 0.2 a real shift. Why daily returns: every market feature is built from them, and they are close to independent from day to day. The 4- and 12-week returns and the 20-day volatility overlap, so their PSI stays far above 0.2 even when nothing has changed (on the synthetic prices, it fired in every week tested, with a median of 3.5 over 120 days). Why 180 days: noise alone gives a PSI near (10 - 1) / 180 = 0.05; on the synthetic prices (three seeds) it never fired with no change, and it caught daily moves 1.5 times larger after 90 to 110 trading days. Why not BIL: its daily return is the T-bill rate, near 0 in most train years and about 5% since 2022, so it would keep the alert on permanently. Settings: `monitoring` in `config.yaml`. On the official snapshot the alert fires for the week of 26 Dec 2025 (EFA daily returns, PSI 0.254).
- **Retrain triggers:** the full list is in one place, "What triggers a retrain" in the model card. This monitoring measures two of them: the fallback rate (above 50% for 4 weeks in a row) and the input drift (largest daily-return PSI above 0.2 in the latest week). The live drawdown reduction against today's rule (below 0 over a quarter) needs realised portfolio values, which the API does not log; it is checked in the monthly review.

## Future work
Six ideas, in the order we would take them. Each says what it is, why it is not done now and the first step.

**Any universe, or a whole book.** *What:* accept any tickers, or a whole book of holdings, not only the five ETFs. *Why not now:* the model's inputs are per ticker (`w_SPY`, `drift_SPY`, `ret_4w_SPY` and so on), so its input has a fixed length and fixed column names. A model trained on these five cannot take a sixth ETF or a different one, and `data.tickers`, the target weights and the label would all change with the list. The asset-agnostic design removes this: describe each holding by features that do not carry its name (its own weight, drift, 4-week and 12-week return and volatility), add a few portfolio-level features (largest drift, drawdown, weeks since the last rebalance), and train one shared model on many assets. *First step:* write the feature table for this design on the same five ETFs, train it, and check that it reproduces the current gate result before any new ticker is added.

**Continuous training.** *What:* retrain on new data on a schedule and replace the served model only when the new one passes the gate. *Why not now:* there is one frozen snapshot, Yahoo's data is for personal use only so a firm needs a licensed feed, and the one model that passed the gate (the Pilot A model, `rebalance-model:v0`) is a pilot for one mandate whose test audit and guards are still weak, so retraining it on a timer would only automate a model the team has not yet trusted beyond the pilot. *First step:* with a licensed feed in place, add a scheduled workflow that fetches and validates new prices, trains, runs the gate and registers the model in Weights & Biases. The `prod` alias must stay on the previous version when the gate fails.

**Rolling target weights.** *What:* when the target weights are calculated (minimum variance, maximum Sharpe, mean-variance, risk parity), refit them on a moving window at each review instead of once. *Why not now:* today they are fitted once on the train years only, which keeps the test years sealed. A rolling fit must use only data known at each review date or it leaks the future, and because the labels depend on the target, every change of target means a retrain. *First step:* refit on the trailing years inside the walk-forward check, and report how much the targets move from one review to the next.

**A stronger agent.** *What:* a richer reinforcement learning agent, for example more than three actions or a better reward. *Why not now:* there are only about 950 weekly decisions, the half step is never the best action (0% of the train weeks, gap 14), and even perfect foresight with these three actions reduces drawdown by only 0.0044 (gap 7), so a bigger model on the same actions has little to gain. *First step:* change the action set first, for example rebalancing back to the edge of the tolerance band instead of halfway, and rerun the feasibility check before training anything larger.

**The image smoke test on every pull request.** *What:* build the Docker image and run `scripts/smoke_test.py` against it on every pull request, not only at release. *Why not now:* the release workflow already runs this test on the runner before anything is pushed to GHCR, and again against the live host, so a broken image never ships; on every pull request it would add several minutes to each CI run. *First step:* add a CI job that reuses the release workflow's build and smoke-test steps, with no push.

**Named portfolios.** *What:* several model portfolios, such as conservative, balanced and growth, each with its own targets, thresholds and gate. *Why not now:* each one needs its own target weights, labels, model and gate result, and the `prod` alias holds one model. The API request already has an optional `portfolio_id`, but nothing uses it to choose a model yet. *First step:* make a second configuration (target weights and gate) for one more portfolio, run the pipeline for it, and give its model its own alias.

## Tools
The course defaults, and where this project differs.

| Area | Course default | This project |
| --- | --- | --- |
| Hosting | Render | Self-hosted. The release workflow pushes the image to GHCR (`ghcr.io/ie-mbds-group-2/etf-rebalancing-api`) and the host pulls `:release`, tests a canary, then switches. Runbook: `docs/DEPLOY.md` |
| Data versioning | DVC with DagsHub | DVC with DagsHub, as the course default. The price CSVs live on a public DagsHub repository (https://dagshub.com/smiggus/2.6-ML-Ops); Git keeps the `.dvc` pointers, `dvc.yaml` and `dvc.lock`. CI runs `dvc pull` and `dvc repro` and fails if `dvc.lock` changes |
| Experiment tracking and model registry | Weights & Biases | Weights & Biases, as the course default (project `etf-rebalancing`, alias `prod`) |
| CI | GitHub Actions | GitHub Actions, with a merge queue on `dev` |
| Release check | Smoke test the image, then deploy | The built image is smoke-tested on the runner before it is pushed, then the live service is smoke-tested after the host switches. A pre-release (a dry run) never moves `:release` |
| Failed gate | Raise before `save_model()` | `main.py` saves and registers nothing when the gate fails and the service keeps today's rule (decision D8), so the run ends normally with a clear "gate NOT met" log line instead of an error. `dvc repro` still stops then, because `models/model.joblib` is a declared output |
| Invalid requests | HTTP 422 | HTTP 422 for a body that breaks the contract (Pydantic, `extra="forbid"`) and for data the pipeline cannot use, with the pipeline's message |

## Releases and rollback
A release is a GitHub Release on a tag from `main`. A guard (`release-guard.yml`) refuses a full release whose commit is not on `main`; a pre-release (a dry run from `dev`) skips that check. A rollback is a manual run of the deploy workflow from an earlier tag: it moves `:release` to that tag's existing image, with no rebuild.

| Tag | Date | What changed | Rollback target and reason |
| --- | --- | --- | --- |
| v1.2.4 (to come) | to come | Correlation ID on every response (header, server log, W&B row); lineage (git commit, raw data md5) in every W&B run config; rollback log, live latency, business video link | v1.2.3, if the docs release misbehaves (same code and model) |
| v1.2.3 | 2026-12-02 | Pilot A (D22): the model de-risks to an approved defensive mix, the `prod` model is baked into the image and named in `/health`, data and pipeline versioned with DVC on DagsHub | v1.1.0-rc1 (today's rule; v1.0.x to v1.1.1 have no image), if the live checks fail or the pilot model misbehaves; run `deploy.yml` from the v1.1.0-rc1 tag (the image must exist in GHCR) |
| v1.2.2 | 2026-12-02 | v1.2.1's code, released after `prod` moved to `rebalance-model:v0` | Its deploy stopped at the pre-push smoke test: the pilot model answered 2.0 (defensive), which the check did not yet allow. Nothing was pushed; live stayed on v1.2.1. Fixed in v1.2.3 |
| v1.2.1 | 2026-12-02 | Pilot A code, DVC, release fixes, 422 contract, pre-push smoke test | Live, serving today's rule: no version had the `prod` alias at release time. Rollback target: v1.1.0-rc1 |
| v1.2.0 | 2026-12-02 | Pilot A and DVC (as v1.2.1) | Its deploy failed at `dvc pull` in the release's CI: the called workflow got no DagsHub token and anonymous reads are refused, so no v1.2.0 image was pushed and the live service stayed on the v1.1.0-rc1 image. Fixed in v1.2.1 |
| v1.1.1 | 2026-12-02 | Fix: a missing `prod` alias builds the rule-only image instead of failing the release; a misspelt model name still fails it | Its deploy failed after the build, at the step-summary line (an apostrophe inside `${MODEL_VERSION:-...}`, a bash quoting error), so no v1.1.1 image was pushed and the live service stayed on the v1.1.0-rc1 image. Fixed for v1.2.0 |
| v1.1.0 | 2026-12-01 | Stage 3: benchmarks, grid search, monitoring and drift alert, calculated targets, retrain workflow, release guard, self-hosted GHCR deploy; the finding that timing is the wrong lever, so the service serves today's rule. Its deploy failed at the model fetch, so no v1.1.0 image exists: superseded by v1.1.1 | Not a rollback target: no image. `:release` still points at the v1.1.0-rc1 image, which keeps serving |
| v1.1.0-rc1 (pre-release) | 2026-11-19 | Dry run from `dev` of the GHCR deploy, not a release | None: the first image. It is the only image that serves today's rule, so it is v1.2.0's rollback target: keep its tag |
| v1.0.2 | 2026-11-11 | Typed functions, config column names, fixes for contract probes | v1.0.1, if the typed or config-driven modules misbehave |
| v1.0.1 | 2026-11-11 | Hardened module contracts, removed tracked data placeholders | v1.0.0, if a hardened contract rejects valid input |
| v1.0.0 | 2026-11-11 | First release: the offline pipeline (load, validate, clean, features, model, evaluation, portfolio and costs), no API yet | None: the first release |

The v1.0.x tags came before the GHCR deploy, so no image exists for them: rolling back to one means publishing a new release from that tag's commit. Only tags whose `deploy.yml` run pushed an image can be rolled back to in one step: `v1.1.0-rc1`, then `v1.1.1` on (the `v1.1.0` deploy failed before pushing one).


### Rollback log
Every rollback is a manual run of the `deploy` workflow from an earlier tag: it points `:release` at that tag's existing image (code and model together, nothing rebuilt), the host switches, and the smoke test checks the live service.

| Date (UTC) | From | To | Why | Run | Result |
| --- | --- | --- | --- | --- | --- |
| 2026-12-02 16:54 | v1.2.3 (pilot model `rebalance-model:v0`) | v1.1.0-rc1 (today's rule) | Rollback drill: return to the last rule-only image, as we would if the pilot misbehaved | [46929797244](https://github.com/IE-MBDS-Group-2/2.6-ML-Ops/actions/runs/46929797244) | Green; `/health` showed `v1.1.0-rc1`, `model_version: rule` |
| 2026-12-02 17:14 | v1.1.0-rc1 | v1.2.3 | Roll forward: the drill is over, the pilot model returns | [46932533809](https://github.com/IE-MBDS-Group-2/2.6-ML-Ops/actions/runs/46932533809) | Green; `/health` back on `v1.2.3`, `rebalance-model:v0` |

The W&B alias `prod` stayed on `rebalance-model:v0` throughout, because the drill ended on the same model.

## Changelog
All notable changes, one entry per tag, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

### [Unreleased]
- Nothing yet.

### [1.2.4] - to come
Tracing and lineage; same model (`rebalance-model:v0`, alias `prod`) and same data. `dvc.lock` changes only in the `src` code hash.
#### Added
- API: an `x-correlation-id` header on every response (the caller's own, or a new one), logged with status and latency on the server and stored in each W&B monitoring row.
- W&B: a `lineage` section (`git_commit`, `raw_data_path`, `raw_data_md5`) in every run's config.
- `.dvc/config.local.example`, the DagsHub credential template.
- README: the rollback log (rollback to v1.1.0-rc1 and roll forward to v1.2.3), the live latency in the model card, and the business video link.

### [1.2.3] - 2026-12-02
The release that puts the pilot model live; same content as v1.2.1, with `prod` on `rebalance-model:v0`.
#### Fixed
- The smoke test accepts 2.0 (move to the defensive mix). v1.2.2's image carried the pilot model, which answered 2.0 on the sample request, and the check that runs before the push still allowed only 0.0, 0.5 and 1.0, so the image was not pushed and the live service stayed on v1.2.1.

### [1.2.2] - 2026-12-02
Same code as v1.2.1, released after a person moved `prod` to `rebalance-model:v0`. Its deploy stopped at the pre-push smoke test (fixed in v1.2.3).

### [1.2.1] - 2026-12-02
The release that puts Pilot A live; same content as v1.2.0.
#### Fixed
- The release passes the DagsHub token to the CI it calls. A called workflow gets no secrets by default, and DagsHub refuses anonymous DVC reads (401), so the v1.2.0 release run failed at `dvc pull`.

### [1.2.0] - 2026-12-02
Pilot A, and the data under version control.
#### Added
- The pilot (decision D22): each week the model chooses between the approved mix and a committee-approved defensive mix. Validation 2020 to 2021: `max_drawdown_reduction` 0.48, so the gate is met and the model is saved and registered. The one-time test audit on 2022 to 2025 scores 0.18 (below 0.20) and the guards fail, so the release decision is "do not release" for general use. That decision is advisory: this is a pilot on one mandate, with a portfolio manager approving every switch.
- The model that carries the W&B alias `prod` is fetched at release time and baked into the image; `/health` reports its version (`MODEL_VERSION`).
- DVC with DagsHub: the price snapshot is versioned (`.dvc` pointers in Git, files on DagsHub), `dvc.yaml` describes the pipeline and `dvc.lock` records the exact code, config and data of the last run. CI runs `dvc pull` and `dvc repro` and fails if `dvc.lock` is stale. The retrain workflow pulls the snapshot with `dvc pull`.
#### Changed
- `target_fit` is now `target_explanation` in the allocation module.
#### Fixed
- The release step summary no longer breaks the deploy: v1.1.1's build finished, then the summary line failed on an apostrophe inside `${MODEL_VERSION:-...}`. A new test runs `bash -n` on every shell step of every workflow, so a quoting error now fails CI instead of a release.

### [1.1.1] - 2026-12-02
#### Fixed
- A missing `prod` alias now builds the rule-only image and the service serves today's rule, instead of failing the release. wandb reports that case as a `CommError`, and v1.1.0 only handled a `ValueError`.
- A misspelt entity or model name still fails the release: on that message the fetch asks W&B whether the model collection exists, and only an existing collection means "no prod model".

### [1.1.0] - 2026-12-01
Stage 3, and the finding: timing is the wrong lever. The gate rejected the Stage 2 timing model (-0.047), so the service serves today's rule. The v1.1.0 deploy failed at the model fetch (the bug fixed in v1.1.1), so no v1.1.0 image was published and the live service stayed on the v1.1.0-rc1 image.
#### Added
- Benchmarks, grid search and walk-forward selection, review frequency from config, monitoring with a drift alert, calculated allocation targets.
- The retrain workflow, CI house rules, the smoke test, and the GHCR deploy with rollback by manual run from an earlier tag.
- The release guard: a full release must be on `main`.
#### Changed
- The API refuses unknown fields in a request.

### [1.1.0-rc1] - 2026-11-19
A dry run from `dev`, not a release.
#### Added
- The deploy workflow: build once, push to GHCR, host pulls `:release`, smoke test of the live service.

### [1.0.2] - 2026-11-11
#### Changed
- Every function typed; calendar constants named; column names read from config.
#### Fixed
- Validate, clean and train pass the grader's contract probes on non-price data.

### [1.0.1] - 2026-11-11
#### Changed
- Module contracts hardened.
#### Removed
- Tracked data placeholders.

### [1.0.0] - 2026-11-11
#### Added
- The first release: the offline pipeline (data checks, features, the classifier and quality gate, portfolio and costs). No API or Docker image yet.

## Business video
Watch the 10-minute business video (every team member presents one part): https://drive.google.com/file/d/1SJNNv6DOcIDn039grVv3dj8DjzQ_sauY/view?usp=sharing

## Repo structure
```text
.
├── README.md             # business case (section 1) and how to run
├── TEAM_BRIEF.md         # agreed settings, decisions, owners
├── config.yaml           # every non-secret setting
├── environment.yml       # conda environment
├── dvc.yaml, dvc.lock    # the pipeline as one DVC stage; the exact code, config and data of the last run
├── data/raw/prices.csv.dvc, data/inference/prices_latest.csv.dvc   # DVC pointers; the CSVs live on DagsHub
├── docs/                 # MODULE_SPECS.md: the module contract; DEPLOY.md, RETRAIN.md: runbooks
├── scripts/              # fetch_prices.py: makes the snapshot; fit_targets.py: refits targets; fetch_prod_model.py:
│                         # the prod model at release; smoke_test.py: live checks; sample_request.json: a /predict body;
│                         # monitor_report.py: weekly drift and fallback run
├── src/                  # one module per job, main.py runs them all; api.py serves /health and /predict
├── tests/                # automated tests (unit and integration, plus the workflows' shell steps)
├── Dockerfile, .dockerignore   # the serving image, built from conda-lock.yml
└── .github/workflows/    # ci.yml: lint, pipeline (dvc repro), tests, docker build; deploy.yml: release and rollback;
                          # release-guard.yml: a release must be on main; retrain.yml: scheduled retraining
```

## Team and module owners
| Owner | Modules |
| --- | --- |
| Ricardo Arciniegas (@rarciniegascueva) | `utils`, `load_data`, `scripts/fetch_prices.py`, README section 1 |
| Tate Bothner (@tatebothner) | `clean_data`, `validate` |
| Farah (@faalnuseiratie) | `features` |
| Riccardo Bellini (@riccbell) | `portfolio`, `train` |
| Raja Akel (@raja-akel) | `evaluate`, `infer` |
| Miguel Palanca (@Smiggus) | `main`, `costs`, CI, release |
