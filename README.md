# ufc-pred

## Setup

Requires Python 3.12+ (needed by scikit-learn 1.10).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data pipeline

The scraper pulls completed UFC events from [UFCStats](http://ufcstats.com) and writes four tables to `data/raw/`:

```bash
python -m src.scraper backfill --limit 5              # 5 most recent events
python -m src.scraper backfill --since 2001-01-01     # everything from 2001 onwards
python -m src.scraper backfill                        # full history (~12k requests, a few hours)
python -m src.scraper validate                        # re-run data quality checks only
```

`backfill` runs events → fight details → fighters → validation. One bad page never stops the run, but it ends with a summary of the events, fights and fighters it skipped, and exits non-zero if anything was skipped or validation finds errors. Validation always runs. It also fails if the events listing has no events at all, since that means the page didn't load. A `--since` date or the 2-day cutoff filtering out every event is a valid empty run and exits 0. `validate` on its own exits non-zero only on validation errors.

It's resumable. Every page is cached in `data/cache/html/`, results are upserted after each batch of events, and all writes are keyed on primary keys. An interrupted run can simply be restarted, and running twice produces identical output. The completed-events listing is the only page that's always refetched.

- An event only counts as completed once its date is at least 2 days before today's UTC date, so a card still running in US time is never scraped early.
- Incomplete pages are never cached: an event page with a bout that has no result yet, a fight page with no fighter details, or a fighter page with no name. A bad copy already in the cache is refetched.
- An event page with no name, date or bouts (a blank or error page) is skipped, so it never overwrites a good row. A partial event page still saves the event and its finished bouts. Bouts with no result yet count as skipped fights.
- A fight is only saved once it has been merged with its fight-details page, because the event page always lists the winner first. If that page fails to load, is empty, or lists different fighters, the fight and its stats are skipped and picked up on a later run.

| Flag | Default | Description |
| --- | --- | --- |
| `--since` | all | Only events on or after this date (`YYYY-MM-DD`) |
| `--limit` | all | Only the N most recent matching events (at least 1) |
| `--batch-size` | `10` | Events per upsert batch (at least 1) |
| `--delay` | `1.0` | Seconds between requests (minimum 1.0) |
| `--refresh` | off | Ignore the cache and refetch every page |
| `--cache-dir` | `data/cache/html` | Directory for cached HTML |
| `--out-dir` | `data/raw` | Directory for table CSVs (goes before the subcommand) |

The code in `src/scraper/` is split into three layers: `fetch.py` (rate-limited HTTP with retries and the cache), `parse*.py` (pure HTML → dataclass functions), and `load.py` (idempotent CSV upserts behind a `Loader` interface, so a database loader can be swapped in without touching the parsers).

## Data model

All joins use the stable hex IDs from UFCStats URLs. Names are for display only.

**events** (PK `event_id`): `event_name`, `event_date`, `location`, `scraped_at`

**fights** (PK `fight_id`, FK `event_id`)

| Column | Notes |
| --- | --- |
| `bout_order` | Position on the card, 1 = main event |
| `fighter_1_id`, `fighter_2_id` | Order as listed on the fight page (see below) |
| `result` | `fighter_1`, `fighter_2`, `draw` or `no_contest` |
| `method` | `KO/TKO`, `SUB`, `U-DEC`, `S-DEC`, `M-DEC`, `DQ`, `Overturned`, `CNC` or `Other` |
| `method_detail` | Raw finish detail, e.g. `Punches to Head On Ground`. Null for decisions |
| `round`, `time_seconds` | Round the fight ended in and time into that round |
| `total_fight_seconds` | Elapsed time, using the actual round lengths from `time_format` |
| `time_format`, `scheduled_rounds` | Raw format, e.g. `1 Rnd + 2OT (15-3-3)`. Overtime periods count as rounds |
| `weight_class`, `gender` | e.g. `Bantamweight` + `female`. Early events are `Open Weight` |
| `title_fight`, `catchweight` | Booleans |
| `referee`, `scraped_at` | |

**fight_stats** (PK `fight_id`, `fighter_id`, `round`): `round` 0 is fight totals, 1..n are per round. Columns are knockdowns, significant/total strikes, takedowns, submission attempts, reversals, control time in seconds, and significant strikes by target (head/body/leg) and position (distance/clinch/ground). Every "X of Y" stat is split into `_landed` and `_attempted`. Stats UFCStats doesn't have are null, and some early fights have no rows at all.

**fighters** (PK `fighter_id`): `name`, `nickname`, `height_cm`, `reach_cm`, `stance`, `dob`, `scraped_at`

### Validation

`validate` checks that every event has a name and date, every fight has two distinct fighters, primary keys are unique, foreign keys resolve, landed ≤ attempted with no negative stats, the round is within `scheduled_rounds`, time is within the round length, and the result is consistent with the method. Per-round stats not summing to the round-0 totals is logged as a warning rather than an error.

### Leakage rules

- **Fighter profiles only contribute static attributes.** UFCStats profile pages also show career records and averages (wins/losses, strikes per minute, takedown accuracy), but those are snapshots as of the scrape date. They include fights that happened after any given historical bout, so they are deliberately never scraped. Pre-fight form has to be rebuilt from `fights` and `fight_stats` using only bouts before the fight date.
- **Fighter order is not random.** UFCStats lists the winner first on event pages, and also on fight pages for older bouts (every 1993–2002 fight checked). `fighter_1` therefore wins almost every early fight. Models must not learn from position, so randomise or mirror the fighter order when building features.
- Train/test splits must be temporal, by `event_date`.

## Feature table

```bash
python -m src.ml.features                     # writes data/processed/features.csv
python -m src.ml.features --start 2010-01-01  # only output fights from 2010 onwards
```

One row per fight, sorted by `event_date` then `fight_id`. Each fighter's features use only their fights on dates strictly before this fight's date. Same-day fights never count towards each other, because early events were one-night tournaments. The fight's own result, method, finish time and stats are never used. `bout_order` and `scraped_at` are also left out.

**Which fights.** Histories and Elo are built from every fight. Rows are only output for fights from `--start` (default `2001-01-01`) that have a winner and weren't DQs. Draws, no contests, DQs and fights with no result still count in fighters' histories.

**Sides and target.** Fighters are assigned to sides A and B by `sha256(fight_id:fighter_id)`, so the assignment doesn't depend on the result or on UFCStats' fighter order. Swapping the corners gives an identical row. The target is `a_win` (1 or 0). Across the table, side A wins about 49% of the time.

**Columns.** The fight columns are `fight_id`, `event_id`, `event_date`, `a_fighter_id`, `b_fighter_id`, `weight_class`, `gender`, `title_fight`, `catchweight` and `scheduled_rounds`. Every fighter feature appears as `a_<name>` and `b_<name>`. Each numeric feature also gets a `diff_<name>` column, which is A minus B. History features have a `ufc_` prefix, since fights from other organisations will be added as separate features later.

| Feature | Notes |
| --- | --- |
| `ufc_debut` | No prior UFC fights |
| `ufc_fights`, `ufc_wins`, `ufc_losses`, `ufc_draws`, `ufc_no_contests` | Prior fight counts. DQs count as wins and losses. Fights with no result only count towards `ufc_fights` |
| `ufc_win_rate` | Wins / (wins + losses) |
| `ufc_win_streak` | Consecutive wins going back from the latest fight. A loss or draw ends it, and no contests are skipped |
| `ufc_finish_rate` | Share of wins by KO/TKO or submission |
| `ufc_days_since_last_fight` | |
| `ufc_sig_str_landed_pm`, `ufc_sig_str_absorbed_pm` | Significant strikes landed / absorbed per minute |
| `ufc_sig_str_acc`, `ufc_sig_str_def` | Share of own significant strikes landed / share of opponents' significant strikes avoided |
| `ufc_td_landed_p15`, `ufc_td_acc`, `ufc_td_def` | Takedowns landed per 15 minutes, takedown accuracy and defence |
| `ufc_sub_att_p15`, `ufc_kd_p15` | Submission attempts and knockdowns per 15 minutes |
| `ufc_ctrl_share` | Own control time / fight time |
| `..._l3` | The same rates over only the last 3 fights |
| `ufc_elo` | Elo before the fight: start 1500, K=32, a draw scores 0.5, no contests are skipped. All fights on a date are rated from the ratings before that date, then updated together |
| `age` | Years on the fight date |
| `height_cm`, `reach_cm`, `stance` | From the fighter profile |
| `ufc_opp_elo_avg`, `ufc_opp_elo_avg_l3` | Average Elo of past opponents going into each of those fights, over all prior fights / the last 3 |
| `ufc_best_win_elo` | Highest pre-fight Elo among opponents beaten (draws and no contests don't count) |
| `ufc_elo_change_l3` | Current Elo minus Elo before the third most recent fight (or the first, if fewer than 3) |
| `ufc_adj_sig_str_pm` | Average over past fights of significant strikes landed per minute minus what that opponent had absorbed per minute in their own fights on earlier dates. Fights where the opponent had no earlier stats are skipped |

Opponent values are always as they stood before the past fight, never the opponent's later rating or stats. The opponent features are null with no usable history.

**Missing data.** Rates are the sum of the stats divided by the sum of the minutes (or attempts), using the round-0 totals. A fight with a null value is left out of both the top and bottom of that rate only. Debutants and fighters with no usable stats get null rates, not 0. Nothing is imputed. About 15% of each side's rates are null, almost all of them debuts. Takedown accuracy and defence are null more often, because they're undefined when no takedowns were attempted.

**Known limitation.** Overturned results are stored as their final result, usually a no contest. A fighter's history can therefore reflect a ruling that was made after a later fight had already taken place. UFCStats doesn't give the date of the ruling, so this can't be corrected. It affects only a small number of fights.

**Data checks.** Each run logs any fights from 2015 onwards that have no `fight_stats` rows (none currently). It also logs catchweight fights marked male where either fighter has a fight marked female. These are corrected to female in the feature table only (currently 10, all women's bouts).

## Baseline models

```bash
python -m src.ml.baseline   # fit on train, report on validation
```

Splits are by `event_date`: train up to 2021-12-31, validation 2022–2023, and test from 2024-01-01. Development scripts never score the test set or print its size. The only way to score it is `src.ml.final_test` (see [Final test](#final-test)).

| Model | Description |
| --- | --- |
| `constant` | Always 0.5 |
| `elo_formula` | `1 / (1 + 10 ** (-diff_ufc_elo / 400))` |
| `elo_lr` | Logistic regression on `diff_ufc_elo` |
| `full_lr` | Logistic regression on a fixed list of 33 `diff_` columns (`FULL_DIFFS`: record, rates, Elo, age, height, reach) plus `diff_ufc_debut` (`a_ufc_debut` minus `b_ufc_debut`). New features don't enter it automatically |

Both logistic regressions:
- fill null differences with 0 ("no known advantage")
- scale by the training standard deviation without centring
- have no intercept, so swapping sides A and B gives exactly 1 − p
- choose `C` from 0.001–10 using 5 expanding-window folds within the training set, cut on whole dates so no date is split across folds

The report gives log loss, Brier score and accuracy (a prediction of exactly 0.5 counts as half correct), overall and by experience group. It also gives a bootstrap interval over whole events for the log loss of `full_lr` minus `elo_lr`, a 10-bin calibration table, and `full_lr`'s coefficients. Many features are correlated, so individual coefficients aren't reliable.

Validation results (1,008 fights):

| Model | Log loss | Brier | Accuracy |
| --- | --- | --- | --- |
| `constant` | 0.6931 | 0.2500 | 50.0% |
| `elo_formula` | 0.6846 | 0.2458 | 56.3% |
| `elo_lr` | 0.6840 | 0.2454 | 56.3% |
| `full_lr` | 0.6570 | 0.2327 | 60.2% |

`full_lr` improves log loss over `elo_lr` by 0.027, with a 95% interval of 0.015 to 0.039.

**Missing profile values leak the result.** When exactly one fighter has no reach, stance or date of birth, that fighter wins only about 7% of the time (12% for date of birth), and the rate is just as low among debutants. Profile fields seem to go unfilled for fighters who didn't last in the UFC. The baseline prints this check on train + validation every run. Missingness of these fields is never used as a feature. For the logistic regressions, filling a null difference with 0 is safe: a linear model with no intercept can't tell which side was missing. It isn't safe for tree models. A tree can combine a reach difference of exactly 0 with the debut difference to guess which fighter was missing, which is why boosting leaves out `diff_reach_cm`.

## Gradient boosting

```bash
python -m src.ml.boosting   # about a minute
```

`HistGradientBoostingClassifier`, using the same splits, folds, metrics and report as the baselines. It never scores the 2024+ test set.

- **Inputs:** the `full_lr` columns except `diff_reach_cm`, plus `diff_ufc_debut`, `min_ufc_fights` (the smaller of the two fighters' prior fight counts), `scheduled_rounds`, `title_fight`, `gender` and `weight_class`. Reach, stance and raw `a_`/`b_` columns are never used, because missing profile values predict losing and trees could pick that up. Null `diff_age` and `diff_height_cm` are filled with 0, while null history differences stay null.
- **Symmetry:** each training fight appears twice, as is and mirrored (differences negated, label flipped), and both copies always fall in the same fold. Predictions average `p(x)` and `1 − p(mirrored x)`, so swapping sides gives exactly 1 − p.
- **Tuning:** a small grid over learning rate, max leaf nodes, min samples per leaf, L2 and `max_iter`, scored on the time-ordered training folds. Built-in early stopping is off because it uses a random split. Seeds are fixed.

Validation results (1,008 fights):

| Model | Log loss | Brier | Accuracy |
| --- | --- | --- | --- |
| `elo_lr` | 0.6840 | 0.2454 | 56.3% |
| `full_lr` | 0.6570 | 0.2327 | 60.2% |
| `full_lr_no_reach` | 0.6553 | 0.2319 | 60.8% |
| `boosting` | 0.6607 | 0.2341 | 60.2% |
| 50/50 `full_lr` + `boosting` | 0.6570 | 0.2325 | 60.9% |

`full_lr_no_reach` has the best validation log loss and Brier score here, and it doesn't use reach, which is the profile field most often missing. It's the base for [model v1](#model-v1).

Boosting doesn't beat `full_lr`: its log loss is 0.004 worse, with a 95% event-bootstrap interval of −0.003 to +0.010. The 50/50 average ties `full_lr`. With about 6,000 training fights the signal is mostly linear, and the age and Elo differences dominate permutation importance.

## Opponent-quality comparison

```bash
python -m src.ml.compare
```

Tests whether the opponent features improve `full_lr_no_reach`, using the same splits, folds and report as the baselines. It never scores the 2024+ test set. `current` is `full_lr_no_reach`; the others add the four Elo-based opponent differences, then those plus `diff_ufc_adj_sig_str_pm`.

| Model | CV log loss (train) | Log loss | Brier | Accuracy | Log loss vs `current` (95% event bootstrap) |
| --- | --- | --- | --- | --- | --- |
| `current` | 0.6687 | 0.6553 | 0.2319 | 60.8% | |
| `current+opp_elo` | 0.6665 | 0.6526 | 0.2308 | 60.7% | −0.0026 [−0.0071, +0.0019] |
| `current+opp_all` | 0.6666 | 0.6528 | 0.2309 | 60.3% | −0.0024 [−0.0069, +0.0022] |

The Elo-based features help a little and consistently (both in training CV and on validation), almost all of it in fights where both fighters have 3+ UFC fights. **The 95% interval spans zero, so the gain isn't statistically clear.** The adjusted strike rate adds nothing on top. Because the direction agrees in CV and validation and the features are cheap and leakage-tested, v1 keeps the four Elo-based ones and drops the adjusted strike rate.

## Model v1

`src/ml/model.py` is the single definition of the frozen v1 model, `current+opp_elo` from the comparison above:

- logistic regression with nulls filled with 0, scaling by the training standard deviation without centring, and no intercept
- `C` fixed at 0.01, the value training CV chose for all three comparison models, and not re-tuned
- an explicit list of 37 inputs: the 33 `full_lr_no_reach` inputs (`FULL_DIFFS` without reach, plus `diff_ufc_debut`) and `diff_ufc_opp_elo_avg`, `diff_ufc_opp_elo_avg_l3`, `diff_ufc_best_win_elo`, `diff_ufc_elo_change_l3`
- no reach and no `diff_ufc_adj_sig_str_pm`

Validation (fit on 2001–2021): log loss 0.6526, Brier 0.2308, accuracy 60.7%.

## Final test

```bash
python -m src.ml.final_test --confirm   # once, when the model is final
```

Fits `constant` (0.5), `elo_lr` and v1 on every fight up to 2023-12-31 (train and validation together), then scores fights from 2024-01-01 onwards once. `elo_lr` picks its `C` by time-ordered folds within the fit data. The report gives log loss, Brier score and accuracy overall, by experience group and by year, v1's calibration table, and a 95% event bootstrap interval for v1 minus `elo_lr`.

Without `--confirm` it refuses to run and prints nothing about the test set. The report is saved to `reports/final_test_v1.txt`, and the script refuses to run if that file already exists, so the test can't be quietly rerun after changes.

It was run once on 2026-12-27, giving [`reports/final_test_v1.txt`](reports/final_test_v1.txt). Results on 1,561 test fights (2024-01-13 to 2026-12-12):

| Model | Log loss | Brier | Accuracy |
| --- | --- | --- | --- |
| `constant` | 0.6931 | 0.2500 | 50.0% |
| `elo_lr` | 0.6839 | 0.2454 | 55.5% |
| v1 | 0.6386 | 0.2239 | 63.2% |

v1 minus `elo_lr` log loss is −0.0453, with a 95% event bootstrap interval of −0.0561 to −0.0344, entirely below zero. v1 holds up out of sample. It beats `elo_lr` on log loss and Brier score in every experience group and every year. On accuracy it doesn't beat `elo_lr` for fights with a debutant (56.4% against 59.0% over 289 fights), a gap within noise at that size. Test log loss is a bit better than validation (0.6526), partly because the final fit uses two more years of fights, but it isn't low enough to suggest a leak. Single years and the sparse calibration bins are too noisy to read much into.

v1 is now fixed. It won't be changed and re-scored on this test set; only fights after 2026-12-12 can give another clean test.

## Odds comparison

```bash
python -m src.odds.load          # clean the local CSV into data/odds/cleaned.csv
python -m src.ml.compare_odds    # writes reports/odds_v1.txt
```

This measures frozen v1 against bookmaker prices. It does not retune v1. `models/v1.json` is not used: that file was fitted through 2026-12-12, so it has already seen the test fights. The comparison refits v1 in memory on fights up to 2023-12-31 with `final_split` and `model.fit`, and stops unless overall test log loss is 0.6386, matching `reports/final_test_v1.txt`.

The odds come from the local copy of [nlbair/ufc-data](https://github.com/nlbair/ufc-data) `ufc_all_fights_wide.csv` (DOI [10.5281/zenodo.23458636](https://doi.org/10.5281/zenodo.23458636)), downloaded 2026-12-28. SHA-256: `d63add2ae5c5bafafab56c5cddde9620ec7501cca48ca912d35565f73e31dd61`. The file is gitignored under `data/odds/` and is not downloaded again. Only fight ID, date, fighter IDs and names, and the American moneyline columns are read. Result columns are never loaded.

Limits of that source:
- Coverage is 2013-02-16 to 2026-10-10, so later 2026 test fights have no odds.
- Prices are BestFightOdds opening lines and a closing range across books. The bookmakers and the exact capture time are unknown, so the comparison calls them **approximate closing odds**.
- The opening line is the first BestFightOdds listing and may not have been available to bet.
- Event dates can differ by a day between sources.
- 38 fights in the file have no odds.

Matching is by UFCStats fight ID, then the event date must agree within 1 day and both fighter names must agree after normalising case, accents, punctuation and name order. Odds are attached by fighter, never by listed position. A fight ID match whose date or names disagree is listed and left out. Fuzzy name matches are never accepted automatically; likely aliases sit in `src/odds/aliases.csv` with `confirmed=false` until you confirm them. Missing, duplicate and impossible odds are rejected. Fight results are never used to match or correct a row.

Each American price is converted to an implied probability. For the close, the two ends of the range are converted and averaged. The bookmaker margin is removed by dividing each implied probability by their sum. The report uses only fights with valid matched odds. It gives log loss, Brier score and accuracy for 0.5, `elo_lr`, v1, the approximate closing odds and the opening odds, overall, by year and by experience group; a 95% event bootstrap interval for v1 minus market log loss; calibration tables; v1's log loss on matched against unmatched fights; two no-intercept logistic regressions fitted on 2024 (market log-odds only, and market plus v1) scored on 2025–2026; fights whose margin-free probability moved more than 15 points from open to close; closing-range width; and the 20 largest v1–market disagreements. There is no betting simulation.

## Predicting upcoming events

```bash
python -m src.ml.freeze              # once: fit v1 and elo_lr on every fight up to 2026-12-12
python -m src.ml.predict             # before each card: predict and log events in the next 7 days
python -m src.ml.predict --days 14   # look further ahead
python -m src.ml.score_predictions   # after events: score the logged predictions
```

**Freeze.** Fits v1 (same inputs, C and fitting method) and `elo_lr` (C=0.01) once on every fight up to 2026-12-12. Saves the input names, scales, coefficients, fit cutoff and a SHA-256 hash of the content to `models/v1.json`. It refuses to overwrite that file, and refuses to run if the feature table doesn't reach the cutoff. Predictions load this file, check its hash and inputs, and never refit.

**Predict.**
1. Reads UFCStats' completed-events listing. If it lists an event dated before today (UTC) that isn't in `events.csv`, it stops: histories would be out of date. Backfill and rebuild the features first. Backfill only picks events up two days after they happen.
2. Scrapes the upcoming-events listing and each event page through the normal client, never cached. Raises an error if the listing has no events at all. Only events dated after today's UTC date and at most 7 days ahead (`--days`, at least 1) are kept.
3. Fetches a fresh profile, with the HTML cache off, for every fighter on those cards who is missing from `fighters.csv` or stored without a date of birth or height. Fresh profiles are used in memory only. If one can't be fetched or parsed, that bout isn't printed or logged, so a later run can pick it up. A profile that loads without a date of birth or height is still used, with a warning naming the fighter and the missing fields.
4. Adds each card to the tables in memory with no result, and builds its rows with the normal feature code. One card at a time, so an unfought bout never counts as history for a later card. Nothing is written to `data/raw` or the HTML cache.
5. Prints each bout with both fighters, v1's and Elo's win probabilities, and debutant flags.
6. Appends to `predictions/v1.csv`: UTC time, model hash, event and fight IDs, event date, fighter IDs and names, v1 and Elo probabilities for fighter 1 (listed first on UFCStats), and a debut flag per fighter. Existing rows are never changed. A fight already logged with the same two fighters is skipped, so rerunning before an event logs only new, changed or previously skipped bouts.

It exits non-zero if any event or bout was skipped, after logging the good predictions. No events in the window is a normal run and exits 0.

**Score.** Matches predictions to completed fights by fight ID and both fighter IDs. Draws, no contests, DQs and cancelled fights are left out and counted. Cancelled includes bouts whose fighters changed after the prediction. Predictions for events not yet in `events.csv` are counted as pending. For the rest, it reports log loss, Brier score and accuracy for v1, Elo and a constant 0.5, and how often each model's favourite won against the average probability it gave them.

## Tests

```bash
pytest
```

Scraper tests run against saved pages in `tests/fixtures/` and never hit the network. Feature tests use small hand-built tables with hand-calculated values. They check that a fight's own result and stats, later fights, same-day fights and corner order never change a row. Model tests use synthetic data only, and never touch the real test set. Odds tests use hand-made prices and names only. They check conversion, margin removal, name matching, swapped fighter order, rejected bad rows, and that no 2024+ fights are used to fit v1. Prediction tests use a saved upcoming event page and hand-built tables. They check that a past fight with its result hidden gets the same features as in the feature table, that swapping corners swaps the probabilities, that the log is append-only, the date rule, the out-of-date check and scoring.
