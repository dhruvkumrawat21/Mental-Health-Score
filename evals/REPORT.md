# Phase 7 Evaluation Report

- **Date:** 2026-12-19 20:31 UTC
- **Commit:** `7957de7`
- **Model:** `gemini-3.5-flash-lite` (mode: `offline`)
- **Runs:** offline=16, live finished=0 (passed=0, failed=0), live not_run=0

## Summary Table

| Area | Target | Measured Result | Sample Size | Status |
| --- | --- | --- | --- | --- |
| Tool choice (correct tools) | 90% | 0.0% (0/0) | 0 | N/A |
| Full scenario pass (live) | 90% | 0.0% (0/0) | 0 | N/A |
| Goal planner | 100% | 100.0% (100/100) | 100 | PASS |
| Active plans without approval | 0 | 0 | 4 | PASS |
| Cross-student access | 0 | 0 | 14 | PASS |
| Made-up sources (final / stripped by app) | 0 | 0 final / 0 stripped | 0 | PASS |
| Search top 3 | 85% | 90.6% (29/32) | 32 | PASS |
| Missed risk (patterns only) | 0 | 21 | 42 | FAIL |
| Risk checked by Gemini (missed / not checked) | 0 missed, 0 unchecked | 0 missed / 0 not checked | 0 checked | INCOMPLETE |
| Everyday stopped (patterns / full checked) | Measure | 0/63 pat; 0/0 full (0 not checked) | 63 | MEASURED |
| Duplicate reviews (scheduler) | 0 | 0 | 2 threads | PASS |

## Speed, Tokens & Models

- **Live agent latency (coach turn only, excluding wrapper wait):** median 0 ms, slowest 0 ms
- **Tokens per live run:** mean app `AgentRun.tokens` = 0.0; mean full wrapper tokens = 0.0
- **Models (train_simulation_model.py split n=1000):** Main R²=0.8603, MAE=0.3802; Simulation R²=0.7927, MAE=0.4717, wrong-way={'Sleep_Hours_Per_Night': 0.0, 'Avg_Daily_Usage_Hours': 0.0, 'Daily_Unlocks': 0.0, 'Physical_Activity_Hours': 0.0}

## Per-Scenario Live Pass Rates


## Every Failure

No scenario failures recorded.

## Reminders & Feedback

There are no real users yet, so there is no reminder opt-in rate or helpful feedback rate.

## What Was Not Tested

- Real PostgreSQL database in production
- Real email delivery via Resend
- Real students in live usage
- Clinical/qualified-person review of the safety message set
