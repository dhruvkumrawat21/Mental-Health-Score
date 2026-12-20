# Guideline search: before and after

- Date: 2026-12-20 08:43 UTC
- Embedding model: `gemini-embedding-2`, 768 dimensions
- Chosen search: **hybrid**, similarity limit 0.625
- A question passes when a good guideline is in the top 3. An off-topic question passes when nothing is returned.
- The questions were written by the developer, not by real students. The hard ones were written before any embedding result was seen.
- "New topics" were not in the first 20 guidelines, so the old search could not answer them.

## Held-out questions (not used to choose the limit)

| Search | Easy questions | Hard, English | Hard, Hinglish | New topics | Off-topic refused |
| --- | --- | --- | --- | --- | --- |
| Before: 20 guidelines, words only | 15/16 (94%) | 3/8 (38%) | 3/7 (43%) | 0/5 (0%) | 6/6 (100%) |
| 42 guidelines, words only | 13/16 (81%) | 4/8 (50%) | 4/7 (57%) | 3/5 (60%) | 6/6 (100%) |
| 42 guidelines, meaning only | 16/16 (100%) | 8/8 (100%) | 7/7 (100%) | 5/5 (100%) | 6/6 (100%) |
| 42 guidelines, hybrid | 16/16 (100%) | 8/8 (100%) | 7/7 (100%) | 4/5 (80%) | 6/6 (100%) |

## All questions

| Search | Easy questions | Hard, English | Hard, Hinglish | New topics | Off-topic refused |
| --- | --- | --- | --- | --- | --- |
| Before: 20 guidelines, words only | 29/32 (91%) | 6/15 (40%) | 5/15 (33%) | 0/10 (0%) | 11/12 (92%) |
| 42 guidelines, words only | 27/32 (84%) | 7/15 (47%) | 6/15 (40%) | 5/10 (50%) | 11/12 (92%) |
| 42 guidelines, meaning only | 32/32 (100%) | 15/15 (100%) | 15/15 (100%) | 10/10 (100%) | 12/12 (100%) |
| 42 guidelines, hybrid | 32/32 (100%) | 15/15 (100%) | 15/15 (100%) | 9/10 (90%) | 12/12 (100%) |

## Questions that still fail with the chosen search (42 guidelines, hybrid)

- N01 "Is it okay to sleep for an hour in the afternoon?": got ['SLEEP_10', 'SLEEP_01', 'PHYS_03'], wanted ['SLEEP_08']
