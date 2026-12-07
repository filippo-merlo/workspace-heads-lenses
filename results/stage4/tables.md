# Stage 4 tables

Reading: main split test pairs, pass@1 of the best of 896 heads (%), mean over the five sets. Editing: alpha = 1.0, 64 heads in blocks 8–23; successes out of counted trials. Verbal report: the 9 categories whose clean answer is a member; left out bird ("what"), city ("what"), profession ("what"), river ("Is"), tree ("what").

| Lens | Reading pass@1 | Chance | Verbal report | Intermediate replacement | Edit norm (VR / IR) |
|---|---|---|---|---|---|
| Logit | 42.1 | 6.9 | 0/81 | 11/56 | 2.93 / 3.96 |
| J-pre | 48.1 | 7.2 | 2/81 | 21/56 | 3.10 / 4.17 |
| J-post | 50.5 | 6.4 | 1/81 | 20/56 | 2.98 / 4.14 |
| R-pre | 52.6 | 6.2 | 2/81 | 18/56 | 3.34 / 4.16 |
| R-post | 51.3 | 7.4 | 3/81 | 17/56 | 3.19 / 4.15 |
| J++-post | 51.8 | 8.1 | 2/81 | 18/56 | 3.08 / 3.97 |

## Controls (same heads)

| Lens | IR answer swap | IR unrelated | VR unrelated |
|---|---|---|---|
| Logit | 6/56 | 1/56 | 0/81 |
| J-pre | 15/56 | 2/56 | 0/81 |
| J-post | 13/56 | 3/56 | 0/81 |
| R-pre | 13/56 | 4/56 | 0/81 |
| R-post | 12/56 | 4/56 | 0/81 |
| J++-post | 12/56 | 3/56 | 0/81 |

## Reading per set (hits/pairs)

| Lens | multihop | multilingual | typo | association | poetry |
|---|---|---|---|---|---|
| Logit | 8/28 | 127/234 | 73/77 | 13/82 | 11/64 |
| J-pre | 10/28 | 150/234 | 74/77 | 21/82 | 12/64 |
| J-post | 13/28 | 151/234 | 74/77 | 22/82 | 12/64 |
| R-pre | 16/28 | 157/234 | 75/77 | 20/82 | 11/64 |
| R-post | 14/28 | 157/234 | 75/77 | 19/82 | 12/64 |
| J++-post | 13/28 | 162/234 | 74/77 | 21/82 | 14/64 |

## Reading with DeltaNet heads only and attention heads only (pass@1 %)

| Lens | All heads | DeltaNet only | Attention only |
|---|---|---|---|
| Logit | 42.1 | 27.6 | 26.1 |
| J-pre | 48.1 | 33.4 | 31.4 |
| J-post | 50.5 | 34.4 | 33.7 |
| R-pre | 52.6 | 37.1 | 35.3 |
| R-post | 51.3 | 35.9 | 35.0 |
| J++-post | 51.8 | 38.8 | 34.2 |

## Reading on the five dev/test splits (pass@1 %)

| Lens | split 0 | split 1 | split 2 | split 3 | split 4 |
|---|---|---|---|---|---|
| Logit | 42.1 | 42.0 | 42.2 | 41.3 | 40.0 |
| J-pre | 48.1 | 46.4 | 47.0 | 46.6 | 44.3 |
| J-post | 50.5 | 48.6 | 50.3 | 48.1 | 46.7 |
| R-pre | 52.6 | 51.5 | 50.6 | 50.1 | 47.4 |
| R-post | 51.3 | 50.5 | 50.4 | 48.7 | 46.6 |
| J++-post | 51.8 | 52.9 | 51.6 | 52.4 | 51.2 |

## Editing at alpha = 2, 64 heads

| Lens | Verbal report | Intermediate replacement | Edit norm (VR / IR) |
|---|---|---|---|
| Logit | 7/81 | 21/56 | 4.92 / 6.51 |
| J-pre | 28/81 | 33/56 | 6.11 / 7.86 |
| J-post | 27/81 | 32/56 | 5.84 / 7.73 |
| R-pre | 30/81 | 32/56 | 6.21 / 7.57 |
| R-post | 30/81 | 32/56 | 5.93 / 7.48 |
| J++-post | 22/81 | 29/56 | 5.65 / 7.05 |

## Editing against the number of heads, alpha = 1 (successes/trials)

| Lens | Task | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| Logit | Verbal report | 0/81 | 0/81 | 0/81 | 0/81 | 0/81 |
| Logit | Intermediate replacement | 7/56 | 7/56 | 8/56 | 11/56 | 11/56 |
| J-pre | Verbal report | 1/81 | 1/81 | 1/81 | 2/81 | 6/81 |
| J-pre | Intermediate replacement | 17/56 | 18/56 | 18/56 | 21/56 | 21/56 |
| J-post | Verbal report | 1/81 | 1/81 | 1/81 | 1/81 | 5/81 |
| J-post | Intermediate replacement | 17/56 | 18/56 | 18/56 | 20/56 | 20/56 |
| R-pre | Verbal report | 1/81 | 1/81 | 1/81 | 2/81 | 9/81 |
| R-pre | Intermediate replacement | 17/56 | 19/56 | 19/56 | 18/56 | 20/56 |
| R-post | Verbal report | 1/81 | 1/81 | 1/81 | 3/81 | 7/81 |
| R-post | Intermediate replacement | 16/56 | 19/56 | 19/56 | 17/56 | 20/56 |
| J++-post | Verbal report | 0/81 | 0/81 | 1/81 | 2/81 | 2/81 |
| J++-post | Intermediate replacement | 15/56 | 18/56 | 19/56 | 18/56 | 20/56 |

## Checks

| Lens | Share of attention heads edited | Heads skipped (near-parallel) | Distinct edited top words, VR / IR |
|---|---|---|---|
| Logit | 16.5 | 0 | 17 / 43 |
| J-pre | 24.4 | 0 | 23 / 44 |
| J-post | 24.1 | 0 | 23 / 44 |
| R-pre | 24.1 | 0 | 24 / 43 |
| R-post | 23.0 | 0 | 21 / 44 |
| J++-post | 22.4 | 0 | 22 / 43 |
