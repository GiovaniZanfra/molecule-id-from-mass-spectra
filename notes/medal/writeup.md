# Small post-processing on the public 0.532 stack: published-example exclusion + mass band

**Team Gio — public LB 0.535 (both final submissions), private LB: _fill in_**

First, credit where it is due: almost all of the score comes from the public pipeline. My contribution is two small
post-processing cells on top of it, plus an ablation of one existing switch. I write it up because the ablation is
cheap to reproduce and the results may help others decide what to trust.

## Starting point

The base is the public 0.532 stack as reproduced in
[banany338/casmi26-0-532-explained-small-experiments](https://www.kaggle.com/code/banany338/casmi26-0-532-explained-small-experiments)
(the same cells as [cosmorin's 0.532 reproduction](https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction)).
In short, for each query it:

1. retrieves formula/mass-compatible candidate structures;
2. scores them with about a dozen public models (forward-fragmentation and cross-physics scorers, ICEBERG/GLACIER
   simulators, neural spectrum–structure scorers) plus spectral-library similarity;
3. re-ranks the top 25 with priors and rule layers (APRIOR, NPX, STRAT, a neural rank-1 swap, etc.).

I did not retrain anything. Every model weight and table comes from the public datasets that notebook attaches.

![Pipeline, toy example and public LB of the five variants](writeup_pipeline.png)

## What I added

### 1. Published-example exclusion

`enveda-np-examples` (250 structures) was published as examples of the test distribution. I bet that the organisers did
not reuse those structures as hidden answers. If one of them shows up among a query's 25 candidates, it moves to the
end of the list (rank 1 included).

- **Library shield:** the list is left alone when the query has a strong library match (`library_max >= 0.90`). Direct
  spectral evidence beats the bet.
- **Safe by construction:** same members, same length, matching by formula + InChIKey first block (also after
  tautomer canonicalisation). Any error keeps `submission.csv` byte for byte.
- **Effect:** in the commit run (visible test) it moved nothing, so any effect comes from the hidden test only.

### 2. MASS-TOP8 (from [hewulayu](https://www.kaggle.com/code/hewulayu/casmi26-mass-top8-lead))

The priors added late in the pipeline can easily outweigh the small mass penalty. As a result, a candidate 7+ ppm away
from the measured neutral mass (in practice, another formula) can sit above a mass-consistent one. The cell runs last:

- **Ranks 2–8:** a stable partition puts in-band candidates first. Ranks 9–25 are untouched.
- **Rank 1:** changes only when the neutral mass is anchored (≥ 2 spectra agree within 5 ppm) and the best library
  match is below 0.9.

I applied it as published, apart from relaxing one assertion (the multiset of SMILES must be unchanged, instead of the
SMILES being unique).

### 3. Second final: neural rank-1 swap on ICE-covered lists (`C2_ARM = 'b'`)

The base already swaps rank 1 on lists the simulators could not score (arm `a`). Arm `b` applies the same agreement rule
to lists ICEBERG/GLACIER did score:

- **Challenger:** a same-formula candidate that V10, V9, CrossPhys and V11 all score above the leader, with a positive
  fused margin.
- **Cap:** at most 15 lists, chosen by largest margin, excluding strong library matches.
- **The swap:** the challenger takes rank 1 and the old leader rank 2.

## Results (public LB, ~130 molecules, 1 molecule ≈ 0.008)

| Variant | Exclusion | `APRIOR_KEEP1` | MASS-TOP8 | Arm b | Public |
|---|---|---|---|---|---|
| base | – | True | – | – | 0.532 |
| **A** | ✓ | True | ✓ | – | **0.535** |
| B | – | False | ✓ | – | 0.526 |
| C | ✓ | False | ✓ | – | 0.530 |
| **D** | ✓ | True | ✓ | ✓ | **0.535** |
| E | ✓, no library shield | True | ✓ | – | 0.535 |

What I read from this, with the caveat that every gap is below one molecule:

- **Exclusion + MASS-TOP8:** +0.003 together (A vs base). Exclusion alone: +0.004 (C vs B).
- **`APRIOR_KEEP1=False`:** costs 0.005–0.006 (C vs A, B vs base). Keep the default.
- **Library shield and arm b:** no visible effect (E = A, D = A).

**Finals:** A, the variant with the best-justified changes, and D, which differs only in up to 15 rank-1 swaps and so
hedges that bet.

## What did not work / was not tested

- **`APRIOR_KEEP1=False`:** see above; it hurt in both comparisons.
- **No local validation:** with only one day left, I could not build a validation of the hidden-test distribution. All
  decisions are on public LB deltas smaller than one molecule, so treat them as weak evidence.

## Thanks

To banany338 and cosmorin for the documented, reproducible 0.532; sanpier for the neural rank-1 swap; hewulayu for
MASS-TOP8; and to everyone who published the scorers and tables the stack depends on (jnliang, ishankarnick,
ahmedberatozer, dmitriigluzdov, taeyangg4, samartalwar, bgunshui, popwenman, mizeroluckygall and others).
