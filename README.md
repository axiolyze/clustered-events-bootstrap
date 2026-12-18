# clustered-events-bootstrap

Code for the note "Pricing parametric triggers on clustered events: the limits of resampling a short history" (Xana Verte, Axiolyze).

A two-state Markov chain generates quiet and active days at four sites; the index is annual disruption hours. Triggers are set at the true 90th, 94th and 99th percentiles of the annual distribution. Three resampling schemes are scored on 100 independent histories: independent days, 30-day months, and event-defined fragments (clusters of active days with gaps of up to three quiet days, plus the following quiet stretch). Scenarios: stationary short runs, stationary long runs with the same share of active days, a level shift, and a recent-window-only estimate. Also reported: mean and median of the estimates, out-of-sample exceedance of the estimated trigger, sensitivity to the gap tolerance (0, 1, 3, 7 days), fragment structure, and an implementation check of the month scheme by exact enumeration.

```
python clustered_bootstrap.py
```

Requires Python 3.10+ and NumPy. Runtime about three minutes. Output of the reference run: `results.txt`.

References: Künsch (1989); Politis and Romano (1994); Filimonov and Sornette (2015).
