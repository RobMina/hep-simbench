"""hep-simbench: validation and benchmarking of a fast simulation against its stock (full) simulation.

- :mod:`hepsimbench.score`: fast-vs-stock scoring (validity with a reseeded-stock floor, both dtypes, throughput per
  grid slot, optional classifier, peak, power, track-agreement and portability extensions); NumPy only.
- :mod:`hepsimbench.bench`: warm-rate timer (setup, warm rate, N10, device label, compile counts, fresh inputs).
- :mod:`hepsimbench.approximations`: declared approximations with levels, presets and a provenance record.
- :mod:`hepsimbench.stats`: robust residual statistics, most-probable-value fits and ratio bands (samples or
  fixed-edge histograms), Jeffreys intervals.
- :mod:`hepsimbench.paired`: paired fast-vs-stock statistics on shared units (ratio of sums and differences with
  event- or shard-clustered errors, paired histograms and shapes, jackknife, paired-shard bootstrap, ECDF shift,
  event-clustered histograms).
- :mod:`hepsimbench.split`: exact distribution / response split of a light-per-energy difference over hit-level
  bins, with paired event-clustered (jackknife) errors.
- :mod:`hepsimbench.compare`: parent-vs-candidate comparison of two score results (per-histogram chi2/ndf, one flag
  rule, regression and recovered labels).
- :mod:`hepsimbench.nulls`: sign-flip nulls and family-wise limits for many paired histograms.
- :mod:`hepsimbench.match`: joins on multi-column integer keys and a SciPy-free two-sample KS test.
- :mod:`hepsimbench.from_root`, :mod:`hepsimbench.codabench`, :mod:`hepsimbench.synthetic`: ROOT histogram
  conversion, Codabench bundles, and a synthetic example of the layout.
"""
__version__ = "0.1.0"
