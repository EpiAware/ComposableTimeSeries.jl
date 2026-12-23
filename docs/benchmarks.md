<!-- PACKAGE-OWNED — your benchmark narrative. scaffold writes this once and
never overwrites it. The managed build splices this file verbatim into the
generated `docs/src/benchmarks/over-time.md`, at the FOOT of the page under an
"## About these benchmarks" heading. The page itself is a presentation of
results — a summary across the package, then one section per suite — so this
is the supporting material a reader wants after the numbers, not before them:
what the suite covers, how to run it locally, and anything needed to read the
history correctly. Add your own `## ...` subsections freely. Keep it short;
setup and CI plumbing belongs in the repo, not on a results page. -->

The evaluation suite times a Gaussian process summed over the steps, for 1, 4 and 50 series.
Each is timed as `replicate(chain(HSGP(...), Differencing(1)), n)` and as the matrix product written by hand, which should take the same time.

The gradient suite times the gradient of each scenario in `test/ADFixtures`, and of the same Gaussian process both ways, on each backend.
