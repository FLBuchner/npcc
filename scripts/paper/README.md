# Reproducing the paper's experiments

The experiments are being rebuilt around the paper's three settings
(unconditional, i.i.d. regression, one-step forecasting) with in-context
learners as the only backends. The weather application (A1) runs from the
`npcc-application` command on `configs/application_a1.toml`, with no script
of its own here.

Every result the paper has cited so far is reproducible from the commit its
record names. The per-experiment record (E1 to E13: what to run, where the
output goes, and the run each table and figure cites), with the scripts it
names, is this file and `scripts/paper/` as of bb9b686:

```bash
git show bb9b686:scripts/paper/README.md
git restore --source=bb9b686 --worktree -- scripts/paper   # the scripts
```

Those experiments also ran backends the package no longer has, so run them
from a checkout of their cited commit rather than from here. The same holds
for the i.i.d. weather application of section 4 (`configs/application.toml`,
the EMOS and boosting margins, `scripts/paper/application/`): its record is
`scripts/paper/application/README.md` as of bb9b686.
