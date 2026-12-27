The 30-cell orders test: S1's TabPFN-3 cells at d = 5 and 10, n = 1000, three
processes, repetitions 5-9. Sources, jobs and cards are in COMMIT.

cells.csv       one row per cell: KL of orders, onedir, the averaged vine of the
                same fit (refit) and the stored chain; masses; rebuild columns
table_by_d.csv  by d: orders - onedir, orders - averaged, orders - chain, in
                joint KL and copula KL (at the true PITs); each difference is
                averaged over the processes within a repetition, then mean, SE
                and n over the repetitions (table_by_d.py)
orders_table.py the script that wrote cells.csv from the run folders
plan.tsv        the 30 cells, their source roots and stored cards

Rebuild of the stored vine (refit on an A100 80GB vs the stored vine-folds10 on
another card type), change in mean log density, refit - stored.
Cells beyond 0.001: 8 in joint, 9 in copula, 11 in either, 6 in both.
  d5   joint +0.00021 (SD 0.00076), copula +0.00010 (SD 0.00080)
  d10  joint -0.00001 (SD 0.00173), copula +0.00020 (SD 0.00135)
