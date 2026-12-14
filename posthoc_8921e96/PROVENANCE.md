# P0 / P1 results (commit 8921e96) provenance

Run on the experiment server with Astra's controller `ph8921.py` (SHA-256 `1682133b…a5f10f`, identical to the copy
Astra delivered), stages site, preflight, export, accept, p1, pack, every rc 0. Result package
`ph8921_u1UMNOXK_results.zip`, SHA-256 `f66cbb121317fd5afef737536de2d3ecf2fe1027a84d51f970535f4a53b6ede8`
(58 files; the full package with per-episode scores stays with the results, not in the repository).

Copied byte-for-byte from the package (`.gitattributes`: `posthoc_8921e96/** -text`):

* `results_SHA256SUMS.txt`: the package's internal checksum list;
* `numerics_report_trained.json`: P0, `params/numerics_report_trained.json`;
* `ckpt-val_summary.json`, `swap_summary.json`: `posthoc/ckpt-val|swap/summary.json`;
* `prepared.json`: controller record (host, GPU UUIDs, file limits, K / checkpoint / val-manifest hashes, D7).

`verification.json` is written by `tools/posthoc_verify.py` (Claude, 2026-12-14, CPU, local copy of the formal
results `tapp_20261214`): all checks pass. Summary in `reports/analysis/REPORT.md` §5c.
