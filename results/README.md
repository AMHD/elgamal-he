# Measurements

Raspberry Pi 4 Model B measurements behind the paper *Additively Homomorphic
Elliptic-Curve ElGamal with Efficient Plaintext Recovery*.

| Path | Content |
|---|---|
| `pi/` | raw output of `benchmarks/run_campaign.sh`: one CSV row per timed call (`ops.csv`, `decrypt.csv`, `setup.csv`, `primitives.csv`, `signed_bsgs.csv`, `tables.csv`, `sizes.csv`), the job log (`jobs.csv`), one `environment_<stage>.json` per stage with the platform, package versions and a digest of the measured sources, and the temperature log (`monitor.log`) |
| `summary/summary.csv` | one row per measured quantity: median, minimum and maximum across fresh processes |
| `summary/magnitude.csv` | the individual baby-step giant-step decryptions plotted against the plaintext magnitude |
| `summary/environment.json` | platform, versions, job counts and thermal record of the campaign |
| `summary/paper_values.tex`, `summary/tables/` | every number and table body of the paper |
| `summary/figures/` | the figures of the evaluation, and `pi_setup_memory.pdf` (setup time and memory against the bound), which the paper does not include |
| `summary/performance.md` | the performance section of the top-level README |

Regenerate everything below `summary/` from the raw data with

```bash
pip install -r analysis/requirements.txt
python analysis/summarize.py results/pi --out results/summary
python analysis/analyze.py results/summary
```

The digests in `environment_<stage>.json` are of the library and harness as
they were measured. The released files execute the same code: they differ
from the measured ones in comments and docstrings, the text of one error
message, two unused imports, and one unused helper module that was removed.

Common columns of the raw files: `campaign` (stage), `impl` (`library`, or
`operators` for the direct point operators of tinyec / python-ecdsa in
`primitives.csv`), `gmpy2` (1 if gmpy2 supplied the field arithmetic),
`curve`, `strategy`, `bound` (the plaintext bound N) and `replicate` (the
fresh process; this is the statistical unit).
