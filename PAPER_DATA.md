# Historical benchmark data

The repository includes the four historical episode fixtures used by the
benchmark under `episodes/<ep_id>/`. Validate the checkout with:

```bash
python create_bench.py
```

Place additional PredictionMarketBench paper episode files under
`episodes/<ep_id>/` before running any reported benchmark score.

Required per episode:

- `metadata.json`
- `orderbook.parquet`
- `trades.parquet`
- `settlement.json`

The historical runner requires all four files and reports missing files during
preflight. The web API may use an explicitly labelled synthetic fallback for
interactive runs when an episode is incomplete; synthetic results must not be
reported as paper-historical scores.

The optional Kaggle CSV exports are not committed because they exceed GitHub's
100 MB per-file limit. Keep them locally under `data/kaggle/` if a workflow
needs them; that directory's small metadata summary is versioned.
