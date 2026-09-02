# Contributing

Keep Native, Retain, and Reweight changes independently selectable. Every behavioral change should include a CPU contract test and, when it touches autograd or collectives, a deterministic one-update GPU alignment result.

Run before submitting a change:

```bash
ruff format --check .
ruff check .
pytest
```

Do not commit local model paths, credentials, raw gradients, checkpoints, traces, generated media, or benchmark output without provenance.
