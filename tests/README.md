# Tests

From the repository root, after installing [UniLab v1.5.2 and this task package](../README.md#1-setup), run the full suite or select a test module.

```bash
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync python scripts/run_tests.py
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync python scripts/run_tests.py --pattern test_multi_critic.py
```

The runner checks the package import location before testing. Run `hw2 grade submission.yaml --device cpu` in the same environment for the official score.
