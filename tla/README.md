# TLA+ Formal Verification for `sharedmem`

This directory contains the formal TLA+ specification, TLC model configurations,
action-coverage checks, and spec-to-implementation freshness verification for
the `MapReduce` + `ProcessGroup` + `Ordered` concurrency protocol in
`sharedmem/sharedmem.py`.

## Files

- `MapReduce.tla` — Formal specification of the `MapReduce.map` receive/reduce/cleanup
  loop, `feeder` thread, worker processes/threads, `Ordered` coordination,
  `_workerNanny` threads, `_workerGuard`, and `_errorGuard`, under normal execution
  and fault injection (worker exceptions, `SIGKILL`, `reduce()` exceptions, and
  `feeder` exceptions).
- `MapReduceProcess.cfg` — `ProcessBackend` with all fault modes enabled.
- `MapReduceThread.cfg` — `ThreadBackend` with all thread fault modes enabled.
- `MapReduceProcessOrdered.cfg` — `ProcessBackend` + `Ordered` + all fault modes.
- `MapReduceThreadOrdered.cfg` — `ThreadBackend` + `Ordered` + all thread fault modes.
- `freshness.json` — Maps each protocol-critical Python method in
  `sharedmem/sharedmem.py` (with its docstring-insensitive normalized AST SHA-256)
  to the corresponding TLA+ actions in `MapReduce.tla`.
- `check.py` — Zero-dependency Python runner that verifies:
  1. **Spec freshness:** fails if any protocol-critical function in
     `sharedmem/sharedmem.py` changes without reviewing/updating `MapReduce.tla`
     and refreshing `freshness.json`, or if any action in `Next` is unmapped.
  2. **TLC model checking:** checks all safety invariants (`TypeOK`,
     `NoSpuriousEmptyError`, `ResultIntegrity`, `CleanAllDeadImpliesFeederDone`,
     `OrderedSequence`, `SerializedNormalExit`, `ErrorConsistency`), deadlock
     freedom, and liveness (`EventuallyTerminates`).
  3. **Action coverage (`-coverage 1`):** fails if any action expected to be
     enabled in a configuration has 0 hits, or if aggregate coverage across the
     suite is less than 100% of `Next`.

## Running Locally

```bash
# Run freshness check only (no Java required)
python3 tla/check.py --freshness-only

# Download pinned tla2tools.jar (verified by SHA-256) and run full verification
python3 tla/check.py --download

# Or pass an existing tla2tools.jar
python3 tla/check.py --tla2tools /path/to/tla2tools.jar
```

## Updating After Protocol Changes

If you modify a protocol-critical method in `sharedmem/sharedmem.py`:

1. Review and update `tla/MapReduce.tla` so the model matches the new behavior.
2. Refresh `tla/freshness.json`:
   ```bash
   python3 tla/check.py --update-freshness
   ```
3. Run the full verification suite:
   ```bash
   python3 tla/check.py --download
   ```
