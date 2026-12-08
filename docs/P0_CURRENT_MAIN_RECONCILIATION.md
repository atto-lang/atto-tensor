# P0 current-main reconciliation

Main 1c255a5e249b1f1541d776c65e0446f794394ed2 contains module-qualified borrowed implementations of all five original P0 kernel families, rank cap, checked integer multiplication, zero-extent guards, richer guest fixtures, strict per-guest watchdog and pinned physical source checks. Keep those current implementations rather than reverting to historical unqualified function syntax. Identical host tests retained, newer VJP host tests retained, historical documentation explicitly nonnormative. Preserve P0 host-only and fail-closed CI gates with exact checkout and credentials disabled. No claim of equivalence of all native behavior: actual pinned compiler guest execution and dependent PR migration remain mandatory.

Overlaps resolved in favor of current main (identical blobs where noted):
- scripts/test.sh
- scripts/verify-matmul-vjp-guest.sh
- src/broadcast.ores
- src/gradients.ores
- src/matmul_vjp.ores
- src/row_batches.ores
- src/tensor.ores
- tests/matmul_runner_provenance_contract.test.mjs (identical)
- tests/matmul_vjp_contract.test.mjs
- tests/matmul_vjp_smoke.ores
- tests/row_batches_contract.test.mjs (identical)
- tests/row_batches_smoke.ores
- tests/smoke.ores
