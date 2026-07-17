# DrugTrace Day 6 Replay Evaluation

- Dataset: `day6-v1`
- Snapshot: `2026-07-17T00:00:00+00:00`
- External API calls: `0`
- Overall gate: **PASS**

| Metric | Value | Samples | Target | Result |
|---|---:|---:|---:|:---:|
| `citation_accuracy` | 91.7% | 12 | ≥ 90.0% | PASS |
| `unsourced_published_claim_rate` | 0.0% | 11 | ≤ 5.0% | PASS |
| `retrieval_recall_at_10` | 93.8% | 8 | ≥ 80.0% | PASS |
| `reviewer_unsourced_recall` | 100.0% | 1 | ≥ 90.0% | PASS |
| `schema_first_pass_rate` | 90.0% | 10 | ≥ 90.0% | PASS |
| `schema_repair_success_rate` | 100.0% | 1 | ≥ 95.0% | PASS |
| `replay_latency_p95_ms` | 1740 ms | 8 | ≤ 20000 ms | PASS |
| `transient_fault_recovery_rate` | 100.0% | 5 | ≥ 80.0% | PASS |
| `worker_crash_recovery_rate` | 100.0% | 1 | ≥ 100.0% | PASS |
| `llm_audit_completeness` | 100.0% | 2 | ≥ 100.0% | PASS |

This report is generated entirely from committed Replay snapshots and labels.
