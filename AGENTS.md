# Prefixwise shared plan

Codex and Claude Code share this plan. [WORKLOG](docs/WORKLOG.md) records current owners, experiments and decisions. Use the linked GitHub issues and pull requests for work that has not reached main yet.

## Start and finish every change

1. Read **Now** and the newest worklog entries. Read [CONTRIBUTING](CONTRIBUTING.md) and the relevant [architecture rules](docs/ARCHITECTURE.md). Check the current main branch, open PRs and recent reviews for the issue and files you intend to touch. A local checkout can be stale.
2. Pick up the other agent's latest handoff from the issue, PR or branch worklog. Check the actual diff and tests. If GitHub is unavailable, say which revision you could inspect and leave remote status unverified.
3. Use one owner and one focused branch per change. Record intent in the worklog and make the branch or draft PR visible early when authorized. If files overlap, agree on the interface and order before editing. Review the other change or work on an independent test in the meantime.
4. At a handoff, update **Now**, append a dated log entry and put the current summary in the PR. Include the next action and who owns it. A local note is invisible to other sessions until shared. Recheck the other PRs before review or merge. Preserve both agents' log entries.
5. Follow the existing CI and independent review rules. Include test output and unresolved failures. Keep credentials, prompts, raw token IDs, unredacted traces and account details private. A plan or a passing test grants no permission to spend, merge or release.

Handoff format

```text
Date | owner | issue or PR | branch and tested commit | status
Files and interfaces changed
Evidence, limitations and outstanding decision
Next owner and action
```

## Product direction

Help operators choose the cheapest change that meets their agents' quality and latency targets. Recommend keeping the current setup when evidence is weak or the existing system already wins.

Observe workloads, diagnose the constraint, predict one change, test it against the best current configuration, verify the outcome and use the result to improve the next recommendation. Measure successful tasks meeting the customer's targets per dollar. When task outcomes are missing, label the result as request throughput.

Start with long, multi-turn workloads on SGLang and vLLM. Keep the local demo, imports, CI checks and prompt fixes useful to hosted API users. Keep hardware-specific behavior in the adapters. The first milestone is a local report that explains a bottleneck, suggests one reversible action and verifies it with a redacted before-and-after comparison.

## 90-day engineering sequence

- **Days 1–14.** Finish the eviction and offline audit reviews. For #395 coordinate one record change for first-token time and gateway-reported cost. Preserve unknown values and old rows. Test partial streams, cancellations and collector-first upgrades. Update Python and Rust edge fixtures together when the wire format changes.
- **Days 15–30.** Extend the report and API using the shared definitions in `src/prefixwise/metrics.py`. Report the source of cached tokens separately from the reason the prefix ended. A request can restore from host memory and still miss on a later block. Keep aggregate evidence at run level. Report coverage and uncertainty.
- **Days 31–60.** For #374 reproduce observed hits before forecasting changes to the GPU cache or offload tier. Test whether active slots, evictable slots, prefix demand and recent waits predict latency breaches better than queue depth alone. Use held-out sessions and a later time window. Measure false alarms, missed breaches and warning time. Cache lifetime and time until a session returns are different predictions.
- **Days 61–90.** Consider #377 only after the forecast beats simple rules. Test one reversible action against tuned native policies, including equal priority where applicable. Measure high and low pressure, recovery, p95 latency, errors, quality and per-session fairness. Require repeatable gains on another workload. Keep control opt-in, fail open and provide rollback. Otherwise ship the advisor.

Validate with three design partners, two independent comparisons and one paid pilot as targets. Explore team subscriptions for regression checks and fleet advice. Test small prepaid individual analyses only after measuring delivery cost. Expand to routing (#375), other hardware and energy per successful task as evidence permits.

## Experiment decisions

Keep the model, engine, workload, software revisions and scoring rules fixed within a comparison. Separate warmup and failures from successful profiling. Show both the full window and matched turns, including unmatched counts. Label measured, inferred and simulated values. Keep GPU board energy distinct from node energy.

For the three-arm test compare G200 (200K GPU), H300 (200K GPU plus 300K host) and GAUTO (engine-sized GPU pool), then repeat in reverse. Report successful completions with client first-token time under 30 seconds per profiling dollar. Also report end-to-end under 60 seconds, both targets, 900-second windows, queue seconds per request, p95 and errors.

- If GAUTO leads consistently, recommend lifting the cap for that workload.
- If H300 leads consistently, propose testing offload on top of tuned GPU sizing.
- If ranks reverse, ranges overlap, repeats are missing or guardrails regress, report the uncertainty and keep the baseline.

Host and GPU copies can overlap. Occupancy alone cannot establish admission pressure. A faster benchmark alone cannot prove lower bills or fewer GPUs. Record failed setups separately from performance results.
