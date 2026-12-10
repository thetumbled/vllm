# Experimental resource-aware admission (RAAS V1.1)

RAAS V1.1 adjusts the number of requests admitted into RUNNING when KV cache
pressure changes. It is disabled by default. Enable it through additional config:

```bash
vllm serve MODEL \
  --max-num-seqs 64 \
  --max-num-batched-tokens 65536 \
  --max-num-scheduled-tokens 49152 \
  --additional-config '{"raas": {"enabled": true}}'
```

Offline use accepts the same dictionary via
`LLM(..., additional_config={"raas": {"enabled": True}})`. Merge this key into
any hardware-specific additional config already required by the deployment.
Omitting `raas`, or setting `enabled` to false, retains fixed admission behavior.
KV transfer connectors, diffusion, and non-generation runners are rejected when
RAAS is enabled; these paths have not been validated.

## Admission and execution capacity

`max_num_seqs` remains the hard model-runner capacity. RAAS reuses the separate
`max_num_active_reqs` scheduler field to limit new admissions. Its initial and
maximum limit are `max_num_active_seqs` when specified, otherwise `max_num_seqs`.
Neither runner buffers nor graph capture sizes are rebuilt. The token budget is
fixed throughout the run.

A decrease below the current Running count stops new admissions while existing
requests continue. RAAS does not preempt requests to enforce its limit. The
allocator's existing capacity checks and preemption logic remain active.

## First-version policy

The controller checks pressure at one-second intervals. It decreases the limit
by a factor of 0.75 (rounded down, minimum one) above 95% pressure or on a new
preemption. A five-second cooldown and a draining check prevent repeated
reductions for the same sustained pressure. New preemption bursts are coalesced
to at most one emergency decrease per second; cumulative counters are deduplicated.

Below 85% pressure for five seconds, it increases admission by eight if requests
are waiting and Running has reached the current limit. Empty queues do not
cause reductions. These are initial engineering constants, not fitted optima.

Pressure is the largest `BlockPool.get_usage()` across distinct allocator pools.
The free queue includes reclaimable prefix blocks and excludes the null block.
Thus cached but reclaimable prefixes are not treated as occupied capacity.
Mixed cache groups retain their original allocation and reservation checks.

### Predictive admission (V1.1)

When RAAS is enabled, `predictive` defaults to true. Before admitting a Waiting
request, the scheduler estimates incremental KV demand for that candidate and
all Running requests using the native cache-group block estimators. The horizon
is the full prompt/current sequence plus 16 tokens, capped by the request's
output limit and model length, with native speculative lookahead added. Existing
allocations are deducted by the native estimators; no future releases are assumed.
Demands are summed per physical pool, with a single margin of max(2 blocks, 1%
of usable pool capacity). The candidate waits if any pool cannot cover the sum.

This gate applies only with full-input reservation enabled and nonempty Running.
It uses the existing admission-failure cleanup and queue ordering. Empty Running
always reaches native allocation to preserve progress. Encoder/decoder paths,
retained-hit groups, and unsupported native estimates fall back to V1 plus native
allocation checks, with a warning. Connector configurations remain rejected.
The estimate is not an exact future peak or an OOM guarantee. It may delay a
request unnecessarily, and CPU work grows with Running count and cache groups.
`prediction_checks`, `prediction_rejections`, and `prediction_fallbacks` are
in-process controller counters; no per-step device synchronization is added.

Use `{"raas": {"enabled": true, "predictive": false}}` for V1-only admission.
No dynamic token budget or experimental runtime file polling is included.

The control loop uses in-process counters. Only actual limit changes produce
an INFO log with the old/new limits, reason, Running/Waiting counts, pressure,
and cumulative preemptions. There is no control-file polling, HTTP request,
per-request trace, or device synchronization in the implementation.

## Validation boundary

This `gmlab` implementation ports the policy to vLLM 0.34's existing admission
field. The initial GLM-5.3-Flash measurements below used an isolated vLLM 0.30
installation and isolated scheduler hooks, not this 0.34 port. V1.1 also originated in
that 0.30 experimental environment; its source is now integrated here.
They motivate the experiment; they are **not performance validation of this PR's
0.34 implementation**. Hardware integration and repeated performance validation
of the port are still required before enabling it outside experiments.

The prototype ran on a single 8×910C node (16 logical devices), V1, TP16+EP,
DP1, MTP3, int8 KV, memory utilization 0.92, FULL_DECODE_ONLY, and all five
Ascend optimization options enabled. Every row used 65,536 input tokens,
1,024 output tokens, concurrency 64, and 256 requests. One common 128-request
warmup preceded the trials; each independent trial reset prefix cache and
primed the common prefix when applicable. Results are single trials.

| Prefix | Policy | Token budget | Output tokens/s | Preemptions | Prefill tokens |
| ------ | ------ | ------------ | --------------- | ----------- | -------------- |
| 0% | Fixed admission 64 | 49152 | 210.1994 | 105 | 19464711 |
| 0% | RAAS, admission 27–64 | 49152 | 251.0688 | 1 | 16845810 |
| 0% | Fixed admission 12 | 32768 | 182.8370 | 0 | 16780262 |
| 0% | Fixed admission 64 | 65536 | 229.3177 | 42 | 17698742 |
| 0% | Fixed admission 32 | 49152 | 242.2447 | 0 | 16780262 |
| 0% | Fixed admission 48 | 49152 | 225.8460 | 116 | 19451107 |
| 90% | Fixed admission 64 | 49152 | 783.8251 | 0 | 1707008 |
| 90% | RAAS, admission 64 throughout | 49152 | 919.1156 | 0 | 1707008 |
| 90% | Fixed admission 64 | 65536 | 898.3517 | 0 | 1707008 |
| 90% | Fixed admission 12 | 32768 | 361.5932 | 0 | 1707008 |

The pressure-case prototype improved throughput by 19.44%, reduced preemptions
from 105 to one, and reduced prefill work by 13.45% against fixed admission 64
with the same token budget. Its changes were 64→48→36→27→35→43. The first three
changes reduced admission; the last two restored it as pressure fell.

The gain over fixed admission 32 was only 3.64%, without repetitions. In the
90%-prefix case RAAS made **no admission changes**: its apparent 17.26% gain
cannot be attributed to adaptive admission. Trial order, execution state, MTP
acceptance, and noise still need matched repetitions. The pressure-case MTP
acceptance changed from 70.265% to 68.908%; the cached case changed from 69.223%
to 70.040%. These initial V1 trials do not validate the later V1.1 gate. Subsequent 0.30
experiments are archived separately; no general throughput improvement across
workloads is claimed for this port.

## Checks and next validation

CPU tests exercise native single/shared-pool prediction, lookahead accounting,
and non-mutating allocation estimates, as well as pressure feedback, draining, cooldown, growth,
preemption deduplication, boundaries, and the initial measured decision sequence.
Scheduler tests cover admission versus execution capacity and the disabled
path using real Scheduler instances. The public LLM smoke test covers successful
request completion with RAAS enabled and disabled. These tests are selected by
the existing V1 Core CPU/GPU Buildkite steps.

```bash
.venv/bin/python -m unittest discover -s tests/v1/core -p test_raas.py -v
.venv/bin/python -m pytest tests/v1/core/test_scheduler.py -k raas -v
.venv/bin/python -m pytest tests/v1/core/test_scheduler_e2e.py -k raas -v
```

The first command includes real native allocator tests and requires their
import-time dependencies. The latter commands require a complete vLLM test installation; the LLM test also needs a
supported accelerator and the project's tiny Llama checkpoint. Run the paired
fixed/RAAS long-context comparison on the target environment before interpreting
0.30 prototype results as a benefit on 0.34.
