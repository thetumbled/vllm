# RAAS V1.1 research milestone (2026-12-10)

This phase is closed. Preserve the measured implementation and evidence; no
further algorithm changes or experiments are scheduled by this archive.

## What is preserved

`frozen_v11_implementation.tar.gz` contains the byte-for-byte measured vLLM 0.30
isolated implementation: the V1 controller, V1.1 predictive resource gate,
instrumentation, import hook, original/patched Scheduler, and predictive tests.
`implementation_sha256.json` records every archived file hash. Extract it into a
separate research directory; do not install its import hook into this checkout.

The existing [V1 draft PR](https://github.com/thetumbled/vllm/pull/2) is a separate
0.34 port. It is not the measured V1.1 implementation and remains unmerged.
This archive branch starts from `gmlab`; it changes no serving implementation.

## Validated scope

GLM-5.3-Flash-w8a8, one 8-card 910C node (16 logical devices), TP16 + EP,
MTP3, int8 KV, memory utilization 0.92, and the full Ascend additional config.
V1.1 changes effective sequence admission, with token budget fixed at 49152.

The final 35-case evaluation completed 2828 requests without failure. Equal-case
geometric mean throughput ratios were:

| Historical comparison | Ratio | Cases above comparison |
| --- | ---: | ---: |
| Internal reference | 123.49% | 29/35 |
| Finite static-search selected configuration | 100.64% | 20/35 |
| TianKuan historical measurements | 96.28% | 12/35 |

33/35 cases reached at least 95% of the selected static configuration's
throughput. All comparisons are cross-batch, with one measurement per case;
they do not establish statistical significance or an isolated gain over
TianKuan. Static search was finite, not a global optimum.

Paired offline analysis found the case_05/case_08/case_18 regressions concentrated
in initial request groups. The runtime cause is unresolved; these observations
do not justify another admission-controller parameter search. V2 dynamic token budget was not
validated and is not a milestone achievement.

## Validation and reproduction boundary

The archived predictive unit suite passed 12 CPU tests at closeout. Archive
hashes match the measured files. Full request records, SQLite timestamp data,
inputs, startup configurations, source snapshots, model metadata, four RAAS
stages, the 35-case historical baseline and mechanism reports are preserved in
the separately delivered container archive with a SHA256 manifest.
Model weights and Python/CANN environments are external prerequisites, not part
of the source archive. No new NPU measurement or 0.34 V1.1 port is claimed.

AI assistance was used to prepare this research archive. The measured code is
kept compressed to preserve its exact bytes rather than reformat a frozen
prototype to current source-tree conventions.
