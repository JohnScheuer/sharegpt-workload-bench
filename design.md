# Design Document — sharegpt-workload-bench

## Overview

This project benchmarks LLM serving behavior under real conversation traces
from the ShareGPT dataset, comparing against synthetic Poisson workloads
with matched statistics. It measures TTFT, SLO compliance, and scheduling
policy effectiveness under realistic vs synthetic traffic.

The central question is:

  How does serving behavior change when we use real conversation traces
  instead of Poisson arrivals with fixed prompt and output lengths?

---

## Motivation

All prior serving benchmarks in this portfolio used Poisson arrivals with
normally distributed prompt and output lengths centered around a fixed mean.
This is standard practice for isolating variables in serving experiments.

However, real LLM conversations have very different statistical properties:

  Poisson synthetic:
    inter-arrival: exponential
    prompt lengths: normal(mean, std)
    output lengths: normal(mean, std)

  ShareGPT real:
    inter-arrival: approximately exponential (we keep this for isolation)
    prompt lengths: heavy-tailed, median=22 but p99=1872 (85x difference)
    output lengths: approximately normal but longer tailed

The hypothesis is that synthetic benchmarks underestimate P99 latency and
SLO violation rates because they miss the heavy tail of real distributions.

---

## Dataset

ShareGPT V3 Vicuna unfiltered cleaned dataset.
Source: HuggingFace anon8231489123/ShareGPT_Vicuna_unfiltered

Format: JSON array of conversations. Each conversation contains alternating
human and assistant turns. Each human+assistant turn pair becomes one serving
request with prompt_len = token estimate of human turn and output_len =
token estimate of assistant turn.

Token estimation: characters / 4 (approximate for English text).

Parsed statistics from 9562 conversation turns:

  Prompt:  mean=119  median=22   p95=549   p99=1872  max=22579
  Output:  mean=317  median=290  p95=724   p99=916   max=1306

The prompt distribution is extremely right-skewed.
The median is 85x smaller than the p99.

---

## Workload types

### sharegpt
Requests drawn by random sampling from the parsed ShareGPT pairs.
Arrivals are Poisson to isolate the length distribution effect.

### poisson_matched
Arrivals Poisson. Lengths drawn from Normal(mean, 0.2*mean) where
mean is the ShareGPT mean (prompt_mean=119, output_mean=317).
This is what standard synthetic benchmarks typically use.

### poisson_p50
Arrivals Poisson. Lengths drawn from Normal(median, 0.3*median) where
median is the ShareGPT median (prompt_median=22, output_median=290).
This models a benchmark that uses the median instead of the mean.
Still misses the heavy tail.

---

## Scheduling policies

### fcfs
First-come first-served. Requests dispatched in arrival order within
each batch window.

### shortest_first
Within each batch window, requests sorted by (prompt_len + output_len) ascending.
Prioritizes short requests to reduce average waiting time.

### longest_first
Reverse: longest requests first. Used as a negative control to show that
wrong scheduling under real distributions is worse than random.

### priority_short
Requests with prompt_len <= threshold dispatched first, then FCFS within
each priority class. Threshold = 64 tokens. Models a priority lane for
short requests.

---

## Key design decisions

### Batch window for scheduling
Requests are collected into time windows of 100ms. Within each window,
the scheduling policy is applied. This allows policies to reorder requests
that arrive close together. Without a window, FCFS and shortest_first
would be identical because requests arrive one at a time.

### Poisson arrivals across all workload types
All three workload types use Poisson arrivals. This isolates the effect
of the length distribution from the arrival process. The only thing that
changes between workload types is how prompt and output lengths are sampled.

### SLO definition
TTFT > 2000ms is counted as an SLO violation.
TTFT = queue_wait + prefill_time.

### Instance model
Each instance processes requests sequentially. Requests are assigned to
the least-loaded instance at dispatch time.

---

## Key findings

1. SLO crossover happens earlier under real distributions.
   ShareGPT exceeds 1% SLO violation rate at arr=2 req/s.
   Synthetic workloads stay below 1% until arr=3 req/s.
   A system sized on synthetic benchmarks will violate SLO before expected.

2. P99 TTFT is 10-42x higher under ShareGPT vs synthetic at the same rate.
   At arr=0.5 (low load):
     poisson_p50:     5ms
     poisson_matched: 22ms
     sharegpt:        212ms

3. Scheduling policies differentiate only under real distributions.
   At arr=2:
     sharegpt / shortest_first: SLO=0.012
     sharegpt / fcfs:           SLO=0.017 (+42%)
   Under Poisson workloads: all policies are identical (SLO=0.000).

4. Matching the mean is not enough.
   poisson_matched uses mean=119 for prompt length.
   But the ShareGPT p99 is 1872 (16x the mean).
   The mean-matched benchmark still underestimates P99 by 10x.

5. Matching the median is even more misleading.
   poisson_p50 uses median=22 for prompt length.
   This produces P99 TTFT of 5ms vs 212ms for real ShareGPT (42x difference).
   A median-matched benchmark is dangerously optimistic.

---

## Limitations

- Token length estimated by character count (chars/4), not real tokenizer
- Arrival process is still Poisson (not bursty or correlated)
- No KV cache effects modeled
- No batching across concurrent requests per instance
- Single hardware tier (no heterogeneous instances)
- No retry or timeout modeling

---

## Portfolio context

This project validates the workload assumptions used across the portfolio:

  llm-inference-scheduler:     Poisson workloads
  request-routing-sim:         synthetic prefix distributions
  disaggregated-prefill-sim:   fixed prompt/output lengths
  slo-aware-autoscaling-sim:   synthetic arrival patterns

All of these are now validated against: the real distribution matters,
and all prior synthetic results are conservative estimates of worst-case
behavior under actual LLM serving traffic.

---

## Author

Joao Felipe De Souza
2026