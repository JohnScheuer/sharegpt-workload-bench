import numpy as np
from src.config import SimConfig
from src.workload import Request
from typing import List


def simulate(
    requests:            List[Request],
    sim_cfg:             SimConfig,
    scheduling:          str = "fcfs",
    priority_threshold:  int = 64,
) -> dict:
    if not requests:
        return {}

    sorted_reqs   = sorted(requests, key=lambda r: r.arrival_time)
    instance_free = [0.0] * sim_cfg.n_instances
    window_s      = sim_cfg.batch_window_ms / 1000.0

    ttfts      = []
    e2es       = []
    waits      = []
    violations = 0

    idx = 0
    n   = len(sorted_reqs)

    while idx < n:
        window_end = sorted_reqs[idx].arrival_time + window_s
        batch = []

        while idx < n and sorted_reqs[idx].arrival_time <= window_end:
            batch.append(sorted_reqs[idx])
            idx += 1

        if scheduling == "shortest_first":
            batch.sort(key=lambda r: r.prompt_len + r.output_len)
        elif scheduling == "longest_first":
            batch.sort(key=lambda r: -(r.prompt_len + r.output_len))
        elif scheduling == "priority_short":
            batch.sort(key=lambda r: (0 if r.prompt_len <= priority_threshold else 1,
                                      r.prompt_len + r.output_len))

        for req in batch:
            best  = int(np.argmin(instance_free))
            start = max(instance_free[best], req.arrival_time)

            prefill_s = (sim_cfg.prefill_ms_per_tok * req.prompt_len) / 1000.0
            decode_s  = (sim_cfg.decode_ms_per_tok  * req.output_len) / 1000.0

            wait_s   = max(0.0, start - req.arrival_time)
            ttft_ms  = (wait_s + prefill_s) * 1000.0
            e2e_ms   = ttft_ms + decode_s * 1000.0

            instance_free[best] = start + prefill_s + decode_s

            ttfts.append(ttft_ms)
            e2es.append(e2e_ms)
            waits.append(wait_s * 1000.0)

            if ttft_ms > sim_cfg.ttft_slo_ms:
                violations += 1

    ttft_arr = np.array(ttfts)
    e2e_arr  = np.array(e2es)
    wait_arr = np.array(waits)

    return {
        "n_requests":         len(sorted_reqs),
        "throughput_rps":     len(sorted_reqs) / sim_cfg.duration_s,
        "ttft_mean_ms":       float(np.mean(ttft_arr)),
        "ttft_p50_ms":        float(np.percentile(ttft_arr, 50)),
        "ttft_p95_ms":        float(np.percentile(ttft_arr, 95)),
        "ttft_p99_ms":        float(np.percentile(ttft_arr, 99)),
        "e2e_mean_ms":        float(np.mean(e2e_arr)),
        "e2e_p99_ms":         float(np.percentile(e2e_arr, 99)),
        "wait_mean_ms":       float(np.mean(wait_arr)),
        "wait_p99_ms":        float(np.percentile(wait_arr, 99)),
        "slo_violations":     violations,
        "slo_violation_rate": violations / max(len(sorted_reqs), 1),
    }
