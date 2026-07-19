import numpy as np
import pandas as pd
from src.config import SimConfig, SweepConfig
from src.download import parse_sharegpt
from src.workload import (
    generate_sharegpt_workload,
    generate_poisson_matched,
    generate_poisson_p50,
)
from src.simulator import simulate
from src.analysis import run_analysis


def main():
    sweep   = SweepConfig()
    sim_cfg = SimConfig()

    print("=== Phase 0: Parse ShareGPT ===")
    pairs = parse_sharegpt(max_convos=5000)
    prompts = [p for p, _ in pairs]
    outputs = [o for _, o in pairs]
    print(f"  Parsed {len(pairs)} conversation turns")
    print(f"  Prompt:  mean={np.mean(prompts):.0f}  "
          f"median={np.median(prompts):.0f}  "
          f"p99={np.percentile(prompts, 99):.0f}")
    print(f"  Output:  mean={np.mean(outputs):.0f}  "
          f"median={np.median(outputs):.0f}  "
          f"p99={np.percentile(outputs, 99):.0f}")

    print("\n=== Phase 1: Simulate ===")
    rows  = []
    total = (len(sweep.arrival_rates) *
             len(sweep.workload_types) *
             len(sweep.scheduling))
    done  = 0

    for arrival_rate in sweep.arrival_rates:
        for workload_type in sweep.workload_types:
            for scheduling in sweep.scheduling:
                done += 1

                if workload_type == "sharegpt":
                    requests = generate_sharegpt_workload(
                        pairs, arrival_rate, sim_cfg.duration_s, sweep.seed
                    )
                elif workload_type == "poisson_matched":
                    requests = generate_poisson_matched(
                        pairs, arrival_rate, sim_cfg.duration_s, sweep.seed
                    )
                else:
                    requests = generate_poisson_p50(
                        pairs, arrival_rate, sim_cfg.duration_s, sweep.seed
                    )

                result = simulate(
                    requests, sim_cfg, scheduling,
                    priority_threshold=sweep.priority_threshold,
                )
                result["arrival_rate"] = arrival_rate
                result["workload"]     = workload_type
                result["scheduling"]   = scheduling
                rows.append(result)

                print(
                    f"  [{done}/{total}] {workload_type:<18} {scheduling:<16} "
                    f"arr={arrival_rate} -> "
                    f"TTFT_p99={result['ttft_p99_ms']:.0f}ms  "
                    f"SLO={result['slo_violation_rate']:.3f}"
                )

    df = pd.DataFrame(rows)

    print("\n=== Phase 2: Analysis ===")
    run_analysis(df, pairs)

    print("\nDone.")


if __name__ == "__main__":
    main()
