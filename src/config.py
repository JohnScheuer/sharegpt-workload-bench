from dataclasses import dataclass, field
from typing import List


@dataclass
class SimConfig:
    n_instances:         int     = 8
    prefill_ms_per_tok:  float   = 0.12
    decode_ms_per_tok:   float   = 8.5
    duration_s:          float   = 300.0
    ttft_slo_ms:         float   = 2000.0
    batch_window_ms:     float   = 100.0


@dataclass
class SweepConfig:
    arrival_rates:  List[float] = field(default_factory=lambda: [0.5, 1, 2, 3, 4, 5, 6])
    workload_types: List[str]   = field(default_factory=lambda: [
        "sharegpt", "poisson_matched", "poisson_p50"
    ])
    scheduling:     List[str]   = field(default_factory=lambda: [
        "fcfs", "shortest_first", "longest_first", "priority_short"
    ])
    seed:           int         = 42
    priority_threshold: int     = 64
