import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Request:
    request_id:   int
    arrival_time: float
    prompt_len:   int
    output_len:   int


def generate_sharegpt_workload(
    pairs:        List[Tuple[int, int]],
    arrival_rate: float,
    duration_s:   float,
    seed:         int = 42,
) -> List[Request]:
    """Real ShareGPT length distribution, random sampling."""
    rng  = np.random.default_rng(seed)
    reqs = []
    t    = 0.0
    idxs = rng.integers(0, len(pairs), size=100000)
    ptr  = 0

    while t < duration_s:
        inter = rng.exponential(1.0 / arrival_rate)
        t += inter
        if t >= duration_s:
            break

        p_tok, o_tok = pairs[idxs[ptr % len(idxs)]]
        ptr += 1

        reqs.append(Request(
            request_id=len(reqs),
            arrival_time=t,
            prompt_len=p_tok,
            output_len=o_tok,
        ))

    return reqs


def generate_poisson_matched(
    pairs:        List[Tuple[int, int]],
    arrival_rate: float,
    duration_s:   float,
    seed:         int = 42,
) -> List[Request]:
    """
    Poisson with normal distribution around ShareGPT mean.
    This is what most synthetic benchmarks use.
    """
    rng = np.random.default_rng(seed)

    p_mean = float(np.mean([p for p, _ in pairs]))
    o_mean = float(np.mean([o for _, o in pairs]))

    reqs = []
    t    = 0.0

    while t < duration_s:
        inter = rng.exponential(1.0 / arrival_rate)
        t += inter
        if t >= duration_s:
            break

        p_tok = max(4, int(rng.normal(p_mean, p_mean * 0.2)))
        o_tok = max(4, int(rng.normal(o_mean, o_mean * 0.2)))

        reqs.append(Request(
            request_id=len(reqs),
            arrival_time=t,
            prompt_len=p_tok,
            output_len=o_tok,
        ))

    return reqs


def generate_poisson_p50(
    pairs:        List[Tuple[int, int]],
    arrival_rate: float,
    duration_s:   float,
    seed:         int = 42,
) -> List[Request]:
    """
    Poisson with distribution around ShareGPT median (not mean).
    Simulates what a benchmark using median would look like.
    """
    rng = np.random.default_rng(seed)

    p_med = float(np.median([p for p, _ in pairs]))
    o_med = float(np.median([o for _, o in pairs]))

    reqs = []
    t    = 0.0

    while t < duration_s:
        inter = rng.exponential(1.0 / arrival_rate)
        t += inter
        if t >= duration_s:
            break

        p_tok = max(4, int(rng.normal(p_med, p_med * 0.3)))
        o_tok = max(4, int(rng.normal(o_med, o_med * 0.3)))

        reqs.append(Request(
            request_id=len(reqs),
            arrival_time=t,
            prompt_len=p_tok,
            output_len=o_tok,
        ))

    return reqs
