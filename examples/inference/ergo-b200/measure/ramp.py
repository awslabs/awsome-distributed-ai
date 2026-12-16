#!/usr/bin/env python3
import argparse
import asyncio
from benchmark import APIS, DEFAULT_RATES, ramp

p = argparse.ArgumentParser(description="Poisson task arrivals; shape B has one call per task, shape A has sequential calls")
p.add_argument("--traffic", required=True)
p.add_argument("--url", required=True)
p.add_argument("--output", required=True)
p.add_argument("--api", choices=APIS, default="sglang",
               help="sglang: SGLang's native /generate; openai: /v1/completions with token-id prompts (vLLM)")
p.add_argument("--served-model-name", help="The model name the server expects in the request (with --api openai)")
p.add_argument("--architecture", choices=["unified", "disaggregated"], required=True)
p.add_argument("--instance-type", required=True)
p.add_argument("--region", required=True)
p.add_argument("--evidence-scope", choices=["mechanism-validation", "production-calibration", "local-mock"], required=True)
p.add_argument("--gpus", type=int, required=True)
p.add_argument("--rates", type=float, nargs="+", default=list(DEFAULT_RATES))
p.add_argument("--duration-s", type=float, default=30)
p.add_argument("--timeout-s", type=float, default=310)
p.add_argument("--ttft-slo-ms", type=float, default=2000)
p.add_argument("--tpot-slo-ms", type=float, default=100)
p.add_argument("--attainment-fraction", type=float, default=0.90)
p.add_argument("--context-length-tokens", type=int, default=32768)
p.add_argument("--max-tasks", type=int, default=2048)
p.add_argument("--max-client-lag-ms", type=float, default=100)
p.add_argument("--stop-failure-fraction", type=float, default=0.25)
p.add_argument("--seed", type=int, default=345)
p.add_argument("--skip-warmup", action="store_true", help="Use only for explicitly labeled cold-start experiments")
if __name__ == "__main__":
    a = p.parse_args()
    if a.api == "openai" and not a.served_model_name:
        p.error("--api openai needs --served-model-name")
    assert a.gpus > 0 and a.duration_s > 0 and a.timeout_s > 0 and all(x > 0 for x in a.rates)
    # Each rate writes <rate:g>-measured.json, so a repeat would replace a measurement of this same ramp.
    if len({f"{x:g}" for x in a.rates}) != len(a.rates):
        p.error("--rates names one rate twice; each rate keeps one result file")
    assert 0 < a.attainment_fraction <= 1 and 0 <= a.stop_failure_fraction <= 1
    asyncio.run(ramp(a))
