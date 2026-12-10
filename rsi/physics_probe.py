"""Small optional device microprobes; no training, model loading or process kills.

Run inside the configured CUDA/Ascend environment. Report shapes and timing
scope; these are synthetic rates, not workload MFU or link utilization.
"""

import argparse
import statistics
import time

from .search_policy import write


def measure(device, shapes, size_mib=64, repeats=10):
    import torch
    if device.startswith("npu"):
        import torch_npu  # noqa: F401; registers torch.npu
        accelerator = torch.npu
    elif device.startswith("cuda"):
        accelerator = torch.cuda
    else:
        raise ValueError("Only npu/cuda devices supported")
    accelerator.set_device(device)

    def timing(operation):
        for _ in range(3):
            operation()
        accelerator.synchronize()
        times = []
        for _ in range(repeats):
            accelerator.synchronize()
            start = time.perf_counter()
            operation()
            accelerator.synchronize()
            times.append(time.perf_counter()-start)
        return statistics.median(times)

    rows = []
    with torch.inference_mode():
        for m, n, k in shapes:
            if min(m, n, k) < 1 or 2*(m*k+k*n+m*n) > 2**30:
                raise ValueError("GEMM shape invalid or exceeds 1 GiB probe allocation cap")
            a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
            b = torch.randn((k, n), device=device, dtype=torch.bfloat16)
            out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
            seconds = timing(lambda: torch.mm(a, b, out=out))
            rows.append({"shape": [m, n, k], "tflops": 2*m*n*k/seconds/1e12, "seconds": seconds})
            del a, b, out
        size = size_mib*2**20
        host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        a = torch.empty(size, dtype=torch.uint8, device=device)
        b = torch.empty_like(a)
        h2d = timing(lambda: a.copy_(host, non_blocking=True))
        d2h = timing(lambda: host.copy_(a, non_blocking=True))
        hbm = timing(lambda: b.copy_(a))
    return {"device": device, "device_name": accelerator.get_device_name(device),
            "gemm_samples": rows, "h2d_gb_s": size/h2d/1e9, "d2h_gb_s": size/d2h/1e9,
            "hbm_gb_s": 2*size/hbm/1e9, "size_mib": size_mib, "repeats": repeats,
            "scope": "BF16 torch.mm, uint8 device copy counts read+write, pinned host copies; wall time + synchronize",
            "limits": "Synthetic rates; CPU NUMA follows caller binding. No collective or MoE grouped-GEMM claim."}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", required=True)
    cli.add_argument("--shape", action="append", required=True, help="M,N,K; may repeat")
    cli.add_argument("--size-mib", type=int, default=64)
    cli.add_argument("--repeats", type=int, default=10)
    cli.add_argument("--output", required=True)
    args = cli.parse_args()
    if not 1 <= args.size_mib <= 512 or args.repeats < 3:
        cli.error("size-mib must be 1..512 and repeats >=3")
    shapes = [tuple(map(int, shape.split(","))) for shape in args.shape]
    if any(len(s) != 3 for s in shapes):
        cli.error("shape must be M,N,K")
    write(args.output, measure(args.device, shapes, args.size_mib, args.repeats))


if __name__ == "__main__":
    main()
