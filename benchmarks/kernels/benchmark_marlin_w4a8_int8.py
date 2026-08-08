# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness and performance harness for Marlin W4A8-INT8 GEMM.

CUDA 13.4 Developer Preview performance data must not be published, reported,
or compared. Use check mode with the preview; reserve benchmark mode for a
toolchain whose license permits performance reporting.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.utils.benchmark as benchmark

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_quant_int8,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    marlin_quantize,
)
from vllm.scalar_type import scalar_types


@dataclass
class W4A8Case:
    run: Callable[[], torch.Tensor]
    output_ref: torch.Tensor
    uses_ldmatrix_s4: bool


def prepare_case(
    size_m: int,
    size_k: int,
    size_n: int,
    group_size: int,
    dtype: torch.dtype,
) -> W4A8Case:
    a_input = torch.randn((size_m, size_k), dtype=dtype, device="cuda")
    b_weight = torch.randn((size_k, size_n), dtype=dtype, device="cuda")

    w_ref, marlin_q_w, marlin_s, g_idx, sort_indices, _ = marlin_quantize(
        b_weight,
        scalar_types.uint4b8,
        group_size,
        act_order=False,
        input_dtype=torch.int8,
    )
    uses_ldmatrix_s4 = hasattr(
        ops, "marlin_uses_ldmatrix_s4"
    ) and ops.marlin_uses_ldmatrix_s4(marlin_q_w)

    a_input, a_scales = per_token_quant_int8(a_input)
    a_input_ref = a_input.to(a_scales.dtype) * a_scales.view(-1, 1)
    a_input_ref = a_input_ref.to(dtype)

    if group_size != -1:
        scale_max = marlin_s.max()
        a_scales = (a_scales / 4096 * scale_max).float()
        marlin_s = marlin_s / scale_max * 4096
        marlin_s = marlin_s.round().to(torch.int16).view(dtype)

    output = torch.empty((size_m, size_n), dtype=dtype, device="cuda")
    workspace = marlin_make_workspace_new(a_input.device)

    def run() -> torch.Tensor:
        return ops.marlin_gemm(
            a_input,
            output,
            marlin_q_w,
            None,
            marlin_s,
            a_scales,
            None,
            None,
            g_idx,
            sort_indices,
            workspace,
            scalar_types.uint4b8,
            size_m,
            size_n,
            size_k,
            is_k_full=False,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
        )

    return W4A8Case(
        run=run,
        output_ref=torch.matmul(a_input_ref, w_ref),
        uses_ldmatrix_s4=uses_ldmatrix_s4,
    )


def relative_error(output: torch.Tensor, output_ref: torch.Tensor) -> float:
    error = torch.mean(torch.abs(output - output_ref))
    reference = torch.mean(torch.abs(output_ref))
    return (error / reference).item()


def check_case(case: W4A8Case, error_threshold: float) -> float:
    output = case.run()
    torch.accelerator.synchronize()
    error = relative_error(output, case.output_ref)
    if error >= error_threshold:
        raise AssertionError(
            f"relative error {error:.6f} exceeds {error_threshold:.6f}"
        )
    return error


def benchmark_case(case: W4A8Case, min_run_time: float) -> benchmark.Measurement:
    return benchmark.Timer(
        stmt="run()",
        globals={"run": case.run},
        label="Marlin W4A8-INT8 GEMM",
    ).blocked_autorange(min_run_time=min_run_time)


def parse_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported dtype: {name}")


def main(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(args.seed)
    dtype = parse_dtype(args.dtype)
    device_name = torch.cuda.get_device_name()
    capability = torch.cuda.get_device_capability()
    print(f"GPU: {device_name}, capability={capability}")

    for size_m in args.batch_sizes:
        case = prepare_case(
            size_m,
            args.size_k,
            args.size_n,
            args.group_size,
            dtype,
        )
        path = "ldmatrix.s8.s4" if case.uses_ldmatrix_s4 else "legacy"
        if args.require_ldmatrix_s4 and not case.uses_ldmatrix_s4:
            raise RuntimeError("ldmatrix.s8.s4 path is not active")

        error = check_case(case, args.error_threshold)
        print(
            f"CHECK path={path} MKN=({size_m},{args.size_k},{args.size_n}) "
            f"group_size={args.group_size} dtype={args.dtype} "
            f"relative_error={error:.6f}"
        )

        if args.mode == "benchmark":
            measurement = benchmark_case(case, args.min_run_time)
            median_seconds = measurement.median
            tops = 2 * size_m * args.size_n * args.size_k / median_seconds / 1e12
            print(
                f"BENCH path={path} MKN=({size_m},{args.size_k},{args.size_n}) "
                f"median_ms={median_seconds * 1e3:.6f} TOPS={tops:.3f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check or benchmark Marlin W4A8-INT8 GEMM"
    )
    parser.add_argument("--mode", choices=["check", "benchmark"], default="check")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1])
    parser.add_argument("--size-k", type=int, default=1024)
    parser.add_argument("--size-n", type=int, default=1024)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--error-threshold", type=float, default=0.04)
    parser.add_argument("--min-run-time", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--require-ldmatrix-s4", action="store_true")
    main(parser.parse_args())
