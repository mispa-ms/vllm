"""L2 prefetch of the expert weights the FC12 kernel will stream first.

The weights do not depend on the routed tokens, only on which (expert, output
block) tiles the scheduler hands out first, and that is known as soon as the
per-expert sizes are. Until the payload lands the kernel cannot issue a single
MMA, so HBM sits idle for the whole communication latency; warming L2 with the
first claim waves turns that idle time into weight bandwidth.

Weights are K-major, so the A rows of one CTA's 128-row slice of an output
block are one contiguous span per expert, and so is the matching block of the
atom-tiled scale factors. A prefetch never changes what is computed: a wrong or
evicted line only costs bandwidth.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64


@cute.jit
def prefetch_l2_bulk(address: Int64, size: Int32) -> None:
    """``cp.async.bulk.prefetch.L2``: fire-and-forget, size a multiple of 16 bytes."""
    llvm.inline_asm(
        None,
        [address.ir_value(), size.ir_value()],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def prefetch_span(base: Int64, span_bytes: int, lane_idx: Int32, chunk_bytes: int) -> None:
    """Split one contiguous span over the 32 lanes of a warp, ``chunk_bytes`` per prefetch."""
    chunk_count = (span_bytes + chunk_bytes - 1) // chunk_bytes
    rounds = (chunk_count + 31) // 32
    for prefetch_round in cutlass.range_constexpr(rounds):
        chunk = Int32(prefetch_round * 32) + lane_idx
        if chunk < Int32(chunk_count):
            offset = chunk * Int32(chunk_bytes)
            size = Int32(chunk_bytes)
            if cutlass.const_expr(span_bytes % chunk_bytes != 0):
                if chunk == Int32(chunk_count - 1):
                    size = Int32(span_bytes - (chunk_count - 1) * chunk_bytes)
            prefetch_l2_bulk(base + Int64(offset), size)


@cute.jit
def _read_globaltimer_ns() -> Int64:
    return Int64(
        llvm.inline_asm(
            cutlass._mlir.ir.IntegerType.get_signless(64),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=0,
        )
    )


@cute.jit
def prefetch_waves_until_ready(
    base: Int64,
    sf_base: Int64,
    span_bytes: int,
    sf_span_bytes: int,
    lane_idx: Int32,
    chunk_bytes: int,
    num_waves: int,
    wave_stride_bytes: int,
    sf_wave_stride_bytes: int,
    wave_interval_ns: int,
    ready_ptr,
    ready_target: Int32 = Int32(1),
    ready_scope: str = "gpu",
) -> None:
    """Issue weight+SF L2 prefetch in wave-major chunks, polling ``ready_ptr`` between waves."""
    t_start = _read_globaltimer_ns()
    done = Int32(0)
    for wave_idx in cutlass.range_constexpr(num_waves):
        if done == Int32(0):
            if cutlass.const_expr(wave_idx > 0):
                flag = cute.arch.load(ready_ptr, Int32, sem="relaxed", scope=ready_scope)
                if flag == ready_target:
                    done = Int32(1)
            if cutlass.const_expr(wave_idx > 0 and wave_interval_ns > 0):
                if done == Int32(0):
                    target_ns = t_start + Int64(wave_idx * wave_interval_ns)
                    while _read_globaltimer_ns() < target_ns:
                        flag_p = cute.arch.load(ready_ptr, Int32, sem="relaxed", scope=ready_scope)
                        if flag_p == ready_target:
                            done = Int32(1)
                            break
                        llvm.inline_asm(
                            None, [], "nanosleep.u32 64;", "", has_side_effects=True, is_align_stack=False, asm_dialect=0
                        )
            if done == Int32(0):
                prefetch_span(
                    base + Int64(wave_idx * wave_stride_bytes),
                    span_bytes,
                    lane_idx,
                    chunk_bytes,
                )
                if cutlass.const_expr(sf_span_bytes > 0):
                    prefetch_span(
                        sf_base + Int64(wave_idx * sf_wave_stride_bytes),
                        sf_span_bytes,
                        lane_idx,
                        chunk_bytes,
                    )


__all__ = ["prefetch_l2_bulk", "prefetch_span", "prefetch_waves_until_ready"]
