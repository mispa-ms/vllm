# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verbatim W19-H DSMEM helpers from tekit overlay 4cbca423."""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Float32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

@dsl_user_op
def _map_shared_rank(
    smem_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> "Int32":
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: "cute.Pointer",
    mbar_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0

#: Named barrier of the four epilogue warps (0 is the CTA barrier).
_EPILOG_BARRIER_ID = 3

_MBAR_WAIT_LABEL_ID = [0]


@dsl_user_op
def _mbarrier_test_wait_cta(
    mbar_ptr: "cute.Pointer",
    phase,
    *,
    loc=None,
    ip=None,
) -> None:
    """Spin on ``mbarrier.test_wait`` (CTA acquire) until ``mbar_ptr`` completes ``phase``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"PUSH_GEMM_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1;\n\t"
        f"@!p bra {label};\n\t}}",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_u32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import vector

    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    packed = vector.from_elements(
        ir.VectorType.get([4], T.i32()),
        [llvm.extractvalue(T.i32(), out, [i]) for i in range(4)],
    )
    return cute.TensorSSA(packed, 4, cutlass.Uint32)


@dsl_user_op
def _load_shared_f32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    """Four FP32 values from one 16-byte shared-memory vector."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), out, [i])) for i in range(4)]
