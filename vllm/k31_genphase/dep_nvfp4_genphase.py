# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 SM103 Blackwell Gen-Phase MegaMoE wrapper with wsf_e4 and fused TopkReduce+RMSNorm."""

from __future__ import annotations

import os
from vllm.k31_genphase import _environment
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cutlass_dsl import Int32, Int64

from vllm.k31_genphase.support import ceil_div
from vllm.k31_genphase.cutedsl_megamoe.helpers.dsl_helpers import tma_multicast_mask
from vllm.k31_genphase.cutedsl_megamoe.helpers.topk_reduce import TopkReduce
from vllm.k31_genphase.cutedsl_megamoe.helpers.utils import round_up
from vllm.k31_genphase.cutedsl_megamoe.kernel_src.blackwell.custom_mix_cga_helpers import (
    make_executable_tma_atom_or_pair,
)
from vllm.k31_genphase.cutedsl_megamoe.kernel_src.blackwell.inference.genphase import (
    BlockScaledSwapAbFc12MainloopGenSpecialized,
    BlockScaledSwapAbGenphaseMoeKernel,
)
from cutlass._mlir import ir as _mlir_ir_gp
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir_gp, llvm as _llvm_gp
import cutlass.pipeline as _gp_pipeline
from vllm.k31_genphase.cutedsl_megamoe.helpers.dsl_helpers import (
    wait_ready as _gp_wait_ready,
)
from vllm.k31_genphase.cutedsl_megamoe.helpers.flag_batch import (
    make_flag_batch_tracker as _gp_make_flag_batch_tracker,
)
from vllm.k31_genphase.cutedsl_megamoe.helpers.iket_compat import iket as _gp_iket
from vllm.k31_genphase.cutedsl_megamoe.kernel_src.blackwell.inference.genphase.block_scaled_swap_ab_fc12_epilogue import (
    GatedActEpilogueArgs as _GatedActEpilogueArgs,
    QuantImpl as _GenphaseQuantImpl,
    SwapABFc1Epilogue as _SwapABFc1Epilogue,
    SwapABGatedActEpilogue as _SwapABGatedActEpilogue,
)
from vllm.k31_genphase.cutedsl_megamoe.kernel_src.blackwell.inference.genphase.block_scaled_swap_ab_fc12_mainloop_gen_specialized import (
    _bind_tma_issue,
    _with_cache_policy,
)
from vllm.k31_genphase.cutedsl_megamoe.quant_def import QuantKind as _GenphaseQuantKind


@cute.jit
def _st_global_v2_u32(address: Int64, w0: cutlass.Uint32, w1: cutlass.Uint32) -> None:
    """Coalesced 64-bit global store for 2x4 adjacent NVFP4 scale-factor bytes."""
    _llvm_gp.inline_asm(
        None,
        [address.ir_value(), w0.ir_value(), w1.ir_value()],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
    )


class _K31CoalescedSfFc1Epilogue(_SwapABFc1Epilogue):
    """SwapABFc1Epilogue with FC1 scale stores coalesced in shared memory."""

    @cute.jit
    def fc1_quant(
        self,
        work_tile_info,
        two_token,
        topk_scores,
        norm_const,
        intermediate_output_size,
        fc1_output_sf,
        subtile_idx,
        shared_sf_store=None,
        is_shared=None,
    ):
        use_coalesced_sf = (
            self.quant_kind == _GenphaseQuantKind.nvfp4
            and not self.needs_pair_amax_exchange
            and not self._needs_intermediate_guard()
            and not self._needs_sf_padding()
            and shared_sf_store is None
            and not self.two_epilogue_warpgroups
        )
        if cutlass.const_expr(not use_coalesced_sf):
            super().fc1_quant(
                work_tile_info=work_tile_info,
                two_token=two_token,
                topk_scores=topk_scores,
                norm_const=norm_const,
                intermediate_output_size=intermediate_output_size,
                fc1_output_sf=fc1_output_sf,
                subtile_idx=subtile_idx,
                shared_sf_store=shared_sf_store,
                is_shared=is_shared,
            )
            return

        values_per_token = cute.size(two_token[0])
        quant = _GenphaseQuantImpl(self.quant_kind, "regs_in_thread")
        subtile_token_start = work_tile_info.tile_n_idx * self.cta_tile_n + subtile_idx * self._EpilogueTokenTileSize
        smem_stage = self.smem_tensor[None, None, subtile_idx]
        smem_tiled = cute.zipped_divide(smem_stage, (1, values_per_token))
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.fc1_output_dtype,
            num_bits_per_copy=values_per_token * self.fc1_output_dtype.width,
        )

        # 1) topk-weight pre-multiply (Path A) into weighted scratch, both tokens back to back.
        weighted = cute.make_rmem_tensor((2 * values_per_token,), cutlass.Float32)
        for half in cutlass.range_constexpr(2):
            tok = two_token[half]
            base = half * values_per_token
            if cutlass.const_expr(topk_scores is not None):
                topk_pair = (topk_scores[half], topk_scores[half])
                for i in cutlass.range_constexpr(0, values_per_token, 2):
                    w0, w1 = cute.arch.mul_packed_f32x2((tok[i], tok[i + 1]), topk_pair)
                    weighted[base + i] = w0
                    weighted[base + i + 1] = w1
            else:
                for i in cutlass.range_constexpr(0, values_per_token):
                    weighted[base + i] = tok[i]

        # 2) Core block quant -> data_regs + 2 scale bytes per lane.
        data_regs, sf_regs = quant(weighted, norm_const=norm_const, smem_intermediate=None)
        data_by_token = cute.zipped_divide(data_regs, (values_per_token,))

        # 3) Coalesce 4 warps x 2 halves into (32, 8) stride-(12, 1) staging in this
        #    subtile's currently-dead SMEM stage (384 B <= 2048 B), then flush from warp 0.
        sf_smem_f8 = cute.make_tensor(
            cute.recast_ptr(self.staging_pointer, dtype=self.fc1_output_sf_dtype)
            + subtile_idx * Int32(self.fc1_staging_stage_bytes),
            cute.make_layout((32, 8), stride=(12, 1)),
        )
        sf_smem_u32 = cute.make_tensor(
            cute.recast_ptr(self.staging_pointer, dtype=cutlass.Uint32)
            + subtile_idx * Int32(self.fc1_staging_stage_bytes // 4),
            cute.make_layout((32, 2), stride=(3, 1)),
        )
        sf_smem_f8[self.lane_idx, self.warp_idx] = sf_regs[0]
        sf_smem_f8[self.lane_idx, self.warp_idx + Int32(4)] = sf_regs[1]
        self._warpgroup_sync_barrier(self.warpgroup_idx).arrive_and_wait()
        if self.warp_idx == Int32(0):
            _st_global_v2_u32(
                Int64(
                    (
                        fc1_output_sf.iterator
                        + cute.crd2idx(
                            (
                                subtile_token_start + self.lane_idx,
                                work_tile_info.tile_m_idx * Int32(self.cta_tile_m // 2),
                                Int32(0),
                            ),
                            fc1_output_sf.layout,
                        )
                    ).toint()
                ),
                sf_smem_u32[self.lane_idx, Int32(0)],
                sf_smem_u32[self.lane_idx, Int32(1)],
            )
        self._warpgroup_sync_barrier(self.warpgroup_idx).arrive_and_wait()

        # 4) STS the quantized FP4 activations into this subtile's shared output stage.
        for half in cutlass.range_constexpr(2):
            smem_thread_row = smem_tiled[(0, None), (self.lane_idx + 32 * half, self.warp_idx)]
            cute.copy(store_atom, cute.coalesce(data_by_token[None, half]), cute.coalesce(smem_thread_row))


class _K31CoalescedSfGatedActEpilogue(_SwapABGatedActEpilogue):
    """SwapABGatedActEpilogue subclass that instantiates _K31CoalescedSfFc1Epilogue."""

    @cute.jit
    def run(
        self,
        smem_workspace,
        smem_base,
        tmem_ptr,
        acc_pipeline,
        sched_consumer,
        kernel_extension,
        tma_atom_fc1_output,
        fc1_output,
        fc1_output_sf,
        tma_atom_fc2_output,
        fc2_tma_output,
        fc2_output,
        fc1_done_counter,
        tidx,
        token_src_metadata,
        fc2_done_counter,
        fc2_output_sf,
        peer_rank_ptr_mapper,
        optional_epi_args=None,
        shared=None,
        routed_ready_flag=None,
    ):
        if cutlass.const_expr(not smem_workspace.finalized):
            raise RuntimeError("SwapABGatedActEpilogue.run requires a finalized SmemWorkspace.")
        if cutlass.const_expr(optional_epi_args is None):
            optional_epi_args = _GatedActEpilogueArgs(
                fc1_alpha=None, fc2_alpha=None, fc1_norm_const=None, topk_scores=None
            )
        fc1_staging_pointer = smem_workspace.ptr(self.fc1_staging_region, smem_base)
        if cutlass.const_expr(self.fc2_tma_stages > 0):
            fc2_smem_tensor = smem_workspace.tensor(self.fc2_staging_region, smem_base)
        else:
            fc2_smem_tensor = None
        tmem_acc = cute.make_tensor(
            cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32),
            cute.make_layout(self.accumulator_shape, stride=self.accumulator_stride),
        )

        shared_fc1_target = None
        fc2_kwargs = {}
        if cutlass.const_expr(shared is not None):
            shared_fc1_target = _SwapABFc1Epilogue(
                shared.base,
                tidx,
                fc1_staging_pointer,
                shared.kernel_extension,
                shared.tma_atom_fc1_output,
                shared.fc1_output,
                shared.fc1_output_sf,
                shared.fc1_done_counter,
                shared.epi_args,
            )
            shared_fc2_smem_tensor = None
            if cutlass.const_expr(shared.base.fc2_tma_stages > 0):
                shared_fc2_smem_tensor = smem_workspace.tensor(self.shared_fc2_staging_region, smem_base)
            fc2_kwargs = {
                "shared_target": shared.base._make_fc2_epilogue(
                    tidx,
                    shared_fc2_smem_tensor,
                    shared.tma_atom_fc2_output,
                    shared.fc2_tma_output,
                    shared.fc2_output,
                    None,
                    None,
                    None,
                    peer_rank_ptr_mapper,
                    shared.epi_args,
                    tray_base=shared.tray_base,
                    tiles_per_rank=shared.tiles_per_rank,
                )
            }
        fc1_epi = _K31CoalescedSfFc1Epilogue(
            self,
            tidx,
            fc1_staging_pointer,
            kernel_extension,
            tma_atom_fc1_output,
            fc1_output,
            fc1_output_sf,
            fc1_done_counter,
            optional_epi_args,
            shared_target=shared_fc1_target,
        )
        if cutlass.const_expr(optional_epi_args.fc2_bias is not None):
            fc2_kwargs = {**fc2_kwargs, "kernel_extension": kernel_extension}
        fc2_epi = self._make_fc2_epilogue(
            tidx,
            fc2_smem_tensor,
            tma_atom_fc2_output,
            fc2_tma_output,
            fc2_output,
            token_src_metadata,
            fc2_done_counter,
            fc2_output_sf,
            peer_rank_ptr_mapper,
            optional_epi_args,
            **fc2_kwargs,
        )

        acc_consumer_state = _gp_pipeline.make_pipeline_state(
            _gp_pipeline.PipelineUserType.Consumer, self.num_accumulator_pipeline_stages
        )
        if cutlass.const_expr(self.two_epilogue_warpgroups):
            warpgroup_idx = tidx // cutlass.Int32(self._EpilogueWarpCnt * 32)
            wait_only_named_barrier = _gp_pipeline.NamedBarrier(
                barrier_id=self._EpilogueTileEndBarId, num_threads=2 * 32 * self._EpilogueWarpCnt
            )
        else:
            wait_only_named_barrier = self.epilogue_sync_barrier()
        work_tile_info = sched_consumer.consume_work()

        flag_tracker = _gp_make_flag_batch_tracker(
            True,
            flag_address=Int64(0),
            accumulated_flags=cutlass.Int32(0),
            phase=cutlass.Int32(work_tile_info.phase),
            thread_idx=tidx % (self._EpilogueWarpCnt * 32),
        )

        routed_ready = cutlass.Int32(0)
        while work_tile_info.is_valid_tile:
            tmem_acc_current = tmem_acc[None, None, acc_consumer_state.index]
            cur_phase = work_tile_info.phase
            if cutlass.const_expr(routed_ready_flag is not None):
                if routed_ready == cutlass.Int32(0):
                    if (cur_phase == cutlass.Int32(BlockPhase.Linear1)) | (
                        cur_phase == cutlass.Int32(BlockPhase.Linear2)
                    ):
                        _gp_iket.range_push("epilogue.wait_metadata_ready")
                        _gp_wait_ready(routed_ready_flag)
                        _gp_iket.range_pop()
                        routed_ready = cutlass.Int32(1)
            is_fc1 = cur_phase == cutlass.Int32(BlockPhase.Linear1)
            if cutlass.const_expr(shared is not None):
                is_fc1 = is_fc1 | (cur_phase == cutlass.Int32(BlockPhase.SharedLinear1))
            if is_fc1:
                fc1_epi(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_current,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                )
            else:
                fc2_epi(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_current,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                )
            prev_work_tile_info = work_tile_info
            prev_is_fc1 = is_fc1

            acc_consumer_state.advance()

            publish_before_fetch = False
            if cutlass.const_expr(shared is not None):
                publish_before_fetch = cur_phase == cutlass.Int32(BlockPhase.SharedLinear1)
            if publish_before_fetch:
                cute.arch.cp_async_bulk_wait_group(0)
                wait_only_named_barrier.arrive_and_wait()
                if cutlass.const_expr(self.two_epilogue_warpgroups):
                    if warpgroup_idx == cutlass.Int32(0):
                        flag_tracker = fc1_epi.signal_fc1_done(prev_work_tile_info, prev_work_tile_info, flag_tracker)
                        flag_tracker.fire()
                        flag_tracker = flag_tracker.drained()
                else:
                    flag_tracker = fc1_epi.signal_fc1_done(prev_work_tile_info, prev_work_tile_info, flag_tracker)
                    flag_tracker.fire()
                    flag_tracker = flag_tracker.drained()

            work_tile_info = sched_consumer.consume_work()

            if not publish_before_fetch:
                if cutlass.const_expr(self.combine_ll_encoded and not self.token_back_enabled):
                    if prev_is_fc1:
                        cute.arch.cp_async_bulk_wait_group(0)
                    else:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                else:
                    cute.arch.cp_async_bulk_wait_group(0)
                wait_only_named_barrier.arrive_and_wait()
                if cutlass.const_expr(self.two_epilogue_warpgroups):
                    if warpgroup_idx == cutlass.Int32(0):
                        if prev_is_fc1:
                            flag_tracker = fc1_epi.signal_fc1_done(prev_work_tile_info, work_tile_info, flag_tracker)
                        else:
                            flag_tracker = fc2_epi.signal_fc2_done(prev_work_tile_info, work_tile_info, flag_tracker)
                else:
                    if prev_is_fc1:
                        flag_tracker = fc1_epi.signal_fc1_done(prev_work_tile_info, work_tile_info, flag_tracker)
                    else:
                        flag_tracker = fc2_epi.signal_fc2_done(prev_work_tile_info, work_tile_info, flag_tracker)
        flag_tracker.fire()
        if cutlass.const_expr(self.combine_ll_encoded and not self.token_back_enabled):
            cute.arch.cp_async_bulk_wait_group(0)


def _with_cache_policy_dyn(atom: cute.CopyAtom, policy_i64: Int64) -> cute.CopyAtom:
    attr = _mlir_ir_gp.Attribute.parse("#cute_nvgpu.atom_copy_field_tmaload<cache_policy>")
    value = _cute_nvgpu_ir_gp.atom_set_value(atom._trait.value, attr, policy_i64.ir_value())
    return cute.CopyAtom(atom.op, atom._trait.__class__(value))
from vllm.k31_genphase.cutedsl_megamoe.kernel_src.blackwell.inference.genphase.weight_prefetch import (
    prefetch_l2_bulk,
    prefetch_span,
)
from vllm.k31_genphase.cutedsl_megamoe.kernel_src.schedulers.fc12_mapping import (
    BlockPhase,
)
from .dep_nvfp4_megamoe import _store_e4_scales, weight_2d_kw


class _GenphaseE4Mainloop:
    """Wrap Genphase mainloop so TMA-A expands compact 4x wsf_e4 scales into SFA SMEM in registers."""

    def __init__(
        self,
        mainloop: BlockScaledSwapAbFc12MainloopGenSpecialized,
        scale_window: int = 8,
        tile_sf_prefetch: bool = False,
        reread_policy: int = 0,
        pipe_scales: bool = False,
        w2d_kw: int = 0,
    ) -> None:
        self.mainloop = mainloop
        self.scale_window = scale_window
        self.tile_sf_prefetch = tile_sf_prefetch
        self.reread_policy = int(reread_policy)
        self.pipe_scales = pipe_scales
        self.w2d_kw = int(w2d_kw)
        if self.w2d_kw > 0 and mainloop.mma_cta_count != 2:
            raise ValueError(f"2D weight tiling requires 2-CTA MMA, got mma_cta_count={mainloop.mma_cta_count}")
        self._weight_a_only_tx = int(mainloop.a_stage_tma_bytes)

    def __getattr__(self, name: str):
        return getattr(self.mainloop, name)

    @cute.jit
    def prepare_tma_load_params(self, *, fc1_sfa, fc2_sfa, **operands):
        params = self.mainloop.prepare_tma_load_params(fc1_sfa=fc1_sfa, fc2_sfa=fc2_sfa, **operands)

        def words(sf):
            return cute.make_tensor(
                cute.recast_ptr(sf.iterator, dtype=cutlass.Uint32), cute.make_layout(1)
            )

        return (
            params[0],
            params[1],
            words(fc1_sfa),
            None,
            params[4],
            params[5],
            words(fc2_sfa),
            None,
            *params[8:],
        )

    @cute.jit
    def run_tma_a(
        self,
        *,
        fc1_tma_a_tensor: cute.Tensor,
        fc1_tma_a_atom: cute.CopyAtom,
        fc1_tma_sfa_tensor: cute.Tensor,
        fc1_tma_sfa_atom,
        fc2_tma_a_tensor: cute.Tensor,
        fc2_tma_a_atom: cute.CopyAtom,
        fc2_tma_sfa_tensor: cute.Tensor,
        fc2_tma_sfa_atom,
        ab_pipeline,
        ab_pipeline_state,
        sched_consumer,
        kernel_extension,
        trigger_dependents_when_drained: bool = False,
        progress_mbarrier=None,
        weight_bases=None,
        shared_fc1_tma_a_tensor=None,
        shared_fc1_tma_a_atom=None,
        shared_fc1_tma_sfa_tensor=None,
        shared_fc1_tma_sfa_atom=None,
        shared_fc2_tma_a_atom=None,
        shared_fc2_tma_sfa_atom=None,
        shared_kernel_extension=None,
        **unused,
    ) -> None:
        multicast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.use_2cta_instrs):
            multicast_mask = tma_multicast_mask(
                self.cluster_shape_mn, None, self.cta_coord_in_cluster, None, self.use_2cta_instrs, "a"
            )
        a_cta_layout = cute.make_layout(cute.slice_(self.cluster_layout_vmnk, (0, 0, None, 0)).shape)
        fc1_a_exec_atom = make_executable_tma_atom_or_pair(fc1_tma_a_atom)
        fc2_a_exec_atom = make_executable_tma_atom_or_pair(fc2_tma_a_atom)
        if cutlass.const_expr(self.mainloop.heterogeneous_shared):
            shared_fc1_a_exec_atom = make_executable_tma_atom_or_pair(shared_fc1_tma_a_atom)
            shared_fc1_sfa_exec_atom = make_executable_tma_atom_or_pair(shared_fc1_tma_sfa_atom)
            shared_fc2_a_exec_atom = make_executable_tma_atom_or_pair(shared_fc2_tma_a_atom)
            shared_fc2_sfa_exec_atom = make_executable_tma_atom_or_pair(shared_fc2_tma_sfa_atom)

        _epdl: cutlass.Constexpr[int] = int(getattr(self.mainloop, "early_pdl", 0))
        pdl_fired = Int32(0)
        if cutlass.const_expr(trigger_dependents_when_drained and _epdl == 2):
            cute.arch.griddepcontrol_launch_dependents()
            pdl_fired = Int32(1)
        work_tile = sched_consumer.consume_work()
        if cutlass.const_expr(progress_mbarrier is not None):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(progress_mbarrier)
        while work_tile.is_valid_tile:
            phase = work_tile.phase
            if cutlass.const_expr(self.mainloop.heterogeneous_shared):
                if self.mainloop._is_shared_phase(phase):
                    shared_kind = (
                        self.mainloop.shared_tiled_mma,
                        self.mainloop.shared_mma_tiler_mnk,
                        shared_fc1_tma_a_tensor,
                        shared_fc1_tma_a_atom,
                        shared_fc1_tma_sfa_tensor,
                        shared_fc1_tma_sfa_atom,
                        self.mainloop.shared_a_smem_tensor,
                        self.mainloop.shared_sfa_smem_tensor,
                        shared_kernel_extension,
                    )
                    ab_pipeline_state = self.mainloop._issue_tma_a_tile(
                        shared_kind,
                        self.mainloop._select_shared_phase(phase, shared_fc1_a_exec_atom, shared_fc2_a_exec_atom),
                        self.mainloop._select_shared_phase(phase, shared_fc1_sfa_exec_atom, shared_fc2_sfa_exec_atom),
                        a_cta_layout,
                        multicast_mask,
                        work_tile,
                        self.mainloop._phase_k_tile_count(phase),
                        ab_pipeline,
                        ab_pipeline_state,
                        Int32(self.mainloop.shared_weight_tx_count),
                    )
                elif phase == Int32(BlockPhase.Linear1):
                    ab_pipeline_state = self._load_e4_tile(
                        work_tile, fc1_tma_a_tensor, fc1_tma_a_atom, fc1_a_exec_atom,
                        fc1_tma_sfa_tensor, a_cta_layout, multicast_mask,
                        self.intermediate_gateup_size, self.hidden_size,
                        ab_pipeline, ab_pipeline_state, kernel_extension,
                    )
                else:
                    if cutlass.const_expr(trigger_dependents_when_drained and _epdl == 1):
                        if pdl_fired == Int32(0):
                            cute.arch.griddepcontrol_launch_dependents()
                            pdl_fired = Int32(1)
                    ab_pipeline_state = self._load_e4_tile(
                        work_tile, fc2_tma_a_tensor, fc2_tma_a_atom, fc2_a_exec_atom,
                        fc2_tma_sfa_tensor, a_cta_layout, multicast_mask,
                        self.hidden_size, self.intermediate_gateup_size // 2,
                        ab_pipeline, ab_pipeline_state, kernel_extension,
                    )
            elif phase == Int32(BlockPhase.Linear1):
                ab_pipeline_state = self._load_e4_tile(
                    work_tile, fc1_tma_a_tensor, fc1_tma_a_atom, fc1_a_exec_atom,
                    fc1_tma_sfa_tensor, a_cta_layout, multicast_mask,
                    self.intermediate_gateup_size, self.hidden_size,
                    ab_pipeline, ab_pipeline_state, kernel_extension,
                )
            else:
                if cutlass.const_expr(trigger_dependents_when_drained and _epdl == 1):
                    if pdl_fired == Int32(0):
                        cute.arch.griddepcontrol_launch_dependents()
                        pdl_fired = Int32(1)
                ab_pipeline_state = self._load_e4_tile(
                    work_tile, fc2_tma_a_tensor, fc2_tma_a_atom, fc2_a_exec_atom,
                    fc2_tma_sfa_tensor, a_cta_layout, multicast_mask,
                    self.hidden_size, self.intermediate_gateup_size // 2,
                    ab_pipeline, ab_pipeline_state, kernel_extension,
                )
            work_tile = sched_consumer.consume_work()
            if cutlass.const_expr(progress_mbarrier is not None):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(progress_mbarrier)

        if cutlass.const_expr(trigger_dependents_when_drained):
            if cutlass.const_expr(_epdl > 0):
                if pdl_fired == Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()
            else:
                cute.arch.griddepcontrol_launch_dependents()
        ab_pipeline.producer_tail(ab_pipeline_state)

    @cute.jit
    def _load_e4_tile(
        self,
        tile,
        a_tensor,
        a_atom,
        a_exec_atom,
        scales,
        a_cta_layout,
        mask,
        rows: cutlass.Constexpr,
        k: cutlass.Constexpr,
        pipe,
        state,
        extension,
    ):
        weight, _ = extension.get_gmem_tensor("a", a_tensor, tile)
        tile_a = cute.local_tile(
            weight, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
        )
        global_a = self.tiled_mma.get_slice(self.mma_cta_index).partition_A(tile_a)
        smem_a, global_a = cpasync.tma_partition(
            a_atom,
            self.main_vmnk_coord[2],
            a_cta_layout,
            cute.group_modes(self.a_smem_tensor, 0, 3),
            cute.group_modes(global_a, 0, 3),
        )
        local_m = extension.local_tile_m(tile)
        tiles = ceil_div(k, self.mma_tile_k)
        if cutlass.const_expr(self.w2d_kw > 0):
            k_sub = self.w2d_kw // self.mma_tile_k
            m_super_per_pair = tiles // k_sub
            base_m_super = (local_m // Int32(self.mma_cta_count)) * Int32(m_super_per_pair)
        else:
            weight_slice = global_a[(None, local_m // self.mma_cta_count, None, 0)]

        row_blocks, k_blocks = ceil_div(rows, 128), ceil_div(k, 64)
        groups = self.mma_tile_k // 64
        lane = cute.arch.lane_idx()
        tile_word_off = (tile.expert_idx * row_blocks + local_m) * k_blocks * 32
        if cutlass.const_expr(self.tile_sf_prefetch and not self.pipe_scales):
            if lane == Int32(0):
                base_addr = (scales.iterator + tile_word_off).toint()
                prefetch_l2_bulk(Int64(base_addr), Int32(k_blocks * 128))
        src = cute.make_tensor(
            scales.iterator + (tile_word_off + lane),
            cute.make_layout(k_blocks, stride=32),
        )
        stage_words = groups * 128
        dst = cute.recast_ptr(self.sfa_smem_tensor.iterator, dtype=cutlass.Uint32) + lane * 4
        if cutlass.const_expr(self.dynamic_token_tx):
            expected = Int32(self._weight_a_only_tx)
        else:
            expected = Int32(self.ab_pipeline_tx_count_per_producer - self.sfa_stage_tma_bytes)

        if cutlass.const_expr(self.pipe_scales):
            # Refill each consumed register slot one window ahead. K31 has
            # 14 (FC1) or 12 (FC2) full K tiles, with four words per lane.
            packed = cute.make_rmem_tensor((groups, self.scale_window), cutlass.Uint32)
            for j in cutlass.range_constexpr(self.scale_window):
                for g in cutlass.range_constexpr(groups):
                    packed[g, j] = src[j * groups + g]

        for batch in cutlass.range_constexpr(ceil_div(tiles, self.scale_window)):
            first = batch * self.scale_window
            count = min(self.scale_window, tiles - first)
            if cutlass.const_expr(not self.pipe_scales):
                packed = cute.make_rmem_tensor((groups, count), cutlass.Uint32)
                for j in cutlass.range_constexpr(count):
                    for g in cutlass.range_constexpr(groups):
                        index = (first + j) * groups + g
                        word = cutlass.Uint32(0)
                        if cutlass.const_expr(index < k_blocks):
                            if cutlass.const_expr(rows % self.mma_tiler_mnk[0]):
                                if local_m < row_blocks:
                                    word = src[index]
                            else:
                                word = src[index]
                        packed[g, j] = word
            empty_status = pipe.producer_try_acquire(state)
            for j in cutlass.range_constexpr(count):
                pipe.producer_acquire(state, empty_status, expected_tx=expected)
                barrier = pipe.producer_get_barrier(state)
                stage = state.index
                state.advance()
                if cutlass.const_expr(j + 1 < count):
                    empty_status = pipe.producer_try_acquire(state)
                for g in cutlass.range_constexpr(groups):
                    _store_e4_scales(dst + stage * stage_words + g * 128, packed[g, j])
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if cutlass.const_expr(self.w2d_kw > 0):
                    t_idx = first + j
                    src_tile = global_a[
                        (None, base_m_super + Int32(t_idx // k_sub), t_idx % k_sub, 0)
                    ]
                else:
                    src_tile = weight_slice[(None, first + j)]
                if cutlass.const_expr(self.reread_policy == 1):
                    _pol = Int64(0x12F0000000000000)
                    if tile.valid_tokens_in_cta_tile == Int32(self.cta_tile_n):
                        _pol = Int64(0x14F0000000000000)
                    cute.copy(
                        _with_cache_policy_dyn(_bind_tma_issue(a_exec_atom, barrier, mask), _pol),
                        src_tile,
                        smem_a[(None, stage)],
                    )
                else:
                    if cutlass.const_expr(self.reread_policy == 2):
                        _pol2 = Int64(0x12F0000000000000)
                        if tile.valid_tokens_in_cta_tile == Int32(self.cta_tile_n):
                            _pol2 = Int64(0x1000000000000000)
                        cute.copy(
                            _with_cache_policy_dyn(_bind_tma_issue(a_exec_atom, barrier, mask), _pol2),
                            src_tile,
                            smem_a[(None, stage)],
                        )
                    else:
                        cute.copy(
                            _with_cache_policy(
                                _bind_tma_issue(a_exec_atom, barrier, mask), self.weight_cache_policy
                            ),
                            src_tile,
                            smem_a[(None, stage)],
                        )
                if cutlass.const_expr(self.pipe_scales and first + j + self.scale_window < tiles):
                    for g in cutlass.range_constexpr(groups):
                        packed[g, j] = src[(first + j + self.scale_window) * groups + g]
        return state


class K31GenphaseMegaMoEKernel(BlockScaledSwapAbGenphaseMoeKernel):
    """K3.1 Blackwell Gen-Phase MegaMoE with optional wsf_e4 packed scales and fused TopkReduce+RMSNorm."""

    def __init__(
        self,
        problem_desc,
        impl_desc,
        *,
        wsf_e4: bool = False,
        rms_norm: bool = False,
        e4_scale_window: Optional[int] = None,
        e4_tile_pf: bool = False,
        t3b_mcast: bool = False,
        w2d_kw: int = 0,
    ) -> None:
        self._wsf_e4 = bool(wsf_e4)
        self._rms_norm = bool(rms_norm)
        self._t3b_mcast = bool(t3b_mcast)
        self._defer_tr = bool(t3b_mcast and _environment.get("TLLM_K31_L6_SHARED_COL_DEFER_TO_TR", "0").strip() == "1")
        self._w2d_kw = int(w2d_kw)
        self._e4_scale_window = (
            int(e4_scale_window)
            if e4_scale_window is not None
            else int(_environment.get("K31_GENPHASE_E4_SW", "8"))
        )
        self._e4_tile_pf = bool(e4_tile_pf) or (_environment.get("K31_GENPHASE_E4_TILEPF", "0") == "1")
        self._reread_policy = int(_environment.get("TLLM_K31_MEGAMOE_REREAD_POLICY", "0"))
        self._direct_pf = bool(impl_desc.get("k31_direct_pf", False))
        self._pipe_scales = bool(impl_desc.get("k31_pipe_scales", False))
        self._guard_fc2 = bool(impl_desc.get("k31_guard_fc2", False))
        self._fc1_sf64 = bool(impl_desc.get("k31_fc1_sf64", False))
        self._skip_stale_pf = bool(impl_desc.get("k31_skip_stale_pf", False))
        super().__init__(problem_desc, impl_desc)
        if self._fc1_sf64:
            self.epilogue.__class__ = _K31CoalescedSfGatedActEpilogue
        if self._rms_norm:
            if self.reduce_topk_in_kernel:
                raise ValueError("rms_norm requires reduce_topk_in_kernel=False.")
            _w6_trc_raw = _environment.get("TLLM_K31_L6_W6_NEON_TR_CLUSTER", "").strip()
            _tr_c = int(_w6_trc_raw) if _w6_trc_raw not in ("", "0") else int(_environment.get("TLLM_K31_MEGAMOE_TR_CLUSTER", "0"))
            _tr_o = _environment.get("TLLM_K31_MEGAMOE_TR_OUTLIVE", "0").strip() == "1"
            self._tr_cluster = _tr_c
            self._tr_outlive = _tr_o
            if self._t3b_mcast:
                from vllm.k31_genphase.t3b_ep64_tail import (
                    T3BTopkReduceDirectMcast,
                )

                self._topk_reduce = T3BTopkReduceDirectMcast(
                    self.hidden_size,
                    self.topk,
                    num_experts=self.adaptive_route_experts or self.expert_count,
                    rms_cluster=(_tr_c if _tr_c > 0 else 2),
                    outlive_producer=_tr_o,
                    early_pdl=True,
                    use_multicast_push=True,
                    l6_fast=True,
                    wait_producer_before_mcast=bool(self.shared_expert),
                )
            else:
                self._topk_reduce = TopkReduce(
                    self.hidden_size,
                    self.topk,
                    self.combine_format,
                    ll_encoded=True,
                    num_experts=self.adaptive_route_experts or self.expert_count,
                    shared_term=False,
                    outlive_producer=self.shared_expert or _tr_o,
                    rms_norm=True,
                    rms_cluster=(_tr_c if _tr_c > 0 else None),
                )

        if self.cta_tile_n == 64 or self._direct_pf or self._guard_fc2 or self._pipe_scales:
            from vllm.k31_genphase.support import logger

            if self._direct_pf and (self.die_aware != "off" or self.lazy_comm_waits):
                raise ValueError("Direct PF requires die_aware off and eager waits")
            message = (
                f"[K31-L6] {self.name()} engaged acc={self._mainloop.num_accumulator_stages} "
                f"tmem={self._mainloop.num_tmem_alloc_cols}"
            )
            logger.info_once(message, key=message)

    def _build_mainloop_and_smem(self, problem_desc, resolved_impl_desc):
        mainloop, smem = super()._build_mainloop_and_smem(problem_desc, resolved_impl_desc)
        if self._wsf_e4:
            mainloop = _GenphaseE4Mainloop(
                mainloop,
                scale_window=self._e4_scale_window,
                tile_sf_prefetch=self._e4_tile_pf,
                reread_policy=self._reread_policy,
                pipe_scales=self._pipe_scales,
                w2d_kw=self._w2d_kw,
            )
        return mainloop, smem

    @cute.jit
    def _prefetch_first_waves(self, linear_cta_idx: Int32, weight_bases: Tuple[Int64, Int64, Int64, Int64]) -> None:
        if cutlass.const_expr(not self._wsf_e4):
            super()._prefetch_first_waves(linear_cta_idx, weight_bases)
            return
        # Exact mirror of base _prefetch_first_waves with 4x-compact wsf_e4 scale stride!
        hidden = self.hidden_size
        gateup = self.intermediate_gateup_size
        cluster_size = self.cluster_size
        slice_rows = self.cta_tile_m
        unit_rows = slice_rows * cluster_size
        die_aware = self.die_aware != "off"
        entry_rows = gateup // 2 if self.n_split else gateup
        blocks_fc1 = ceil_div(entry_rows, unit_rows)
        token_block = self.cta_tile_n
        row_bytes = hidden * int(self.a_dtype.width) // 8
        expert_bytes = entry_rows * row_bytes
        sf_block_bytes = (128 * round_up(hidden // self.sf_vec_size, 4)) // 4
        sf_expert_bytes = (round_up(entry_rows, 128) // 128) * sf_block_bytes
        unit_bytes = unit_rows * row_bytes + cluster_size * sf_block_bytes
        clusters = self.launch_cluster_count
        prefetch_units = self.l2_prefetch_budget_bytes // unit_bytes
        waves = ceil_div(prefetch_units, clusters)
        scans = 2 if self.expert_half else 1

        lane_idx = cute.arch.lane_idx()
        sizes_by_slot = self.token_comm.scheduler_expert_sizes_tensor(self._device_workspace)
        slot_to_expert = self.token_comm.slot_to_expert_tensor(self._device_workspace)
        part = linear_cta_idx % Int32(cluster_size)
        if cutlass.const_expr(self._direct_pf):
            # sizes_ready publishes descending loads. Fetch each active expert
            # once, including when it spans multiple token blocks. A zero-sized
            # slot may name a padded bucket and must never be dereferenced.
            if cutlass.const_expr(self._skip_stale_pf):
                pf_flag = self._payload_ready_flag()
                md_flag = self._metadata_ready_flag()
                p_done = (
                    cute.arch.load(pf_flag.pointer, pf_flag.pointer.dtype, sem="relaxed", scope=pf_flag.scope)
                    == Int32(pf_flag.target)
                )
                m_done = (
                    cute.arch.load(md_flag.pointer, md_flag.pointer.dtype, sem="relaxed", scope=md_flag.scope)
                    == Int32(md_flag.target)
                )
                already_ready = p_done & m_done
                if not already_ready:
                    for wave in cutlass.range(waves, unroll=1):
                        unit = linear_cta_idx // Int32(cluster_size) + wave * Int32(clusters)
                        slot = unit // Int32(blocks_fc1)
                        if (unit < Int32(prefetch_units)) & (slot < Int32(self.local_expert_count)):
                            if sizes_by_slot[slot] > Int32(0):
                                expert = slot_to_expert[slot]
                                first_row = unit % Int32(blocks_fc1) * Int32(unit_rows) + part * Int32(slice_rows)
                                a = weight_bases[0] + Int64(expert) * Int64(expert_bytes) + Int64(first_row) * Int64(row_bytes)
                                sf = (
                                    weight_bases[1]
                                    + Int64(expert) * Int64(sf_expert_bytes)
                                    + Int64(first_row // Int32(128)) * Int64(sf_block_bytes)
                                )
                                prefetch_span(a, slice_rows * row_bytes, lane_idx, self.l2_prefetch_chunk_bytes)
                                prefetch_span(sf, sf_block_bytes, lane_idx, self.l2_prefetch_chunk_bytes)
            else:
                for wave in cutlass.range(waves, unroll=1):
                    unit = linear_cta_idx // Int32(cluster_size) + wave * Int32(clusters)
                    slot = unit // Int32(blocks_fc1)
                    if (unit < Int32(prefetch_units)) & (slot < Int32(self.local_expert_count)):
                        if sizes_by_slot[slot] > Int32(0):
                            expert = slot_to_expert[slot]
                            first_row = unit % Int32(blocks_fc1) * Int32(unit_rows) + part * Int32(slice_rows)
                            a = weight_bases[0] + Int64(expert) * Int64(expert_bytes) + Int64(first_row) * Int64(row_bytes)
                            sf = (
                                weight_bases[1]
                                + Int64(expert) * Int64(sf_expert_bytes)
                                + Int64(first_row // Int32(128)) * Int64(sf_block_bytes)
                            )
                            prefetch_span(a, slice_rows * row_bytes, lane_idx, self.l2_prefetch_chunk_bytes)
                            prefetch_span(sf, sf_block_bytes, lane_idx, self.l2_prefetch_chunk_bytes)
            return
        slot_chunks = ceil_div(self.local_expert_count, 32)
        chunk_end = cute.make_rmem_tensor((scans * slot_chunks,), Int32)
        chunk_units = cute.make_rmem_tensor((scans * slot_chunks,), Int32)
        chunk_expert = cute.make_rmem_tensor((slot_chunks,), Int32)
        for scan in cutlass.range_constexpr(scans):
            carry = Int32(0)
            for chunk in cutlass.range_constexpr(slot_chunks):
                slot = Int32(chunk * 32) + lane_idx
                units = Int32(0)
                if cutlass.const_expr(scan == 0):
                    chunk_expert[chunk] = Int32(-1)
                if slot < Int32(self.local_expert_count):
                    units = ceil_div(sizes_by_slot[slot], Int32(token_block)) * Int32(blocks_fc1)
                    slot_expert = slot_to_expert[slot]
                    if cutlass.const_expr(scan == 0):
                        chunk_expert[chunk] = slot_expert
                    if cutlass.const_expr(self.expert_half):
                        if (slot_expert * Int32(2)) // Int32(self.local_expert_count) != Int32(scan):
                            units = Int32(0)
                inclusive = units
                for step_log in cutlass.range_constexpr(5):
                    step = Int32(1 << step_log)
                    previous = Int32(cute.arch.shuffle_sync(inclusive, lane_idx - step))
                    if lane_idx >= step:
                        inclusive = inclusive + previous
                chunk_end[scan * slot_chunks + chunk] = carry + inclusive
                chunk_units[scan * slot_chunks + chunk] = units
                carry = carry + Int32(cute.arch.shuffle_sync(inclusive, Int32(31)))

        for wave in cutlass.range_constexpr(waves):
            unit = linear_cta_idx // Int32(cluster_size) + Int32(wave * clusters)
            stream_unit = unit
            stream_die = Int32(0)
            if cutlass.const_expr(die_aware):
                stream_unit = unit >> Int32(1)
                stream_die = unit & Int32(1)
            expert = Int32(-1)
            output_block = Int32(0)
            for scan in cutlass.range_constexpr(scans):
                for chunk in cutlass.range_constexpr(slot_chunks):
                    index = scan * slot_chunks + chunk
                    begin = chunk_end[index] - chunk_units[index]
                    owns = (stream_unit >= begin) & (stream_unit < chunk_end[index])
                    if cutlass.const_expr(scans > 1):
                        owns = owns & (stream_die == Int32(scan))
                    ballot = Int32(cute.arch.vote_ballot_sync(owns))
                    if ballot != Int32(0):
                        owner = Int32(cute.arch.popc((ballot & (-ballot)) - Int32(1)))
                        owner_expert = Int32(cute.arch.shuffle_sync(chunk_expert[chunk], owner))
                        owner_begin = Int32(cute.arch.shuffle_sync(begin, owner))
                        expert = owner_expert
                        output_block = (stream_unit - owner_begin) % Int32(blocks_fc1)
            first_row = output_block * Int32(unit_rows) + part * Int32(slice_rows)
            if expert >= Int32(0) and first_row < Int32(entry_rows) and unit < Int32(prefetch_units):
                entry = expert
                if cutlass.const_expr(self.n_split):
                    entry = stream_die * Int32(self.local_expert_count) + expert
                a_base = weight_bases[0] + Int64(entry) * Int64(expert_bytes) + Int64(first_row) * Int64(row_bytes)
                sf_base = (
                    weight_bases[1]
                    + Int64(entry) * Int64(sf_expert_bytes)
                    + Int64(first_row // Int32(128)) * Int64(sf_block_bytes)
                )
                if cutlass.const_expr(entry_rows % unit_rows == 0):
                    prefetch_span(a_base, slice_rows * row_bytes, lane_idx, self.l2_prefetch_chunk_bytes)
                    prefetch_span(sf_base, sf_block_bytes, lane_idx, self.l2_prefetch_chunk_bytes)
                else:
                    if first_row + Int32(slice_rows) <= Int32(entry_rows):
                        prefetch_span(a_base, slice_rows * row_bytes, lane_idx, self.l2_prefetch_chunk_bytes)
                        prefetch_span(sf_base, sf_block_bytes, lane_idx, self.l2_prefetch_chunk_bytes)

    def name(self) -> str:
        n = super().name()
        if self._wsf_e4:
            n += f"_wsfe4sw{self._e4_scale_window}"
            if self._e4_tile_pf:
                n += "pf"
        if self._rms_norm:
            n += "_rmsnorm"
        if self._t3b_mcast:
            n += "_t3bmcast"
        if getattr(self.token_comm, "helper_2d_poll", False):
            n += "_h2d"
        ex_p = int(getattr(self.token_comm, "peers_per_exchange_cta", 1))
        if ex_p > 1:
            n += f"_ep{ex_p}"
        if int(getattr(self.token_comm, "launch_cluster_width", 2)) != 2:
            n += f"_tcw{int(self.token_comm.launch_cluster_width)}"
        if getattr(self.token_comm, "use_compact_exchange", False):
            n += "_cmp"
        if getattr(self.token_comm, "pusher_stripe_ctas", False):
            n += "_pst"
        if getattr(self.token_comm, "use_par_sort", False):
            n += "_psort"
        if getattr(self.token_comm, "fast_helper", False):
            n += "_fhlp"
        ex_ref = int(getattr(self.token_comm, "ex_refine_ctas", 0))
        if ex_ref > 0:
            n += f"_exr{ex_ref}"
        if getattr(self, "_reread_policy", 0) > 0:
            n += f"_rrp{self._reread_policy}"
        if getattr(self, "_tr_cluster", 0) > 0:
            n += f"_trc{self._tr_cluster}"
        if getattr(self, "_tr_outlive", False):
            n += "_tro"
        if getattr(self.token_comm, "phase_prof", False):
            n += "_pprof"
        if self._direct_pf:
            n += "_l6direct"
        if self._guard_fc2:
            n += "_l6rows"
        if self._pipe_scales:
            n += "_l6e4pipe"
        if getattr(self, "_fc1_sf64", False):
            n += "_t4sf64"
        if getattr(self, "_skip_stale_pf", False):
            n += "_t4skipf"
        if self._w2d_kw > 0:
            n += f"_w2dk{self._w2d_kw}"
        if int(getattr(self.token_comm, "w5_pf_ctas", 0)) > 0:
            n += (
                f"_w5tcpf{int(self.token_comm.w5_pf_ctas)}m{int(self.token_comm.w5_pf_mb)}"
                f"s{int(self.token_comm.w5_pf_sf_all)}h{int(self.token_comm.w5_pf_shared)}"
                f"e{int(self.token_comm.w5_pf_early_exit)}w{int(self.token_comm.w5_pf_warps)}"
                f"c{int(self.token_comm.w5_pf_chunk_bytes) >> 10}"
            )
            if getattr(self.token_comm, "w6_pf_stripe", False):
                n += "_w6str14"
            if int(getattr(self.token_comm, "w6_pf_order", 0)) != 0:
                n += f"_w6ord{int(self.token_comm.w6_pf_order)}"
            if int(getattr(self.token_comm, "w6_pf_poll_mask", -1)) >= 0:
                n += f"_w6pm{int(self.token_comm.w6_pf_poll_mask)}"
        if getattr(self, "_w6_ptx_o3", False):
            n += "_w6o3"
        return n

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_indices: cute.Tensor,
        topk_scores: cute.Tensor,
        fc1_weight: cute.Tensor,
        fc1_weight_sf: cute.Tensor,
        fc2_weight: cute.Tensor,
        fc2_weight_sf: cute.Tensor,
        output_activation: cute.Tensor,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
        fc1_alpha: Optional[cute.Tensor] = None,
        fc2_alpha: Optional[cute.Tensor] = None,
        fc1_norm_const: Optional[cute.Tensor] = None,
        rms_weight: Optional[cute.Tensor] = None,
        rms_eps: Optional[cutlass.Float32] = None,
        t3b_lat_mc: Optional[cutlass.Int64] = None,
        t3b_m_own: Optional[cutlass.Int32] = None,
        t3b_tp_rank: Optional[cutlass.Int32] = None,
        shared_activation: Optional[cute.Tensor] = None,
        shared_activation_sf: Optional[cute.Tensor] = None,
        shared_fc1_weight: Optional[cute.Tensor] = None,
        shared_fc1_weight_sf: Optional[cute.Tensor] = None,
        shared_fc2_weight: Optional[cute.Tensor] = None,
        shared_fc2_weight_sf: Optional[cute.Tensor] = None,
        shared_output: Optional[cute.Tensor] = None,
    ) -> None:
        if cutlass.const_expr(self._wsf_e4):
            fc1_sf_view = cute.make_tensor(
                fc1_weight_sf.iterator,
                cute.make_layout((fc1_weight_sf.shape[0], fc1_weight_sf.shape[1] * 4), stride=(fc1_weight_sf.stride[0], 1)),
            )
            fc2_sf_view = cute.make_tensor(
                fc2_weight_sf.iterator,
                cute.make_layout((fc2_weight_sf.shape[0], fc2_weight_sf.shape[1] * 4), stride=(fc2_weight_sf.stride[0], 1)),
            )
        else:
            fc1_sf_view = fc1_weight_sf
            fc2_sf_view = fc2_weight_sf

        if cutlass.const_expr(not self._rms_norm):
            super().__call__(
                activation,
                activation_sf,
                topk_indices,
                topk_scores,
                fc1_weight,
                fc1_sf_view,
                fc2_weight,
                fc2_sf_view,
                output_activation,
                local_workspace,
                shared_workspace,
                peer_rank_ptr_mapper_host,
                stream,
                fc1_alpha=fc1_alpha,
                fc2_alpha=fc2_alpha,
                fc1_norm_const=fc1_norm_const,
                shared_activation=shared_activation,
                shared_activation_sf=shared_activation_sf,
                shared_fc1_weight=shared_fc1_weight,
                shared_fc1_weight_sf=shared_fc1_weight_sf,
                shared_fc2_weight=shared_fc2_weight,
                shared_fc2_weight_sf=shared_fc2_weight_sf,
                shared_output=shared_output,
            )
            return

        orig_tc = self.token_comm
        if cutlass.const_expr(int(getattr(orig_tc, "w5_pf_ctas", 0)) > 0):
            _fc1_tb = int(self.local_expert_count * self.intermediate_gateup_size * self.hidden_size * int(self.a_dtype.width) // 8)
            _w1_b = min(int(getattr(orig_tc, "w5_pf_mb", 64)) << 20, _fc1_tb)
            _sf1_tb = int(self.local_expert_count * (self.intermediate_gateup_size // 128) * (128 * round_up(self.hidden_size // self.sf_vec_size, 4) // 4)) if self._wsf_e4 else (_fc1_tb // 8)
            _sf2_tb = int(self.local_expert_count * (self.hidden_size // 128) * (128 * round_up((self.intermediate_gateup_size // 2) // self.sf_vec_size, 4) // 4)) if self._wsf_e4 else (_fc1_tb // 16)
            _sh1_p = Int64(shared_fc1_weight.iterator.toint()) if (self.shared_expert and shared_fc1_weight is not None) else Int64(0)
            _sh1_b = Int32(min(32 << 20, int(self.shared_intermediate_gateup_size * self.shared_hidden_size))) if (self.shared_expert and shared_fc1_weight is not None) else Int32(0)
            _sh2_p = Int64(shared_fc2_weight.iterator.toint()) if (self.shared_expert and shared_fc2_weight is not None) else Int64(0)
            _sh2_b = Int32(min(16 << 20, int(self.shared_output_size * (self.shared_intermediate_gateup_size // 2)))) if (self.shared_expert and shared_fc2_weight is not None) else Int32(0)
            _w5_tup = (Int64(fc1_weight.iterator.toint()), Int64(fc1_weight_sf.iterator.toint()), Int64(fc2_weight_sf.iterator.toint()), _sh1_p, _sh2_p, Int32(_w1_b), Int32(_sf1_tb), Int32(_sf2_tb), _sh1_b, _sh2_b)
            class _R4BoundTC:
                def __getattr__(self_tc, a): return getattr(orig_tc, a)
                def launch(self_tc, *la, **lk): return orig_tc.launch(*la, w5_pf_args=_w5_tup, **lk)
            self.token_comm = _R4BoundTC()
        orig_tr = self._topk_reduce

        t3b_mcast_flag = self._t3b_mcast
        defer_tr_flag = self._defer_tr

        class _BoundTopkReduceRms:
            def __call__(self_tr, pre_act, pre_sf, out_act, scores, st, **kw):
                if cutlass.const_expr(t3b_mcast_flag and defer_tr_flag):
                    return
                if cutlass.const_expr(t3b_mcast_flag):
                    orig_tr.launch_direct(
                        pre_act,
                        scores,
                        kw["topk_indices"],
                        rms_weight,
                        rms_eps,
                        t3b_lat_mc,
                        t3b_m_own,
                        t3b_tp_rank,
                        st,
                    )
                else:
                    orig_tr(
                        pre_act,
                        pre_sf,
                        out_act,
                        scores,
                        st,
                        rms_weight=rms_weight,
                        rms_eps=rms_eps,
                        **kw,
                    )

        self._topk_reduce = _BoundTopkReduceRms()
        super().__call__(
            activation,
            activation_sf,
            topk_indices,
            topk_scores,
            fc1_weight,
            fc1_sf_view,
            fc2_weight,
            fc2_sf_view,
            output_activation,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host,
            stream,
            fc1_alpha=fc1_alpha,
            fc2_alpha=fc2_alpha,
            fc1_norm_const=fc1_norm_const,
            shared_activation=shared_activation,
            shared_activation_sf=shared_activation_sf,
            shared_fc1_weight=shared_fc1_weight,
            shared_fc1_weight_sf=shared_fc1_weight_sf,
            shared_fc2_weight=shared_fc2_weight,
            shared_fc2_weight_sf=shared_fc2_weight_sf,
            shared_output=shared_output,
        )
        self._topk_reduce = orig_tr
        self.token_comm = orig_tc

    @cute.jit
    def launch_deferred_t3b_reduce(
        self,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        topk_indices: cute.Tensor,
        topk_scores: cute.Tensor,
        rms_weight: cute.Tensor,
        rms_eps: cutlass.Float32,
        t3b_lat_mc: cutlass.Int64,
        t3b_m_own: cutlass.Int32,
        t3b_tp_rank: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        self._device_workspace.assign_device_members(
            local_workspace, shared_workspace, read_epoch=False
        )
        pre_reduced_activation = self._device_workspace.tensor(
            self.pre_reduced_activation_region
        )
        reduce_scores = None if cutlass.const_expr(self.apply_topk_at_fc1) else topk_scores
        self._device_workspace.remove_device_members()
        self._topk_reduce.launch_direct(
            pre_reduced_activation,
            reduce_scores,
            topk_indices,
            rms_weight,
            rms_eps,
            t3b_lat_mc,
            t3b_m_own,
            t3b_tp_rank,
            stream,
        )


def build_k31_genphase_kernel(
    world_size: int,
    local_experts: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    max_tokens: int,
    situ: tuple[float, float],
    *,
    wsf_e4: bool = False,
    rms_norm: bool = False,
    blind_pf_shifted: bool = False,
    t3b_mcast: bool = False,
    shared_expert: bool = False,
    shared_max_tokens: Optional[int] = None,
    shared_hidden: int = 7168,
    shared_gateup: int = 3072,
    shared_output: int = 7168,
    shared_act_sf_kmajor: bool = False,
) -> K31GenphaseMegaMoEKernel:
    """Construct K3.1 SM103 Blackwell Gen-Phase MegaMoE kernel with proven EP32 GB300 settings."""
    from vllm.k31_genphase.support import _SF_PADDING_BLOCK
    from vllm.k31_genphase.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from vllm.k31_genphase.cutedsl_megamoe.quant_def import CombineFormat, QuantKind
    from vllm.k31_genphase.cutedsl_megamoe.kernel_src.blackwell.inference.genphase import (
        GenphaseTokenComm,
    )

    is_ep64 = world_size >= 56
    t4_master = _environment.get("TLLM_K31_T4_DEP_MEGAMOE_OPT", "0").strip() == "1"
    t4_high_batch = (
        hidden == 3584
        and intermediate == 3072
        and wsf_e4
        and rms_norm
        and ((world_size >= 64 and max_tokens >= 40) or (world_size == 32 and max_tokens >= 64) or (world_size < 32 and max_tokens >= 40))
    )
    t4_tc_opt = t4_high_batch and (
        t4_master or _environment.get("TLLM_K31_T4_DEP_TC_OPT", "0").strip() == "1"
    )
    launch_c = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_LC", "76"))
    if t4_tc_opt:
        # High-batch DEP64/DEP32: safe LC default (EP64=76, EP32=60 to avoid Shared MLP SM contention;
        # override via TLLM_K31_T4_DEP_LC=76 to test full-SM DEP32) + KJ15 transport + decongestion.
        _lc_fallback = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_LC", "76" if is_ep64 else "60")
        launch_c = int(_environment.get("TLLM_K31_T4_DEP_LC", _lc_fallback))
        pushers = int(_environment.get("TLLM_K31_T4_DEP_PUSHERS", "12"))
        sf_pushers = int(_environment.get("TLLM_K31_T4_DEP_SF_PUSHERS", "4"))
        sf_plain = _environment.get("TLLM_K31_L6_GP_SF_PLAIN", "1").strip() == "1"
        early_pub = _environment.get("TLLM_K31_L6_TC_EARLY_PUB", "1").strip() == "1"
        blind_mb = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB", "48"))
        l2pf_mb = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB", "48"))
        blind_max_ctas = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_BLIND_MAX_CTAS", "76"))
        helper_2d = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_HELPER_2D", "1").strip() == "1"
        blind_4w = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_BLIND_4W", "1").strip() == "1"
        par_tail = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_PAR_TAIL", "1").strip() == "1"
        early_cbar = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_EARLY_CBAR", "1").strip() == "1"
    else:
        pushers = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_PUSHERS", "12" if is_ep64 else "6"))
        sf_pushers = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_SF_PUSHERS", "4" if is_ep64 else "2"))
        sf_plain = _environment.get("TLLM_K31_L6_GP_SF_PLAIN", "0").strip() == "1"
        early_pub = _environment.get("TLLM_K31_L6_TC_EARLY_PUB", "0").strip() == "1"
        blind_mb = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB", "96" if is_ep64 else "64"))
        l2pf_mb = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB", "0" if is_ep64 else "32"))
        blind_max_ctas = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_BLIND_MAX_CTAS", "76" if is_ep64 else "0"))
        helper_2d = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_HELPER_2D", "1" if is_ep64 else "0").strip() == "1"
        blind_4w = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_BLIND_4W", "1").strip() == "1"
        par_tail = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_PAR_TAIL", "1").strip() == "1"
        early_cbar = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_EARLY_CBAR", "1").strip() == "1"
    e4_sw = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_E4_SW", "8"))
    other_regs = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_OTHER_REGS", "120"))
    claim_gate = _environment.get("TLLM_K31_MEGAMOE_GENPHASE_CLAIM_GATE", "0").strip() == "1"

    fc1_total_mb = (local_experts * (2 * intermediate) * (hidden // 2)) >> 20
    if blind_mb > fc1_total_mb:
        blind_mb = max(0, (fc1_total_mb // 16) * 16)

    BlockScaledSwapAbFc12MainloopGenSpecialized.native_gather4 = True
    BlockScaledSwapAbFc12MainloopGenSpecialized.dynamic_token_tx = True
    BlockScaledSwapAbFc12MainloopGenSpecialized.weight_cache_policy = 0x12F0000000000000
    BlockScaledSwapAbFc12MainloopGenSpecialized.tile_prefetch_mask = 0
    BlockScaledSwapAbFc12MainloopGenSpecialized.early_pdl = int(_environment.get("MEGA_GENPHASE_EARLY_PDL", "0"))
    BlockScaledSwapAbGenphaseMoeKernel.fast_tail = _environment.get("MEGA_GENPHASE_FAST_TAIL", "0").strip() == "1"
    BlockScaledSwapAbGenphaseMoeKernel.relaxed_cluster_barrier = _environment.get("MEGA_GENPHASE_RELAXED_CBAR", "0").strip() == "1"
    BlockScaledSwapAbGenphaseMoeKernel.late_pf_skip = _environment.get("MEGA_GENPHASE_LATE_PF_SKIP", "0").strip() == "1"
    if "MEGA_GENPHASE_L2PF_MB" in _environment and "TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB" not in _environment:
        l2pf_mb = int(_environment["MEGA_GENPHASE_L2PF_MB"].strip())
    BlockScaledSwapAbGenphaseMoeKernel.l2_prefetch_budget_bytes = l2pf_mb << 20
    BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_bytes = blind_mb << 20
    _attn_pf_on = bool(blind_pf_shifted) and (
        _environment.get("TLLM_K31_MEGAMOE_ATTN_TAIL_PF", "0").strip() == "1"
    )
    _attn_pf_mb = int(_environment.get("TLLM_K31_MEGAMOE_ATTN_TAIL_PF_MB", "64")) if _attn_pf_on else 0
    if _attn_pf_on and "TLLM_K31_MEGAMOE_GENPHASE_BLIND_OFFSET_MB" in _environment:
        blind_off_mb = int(_environment["TLLM_K31_MEGAMOE_GENPHASE_BLIND_OFFSET_MB"])
    else:
        blind_off_mb = _attn_pf_mb
    if _attn_pf_on and "TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB" not in _environment:
        blind_mb = max(0, 96 - blind_off_mb)
    if blind_off_mb + blind_mb > fc1_total_mb:
        blind_mb = max(0, ((fc1_total_mb - blind_off_mb) // 16) * 16)
    BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_bytes = blind_mb << 20
    BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_offset_bytes = max(0, blind_off_mb) << 20
    BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_fc1 = True
    BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_e4_sf = bool(wsf_e4)
    BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_max_ctas = blind_max_ctas
    BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_4warp = blind_4w
    BlockScaledSwapAbGenphaseMoeKernel.parallel_signal_done = par_tail
    BlockScaledSwapAbGenphaseMoeKernel.early_cluster_barrier = early_cbar
    BlockScaledSwapAbGenphaseMoeKernel.prefetch_early = True
    BlockScaledSwapAbGenphaseMoeKernel.other_warp_register_count = other_regs
    _prev_cls_pushers = BlockScaledSwapAbGenphaseMoeKernel.pusher_cta_count
    _prev_cls_sf_pushers = GenphaseTokenComm.sf_pusher_cta_count
    _prev_cls_pusher_stripe = GenphaseTokenComm.pusher_stripe_ctas
    _prev_cls_blind_waves = BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_waves
    _prev_cls_blind_wave_ns = BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_wave_ns
    _prev_cls_other_regs = BlockScaledSwapAbGenphaseMoeKernel.other_warp_register_count
    _prev_cls_tc_v3 = {
        attr: getattr(GenphaseTokenComm, attr)
        for attr in (
            "compact_exchange",
            "par_sort",
            "fast_helper",
            "ex_refine_ctas",
            "late_pdl",
            "no_tail_sync",
            "active_peer_bitscan",
            "ring_rotate_peers",
            "single_pass_exchange",
            "peer_split_pushers",
            "sf_plain_single_publish",
            "sf_plain_early_refine",
            "pushers_first",
            "direct_refine",
            "plain_refine_parts",
            "exch_v3",
            "helper_v3",
            "compact_smem",
            "pusher_overlap",
            "fast_spin",
        )
    }
    GenphaseTokenComm.pdl_first = _environment.get("TRTLLM_ENABLE_PDL", "1").strip() != "0"

    def _env_bool(k31_key: str, mega_key: str, default: bool = False) -> bool:
        if k31_key in _environment:
            return _environment[k31_key].strip() == "1"
        if mega_key in _environment:
            return _environment[mega_key].strip() == "1"
        return default

    def _env_int(k31_key: str, mega_key: str, default: int) -> int:
        if k31_key in _environment and _environment[k31_key].strip():
            return int(_environment[k31_key].strip())
        if mega_key in _environment and _environment[mega_key].strip():
            return int(_environment[mega_key].strip())
        return default

    # Explicit MEGA_GENPHASE_* overrides for TokenComm v3 + BW62 (strictly default-OFF;
    # TLLM_K31_MEGAMOE_GENPHASE_PUSHERS/SF_PUSHERS take precedence).
    if "MEGA_GENPHASE_SF_PLAIN" in _environment and "TLLM_K31_L6_GP_SF_PLAIN" not in _environment:
        sf_plain = _environment["MEGA_GENPHASE_SF_PLAIN"].strip() == "1"
    if "MEGA_GENPHASE_EARLY_PUB" in _environment and "TLLM_K31_L6_TC_EARLY_PUB" not in _environment:
        early_pub = _environment["MEGA_GENPHASE_EARLY_PUB"].strip() == "1"
    if (
        "MEGA_GENPHASE_PUSHERS" in _environment
        and "TLLM_K31_T4_DEP_PUSHERS" not in _environment
        and "TLLM_K31_MEGAMOE_GENPHASE_PUSHERS" not in _environment
    ):
        pushers = int(_environment["MEGA_GENPHASE_PUSHERS"].strip())
    if (
        "MEGA_GENPHASE_SF_PUSHERS" in _environment
        and "TLLM_K31_T4_DEP_SF_PUSHERS" not in _environment
        and "TLLM_K31_MEGAMOE_GENPHASE_SF_PUSHERS" not in _environment
    ):
        sf_pushers = int(_environment["MEGA_GENPHASE_SF_PUSHERS"].strip())
    if "MEGA_GENPHASE_CLAIM_GATE" in _environment and "TLLM_K31_MEGAMOE_GENPHASE_CLAIM_GATE" not in _environment:
        claim_gate = _environment["MEGA_GENPHASE_CLAIM_GATE"].strip() == "1"

    ex_peers_default = "4" if (t4_tc_opt and world_size >= 32) else "1"
    _mega_ex = _environment.get("MEGA_GENPHASE_EXCHANGE_PEERS", "").strip()
    ex_peers = int(
        _environment.get(
            "TLLM_K31_T4_DEP_EX_PEERS",
            _environment.get(
                "TLLM_K31_MEGAMOE_GENPHASE_EXCHANGE_PEERS",
                _mega_ex if _mega_ex else ex_peers_default,
            ),
        )
        if t4_tc_opt
        else _environment.get(
            "TLLM_K31_MEGAMOE_GENPHASE_EXCHANGE_PEERS",
            _mega_ex if _mega_ex else "1",
        )
    )
    tcw_default = "1" if ex_peers > 1 else "2"
    tcw = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_TCW", tcw_default))

    # MR !273 @ 5542002d TokenComm v3 + BW62 knobs (ALL strictly default-OFF)
    v3_late_pdl = _env_bool("TLLM_K31_MR273_TC_LATE_PDL", "MEGA_GENPHASE_TC_LATE_PDL", False)
    v3_nts = _env_bool("TLLM_K31_MR273_NO_TAIL_SYNC", "MEGA_GENPHASE_NO_TAIL_SYNC", False)
    v3_pbs = _env_bool("TLLM_K31_MR273_PEER_BITSCAN", "MEGA_GENPHASE_PEER_BITSCAN", False)
    v3_rrp = _env_bool("TLLM_K31_MR273_RING_ROTATE", "MEGA_GENPHASE_RING_ROTATE", False)
    v3_spex = _env_bool("TLLM_K31_MR273_SINGLE_PASS_EXCH", "MEGA_GENPHASE_SINGLE_PASS_EXCH", False)
    v3_psp = _env_bool("TLLM_K31_MR273_PEER_SPLIT", "MEGA_GENPHASE_PEER_SPLIT", False)
    v3_sfagg = _env_bool("TLLM_K31_MR273_SF_AGG", "MEGA_GENPHASE_SF_AGG", False)
    v3_sfer = _env_bool("TLLM_K31_MR273_SF_EARLY_REFINE", "MEGA_GENPHASE_SF_EARLY_REFINE", False)
    v3_pfirst = _env_bool("TLLM_K31_MR273_PUSHERS_FIRST", "MEGA_GENPHASE_PUSHERS_FIRST", False)
    v3_dr = _env_int("TLLM_K31_MR273_DIRECT_REFINE", "MEGA_GENPHASE_DIRECT_REFINE", 0)
    v3_prp = _env_int("TLLM_K31_MR273_PLAIN_REFINE_PARTS", "MEGA_GENPHASE_PLAIN_REFINE_PARTS", 1)
    v3_exch_v3 = _env_bool("TLLM_K31_MR273_EXCH_V3", "MEGA_GENPHASE_EXCH_V3", False)
    v3_helper_v3 = _env_bool("TLLM_K31_MR273_HELPER_V3", "MEGA_GENPHASE_HELPER_V3", False)
    v3_compact_smem = _env_bool("TLLM_K31_MR273_COMPACT_SMEM", "MEGA_GENPHASE_COMPACT_SMEM", False)
    v3_pusher_overlap = _env_bool("TLLM_K31_MR273_PUSHER_OVERLAP", "MEGA_GENPHASE_PUSHER_OVERLAP", False)
    v3_fast_spin = _env_bool("TLLM_K31_MR273_FAST_SPIN", "MEGA_GENPHASE_FAST_SPIN", False)
    v3_blind_waves = _env_int("TLLM_K31_MR273_BLIND_WAVES", "MEGA_GENPHASE_BLIND_WAVES", 0)
    v3_blind_wave_ns = _env_int("TLLM_K31_MR273_BLIND_WAVE_NS", "MEGA_GENPHASE_BLIND_WAVE_NS", 0)
    v3_epi_wg = _env_int("TLLM_K31_MR273_EPI_WG", "MEGA_GENPHASE_EPI_WG", 1)
    v3_epi_pf_mb_raw = _environment.get(
        "TLLM_K31_MR273_EPI_PF_MB", _environment.get("MEGA_GENPHASE_EPI_PF_MB", "")
    ).strip()
    v3_epi_pf_mb = int(v3_epi_pf_mb_raw) if v3_epi_pf_mb_raw else None
    if v3_epi_wg == 2 and other_regs > 72:
        other_regs = 72
        BlockScaledSwapAbGenphaseMoeKernel.other_warp_register_count = other_regs

    # v3_exch_v3 / v3_helper_v3 prerequisites: compact_exchange & par_sort (& fast_helper for helper_v3)
    v3_compact_ex = _env_bool("TLLM_K31_MEGAMOE_GENPHASE_COMPACT_EXCHANGE", "MEGA_GENPHASE_COMPACT_EXCHANGE", False) or v3_exch_v3 or v3_helper_v3
    v3_par_sort = _env_bool("TLLM_K31_MEGAMOE_GENPHASE_PAR_SORT", "MEGA_GENPHASE_PAR_SORT", False) or v3_exch_v3 or v3_helper_v3
    v3_fast_helper = _env_bool("TLLM_K31_MEGAMOE_FAST_HELPER", "MEGA_GENPHASE_FAST_HELPER", False) or v3_helper_v3
    v3_ex_refine = int(_environment.get("TLLM_K31_MEGAMOE_EX_REFINE", "0"))
    _pusher_stripe = _env_bool("TLLM_K31_MEGAMOE_GENPHASE_PUSHER_STRIPE", "MEGA_GENPHASE_PUSHER_STRIPE", False)

    GenphaseTokenComm.helper_2d_poll = helper_2d
    GenphaseTokenComm.peers_per_exchange_cta = ex_peers
    GenphaseTokenComm.launch_cluster_width = tcw
    GenphaseTokenComm.phase_prof = _environment.get("MEGA_GENPHASE_PHASE_PROF", "0").strip() == "1"
    GenphaseTokenComm.early_payload_publish = early_pub
    if (
        BlockScaledSwapAbGenphaseMoeKernel.fast_tail
        or BlockScaledSwapAbGenphaseMoeKernel.relaxed_cluster_barrier
        or BlockScaledSwapAbGenphaseMoeKernel.late_pf_skip
        or BlockScaledSwapAbFc12MainloopGenSpecialized.early_pdl > 0
        or _environment.get("MEGA_GENPHASE_REDUCE_V2", "0").strip() == "1"
    ):
        from vllm.k31_genphase.support import logger as _k31_c4_logger
        _k31_c4_logger.info_once(
            f"[K31-L6] MR273_c4bb90fb ENGAGED: rv2={_environment.get('MEGA_GENPHASE_REDUCE_V2', '0')} "
            f"rb={_environment.get('MEGA_GENPHASE_REDUCE_BATCH', '0')} "
            f"ftail={int(BlockScaledSwapAbGenphaseMoeKernel.fast_tail)} "
            f"epdl={BlockScaledSwapAbFc12MainloopGenSpecialized.early_pdl} "
            f"rcbar={int(BlockScaledSwapAbGenphaseMoeKernel.relaxed_cluster_barrier)} "
            f"lpfs={int(BlockScaledSwapAbGenphaseMoeKernel.late_pf_skip)} "
            f"l2pf_mb={l2pf_mb} blind_mb={blind_mb} trc={_environment.get('TLLM_K31_MEGAMOE_TR_CLUSTER', '0')}",
            key="k31_l6_mr273_c4bb90fb_engaged",
        )
    if early_pub or sf_plain:
        from vllm.k31_genphase.support import logger as _k31_l6_logger
        _k31_l6_logger.info_once(
            f"[K31-L6] KJ15 engaged: early_pub={int(early_pub)} sf_plain={int(sf_plain)} "
            f"ep={world_size} pushers={pushers} sf_pushers={sf_pushers} lc={launch_c}",
            key="k31_l6_kj15_engaged",
        )

    problem = ProblemDesc(
        dict(
            expert_count=world_size * local_experts,
            intermediate_gateup_size=2 * intermediate,
            hidden_size=hidden,
            quant_kind=QuantKind.nvfp4.value,
            combine_format=CombineFormat.parse("bf16"),
            gate_up_clamp=None,
            situ_beta=situ[0],
            situ_linear_beta=situ[1],
            world_size=world_size,
            topk=top_k,
            topk_index_dtype=cutlass.Int64,
            max_tokens_per_rank=max_tokens,
            apply_topk_at_fc1=False,
            **(
                dict(
                    shared_expert=True,
                    shared_quant_kind=QuantKind.mxfp8_e4m3.value,
                    shared_hidden_size=int(shared_hidden),
                    shared_intermediate_gateup_size=int(shared_gateup),
                    shared_output_size=int(shared_output),
                    shared_max_tokens=int(shared_max_tokens) if shared_max_tokens is not None else int(max_tokens),
                    shared_act_sf_kmajor=bool(shared_act_sf_kmajor),
                )
                if shared_expert
                else {}
            ),
        )
    )
    # Restrict specialization to small K31 E4 + RMS decode kernels (widened under default-OFF T4 switches).
    eligible = (
        local_experts in ((14, 15, 16, 19) if shared_expert else (14, 15, 16))
        and hidden == 3584 and intermediate == 3072
        and max_tokens <= 32 and wsf_e4 and rms_norm
    )
    t4_wide_eligible = (
        local_experts in (14, 15, 16, 28, 29, 30, 32)
        and hidden == 3584
        and intermediate == 3072
        and max_tokens <= 160
        and wsf_e4
        and rms_norm
    )
    t4_wide_pipe = t4_wide_eligible and (
        t4_master or _environment.get("TLLM_K31_T4_GP_WIDE_PIPE", "0").strip() == "1"
    )
    t4_fc1_sf64 = t4_wide_eligible and (
        t4_master or _environment.get("TLLM_K31_T4_GP_FC1_SF64", "0").strip() == "1"
    )
    t4_skip_stale_pf = t4_wide_eligible and (
        _environment.get("TLLM_K31_T4_GP_SKIP_STALE_PF", "0").strip() == "1"
    )
    t4_n256 = t4_wide_eligible and max_tokens >= 40 and (
        _environment.get("TLLM_K31_T4_GP_N256", "0").strip() == "1"
    )
    master = _environment.get("TLLM_K31_L6_EP64_GP_OPT", "0") == "1"

    def enabled(flag: str) -> bool:
        return eligible and (master or _environment.get(f"TLLM_K31_L6_GP_{flag}", "0") == "1")

    n64 = enabled("N64")
    guard = enabled("FC2_STSM")
    # Opt in only on the measured owner bucket. Keep the original broad
    # switches independent, including their existing fallback behavior.
    scoped_gp8 = (
        eligible and world_size == 64 and local_experts == 14 and top_k == 16
        and max_tokens == 8 and e4_sw == 8 and l2pf_mb == 48
        and not (master or n64 or guard or blind_pf_shifted)
        and _environment.get("TLLM_K31_ASTRA_GP8", "0") == "1"
    )
    pipe = scoped_gp8 or ((enabled("E4_PIPE") or t4_wide_pipe) and e4_sw == 8)
    direct = l2pf_mb > 0 and (pipe or enabled("DIRECT") or t4_wide_pipe)
    mma_n = 256 if t4_n256 else (64 if n64 else 128)

    l6_dl_raw = int(_environment.get("TLLM_K31_L6_GP_DECODE_LEAD", "0").strip() or "0")
    l6_decode_lead = l6_dl_raw if (l6_dl_raw > 0 and max_tokens >= 40) else None
    l6_fb1_raw = int(_environment.get("TLLM_K31_L6_GP_EPI_FB1", "2").strip() or "2")
    l6_fb1 = l6_fb1_raw if (l6_decode_lead is not None or l6_fb1_raw != 2) else 2
    l6_cg_env = _environment.get("TLLM_K31_L6_GP_CLAIM_GATE", "").strip()
    l6_claim_gate = (True if l6_cg_env == "1" else (False if l6_cg_env == "0" else claim_gate))

    impl = ImplDesc(
        dict(
            mma_instruction_mnk=(256, mma_n, QuantKind.nvfp4.instruction_k("1x")),
            mma_tiler_mnk=(256, mma_n, 256),
            k31_guard_fc2=guard,
            k31_direct_pf=direct,
            k31_pipe_scales=pipe,
            k31_fc1_sf64=t4_fc1_sf64,
            k31_skip_stale_pf=t4_skip_stale_pf,
            cluster_shape_mn=(2, 1),
            use_2cta_instrs=True,
            schedule_policy=("decode", l6_decode_lead),
            token_padding_block=64,
            sf_padding_block=_SF_PADDING_BLOCK,
            work_id_mode="atomic_counter",
            fc2_use_bulk=True,
            epi_flag_batches=(l6_fb1, 4),
            fc2_tma_stages=1,
            launch_cluster_count=launch_c,
            reduce_topk_in_kernel=False,
            claim_gate_on_tma_a=l6_claim_gate,
            sf_plain_transport=sf_plain,
            **({"shared_l2_position": "early"} if shared_expert else {}),
            **({'epilogue_warpgroups': v3_epi_wg} if v3_epi_wg == 2 else {}),
            **({'epilogue_entry_prefetch_mb': v3_epi_pf_mb} if v3_epi_pf_mb is not None else {}),
        )
    )
    _prev_sf_in_acc = _environment.get("MEGA_TMEM_SF_IN_ACC")
    if t4_n256:
        _environment["MEGA_TMEM_SF_IN_ACC"] = "1"
    try:
        BlockScaledSwapAbGenphaseMoeKernel.pusher_cta_count = pushers
        BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_waves = v3_blind_waves
        BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_wave_ns = v3_blind_wave_ns
        GenphaseTokenComm.sf_pusher_cta_count = sf_pushers
        GenphaseTokenComm.pusher_stripe_ctas = _pusher_stripe
        GenphaseTokenComm.compact_exchange = v3_compact_ex
        GenphaseTokenComm.par_sort = v3_par_sort
        GenphaseTokenComm.fast_helper = v3_fast_helper
        GenphaseTokenComm.ex_refine_ctas = v3_ex_refine
        GenphaseTokenComm.late_pdl = v3_late_pdl
        GenphaseTokenComm.no_tail_sync = v3_nts
        GenphaseTokenComm.active_peer_bitscan = v3_pbs
        GenphaseTokenComm.ring_rotate_peers = v3_rrp
        GenphaseTokenComm.single_pass_exchange = v3_spex
        GenphaseTokenComm.peer_split_pushers = v3_psp
        GenphaseTokenComm.sf_plain_single_publish = bool(v3_sfagg and sf_plain)
        GenphaseTokenComm.sf_plain_early_refine = bool(v3_sfer and sf_plain)
        GenphaseTokenComm.pushers_first = v3_pfirst
        GenphaseTokenComm.direct_refine = v3_dr
        GenphaseTokenComm.plain_refine_parts = v3_prp
        GenphaseTokenComm.exch_v3 = v3_exch_v3
        GenphaseTokenComm.helper_v3 = v3_helper_v3
        GenphaseTokenComm.compact_smem = v3_compact_smem
        GenphaseTokenComm.pusher_overlap = v3_pusher_overlap
        GenphaseTokenComm.fast_spin = v3_fast_spin
        kernel = K31GenphaseMegaMoEKernel(
            problem,
            impl,
            wsf_e4=wsf_e4,
            rms_norm=rms_norm,
            e4_scale_window=e4_sw,
            e4_tile_pf=not pipe,
            t3b_mcast=t3b_mcast,
            w2d_kw=weight_2d_kw(hidden, intermediate, wsf_e4=wsf_e4),
        )
    finally:
        BlockScaledSwapAbGenphaseMoeKernel.pusher_cta_count = _prev_cls_pushers
        BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_waves = _prev_cls_blind_waves
        BlockScaledSwapAbGenphaseMoeKernel.blind_prefetch_wave_ns = _prev_cls_blind_wave_ns
        BlockScaledSwapAbGenphaseMoeKernel.other_warp_register_count = _prev_cls_other_regs
        GenphaseTokenComm.sf_pusher_cta_count = _prev_cls_sf_pushers
        GenphaseTokenComm.pusher_stripe_ctas = _prev_cls_pusher_stripe
        for _k_tc, _v_tc in _prev_cls_tc_v3.items():
            setattr(GenphaseTokenComm, _k_tc, _v_tc)
        if t4_n256:
            if _prev_sf_in_acc is None:
                _environment.pop("MEGA_TMEM_SF_IN_ACC", None)
            else:
                _environment["MEGA_TMEM_SF_IN_ACC"] = _prev_sf_in_acc
    if t4_tc_opt or t4_wide_pipe or t4_fc1_sf64 or t4_skip_stale_pf or t4_n256:
        from vllm.k31_genphase.support import logger as _k31_t4_logger

        _k31_t4_logger.info_once(
            f"[K31-T4] engaged ep={world_size} le={local_experts} M={max_tokens} "
            f"lc={launch_c} ex_peers={ex_peers} pushers={pushers} sf_pushers={sf_pushers} "
            f"sf_plain={int(sf_plain)} early_pub={int(early_pub)} pipe={int(pipe)} "
            f"direct={int(direct)} sf64={int(t4_fc1_sf64)} skipf={int(t4_skip_stale_pf)} N={mma_n}",
            key=f"k31_t4_engaged_{world_size}_{local_experts}_{max_tokens}_{mma_n}",
        )
    if l6_decode_lead is not None or l6_fb1 != 2 or l6_cg_env in ("0", "1"):
        from vllm.k31_genphase.support import logger as _k31_l6p1_logger

        _k31_l6p1_logger.info_once(
            f"[K31-L6-P1] engaged ep={world_size} le={local_experts} M={max_tokens} "
            f"lc={launch_c} N={mma_n} dl={l6_decode_lead} fb1={l6_fb1} cg={int(l6_claim_gate)} "
            f"bl={blind_mb} l2pf={l2pf_mb}",
            key=f"k31_l6_p1_{world_size}_{local_experts}_{max_tokens}_{mma_n}_{l6_decode_lead}",
        )
    if scoped_gp8:
        from vllm.k31_genphase.support import logger

        logger.info_once(
            f"[ASTRA-GP8] built EP64 bucket=8 direct={int(direct)} pipe={int(pipe)} N={mma_n}",
            key="astra_gp8_ep64_build",
        )
    elif (
        _environment.get("TLLM_K31_ASTRA_GP8", "0") == "1"
        and world_size == 64
        and max_tokens == 8
    ):
        from vllm.k31_genphase.support import logger

        logger.warning_once(
            f"[ASTRA-GP8] SKIPPED on EP64 bucket=8 (eligible={eligible}, local_experts={local_experts}, "
            f"l2pf_mb={l2pf_mb}, blind_pf_shifted={blind_pf_shifted}, e4_sw={e4_sw}, master={master})",
            key="astra_gp8_ep64_skipped",
        )
    kernel.other_warp_register_count = other_regs
    kernel.blind_prefetch_bytes = blind_mb << 20
    kernel.blind_prefetch_offset_bytes = max(0, blind_off_mb) << 20
    kernel.l2_prefetch_budget_bytes = l2pf_mb << 20
    kernel.blind_prefetch_max_ctas = blind_max_ctas
    kernel.blind_prefetch_4warp = blind_4w
    kernel.parallel_signal_done = par_tail
    kernel.early_cluster_barrier = early_cbar
    kernel.pusher_cta_count = pushers
    kernel.token_comm.sf_pusher_cta_count = sf_pushers
    kernel.token_comm.pusher_stripe_ctas = _pusher_stripe
    kernel.token_comm.helper_2d_poll = helper_2d
    kernel.token_comm.peers_per_exchange_cta = ex_peers
    kernel.token_comm.launch_cluster_width = tcw
    kernel.token_comm.early_payload_publish = early_pub
    kernel.blind_prefetch_waves = v3_blind_waves
    kernel.blind_prefetch_wave_ns = v3_blind_wave_ns
    kernel.token_comm.compact_exchange = v3_compact_ex
    kernel.token_comm.par_sort = v3_par_sort
    kernel.token_comm.fast_helper = v3_fast_helper
    kernel.token_comm.ex_refine_ctas = v3_ex_refine
    kernel.token_comm.late_pdl = v3_late_pdl
    kernel.token_comm.no_tail_sync = v3_nts
    kernel.token_comm.active_peer_bitscan = v3_pbs
    kernel.token_comm.ring_rotate_peers = v3_rrp
    kernel.token_comm.single_pass_exchange = v3_spex
    kernel.token_comm.peer_split_pushers = v3_psp
    kernel.token_comm.sf_plain_single_publish = bool(v3_sfagg and sf_plain)
    kernel.token_comm.sf_plain_early_refine = bool(v3_sfer and sf_plain)
    kernel.token_comm.pushers_first = v3_pfirst
    kernel.token_comm.direct_refine = v3_dr
    kernel.token_comm.plain_refine_parts = v3_prp
    kernel.token_comm.exch_v3 = v3_exch_v3
    kernel.token_comm.helper_v3 = v3_helper_v3
    kernel.token_comm.compact_smem = v3_compact_smem
    kernel.token_comm.pusher_overlap = v3_pusher_overlap
    kernel.token_comm.fast_spin = v3_fast_spin
    _w5c = int(_environment.get("TLLM_K31_L6_W5_TC_PF_CTAS", "0").strip() or "0")
    if _w5c > 0:
        kernel.token_comm.w5_pf_ctas = _w5c
        kernel.token_comm.w5_pf_mb = int(_environment.get("TLLM_K31_L6_W5_TC_PF_MB", "64").strip() or "64")
        kernel.token_comm.w5_pf_sf_all = _environment.get("TLLM_K31_L6_W5_TC_PF_SF_ALL", "1").strip() == "1"
        kernel.token_comm.w5_pf_shared = int(_environment.get("TLLM_K31_L6_W5_TC_PF_SHARED", "1").strip() or "1")
        kernel.token_comm.w5_pf_early_exit = _environment.get("TLLM_K31_L6_W5_TC_PF_EE", "1").strip() == "1"
        kernel.token_comm.w5_pf_wave_chunks = int(_environment.get("TLLM_K31_L6_W5_TC_PF_WC", "4").strip() or "4")
        kernel.token_comm.w5_pf_warps = int(_environment.get("TLLM_K31_L6_W5_TC_PF_WARPS", "1").strip() or "1")
        _w5_ck = int(_environment.get("TLLM_K31_L6_W5_TC_PF_CHUNK_KB", "64").strip() or "64") << 10
        kernel.token_comm.w5_pf_chunk_bytes = _w5_ck
        kernel.token_comm.w6_pf_stripe = (
            _environment.get("TLLM_K31_L6_W6_NEON_TC_PF_STRIPE", "0").strip() == "1"
            and intermediate == 3072 and hidden == 3584 and _w5_ck == 65536
        )
        kernel.token_comm.w6_pf_order = int(_environment.get("TLLM_K31_L6_W6_NEON_TC_PF_ORDER", "0").strip() or "0")
        _w6_pm_r = _environment.get("TLLM_K31_L6_W6_NEON_TC_PF_POLL_MASK", "").strip()
        kernel.token_comm.w6_pf_poll_mask = int(_w6_pm_r) if _w6_pm_r != "" else -1
    kernel._w6_ptx_o3 = _environment.get("TLLM_K31_L6_W6_NEON_PTX_O3", "0").strip() == "1"
    if any((
        v3_late_pdl, v3_nts, v3_pbs, v3_rrp, v3_spex, v3_psp, v3_sfagg, v3_sfer,
        v3_pfirst, v3_dr, v3_prp > 1, v3_exch_v3, v3_helper_v3, v3_compact_smem,
        v3_pusher_overlap, v3_fast_spin, v3_blind_waves > 1, v3_epi_wg == 2, v3_epi_pf_mb is not None,
    )):
        from vllm.k31_genphase.support import logger as _k31_v3_logger
        _k31_v3_logger.info_once(
            f"[K31-MR273-V3] engaged ep={world_size} le={local_experts} M={max_tokens} "
            f"lc={launch_c} exp={ex_peers} dr={kernel.token_comm.direct_refine_mode} prp={kernel.token_comm.refine_parts_per_block} "
            f"exv3={int(kernel.token_comm.use_exch_v3)} hv3={int(kernel.token_comm.use_helper_v3)} "
            f"csmem={int(kernel.token_comm.use_compact_smem)} povl={int(v3_pusher_overlap)} fspin={int(v3_fast_spin)} "
            f"nts={int(kernel.token_comm.ready_counters_never_reset)} sfagg={int(kernel.token_comm.sf_plain_single_publish)} "
            f"psp={int(v3_psp)} lpdl={int(v3_late_pdl)} bw={v3_blind_waves}x{v3_blind_wave_ns}ns cg={int(l6_claim_gate)}",
            key=f"k31_mr273_v3_{world_size}_{local_experts}_{max_tokens}_{kernel.name()}",
        )
    return kernel
