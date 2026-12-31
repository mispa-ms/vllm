"""Hybrid TP8 DCP8 adapter (EP32, EP48, EP56, EP64). One owner-local bucket per graph width,
shared by all 92 layers."""
from types import SimpleNamespace

import torch
from vllm import envs
from . import FUSED_CAP
from . import dep_nvfp4_megamoe as api
from .routed import Routed


class OwnerPath:
    def __init__(self, m, ws, unit, eplb):
        self.m = m
        self.eplb = eplb
        self.unit = unit
        act=m.experts.activation
        if (act.name,act.alpha,act.beta) != ("situ",4.0,25.0):
            raise RuntimeError("unsupported activation")
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        if not isinstance(m.routed_expert_up_proj.quant_method, UnquantizedLinearMethod):
            raise RuntimeError("requires BF16 up projection")
        norm=m.routed_expert_norm
        self.gamma=norm.weight
        self.eps=norm.variance_epsilon
        if self.gamma.dtype != torch.bfloat16 or self.gamma.shape != (3584,):
            raise RuntimeError("unsupported routed RMSNorm")
        if (m.num_expert_group, m.topk_group, m.routed_scaling_factor, m.moe_router_activation_func) != (
            1, 1, 1.0, "sigmoid") or not m.moe_renormalize or m.experts.top_k != 16:
            raise RuntimeError("unsupported router")
        self.routed = Routed(m.experts, ws, api)

    def __call__(self, x, *, after_gp, shared_input=None):
        from . import helix_head_dsmem_push_gemm as h
        lane=self.lanes[x.shape[0]]
        b,ring=lane.bucket,lane.ring
        cap=b.max_tokens
        assert x.shape==(8*cap,7168) and x.dtype==torch.bfloat16 and x.is_contiguous()
        fused=None if self.shared is None else self.shared.args(x,shared_input)
        lane.head.run_head_dsmem_push(x.detach(),self.w576,lane.dummy,ring,lane.tactic,use_pdl=True,pdl_in_epilog=lane.epi)
        if fused is not None:
            from . import owner16
            owner16.run(ring,self.bias,b)
        else:
            h.run_zero_p1_stage_4w(ring,self.bias,1.0,b,x.shape[0],row_offset=ring.rank*cap,early_pdl=True,
                eplb_state=self.m.experts.eplb_state if self.eplb else None)
        return api.run_bucket(self.routed.ws,b,**self.routed.weights,
            weight_cache=self.routed.cache,num_tokens=cap,
            rms_weight=self.gamma,rms_eps=self.eps,
            t3b_lat_mc=lane.tail._lat_mc[self.slot],t3b_tp_rank=lane.tail.tp_rank,post_genphase_cb=after_gp,
            shared_fused_args=fused)


def _check_fused(bucket):
    """Every part of the fused path is on in the compiled kernel. The builder drops a
    part it does not support, which would only show as a slower step."""
    kernel = bucket.cute_views["fused_kernel"]
    comm, reduce = kernel.token_comm, kernel._topk_reduce
    parts = dict(
        exchange=comm.use_exch_v3, helper=comm.use_helper_v3, refine=comm.use_direct_refine,
        prefetch=comm.w5_pf_ctas == 16, stripe=comm.w6_pf_stripe,
        shared=kernel.shared_expert, slots=bucket.shared_col_buf is not None,
        claim_gate=kernel.claim_gate_on_tma_a, scale_pipe=kernel._pipe_scales,
        release=kernel._mainloop.early_pdl == 1, tail=kernel.fast_tail,
        reduce=reduce.ll_reduce_v2 and reduce.post_zero and reduce.tr_pdl_mode == "any_entry",
        ptxas=kernel._w6_ptx_o3,
    )
    if missing := [name for name, on in parts.items() if not on]:
        raise RuntimeError(f"VLLM_K31_HYB_GP_FUSED: missing {missing}")


@torch.no_grad()
def bind(runtime, modules, pc, rings):
    """`rings`: the rows of each full graph, ascending, and its router push ring. No
    buffer is shared between widths, so each keeps its own replay order."""
    from vllm.distributed import get_ep_group
    ep = get_ep_group()
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.hybrid import _GP_LAYOUTS, _gp_dynamic, _gp_static
    if pc is None or (runtime.tp,runtime.dcp,len(modules)) != (8,8,92) or (
        runtime.q not in (6,8)) or (
        pc.data_parallel_size not in _GP_LAYOUTS or ep.world_size != 8*pc.data_parallel_size):
        raise RuntimeError("expected hybrid EP32, EP48, EP56 or EP64 TP8 DCP8 k5 or k7")
    eplb = _gp_dynamic(pc)
    if not (eplb or _gp_static(pc)):
        raise RuntimeError("unsupported expert placement")
    # Under a static placement the logical expert ids are the physical ids of the
    # primary copies; redundant slots stay idle.
    local = _GP_LAYOUTS[pc.data_parallel_size]
    if any(m.moe.experts.num_local_experts != local for m in modules.values()):
        raise RuntimeError("unexpected physical experts per rank")
    caps = [rows//8 for rows in rings]
    fused = envs.VLLM_K31_HYB_GP_FUSED
    if fused and (caps!=[FUSED_CAP] or runtime.q!=8 or eplb or local not in (14,16,19)):
        raise RuntimeError("VLLM_K31_HYB_GP_FUSED needs 16 requests of 8 rows on EP48, EP56 or EP64 and static placement")
    if 8*caps[-1] != max(runtime.wide) or api.weight_2d_kw(3584, 3072) != 512:
        raise RuntimeError("mismatched cap and GenPhase layout")
    ws=api.build_nvfp4_megamoe_workspace(ep.device_group,ep.rank_in_group,ep.world_size,local,
                                        3584,3072,16,caps[-1],runtime.device,rungs=caps)
    if [b.max_tokens for b in ws.buckets]!=caps or not all(api._is_genphase_kernel(b.kernel) for b in ws.buckets):
        raise RuntimeError("expected GenPhase")
    if not api.fused_rmsnorm_enabled():
        raise RuntimeError("missing GenPhase fused residual norm")
    unit=torch.ones(1,device=runtime.device,dtype=torch.float32)
    from .tail64 import Tail
    if list(modules)!=list(range(1,93)):
        raise RuntimeError("tail slots require 92 consecutive layers")
    from .col64 import Columns
    from . import helix_head_dsmem_push_gemm as h
    lanes={}
    for bucket,(rows,ring) in zip(ws.buckets,rings.items()):
        if fused:
            from .shared_fused import SharedInputs, SharedSlots
            # Armed before the barrier in Tail.
            slots=SharedSlots(bucket.shared_col_buf,runtime.rank,rows)
        tail=Tail(runtime,rows//8)
        if fused:
            tail.slots=slots
        else:
            tail.columns=Columns(runtime,rows)
        ring.world=8
        ring.uc_local=ring.local
        ring.peer_ptrs=torch.tensor([int(ring.owner.get_unicast_ptr(i)) for i in range(8)],dtype=torch.int64,device=runtime.device)
        dummy=torch.empty((rows,576),dtype=torch.float32,device=runtime.device)
        if fused:
            from . import head_w8 as head
            tactic,epi=head.TACTIC,True
        else:
            head,(tactic,epi)=h,h.select_head_dsmem_tactic(rows)
        lanes[rows]=SimpleNamespace(bucket=bucket,tail=tail,ring=ring,dummy=dummy,tactic=tactic,epi=epi,head=head)
    r=runtime.rank
    for i,mod in enumerate(modules.values()):
        m=mod.moe
        gp=mod.owner_gp=OwnerPath(m,ws,unit,eplb)
        gp.fork = torch.cuda.Event()
        gp.join = torch.cuda.Event()
        gp.lanes=lanes
        gp.slot=i%4
        gp.shared=SharedInputs(mod,rows,tail.slots.outputs[gp.slot]) if fused else None
        gp.w576=h.pack_head_weight_router_first(m.routed_expert_down_proj.weight.detach()[r*448:(r+1)*448],m.gate.weight.detach()[r*112:(r+1)*112])
        gp.bias=m.gate.e_score_correction_bias.data
        assert gp.w576.dtype==torch.bfloat16 and gp.bias.dtype==torch.float32 and gp.bias.shape==(896,)
    first=next(iter(modules.values())).owner_gp.routed
    if fused:
        from . import owner16
        owner16.compiled(8)
        x=torch.zeros((rows,7168),dtype=torch.bfloat16,device=runtime.device)
        api.run_bucket(ws,bucket,**first.weights,weight_cache={},num_tokens=bucket.max_tokens,
            rms_weight=gp.gamma,rms_eps=gp.eps,t3b_lat_mc=0,shared_fused_args=gp.shared.args(x,None),compile_only=True)
        _check_fused(bucket)
    else:
        api.precompile_workspace(ws,**first.weights)
    # The first launch of these is inside graph capture.
    from . import attn_res_1cta_v2 as attn, moe_tail_lamport_copy as copy
    from .tail_launch import _HIDDEN_DIM, _LCOPY_CTAS, _LCOPY_THREADS
    dev=torch.cuda.current_device()
    for rows,lane in lanes.items():
        if lane.head is h:
            h.compiled_head_dsmem_push(lane.tactic,7168,True,bool(lane.epi),dev)
        else:
            lane.head.precompile(rows,lane.epi,dev)
        copy.compile_kernel(_HIDDEN_DIM,lane.tail.max_rows,_LCOPY_CTAS,_LCOPY_THREADS,dev)
    if not fused:
        h.compiled_zero_p1_stage_4w(8,True,eplb,h.Int64,True)
    for blocks in range(1,9):
        for mx in (False,True):
            attn._compiled_1cta(blocks+1,False,True,0,8,mx,dev,False,release=False)
            if envs.VLLM_K31_HYB_KDA_GATE:
                attn._compiled_1cta(blocks+1,False,True,0,8,mx,dev,False,release=True)
    print("K31 GP bound",ep.rank_in_group,*caps,len(modules),flush=True)
    if fused:
        print("K31 GP fused",ep.rank_in_group,rows,local,flush=True)
