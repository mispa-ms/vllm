"""GB300 GenPhase settings, fixed before importing the kernel modules.

The kernel modules read this table only. Process environment variables do not
reach them; `VLLM_K31_HYB_GENPHASE` is the one switch."""
_COMMON = {'TLLM_K31_ASTRA_GP8': '0',
 'TLLM_K31_L6_EP64_GP_OPT': '0',
 'TLLM_K31_L6_GP_DIRECT': '1',
 'TLLM_K31_L6_GP_E4_PIPE': '1',
 'TLLM_K31_L6_GP_SF_PLAIN': '1',
 'TLLM_K31_L6_INMEM_PTX_O2': '1',
 'TLLM_K31_L6_TC_EARLY_PUB': '1',
 'TLLM_K31_L6_TOPKRED_FAST': '1',
 'TLLM_K31_MEGAMOE_ATTN_TAIL_PF': '0',
 'TLLM_K31_MEGAMOE_ATTN_TAIL_PF_IN_MLA': '0',
 'TLLM_K31_MEGAMOE_EX_REFINE': '32',
 'TLLM_K31_MEGAMOE_FAST_HELPER': '1',
 'TLLM_K31_MEGAMOE_FUSED_RMSNORM': '1',
 'TLLM_K31_MEGAMOE_GENPHASE': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB': '48',
 'TLLM_K31_MEGAMOE_GENPHASE_COMPACT_EXCHANGE': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_EXCHANGE_PEERS': '2',
 'TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB': '48',
 'TLLM_K31_MEGAMOE_GENPHASE_LC': '76',
 'TLLM_K31_MEGAMOE_GENPHASE_PAR_SORT': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_PUSHERS': '12',
 'TLLM_K31_MEGAMOE_GENPHASE_PUSHER_STRIPE': '1',
 'TLLM_K31_MEGAMOE_GENPHASE_SF_PUSHERS': '4',
 'TLLM_K31_MEGAMOE_GENPHASE_SYNC_OPT': '0',
 'TLLM_K31_MEGAMOE_GENPHASE_TCW': '1',
 'TLLM_K31_MEGAMOE_REREAD_POLICY': '2',
 'TLLM_K31_MEGAMOE_TR_CLUSTER': '2',
 'TLLM_K31_MEGAMOE_TR_OUTLIVE': '0',
 'TLLM_K31_T3B_TAIL_FUSE': '1',
 'TRTLLM_K31_LAMPORT_COL_TWOSHOT': '0',
 'TRTLLM_K31_NV_ONE_ROUND_MAX_TOKENS': '216'}
# Rows per rank: 8, 12, 16, 24 or 32 requests of 8 rows, 8, 12, 16, 24, 32, 40, 48 or
# 64 requests of 6 rows, over 8 TP ranks.
_WIDTH = {cap: {"TLLM_K31_MEGAMOE_2D_WEIGHT_KW": "512"} for cap in (6, 8, 9, 12, 16, 18, 24, 30, 32, 36, 48)}  # noqa: E501
ROWS = tuple(8 * cap for cap in _WIDTH)
# EP32 holds twice the experts per rank: the transport settings of the EP32
# kernel builder replace the EP64 ones.
_EP32 = {"TLLM_K31_MEGAMOE_GENPHASE_PUSHERS": "6",
 "TLLM_K31_MEGAMOE_GENPHASE_SF_PUSHERS": "2",
 "TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB": "64",
 "TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB": "32"}
# VLLM_K31_HYB_GP_FUSED, 16 rows per rank on 48, 56 or 64 GPUs: the shared expert runs inside
# the routed kernel and the transport kernel prefetches the weights of both.
FUSED_CAP = 16
_FUSED = {'MEGA_GENPHASE_COMPACT_SMEM': '1',
 'MEGA_GENPHASE_DIRECT_REFINE': '1',
 'MEGA_GENPHASE_EARLY_PDL': '1',
 'MEGA_GENPHASE_EXCH_V3': '1',
 'MEGA_GENPHASE_FAST_TAIL': '1',
 'MEGA_GENPHASE_HELPER_V3': '1',
 'MEGA_GENPHASE_NO_TAIL_SYNC': '1',
 'MEGA_GENPHASE_PEER_BITSCAN': '1',
 'MEGA_GENPHASE_PEER_SPLIT': '1',
 'MEGA_GENPHASE_PLAIN_REFINE_PARTS': '2',
 'MEGA_GENPHASE_REDUCE_BATCH': '16',
 'MEGA_GENPHASE_REDUCE_V2': '1',
 'MEGA_GENPHASE_RELAXED_CBAR': '1',
 'MEGA_GENPHASE_RING_ROTATE': '1',
 'MEGA_GENPHASE_SF_AGG': '1',
 'TLLM_K31_L6_FUSED_SHARED_GP': '1',
 'TLLM_K31_L6_FUSED_SHARED_SLOTS': '1',
 'TLLM_K31_L6_GP_CLAIM_GATE': '1',
 'TLLM_K31_L6_W5_TC_PF_CTAS': '16',
 'TLLM_K31_L6_W5_TC_PF_EE': '1',
 'TLLM_K31_L6_W5_TC_PF_MB': '64',
 'TLLM_K31_L6_W5_TC_PF_SF_ALL': '1',
 'TLLM_K31_L6_W5_TC_PF_SHARED': '1',
 'TLLM_K31_L6_W5_TC_PF_WC': '4',
 'TLLM_K31_L6_W6_NEON_PTX_O3': '1',
 'TLLM_K31_L6_W6_NEON_TC_PF_STRIPE': '1',
 'TLLM_K31_L6_W6_NEON_TR_CLUSTER': '2',
 'TLLM_K31_L6_W6_NEON_TR_PDL_MODE': 'any_entry',
 'TLLM_K31_L6_W6_NEON_TR_POST_ZERO': '1',
 'TLLM_K31_L6_W6_NEON_TR_SLEEP_NS': '32',
 'TLLM_K31_MEGAMOE_GENPHASE_BLIND_MAX_CTAS': '72',
 'TLLM_K31_MEGAMOE_GENPHASE_BLIND_MB': '0',
 'TLLM_K31_MEGAMOE_GENPHASE_L2PF_MB': '0'}
# VLLM_K31_DEP_GP_TUNED: the same transport and prefetch settings without the shared
# expert. The reduce then has to outlive the routed kernel, which starts it early.
DEP_TUNED = {
    **{k: v for k, v in _FUSED.items() if "SHARED" not in k},
    "TLLM_K31_MEGAMOE_TR_OUTLIVE": "1",
}
_environment = {}
_caps = None


def configure(caps, dp=8, fused=False):
    """Keep the CuTe specialization local to this worker's GenPhase modules."""
    global _caps
    if not _WIDTH.keys() >= set(caps) or _caps not in (None, caps):
        return False
    if _caps is None:
        _environment.update(_COMMON)
        for cap in caps:  # one weight layout
            _environment.update(_WIDTH[cap])
        if dp == 4:
            _environment.update(_EP32)
        if fused:
            _environment.update(_FUSED)
        _caps = caps
    return True
