# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA output projection push and the post-attention residual that receives it, TP8 on
GB300. The residual kernel also writes the MXFP8 codes and scales of its output."""
import torch
import cuda.bindings.driver as cuda
from vllm.k31_genphase import lamport_ar as lam
from . import kda_oproj_push128 as push
from .wave8 import run_post_attn

class Workspace:
    """Private TP8 symmetric buffers. Keep this owner alive across graph replays."""
    def __init__(self,group,device,rendezvous=None):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as sym
        if rendezvous is None:
            from vllm.models.kimi_k3.nvidia.specialized_decode.symm import multicast_rendezvous
            rendezvous=multicast_rendezvous
        if dist.get_world_size(group)!=8:
            raise ValueError('requires TP8')
        rank=dist.get_rank(group)
        size=lam.required_bytes(128,7168,8,False)
        self.buffer=sym.empty((3,size//4),dtype=torch.float32,device=device)
        self.handle,mc=rendezvous(self.buffer,group,'Helix128')
        if not mc:raise RuntimeError('multicast unavailable')
        addresses=list(self.handle.buffer_ptrs)
        if len(addresses)!=8 or addresses[rank]!=self.buffer.data_ptr():
            raise RuntimeError('peer mapping mismatch')
        self.buffer.fill_(-0.0)
        peers=torch.tensor(addresses,device=device,dtype=torch.int64)
        flags=torch.tensor([0,2,size,0,0,0,0,0,0],device=device,dtype=torch.uint32)
        self.ws=lam.LamportWorkspace(8,rank,addresses[rank],mc,peers,flags,size)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

def apply(data,scales,weight,sf,ws,prefix,blocks,n,weights,eps,out_eps):
    """Return the updated prefix, the normalized residual and its codes and scales."""
    m=data.shape[0]
    assert m==128 and prefix.shape==(m,7168)
    assert data.shape==(m,1536) and weight.shape==(7168,1536)
    assert data.dtype==weight.dtype==torch.float8_e4m3fn
    assert scales.numel()==6144 and sf.numel()==344064
    assert scales.dtype==sf.dtype==torch.uint8
    assert blocks.shape==(m,8,7168) and 1<=n<=8
    assert all(t.dtype==torch.bfloat16 for t in (blocks,prefix,*weights))
    assert all(t.is_contiguous() and t.data_ptr()%16==0 and t.device==data.device
               for t in (data,scales,weight,sf,prefix,blocks,*weights))
    block=blocks[:,:n].transpose(0,1)
    assert block.stride()==(7168,8*7168,1)
    stream=cuda.CUstream(torch.cuda.current_stream(data.device).cuda_stream)
    # First argument is only used for device selection on the prequantized entry.
    if not push.try_run(data,weight,sf,ws,push.BASE,data,scales,stream):
        raise RuntimeError("Unsupported KDA push")
    codes=torch.empty((m,7168),dtype=torch.uint8,device=data.device)
    sf=codes.new_empty(128*224)
    out=run_post_attn(prefix,ws,block,*weights,eps,out_eps,codes,sf)
    return (*out,codes,sf)
