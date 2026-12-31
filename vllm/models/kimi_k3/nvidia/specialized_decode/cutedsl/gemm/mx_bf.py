# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`out[N, M] = x[N, K] @ weight[M, K]^T` in BF16 for a weight whose values are MXFP8
(E4M3 times one power of two per 32 K elements): device memory holds the 8-bit codes
and each CTA expands them to the exact BF16 values, so the products and their FP32
sum order (one pass over K per output, rounded once) are the BF16 weight's.

A CTA owns `rows` weight rows and every token. One warp streams its packed weight, a
contiguous run of `CHUNK`-wide K chunks, into a shared memory ring (before the PDL
wait); groups of four warps take turns to expand a chunk into Tensor Memory, where the
M=64 MMAs read it as their A operand; the activations go through the split-K kernel's
TMA ring."""

from functools import cache

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from ..common.host import architecture
from ..common.host import stream as current_stream
from ..common.primitives import (
    asm,
    at,
    copy_bulk,
    free_tmem,
    load_words,
    named_barrier,
    pack_pair,
    smem_desc,
    store_words,
)
from .projection import matrix_view
from .splitk import SplitKGemm, _fence_tcgen05, _smem

CHUNK = 128  # K per ring stage: 128 code bytes and four block factors per row
SLOT = CHUNK // 2  # Tensor Memory columns of an expanded chunk
CODE = 0x87F0  # an E4M3 code placed at BF16's sign, low exponent and high mantissa bits
CODES = CODE << 16 | CODE
GROUPS = 2  # of four expanding warps
SMEM_BYTES = 232448
ROWS = 64  # weight rows per CTA
# The rows of the TP8 KDA input projection that read its MXFP8 copy. Below them the BF16
# engines split K (another FP32 sum order), past them they are faster.
MX_ROWS = range(33, 97)


def chunk_bytes(rows):
    return rows * (CHUNK + 4)


# ------------------------------------------------------------------- packed weight
# A 32-bit word w holds four codes: w & CODES is the first pair and
# ((w << 4) ^ (w >> 4)) & CODES the second. Per chunk: the code words
# [warp 4][32-K block 4][thread rows / 2][4 words], then the factor bytes [rows][4].
# Thread t of a warp expands its row 2 (t / 4) + t % 2 and, of that row's K pairs, those
# with parity t / 2 % 2: the lane and columns `store_pairs` writes.


def _interleave(p, q):
    """The word whose two code pairs are `p` and `q` (integer tensors, bits CODES)."""
    field = lambda v, mask, shift: v.bitwise_and(mask).bitwise_right_shift(shift)
    w = p | field(q ^ p.bitwise_right_shift(4), 0x00700070, 4)
    w |= (q ^ p.bitwise_left_shift(4)).bitwise_and(0x07000700) << 4
    # The chain of the second pair's top and bottom bits: 31, 23, 15, 7.
    carry = field(q, 1 << 31, 31)
    w |= carry << 27
    for bit in (23, 15, 7):
        carry = field(q, 1 << bit, bit) ^ carry
        w |= carry << bit - 4
    return w


def _expand(w, factor):
    """`expand` on the host: FP32 `[..., 2 words, 2 halves]`."""
    second = ((w << 4) ^ (w >> 4)) & CODES
    halves = torch.stack((w & CODES & 0xFFFF, (w & CODES) >> 16, second & 0xFFFF,
                          second >> 16), -1)  # fmt: skip
    value = (halves << 16).to(torch.int32).view(torch.float32)
    return value.unflatten(-1, (2, 2)) * factor


def pack(weight, rows):
    """`weight` [M, K] BF16 as packed uint8 [CTAs, chunks, `chunk_bytes(rows)`], or
    None when a value is not E4M3 times its block's power of two."""
    m, k = weight.shape
    assert weight.dtype == torch.bfloat16 and k % CHUNK == 0 and rows % 8 == 0
    packed = []
    for first in range(0, m, rows):
        tile = weight[first : first + rows]
        if tile.shape[0] < rows:
            tile = torch.cat((tile, tile.new_zeros(rows - tile.shape[0], k)))
        packed.append(_pack_tile(tile))
        if packed[-1] is None:
            return None
    return torch.stack(packed)


def _pack_tile(tile):
    rows, k = tile.shape
    value = tile.float().view(rows, k // 32, 32)
    exponent = (value.view(torch.int32) >> 23 & 0xFF).amax(-1)
    # The largest exponent of a block takes E4M3's top one.
    factor = exponent - 15 + 127
    scaled = value * ((127 - (exponent - 15)) << 23).view(torch.float32).unsqueeze(-1)
    if not bool(((factor > 0) & (factor < 255)).all()):
        return None
    code = scaled.to(torch.bfloat16)
    bits = code.view(torch.int16).to(torch.int64) & 0xFFFF
    if bool((bits & ~CODE & 0xFFFF).any()) or not torch.equal(code.float(), scaled):
        return None
    # [warp, row / 2, row % 2, chunk, block, word, pair of the word, pair parity]
    pairs = bits.view(4, rows // 8, 2, k // CHUNK, 4, 4, 2, 2, 2)
    pairs = pairs[..., 0] | pairs[..., 1] << 16
    words = _interleave(pairs[..., 0, :], pairs[..., 1, :])
    words = words.permute(3, 0, 4, 1, 6, 2, 5)
    signed = lambda v: torch.where(v > 0x7FFFFFFF, v - (1 << 32), v).to(torch.int32)
    codes = signed(words).reshape(k // CHUNK, -1).view(torch.uint8)
    factors = factor.view(rows, k // CHUNK, 4).transpose(0, 1).to(torch.uint8)
    return torch.cat((codes, factors.reshape(k // CHUNK, -1)), 1)


def unpack(packed, rows, m):
    """The BF16 weight [m, K] of `pack`, through the kernel's arithmetic."""
    ctas, chunks, _ = packed.shape
    codes = packed[..., : rows * CHUNK].contiguous().view(torch.int32)
    codes = codes.to(torch.int64) & 0xFFFFFFFF
    codes = codes.view(ctas, chunks, 4, 4, rows // 8, 2, 2, 4)
    factors = packed[..., rows * CHUNK :].reshape(ctas, chunks, 4, rows // 8, 1, 2, 4)
    factors = (factors.to(torch.int32) << 23).view(torch.float32)
    # [cta, chunk, warp, block, row / 2, pair parity, row % 2, word, pair, half]
    value = _expand(codes, factors.movedim(-1, 3)[..., None, None, None])
    value = value.permute(0, 2, 4, 6, 1, 3, 7, 8, 5, 9).reshape(ctas * rows, -1)
    return value[:m].to(torch.bfloat16)


# -------------------------------------------------------------------------- kernel


@asm((Uint32, Uint32), pure=True)
def expand(word, factor):
    """BF16x2 words of the four codes of `word` times `factor` (exact)."""
    code = f"{{ .reg .b32 p,q,l,r; and.b32 p,$2,{CODES:#x}; shl.b32 l,$2,4; "
    code += f"shr.u32 r,$2,4; lop3.b32 q,l,r,{CODES:#x},0x28; "
    code += "mul.rn.bf16x2 $0,p,$3; mul.rn.bf16x2 $1,q,$3; }"
    return code, "=r,=r,r,r", (word, factor)


@asm()
def store_pairs(address, words):
    """`words[r]` of thread t at Tensor Memory lane 2 (t / 4) + t % 2, column
    2 r + t / 2 % 2."""
    registers = ",".join(f"${i + 1}" for i in range(len(words)))
    code = f"tcgen05.st.sync.aligned.16x64b.x{len(words)}.b32 [$0],{{{registers}}}; "
    code += "tcgen05.wait::st.sync.aligned;"
    constraints = "r" + ",r" * len(words) + ",~{memory}"
    return code, constraints, (Uint32(address), *words)


@asm()
def load_pairs(address, count):
    """`count` FP32 of the lanes and columns `store_pairs` writes."""
    registers = ",".join(f"${i}" for i in range(count))
    code = f"tcgen05.ld.sync.aligned.16x64b.x{count}.b32 {{{registers}}},[${count}]; "
    code += "tcgen05.wait::ld.sync.aligned;"
    constraints = ",".join(["=f"] * count + ["r", "~{memory}"])
    return code, constraints, (Uint32(address),), (Float32,) * count


@asm()
def mma_tmem_block(d, a, b, instruction, accumulate):
    """The elected lane's four K16 BF16 MMAs of one 64-K block: A in Tensor Memory
    (eight columns each), B K-major 128B-swizzled."""
    mma = "tcgen05.mma.cta_group::1.kind::f16"
    code = "{ .reg .pred e,p,t; .reg .b32 a1,a2,a3; .reg .b64 b1,b2,b3; "
    code += "elect.sync _|e,0xffffffff; setp.eq.b32 t,0,0; setp.ne.b32 p,$4,0; "
    code += "add.s32 a1,$1,8; add.s32 a2,$1,16; add.s32 a3,$1,24; "
    code += "add.s64 b1,$2,2; add.s64 b2,$2,4; add.s64 b3,$2,6; "
    code += f"@e {mma} [$0],[$1],$2,$3,p; @e {mma} [$0],[a1],b1,$3,t; "
    code += f"@e {mma} [$0],[a2],b2,$3,t; @e {mma} [$0],[a3],b3,$3,t; }}"
    operands = (Uint32(d), Uint32(a), Uint64(b), Uint32(instruction))
    return code, "r,r,l,r,r", (*operands, Uint32(accumulate))


@cute.experimental.jit
def init_barriers(barriers, count: cutlass.Constexpr, arrivals: cutlass.Constexpr):
    for i in cutlass.range_constexpr(count):
        cute.arch.mbarrier_init(barriers + i, arrivals)


class MxfpGemm(SplitKGemm):
    """`rows` weight rows (48 or 64) per CTA, `n` (a multiple of 16) token columns.
    Warps: `groups` x 4 expand (0-3 then store the output), weight, x, MMA."""

    def __init__(self, *, rows, n, k, act_stages, columns, groups):
        self.acc_dtype = Float32
        self.rows, self.chunks = rows, k // CHUNK
        self.cta_m, self.cta_n, self.cta_k = 64, n, CHUNK
        self.num_ab_stage = act_stages
        self.columns, self.groups = columns, groups
        ring = SMEM_BYTES - 3072 - act_stages * n * CHUNK * 2
        self.ring_stages = min(self.chunks, ring // chunk_bytes(rows))
        # A group that returns for its next chunk finds the barriers of that chunk's
        # stage and slot at most one phase behind: the parity waits stay unambiguous.
        self.slots = min((columns - n) // SLOT, self.ring_stages - groups)
        assert rows in (48, 64) and n % 16 == 0 and self.slots >= groups
        assert self.ring_stages * chunk_bytes(rows) >= n * (rows + 4) * 4

    @cute.experimental.jit
    def __call__(self, x: cute.Tensor, y: cute.Tensor, packed: cutlass.Int64, stream):
        self.kernel(x, y, packed).launch(
            grid=(cute.ceil_div(y.layout.shape[0], self.rows), 1, 1),
            block=((4 * self.groups + 3) * 32, 1, 1),
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(self, x: cute.Tensor, y: cute.Tensor, packed: cutlass.Int64):
        """`x` (N, K, 1) K-major, `y` (M, N, 1) M-major, `packed`: address of `pack`."""
        slots, stages, acts = self.slots, self.ring_stages, self.num_ab_stage
        major = utils.LayoutEnum.from_tensor(x).mma_major_mode()
        tiler = (self.cta_m, self.cta_n, self.cta_k)
        mma = sm100_utils.make_trivial_tiled_mma(
            x.element_type, x.element_type, major, major, self.acc_dtype,
            tcgen05.CtaGroup.ONE, tiler[:2],
        )  # fmt: skip
        layout = sm100_utils.make_smem_layout_b(mma, tiler, x.element_type, acts)
        s_x = _smem(x.element_type, None, 1024, layout)
        ring = _smem(cutlass.Uint8, stages * chunk_bytes(self.rows), 1024).iterator
        # Ring stage loaded / expanded, slot stored / multiplied, x stage loaded /
        # multiplied; Tensor Memory allocated / drained, accumulator complete.
        full, empty = (_smem(cutlass.Int64, stages, 8).iterator for _ in range(2))
        ready, spent = (_smem(cutlass.Int64, slots, 8).iterator for _ in range(2))
        x_full, x_empty = (_smem(cutlass.Int64, acts, 8).iterator for _ in range(2))
        allocated, drained, done = (
            _smem(cutlass.Int64, 1, 8).iterator for _ in range(3)
        )
        base = _smem(cutlass.Int32, 1, 4).iterator

        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta = cute.arch.block_idx()[0]
        if warp == 0:
            with cute.arch.elect_one():
                init_barriers(full, stages, 1)
                init_barriers(empty, stages, 128)
                init_barriers(ready, slots, 128)
                init_barriers(spent, slots, 1)
                init_barriers(x_full, acts, 1)
                init_barriers(x_empty, acts, 1)
                init_barriers(allocated, 1, 32)
                init_barriers(drained, 1, 128)
                init_barriers(done, 1, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        expanders = 4 * self.groups
        if warp < expanders:
            self.expand_warp(ring, full, empty, ready, spent, allocated, base, warp)
            if warp < 4:
                self.store_warp(ring, y, done, drained, base, warp, cta)
        elif warp == expanders:
            self.weight_warp(ring, full, empty, packed, cta)
        elif warp == expanders + 1:
            tile = cute.local_tile(x, (self.cta_n, self.cta_k), (0, None, 0))
            v_map = cute_ext.get_cta_v_map_ab(x, tiler, mma, "B")
            tiles = (Int32(0), Int32(self.chunks))
            self.activation_warp(x_full, x_empty, tile, s_x, v_map, *tiles)
        else:
            self.mma_warp(ready, spent, x_full, x_empty, allocated, drained, done, base,
                          s_x)  # fmt: skip

    @cute.experimental.jit
    def weight_warp(self, ring, full, empty, packed: cutlass.Int64, cta: cutlass.Int32):
        stages, size = self.ring_stages, chunk_bytes(self.rows)
        source = cute.make_ptr(cutlass.Uint8, packed, cute.AddressSpace.gmem)
        source = source + cutlass.Int64(cta) * (self.chunks * size)
        for chunk in cutlass.range(self.chunks, unroll=1):
            stage = chunk % stages
            if chunk >= stages:
                phase = (chunk // stages - 1) & 1
                cute.arch.mbarrier_wait(empty + stage, phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + stage, size)
                target = ring + stage * size
                copy_bulk(target, source + chunk * size, full + stage, size)
        cute.arch.griddepcontrol_launch_dependents()
        for chunk in cutlass.range(self.chunks - stages, self.chunks, unroll=1):
            cute.arch.mbarrier_wait(empty + chunk % stages, (chunk // stages) & 1)

    @cute.experimental.jit
    def expand_warp(
        self, ring, full, empty, ready, spent, allocated, base, warp: cutlass.Int32
    ):
        """Group g (warps 4 g to 4 g + 3) expands chunks g, g + groups, ..."""
        rows, stages, slots = self.rows, self.ring_stages, self.slots
        lane, quarter = cute.arch.lane_idx(), warp % 4
        row = quarter * (rows // 4)
        row += cutlass.min(lane // 4 * 2 + lane % 2, rows // 4 - 1)
        cute.arch.mbarrier_wait(allocated, 0)
        _fence_tcgen05()
        tmem = Uint32(base[0]) + Uint32(quarter << 21) + self.cta_n
        for chunk in cutlass.range(warp // 4, self.chunks, self.groups, unroll=1):
            stage, slot = chunk % stages, chunk % slots
            cute.arch.mbarrier_wait(full + stage, (chunk // stages) & 1)
            tile = ring + stage * chunk_bytes(rows)
            factors = load_words(tile + rows * CHUNK + row * 4, count=1, shared=True)[0]
            codes = []
            for block in cutlass.range_constexpr(4):
                offset = (quarter * 4 + block) * (rows * 8) + lane * 16
                codes.append(load_words(tile + offset, count=4, shared=True))
            words = []
            for block in cutlass.range_constexpr(4):
                # The block's factor byte as the exponent of both BF16 halves.
                factor = (factors >> 8 * block & 255) * 0x00800080
                for word in codes[block]:
                    words.extend(expand(word, factor))
            cute.arch.mbarrier_arrive(empty + stage)
            if chunk >= slots:
                cute.arch.mbarrier_wait(spent + slot, (chunk // slots - 1) & 1)
                _fence_tcgen05()
            store_pairs(tmem + slot * SLOT, words)
            _fence_tcgen05(before=True)
            cute.arch.mbarrier_arrive(ready + slot)

    @cute.experimental.jit
    def mma_warp(
        self, ready, spent, x_full, x_empty, allocated, drained, done, base,
        s_x: cute.Tensor,
    ):  # fmt: skip
        slots, acts, n = self.slots, self.num_ab_stage, self.cta_n
        cute.arch.alloc_tmem(self.columns, base, is_two_cta=False)
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(allocated)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem = Uint32(base[0])
        # kind::f16: FP32 D, BF16 A and B, N = n, M = 64
        instruction = 1 << 4 | 1 << 7 | 1 << 10 | n >> 3 << 17 | 4 << 24
        x_ring = cute.recast_ptr(s_x.iterator, dtype=cutlass.Uint8)
        for chunk in cutlass.range(self.chunks, unroll=1):
            slot, act = chunk % slots, chunk % acts
            cute.arch.mbarrier_wait(ready + slot, (chunk // slots) & 1)
            cute.arch.mbarrier_wait(x_full + act, (chunk // acts) & 1)
            _fence_tcgen05()
            for block in cutlass.range_constexpr(2):
                a = tmem + n + slot * SLOT + 32 * block
                b = smem_desc(x_ring + (2 * act + block) * (n * 128), True)
                more = Int32(1) if block else chunk
                mma_tmem_block(tmem, a, b, instruction, more)
            with cute.arch.elect_one():
                tcgen05.commit(spent + slot, None, tcgen05.CtaGroup.ONE)
                tcgen05.commit(x_empty + act, None, tcgen05.CtaGroup.ONE)
        with cute.arch.elect_one():
            tcgen05.commit(done, None, tcgen05.CtaGroup.ONE)
        cute.arch.mbarrier_wait(drained, 0)
        _fence_tcgen05()
        free_tmem(tmem, self.columns)

    @cute.experimental.jit
    def store_warp(
        self, ring, y: cute.Tensor, done, drained, base, warp: cutlass.Int32,
        cta: cutlass.Int32,
    ):  # fmt: skip
        """The accumulator, transposed through the drained ring, to BF16 rows of y."""
        rows, n = self.rows, self.cta_n
        lane, thread = cute.arch.lane_idx(), cute.arch.thread_idx()[0]
        cute.arch.mbarrier_wait(done, 0)
        _fence_tcgen05()
        tmem = Uint32(base[0]) + Uint32(warp << 21)
        values = []
        for first in cutlass.range_constexpr(0, n, 16):
            values.extend(load_pairs(tmem + first, 8))
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(drained)
        layout = cute.make_layout((n, rows + 4), stride=(rows + 4, 1))
        tile = cute.make_tensor(cute.recast_ptr(ring, dtype=Float32), layout)
        if lane < rows // 2:
            row = warp * (rows // 4) + lane // 4 * 2 + lane % 2
            for j in cutlass.range_constexpr(n // 2):
                tile[2 * j + lane // 2 % 2, row] = values[j]
        named_barrier(1, 128)
        parts = rows // 8
        batch, limit = cute.size(y, mode=[1]), cute.size(y, mode=[0])
        for i in cutlass.range_constexpr((n * parts + 127) // 128):
            index = thread + 128 * i
            token, part = index // parts, index % parts
            row = cta * rows + part * 8
            if token < batch and row < limit:
                out = []
                for j in cutlass.range_constexpr(0, 8, 2):
                    low = tile[token, part * 8 + j]
                    out.append(pack_pair(low, tile[token, part * 8 + j + 1]))
                store_words(at(y, row, token, 0), tuple(out))


@cache
def compile_gemm(arch, **tactic):
    def fake(leading):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(cutlass.BFloat16, shape, stride, assumed_align=16)

    args = (fake(1), fake(0), cutlass.Int64(0), make_fake_stream())
    options = f"--gpu-arch={arch}"
    return cute.experimental.compile(MxfpGemm(**tactic), *args, options=options)


class PreparedMxProjection:
    """The projection of the packed weight for `batches` rows."""

    def __init__(self, packed, batches, *, rows=ROWS, act_stages=4, groups=GROUPS):
        self.packed, self.configs = packed, {}
        k = packed.shape[1] * CHUNK
        with torch.accelerator.device_index(packed.device.index):
            for b in batches:
                n = -(-b // 16) * 16
                self.configs[b] = compile_gemm(
                    architecture(packed.device),
                    rows=rows,
                    n=n,
                    k=k,
                    act_stages=act_stages,
                    columns=256 if n + groups * SLOT <= 256 else 512,
                    groups=groups,
                )

    def run(self, x, out):
        address = cutlass.Int64(self.packed.data_ptr())
        views = matrix_view(x), matrix_view(out, output=True)
        self.configs[x.shape[0]](*views, address, current_stream(x.device))
        return out
