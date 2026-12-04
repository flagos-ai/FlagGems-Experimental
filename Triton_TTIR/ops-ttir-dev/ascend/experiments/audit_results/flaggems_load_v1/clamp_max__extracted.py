import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

@triton.jit
def clamp_max_gs(in_ptr, N, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    step = num_programs * BLOCK
    mv = max_value.to(in_ptr.dtype.element_ty)
    for start in range(pid * BLOCK, N, step):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(in_ptr + offs, mask=mask)
        y = tl.minimum(x, mv)
        tl.store(in_ptr + offs, y, mask=mask)

@triton.jit
def clamp_max_bp(in_ptr, N, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    step = num_programs * BLOCK
    mv = max_value.to(in_ptr.dtype.element_ty)
    for start in range(pid * BLOCK, N, step):
        blk = tl.make_block_ptr(
            in_ptr,
            shape=(N,),
            strides=(1,),
            offsets=(start,),
            block_shape=(BLOCK,),
            order=(0,),
        )
        x = tl.load(blk, boundary_check=(0,))
        y = tl.minimum(x, mv)
        tl.store(blk, y, boundary_check=(0,))
