import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def matmul(A, B, C, M, N, K, USE_MOD: tl.constexpr,
           BM: tl.constexpr = 128, BN: tl.constexpr = 128,
           BK: tl.constexpr = 32):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    rows, cols = row, col
    if USE_MOD:
        rows = rows % M
        cols = cols % N
    kk = tl.arange(0, BK)
    ap = A + rows[:, None] * K + kk[None, :]
    bp = B + kk[:, None] * N + cols[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(tl.cdiv(K, BK)):
        a = tl.load(ap, kk[None, :] < K - k * BK, other=0.0)
        b = tl.load(bp, kk[:, None] < K - k * BK, other=0.0)
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK * N
    cp = C + row[:, None] * N + col[None, :]
    tl.store(cp, acc.to(tl.float16),
             (row[:, None] < M) & (col[None, :] < N))


torch.set_num_threads(4)
torch.npu.set_device(0)
torch.manual_seed(0)
M = N = K = 512
# No actual wraparound; removing modulo is safe for this aligned test only.
assert M % 128 == N % 128 == K % 32 == 0
a = torch.randn((M, K), device="npu", dtype=torch.float16)
b = torch.randn((K, N), device="npu", dtype=torch.float16)
c = torch.empty((M, N), device="npu", dtype=torch.float16)
ref = (a.cpu().float() @ b.cpu().float()).half()
for use_mod in (True, False):
    c.fill_(float("nan"))
    kernel = matmul[(M // 128, N // 128)](
        a, b, c, M, N, K, use_mod, num_warps=4, num_stages=4)
    torch.npu.synchronize()
    torch.testing.assert_close(c.cpu(), ref, atol=0.01, rtol=0.001)
    ir = kernel.asm["ttadapter"]
    print(f"USE_MOD={use_mod}: correctness=PASS, "
          f"DiscreteMemAccess={ir.count('DiscreteMemAccess')}, "
          f"memref.load={ir.count('memref.load')}, "
          f"memref.copy={ir.count('memref.copy')}")
    with open(f"mm_mod_{use_mod}.ttir", "w") as f:
        f.write(kernel.asm["ttir"])
    with open(f"mm_mod_{use_mod}.ttadapter.mlir", "w") as f:
        f.write(ir)
