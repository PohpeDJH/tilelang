import pytest
import tilelang.testing
import torch

from example_tilelang_sparse_gqa_decode_varlen_mask import flashattn


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("heads", [64, 128])
def test_sparse_gqa_ignores_empty_middle_split(heads):
    dim, block, block_heads = 128, 32, 64
    blocks, splits = 3, 3
    q = torch.zeros((1, heads, dim), device="cuda", dtype=torch.float16)
    k = torch.zeros((1, blocks * block, 1, dim), device=q.device, dtype=q.dtype)
    v = torch.ones_like(k)
    mask = torch.tensor([[[True, False, True]]], device=q.device)
    lengths = torch.tensor([blocks * block], device=q.device, dtype=torch.int32)
    lse = torch.empty((1, heads, splits), device=q.device, dtype=torch.float32)
    partial = torch.empty((1, heads, splits, dim), device=q.device, dtype=torch.float32)

    decode = flashattn(1, heads, 1, dim, dim, block, block_heads, 1, 128)
    output = decode(q, k, v, mask, lengths, lse, partial)

    torch.testing.assert_close(output, torch.ones_like(output))
