import pytest
import tilelang.testing
import torch
import example_mla_decode
import example_mla_decode_paged


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_example_mla_decode():
    example_mla_decode.main()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
@pytest.mark.parametrize("cache_len, expected", [(64, 1.0), (128, 2.0)])
def test_paged_mla_split_matches_uniform_attention(cache_len, expected):
    heads, dv, dpe = 64, 64, 32
    page_size, tile_size, splits = 128, 64, 2
    q = torch.zeros((1, heads, dv), device="cuda", dtype=torch.float16)
    q_pe = torch.zeros((1, heads, dpe), device=q.device, dtype=q.dtype)
    kv = torch.ones((page_size, 1, dv), device=q.device, dtype=q.dtype)
    kv[tile_size:] = 3
    k_pe = torch.zeros((page_size, 1, dpe), device=q.device, dtype=q.dtype)
    page_table = torch.zeros((1, 1), device=q.device, dtype=torch.int32)
    lengths = torch.tensor([cache_len], device=q.device, dtype=torch.int32)
    lse = torch.empty((1, heads, splits), device=q.device, dtype=q.dtype)
    partial = torch.empty((1, heads, splits, dv), device=q.device, dtype=q.dtype)

    decode = example_mla_decode_paged.mla_decode_tilelang(1, heads, 1, page_size, dv, dpe, tile_size, heads, splits, page_size)
    output = decode(q, q_pe, kv, k_pe, page_table, lengths, lse, partial)

    torch.testing.assert_close(output, torch.full_like(output, expected))


if __name__ == "__main__":
    tilelang.testing.main()
