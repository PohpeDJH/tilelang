import tilelang.testing

import example_gqa_decode
import example_mha_inference
import example_gqa_decode_varlen_logits
import pytest


@tilelang.testing.requires_cuda
def test_example_example_gqa_decode():
    example_gqa_decode.main()


def test_example_example_mha_inference():
    example_mha_inference.main(BATCH=1, H=32, Q_CTX=128, KV_CTX=2048, D_HEAD=128, causal=False)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("kv_len", [1, 512, 513])
def test_mha_inference_includes_the_final_key(kv_len):
    import torch

    q = torch.zeros((1, 64, 1, 64), device="cuda", dtype=torch.float16)
    k = torch.zeros((1, kv_len, 1, 64), device="cuda", dtype=torch.float16)
    v = torch.zeros_like(k)
    v[:, -1] = kv_len

    kernel = example_mha_inference.flashattn(1, 1, 64, kv_len, 64, False, 64, 64)
    output = kernel(q, k, v)

    # All logits are zero, so each query sees the mean of the actual values.
    torch.testing.assert_close(output, torch.ones_like(output))


def test_example_example_gqa_decode_varlen_logits():
    example_gqa_decode_varlen_logits.main()


if __name__ == "__main__":
    tilelang.testing.main()
