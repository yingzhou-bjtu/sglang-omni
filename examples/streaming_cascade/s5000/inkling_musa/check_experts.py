"""Check Inkling's BF16 expert provider, including changed routes on graph replay."""

from types import SimpleNamespace
from unittest.mock import patch

import torchada  # noqa: F401  # Activate MUSA mappings before importing SGLang.

# isort: split
import torch
from mate import deep_gemm
from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Experts


@torch.inference_mode()
def check_projection(name, width):
    rows, experts, outputs = 131, 4, 2304
    device = torch.device("musa", 0)
    columns = torch.arange(outputs)
    x = (torch.arange(rows * width).reshape(rows, width) % 17 - 8).bfloat16()
    weight = torch.zeros(experts, outputs, width, dtype=torch.bfloat16)
    for expert in range(experts):
        weight[expert, columns, (columns + expert) % width] = expert + 1
    model = SimpleNamespace(
        ep_size=1, tp_size=1, **{name + "_weight": weight.to(device)}
    )
    inputs = x.to(device)
    counts = torch.tensor([128, 0, 2, 1], device=device, dtype=torch.int32)

    def project():
        return Inkling2Experts._bf16_matmul(
            model, name, inputs, (counts, None, None), None
        )

    with patch.object(
        deep_gemm,
        "m_grouped_bf16_gemm_nt_contiguous",
        wraps=deep_gemm.m_grouped_bf16_gemm_nt_contiguous,
    ) as provider:
        project()
        provider.assert_called_once()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            result = project()

    for route in ([128, 0, 2, 1], [0, 129, 0, 2], [32, 33, 34, 32]):
        counts.copy_(torch.tensor(route, dtype=counts.dtype))
        graph.replay()
        ids = torch.repeat_interleave(torch.arange(experts), torch.tensor(route))
        expected = x.gather(1, (columns + ids[:, None]) % width) * (ids[:, None] + 1)
        torch.testing.assert_close(result.cpu(), expected.bfloat16(), rtol=0, atol=0)
    print(f"PASS {name}: MATE grouped BF16 GEMM, three graph replay routes")


if __name__ == "__main__":
    check_projection("w13", 2304)
    check_projection("w2", 1152)
