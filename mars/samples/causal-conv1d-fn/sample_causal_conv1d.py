#!/usr/bin/env python3
# =============================================================================
# mars/samples/causal-conv1d-fn/sample_causal_conv1d.py
# causal_conv1d_fn 前向 + 反向最小用例（fp16/bf16/fp32 × width 2/3/4 × bias）。
#
# 运行条件（见 mars/QUICK_START.md）：
#   - Mars GPU 真卡 + HPCC_PATH 环境门槛
#   - 已安装本仓 FORCE_BUILD 构建的 causal_conv1d wheel
#
# 判定口径：与参考实现 causal_conv1d_ref 对比（TF32 已关闭，严格口径）；
# 容差与上游 tests/test_causal_conv1d.py 一致。在案真机结果见本目录
# README.md（结构化验证 31/31；pytest TF32 关闭口径 9485/0 全量通过）。
# =============================================================================

import torch

# TF32 口径：严格参考对比（dweight 定界见 mars/QUICK_START.md §5）
torch.backends.cudnn.allow_tf32 = False

from causal_conv1d.causal_conv1d_interface import causal_conv1d_fn, causal_conv1d_ref

TOLS = {  # (rtol, atol) — 与上游测试一致
    torch.float32: (3e-4, 1e-3),
    torch.float16: (3e-3, 5e-3),
    torch.bfloat16: (1e-2, 5e-2),
}


def main() -> None:
    assert torch.cuda.is_available(), "Mars GPU required"
    device = "cuda"
    torch.manual_seed(0)

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for width in (2, 3, 4):
            rtol, atol = TOLS[dtype]
            batch, dim, seqlen = 2, 64, 256
            x = torch.randn(batch, dim, seqlen, dtype=dtype, device=device)
            weight = torch.randn(dim, width, dtype=torch.float32, device=device)
            bias = torch.randn(dim, dtype=torch.float32, device=device)
            grad_out = torch.randn(batch, dim, seqlen, dtype=dtype, device=device)

            # kernel 路径
            x_k = x.clone().requires_grad_()
            w_k = weight.clone().requires_grad_()
            b_k = bias.clone().requires_grad_()
            out = causal_conv1d_fn(x_k, w_k, b_k, activation="silu")
            dx, dw, db = torch.autograd.grad(out, (x_k, w_k, b_k), grad_out)

            # 参考路径（独立克隆输入）
            x_r = x.clone().requires_grad_()
            w_r = weight.clone().requires_grad_()
            b_r = bias.clone().requires_grad_()
            ref = causal_conv1d_ref(x_r, w_r, b_r, activation="silu")
            drx, drw, drb = torch.autograd.grad(ref, (x_r, w_r, b_r), grad_out)

            torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
            torch.testing.assert_close(dx, drx, rtol=rtol, atol=atol)
            torch.testing.assert_close(db, drb, rtol=rtol, atol=atol)
            # dweight 严格口径（TF32 已关闭；定界见 QUICK_START §5）
            torch.testing.assert_close(dw, drw, rtol=1e-3, atol=1e-3)
            print(f"[OK] {str(dtype).split('.')[-1]:>9} width={width} "
                  f"seqlen={seqlen}: fwd/dx/dbias/dweight vs ref PASS")

    print("ALL PASS")


if __name__ == "__main__":
    main()
