#!/usr/bin/env python3
"""causal-conv1d-mars perf baseline (kernel latency + torch reference parity)."""
import statistics
import time

import torch
import torch.nn.functional as F
from causal_conv1d import causal_conv1d_fn

B, D, L, W = 1, 2048, 4096, 4
DT = torch.bfloat16
x = torch.randn(B, D, L, device="cuda", dtype=DT)
w = torch.randn(D, W, device="cuda", dtype=DT)

for _ in range(10):
    y = causal_conv1d_fn(x, w)
torch.cuda.synchronize()
ts = []
for _ in range(30):
    t0 = time.perf_counter()
    causal_conv1d_fn(x, w)
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1000)
y = causal_conv1d_fn(x, w)
yref = F.conv1d(F.pad(x.float(), (W - 1, 0)), w.float().unsqueeze(1), groups=D)
diff = (y.float() - yref).abs().max().item()
print(f"kernel_ms_median={statistics.median(ts):.3f} runs={[round(t,3) for t in ts[:5]]}")
print(f"max_abs_diff_vs_torch_conv1d={diff:.2e}")
print("CC1D_PERF_OK")
