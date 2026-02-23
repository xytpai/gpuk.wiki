```python
import torch
from torch.profiler import profile, ProfilerActivity

def test_gemm(m, n, k, dtype=torch.half):
    a = 2 * (torch.rand(m, k, dtype=dtype) - 0.5)
    b = 2 * (torch.rand(k, n, dtype=dtype) - 0.5)
    c = 2 * (torch.rand(m, n, dtype=dtype) - 0.5)
    a = a.cuda()
    b = b.cuda()
    c = c.cuda()
    with profile(
        activities=[ProfilerActivity.CUDA],
    ) as prof:
        c = torch.addmm(c, a, b, alpha=1.0, beta=0.5)
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=-1)
    print(table)

mnks = [
    [8192, 8192, 8192],
    [4096, 4096, 4096],
    [8192, 8192, 8192],
    [16384, 16384, 16384],
]
for mnk in mnks:
    m, n, k = mnk
    test_gemm(m, n, k)
```
