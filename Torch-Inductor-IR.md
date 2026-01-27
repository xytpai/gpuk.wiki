### 1. Origin code

```python
import torch

@torch.compile
def workload(x, y, z):
    x = x * 2 * 5
    y = y * 3
    z = z * x.sum()
    out = torch.cat([x, y, z], dim=-1)
    return out

if __name__ == '__main__':
    x = torch.rand(4, 4).cuda()
    y = torch.rand(4, 4).cuda()
    z = torch.rand(4, 4).cuda()
    out = workload(x, y, z)
```

### 2. Torch IR

```txt
def forward(self, L_x_ : torch.Tensor, L_y_ : torch.Tensor, L_z_ : torch.Tensor):
    l_x_ = L_x_
    l_y_ = L_y_
    l_z_ = L_z_
    mul = l_x_ * 2;  l_x_ = None
    x = mul * 5;  mul = None
    y = l_y_ * 3;  l_y_ = None
    sum_1 = x.sum()
    z = l_z_ * sum_1;  l_z_ = sum_1 = None
    out = torch.cat([x, y, z], dim = -1);  x = y = z = None
    return (out,)
```

### 3. Post Gard IR

```txt
def forward(self, arg0_1, arg1_1, arg2_1):
    mul_2 = torch.ops.aten.mul.Tensor(arg1_1, 3);  arg1_1 = None
    mul = torch.ops.aten.mul.Tensor(arg0_1, 2);  arg0_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(mul, 5);  mul = None
    sum_1 = torch.ops.aten.sum.default(mul_1)
    mul_3 = torch.ops.aten.mul.Tensor(arg2_1, sum_1);  arg2_1 = sum_1 = None
    cat = torch.ops.aten.cat.default([mul_1, mul_2, mul_3], -1);  mul_1 = mul_2 = mul_3 = None
    return (cat,)
```

### 4. Lowering outputs (every node)

```txt
0. TensorBox(StorageBox(
  Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg1_1, i1 + 4 * i0)
        tmp1 = ops.constant(3, torch.float32)
        tmp2 = tmp0 * tmp1
        return tmp2
    ,
    ranges=[4, 4],
    origin_node=None,
    origins=OrderedSet([mul_2]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 9, in workload,
        y = y * 3,
    ,
    }
  )
))

1. TensorBox(StorageBox(
  Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg0_1, i1 + 4 * i0)
        tmp1 = ops.constant(2, torch.float32)
        tmp2 = tmp0 * tmp1
        return tmp2
    ,
    ranges=[4, 4],
    origin_node=None,
    origins=OrderedSet([mul]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
        x = x * 2 * 5,
    ,
    }
  )
))

2. TensorBox(StorageBox(
  Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg0_1, i1 + 4 * i0)
        tmp1 = ops.constant(2, torch.float32)
        tmp2 = tmp0 * tmp1
        tmp3 = ops.constant(5, torch.float32)
        tmp4 = tmp2 * tmp3
        return tmp4
    ,
    ranges=[4, 4],
    origin_node=None,
    origins=OrderedSet([mul_1, mul]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
        x = x * 2 * 5,
    ,
    }
  )
))

3. TensorBox(StorageBox(
  ComputedBuffer(name='buf0', layout=FlexibleLayout('cuda:0', torch.float32, size=[], stride=[]), data=Reduction(
    'cuda',
    torch.float32,
    def inner_fn(index, rindex):
        r0_0, r0_1 = rindex
        tmp0 = ops.load(arg0_1, r0_1 + 4 * r0_0)
        tmp1 = ops.constant(2, torch.float32)
        tmp2 = tmp0 * tmp1
        tmp3 = ops.constant(5, torch.float32)
        tmp4 = tmp2 * tmp3
        return tmp4
    ,
    ranges=[],
    reduction_ranges=[4, 4],
    reduction_type=sum,
    origin_node=None,
    origins=OrderedSet([sum_1, mul_1, mul]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 10, in workload,
        z = z * x.sum(),
    ,
    },
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
        x = x * 2 * 5,
    ,
    }
  ), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None)
))

4. TensorBox(StorageBox(
  Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg2_1, i1 + 4 * i0)
        tmp1 = ops.load(buf0, 0)
        tmp2 = tmp0 * tmp1
        return tmp2
    ,
    ranges=[4, 4],
    origin_node=None,
    origins=OrderedSet([mul_3]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 10, in workload,
        z = z * x.sum(),
    ,
    }
  )
))

5. TensorBox(StorageBox(
  ConcatKernel(name='buf4', layout=FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1]), inputs=[ComputedBuffer(name='buf1', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg0_1, i1 + 4 * i0)
        tmp1 = ops.constant(2, torch.float32)
        tmp2 = tmp0 * tmp1
        tmp3 = ops.constant(5, torch.float32)
        tmp4 = tmp2 * tmp3
        return tmp4
    ,
    ranges=[4, 4],
    origin_node=mul_1,
    origins=OrderedSet([mul_1, mul]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
        x = x * 2 * 5,
    ,
    }
  ), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf2', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg1_1, i1 + 4 * i0)
        tmp1 = ops.constant(3, torch.float32)
        tmp2 = tmp0 * tmp1
        return tmp2
    ,
    ranges=[4, 4],
    origin_node=mul_2,
    origins=OrderedSet([mul_2]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 9, in workload,
        y = y * 3,
    ,
    }
  ), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf3', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg2_1, i1 + 4 * i0)
        tmp1 = ops.load(buf0, 0)
        tmp2 = tmp0 * tmp1
        return tmp2
    ,
    ranges=[4, 4],
    origin_node=mul_3,
    origins=OrderedSet([mul_3]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 10, in workload,
        z = z * x.sum(),
    ,
    }
  ), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None)])
))
```

### 5. Inductor IR

graph.graph_inputs

```txt
{
'arg0_1': TensorBox(StorageBox(
  InputBuffer(name='arg0_1', layout=FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1]))
)), 
'arg1_1': TensorBox(StorageBox(
  InputBuffer(name='arg1_1', layout=FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1]))
)), 
'arg2_1': TensorBox(StorageBox(
  InputBuffer(name='arg2_1', layout=FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1]))
))}
```

graph.graph_outputs

```txt
[StorageBox(
  ConcatKernel(name='buf4', layout=FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1]), inputs=[ComputedBuffer(name='buf1', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg0_1, i1 + 4 * i0)
        tmp1 = ops.constant(2, torch.float32)
        tmp2 = tmp0 * tmp1
        tmp3 = ops.constant(5, torch.float32)
        tmp4 = tmp2 * tmp3
        return tmp4
    ,
    ranges=[4, 4],
    origin_node=mul_1,
    origins=OrderedSet([mul_1, mul]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
        x = x * 2 * 5,
    ,
    }
  ), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf2', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg1_1, i1 + 4 * i0)
        tmp1 = ops.constant(3, torch.float32)
        tmp2 = tmp0 * tmp1
        return tmp2
    ,
    ranges=[4, 4],
    origin_node=mul_2,
    origins=OrderedSet([mul_2]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 9, in workload,
        y = y * 3,
    ,
    }
  ), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf3', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
    'cuda',
    torch.float32,
    def inner_fn(index):
        i0, i1 = index
        tmp0 = ops.load(arg2_1, i1 + 4 * i0)
        tmp1 = ops.load(buf0, 0)
        tmp2 = tmp0 * tmp1
        return tmp2
    ,
    ranges=[4, 4],
    origin_node=mul_3,
    origins=OrderedSet([mul_3]),
    stack_traces = {,
      File "/home/xytpai/workspace/test_compile.py", line 10, in workload,
        z = z * x.sum(),
    ,
    }
  ), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None)])
)]
```

graph.graph_operations

```txt
[ComputedBuffer(name='buf0', layout=FixedLayout('cuda:0', torch.float32, size=[], stride=[]), data=Reduction(
  'cuda',
  torch.float32,
  def inner_fn(index, rindex):
      r0_0, r0_1 = rindex
      tmp0 = ops.load(arg0_1, r0_1 + 4 * r0_0)
      tmp1 = ops.constant(2, torch.float32)
      tmp2 = tmp0 * tmp1
      tmp3 = ops.constant(5, torch.float32)
      tmp4 = tmp2 * tmp3
      return tmp4
  ,
  ranges=[],
  reduction_ranges=[4, 4],
  reduction_type=sum,
  origin_node=sum_1,
  origins=OrderedSet([sum_1, mul_1, mul]),
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 10, in workload,
      z = z * x.sum(),
  ,
  },
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
      x = x * 2 * 5,
  ,
  }
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf1', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
  'cuda',
  torch.float32,
  def inner_fn(index):
      i0, i1 = index
      tmp0 = ops.load(arg0_1, i1 + 4 * i0)
      tmp1 = ops.constant(2, torch.float32)
      tmp2 = tmp0 * tmp1
      tmp3 = ops.constant(5, torch.float32)
      tmp4 = tmp2 * tmp3
      return tmp4
  ,
  ranges=[4, 4],
  origin_node=mul_1,
  origins=OrderedSet([mul_1, mul]),
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
      x = x * 2 * 5,
  ,
  }
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf2', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
  'cuda',
  torch.float32,
  def inner_fn(index):
      i0, i1 = index
      tmp0 = ops.load(arg1_1, i1 + 4 * i0)
      tmp1 = ops.constant(3, torch.float32)
      tmp2 = tmp0 * tmp1
      return tmp2
  ,
  ranges=[4, 4],
  origin_node=mul_2,
  origins=OrderedSet([mul_2]),
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 9, in workload,
      y = y * 3,
  ,
  }
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf3', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
  'cuda',
  torch.float32,
  def inner_fn(index):
      i0, i1 = index
      tmp0 = ops.load(arg2_1, i1 + 4 * i0)
      tmp1 = ops.load(buf0, 0)
      tmp2 = tmp0 * tmp1
      return tmp2
  ,
  ranges=[4, 4],
  origin_node=mul_3,
  origins=OrderedSet([mul_3]),
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 10, in workload,
      z = z * x.sum(),
  ,
  }
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ConcatKernel(name='buf4', layout=FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1]), inputs=[ComputedBuffer(name='buf1', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
  'cuda',
  torch.float32,
  def inner_fn(index):
      i0, i1 = index
      tmp0 = ops.load(arg0_1, i1 + 4 * i0)
      tmp1 = ops.constant(2, torch.float32)
      tmp2 = tmp0 * tmp1
      tmp3 = ops.constant(5, torch.float32)
      tmp4 = tmp2 * tmp3
      return tmp4
  ,
  ranges=[4, 4],
  origin_node=mul_1,
  origins=OrderedSet([mul_1, mul]),
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 8, in workload,
      x = x * 2 * 5,
  ,
  }
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf2', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
  'cuda',
  torch.float32,
  def inner_fn(index):
      i0, i1 = index
      tmp0 = ops.load(arg1_1, i1 + 4 * i0)
      tmp1 = ops.constant(3, torch.float32)
      tmp2 = tmp0 * tmp1
      return tmp2
  ,
  ranges=[4, 4],
  origin_node=mul_2,
  origins=OrderedSet([mul_2]),
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 9, in workload,
      y = y * 3,
  ,
  }
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), ComputedBuffer(name='buf3', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
  'cuda',
  torch.float32,
  def inner_fn(index):
      i0, i1 = index
      tmp0 = ops.load(arg2_1, i1 + 4 * i0)
      tmp1 = ops.load(buf0, 0)
      tmp2 = tmp0 * tmp1
      return tmp2
  ,
  ranges=[4, 4],
  origin_node=mul_3,
  origins=OrderedSet([mul_3]),
  stack_traces = {,
    File "/home/xytpai/workspace/test_compile.py", line 10, in workload,
      z = z * x.sum(),
  ,
  }
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None)])]
```

graph.graph_buffers: (the same as graph_operations)
