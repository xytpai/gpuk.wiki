# IR Hierarchy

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

### 2. Pre Grad IR
print `model_`:
https://github.com/pytorch/pytorch/blob/0084d20edc4cb40875a132db4caa8a720365bf3c/torch/_inductor/compile_fx.py#L2465

pattern match is in `pre_grad_passes`.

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

### 3. Post Grad IR (Torch IR)
print `gm`:
https://github.com/pytorch/pytorch/blob/0084d20edc4cb40875a132db4caa8a720365bf3c/torch/_inductor/compile_fx.py#L1313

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
print `out`:
https://github.com/pytorch/pytorch/blob/0084d20edc4cb40875a132db4caa8a720365bf3c/torch/_inductor/graph.py#L1365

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
breakpoint:
https://github.com/pytorch/pytorch/blob/0084d20edc4cb40875a132db4caa8a720365bf3c/torch/_inductor/compile_fx.py#L1452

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
[
StorageBox(
  ConcatKernel(name='buf4', layout=FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1]), inputs=[
    ComputedBuffer(name='buf1', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(...), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), 
    ComputedBuffer(name='buf2', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(...), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), 
    ComputedBuffer(name='buf3', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(...), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None)])
)
]
```

graph.graph_operations

```txt
[
ComputedBuffer(name='buf0', layout=FixedLayout('cuda:0', torch.float32, size=[], stride=[]), data=Reduction(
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
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), 
ComputedBuffer(name='buf1', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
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
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), 
ComputedBuffer(name='buf2', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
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
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), 
ComputedBuffer(name='buf3', layout=NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1]), data=Pointwise(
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
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None), 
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
), _split_size=None, _original_inner_fn=None, _original_ranges=None, _original_reduction_ranges=None)])]
```

graph.graph_buffers: (the same as graph_operations)

### 6. Scheduler: ir_pre_fusion
https://github.com/pytorch/pytorch/blob/0084d20edc4cb40875a132db4caa8a720365bf3c/torch/_inductor/scheduler.py#L2839

```txt
op0: SchedulerNode(ComputedBuffer)
op0.writes = [MemoryDep('buf0', 0, {})]
op0.unmet_dependencies = []
op0.met_dependencies = [MemoryDep('arg0_1', 4*d0 + d1, {d0: 4, d1: 4})]
op0.outputs = [
    buf0: ComputedBuffer
    buf0.layout = FixedLayout('cuda:0', torch.float32, size=[], stride=[])
    buf0.users = [NodeUser(node=SchedulerNode(name='op3'), can_inplace=False, is_weak=False)]
]
op0.group.device = cuda:0
op0.group.iteration = (1, 16)
op0.sizes = ([], [4, 4])
arg0_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf0_layout = FixedLayout('cuda:0', torch.float32, size=[], stride=[])
class op0_loop_body:
    var_ranges = {p0: 4, p1: 4}
    index0 = 4*p0 + p1
    index1 = 0
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg0_1', get_index)
        constant = ops.constant(2.0, torch.float32)
        mul = ops.mul(load, constant)
        constant_1 = ops.constant(5.0, torch.float32)
        mul_1 = ops.mul(mul, constant_1)
        reduction = ops.reduction(torch.float32, torch.float32, 'sum', mul_1)
        get_index_1 = self.get_index('index1')
        store_reduction = ops.store_reduction('buf0', get_index_1, reduction)
        return None


op1: SchedulerNode(ComputedBuffer)
op1.writes = [MemoryDep('buf1', 12*d0 + d1, {d0: 4, d1: 4})]
op1.unmet_dependencies = []
op1.met_dependencies = [MemoryDep('arg0_1', 4*d0 + d1, {d0: 4, d1: 4})]
op1.outputs = [
    buf1: ComputedBuffer
    buf1.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf1.aliases = ['buf4']
    buf1.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
op1.group.device = cuda:0
op1.group.iteration = (16, 1)
op1.sizes = ([4, 4], [])
arg0_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf1_layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
class op1_loop_body:
    var_ranges = {p0: 4, p1: 4}
    index0 = 4*p0 + p1
    index1 = 12*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg0_1', get_index)
        constant = ops.constant(2.0, torch.float32)
        mul = ops.mul(load, constant)
        constant_1 = ops.constant(5.0, torch.float32)
        mul_1 = ops.mul(mul, constant_1)
        get_index_1 = self.get_index('index1')
        store = ops.store('buf1', get_index_1, mul_1, None)
        return store


op2: SchedulerNode(ComputedBuffer)
op2.writes = [MemoryDep('buf2', 12*d0 + d1, {d0: 4, d1: 4})]
op2.unmet_dependencies = []
op2.met_dependencies = [MemoryDep('arg1_1', 4*d0 + d1, {d0: 4, d1: 4})]
op2.outputs = [
    buf2: ComputedBuffer
    buf2.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf2.aliases = ['buf4']
    buf2.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
op2.group.device = cuda:0
op2.group.iteration = (16, 1)
op2.sizes = ([4, 4], [])
arg1_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf2_layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
class op2_loop_body:
    var_ranges = {p0: 4, p1: 4}
    index0 = 4*p0 + p1
    index1 = 12*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg1_1', get_index)
        constant = ops.constant(3.0, torch.float32)
        mul = ops.mul(load, constant)
        get_index_1 = self.get_index('index1')
        store = ops.store('buf2', get_index_1, mul, None)
        return store


op3: SchedulerNode(ComputedBuffer)
op3.writes = [MemoryDep('buf3', 12*d0 + d1, {d0: 4, d1: 4})]
op3.unmet_dependencies = [MemoryDep('buf0', 0, {})]
op3.met_dependencies = [MemoryDep('arg2_1', 4*d0 + d1, {d0: 4, d1: 4})]
op3.outputs = [
    buf3: ComputedBuffer
    buf3.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf3.aliases = ['buf4']
    buf3.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
op3.group.device = cuda:0
op3.group.iteration = (16, 1)
op3.sizes = ([4, 4], [])
arg2_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf0_layout = FixedLayout('cuda:0', torch.float32, size=[], stride=[])
buf3_layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
class op3_loop_body:
    var_ranges = {p0: 4, p1: 4}
    index0 = 4*p0 + p1
    index1 = 0
    index2 = 12*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg2_1', get_index)
        get_index_1 = self.get_index('index1')
        load_1 = ops.load('buf0', get_index_1)
        mul = ops.mul(load, load_1)
        get_index_2 = self.get_index('index2')
        store = ops.store('buf3', get_index_2, mul, None)
        return store


op4: NopKernelSchedulerNode(ConcatKernel)
op4.writes = [StarDep(name='buf4', mode=None)]
op4.unmet_dependencies = 
    [   StarDep(name='buf1', mode=None),
        StarDep(name='buf2', mode=None),
        StarDep(name='buf3', mode=None)]
op4.met_dependencies = []
op4.outputs = [
    buf4: ConcatKernel
    buf4.layout = FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1])
    buf4.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
```

### 7. Scheduler: ir_post_fusion
https://github.com/pytorch/pytorch/blob/0084d20edc4cb40875a132db4caa8a720365bf3c/torch/_inductor/scheduler.py#L2946

```txt
op0_op1_op3: FusedSchedulerNode(SchedulerNode,SchedulerNode,SchedulerNode)
op0_op1_op3.writes = 
    [   MemoryDep('buf0', 0, {}),
        MemoryDep('buf1', 12*d0 + d1, {d0: 4, d1: 4}),
        MemoryDep('buf3', 12*d0 + d1, {d0: 4, d1: 4})]
op0_op1_op3.unmet_dependencies = []
op0_op1_op3.met_dependencies = 
    [   MemoryDep('arg0_1', 4*d0 + d1, {d0: 4, d1: 4}),
        MemoryDep('arg2_1', 4*d0 + d1, {d0: 4, d1: 4})]
op0_op1_op3.outputs = [
    buf0: ComputedBuffer
    buf0.layout = FixedLayout('cuda:0', torch.float32, size=[], stride=[])
    buf0.users = [NodeUser(node=SchedulerNode(name='op3'), can_inplace=False, is_weak=False)]
    buf1: ComputedBuffer
    buf1.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf1.aliases = ['buf4']
    buf1.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
    buf3: ComputedBuffer
    buf3.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf3.aliases = ['buf4']
    buf3.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
op0_op1_op3.snodes[0] =
op0: SchedulerNode(ComputedBuffer)
op0.writes = [MemoryDep('buf0', 0, {})]
op0.unmet_dependencies = []
op0.met_dependencies = [MemoryDep('arg0_1', c0, {c0: 16})]
op0.outputs = [
    buf0: ComputedBuffer
    buf0.layout = FixedLayout('cuda:0', torch.float32, size=[], stride=[])
    buf0.users = [NodeUser(node=SchedulerNode(name='op3'), can_inplace=False, is_weak=False)]
]
op0.group.device = cuda:0
op0.group.iteration = (1, 16)
op0.sizes = ((), (16,))
arg0_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf0_layout = FixedLayout('cuda:0', torch.float32, size=[], stride=[])
class op0_loop_body:
    var_ranges = {p0: 16}
    index0 = p0
    index1 = 0
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg0_1', get_index)
        constant = ops.constant(2.0, torch.float32)
        mul = ops.mul(load, constant)
        constant_1 = ops.constant(5.0, torch.float32)
        mul_1 = ops.mul(mul, constant_1)
        reduction = ops.reduction(torch.float32, torch.float32, 'sum', mul_1)
        get_index_1 = self.get_index('index1')
        store_reduction = ops.store_reduction('buf0', get_index_1, reduction)
        return None
op0_op1_op3.snodes[1] =
op1: SchedulerNode(ComputedBuffer)
op1.writes = [MemoryDep('buf1', 12*c0 + c1, {c0: 4, c1: 4})]
op1.unmet_dependencies = []
op1.met_dependencies = [MemoryDep('arg0_1', c0, {c0: 16})]
op1.outputs = [
    buf1: ComputedBuffer
    buf1.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf1.aliases = ['buf4']
    buf1.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
op1.group.device = cuda:0
op1.group.iteration = (16, 1)
op1.sizes = ((4, 4), ())
arg0_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf1_layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
class op1_loop_body:
    var_ranges = {p0: 4, p1: 4}
    index0 = 4*p0 + p1
    index1 = 12*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg0_1', get_index)
        constant = ops.constant(2.0, torch.float32)
        mul = ops.mul(load, constant)
        constant_1 = ops.constant(5.0, torch.float32)
        mul_1 = ops.mul(mul, constant_1)
        get_index_1 = self.get_index('index1')
        store = ops.store('buf1', get_index_1, mul_1, None)
        return store
op0_op1_op3.snodes[2] =
op3: SchedulerNode(ComputedBuffer)
op3.writes = [MemoryDep('buf3', 12*c0 + c1, {c0: 4, c1: 4})]
op3.unmet_dependencies = [MemoryDep('buf0', 0, {})]
op3.met_dependencies = [MemoryDep('arg2_1', c0, {c0: 16})]
op3.outputs = [
    buf3: ComputedBuffer
    buf3.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf3.aliases = ['buf4']
    buf3.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
op3.group.device = cuda:0
op3.group.iteration = (16, 1)
op3.sizes = ((4, 4), ())
arg2_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf0_layout = FixedLayout('cuda:0', torch.float32, size=[], stride=[])
buf3_layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
class op3_loop_body:
    var_ranges = {p0: 4, p1: 4}
    index0 = 4*p0 + p1
    index1 = 0
    index2 = 12*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg2_1', get_index)
        get_index_1 = self.get_index('index1')
        load_1 = ops.load('buf0', get_index_1)
        mul = ops.mul(load, load_1)
        get_index_2 = self.get_index('index2')
        store = ops.store('buf3', get_index_2, mul, None)
        return store


op2: SchedulerNode(ComputedBuffer)
op2.writes = [MemoryDep('buf2', 12*c0 + c1, {c0: 4, c1: 4})]
op2.unmet_dependencies = []
op2.met_dependencies = [MemoryDep('arg1_1', c0, {c0: 16})]
op2.outputs = [
    buf2: ComputedBuffer
    buf2.layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
    buf2.aliases = ['buf4']
    buf2.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
op2.group.device = cuda:0
op2.group.iteration = (16, 1)
op2.sizes = ((4, 4), ())
arg1_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
buf2_layout = NonOwningLayout('cuda:0', torch.float32, size=[4, 4], stride=[12, 1])
class op2_loop_body:
    var_ranges = {p0: 4, p1: 4}
    index0 = 4*p0 + p1
    index1 = 12*p0 + p1
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('arg1_1', get_index)
        constant = ops.constant(3.0, torch.float32)
        mul = ops.mul(load, constant)
        get_index_1 = self.get_index('index1')
        store = ops.store('buf2', get_index_1, mul, None)
        return store


op4: NopKernelSchedulerNode(ConcatKernel)
op4.writes = [StarDep(name='buf4', mode=None)]
op4.unmet_dependencies = 
    [   StarDep(name='buf1', mode=None),
        StarDep(name='buf2', mode=None),
        StarDep(name='buf3', mode=None)]
op4.met_dependencies = []
op4.outputs = [
    buf4: ConcatKernel
    buf4.layout = FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1])
    buf4.users = [
        NodeUser(node=NopKernelSchedulerNode(name='op4'), can_inplace=False, is_weak=False),
        NodeUser(node=OUTPUT, can_inplace=False, is_weak=False),
    ]
]
```

# How to integrate CuteDSL Template

Take `CuteDSL` as an example, we should create an IR node that inherits from `TemplateBuffer` at `torch/_inductor/ir.py`:

```python
class TemplateBuffer(OperationBuffer):
    """
    Represents a Triton (in the future other type) of template operator
    that we can fuse an epilogue onto.
    """
    ...

class CuteDSLTemplateBuffer(TemplateBuffer):
    """
    Buffer for CuteDSL (CUTLASS Python DSL) template kernels.
    Similar to other template buffers but specialized for CuteDSL operations.
    """

    def __init__(
        self,
        layout: Layout,
        inputs: Sequence[IRNode],
        make_kernel_render: Callable[_P, _T],
        template: Any,
        mutated_inputs: Optional[Iterable[IRNode]] = None,
    ) -> None:
        super().__init__(layout, inputs, make_kernel_render)
        self.template = template
        self.mutated_inputs = mutated_inputs
        self.outputs: list[Buffer] = [self]

        if mutated_inputs is not None:
            assert isinstance(self.inputs[0], IRNode), type(self.inputs[0])
            device = self.inputs[0].get_device()
            self.outputs += [
                MutationOutput(NoneLayout(device=device), buf, self)
                for buf in mutated_inputs
            ]

    def get_outputs(self) -> list[Buffer]:
        return self.outputs
```

Notice that the code generation logic is in `torch/_inductor/scheduler.py::Scheduler::_codegen`. Now we want to figure out which line is the exact place to integrate code generation.

```python
if node.is_template():
    prologue, template_node, epilogue = node.get_prologue_template_epilogue(
        list(node.get_nodes())
    )
    # pyrefly: ignore [unbound-name]
    self.get_backend(device).codegen_template(template_node, epilogue, prologue)
```

Here `self.get_backend(device)` produces `torch._inductor.codegen.cuda_combined_scheduling.CUDACombinedScheduling` object which is defined at `cuda_combined_scheduling.py`. the glue code is like this:

```python
class CUDACombinedScheduling(BaseScheduling):
    """
    Scheduler for CUDA Kernels, which delegates calls as appropriate
    to the CUDA-C++ and Triton Schedulers, which both work for CUDA devices
    and use a unified-wrapper for codegen.

    If Scheduling code needs to be specialized for the case of mixed Triton / CUDA C++ code,
    this would also be the place to do it.
    """

    def __init__(self, scheduler: Optional[Scheduler]) -> None:
        super().__init__(scheduler)
        self._triton_scheduling = TritonScheduling(scheduler)
        self._cutedsl_scheduling = CuteDSLScheduling(scheduler)

    def choose_node_backend(self, node: BaseSchedulerNode) -> BaseScheduling:
        if self._cutedsl_scheduling.is_cutedsl_template(node):
            return self._cutedsl_scheduling
        return self._triton_scheduling

    def can_fuse_vertical(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        # CuteDSL doesn't support vertical fusion currently
        if self._cutedsl_scheduling.is_cutedsl_template(
            node1
        ) or self._cutedsl_scheduling.is_cutedsl_template(node2):
            return False
        return self._triton_scheduling.can_fuse_vertical(node1, node2)

    def can_fuse_horizontal(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        for node in (node1, node2):
            if self._cutedsl_scheduling.is_cutedsl_template(node):
                return self._cutedsl_scheduling.can_fuse_horizontal(
                    node1, node2
                )  # always False at the moment
        return self._triton_scheduling.can_fuse_horizontal(node1, node2)

    def codegen_template(
        self,
        template_node: BaseSchedulerNode,
        epilogue_nodes: Sequence[BaseSchedulerNode],
        prologue_nodes: Sequence[BaseSchedulerNode],
    ) -> Optional[str]:
        if self._cutedsl_scheduling.is_cutedsl_template(template_node):
            # TODO remove this when we add epilogue support
            assert not epilogue_nodes
            assert not prologue_nodes
            return self._cutedsl_scheduling.codegen_template(
                template_node, epilogue_nodes, prologue_nodes
            )
        else:
            return self._triton_scheduling.codegen_template(
                template_node, epilogue_nodes, prologue_nodes
            )
```

To interact with `torch.compile`, we need to write a template kernel and wrapped it with `CuteDSLTemplate`:

```python
template_source = """
@cute.kernel
def {{kernel_name}}_kernel(A, B, C):
    # Your CUTLASS kernel logic here
    pass

{{def_kernel("A", "B", "C")}}
    # Call the kernel
    {{kernel_name}}_kernel(A, B, C)
    return C
"""

my_template = CuteDSLTemplate(
    name="my_gemm",
    source=template_source,
)
```

Then, patch the lowering dict like:

```python
def cutedsl_add_lowering(a: TensorBox, b: TensorBox) -> TensorBox:
    choices = []
    error = template.maybe_append_choice(
        choices, input_nodes=[a, b], layout=a.get_layout(), 
        THREADS_PER_BLOCK=256,
    )
    if error or not choices:
        default_lowering = lowerings[torch.ops.aten.add.Tensor]
        return default_lowering(a, b)
    # Use the single choice directly (no autotuning)
    return choices[0].output_node()

with patch.dict(lowerings, {torch.ops.aten.add.Tensor: cutedsl_add_lowering}):
    # patch lowerings
```

Templates use Jinja2 syntax with these available hooks:

- `{{kernel_name}}` - Unique kernel identifier
- `{{def_kernel(args...)}}` - Generates kernel function signature and argument handling
- `{{input_nodes}}` - List of input buffers
- `{{output_node}}` - Output buffer
- `{{gen_defines()}}` - Generates autotunable parameter definitions with proper CuteDSL typing

We can learn it from `test_cutedsl_template.py`. Another example for autotune template kernel is shown below:

```python
def cutedsl_add_lowering(a: TensorBox, b: TensorBox) -> TensorBox:
    choices = []

    # Add multiple variants with different thread counts for autotuning
    thread_variants = [128, 256, 512]
    for threads in thread_variants:
        error = template.maybe_append_choice(
            choices, input_nodes=[a, b], layout=a.get_layout(),
            THREADS_PER_BLOCK=threads,
        )
        if error: # Skip this variant if it fails
            continue

    # Use autotuning to select the best variant
    return autotune_select_algorithm(
        "cutedsl_add_autotune",
        choices,
        [a, b],
        a.get_layout(),
    )
```
