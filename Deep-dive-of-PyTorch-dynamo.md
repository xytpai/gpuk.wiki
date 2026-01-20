Note: PyTorch Dynamo is a graph extractor.

# 1. Entrance of torch compile

When use the following code:

```python
model_opt = torch.compile(model)
```

Now you are entering `pytorch/torch/__init__.py:compile`.

```python
def compile(...):
    ...
    if backend == "inductor":
        if use_aoti:
            backend = _TorchCompileAOTInductorWrapper(mode, options, dynamic)
        else:
            backend = _TorchCompileInductorWrapper(mode, options, dynamic)
    else:
        backend = _TorchCompileWrapper(backend, mode, options, dynamic)

    return torch._dynamo.optimize(
        backend=backend,
        nopython=fullgraph,
        dynamic=dynamic,
        disable=disable,
        guard_filter_fn=guard_filter_fn,
    )(model)  # type: ignore[return-value]
```

There are three backend wrappers here:
- _TorchCompileInductorWrapper (standard inductor JIT)
- _TorchCompileAOTInductorWrapper (for AOT export)
- _TorchCompileWrapper (generic wrapper e.g. eager, aot_eager, xla, onnxrt)

Let's take a look at `torch._dynamo.optimize`:

```python
def _optimize(...):
    # The main entrypoint of TorchDynamo.  Do graph capture and call
    # backend() to optimize extracted graphs.
    return _optimize_catch_errors(
        convert_frame.convert_frame(
            # pyrefly: ignore [bad-argument-type]
            backend,
            hooks,
            package=package,
        ),
        hooks,
        backend_ctx_ctor,
        fullgraph=False,
        error_on_graph_break=error_on_graph_break
        and not config.debug_force_graph_break_on_leaf_return,
        dynamic=dynamic,
        compiler_config=(
            backend.get_compiler_config()
            if hasattr(backend, "get_compiler_config")
            else None
        ),
        rebuild_ctx=rebuild_ctx,
        package=package,
    )
```

The `convert_frame` uses the backend like `_TorchCompileInductorWrapper`.
Now we can see in `_TorchCompileInductorWrapper` the code is like that:

```python
class _TorchCompileInductorWrapper:
    def __call__(self, model_, inputs_):
        # model_ is torch.fx.graph_module.GraphModule
        # inputs_ is a Tensor list
        from torch._inductor.compile_fx import compile_fx
        return compile_fx(model_, inputs_, config_patches=self.config)
```

Let me just introduce `torch.fx.graph_module`, for a eager code like that:

```python
@torch.compile
def workload(x, y, z):
    x = x * 2
    y = y * 3
    z = z * 4
    out = torch.cat([x, y, z], dim=-1)
    return out
```

the corresponding graph module is like that:

```txt
def forward(self, L_x_ : torch.Tensor, L_y_ : torch.Tensor, L_z_ : torch.Tensor):
    l_x_ = L_x_
    l_y_ = L_y_
    l_z_ = L_z_
    x = l_x_ * 2;  l_x_ = None
    y = l_y_ * 3;  l_y_ = None
    z = l_z_ * 4;  l_z_ = None
    out = torch.cat([x, y, z], dim = -1);  x = y = z = None
    return (out,)
```

And the default example tensors are initialized as shape fp32(3,3)

So how does `compile_fx` called? Let's look at `_optimize_catch_errors`, the code is like that:

```python
def _optimize_catch_errors(
    compile_fn: convert_frame.ConvertFrameProtocol,
    hooks: Hooks, ...
) -> OptimizeContext:
    return OptimizeContext(
        convert_frame.catch_errors_wrapper(compile_fn, hooks),
        hooks=hooks,
    )
```

The `OptimizeContext.__call__(model)` just returns optimized model caller, so when the model wrapped with torch.compile, we run the code like
`OptimizeContext.__call__(model)(inputs)`.

Moves into `OptimizeContext`:

```python
class OptimizeContext(_TorchDynamoContext):
    ...

class _TorchDynamoContext:
    def __call__(self, fn: Any) -> Any:
        fn = innermost_fn(fn)

        if isinstance(fn, torch.nn.Module):
            mod = fn
            new_mod = OptimizedModule(mod, self)
            # self.forward = self.dynamo_ctx(self._orig_mod.__call__)
            new_mod._torchdynamo_orig_callable = mod.forward
            return new_mod

        def compile_wrapper(*args: Any, **kwargs: Any) -> Any:
            prior = set_eval_frame(None)
            ...
            set_eval_frame(_callback_from_stance(self.callback))
            try:
                return fn(*args, **kwargs)
            finally:
                set_eval_frame(prior)
        return compile_wrapper

def _callback_from_stance(callback: DynamoCallback) -> DynamoCallback:
    if _stance.stance == "default":
        return _create_wrapped_callback(get_compiler_fn(_stance.backend))
    elif _stance.stance == "force_eager":
        # disable
        return None
    ...
```

The `set_eval_frame` just add a hook into eval frame stage, so we can execute `opt_fn = compile_fx(fn)` and change the python bytecode to run `opt_fn` when in eval frame stage.

# 2. Callback in eval frame stage

The callback is created through `convert_frame.convert_frame_assert` method.

```python
def convert_frame_assert(
    compiler_fn: CompilerFn,
    one_graph: bool = True,
    export: bool = False,
    export_constraints: Optional[typing.Never] = None,
    package: Optional[CompilePackage] = None,
) -> ConvertFrameAssert:
    """Fully convert a frame into an FX graph, raising an exception if we fail."""
    with compile_context(CompileContext(compile_id)):
        result = _compile(
            frame.f_code,
            frame.f_globals,
            frame.f_locals,
            frame.f_builtins,
            compile_fn,
            ...
        )
    return result
```

So in callback function we executed:
- run `_compile` to decode frame object
- run `comple_fx` to compile
- modify bytecode to run the compiled function


To see the python instruction bytecode we can use `torch_logging.set_logs(bytecode=True)`:

```python
import torch
torch._logging.set_logs(bytecode=True)

@torch.compile
def workload(x, y, z):
    x = x * 2
    y = y * 3
    z = z * 4
    out = torch.cat([x, y, z], dim=-1)
    return out

if __name__ == '__main__':
    x = torch.rand(4, 4).cuda()
    y = torch.rand(4, 4).cuda()
    z = torch.rand(4, 4).cuda()
    out = workload(x, y, z)
```

```txt
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] ORIGINAL BYTECODE workload /home/yuxu/test_compile.py line 4 
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]   4           RESUME                   0
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]   6           LOAD_FAST                0 (x)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               1 (2)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_OP                5 (*)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               0 (x)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]   7           LOAD_FAST                1 (y)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               2 (3)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_OP                5 (*)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               1 (y)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]   8           LOAD_FAST                2 (z)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (4)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_OP                5 (*)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               2 (z)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]   9           LOAD_GLOBAL              0 (torch)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR                2 (cat)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST_LOAD_FAST      1 (x, y)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                2 (z)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               3
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               4 (-1)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               5 (('dim',))
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL_KW                  2
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               3 (out)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  10           LOAD_FAST                3 (out)
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               RETURN_VALUE
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:12:42.077000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] MODIFIED BYTECODE workload /home/yuxu/test_compile.py line 4 
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]   4           RESUME                   0
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL              5 (__compiled_fn_1_9da0e962_4427_446f_8159_66091d0e4d6f + NULL)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL              6 (__import_torch_dot__dynamo_dot_utils)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR                8 (record_pregraph_bytecode_enter)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               5 (tmp_1)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     0
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               6 (tmp_2)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                0 (x)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                1 (y)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                2 (z)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL              6 (__import_torch_dot__dynamo_dot_utils)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               10 (record_pregraph_bytecode_exit)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               7 (tmp_3)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                6 (tmp_2)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     1
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     3
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               4 (graph_out_0)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               0
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                4 (graph_out_0)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               6 (0)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               0
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               0
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               0
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LIST_EXTEND              2
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               DELETE_FAST              4 (graph_out_0)
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     3
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:12:42.798000 1830079 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               RETURN_VALUE
```

Another example with graph break:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
torch._logging.set_logs(bytecode=True)

class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mm = nn.Linear(32, 32)
    def forward(self, x):
        return F.relu(self.mm(x))

class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = ToyBlock()
        self.block2 = ToyBlock()
    def forward(self, data):
        data = self.block2(data)
        data = data * 2
        if (data*5).mean() > 0: # graph break
            pred = self.block(data)
        else:
            pred = self.block(data)
            pred = F.gelu(pred)
        return pred.sum()

if __name__ == '__main__':
    model = ToyNet()
    model_opt = torch.compile(model)
    input = torch.rand(32, 32)
    output = model_opt(input)
```

```txt
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] ORIGINAL BYTECODE forward /home/yuxu/test_compile.py line 45 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  45           RESUME                   0
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  46           LOAD_FAST                0 (self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR                1 (block2 + NULL|self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                1 (data)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     1
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               1 (data)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  47           LOAD_FAST                1 (data)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               1 (2)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_OP                5 (*)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               1 (data)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  48           LOAD_FAST                1 (data)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               2 (5)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_OP                5 (*)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR                3 (mean + NULL|self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     0
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COMPARE_OP             148 (bool(>))
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_JUMP_IF_FALSE       33 (to L1)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  49           LOAD_FAST                0 (self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR                5 (block + NULL|self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                1 (data)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     1
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               2 (pred)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  53           LOAD_FAST                2 (pred)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               11 (sum + NULL|self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     0
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               RETURN_VALUE
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  51   L1:     LOAD_FAST                0 (self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR                5 (block + NULL|self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                1 (data)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     1
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               2 (pred)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  52           LOAD_GLOBAL              6 (F)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR                8 (gelu)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                2 (pred)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     1
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               2 (pred)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  53           LOAD_FAST                2 (pred)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               11 (sum + NULL|self)
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     0
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               RETURN_VALUE
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:20:39.643000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
W0120 10:21:13.212000 1835175 pytorch/torch/_inductor/debug.py:519] [0/0] model__0_forward_1 debug trace: /home/yuxu/torch_compile_debug/run_2026_01_20_10_20_39_645402-pid_1835175/torchinductor/model__0_forward_1.0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] MODIFIED BYTECODE forward /home/yuxu/test_compile.py line 45 
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  45           RESUME                   0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL             17 (__compiled_fn_1_1557aaee_cdf6_45e1_bada_138154875536 + NULL)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL             18 (__import_torch_dot__dynamo_dot_utils)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               20 (record_pregraph_bytecode_enter)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               4 (tmp_1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               5 (tmp_2)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                0 (self)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               22 (_modules)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               4 ('block2')
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               22 (_modules)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               5 ('mm')
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               24 (_parameters)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               6 (tmp_3)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               6 ('weight')
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                6 (tmp_3)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               7 ('bias')
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                1 (data)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL             18 (__import_torch_dot__dynamo_dot_utils)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_ATTR               26 (record_pregraph_bytecode_exit)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               7 (tmp_4)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                5 (tmp_2)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL                     3
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_FAST               3 (graph_out_0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_TUPLE              0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                3 (graph_out_0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                3 (graph_out_0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               8 (1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               8 (1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SLICE
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_FAST                0 (self)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LIST_EXTEND              2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               DELETE_FAST              3 (graph_out_0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               TO_BOOL
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]  48           POP_JUMP_IF_FALSE       74 (to L1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_SLICE
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               8 (1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               0 (None)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_SLICE
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     3
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL             28 (__resume_at_92_2)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     3
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               9 (-1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               9 (-1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               DELETE_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     3
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LIST_EXTEND              1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL_FUNCTION_EX         0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               RETURN_VALUE
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]       L1:     BUILD_LIST               0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_SLICE
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               8 (1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               0 (None)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               STORE_SLICE
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     3
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               POP_TOP
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_GLOBAL             30 (__resume_at_158_3)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     3
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               COPY                     1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               9 (-1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LOAD_CONST               9 (-1)
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               DELETE_SUBSCR
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     3
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               BUILD_LIST               2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               LIST_EXTEND              1
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               PUSH_NULL
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               SWAP                     2
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               CALL_FUNCTION_EX         0
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode]               RETURN_VALUE
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:21:13.237000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [0/0] [__bytecode] 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] ORIGINAL BYTECODE torch_dynamo_resume_in_forward_at_48 /home/yuxu/test_compile.py line 48 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]  48           RESUME                   0
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               4 (True)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               5 (__is_tracing_resume_prologue)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               5 (False)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               5 (__is_tracing_resume_prologue)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               JUMP_FORWARD            46 (to L1)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               RESUME                   0
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                2 (self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR                1 (block2 + NULL|self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                3 (data)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     1
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               3 (data)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                3 (data)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               1 (2)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BINARY_OP                5 (*)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               3 (data)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                3 (data)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               2 (5)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BINARY_OP                5 (*)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR                3 (mean + NULL|self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     0
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               COMPARE_OP             148 (bool(>))
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               POP_JUMP_IF_FALSE       33 (to L2)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]  49   L1:     LOAD_FAST                2 (self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR                5 (block + NULL|self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                3 (data)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     1
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               4 (pred)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]  53           LOAD_FAST                4 (pred)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR               11 (sum + NULL|self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     0
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               RETURN_VALUE
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]  51   L2:     LOAD_FAST                2 (self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR                5 (block + NULL|self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                3 (data)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     1
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               4 (pred)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]  52           LOAD_GLOBAL              6 (F)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR                8 (gelu)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               PUSH_NULL
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                4 (pred)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     1
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               4 (pred)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]  53           LOAD_FAST                4 (pred)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR               11 (sum + NULL|self)
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     0
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               RETURN_VALUE
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
V0120 10:21:13.281000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
W0120 10:21:14.155000 1835175 pytorch/torch/_inductor/debug.py:519] [1/0] model__1_forward_4 debug trace: /home/yuxu/torch_compile_debug/run_2026_01_20_10_20_39_645402-pid_1835175/torchinductor/model__1_forward_4.1
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] MODIFIED BYTECODE torch_dynamo_resume_in_forward_at_48 /home/yuxu/test_compile.py line 48 
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]  48           RESUME                   0
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_GLOBAL             17 (__compiled_fn_5_33697cad_1ad8_4c8a_8711_636f4bec689a + NULL)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_GLOBAL             18 (__import_torch_dot__dynamo_dot_utils)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR               20 (record_pregraph_bytecode_enter)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               COPY                     1
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               7 (tmp_1)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               PUSH_NULL
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     0
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               8 (tmp_2)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                2 (self)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR               22 (_modules)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               6 ('block')
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR               22 (_modules)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               7 ('mm')
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR               24 (_parameters)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               COPY                     1
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               9 (tmp_3)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               8 ('weight')
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                9 (tmp_3)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               9 ('bias')
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                3 (data)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_GLOBAL             18 (__import_torch_dot__dynamo_dot_utils)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_ATTR               26 (record_pregraph_bytecode_exit)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               COPY                     1
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST              10 (tmp_4)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               PUSH_NULL
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                8 (tmp_2)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     1
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               POP_TOP
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               CALL                     3
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               STORE_FAST               6 (graph_out_0)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BUILD_LIST               0
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_FAST                6 (graph_out_0)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LOAD_CONST               3 (0)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BINARY_SUBSCR
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BUILD_LIST               0
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BUILD_LIST               0
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               SWAP                     2
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BUILD_LIST               0
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               LIST_EXTEND              2
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               POP_TOP
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               BUILD_LIST               1
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               SWAP                     2
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               DELETE_FAST              6 (graph_out_0)
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               SWAP                     3
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               POP_TOP
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               POP_TOP
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode]               RETURN_VALUE
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
V0120 10:21:14.167000 1835175 pytorch/torch/_dynamo/convert_frame.py:1465] [1/0] [__bytecode] 
```

For more logs we can use:

```python
torch._logging.set_logs(bytecode=True, guards=True, graph_breaks=True, output_code=True)
```

# 3. Bytecode transformation

```python
# 然后使用下面函数完成 python instructions 的更改 
# (同时 trace 所有调用到 fx.graph 并在 graph break 的时候呼出 compile_fx)
# 最后交给 python 虚拟机运行

# 整个 dynamo 核心入口在 _dynamo/symbolic_convert.py:InstructionTranslator.run
def run(self):
  with self.run_ctx_mgr():
    try:
      self.output.push_tx(self)
      while (
        self.instruction_pointer is not None
        and not self.output.should_exit
        and self.step()
      ):
        pass
    except Exception as e:
      raise
    finally:
      self.output.pop_tx()
      # Cleanup the outputGraph to delete the held tensors. We perform the
      # cleanup only for InstructionTranslator and not
      # InliningInstructionTranslator. The InliningInstructionTranslator
      # mutates the output object and is restored to original state if
      # there was an exception.
      if isinstance(self, InstructionTranslator):
        self.output.cleanup()

# 以上 self.step() 执行的是 getattr(self, inst.opname)(inst) , 即逐个处理字节码
# 我们可以通过查看 InstructionTranslatorBase 对应的方法找到细节

# 重点看以下几种情况:
```

### 3.1 LOAD_FAST

```python
# LOAD_FAST
# 主要读一些 Variable 压入栈
def LOAD_FAST(self, inst):
  self.push(self.symbolic_locals[inst.argval])
# 上面的 symbolic_locals 的构造方式如下:
self.symbolic_locals = collections.OrderedDict(
  (
    k,
    VariableBuilder(
      self,
      LocalSource(k, cell_or_freevar=k in cells_and_freevars_set),
    )(f_locals[k]),
  ) for k in vars if k in f_locals
)
# 其中 f_locals 是一个 Dict, 保存当前帧局部变量
# _dynamo/variables/builder.py:VariableBuilder 把当前变量生成一个 wrapper 类型
# 如何选择 wrapper 类型参见 _dynamo/variables/builder.py:VariableBuilder._wrap


# 1. 如果是一个 Tensor
def wrap_tensor(self, value: torch.Tensor):
  tensor_variable = wrap_fx_proxy_cls(
        target_cls=TensorVariable,
        tx=self.tx,
        proxy=tensor_proxy,
        example_value=value,
        **options)
  return tensor_variable
# 这里 wrap_fx_proxy_cls 会把当前 f_locals 里的 tensor 当作 example_value
# 并生成一个 fake tensor (或者clone一个)
# https://pytorch.org/docs/stable/torch.compiler_fake_tensor.html
# 注意这个 tensor_proxy
tensor_proxy = self.tx.output.root_tracer.create_graph_input(
  re.sub(r"[^a-zA-Z0-9]+", "_", self.name), type(value), source=source)
# 这相当于 graph 上创建节点
# (Pdb) p re.sub(r"[^a-zA-Z0-9]+", "_", self.name)
# 'L_data_' # dynamo 给的图节点名字
# self.tx.output 用于存储当前的图节点，是 _dynamo/output_graph.py:OutputGraph class
# OutputGraph.tracers 是子图类 SubgraphTracer 的列表, root_tracer 是其中第一个
def create_graph_input(...):
  ...
  proxy = self.create_proxy("placeholder", name, (), {}, type_expr=type_expr) # fx.Tracer方法
  ...
  return proxy # Proxy object
# root_tracer 是 root SubgraphTracer(fx.Tracer), create_proxy 是 fx.Tracer 的类方法

def wrap_fx_proxy_cls(...):
  
  def wrap_to_fake_tensor_and_record(e, tx, ignore_subclass=False, ...):
    # wrap_fake_exception 只是包里一层 Try-Exception
    # from_tensor 详见 _subclasses/fake_tensor.py:FakeTensorConverter.__call__
    # 或者见 https://pytorch.org/docs/stable/torch.compiler_fake_tensor.html
    fake_e = wrap_fake_exception(lambda: tx.fake_mode.from_tensor(e, ...))

    # tracked_fakes 只是一个 List
    # TrackedFake 是一个最简单的 wrapper class (包含hash和eq逻辑)
    tx.output.tracked_fakes.append(TrackedFake(fake_e, source, constraint_dims))
    return fake_e
  
  # 转换成 fake tensor
  example_value = wrap_to_fake_tensor_and_record(example_value, tx=tx, **kwargs)
  example_value = _clone_input(example_value) # 如果不是 fake tensor 就会clone
  proxy.node.meta["example_value"] = example_value # 记录到proxy.node
  return TensorVariable(proxy, **options)

# 可见, tensor_variable 是 _dynamo/variables/tensor.py:TensorVariable(VariableTracker)


# 2. 如果是一个 nn.Module
def wrap_module(self, value: torch.nn.Module):
  return self.tx.output.register_attr_or_module(
    value,
    self.name,
    source=self.get_source(),
    # Guards are added inside register_attr_or_module
  ) 
# 这基本上直接 return NNModuleVariable


# 3. 如果是一个 torch.ops
...
elif is_allowed(value):
  if is_user_defined_allowed(value):
    self.tx.output.has_user_defined_allowed_in_graph = True
  return TorchVariable(
    value, source=self.source,
    guards=make_guards(GuardBuilder.FUNCTION_MATCH))
```

### 3.2 CALL_FUNCTION

```python
# _dynamo/symbolic_convert.py:InstructionTranslatorBase.CALL_FUNCTION
@break_graph_if_unsupported(push=1)
def CALL_FUNCTION(self, inst):
  args = self.popn(inst.argval) # 先pop输入数据 (argval就是几个输入的意思)
  fn = self.pop() # 再 pop func
  self.call_function(fn, args, {}) # self.push(fn.call_function(self, args, kwargs))

# 下面看 fn.call_function

# 1. NNModuleVariable
# 重点看 _dynamo/variables/nn_module.py:NNModuleVariable.call_function 
def call_function(...):
  fn = mod._call_impl
  return InliningInstructionTranslator.inline_call(
    self, 
    UserFunctionVariable(fn, **options),  # 只包以下
    args, 
    kwargs)
# 这里需要调用一次 _dynamo/symbolic_convert.py:InliningInstructionTranslator.inline_call_
# 即 InliningInstructionTranslator.run()
# 综上，遇到 nn.Module，直接进去trace

# 2. torch.ops
# _dynamo/variables/torch.py:TorchVariable.call_function
# 一般来说比如 torch.nn.functional.relu 直接看最后一个case, 即else:
else:
  ...
  tensor_variable = wrap_fx_proxy(
    tx=tx,
    proxy=tx.output.create_proxy(
      "call_function",
      fn_,
      *proxy_args_kwargs(args, kwargs),
    ), **options,)
  ...
  return tensor_variable
# 这里 wrap_fx_proxy 会 call 到 wrap_fx_proxy_cls, 老伙计了
# 主要看 _dynamo/output_graph.py:OutputGraph.create_proxy
# OutputGraph.current_tracer 是一个 SubgraphTracer(fx.Tracer) 列表, 所以直接看 SubgraphTracer.create_proxy
def create_proxy(...):
  ...
  rv = super().create_proxy(
    kind, target, args, kwargs, name, type_expr, proxy_factory_fn
  )
  ...
  return rv

# TensorVariable 最重要的方法是 TensorVariable.call_method
# 我们可以在里面看到它的所有方法实现，比如 Tensor.size() / Tensor.add(b)
# 这些都会返回另一个基类为 VariableTracker 的对象
# 比如 .numel() 返回 ConstantVariable / .numpy() 返回 NumpyNdarrayVariable
```

### 3.3 GRAPH BREAK

```python
# 可能会让 graph break 的跳转指令
# POP_JUMP_FORWARD_IF_TRUE = generic_jump(operator.truth, False)
# POP_JUMP_BACKWARD_IF_TRUE = generic_jump(operator.truth, False)
# POP_JUMP_FORWARD_IF_FALSE = generic_jump(operator.not_, False)
# POP_JUMP_BACKWARD_IF_FALSE = generic_jump(operator.not_, False)

# symbolic_convert.py 里的 generic_jump 负责统一处理这几个东西
def generic_jump(truth_fn: typing.Callable[[object], bool], push: bool):
    def inner(self: "InstructionTranslatorBase", inst: Instruction):
        value: VariableTracker = self.pop()
        self.output.guards.update(value.guards)
        ...
        if value.is_python_constant():
            if truth_fn(value.as_python_constant()):
                push and self.push(value)
                self.jump(inst) # 常量直接改inst ptr
        elif (
            isinstance(value, (TensorVariable)) and self.should_compile_partial_graph()
        ):
            self.push(value)
            log.debug("generic_jump triggered compile")
            # 在这个 graph break compile_subgraph
            self.output.compile_subgraph(
                self,
                reason=GraphCompileReason(
                    f"generic_jump {typestr(value)}", [self.frame_summary()]
                ),
            )
            self.pop()

            if_next = self.create_call_resume_at(self.next_instruction)
            push and self.push(value)
            if_jump = self.create_call_resume_at(inst.target)

            self.output.add_output_instructions(
                [create_instruction(inst.opname, target=if_jump[0])] + if_next + if_jump
            )
        elif isinstance(value, NNModuleVariable):
            # Equivalent of "self.nn_module is not None"
            mod = self.output.get_submodule(value.module_key)
            if truth_fn(mod):
                push and self.push(value)
                self.jump(inst)
        ...
    return inner

# 可以看到重要的输出代码
self.output.compile_subgraph(
    self, reason=GraphCompileReason(
        f"generic_jump {typestr(value)}", [self.frame_summary()]
    ),
)
```
