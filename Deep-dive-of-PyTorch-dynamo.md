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
