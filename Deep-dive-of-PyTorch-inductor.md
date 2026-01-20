### 1. Entrance of compile_fx

Now we look into the `torch/_inductor/compile_fx.py:compile_fx`. 
Dynamo will capture the following fx graph module for the code like: (with graph break)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    input = torch.randn(32, 32)
    output = model_opt(input)
```

```txt
def forward(self, L_self_modules_block2_modules_mm_parameters_weight_ : torch.nn.parameter.Parameter, L_self_modules_block2_modules_mm_parameters_bias_ : torch.nn.parameter.Parameter, L_data_ : torch.Tensor):
    l_self_modules_block2_modules_mm_parameters_weight_ = L_self_modules_block2_modules_mm_parameters_weight_
    l_self_modules_block2_modules_mm_parameters_bias_ = L_self_modules_block2_modules_mm_parameters_bias_
    l_data_ = L_data_
    linear = torch._C._nn.linear(l_data_, l_self_modules_block2_modules_mm_parameters_weight_, l_self_modules_block2_modules_mm_parameters_bias_);  l_data_ = l_self_modules_block2_modules_mm_parameters_weight_ = l_self_modules_block2_modules_mm_parameters_bias_ = None
    data = torch.nn.functional.relu(linear);  linear = None
    data_1 = data * 2;  data = None
    mul_1 = data_1 * 5
    mean = mul_1.mean();  mul_1 = None
    gt = mean > 0;  mean = None
    return (gt, data_1)
```

```txt
def forward(self, L_self_modules_block_modules_mm_parameters_weight_ : torch.nn.parameter.Parameter, L_self_modules_block_modules_mm_parameters_bias_ : torch.nn.parameter.Parameter, L_data_ : torch.Tensor):
    l_self_modules_block_modules_mm_parameters_weight_ = L_self_modules_block_modules_mm_parameters_weight_
    l_self_modules_block_modules_mm_parameters_bias_ = L_self_modules_block_modules_mm_parameters_bias_
    l_data_ = L_data_
    linear = torch._C._nn.linear(l_data_, l_self_modules_block_modules_mm_parameters_weight_, l_self_modules_block_modules_mm_parameters_bias_);  l_data_ = l_self_modules_block_modules_mm_parameters_weight_ = l_self_modules_block_modules_mm_parameters_bias_ = None
    pred = torch.nn.functional.relu(linear);  linear = None
    sum_1 = pred.sum();  pred = None
    return (sum_1,)
```

```txt
def forward(self, L_self_modules_block_modules_mm_parameters_weight_ : torch.nn.parameter.Parameter, L_self_modules_block_modules_mm_parameters_bias_ : torch.nn.parameter.Parameter, L_data_ : torch.Tensor):
    l_self_modules_block_modules_mm_parameters_weight_ = L_self_modules_block_modules_mm_parameters_weight_
    l_self_modules_block_modules_mm_parameters_bias_ = L_self_modules_block_modules_mm_parameters_bias_
    l_data_ = L_data_
    linear = torch._C._nn.linear(l_data_, l_self_modules_block_modules_mm_parameters_weight_, l_self_modules_block_modules_mm_parameters_bias_);  l_data_ = l_self_modules_block_modules_mm_parameters_weight_ = l_self_modules_block_modules_mm_parameters_bias_ = None
    pred = torch.nn.functional.relu(linear);  linear = None
    pred_1 = torch._C._nn.gelu(pred);  pred = None
    sum_1 = pred_1.sum();  pred_1 = None
    return (sum_1,)
```

The `compile_fx` want to generate optimized callable function for each graph. 
Note: the `example_inputs_` are the exact inputs when running.

```python
def compile_fx(
    model_: GraphModule,
    example_inputs_: Sequence[InputType],
    inner_compile: Callable[..., OutputCode] = compile_fx_inner,
    config_patches: Optional[dict[str, Any]] = None,
    decompositions: Optional[dict[OpOverload, Callable[..., Any]]] = None,
    ignore_shape_env: bool = False,
) -> CompileFxOutput:
    """
    Main entry point for compiling given FX graph.  Despite the fact that this
    lives in :mod:`torch._inductor`, this function is responsible for calling
    into AOT Autograd (and we will eventually get a callback to
    ``inner_compile`` to perform actual compilation.  In other words, this
    function orchestrates end-to-end compilation for the inductor backend when
    you use :func:`torch.compile`.

    NB: This function TAKES OWNERSHIP of the input ``model_`` and can potentially
    mutate it!  Make a copy if you need to preserve the original GraphModule.
    """
    # Some arguments trigger a recursive call to compile_fx.  Handle these
    # short circuits first, before anything else

    from torch._inductor.compiler_bisector import CompilerBisector

    if CompilerBisector.disable_subsystem("inductor", "pre_grad_graph"):
        # pyrefly: ignore [bad-return]
        return model_

    if config_patches:
        with config.patch(config_patches):
            return compile_fx(
                model_,
                example_inputs_,
                # need extra layer of patching as backwards is compiled out of scope
                inner_compile=config.patch(config_patches)(inner_compile),
                decompositions=decompositions,
                ignore_shape_env=ignore_shape_env,
            )

    # Wake up the AsyncCompile subproc pool as early as possible (if there's cuda).
    if any(
        isinstance(e, torch.Tensor) and e.device.type in ("cuda", "xpu")
        for e in example_inputs_
    ):
        torch._inductor.async_compile.AsyncCompile.wakeup()

    if config.cpp_wrapper or config.fx_wrapper:
        from torch._export.non_strict_utils import _fakify_script_objects

        cpp_wrapper_config = config.cpp_wrapper
        fx_wrapper_config = config.fx_wrapper

        with (
            config.patch(get_cpp_wrapper_config()),
            V.set_real_inputs(example_inputs_),
        ):
            inputs_: Sequence[InputType] = (
                _extract_inputs_from_exported_gm(model_, example_inputs_)
                if isinstance(model_, GraphModule)
                else example_inputs_
            )
            fake_mode = detect_fake_mode(inputs_)
            with _fakify_script_objects(model_, inputs_, {}, fake_mode) as (
                patched_mod,
                fake_args,
                _,
                _,
                _,
            ):
                return _maybe_wrap_and_compile_fx_main(
                    patched_mod,
                    fake_args,
                    inner_compile=functools.partial(
                        inner_compile,
                        cpp_wrapper=cpp_wrapper_config,
                        fx_wrapper=fx_wrapper_config,
                    ),
                    decompositions=decompositions,
                    ignore_shape_env=ignore_shape_env,
                )

    return _maybe_wrap_and_compile_fx_main(
        model_,
        example_inputs_,
        inner_compile,
        decompositions,
        ignore_shape_env,
    )
```

Now we head into `_maybe_wrap_and_compile_fx_main`

```python
def _maybe_wrap_and_compile_fx_main(
    model_: GraphModule,
    example_inputs_: Sequence[InputType],
    inner_compile: Callable[..., OutputCode],
    decompositions: Optional[dict[OpOverload, Callable[..., Any]]],
    ignore_shape_env: bool,
) -> CompileFxOutput:
    """
    Part of compile_fx, called after patching configs.

    Ultimately we want to call _compile_fx_main, where the actual work happens.
    But under various conditions, various forms of wrapping might be needed
    around _compile_fx_main.
    """
    # Each wrapper below takes a self-contained compile_gm function which is
    # called inside the wrapper. This just recursively calls this function.
    compile_gm = functools.partial(
        _maybe_wrap_and_compile_fx_main,
        inner_compile=inner_compile,
        decompositions=decompositions,
        ignore_shape_env=ignore_shape_env,
    )
    if not graph_returns_tuple(model_):
        return make_graph_return_tuple(model_, example_inputs_, compile_gm)

    if isinstance(model_, GraphModule) and isinstance(
        model_.graph._codegen, _PyTreeCodeGen
    ):
        # this graph is the result of dynamo.export()
        return handle_dynamo_export_graph(model_, example_inputs_, compile_gm)

    if any(isinstance(x, (list, tuple, dict)) for x in example_inputs_):
        # NB: this short circuit never occurs for Dynamo produced graphs
        # (which are pre-flattened)
        return flatten_graph_inputs(model_, example_inputs_, compile_gm)

    # Finally do the actual work!
    return _compile_fx_main(
        model_,
        example_inputs_,
        inner_compile,
        decompositions,
        ignore_shape_env,
    )
```

`_compile_fx_main` takes the following steps:
- apply pre-grad passes
- create `fw_compiler` and `bw_compiler` functions out of `inner_compile`
- call aot_autograd, which:
  - creates a joint graph with `decompositions`,
  - partitions it with `partition_fn` into fw and bw graphs (applying joint-graph passes),
  - calls `fw_compiler` and `bw_compiler` on those graphs (applying post-grad passes)
  - finally, assembles the fw and bw compiled functions back together and returns.

As we just focus on inference mode, move to `_compile_fx_inner`. The input for it is the decomposed graph module just like:

```txt
def forward(self, primals_1, primals_2, primals_3):
    permute = torch.ops.aten.permute.default(primals_1, [1, 0]);  primals_1 = None
    addmm = torch.ops.aten.addmm.default(primals_2, primals_3, permute);  primals_2 = permute = None
    relu = torch.ops.aten.relu.default(addmm);  addmm = None
    mul = torch.ops.aten.mul.Tensor(relu, 2)
    mul_1 = torch.ops.aten.mul.Tensor(mul, 5)
    mean = torch.ops.aten.mean.default(mul_1);  mul_1 = None
    lt = torch.ops.aten.lt.Scalar(mean, 10);  mean = None
    le = torch.ops.aten.le.Scalar(relu, 0);  relu = None
    return (lt, mul, primals_3, le)
```

`_compile_fx_inner` 可以被描述为一下步骤：

- 初始化与预热：根据配置预热自调优池、清理旧的 Triton 编译缓存。
- 快速返回路径：如果图是“空调用”（如只有占位、没有真实节点）且不是 AOT 模式，直接返回 gm.forward 的“封箱函数”，不做编译。
- 读取与设置选项：处理 cudagraphs、保存调试参数、记录静态输入索引。
- 缓存决策：判断是否启用 FX 图缓存（本地/远程），并准备缓存 key。
- 编译路径：
  - 缓存命中（hit）：直接用缓存的已编译结果。
  - 缓存未启用/不可缓存（bypass）：正常编译，但不写入缓存。
  - 缓存缺失（miss）：编译完成后保存到缓存。
  - 特殊模式 bundled_autograd_cache：用 TritonBundler收集内核包但不在此处保存，交由 AOTAutograd 的缓存。
- 编译后处理：记录事件、结构化日志、后处理钩子（post_compile），打印 MM 概览表（如启用）。
- 清理与收尾：清理异步编译的 Triton 内核缓存，打印“编译完成”日志，返回编译结果。

Then we head into `fx_codegen_and_compile`:

```python
def fx_codegen_and_compile(
    gm: GraphModule,
    example_inputs: Sequence[InputType],
    # This is derivable from the other inputs to this function, but we pass it
    # in explicitly because it's nontrivial to compute
    inputs_to_check: Sequence[int],
    **graph_kwargs: Unpack[_CompileFxKwargs],
) -> OutputCode:
    scheme: FxCompile

    if fx_compile_mode == FxCompileMode.NORMAL:
        scheme = _InProcessFxCompile()
    elif fx_compile_mode == FxCompileMode.SERIALIZE:
        from .compile_fx_ext import _DebugSerdeFxCompile

        scheme = _DebugSerdeFxCompile()
    elif fx_compile_mode == FxCompileMode.SUBPROCESS:
        from .compile_fx_subproc import _SubprocessFxCompile

        scheme = _SubprocessFxCompile()

    if fx_compile_async:
        from .compile_fx_async import _AsyncFxCompile
        from .compile_fx_ext import _OutOfProcessFxCompile

        # pyrefly: ignore [unbound-name]
        assert isinstance(scheme, _OutOfProcessFxCompile), (
            "async is only valid with an out-of-process compile mode"
        )
        # pyrefly: ignore [unbound-name]
        scheme = _AsyncFxCompile(scheme)

    if fx_compile_progressive:
        from .compile_fx_async import _ProgressiveFxCompile
        from .compile_fx_ext import _OutOfProcessFxCompile

        # pyrefly: ignore [unbound-name]
        assert isinstance(scheme, _OutOfProcessFxCompile), (
            "progressive is only valid with an out-of-process compile mode"
        )

        progression_configs = _get_progression_configs()

        # Use in-process compile for the fast version
        fast_scheme = _InProcessFxCompile()

        # pyrefly: ignore [unbound-name]
        scheme = _ProgressiveFxCompile(fast_scheme, scheme, progression_configs)

    # pyrefly: ignore [unbound-name]
    return scheme.codegen_and_compile(gm, example_inputs, inputs_to_check, graph_kwargs)
```

`_InProcessFxCompile` is the key path, and the import path to determine how to fuse kernels is in `GraphLowering`:

```python
graph = GraphLowering(gm, ...)
class GraphLowering(torch.fx.Interpreter): ...
```




