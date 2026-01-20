### 1. Entrance of compile_fx

Now we look into the `torch/_inductor/compile_fx.py:compile_fx`. 
Dynamo will capture the following fx graph module for the code like: (with graph brreak)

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


