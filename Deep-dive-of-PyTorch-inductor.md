# 1. Entrance of compile_fx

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

The above captured graph can be printed using:

```python
torch._logging.set_logs(graph_code=True)
```

`_compile_fx_inner` can be described as follows:

- Initialization and warm-up: Warm up the autotuning pool based on configuration and clear old Triton compilation caches.
- Fast return path: If the graph is a “no-op” (e.g., only placeholders with no real nodes) and not in AOT mode, directly return the boxed gm.forward without compiling.
- Read and set options: Handle cudagraphs, save debugging parameters, and record static input indices.
- Cache decision: Determine whether to enable the FX graph cache (local/remote) and prepare the cache key.
- Compilation paths:
  - Cache hit: Use the cached compiled result directly.
  - Cache bypass (not enabled/uncacheable): Compile normally but do not write to cache.
  - Cache miss: Compile and then save the result to the cache.
- Special mode bundled_autograd_cache: Use TritonBundler to collect kernel bundles but don’t save them here; hand them off to AOTAutograd’s cache.
- Post-compilation handling: Log events, produce structured logs, run post_compile hooks, and print the MM overview table (if enabled).
- Cleanup and finalization: Clear the asynchronously compiled Triton kernel cache, print the “compilation completed” log, and return the compiled result.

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

We can use torch logger to see the input graph of `fx_codegen_and_compile` through setting `post_grad_graphs=True`:

```python
# torch._logging.set_logs(post_grad_graphs=True)
def forward(self, arg0_1, arg1_1, arg2_1):
    mul = torch.ops.aten.mul.Tensor(arg0_1, 2);  arg0_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(arg1_1, 3);  arg1_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(arg2_1, 4);  arg2_1 = None
    cat = torch.ops.aten.cat.default([mul, mul_1, mul_2], -1);  mul = mul_1 = mul_2 = None
    return (cat,)
```

# 2. GraphLowering

`_InProcessFxCompile` is the key path, and the important one to determine how to fuse kernels is in `GraphLowering`:

```python
graph = GraphLowering(gm, ...)
class GraphLowering(torch.fx.Interpreter): ...
```

```python
class Interpreter:
    """
    An Interpreter executes an FX graph Node-by-Node. This pattern
    can be useful for many things, including writing code
    transformations as well as analysis passes.

    Methods in the Interpreter class can be overridden to customize
    the behavior of execution. The map of overridable methods
    in terms of call hierarchy::

        run()
            +-- run_node
                +-- placeholder()
                +-- get_attr()
                +-- call_function()
                +-- call_method()
                +-- call_module()
                +-- output()

    Example:

        Suppose we want to swap all instances of ``torch.neg`` with
        ``torch.sigmoid`` and vice versa (including their ``Tensor``
        method equivalents). We could subclass Interpreter like so::

            class NegSigmSwapInterpreter(Interpreter):
                def call_function(
                    self, target: Target, args: Tuple, kwargs: Dict
                ) -> Any:
                    if target is torch.sigmoid:
                        return torch.neg(*args, **kwargs)
                    return super().call_function(target, args, kwargs)

                def call_method(self, target: Target, args: Tuple, kwargs: Dict) -> Any:
                    if target == "neg":
                        call_self, *args_tail = args
                        return call_self.sigmoid(*args_tail, **kwargs)
                    return super().call_method(target, args, kwargs)


            def fn(x):
                return torch.sigmoid(x).neg()


            gm = torch.fx.symbolic_trace(fn)
            input = torch.randn(3, 4)
            result = NegSigmSwapInterpreter(gm).run(input)
            torch.testing.assert_close(result, torch.neg(input).sigmoid())

    Args:
        module (torch.nn.Module): The module to be executed
        garbage_collect_values (bool): Whether to delete values after their last
            use within the Module's execution. This ensures optimal memory usage during
            execution. This can be disabled to, for example, examine all of the intermediate
            values in the execution by looking at the ``Interpreter.env`` attribute.
        graph (Optional[Graph]): If passed, the interpreter will execute this
            graph instead of `module.graph`, using the provided `module`
            argument to satisfy any requests for state.
    """
    def run(
        self,
        *args,
        initial_env: Optional[dict[Node, Any]] = None,
        enable_io_processing: bool = True,
    ) -> Any:
        ...
        for node in self.graph.nodes:
            self.env[node] = self.run_node(node)
            ...
            if node.op == "output":
                output_val = self.env[node]
                return (
                    self.graph.process_outputs(output_val)
                    if enable_io_processing
                    else output_val
                )

    def run_node(self, n: Node) -> Any:
        return getattr(self, n.op)(n.target, args, kwargs)
```

If you want to print debug info for `GraphLowering`, just type:

```bash
TORCH_LOGS=+torch._inductor.graph python test_compile.py
```

```txt
V0120 14:23:35.206000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %primals_1 : [num_users=1] = placeholder[target=primals_1] 
V0120 14:23:35.207000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %primals_2 : [num_users=1] = placeholder[target=primals_2] 
V0120 14:23:35.207000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %primals_3 : [num_users=2] = placeholder[target=primals_3] 
V0120 14:23:35.208000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %permute : [num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%primals_1, [1, 0]), kwargs = {}) 
V0120 14:23:35.209000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function permute at 0x7e25de983560>
V0120 14:23:35.209000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %mm_default : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%primals_3, %permute), kwargs = {}) 
V0120 14:23:35.210000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function tuned_mm at 0x7e25da8f6a20>
V0120 14:23:35.213000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %add_tensor : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mm_default), kwargs = {}) 
V0120 14:23:35.213000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function make_pointwise.<locals>.inner at 0x7e25de50d800>
V0120 14:23:35.236000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %relu : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_tensor,), kwargs = {}) 
V0120 14:23:35.236000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function make_pointwise.<locals>.inner at 0x7e25de50e660>
V0120 14:23:35.237000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %mul : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu, 2), kwargs = {}) 
V0120 14:23:35.237000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function mul at 0x7e25de503b00>
V0120 14:23:35.239000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %mul_1 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, 5), kwargs = {}) 
V0120 14:23:35.239000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function mul at 0x7e25de503b00>
V0120 14:23:35.240000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %mean : [num_users=1] = call_function[target=torch.ops.aten.mean.default](args = (%mul_1,), kwargs = {}) 
V0120 14:23:35.240000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function mean at 0x7e25de5028e0>
V0120 14:23:35.242000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %lt : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%mean, 10), kwargs = {}) 
V0120 14:23:35.242000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function make_pointwise.<locals>.inner at 0x7e25de51fba0>
V0120 14:23:35.243000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering %le : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {}) 
V0120 14:23:35.243000 1998490 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function make_pointwise.<locals>.inner at 0x7e25de51f920>
V0120 14:23:35.245000 1998490 pytorch/torch/_inductor/graph.py:1637] [0/0] lowering return (lt, mul, primals_3, le) 
V0120 14:23:35.246000 1998490 pytorch/torch/_inductor/graph.py:1533] [0/0] Force channels last inputs for 0 conv for the current graph with id 0
V0120 14:23:35.351000 1998490 pytorch/torch/_inductor/graph.py:2359] [0/0] Finished codegen for all nodes. The list of kernel names available: OrderedSet([])
V0120 14:23:35.757000 1998490 pytorch/torch/_inductor/graph.py:2438] [0/0] Output code written to: /home/yuxu/temp/inductor/eu/ceunq2ardg25rssi7tdqipyrbrdoctccbyzyblqk3u7xc5fgtxku.py
```

As for `GraphLowering`, we convert all operations to `call_function`, and the following code is the important one in `GraphLowering.call_function`:

```python
out = lowerings[target](*args, **kwargs)  # type: ignore[index]
```

We can print the `lowerings` to see what it is:

```txt
aten.acos.default <function make_pointwise.<locals>.inner at 0x71032f4fcb80>
aten.acos.out <function make_pointwise.<locals>.inner at 0x71032f4fcb80>
aten.acos.int <function make_pointwise.<locals>.inner at 0x71032f4fcb80>
aten.bitwise_xor_ <function register_inplace.<locals>.fn at 0x71032f5576a0>
aten.bitwise_xor_.Tensor <function register_inplace.<locals>.fn at 0x71032f5576a0>
aten.bitwise_xor_.Scalar <function register_inplace.<locals>.fn at 0x71032f5576a0>
aten.mul_ <function register_inplace.<locals>.fn at 0x71032f5577e0>
aten.mul_.Tensor <function register_inplace.<locals>.fn at 0x71032f5577e0>
aten.mul_.Scalar <function register_inplace.<locals>.fn at 0x71032f5577e0>
```

It's functors to create inductor IR! Just take the following as example:

```python
import torch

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

# run: TORCH_LOGS=+torch._inductor.graph python test_compile.py
```

```txt
V0120 15:54:27.472000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering %arg0_1 : [num_users=1] = placeholder[target=arg0_1] 
V0120 15:54:27.472000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering %arg1_1 : [num_users=1] = placeholder[target=arg1_1] 
V0120 15:54:27.473000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering %arg2_1 : [num_users=1] = placeholder[target=arg2_1] 
V0120 15:54:27.473000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, 2), kwargs = {}) 
V0120 15:54:27.473000 2053011 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function mul at 0x7a070692f6a0>
V0120 15:54:27.506000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering %mul_1 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, 3), kwargs = {}) 
V0120 15:54:27.506000 2053011 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function mul at 0x7a070692f6a0>
V0120 15:54:27.507000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering %mul_2 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg2_1, 4), kwargs = {}) 
V0120 15:54:27.507000 2053011 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function mul at 0x7a070692f6a0>
V0120 15:54:27.508000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%mul, %mul_1, %mul_2], -1), kwargs = {}) 
V0120 15:54:27.508000 2053011 pytorch/torch/_inductor/graph.py:1325] [0/0]   via <function cat at 0x7a0706ab02c0>
V0120 15:54:27.512000 2053011 pytorch/torch/_inductor/graph.py:1639] [0/0] lowering return (cat,) 
V0120 15:54:27.512000 2053011 pytorch/torch/_inductor/graph.py:1535] [0/0] Force channels last inputs for 0 conv for the current graph with id 0
V0120 15:54:27.652000 2053011 pytorch/torch/_inductor/graph.py:2361] [0/0] Finished codegen for all nodes. The list of kernel names available: OrderedSet([])
V0120 15:54:28.056000 2053011 pytorch/torch/_inductor/graph.py:2440] [0/0] Output code written to: /home/yuxu/temp/inductor/zx/czxqc7553m4cf54qxm6kpl3zqyt3zdeyjula6l3rkgmq2tv6e2wt.py
```

`via <function mul at 0x7a070692f6a0>` represents `torch/_inductor/lowering.py::mul` which is written as:

```python
@register_lowering([aten.mul], broadcast=True)
def mul(a, b):
    both_bool = is_boolean_type(a) and is_boolean_type(b)
    if both_bool:
        return logical_and(a, b)
    else:
        fn = ops_wrapper(aten.mul.__name__)
        return make_pointwise(fn)(a, b)
```

Eventually, the operations and buffers in `GraphLowering` will be registered through `V.graph.register_operation(self)` and `V.graph.register_buffer(self)`. When all nodes are collected， a `compiled_fn = graph.codegen()[0].gm` will be performed.
This will trigger `self.scheduler = Scheduler(self.operations)`, which is used for node fusion.

# 3. Scheduler

To see the input&output IR for scheduler, just add:

```python
torch._logging.set_logs(ir_pre_fusion=True, ir_post_fusion=True)
```

```txt
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] BEFORE FUSION
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0: SchedulerNode(ComputedBuffer)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0.writes = [MemoryDep('buf0', 12*d0 + d1, {d0: 4, d1: 12})]
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0.unmet_dependencies = []
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0.met_dependencies = 
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     [   MemoryDep('arg0_1', 4*d0 + ((d1)), {d0: 4, d1: 12}),
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         MemoryDep('arg1_1', 4*d0 + ((d1 - 4)), {d0: 4, d1: 12}),
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         MemoryDep('arg2_1', 4*d0 + ((d1 - 8)), {d0: 4, d1: 12})]
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0.outputs = [
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     buf0: ComputedBuffer
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     buf0.layout = FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1])
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     buf0.users = [NodeUser(node=OUTPUT, can_inplace=False, is_weak=False)]
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] ]
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0.group.device = cuda:0
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0.group.iteration = (48, 1)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] op0.sizes = ([4, 12], [])
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] arg0_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] arg1_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] arg2_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] buf0_layout = FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1])
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] class op0_loop_body:
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     var_ranges = {p0: 4, p1: 12}
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     index0 = p1
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     index1 = 4*p0 + ((p1))
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     index2 = 4*p0 + ((p1 - 4))
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     index3 = 4*p0 + ((p1 - 8))
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     index4 = 12*p0 + p1
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     def body(self, ops):
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index = self.get_index('index0')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         index_expr = ops.index_expr(get_index, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant = ops.constant(0, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         ge = ops.ge(index_expr, constant)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index_1 = self.get_index('index0')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         index_expr_1 = ops.index_expr(get_index_1, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant_1 = ops.constant(4, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         lt = ops.lt(index_expr_1, constant_1)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         masked_subblock1 = self.masked_subblock1(lt, 0.0)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index_2 = self.get_index('index0')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         index_expr_2 = ops.index_expr(get_index_2, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant_2 = ops.constant(4, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         ge_1 = ops.ge(index_expr_2, constant_2)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index_3 = self.get_index('index0')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         index_expr_3 = ops.index_expr(get_index_3, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant_3 = ops.constant(8, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         lt_1 = ops.lt(index_expr_3, constant_3)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         and_ = ops.and_(ge_1, lt_1)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         masked_subblock2 = self.masked_subblock2(and_, 0.0)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index_4 = self.get_index('index0')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         index_expr_4 = ops.index_expr(get_index_4, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant_4 = ops.constant(8, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         ge_2 = ops.ge(index_expr_4, constant_4)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index_5 = self.get_index('index0')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         index_expr_5 = ops.index_expr(get_index_5, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant_5 = ops.constant(12, torch.int64)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         lt_2 = ops.lt(index_expr_5, constant_5)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         masked_subblock3 = self.masked_subblock3(ge_2, 0.0)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         where = ops.where(and_, masked_subblock2, masked_subblock3)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         where_1 = ops.where(lt, masked_subblock1, where)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index_6 = self.get_index('index4')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         store = ops.store('buf0', get_index_6, where_1, None)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         return store
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     def masked_subblock1(self, ops):
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index = self.get_index('index1')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         load = ops.load('arg0_1', get_index)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant = ops.constant(2.0, torch.float32)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         mul = ops.mul(load, constant)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         return mul
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     def masked_subblock2(self, ops):
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index = self.get_index('index2')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         load = ops.load('arg1_1', get_index)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant = ops.constant(3.0, torch.float32)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         mul = ops.mul(load, constant)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         return mul
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]     def masked_subblock3(self, ops):
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         get_index = self.get_index('index3')
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         load = ops.load('arg2_1', get_index)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         constant = ops.constant(4.0, torch.float32)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         mul = ops.mul(load, constant)
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion]         return mul
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] 
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] 
I0120 16:24:34.479000 2070671 pytorch/torch/_inductor/debug.py:723] [0/0] [__ir_pre_fusion] 
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] AFTER FUSION
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0: SchedulerNode(ComputedBuffer)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0.writes = [MemoryDep('buf0', c0, {c0: 48})]
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0.unmet_dependencies = []
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0.met_dependencies = 
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     [   MemoryDep('arg0_1', 4*c0 + ((c1)), {c0: 4, c1: 12}),
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         MemoryDep('arg1_1', 4*c0 + ((c1 - 4)), {c0: 4, c1: 12}),
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         MemoryDep('arg2_1', 4*c0 + ((c1 - 8)), {c0: 4, c1: 12})]
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0.outputs = [
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     buf0: ComputedBuffer
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     buf0.layout = FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1])
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     buf0.users = [NodeUser(node=OUTPUT, can_inplace=False, is_weak=False)]
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] ]
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0.group.device = cuda:0
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0.group.iteration = (48, 1)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] op0.sizes = ((4, 12), ())
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] arg0_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] arg1_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] arg2_1_layout = FixedLayout('cuda:0', torch.float32, size=[4, 4], stride=[4, 1])
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] buf0_layout = FixedLayout('cuda:0', torch.float32, size=[4, 12], stride=[12, 1])
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] class op0_loop_body:
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     var_ranges = {p0: 4, p1: 12}
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     index0 = p1
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     index1 = 4*p0 + ((p1))
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     index2 = 4*p0 + ((p1 - 4))
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     index3 = 4*p0 + ((p1 - 8))
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     index4 = 12*p0 + p1
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     def body(self, ops):
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index = self.get_index('index0')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         index_expr = ops.index_expr(get_index, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant = ops.constant(0, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         ge = ops.ge(index_expr, constant)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index_1 = self.get_index('index0')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         index_expr_1 = ops.index_expr(get_index_1, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant_1 = ops.constant(4, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         lt = ops.lt(index_expr_1, constant_1)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         masked_subblock1 = self.masked_subblock1(lt, 0.0)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index_2 = self.get_index('index0')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         index_expr_2 = ops.index_expr(get_index_2, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant_2 = ops.constant(4, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         ge_1 = ops.ge(index_expr_2, constant_2)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index_3 = self.get_index('index0')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         index_expr_3 = ops.index_expr(get_index_3, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant_3 = ops.constant(8, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         lt_1 = ops.lt(index_expr_3, constant_3)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         and_ = ops.and_(ge_1, lt_1)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         masked_subblock2 = self.masked_subblock2(and_, 0.0)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index_4 = self.get_index('index0')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         index_expr_4 = ops.index_expr(get_index_4, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant_4 = ops.constant(8, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         ge_2 = ops.ge(index_expr_4, constant_4)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index_5 = self.get_index('index0')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         index_expr_5 = ops.index_expr(get_index_5, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant_5 = ops.constant(12, torch.int64)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         lt_2 = ops.lt(index_expr_5, constant_5)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         masked_subblock3 = self.masked_subblock3(ge_2, 0.0)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         where = ops.where(and_, masked_subblock2, masked_subblock3)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         where_1 = ops.where(lt, masked_subblock1, where)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index_6 = self.get_index('index4')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         store = ops.store('buf0', get_index_6, where_1, None)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         return store
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     def masked_subblock1(self, ops):
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index = self.get_index('index1')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         load = ops.load('arg0_1', get_index)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant = ops.constant(2.0, torch.float32)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         mul = ops.mul(load, constant)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         return mul
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     def masked_subblock2(self, ops):
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index = self.get_index('index2')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         load = ops.load('arg1_1', get_index)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant = ops.constant(3.0, torch.float32)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         mul = ops.mul(load, constant)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         return mul
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]     def masked_subblock3(self, ops):
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         get_index = self.get_index('index3')
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         load = ops.load('arg2_1', get_index)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         constant = ops.constant(4.0, torch.float32)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         mul = ops.mul(load, constant)
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]         return mul
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] 
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion] 
I0120 16:24:34.502000 2070671 pytorch/torch/_inductor/debug.py:730] [0/0] [__ir_post_fusion]
```
