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
