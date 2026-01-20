Note: PyTorch Dynamo is a graph extractor.

# Entrance of torch compile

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
