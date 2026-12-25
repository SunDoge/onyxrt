# onyxrt

Safe Rust bindings for the ONNX Runtime C API. The runtime is loaded dynamically,
so applications can use an official ONNX Runtime release or a library shipped in
a Python wheel without compiling ONNX Runtime themselves.

The workspace targets ONNX Runtime C API v32 (ONNX Runtime 1.32 or newer):

- `onyxrt-sys` contains the generated ABI definitions and dynamic loader.
- `onyxrt` provides environments, reusable session configuration, execution
  providers, values, I/O binding, and native asynchronous runs.
- DLPack interoperability through [`dlpark`](https://crates.io/crates/dlpark)
  is optional.

## Runtime loading

```toml
[dependencies]
onyxrt = "0.1"
```

Discovery checks `ORT_DYLIB_PATH` first, then `ORT_LIB_PATH` and
`ORT_LIB_LOCATION`, platform loader names, loader paths, and standard system
library directories. `Environment::runtime_origin()` reports the selected
library. Set `ORT_DYLIB_PATH` when an exact library must be used.

Official ONNX Runtime GitHub release archives are the preferred native
distribution. The `onnxruntime` and `onnxruntime-gpu` PyPI wheels are also
usable: keep the matching files in `onnxruntime/capi` together and point
`ORT_DYLIB_PATH` at `libonnxruntime.so.<version>` or `onnxruntime.dll`. CUDA and
TensorRT still require compatible NVIDIA driver and runtime libraries.

## Sessions and execution providers

`SessionBuilder` is reusable: each model load creates an independent immutable
native session while retaining the same provider and optimization settings.

```rust,no_run
use onyxrt::{
    model::Environment,
    provider::{CudaExecutionProvider, CudnnConvAlgoSearch},
};

# fn example() -> Result<(), Box<dyn std::error::Error>> {
let environment = Environment::builder().build()?;
let sessions = environment
    .session_builder()
    .intra_threads(4)
    .execution_provider(
        CudaExecutionProvider::new()
            .with_device_id(0)
            .with_cudnn_conv_algo_search(CudnnConvAlgoSearch::Heuristic),
    );

let first = sessions.build_from_file("first.onnx")?;
let second = sessions.build_from_file("second.onnx")?;
# let _ = (first, second);
# Ok(())
# }
```

Providers are attempted in the order passed to `execution_provider`; the
built-in CPU provider remains the final fallback. CUDA, TensorRT, oneDNN,
legacy OpenVINO, and generic named providers are supported. Named providers
cover APIs such as QNN, SNPE, XNNPACK, CoreML, and Azure where available in the
loaded runtime.

`build_from_file` uses ONNX Runtime's native path API, preserving relative
resolution for external-data models. Use `build_from_bytes` for in-memory
models. The builder also supports owned external-data files, external
initializers, custom-op libraries, LoRA adapters, profiling, optimized-model
output, memory-pattern control, deterministic compute, and arbitrary session
configuration entries that do not extend borrowed initializer lifetimes.

## Devices and model compilation

ONNX Runtime 1.32 execution-provider devices can be inspected before creating a
session. Providers that implement the query also expose total and currently
available device memory through `EpDevice::memory_capacity`.

Providers with EPContext compilation support can reuse a session configuration:

```rust,no_run
use onyxrt::compile::WeightlessMode;

# fn example(environment: &onyxrt::model::Environment, model: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
let sessions = environment.session_builder();
let compiled = sessions
    .compiler()
    .weightless_mode(WeightlessMode::Disabled)
    .compile_bytes(model)?;
let session = sessions.build_from_bytes(&compiled)?;
# let _ = session;
# Ok(())
# }
```

## Values and inference

The core API separates independent values from external storage: `Value` owns
its ORT storage, `ValueRef<'a>` borrows it read-only, and `ValueMut<'a>` borrows
it mutably. All three can be used as session inputs; only writable values can
be used as preallocated outputs.

```rust,ignore
use onyxrt::{
    model::Environment,
    value::{Input, MemoryInfo, ValueMut},
};

let environment = Environment::builder().build()?;
let session = environment.session_builder().build_from_file("model.onnx")?;
let memory = MemoryInfo::cpu(&environment)?;
let mut data = [1.0_f32, 2.0, 3.0];
let value = ValueMut::tensor(environment, &memory, &mut data, [3])?;
let inputs = [Input::new("input", &value)?];
let outputs = session.run(&inputs, &["output"])?;
let output: &[f32] = outputs[0].as_slice()?;
# let _ = output;
```

`Value::allocate_tensor` creates ORT-owned CPU tensors. A session `Allocator`
and `ValueMut::allocate_tensor_in` cover provider allocations. Unsafe
`ValueRef::from_raw_parts` and `ValueMut::from_raw_parts` are available for
integrations that already manage device memory. COO, CSR, and block-sparse
borrowed values are also supported.

Enable the `half` feature to use `half::f16` and `half::bf16` with typed tensor
constructors and `as_slice`/`as_slice_mut`. The `dlpack-half` feature includes
this automatically.

Use `Session::run_into` for caller-owned preallocated outputs. For repeated
runs, bind the same values once:

```rust,ignore
let mut binding = session.io_binding()?;
let mut bound = binding.bind(&inputs, &mut outputs)?;
bound.run()?;
bound.run_with_options(&options)?;
```

## Asynchronous inference

`Session::run_async` wraps ONNX Runtime's native callback-based `RunAsync` as a
Rust future without requiring Tokio or another executor dependency:

```rust,ignore
let outputs = session.run_async(&inputs, &["output"])?.await?;
```

ORT schedules the work on its own thread pool. Dropping an unfinished future
requests cooperative cancellation and waits for the native callback before
releasing borrowed inputs. This is different from merely wrapping synchronous
inference in `spawn_blocking`: the submission and completion are native ORT
operations, although both approaches ultimately use background worker threads.

## Optional DLPack adapter

DLPack is not part of the default feature set:

```toml
[dependencies]
onyxrt = { version = "0.1", features = ["dlpack", "dlpack-ndarray"] }
```

`dlpack::from_managed` validates and adapts a compact CPU, CUDA, or ROCm tensor,
including CUDA/ROCm pinned host memory, without a copy. `dlpack::into_managed`
transfers an owned ORT output into DLPack without a copy:

```rust,ignore
use onyxrt::{dlpack, value::Input};

let value = dlpack::from_managed(environment.clone(), &managed)?;
let inputs = [Input::new("input", &value)?];
let mut outputs = session.run(&inputs, &["output"])?;
let managed_output = dlpack::into_managed(outputs.remove(0))?;
```

Framework support is controlled independently with `dlpack-candle`,
`dlpack-cudarc`, `dlpack-half`, `dlpack-image`, `dlpack-ndarray`,
`dlpack-pyo3`, and `dlpack-safetensors`. These forward only the corresponding
`dlpark` features. The `dlpark` `cpu-all` aggregate is intentionally not
exposed because it is a test convenience rather than an onyxrt API choice.

## Provider integration tests

Native integration tests are ignored by default because they require a matching
runtime, provider dependencies, and sometimes hardware:

```text
ONYXRT_TEST_DYLIB=/path/libonnxruntime.so cargo test -p onyxrt --test cpu_identity cpu_value_identity_round_trip -- --ignored
ONYXRT_TEST_DYLIB=/path/libonnxruntime.so cargo test -p onyxrt --features dlpack,dlpack-ndarray --test cpu_identity cpu_dlpack_identity_round_trip -- --ignored
ONYXRT_TEST_DNNL=1 cargo test -p onyxrt --test cpu_identity dnnl_prebuilt_provider_creates_session -- --ignored
ONYXRT_TEST_CUDA=1 ONYXRT_TEST_DYLIB=/path/libonnxruntime.so cargo test -p onyxrt --test cpu_identity cuda_prebuilt_provider_creates_session -- --ignored
ONYXRT_TEST_TENSORRT=1 ONYXRT_TEST_DYLIB=/path/libonnxruntime.so cargo test -p onyxrt --test cpu_identity tensorrt_prebuilt_provider_creates_session -- --ignored
```

## Updating the C bindings

Generated bindings are committed so downstream builds do not need Clang or
Anvix. For development, install Anvix with `mise install github:SunDoge/anvix`.
[BUILD.ts](BUILD.ts) pins the Microsoft CPU SDK archive and its SHA-256 for
each supported target. Both the C headers and the test library come from this
archive. Regenerate the bindings or check the committed copy with:

```sh
cargo xtask bindgen
cargo xtask bindgen --check
```

Anvix downloads the SDK on first use. To run the
CPU tests with the pinned library on Linux:

```sh
export ONYXRT_TEST_DYLIB="$(anvix build --json :ort-dylib | jq -er 'select(.type == "artifact") | .path')"
cargo test -p onyxrt --features dlpack,dlpack-ndarray --test cpu_identity -- --ignored
```

The SDK targets cover Linux x64/ARM64 (glibc), macOS ARM64 and Windows x64/ARM64
(MSVC). After the first download, Anvix can reuse the SDK with `ANVIX_OFFLINE=1`.

## License

onyxrt is licensed under the MIT License. Generated ONNX Runtime bindings
retain Microsoft's copyright notice and MIT license.
