# Contributing

Undercrank is developed by NexPrior, Inc. under the [MIT License](LICENSE).
For a bug report, include the smallest request that reproduces the problem,
the build options and the GPU model. For a performance change, describe
which part of inference you measured and how you checked the result.

## Local checks

Follow the [build guide](docs/build.md) and run both test labels. The CPU
label covers the CLI, C API and host-side logic. A CUDA toolkit is required to
build even if you only run CPU tests. The GPU label exercises device and
kernel behavior with synthetic inputs. Neither label needs a checkpoint.

For packaging changes, install to an empty prefix and build the standalone
[examples](examples/) against it. For performance changes, start with a
relevant kernel or block. Record GPU, driver, toolkit, backend, build flags,
dimensions, warmup and repetitions. Separate initialization from repeated
calls. Report any numerical or visual differences. A kernel speedup alone
does not establish the improvement in generation time.

## Scope and provenance

Keep changes focused. Add a regression test where possible. Document any
new defaults. Preserve the requested inference settings across input sizes
and adapter combinations. Plan memory use and transfers before execution.
Report incompatible settings and allocation failures to the caller.
For external code, record the source revision, license and modifications. Keep model files, private prompts,
real input media, generated outputs, credentials and machine-specific paths
out of patches and logs. See [security guidance](SECURITY.md) for sensitive
reports.
