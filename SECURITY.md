# Security

Undercrank is a native library for trusted local files. Requests can specify
filesystem paths and large allocations. Safetensors validation is limited
to supported metadata and layouts. Do not expose the CLI as a service for
untrusted requests. Treat model files, adapter files and build dependencies
as trusted code inputs. Mount assets read-only, restrict writable locations
and keep files unchanged while they are mapped.

Use a private security reporting channel provided by the repository owner
when available. No public reporting endpoint has been configured for this
preview. Avoid posting sensitive findings in public issues. Include the
affected revision, compiler and GPU versions, a minimal synthetic reproducer
and the expected and observed behavior. Remove secrets, private paths,
model data, prompts and user media.
