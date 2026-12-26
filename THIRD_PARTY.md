# Third-party software and model terms

Copyright (c) 2026 NexPrior, Inc.

Undercrank's original code and documentation are distributed under the
[MIT License](LICENSE). Third-party software and model files retain their own terms.

This source distribution contains no model weights, tokenizer data, training
data, generated media, or third-party binary libraries.

## Model assets

Obtain your own weights and check the terms of every checkpoint, tokenizer,
decoder and adapter before use. See the
[MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
for the upstream model. It includes geographic and use restrictions, conditions
on distribution and additional commercial terms. Check the current agreement
before deploying a service or distributing a product that incorporates H3.
The engine’s license cannot grant rights to those materials.
Undercrank is an independent implementation and is unaffiliated with MiniMax.

## Build dependencies

| Component | Use | Upstream terms |
| --- | --- | --- |
| NVIDIA CUDA Toolkit, CUDA runtime, cuBLAS, cuRAND | CUDA compilation, math and device functions | [NVIDIA SDK license and CUDA supplement](https://docs.nvidia.com/cuda/eula/index.html) |
| NVIDIA cuDNN | Optional attention backend | [cuDNN license](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) |
| ICU | Unicode processing | [Unicode license](https://www.unicode.org/license.txt) and notices in the installed ICU release |
| nlohmann/json | Parsing and serializing data | [MIT](https://github.com/nlohmann/json/blob/develop/LICENSE.MIT) |
| SageAttention | Optional CUDA kernels | [Apache-2.0](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/LICENSE) |

The SageAttention option reads headers from a separate checkout, removes host
framework includes in marked build-directory copies and preserves upstream
notices. These headers include work by the SageAttention team (2024) and
FlashInfer team (2023). The copies are private build inputs.

Before redistributing a compiled library or CLI, inventory the specific versions
and linked or embedded code. Include required notices and license texts for
those versions, including nlohmann/json, and, when enabled, the Apache-2.0
license and applicable notices for SageAttention. Check NVIDIA's redistribution
lists for the particular SDK before packaging any runtime files. This repository
does not grant permission to redistribute SDKs or model assets.
