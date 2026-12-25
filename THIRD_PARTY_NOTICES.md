# Third-party notices

raminfer includes the following open-source code (in `third_party/`). Their licenses require these notices to
accompany binary copies.

## Xbyak — JIT assembler for x86/x64 (https://github.com/herumi/xbyak)

Copyright (c) 2007 MITSUNARI Shigeo. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

- Redistributions of source code must retain the above copyright notice, this list of conditions and the following
  disclaimer.
- Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
  following disclaimer in the documentation and/or other materials provided with the distribution.
- Neither the name of the copyright owner nor the names of its contributors may be used to endorse or promote
  products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## xxHash — fast hash algorithm (https://github.com/Cyan4973/xxHash)

Copyright (C) 2012-2023 Yann Collet

BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

- Redistributions of source code must retain the above copyright notice, this list of conditions and the following
  disclaimer.
- Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
  following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Basalt — tensor core matrix multiply technique (https://github.com/jesdga95/basalt)

The CUDA kernels in `src/gpu_cuda/kernels/gemm_sm80.cu` use a rounding-constant accumulator technique taken from Basalt.

MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## llama.cpp server, downloaded when needed (https://github.com/ggml-org/llama.cpp)

Not part of the raminfer download. For a model that raminfer's own engine cannot run, raminfer downloads the unmodified
release b13712 of llama.cpp from its GitHub page and runs its `llama-server` as a separate program. llama.cpp has the
same MIT license as its web UI below (Copyright (c) 2023-2026 The ggml authors).

On computers with an NVIDIA card, llama.cpp's release also supplies NVIDIA CUDA runtime libraries (`cudart-...`). They
are NVIDIA's property and are covered by the NVIDIA CUDA Toolkit End User License Agreement
(https://docs.nvidia.com/cuda/eula/).

## cloudflared, downloaded when needed (https://github.com/cloudflare/cloudflared)

Not part of the raminfer download. `raminfer share` uses the cloudflared installed on the computer, or else downloads
the unmodified release 2026.12.2 from Cloudflare's GitHub page and runs it as a separate program. It is licensed under
the Apache License 2.0 (Copyright (c) Cloudflare, Inc.); use of Cloudflare's service is subject to Cloudflare's terms.

## llama.cpp web UI ("Llama Chat") (https://github.com/ggml-org/llama.cpp, `ui/apps/chat`)

The chat page served by `raminfer web` / `serve` is llama.cpp's prebuilt web UI, unmodified
(`third_party/llama-ui/`, tag b12669).

MIT License

Copyright (c) ggml

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

That bundle is compiled from JavaScript libraries listed in llama.cpp's `ui/apps/chat/package.json`, under their own
licenses, among them: Svelte, SvelteKit, bits-ui, svelte-sonner, vaul-svelte, mode-watcher, CodeMirror, Lezer,
unified / remark / rehype, KaTeX, fflate, uuid, clsx, Tailwind CSS, tailwind-merge, tailwind-variants and the Model
Context Protocol SDK (MIT); Lucide (ISC); highlight.js (BSD-3-Clause); Dexie, PDF.js and @internationalized/date
(Apache-2.0); DOMPurify (Apache-2.0 or MPL-2.0). Their license texts are available from each project.
