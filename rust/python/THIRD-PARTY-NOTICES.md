# Third-party code in the `orss-core` wheel

The compiled module is linked statically with the crates below. Each is offered under MIT or
Apache-2.0; `orss-core` takes them under the Apache License 2.0, whose text is the `LICENSE`
file beside this one. None of them ships a NOTICE file.

| Crate | Copyright | Offered under | Source |
|---|---|---|---|
| pyo3 0.30.1 | the PyO3 project and contributors | MIT or Apache-2.0 | https://github.com/pyo3/pyo3 |
| pyo3-ffi 0.30.1 | the PyO3 project and contributors | MIT or Apache-2.0 | https://github.com/pyo3/pyo3 |
| libc 0.2.192 | the Rust project developers | MIT or Apache-2.0 | https://github.com/rust-lang/libc |
| once_cell 1.21.4 | Aleksey Kladov and contributors | MIT or Apache-2.0 | https://github.com/matklad/once_cell |
| portable-atomic 1.15.0 | Taiki Endo and contributors (only on processors without 64-bit atomics, so not in the macOS arm64 or Linux x86-64 wheels) | Apache-2.0 or MIT | https://github.com/taiki-e/portable-atomic |

The wheel also contains the Rust standard library and what it links (`core`, `alloc`, `std`;
the Rust project developers; MIT or Apache-2.0; https://github.com/rust-lang/rust).

Crates used only while building (procedural macros and build scripts: heck, proc-macro2,
pyo3-build-config, pyo3-macros, pyo3-macros-backend, quote, syn, target-lexicon,
unicode-ident) contribute no code of their own to the wheel.

## Code taken from NumPy

`rust/core/src/trig.rs` follows the single-precision sine and cosine of NumPy
(`numpy/_core/src/umath/loops_trigonometric.dispatch.cpp`), so that both tracers draw the same
rays. NumPy is offered under the BSD 3-Clause licence:

```
Copyright (c) 2005-2025, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of the NumPy Developers nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
