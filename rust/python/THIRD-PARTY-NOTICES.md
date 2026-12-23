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
