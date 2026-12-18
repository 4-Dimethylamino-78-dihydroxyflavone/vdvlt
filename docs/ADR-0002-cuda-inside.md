# ADR-0002: The CUDA engine inside the executable

**Status:** Proposed 2026-12-18, and built the same day on the options it recommends, with no answer yet from the maintainer on the questions at the end. The decision sections are as they were written before any kernel; "What was built and measured" was added afterwards, and says where the result differs from the plan.
**Deciders:** maintainer

## Context

`vdvlt` carries one engine (compute shaders through wgpu, `src/engine`) and can start a second, the CUDA `dvlt` binary, when that is unzipped beside it together with a 490 MB `cublasLt64_12.dll`. ADR-0001 (revision 2026-12-18) asks for the second engine inside the executable as well, so that `auto` chooses between two engines that are both always there.

The CUDA binary gets its speed from two NVIDIA libraries: cuBLASLt for the bf16 matrix products (closed, and the 490 MB) and CUTLASS for attention, the 3x3 convolutions and the f32 products (BSD-3-Clause templates, compiled in). The CUDA driver itself (`nvcuda.dll`, `libcuda.so.1`) is on every machine with an NVIDIA card and can load a compiled kernel image (a fatbin) handed to it as bytes.

Three things have to be settled before kernels are written.

## Decision

### 1. Kernels: source in the repository, one fatbin checked in beside it

- `kernels/engine.cu` is the source. `kernels/engine.fatbin` is what `nvcc -fatbin` makes of it: machine code for sm_80 and PTX for compute_80, which the driver compiles on load for families newer than this toolkit knows. `kernels/build.ps1` and `kernels/build.sh` rebuild it; they need the CUDA toolkit (and MSVC on Windows) and are run only by someone who changed a kernel.
- **The fatbin is tracked in git.** `cargo build` then gives the same executable on a machine with no toolkit, offline, and release runners need no CUDA.
- A new `build.rs` looks for the fatbin. Present: it is embedded (`include_bytes!`). Absent: the crate still builds, and `--backend cuda` answers that this build carries no CUDA kernels. `build.rs` never runs `nvcc` and never downloads.
- **A stale fatbin fails `cargo test`.** The build script writes `kernels/engine.fatbin.txt` (SHA-256 of the source with line endings normalised, the `nvcc` version, the flags); a unit test hashes the source again and compares.
- The build script runs `nvcc` on a relative path and checks the PTX for machine paths before it writes anything.

Not chosen: `build.rs` running `nvcc` when it finds one (two people building one commit would get different executables); fetching the fatbin at build time (no network in a build); a fatbin attached to releases only (a build from source would silently lack CUDA).

Cost: a binary of a few hundred KB in the history for every kernel change, and a blob a reader cannot audit except by rebuilding it.

### 2. Tensor cores by hand; cards from Ampere (compute capability 8.0) up

- Matrix products reach the tensor cores through `mma.sync` (m16n8k16: f16 operands, f32 sums) written as inline PTX in `engine.cu`. No cuBLASLt, no CUTLASS, nothing but `nvcc` to rebuild.
- **f16 operands, not bf16.** This is the arithmetic the engine inside already uses through Vulkan's cooperative matrices: every bf16 number up to 65504 and every TF32 number is an f16 number, so one operand format serves the bf16 layers and the TF32 ones, and both engines inside share one set of rounding rules and one check.
- **Minimum card: compute capability 8.0**, the same floor as the CUDA binary: RTX 30 and 40, the A series. RTX 50 runs through the PTX path; not verified here. Older NVIDIA cards and every other vendor get the wgpu engine, as today.
- Three kernels carry the load and are written for this repository: the matrix product (linear layers, transposed convolution), fused attention (scores, softmax and weighted sum in one kernel, keys 64 at a time, as the CUDA binary takes them), and the 3x3 convolution. Tiles are staged in shared memory. Everything else is a line-for-line CUDA form of the existing WGSL kernel.

Not chosen, and kept as the fallback: **CUTLASS compiled into the fatbin** behind small wrapper kernels. It would be nearest to the CUDA binary's speed and would reuse its exact attention and convolution kernels. Against it: a rebuild then needs a CUTLASS checkout as well as `nvcc`; the fatbin carries third-party code (NOTICE entries for CUTLASS and for the xFormers attention kernel in its examples); the kernels stop being this repository's own text. Not chosen for now: Turing cards (7.5), which have a smaller f16 tile; there is no such card here to run it on.

Expectation, stated before measuring: on 56 photos the loop is about 87 % global attention by arithmetic. The CUDA binary does that loop in 5.5 s on an RTX 4060 Ti, the wgpu engine in 23 s. A first hand-written attention kernel will probably land between the two and not match CUTLASS. Whatever it measures goes into the README as it is.

### 3. The seam sits under `Ops`, in `gpu.rs`

Today `encoder.rs`, `looped.rs` and `heads.rs` call `Ops` methods; `Ops` (`ops.rs`) cuts each layer into dispatches and hands each to `Run::step(op, buffers, eight words of parameters, grid)`; `Gpu` (`gpu.rs`) makes buffers and compiles shaders.

- `Gpu`, `Run`, the buffer handle and the kernel handle become backend-neutral: one concrete type each, with two variants inside (wgpu, CUDA). No generics, no trait objects.
- **A kernel has one contract on both sides:** eight 32-bit words of parameters, a list of buffers, a grid of work groups. Every WGSL shader gets a CUDA kernel of the same name that takes the same parameter block.
- So `ops.rs`, the three model files and `check.rs` exist once. `vdvlt engine --check --backend cuda` is the same check, kernel by kernel against `ops::cpu`, run through the other backend; it cannot drift from what the shader check covers.
- What differs per backend is kept to: the kernel text; work-group sizes; three tile sizes the tensor kernels report to `Ops` (queries per attention group: 16 through Vulkan, 64 in CUDA); and `Run::flush` (wgpu collects dispatches into a submission, CUDA launches are queued in order already).
- **Buffers stay f32 holding bf16-rounded numbers**, as in the wgpu engine; this is why that engine takes half the CUDA binary's memory, and the CUDA engine inside should too. The price is a pass that packs f32 to f16 before each tensor-core product and a pass after it for bias, GELU and rounding: by estimate under a second over a 56-photo loop. If the measurement says otherwise, fusing both into the product kernel is the first change.
- The CUDA variant is compiled on Windows and Linux only.

Not chosen: a seam above `Ops` (a trait with `linear`, `attn`, `norm`, two implementations), which makes two copies of the dispatch logic and of the check; `Ops<G>` generic over the backend, which puts a type parameter on every model type and compiles the model twice.

### 4. Loading, probing, choosing

- `src/engine/driver.rs` binds the CUDA driver API, opened by name at run time, and `src/engine/cuda.rs` is the backend built on it. No library: CUDA is reported as not available, in a sentence. The binding is written for this repository; the sibling tool `vloopmap` (non-commercial licence) was read for the approach and none of its code is used.
- A full card (`CUDA_ERROR_OUT_OF_MEMORY`) ends the stage with the same "out of memory" line the wgpu engine prints, so the step down a size works unchanged.
- `vdvlt engine --probe` prints one line per backend this machine can use, the one `auto` would take first. `vdvlt engine --backend cuda|builtin ...` picks one for a run, a check or a soak.
- `tools::pick`: `auto` takes CUDA where the probe lists it (driver library found, card at 8.0 or above, kernels in this build, image loads), the wgpu engine everywhere else, and moves to the wgpu engine when a CUDA stage chosen that way fails for a reason other than a full card. An external `dvlt` is reached through `--engine <path>` only; the search of `engine/`, sibling checkouts and `PATH`, and the hunt for `cublasLt64_12.dll`, go.

## What was built and measured, on the one machine there is (RTX 4060 Ti 16 GB, Windows 10, 2026-12-18)

**Built as decided,** with these differences:

- The driver binding is its own file, `src/engine/driver.rs` (17 calls); `cuda.rs` holds the backend. The wgpu backend moved to `src/engine/wg.rs`, and `gpu.rs` is now only the layer both sit under.
- One more kernel than the three planned was written for the card instead of copied from its shader: layer norm, a warp to a row. It keeps the shader's order of additions, so its sums are the shader's, and went from 7.2 ms to 1.4 ms a call on 54712 rows.
- Two tile sizes differ per backend, not three: the queries one attention work group owns (16 through Vulkan, 64 in CUDA) and the arithmetic one tensor-core dispatch may hold. The second was not foreseen: the CUDA driver runs one launch at a time, so a launch has to hold enough work groups to fill the card (892 for global attention on 56 photos), where through wgpu many short dispatches share one submission.
- `tools::pick` has a third backend, `External`, for an engine named with `--engine`; it cannot be asked for by name. With the search for a separate engine gone, the weights of a sibling `dvlt.cu` checkout are no longer found either: they come from `--weights`, `model/` beside `vdvlt`, or the user cache.

**Checked:**

- Every kernel against `ops::cpu`, both rounding modes, with and without tensor cores: 56 checks, all pass, through both backends. Tiled attention against one pass: 100.00 % and 99.99 % of bits the same.
- Six photos, by `parity` from 17 rendered views, every point kept: against the dvlt.cu binary 1.69 % of pixels changed, depth 0.81 % at the 95th percentile, points 0.91 % of the scene's radius at the 99th; against the wgpu engine 1.58 %, 0.81 %, 0.82 %. Two runs of the dvlt.cu binary differ by 1.0 %, 0.55 %, 0.52 %. The sheets of views were looked at: the same picture from every angle, with speckle on edges. All rows are in `docs/BACKEND.md`.
- Two runs of the CUDA engine inside leave the same `scene.ply` and `poses.json`, byte for byte, on 6 and on 56 photos. The dvlt.cu binary does not.
- `vdvlt <photos> --backend cuda` from a folder holding nothing but the executable: runs, and the stage it starts is itself.
- `cargo build --release` and `cargo test --release` with no warnings (62 tests). A copy of the crate without `kernels/engine.fatbin` builds with no warnings, passes the same tests, and answers `cuda: not usable: this build of vdvlt carries no CUDA kernels`. `cargo check` for Linux passes.

**Timed,** the model stage at 504 px and 16 loop steps, while nothing else was using the card:

| | CUDA inside | wgpu inside | dvlt.cu binary |
|---|---|---|---|
| 6 photos, whole stage | 1.3 s | 2.0 s | 1.4 s |
| 6 photos, the loop | 0.29 s | 0.39 s | 0.16 s |
| 56 photos, whole stage | 15 s | 34 s | not timed cleanly |
| 56 photos, the loop | 6.2 s | 23 s | 4.6 s |
| 56 photos, peak video memory | 4.0 GiB | 5.0 GiB | 8.2 GiB |
| 80 photos, whole stage and peak | 21 s, 5.7 GiB | 62 s, 6.3 GiB | not measured |

**The expectation held: the hand-written kernels do not match cuBLASLt and CUTLASS.** The loop on 56 photos takes 6.2 s against 4.6 s (the 5.5 s quoted above was an earlier run of the same binary). Where the 6.2 s goes, by the engine's own profile:

- Attention, about 63 %. The kernel does 38 TFLOPS on this card (243 ms for 54712 tokens by 12 heads). Of that time about 190 ms are the two products, 24 ms the copying of keys and values into shared memory, 27 ms the softmax between the products. What was tried: reading operand tiles with `ldmatrix` in place of pair-by-pair loads and a hand-turned copy of the values (282 to 243 ms); the card's own 2^x instruction in place of `exp2f`, and no key mask where a chunk is full (320 to 282 ms). Left as it is: the multiplies themselves, which is where CUTLASS is better.
- The matrix products of the linear layers, about 12 %: 35 to 39 TFLOPS.
- The passes that f32 buffers cost (packing to f16 before a product, bias, GELU and rounding after it, the query and key preparation), about 19 %, or a little over a second. The estimate above said under a second. These are the price of the memory figure in the table, and fusing them into the product kernels is the next thing to try.

The dvlt.cu binary's whole run could not be timed cleanly: it took 150 s of wall clock on 56 photos here, most of it before its first stage, on a card a third of which other programs held.

**Not possible here, and not done:** any other card; RTX 50 (the PTX path); Linux beyond the type-check, so `kernels/build.sh` has never been run; a machine without the NVIDIA driver, where the missing-library answer is one sentence by the code and was not watched; a CUDA run that fills the card; the move from a CUDA stage that fails mid-run to the wgpu engine; more than 80 photos through CUDA, or the limits of the smaller sizes.

The machine was shared with another program's GPU work for part of the day. Times above are from runs made while the card was otherwise idle; the same 80-photo stage that takes 21 s took 446 s once while another program was on the card, and finished correctly.

## For the maintainer to decide

1. **Hand-written `mma.sync`, as built, or CUTLASS in the fatbin.** The table above is what hand-written costs: about a third more time in the loop than the dvlt.cu binary, half its memory, no third-party code in the fatbin and nothing but `nvcc` to rebuild it.
2. **A binary fatbin tracked in a public repository** (as built: 519 KB, with its source hash beside it and a test that fails when they disagree), or releases only.
3. **Whether the compiled kernels may be published as they are.** The fatbin is this repository's source put through NVIDIA's compiler, and holds what that compiler adds to any program (its device maths routines). NOTICE says so. The CUDA Toolkit's licence is the maintainer's to read before the first release that carries it.

Settled since this was first written: `auto` prefers CUDA (the maintainer, 2026-12-18, recorded in ADR-0001).
