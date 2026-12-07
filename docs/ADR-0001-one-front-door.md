# ADR-0001: An engine brick and one front door

**Status:** Accepted in part (shape and screen decided 2026-12-07; front-door name open)
**Date:** 2026-12-07
**Deciders:** maintainer

## Context

The toolchain today is one GPU engine and four small tools, each in its own folder:

| Piece | What it does | Built with | GPU path | On GitHub |
|---|---|---|---|---|
| `dvlt.cu-windows` | photos in, point cloud and camera poses out | CUDA C++20, one 519-line file plus 13 kernel headers; batch files and Python around it | CUDA only (cuBLASLt + CUTLASS, Ampere or newer). No CPU path, no backend layer | yes; CI on Windows only; no release published yet |
| `vfold` | picks the k views that best cover a big photo set | Rust, ONNX Runtime | CUDA, then CPU | yes |
| `vsky` | sky masks, removes sky points | Rust, ONNX Runtime | CUDA, then CPU | yes |
| `vppisp` | evens out exposure and white balance across frames | Rust, wgpu | Vulkan / DX12 / Metal, then CPU | yes |
| `vground` | finds gravity and writes the model upright | Rust, no dependencies | none (needs `gsbox` beside it) | **no** |
| `vwireframe` | point cloud to CAD wireframe for Rhino | Rust workspace, clap, wgpu | wgpu | **no, and not under git** |
| `apollo` | console launcher for vfold + dvlt | Rust, no dependencies, Windows-only | n/a | **no** (local repo since today) |

Forces at play:

1. **Too many ways in.** `reconstruct.bat`, `run.bat`, `apollo.exe`, `vground-drop.exe`, and each tool's own CLI. A newcomer cannot tell which one is the product.
2. **The engine is the only piece that is not a brick.** The four v-tools share a contract (below). The engine is a C++ exe wrapped in a 400-line batch file and two Python scripts, so the zip ships a 248 MB embedded Python. Upstream's pitch is "no Python, one 5 MB binary".
3. **Windows is baked in above the engine.** Batch files, PowerShell packaging, `kernel32` calls in Apollo, CI on `windows-2022` only. The engine source itself already has a Linux path (`Makefile`, `setup.sh`).
4. **The engine cannot run on a Mac.** There is no CUDA on macOS. A Mac build needs a second engine backend, which does not exist yet.
5. **The big files are not ours to shrink.** `cublasLt64_12.dll` is about 490 MB and `weights.dvlt` is 253 MB. The weights are under NVIDIA's non-commercial research licence (redistributable with its licence file).
6. **The bricks already agree on a contract.** Exit 0 or 1, answer on stdout, `[tool]`-prefixed diagnostics on stderr, `--json` where it matters, model looked up at `<exe dir>/model/` then `~/.cache/<tool>/`, hand-rolled arguments.

## Decision

Two programs, built in this order.

### 1. `vdvlt`: the engine as a brick

A Rust executable that owns reconstruction end to end and follows the same contract as vfold, vsky, vppisp and vground.

- **Replaces** `reconstruct.bat`, `run.bat`, `dvlt_postprocess.py` and `dvlt_long.py`. Same flags as `reconstruct.bat` so nothing has to be relearned: `vdvlt <dir|list.txt> [-o out] [-c conf] [-k steps] [-f formats]`.
- **Owns** the VRAM-aware resolution ladder, the step down to a smaller size when the card fills, upright output and every export format. No Python. Past the one-pass limit it asks `vfold` for the views that cover the set best and reconstructs those (see the 2026-12-07 revision below).
- **Drives an engine backend.** Today that is the CUDA `dvlt` binary, found beside `vdvlt` or fetched on first run (`vdvlt fetch`: pinned versions, SHA-256 checked) together with the cuBLASLt library and the weights. A second backend plugs in behind the same seam (ADR-0002).
- **Usable in a pinch on its own.** Drop a folder on the exe: it prints the plan and runs on Enter. Settings live in a flat `vdvlt.cfg` beside the exe (`key = value`). Precedence: flags, then environment, then file, then built-in defaults.
- **Builds on three systems from the first commit.** It reconstructs on Windows and Linux with an NVIDIA card. On a Mac it runs, explains why it cannot reconstruct yet, and exits 1.

As of 2026-12-07 `vdvlt` calls no Python: the post-processing script is ported and checked against the original, and the long-sequence script is dropped rather than ported.

### 2. The front door (name open)

One multi-call executable that is the only thing a newcomer has to download.

- **Links the five bricks as libraries.** Each brick gets a `lib.rs` plus a thin `main.rs`; its standalone exe is unchanged. The front door exposes them as subcommands (`<name> fold`, `<name> sky`, `<name> ppisp`, `<name> ground`, `<name> dvlt`).
- **Runs each stage as its own process** by re-executing itself with that subcommand, so a GPU fault in one stage cannot take down the session.
- **Full-screen form when run bare** (ratatui + crossterm): a paste/drop box for paths, a settings panel moved through with arrow keys, a live log, "redo last run". Drop a folder on the exe and it goes straight to the plan.
- **`--yes` for scripts**: no interaction, exit code only.
- **Owns the routing table** (photo count to route: direct, fold-then-run) and the stage order. One table, in one place.
- **Plain ASCII by default.** Console fonts and code pages differ between machines; the form draws with `-`, `|`, `+` and letters unless the user turns line-drawing characters on. `vdvlt` already turns what the engine and the bricks print into ASCII as it passes through.

### Carried forward from Apollo

- Tool lookup: explicit flag, then environment variable, then beside the exe, then `PATH`.
- A preflight that names exactly what is missing before anything runs.
- Every command printed and written to `run.txt` with exit code and timing.
- Reading a brick's `--json` report and stopping on a red check.
- Settings encoded in the output folder name; an existing output is never overwritten.

Dropped: the hard-wired two-tool pipeline, the second copy of `reconstruct.bat`'s thresholds, and the `kernel32` calls.

## Options Considered

### Option A: Keep Apollo, add the missing tools

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low |
| Cost | Days |
| Scalability | Poor: each new tool is another hard-coded branch |
| Familiarity | High |

**Pros:** smallest change; zero dependencies.
**Cons:** still a folder of loose exes; Windows-only; Python stays; the engine is still not a brick.

### Option B: Thin launcher over separately shipped exes

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low to medium |
| Cost | About a week |
| Scalability | Good: a tool table instead of branches |
| Familiarity | High |

**Pros:** bricks untouched; crash isolation for free.
**Cons:** the release is still a zip of six programs and two copies of ONNX Runtime; launcher and bricks can drift apart in version.

### Option C: Engine brick plus multi-call front door (chosen)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Medium |
| Cost | About two weeks to match `reconstruct.bat`; more for the Python port |
| Scalability | Good: a new brick is one dependency and one subcommand |
| Familiarity | Medium: each brick needs a `lib.rs` split |

**Pros:** one file to download; one version number; one copy of ONNX Runtime; every brick, engine included, still works alone.
**Cons:** the front door grows to roughly 40 to 50 MB; vfold and vsky must stay on the same `ort` version; a small refactor in four repos.

### Option D: Merge everything into one repository

| Dimension | Assessment |
|-----------|------------|
| Complexity | High |
| Cost | High, plus lost history on four published repos |
| Scalability | Good |
| Familiarity | Low |

**Pros:** one build, one issue tracker.
**Cons:** breaks "each brick works alone"; ties a CUDA C++ build to every Rust change.

## Trade-off Analysis

- **"Single executable" versus 750 MB of NVIDIA files.** A literal single file would be a 750 MB exe that still unpacks a DLL to disk. The honest version is a small exe that fetches or sits beside its payload, which is how `rustup`, `uv` and `ollama` ship. Releases also carry a "full" archive for offline use.
- **Linking bricks in versus spawning them.** Linking gives one file. Spawning gives crash isolation. Re-executing the same binary gives both.
- **Zero dependencies versus three systems.** Apollo's zero-dependency console only works on Windows. The bricks, `vdvlt` included, stay dependency-light with hand-rolled arguments; only the front door takes on ratatui and crossterm.
- **Cross-platform now versus the engine.** Everything except reconstruction can run on three systems in the first milestone. Promising a Mac reconstruction before a second backend exists would be untrue.

## Consequences

**Easier**
- The engine is driven the same way as every other tool.
- One download, one command, one settings file.
- A release is a tag: CI attaches per-system archives.

**Harder**
- The Python port was about 75 KB of numpy/scipy code. The post-processing half is done; the pose-graph half was dropped (revision below).
- Tools that talk through text streams make the wording of a failure part of the interface: `vdvlt` recognises the engine's three out-of-memory messages by their text, pinned in a unit test.
- Four brick repos need a `lib.rs` split and a shared `ort` pin.
- Release CI needs CUDA on two runners.

**To revisit**
- **Front-door name.** Working title `apollo`. Whatever is chosen, drop `-win` / `-windows` suffixes: one name, three systems.
- **ADR-0002, second engine backend.** Two candidates: (a) a wgpu/Vulkan port of the DVLT forward pass, which matches "no assumed dependencies" but is a from-scratch rewrite of about 2,500 lines of CUDA with a likely large speed cost; (b) exporting the model to ONNX and running it through ONNX Runtime, which vfold and vsky already ship, reaching Mac, AMD, Intel and CPU at once. A one-week spike should time both on a 64-view set before choosing.
- **Where the CUDA source lives.** Lean: `dvlt.cu-windows` stays the upstream-tracking fork (engine source only, batch and Python removed once `vdvlt` replaces them) and `vdvlt` pulls it in as a submodule, so one build produces both.
- **`vwireframe` (binary `vwire`).** It works: it turns a splat or point cloud into a CAD wireframe for Rhino, and it already uses the same wgpu version as vppisp. It joins the front door as a sixth subcommand once it is under git, has a README, and its sample names are made generic. Its clap and anyhow dependencies come along; that is acceptable for a linked library.
- **`gsboxhot`.** It works too, but it is a batch script around the third-party `gsbox` converter, not a brick. `vground-drop` already converts without reorienting (PLY to SPZ / SOG) and already writes to a `.partial` file and renames on success. What the script still adds, and `vground-drop` should absorb, is the unattended batch: a list of root folders, skipping outputs that exist, one pass per SPZ version, and keeping the machine awake. `gsbox` is GPL-3.0: it stays a separate executable shipped with its licence (or fetched on first run) and is never linked into our binaries.

## Action Items

**Phase 0: tidy the disk**
1. [x] Rescue what existed only in stray copies (sample photo sets, last engine build, Apollo's source).
2. [x] Delete the verified duplicates (17.7 GB).
3. [ ] Remove the last two files in `Apollo-win` once the open Apollo window is closed.
4. [x] Point the local `vfold`, `vsky`, `vppisp` at their GitHub repos.
5. [x] Merge `vground`'s `vground-drop` branches and publish `vground`.
6. [ ] Rebuild `dvlt.exe` from current source (`build.bat`); the main repo has no current build.

**Phase 1: `vdvlt`, matching `reconstruct.bat` on Windows and Linux**
7. [x] Skeleton: arguments, `vdvlt.cfg`, backend lookup, preflight, `run.txt`.
8. [x] Resolution ladder and direct route driving the CUDA backend.
9. [x] Drop-on-exe plan-and-confirm; `--yes`.
10. [ ] CI on Windows, Linux, macOS (workflow written, not yet run); fix the Linux engine build (`Makefile` does not link `platform_compat.cpp`).

**Phase 2: no Python**
11. [x] Port `dvlt_postprocess.py` (exports, upright). All thirteen outputs match the Python script on a real run; upright rotation matches on five past runs and two synthetic scenes.
11a. [x] Drop `dvlt_long.py`; fold down with `vfold` past the one-pass limit.
11b. [x] Harden: odd and long paths, full disk, full card, wrong inputs, command-line grammar, ASCII output.
11c. [ ] `--version` on every brick, so the preflight can print what it found.
12. [x] Weights: `vdvlt --fetch` downloads the checkpoint (SHA-256 pinned), converts it in Rust (byte-identical to `convert.exe`'s output) and offers to on a first run; `--convert` for a checkpoint on disk.
12a. [ ] The same for the engine binary and cuBLASLt, once there is a release to fetch from.

**Phase 3: the front door**
13. [ ] `lib.rs` split in vfold, vsky, vppisp, vground; shared `ort` pin.
14. [ ] Subcommands, self re-execution, routing table.
15. [ ] Full-screen form.
16. [ ] `vwire` as a subcommand; `vground-drop` takes over gsboxhot's unattended batch.

**Phase 4: releases**
17. [ ] Tag-driven release: small exe plus a `full` archive per system.
18. [x] Spike for ADR-0002. The wgpu port moved out of this repository on 2026-12-08 and is its own project, `dvlt-vk` (roles: revision 2026-12-08 below).
19. [x] Backend chosen by the machine (`--backend auto|cuda|vulkan`; NVIDIA card means CUDA, anything else Vulkan); the contract an engine must meet is `docs/BACKEND.md`. Tested with the real CUDA engine and a stand-in Vulkan engine.
20. [ ] `dvlt-vk` meets `docs/BACKEND.md` (reads photos from a list, same arguments); then measure its frames-per-size limits.

## Revision 2026-12-07: the long route is dropped

**What changed.** `dvlt_long.py` (split a long sequence into overlapping chunks, reconstruct each, align them with a similarity transform per chunk and a pose-graph solve) is not ported. Past the one-pass limit `vdvlt` runs `vfold -k N` (default 64, `--fold N`, never more than one pass holds) and reconstructs the chosen views in one pass.

**Why.** In use the script did not align its chunks: point clouds of neighbouring chunks failed to match and the result was unusable. Porting 40 KB of solver to reproduce that faithfully is cost without benefit, and one pass over well-chosen views gives a single consistent frame of reference by construction.

**What it costs.** A very long capture is reconstructed from a subset of its frames; the rest contribute nothing. The poses of the frames that were not chosen are not recovered.

**If stitching is wanted later.** It should be its own decision record. The likely shape is dense matching between chunk overlaps (RoMa or similar) to get reliable correspondences before any alignment, which is a different method from the dropped script and not a port of it.

## Revision 2026-12-08: who is who

Two names, two jobs, fixed by the maintainer:

- **`vdvlt` is the v-family's engine brick for the splat pipeline.** Photos in, point cloud and camera poses out. Everything that is pipeline belongs here: counting and staging frames, the route, the step down in size, upright output, every export, the brick contract. It drives a model engine as a backend. Other 3D feed-forward or looped-transformer models are added on the v side when the time comes; none is planned yet.
- **`dvlt-vk` is the Vulkan port of dvlt.cu**, the working CUDA engine by yassa9. It is an engine, not a brick: same model, same outputs, another GPU API. No pipeline logic goes into it.

**What follows.** The CUDA `dvlt` binary and `dvlt-vk` are two backends for the same model behind one seam in `vdvlt`, and `vdvlt` picks between them by the machine it runs on (the maintainer's plan, 2026-12-08): CUDA where an NVIDIA card answers, Vulkan elsewhere, `--backend` to override. A backend is correct when its output matches the CUDA engine's, judged by rendered views as well as numbers. Of the two candidates listed for ADR-0002, the wgpu port is the one being built; the ONNX Runtime one is not being pursued for now.
