# vdvlt

Photos in, point cloud and camera poses out. `vdvlt` is NVIDIA's [DVLT](https://research.nvidia.com/labs/dvl/projects/dvlt/) as one executable that stands on its own: the model, both of its GPU engines, the pipeline around them and every export are inside it. There is nothing to install beside it: the weights, and the sibling tools a run uses, are downloaded once by the executable itself.

```
vdvlt C:\Photos\scene                 ->  C:\Photos\scene_out_dvlt
vdvlt C:\Photos\scene 0.3 12          ->  same folder, conf 0.3, 12 loop steps
vdvlt C:\Photos\scene\vfold-60.txt    ->  C:\Photos\scene_vfold-60_out_dvlt
vdvlt C:\Photos\scene -f all --no-sky --no-ppisp   ->  the engine alone, every export
vdvlt C:\Photos\scene --plan          ->  show what would run, run nothing
vdvlt --post C:\Photos\scene_out_dvlt -f colmap,las   ->  more exports from a finished run
```

Or drop a folder, a `.txt` list, or a handful of photos on the executable. It prints the plan and waits for Enter.

## It stands on its own

Version 0.1 was a driver: it started a separate CUDA engine, which was a 329 MB download for NVIDIA cards under Windows, and it could not reconstruct anything without it. From version 0.2 the engine is part of `vdvlt`, and none of that is needed.

| What you might expect to need | What `vdvlt` does |
|---|---|
| A separate engine program | The model is inside the executable, twice: one engine for NVIDIA cards, one for any card. The model stage is `vdvlt` starting itself again. |
| The CUDA toolkit, cuBLAS (`cublasLt64_12.dll`, 490 MB), CUTLASS | None of them. Its CUDA kernels are its own, compiled ahead and carried inside, and handed to the CUDA library that is already part of the NVIDIA graphics driver. |
| An NVIDIA card | Any card with Vulkan, DirectX 12 or Metal runs the second engine. |
| Python, PyTorch, a virtual environment | None. Reading the photos, the model and every export are in the one file. |
| The sibling tools (vsky, vppisp, vfold) | Optional. They are used where they are found, and on Windows downloaded when they are not; without them the run is the model alone. |
| A CUDA compiler to build it | Rust only. The compiled kernels are in the repository. |

What it does need:

- **A graphics driver**, the one the card already has.
- **The model weights, once.** They are NVIDIA's, under NVIDIA's licence for non-commercial research and evaluation, so they are not inside the executable and not in this repository. The first run downloads and prepares them (468 MB, 253 MB kept), or `vdvlt --fetch` does; it uses `curl`, which Windows 10 and later, macOS and most Linux systems have.

So one file can be carried from computer to computer, and with the folder `vdvlt --fetch` fills around it, to computers with no network too. It looks at the machine before every run and takes the engine that machine can use.

`vdvlt` does not depend on [dvlt.cu-windows](https://github.com/4-Dimethylamino-78-dihydroxyflavone/dvlt.cu-windows) any more. That repository is still the CUDA C++ engine in its own right, and can still be plugged in by name (`--engine`, below). The model code here began as a port of [dvlt.cu](https://github.com/yassa9/dvlt.cu), and NOTICE says what came from where.

How far "on its own" has been shown: both engines have run on one Windows machine with an RTX 4060 Ti. On Linux and macOS it builds and passes its unit tests, on machines with no graphics card, so neither engine has run there. AMD, Intel and Apple cards have not been run at all. [Status](#status) has the list.

## Get it

Version 0.2, which this page describes, is in the source and is not a release yet. The download on the releases page is still 0.1.0, the older arrangement that needs the separate engine. Until 0.2 is released, build it:

1. `cargo build --release` in a checkout of this repository. Rust is all it takes. Put `target/release/vdvlt` in a folder of its own.
2. Run it. What it needs and does not find, the model weights first of all, it downloads once. `vdvlt --fetch` gathers everything in its folder at once, for a computer that will be offline later or for copying the folder to one.
3. On a machine that is new to it, run `vdvlt --check` once. It tests the card and its driver against the same arithmetic on the CPU, on each engine that has a card.

The folder can hold more, and everything in it is found without being told:

```
vdvlt            the executable
model/           weights.dvlt and NVIDIA's licence, written by the first run or --fetch
runtime/         sibling tools that were downloaded
vsky  vppisp  vfold      sibling tools, each optional
```

## What it does

1. Counts the frames and asks the card how much memory is free.
2. Picks a route: one pass at 504 / 448 / 392 / 336 px. When the set is too big for one pass, `vfold` picks the views that cover it best (64 by default, `--fold N`) and those are reconstructed.
3. Uses its siblings where the photos call for them: `vsky` keeps the sky out of the cloud, `vppisp` evens out exposure and colour across the photos (a second engine pass, so it is left out when EXIF says every photo was shot at one exposure). `--no-sky` and `--no-ppisp` leave them out; `--sky` and `--ppisp` insist, and fail before running if the tool is missing and cannot be downloaded. One that was not asked for by name and fails on the way costs its own step and a line saying so, not the run.
4. Opens the graphics card, checks that everything else it needs is present and starts, and names anything that does not, before running.
5. Runs each stage as its own process, printing every command and writing it to `run.txt` in the output folder with its exit code and time. The model stage is `vdvlt` itself, started again as `vdvlt engine ...`, so a fault on the card ends that stage and not the run, and the card is free again for the next tool.
6. Finds which way is up and writes the exports itself: `ply`, `glb`, `las`, `xyz`, `pcd`, `npz`, `colmap`, `transforms`.

No Python is involved at any point.

## Two engines inside, chosen by the machine

Two engines run the same model, both are inside `vdvlt`, and `vdvlt` looks at the machine before each run to choose between them.

**CUDA comes first.** Where an NVIDIA card of the RTX 30 series or later answers, the model's kernels are handed to the CUDA library that is part of the card's driver (`nvcuda.dll`, `libcuda.so.1`). Nothing is installed for it: no CUDA toolkit, no cuBLAS. The kernels are in `kernels/engine.cu`, compiled once into `kernels/engine.fatbin` and carried in the executable; the matrix products run on the card's tensor cores.

**The engine for any card is the backup.** It runs the model as compute shaders through Vulkan, DirectX 12 or Metal, and needs nothing but a graphics driver. It is used on every machine without such an NVIDIA card (AMD, Intel, Apple, older NVIDIA), and on an NVIDIA machine where CUDA cannot use the card: the plan then says what is in the way. If CUDA was chosen by `vdvlt` and fails during a run for a reason other than a full card, the run says so in one line and goes on with the backup. On a card whose driver offers tensor cores to shaders (NVIDIA RTX) the backup uses them too; elsewhere it does the same arithmetic in plain shader code, which is slower and gives the same result to within rounding. `--no-tensor-cores` forces the plain code on either engine.

`--backend cuda` or `--backend builtin` (or `backend =` in `vdvlt.cfg`) overrides the choice, and the plan printed before each run names the engine, the card and the reason. `vdvlt engine --probe` says which of the two this machine can use. `vdvlt engine --help` describes the model stage as a command of its own; [docs/BACKEND.md](docs/BACKEND.md) is the contract an engine meets.

### A separate engine, only when you name one

`--engine <path>` runs a separate program that meets that contract in place of the two inside, such as the `dvlt` binary of [dvlt.cu-windows](https://github.com/4-Dimethylamino-78-dihydroxyflavone/dvlt.cu-windows/releases/latest) (cuBLASLt and CUTLASS; a 329 MB download). It is the quickest of the three in the model's loop. `vdvlt` never looks for one: it is the path you give, or it is not used.

### Measured

On one machine (RTX 4060 Ti 16 GB, Windows 10, 4:3 photos at 504 px, 16 loop steps, 2026-12-18; times are for the model stage, taken while nothing else was using the card):

| | CUDA, inside | any card, inside | separate dvlt.cu engine |
|---|---|---|---|
| 6 photos, whole stage | 1.3 s (5.1 s without tensor cores) | 2.0 s (about 4 s without tensor cores) | 1.4 s |
| 6 photos, the loop | 0.29 s | 0.39 s | 0.16 s |
| 56 photos, whole stage | 15 s | 34 s | not timed cleanly here |
| 56 photos, the loop | 6.2 s | 23 s | 4.6 s (5.5 s in an earlier run) |
| 56 photos, peak video memory | 4.0 GiB | 5.0 GiB | 8.2 GiB |
| 80 photos, whole stage | 21 s, 5.7 GiB | 62 s, 6.3 GiB | not measured |
| needs, besides the card's driver | nothing | nothing | its own download, with `cublasLt64_12.dll` (490 MB) |
| names it can open | any | any | plain ASCII, under 260 characters |
| two runs of the same photos | the same file, byte for byte | the same file, byte for byte | differ slightly |

Peak video memory is what `nvidia-smi` showed in use at the most, less what was in use before the run started (the separate engine reports 9.4 GB for itself). The 80 photos of the CUDA column are the 56 with 24 of them given twice.

CUDA inside is nearly four times as quick as the backup in the loop on a large set and takes less memory than either of the others, which is why it comes first. Standing alone has a price, and this is it: CUDA inside does not reach the separate engine's loop, 6.2 s against 4.6 s on 56 photos. Its tensor-core kernels are written by hand for this repository, and NVIDIA's own (cuBLASLt for the products, CUTLASS for attention) are quicker. The first run of the backup on a machine takes some seconds longer, once, while the driver builds its shader cache; the first CUDA run of a newly built executable took about 5 s longer here, once.

## Settings

`vdvlt --init` writes a commented `vdvlt.cfg` beside the executable. Precedence: what you type, then environment variables (tool paths), then the `preset.*` keys when you pass `-d`, then the file, then built-in defaults.

## Where it looks for things

For the weights, vsky, vppisp and vfold, in this order: a path you gave (flag, environment variable, or `vdvlt.cfg`), beside `vdvlt`, a sibling source checkout, then `PATH`, then `runtime/` beside `vdvlt` and `~/.cache/v-tools`, where downloaded tools are kept. A path you gave that does not exist is an error; it is never quietly replaced. A separate engine is never looked for: it runs only when you name it.

| Thing | Flag | Environment |
|---|---|---|
| `model/weights.dvlt` | `--weights` | `VDVLT_WEIGHTS` |
| vsky, vppisp, vfold | | `VSKY`, `VPPISP`, `VFOLD` |
| a separate `dvlt` engine, to run instead of the two inside | `--engine` | `VDVLT_ENGINE` |

## Downloads

What a run needs and cannot find is downloaded before it starts:

| what | when | size |
|---|---|---|
| the model weights | any run | 468 MB |
| vsky, with its network | unless `--no-sky` | 91 MB |
| vppisp | when the photos were not all shot at one exposure, or `--ppisp` | 3 MB |
| vfold, with its network | when the set is too big for one pass | 162 MB |

- The sizes and SHA-256 of all of them are in the source ([src/weights.rs](src/weights.rs), [src/siblings.rs](src/siblings.rs)); a download that differs is not used. The licence each comes under is printed before it is fetched.
- `--fetch` without an input makes the folder of the executable complete and exits. All of the table goes into `model/` and `runtime/` there (when the folder can be written to), also what this machine already has in `~/.cache`, on `PATH` or in a checkout: weights and networks are copied from there, the rest is downloaded. That folder can be copied to a computer with no network. A folder that has only done a run may not be: a run uses what it finds elsewhere on the machine and does not copy it.
- `--no-fetch`, or `V_NO_FETCH=1`, downloads nothing. `--plan` downloads nothing and says what a run would. With both, the plan is still printed, and everything that is not here is listed after it with how to get it by hand.
- `V_FETCH_FROM` names a folder or an address that holds the same files, under the names in the source, and is used instead of where they are published.
- **The fetched `vsky` and `vfold` (0.1.0) work on the CPU** unless the machine has the CUDA 12 toolkit and cuDNN 9 on `PATH`: their zips do not carry those libraries. They say that CUDA is unavailable and go on, with the same result; the plan says so too. Timed on 60 photos of 1024x678, on a 12-thread machine that had other work: `vsky` 0.67 s a photo, `vfold` 0.48 s a photo. `vppisp`, and the engines inside `vdvlt`, use the card through its graphics driver.
- The sibling tools are fetched on Windows only. They go into `runtime/` beside `vdvlt`, or into `~/.cache/v-tools/` when that folder cannot be written. One that a run can do without and that cannot be had costs a line saying so; `vfold`, for a set too big for one pass, is an error.

## The model weights

The model needs `weights.dvlt`, made from NVIDIA's published checkpoint. `vdvlt` gets and makes it itself:

```
vdvlt --fetch                      put weights.dvlt beside vdvlt: copied if this machine has it, else made from the checkpoint; then the sibling tools
vdvlt --convert model.safetensors  make weights.dvlt from a checkpoint already on disk
```

- On a first run without weights, `vdvlt` asks whoever is at the keyboard before it downloads them. With `--yes` or `--fetch`, or with nobody there, it says what it fetches and goes ahead.
- The download is 468 MB from `huggingface.co/nvidia/dvlt` and needs `curl` (part of Windows 10 and later, macOS and most Linux systems). It resumes if cut off. The file's SHA-256 is checked against the value this version was written for; anything else is refused and removed.
- The weights and NVIDIA's licence (`DVLT-LICENSE.txt`) go into `model/` beside `vdvlt`, or into `~/.cache/vdvlt/` when that folder cannot be written. The checkpoint is deleted after conversion; `weights.dvlt` is 253 MB.
- Weights are looked for in this order: `--weights`, `model/` beside `vdvlt`, the user cache, and, when `--engine` names a separate engine, `model/` beside that. Every engine reads the same file.
- `VDVLT_FETCH_URL` replaces the address of the checkpoint and its licence (a mirror, or a `file://` folder, with the files named as NVIDIA names them). `V_FETCH_FROM`, when set, comes before it.

The weights are NVIDIA's, under a licence for non-commercial research and evaluation only.

## Conventions

- stdout: the output folder, one line, on success. Nothing else.
- stderr: everything else, prefixed `[vdvlt]`.
- exit code: 0 on success, 1 on any failure.
- One executable. At run time it needs a graphics driver and nothing else; `curl`, and on Windows `tar`, are used once, for the [downloads](#downloads).

## What it copes with

- **Names.** Spaces, brackets, `&`, `%`, accents, kanji, emoji and very long paths are fine for the input and for the output. The engines inside `vdvlt` open them as they are. A separate dvlt.cu engine (`--engine`) can only open short ASCII paths, so when it runs, frames with other names are hard-linked (copied when the disk cannot link) under numbered names in a working folder, and an output folder with such a name is written in a plain stand-in and moved into place.
- **The command line.** `--flag value`, `--flag=value` and `-f=value` all work. A flag where a value belongs (`-o -y`) is refused as a forgotten value. Everything after `--` is a path. A bare number is conf or loop_steps, a bare format name is a format; neither is ever taken for the output folder. A second folder that holds photos is refused as a second input instead of being written into. The stray quote `cmd.exe` leaves on `"C:\dir\"` is dropped.
- **Wrong things dropped on it.** A video, a HEIC or TIFF, a folder whose photos are one level down, a single photo: each is named for what it is, with what to do instead.
- **Memory.** The plan is made from the memory that is free now, not from the size of the card. If the engine still reports a full card, the stage is run again one size down (504, 448, 392, 336) before giving up. Point clouds are streamed to disk; large buffers are asked for with a check, so too little RAM is a message and not a crash.
- **Disk.** Every output file is written under a temporary name and renamed when complete, so a full disk or a killed run never leaves a half-written file under a real name. A failed run keeps its working folder and says where it is.
- **Consoles.** Everything `vdvlt` prints is plain ASCII, and what the engine and the bricks print is turned into ASCII as it passes through (box-drawing characters become `-`, `|` and `+`), so the output reads the same in any font and code page.
- **Rotated photos.** A frame stored sideways with an EXIF rotation tag is not re-encoded for the camera exports: the camera is rolled to match the stored pixels and the tag on the copy is reset.

## Limits worth knowing

- On Windows a card that fills up usually spills into ordinary RAM and becomes very slow rather than failing. Another program working on the card slows a run the same way: an 80-photo stage that takes 21 s alone took 446 s once while another program was using the card. The step down a size only happens when the engine actually reports a full card; planning from free memory is the real protection. If a run is crawling, something else took the card after the plan was made.
- The frames-per-size limits were set on the separate dvlt.cu engine, which takes the most memory of the three. The engine for any card was measured at those limits and uses about half the memory there, so they are safe for it and not yet tight. CUDA inside has been run to 80 photos at 504 px, where it takes less again (5.7 GiB); it has not been run at the limits of the smaller sizes.
- Only `nvidia-smi` is asked how much video memory there is. On any other card (AMD, Intel, Apple) memory is assumed to be 8 GiB unless `--vram <MiB>` says otherwise.
- The engines do not give identical numbers: they add up in different orders, and the separate dvlt.cu engine decodes JPEG with a different library. On the one scene compared (six photos, drawn from 17 viewpoints) 1.6 % of the drawn pixels change visibly between the two engines inside and 1.7 % between either of them and dvlt.cu, against 1.0 % between two runs of dvlt.cu and 3.8 % between 12 and 8 loop steps; points move by a median of 0.2 % of the scene's radius and cameras by at most 0.12 degrees. The table is in [docs/BACKEND.md](docs/BACKEND.md).
- CUDA inside needs a card of compute capability 8.0 or more (RTX 30 series and later, and the workstation cards of those families). Older NVIDIA cards run on the engine for any card.
- Photos are JPEG (baseline or progressive, 8 bits) or PNG. CMYK JPEGs are converted, and that path has no test photo behind it yet.
- Past the one-pass limit only the chosen views are reconstructed. There is no stitching of several passes: the engine's Python script for that was not ported because it did not align its pieces reliably.
- `npz` is written stored, not deflated. The ground-plane fallback of the upright step uses its own fixed random seed, so on a scene that needs the fallback the rotation can differ slightly from the old Python script's.
- `--post` cannot rebuild `colmap` or `transforms` for a `--ppisp` run unless the corrected frames were kept (`--keep-prep`).
- Mirrored EXIF orientations (2, 4, 5, 7) are refused for the camera exports.

## Status

Early. What has been run, and what has not:

- **Run:** Windows 10 with an NVIDIA RTX 4060 Ti: through Vulkan, with and without tensor cores, up to 120 photos; through CUDA inside, up to 80 photos with tensor cores and on six without, every kernel checked against the CPU both ways; the automatic choice between the two; a run from a folder that holds the executable and nothing else; a build without the compiled kernels, which says so and uses the backup.
- **Built and unit-tested, with no card to run on:** Linux (Ubuntu 26.04) and macOS (macOS 26 on Apple silicon), on this repository's check machines, 2026-12-18. The release build gives no warnings there, the 62 unit tests pass and `vdvlt --help` prints. That covers compiling and linking both engines on each system. Neither engine has opened a card on either, so nothing is known yet about the model's results there.
- **Not run:** CUDA inside on any other card. An RTX 50 card gets the kernels compiled by its driver from the PTX carried beside the machine code, a path this machine cannot take. A machine with no NVIDIA driver at all (the answer there is one sentence and the backup, by the code; it was not watched happening). A CUDA run that fills the card and steps down a size. The move from a CUDA engine that fails mid-run to the backup, since the rework that put CUDA inside.
- **Never run on a card:** Metal (macOS), DirectX 12 (used only where Vulkan has no card to offer), and any AMD, Intel or Apple card. The code path is the same one, in plain shader arithmetic; `vdvlt --check` is the first thing to run there, and a report of what it prints is welcome.

## Build

```
cargo build --release
cargo test
```

Rust is all it takes. The CUDA kernels are already compiled (`kernels/engine.fatbin`, tracked in the repository), so no CUDA toolkit is needed to build. Only a change to `kernels/engine.cu` needs one: `kernels/build.ps1` (Windows, with MSVC) or `kernels/build.sh` (Linux) rebuilds the fatbin, and `cargo test` fails while the two disagree. `.cargo/config.toml` links the C runtime in, so the executable starts on a Windows without the Visual C++ redistributable; a `RUSTFLAGS` environment variable replaces that setting.
