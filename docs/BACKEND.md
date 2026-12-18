# The model stage, and what an engine must do

`vdvlt` runs the model as a stage of its own, in a separate process. Two engines for the same model are inside the executable (`src/engine`), and both are started as `vdvlt engine ...`, the same executable run again:

- **`cuda`**: kernels handed to the NVIDIA driver's own CUDA library (`nvcuda.dll`, `libcuda.so.1`), which every machine with a working NVIDIA card has. Comes first. For cards of compute capability 8.0 and up (RTX 30 series and later). No CUDA toolkit and no cuBLAS is involved at run time.
- **`builtin`**: compute shaders through Vulkan, DirectX 12 or Metal. The backup, for every machine without such a card.

The two share everything above the kernels: one photo reader, one order of layers, one way of cutting a layer into dispatches (`src/engine/ops.rs`), one check. A kernel has one contract on both sides (eight 32-bit words of parameters, a list of buffers, a grid of work groups), so each shader in `ops.rs` has a twin of the same name in `kernels/engine.cu`.

A third engine is anything else that meets this page, named with `--engine <path>`: the dvlt.cu `dvlt` binary is one. It is never looked for; it is the path given, or it is not used.

## Which engine is used

| Situation | Engine |
|---|---|
| `--backend builtin`, or `backend = builtin` in `vdvlt.cfg` | `builtin`, whatever else is given |
| `--engine <path>` (or `VDVLT_ENGINE`, or `engine =` in `vdvlt.cfg`) | the program at that path |
| `--backend cuda` | `cuda`; where it has no card the run stops before it starts and says why |
| nothing said, and `vdvlt engine --probe --backend cuda` opens a card | `cuda` |
| nothing said, `nvidia-smi` answers, and `cuda` cannot use the card | `builtin`, and the plan says what is in the way |
| nothing said, no NVIDIA card (always so on macOS) | `builtin` |

`vulkan` is still read as a name for `builtin`, from when that engine was a program of its own.

CUDA is the priority and `builtin` is the backup (the maintainer's rule, 2026-12-18). The rule looks at the machine at the start of every run, so one file gives the right answer on each computer it is carried to. `cuda` has a card when the driver's library is found, a card of capability 8.0 or more answers, this build carries the kernels, and the driver takes them. A `cuda` engine chosen by the rule (not asked for) that then fails for a reason other than a full card is left, with one line said about it, and the run goes on with `builtin`. The plan printed before every run names the choice, the card and the reason.

## The command

```
<engine> -b -w <weights> -o <out dir> -c <conf> -s <size> -k <loop steps> <frames.txt>
```

- `-b` no banner. `-c` fraction of lowest-confidence points to drop, 0-1. `-k` transformer iterations, 2 or more.
- `-s` long edge in pixels: 504, 448, 392 or 336.
- `frames.txt`: one absolute path per line, jpg, jpeg or png. A JPEG's EXIF orientation is applied.
- The engines inside `vdvlt` are given `--backend cuda` or `--backend builtin` in front, absolute paths, and open any name.
- An engine named with `--engine` is started with its home folder as the working folder (the folder that holds `model/weights.dvlt`, found beside the executable or up to two levels above it), `-w` is given relative to that folder when the weights lie inside it, and `vdvlt` only ever hands it paths of printable ASCII, at most 240 characters. `<engine> -h` must start and return without crashing: `vdvlt` runs it before the run, to find a missing library early. On Windows `cublasLt64_12.dll` is looked for beside it, in its home folder and on `PATH`.

The engines inside also answer, for `vdvlt` and for people:

```
vdvlt engine --probe [--backend <name>] [--no-tensor-cores]
vdvlt engine --check [--backend <name>]    every kernel against the same arithmetic on the CPU
vdvlt engine --soak <seconds>              the heavy kernels repeated, each result against the first
```

`--probe` prints one line on stdout for each backend, the one that would be taken first on top: `cuda: CUDA: <card>, tensor cores` when it can be used, `cuda: not usable: <why>` when not. It exits 0 when at least one can. `--check` and `--soak` run on every backend that has a card here, or on the one named.

## What it leaves in `<out dir>`

- `scene.ply`: binary little endian, one `vertex` element with float `x y z` and uchar `red green blue`.
- `poses.json`: `{"frames": [{"extrinsics_c2w": [16 numbers, row-major], "intrinsics": [9 numbers, row-major], ...}, ...]}`, one entry per line of `frames.txt`, in the same order, at the working resolution.

Everything else (upright output, every export format, the COLMAP model) is written by `vdvlt` from those two files.

## How it ends

- Exit 0 when both files are complete, anything else on failure.
- When the card is full: a line on stderr containing `out of memory` (dvlt.cu's `arena overflow` and `arena: could not allocate` are also recognised). `vdvlt` then runs the same command one size down, to 336.
- Progress and timing go to stderr or stdout as the engine likes; `vdvlt` passes them through as ASCII.

## Sameness

An engine is correct when its output matches the dvlt.cu engine's on the same photos, judged by rendered views from several angles as well as by numbers, and never by comparing files: the dvlt.cu engine does not repeat itself exactly. Measured 2026-12-18 on an RTX 4060 Ti, six photos at 504 px, 16 loop steps, every point kept (`-c 0`, so that point n of one file is point n of the other), the worst of 17 rendered views (`parity`, in the dvlt-vk repository):

| | pixels changed % | coverage % | depth, 95th % | points, 99th % | cameras, degrees |
|---|---|---|---|---|---|
| dvlt.cu against dvlt.cu | 1.00 | 0.68 | 0.58 | 0.52 | 0.04 |
| the same pair, measured again later that day | 0.96 | 0.96 | 0.55 | 0.52 | 0.04 |
| dvlt.cu against `builtin` | 1.69 | 2.04 | 0.88 | 0.92 | 0.11 |
| the same, without tensor cores | 1.63 | 1.90 | 0.90 | 0.91 | 0.08 |
| dvlt.cu against `cuda` | 1.69 | 2.10 | 0.81 | 0.91 | 0.08 |
| the same, without tensor cores | 1.79 | 2.22 | 0.86 | 0.95 | 0.10 |
| `cuda` against `builtin` | 1.58 | 1.85 | 0.81 | 0.82 | 0.12 |
| `builtin` against itself | 0 | 0 | 0 | 0 | 0 |
| `cuda` against itself | 0 | 0 | 0 | 0 | 0.08 |
| 12 against 8 loop steps (2026-12-07) | 3.75 | 2.58 | 1.76 | 1.86 | 0.51 |

Read with these in mind:

- The rows that set dvlt.cu against an engine inside include the difference between the two photo readers (they decode JPEG with different libraries: a mean of 0.06 of one grey level, 2.2 at worst). The two engines inside share one reader.
- `cuda` against itself is two runs whose `scene.ply` and `poses.json` are the same files, byte for byte; the 0.08 degrees in that row is the smallest angle the tool's arithmetic can tell from none. Every figure in the last column is at or near that floor.
- The sheets of rendered views for the `cuda` rows were looked at as well as counted: in each of the 17 views the two clouds draw the same picture, and what differs is a thin speckle along surface edges and marker outlines.
- The point-by-point column means nothing when part of the cloud is dropped: at `-c 0.5` each engine keeps a slightly different half, point n of one file is no longer point n of the other, and the same pairs report a median of 30 % of the scene's radius while their rendered views differ no more than above.

Where the line between "the same" and "different" is drawn has not been decided; one scene is not much to go on.

## Not settled

- **Memory on unknown cards.** Only `nvidia-smi` is asked how much video memory there is. On any other card `vdvlt` assumes 8 GiB unless `--vram` is given. Asking the graphics layer to refuse a buffer past the system's memory budget was tried and taken out: on the NVIDIA driver it refused a 116 MiB upload on a card with 11 GiB free.
- **Limits for the engines inside.** `builtin` was measured at the dvlt.cu engine's limits (80 photos at 504 px, 110 at 448, 120 at 336) and peaked at 4.7 to 7.0 GiB where the plan allows 14. How much further it can go has not been tried. `cuda` has been run to 80 photos at 504 px (5.7 GiB; the 56 there are, with 24 given twice) and not at the limits of the smaller sizes.
- **`cuda` on other cards.** It has run on one card, an RTX 4060 Ti (capability 8.9), from machine code built for 8.0. A card of a family newer than the toolkit that built the kernels (RTX 50) gets them compiled by its driver from the PTX carried beside the machine code; that path has not been run. Nor has either engine on Linux or macOS: the code builds and passes its unit tests there, on machines with no card.
