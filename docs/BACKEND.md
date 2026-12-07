# What vdvlt asks of an engine

`vdvlt` runs the model through an engine it starts as a separate program. Two are planned for the same model: the CUDA `dvlt` binary (NVIDIA cards) and `dvlt-vk` (Vulkan, DirectX 12, Metal). `vdvlt` picks one by the machine it runs on, and anything that meets this page can be driven with no change to `vdvlt`.

## Which engine is used

| Situation | Engine |
|---|---|
| `--backend cuda` or `--backend vulkan`, or `backend =` in `vdvlt.cfg` | the one asked for |
| `--engine <path>` whose file name starts with `dvlt-vk` | Vulkan |
| `--engine <path>` with any other name | CUDA (Vulkan on macOS) |
| an NVIDIA card answers `nvidia-smi` | CUDA |
| anything else, and always on macOS | Vulkan |

The rule looks at the card, not at which files are present: an NVIDIA machine does not switch to the slower engine because a `dvlt-vk` happens to sit nearby. The plan printed before every run names the choice and the reason.

## The command

```
<engine> -b -w <weights> -o <out dir> -c <conf> -s <size> -k <loop steps> <frames.txt>
```

- Started with its home folder as the working folder: the folder that holds `model/weights.dvlt`, found beside the executable or up to two levels above it.
- `-b` no banner. `-w` weights file, given relative to the home folder when it lies inside it.
- `-c` fraction of lowest-confidence points to drop, 0-1. `-k` transformer iterations.
- `-s` long edge in pixels: 504, 448, 392 or 336.
- `frames.txt`: one absolute path per line, jpg, jpeg or png. `vdvlt` only ever hands over paths of printable ASCII, at most 240 characters. A JPEG's EXIF orientation is applied, as dvlt.cu does.
- `<engine> -h` must start and return without crashing. `vdvlt` runs it before every run to find a missing library early.

## What it leaves in `<out dir>`

- `scene.ply`: binary little endian, one `vertex` element with float `x y z` and uchar `red green blue`.
- `poses.json`: `{"frames": [{"extrinsics_c2w": [16 numbers, row-major], "intrinsics": [9 numbers, row-major], ...}, ...]}`, one entry per line of `frames.txt`, in the same order, at the working resolution.

Everything else (upright output, every export format, the COLMAP model) is written by `vdvlt` from those two files.

## How it ends

- Exit 0 when both files are complete, anything else on failure.
- When the card is full: a line on stderr containing `out of memory` (the CUDA engine's `arena overflow` and `arena: could not allocate` are also recognised). `vdvlt` then runs the same command one size down, to 336.
- Progress and timing go to stderr or stdout as the engine likes; `vdvlt` passes them through as ASCII.

## Not settled

- **Memory.** The frames-per-size limits `vdvlt` plans with were measured on the CUDA engine. For another engine they are a guess until it is measured. On a card `nvidia-smi` does not know, `vdvlt` has no way to ask how much memory there is and assumes 8 GiB unless `--vram` is given. An engine that could answer `<engine> --vram` with `total,free` in MiB would close both gaps.
- **Sameness.** An engine is correct when its output matches the CUDA engine's on the same frames, judged by rendered views from several angles as well as by numbers.
