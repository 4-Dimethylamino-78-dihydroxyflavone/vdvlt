# vdvlt

Photos in, point cloud and camera poses out. `vdvlt` is the [dvlt.cu](https://github.com/yassa9/dvlt.cu) engine wrapped as one command that behaves like its sibling tools (vfold, vsky, vppisp, vground).

```
vdvlt C:\Photos\scene                 ->  C:\Photos\scene_out_dvlt
vdvlt C:\Photos\scene 0.3 12          ->  same folder, conf 0.3, 12 loop steps
vdvlt C:\Photos\scene\vfold-60.txt    ->  C:\Photos\scene_vfold-60_out_dvlt
vdvlt C:\Photos\scene -f all --sky --ppisp
vdvlt C:\Photos\scene --plan          ->  show what would run, run nothing
vdvlt --post C:\Photos\scene_out_dvlt -f colmap,las   ->  more exports from a finished run
```

Or drop a folder, a `.txt` list, or a handful of photos on the executable. It prints the plan and waits for Enter.

## Get it

On Windows with an NVIDIA card, RTX 30 series or newer, nothing has to be built:

1. Download the [engine](https://github.com/4-Dimethylamino-78-dihydroxyflavone/dvlt.cu-windows/releases/latest) (329 MB) and unzip it.
2. Download [vdvlt](https://github.com/4-Dimethylamino-78-dihydroxyflavone/vdvlt/releases/latest) and put `vdvlt.exe` in the engine's folder, beside `dvlt.exe`.
3. Run `vdvlt --fetch` there once, to get the model weights (468 MB).

## What it does

1. Counts the frames and asks the card how much memory is free.
2. Picks a route: one pass at 504 / 448 / 392 / 336 px. When the set is too big for one pass, `vfold` picks the views that cover it best (64 by default, `--fold N`) and those are reconstructed.
3. Checks that everything it needs is present and starts, and names anything that does not, before running.
4. Runs each stage as its own process, printing every command and writing it to `run.txt` in the output folder with its exit code and time.
5. Finds which way is up and writes the exports itself: `ply`, `glb`, `las`, `xyz`, `pcd`, `npz`, `colmap`, `transforms`.

No Python is involved at any point.

## Settings

`vdvlt --init` writes a commented `vdvlt.cfg` beside the executable. Precedence: what you type, then environment variables (tool paths), then the `preset.*` keys when you pass `-d`, then the file, then built-in defaults.

## Where it looks for things

For the engine, weights, vsky, vppisp and vfold, in this order: a path you gave (flag, environment variable, or `vdvlt.cfg`), beside `vdvlt`, a sibling source checkout, then `PATH`. A path you gave that does not exist is an error; it is never quietly replaced.

| Thing | Flag | Environment |
|---|---|---|
| engine (`dvlt`, or `dvlt-vk`) | `--engine` | `VDVLT_ENGINE` |
| `model/weights.dvlt` | `--weights` | `VDVLT_WEIGHTS` |
| vsky, vppisp, vfold | | `VSKY`, `VPPISP`, `VFOLD` |

## The model weights

The engine needs `weights.dvlt`, made from NVIDIA's published checkpoint. `vdvlt` gets and makes it itself:

```
vdvlt --fetch                      download the checkpoint, check it, make weights.dvlt
vdvlt --convert model.safetensors  make weights.dvlt from a checkpoint already on disk
```

- On a first run without weights, `vdvlt` offers the download before it starts (Enter to accept). With `--yes` it never downloads unless `--fetch` is also given.
- The download is 468 MB from `huggingface.co/nvidia/dvlt` and needs `curl` (part of Windows 10 and later, macOS and most Linux systems). It resumes if cut off. The file's SHA-256 is checked against the value this version was written for; anything else is refused and removed.
- The weights and NVIDIA's `LICENSE.txt` go into `model/` beside `vdvlt`, or into `~/.cache/vdvlt/` when that folder cannot be written. The checkpoint is deleted after conversion; `weights.dvlt` is 253 MB.
- Weights are looked for in this order: `--weights`, `model/` beside the engine, `model/` beside `vdvlt`, the user cache.
- `VDVLT_FETCH_URL` replaces the download address (a mirror, or a `file://` folder).

The weights are NVIDIA's, under a licence for non-commercial research and evaluation only.

## Two engines, chosen by the machine

The same model can run through two engines. On a machine where an NVIDIA card answers, `vdvlt` uses the CUDA `dvlt` binary. On anything else, and always on macOS, it uses `dvlt-vk` (Vulkan, DirectX 12, Metal). `--backend cuda` or `--backend vulkan` (or `backend =` in `vdvlt.cfg`) overrides the choice, and the plan printed before each run names the engine and the reason. What an engine has to do to be driven is written down in [docs/BACKEND.md](docs/BACKEND.md).

## Conventions

- stdout: the output folder, one line, on success. Nothing else.
- stderr: everything else, prefixed `[vdvlt]`.
- exit code: 0 on success, 1 on any failure.
- No dependencies beyond the Rust standard library.

## What it copes with

- **Names.** Spaces, brackets, `&`, `%`, accents, kanji, emoji and very long paths are fine for the input and for the output. The engine itself can only open short ASCII paths, so frames with other names are hard-linked (copied when the disk cannot link) under numbered names in a working folder, and an output folder with such a name is written in a plain stand-in and moved into place.
- **The command line.** `--flag value`, `--flag=value` and `-f=value` all work. A flag where a value belongs (`-o -y`) is refused as a forgotten value. Everything after `--` is a path. A bare number is conf or loop_steps, a bare format name is a format; neither is ever taken for the output folder. A second folder that holds photos is refused as a second input instead of being written into. The stray quote `cmd.exe` leaves on `"C:\dir\"` is dropped.
- **Wrong things dropped on it.** A video, a HEIC or TIFF, a folder whose photos are one level down, a single photo: each is named for what it is, with what to do instead.
- **Memory.** The plan is made from the memory that is free now, not from the size of the card. If the engine still reports a full card, the stage is run again one size down (504, 448, 392, 336) before giving up. Point clouds are streamed to disk; large buffers are asked for with a check, so too little RAM is a message and not a crash.
- **Disk.** Every output file is written under a temporary name and renamed when complete, so a full disk or a killed run never leaves a half-written file under a real name. A failed run keeps its working folder and says where it is.
- **Consoles.** Everything `vdvlt` prints is plain ASCII, and what the engine and the bricks print is turned into ASCII as it passes through (box-drawing characters become `-`, `|` and `+`), so the output reads the same in any font and code page.
- **Rotated photos.** A frame stored sideways with an EXIF rotation tag is not re-encoded for the camera exports: the camera is rolled to match the stored pixels and the tag on the copy is reset.

## Limits worth knowing

- On Windows the NVIDIA driver, when the card fills up, usually spills into ordinary RAM and becomes very slow rather than failing. The step down a size only happens when the engine actually reports a full card; planning from free memory is the real protection. If a run is crawling, something else took the card after the plan was made.
- The frames-per-size limits were measured on the CUDA engine. For `dvlt-vk` they are a guess, and on a card `nvidia-smi` does not know, memory is assumed to be 8 GiB unless `--vram` says otherwise.
- Past the one-pass limit only the chosen views are reconstructed. There is no stitching of several passes: the engine's Python script for that was not ported because it did not align its pieces reliably.
- `npz` is written stored, not deflated. The ground-plane fallback of the upright step uses its own fixed random seed, so on a scene that needs the fallback the rotation can differ slightly from the old Python script's.
- `--post` cannot rebuild `colmap` or `transforms` for a `--ppisp` run unless the corrected frames were kept (`--keep-prep`).
- Mirrored EXIF orientations (2, 4, 5, 7) are refused for the camera exports.

## Status

Early. `vdvlt` drives the CUDA engine (NVIDIA card, Ampere or newer) and that path is the tested one. The Vulkan path is wired and tested against a stand-in engine only: `dvlt-vk` itself does not yet take photos and the arguments in [docs/BACKEND.md](docs/BACKEND.md), so on a machine without an NVIDIA card `vdvlt` plans and then fails at the reconstruction step. Planned: fetching the engine itself the way the weights are fetched. It builds on Windows, Linux and macOS.


## Build

```
cargo build --release
cargo test
```
