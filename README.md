# doppel

doppel finds duplicate images and videos on Linux, including copies that
have been resized, re-encoded, cropped, filtered, watermarked or trimmed. It
runs every stage in parallel so the CPU, GPU, video decoders and disks all
stay busy, then shows you each group side by side so you can send the copies
you don't want to the Trash.

It needs a GPU with a Vulkan driver. There is no CUDA or ROCm dependency,
so AMD cards work out of the box.

![doppel scanning a small library, then reviewing groups of edited photos and re-encoded videos in its window](docs/demo.gif)

The demo runs on a small library built from the sample corpus described
below. The scan is shown at four times its real speed.

## What it finds

| Match | Meaning |
| --- | --- |
| exact | Byte-identical files. |
| near | The same picture or footage saved again: resized, recompressed, converted to another format, or stored rotated with an EXIF tag. |
| similar | Edited copies (crops, colour changes, blur, text or logos on top, added borders, mirrored, trimmed or sped-up clips, compilations) and burst shots of the same moment. |

A trimmed clip groups with the video it came from, and a compilation groups
with each of the clips inside it.

## Requirements

- Linux with a Vulkan GPU driver. Software renderers such as lavapipe are
  ignored because they would take hours.
- ffmpeg and ffprobe.
- A VAAPI driver if you want video decoded on the GPU. Without one, doppel
  decodes on the CPU.
- A Wayland or X11 desktop, libxkbcommon and fontconfig.
- libjpeg-turbo, SQLite and curl.
- Rust 1.95 or newer to build it.

Only one setup has been tested: an AMD RX 7800 XT with Mesa's RADV driver on
CachyOS. NVIDIA and Intel GPUs should work through Vulkan but have not been
tried.

## Install

Clone the repository first. On Arch, this installs a prebuilt package, with an
entry in the application menu:

```
cd packaging/aur-bin && makepkg -si
```

`packaging/aur` compiles it instead, which takes several minutes. On other
distributions, use Cargo:

```
cargo install --path .
```

The first run downloads the DINOv2 model weights (346 MB) into
`~/.cache/doppel/` and checks them against a pinned SHA-256. It also spends
about 20 seconds finding the fastest GPU kernels for your card, which later
runs reuse.

## Usage

```
doppel ~/Pictures ~/Videos
```

Run it without any folders and the window asks for them; you can also drop
them onto it.

doppel keeps what it learns about each file in `~/.cache/doppel/cache.sqlite`
and only analyses new or changed files on later runs. It skips hidden
directories (including the Trash), does not follow symlinks, and counts
hardlinks to the same file once. Results are saved every few seconds, so an
interrupted scan picks up where it stopped. Files that could not be decoded
are listed under "problems" and tried again next time.

| Option | Effect |
| --- | --- |
| `-t, --threshold` | How alike two images must be to match, from 0 to 1 (default 0.70). Lower values catch heavier edits but also more look-alike photos. |
| `--frame-threshold` | The same for video frames (default 0.60). |
| `-e, --exact` | Only find byte-identical files. No decoding, no GPU. |
| `--json` | Print the groups as JSON instead of opening the window. `keep` is false for the files the window would mark. A name that isn't valid UTF-8 also gets a `path_bytes` array. |
| `--no-vaapi` | Decode video on the CPU. |

`doppel --help` lists the rest.

### Reviewing

Groups are listed on the left. The best file of the selected group is shown
next to the one you pick from the table below. Click Keep or Trash on a file
to change it, and click a picture to open it in its default viewer. Every
action has a key too:

| Key | Action |
| --- | --- |
| `↑` `↓` | Move between files |
| `←` `→` or Tab | Move between groups |
| Space | Mark or unmark a file |
| `a` | Keep the best file, mark the rest |
| `u` | Keep every file in the group |
| `o` or Enter | Open the file in its default viewer |
| `t` | Move the marked files in this group to the Trash |
| Shift+`t` | Move every marked file to the Trash |
| Ctrl+`q` | Quit |

The suggested keeper is listed first. In exact and near groups
it is the best file (undamaged, then most pixels, lossless, largest, oldest)
and everything else starts marked. In similar groups it is the file the
others were matched against, usually the original, and only spare copies of
byte-identical files start marked; those share a letter in the table.
Images and videos with part of their data missing are labelled `damaged`.

Files go to the freedesktop Trash, so you can restore them. doppel will not
empty a group completely. It also checks the disk first, and leaves any
marked file that has changed since the scan, or whose kept copy has been
moved or changed.

## How it works

| Stage | Runs on |
| --- | --- |
| BLAKE3 hashing of files that share a size | disks, on its own thread pool |
| Image decoding, border trimming, perceptual hash | all CPU cores; JPEGs are downscaled while decoding |
| Video decoding, one frame every 2 seconds (less often past 20 minutes) | the GPU's video engines through VAAPI, plus CPU decoders |
| DINOv2 ViT-B/14 descriptors | GPU, through Vulkan with fp16 matrix units |
| Comparing every file with every other | GPU |

The window is drawn with [GPUI](https://gpui.rs), and the GPU code uses
[burn](https://burn.dev). On large libraries the model is
the slowest stage and the other stages keep it busy. Running the model on the
CPU as well was tried and added only 2%.

Each picture, and each sampled video frame, is described by GeM-pooled
DINOv2 patch features rather than the model's CLS token. The CLS token is
too concerned with what a photo shows, so two different photos of zebras can
score like an edited copy. doppel then whitens the descriptors against your
library's own statistics, blended with a prior computed from 45,000 COCO
photos. In a folder of a thousand screenshots of one desktop, that stops the
shared desktop from making every screenshot match.

A match only counts as near, and so starts out marked, after a stricter
check. Images need an agreeing perceptual hash, similar colours, and the
same detail in every small block of a copy up to 1024 pixels across. That
separates most invoices, forms and screenshots that share a layout, down to
a changed date, and a grey or faded version from the colour one. A change
can still go unseen when its text is too small to read at that size, or when
one copy is a thumbnail. Animations are compared at eight moments and must
run for the same time. TIFFs with several pages are never near, since only
the first is read. Videos need the same length, to within half a second, and
matching thumbnails of every sampled frame. If little moves in them, as with
a fixed camera or a screen recording, eight larger frames must match too,
but anything brief or small between those can be missed. Where the length
can't be checked, as in FLV and some AVI files, videos are only ever
similar. Blank pictures are never near copies of each other. Copies that
fail the check are still grouped, as similar.

Two videos match when most sampled frames of the shorter one have a close
frame in the other.

Each group forms around the file with the most matches, and every other file
in the group matches that file directly. This stops a chain of look-alikes
from merging into one huge group.

## Accuracy and speed

These figures come from a synthetic test corpus, not real photo libraries:
72,340 images (45,670 COCO photos plus edited copies of 6,000 of them) and
94 videos cut from Blender open movies, 13 GB in total. On a Ryzen 7 9700X
with an RX 7800 XT, the first run took 219 seconds and a repeat run took 2.3.

| | Precision | Recall | Near-copy recall |
| --- | --- | --- | --- |
| Images | 0.95 | 0.94 | 0.999 |
| Videos | 1.00 | 0.96 | 1.00 |

Precision counts how many files in each group really match the file the
group formed around. Most of the image misses are burst shots of the same
scene, which the corpus labels as different photos. Crops that keep only
36% of the picture are mostly missed (26% found).

To rebuild the corpus and score doppel against it:

```
tools/fetch_samples.sh ROOT
python -I tools/make_samples.py ROOT
doppel --json ROOT/corpus > out.json
python -I tools/score.py ROOT out.json
```

`tools/fit_prior.py` recomputes `assets/whiten-prior.bin` from a cache
filled by running doppel on the corpus. `tools/make_demo.py` builds the demo
library from the corpus, and `tools/record_demo.py` records the GIF above in
a headless session (it needs cage, wtype, wf-recorder and gifski).

## Licence

MIT. The DINOv2 weights (Meta, Apache-2.0) are downloaded at first run, not
bundled. `assets/whiten-prior.bin` holds only the mean and covariance of
DINOv2 descriptors computed from COCO 2017 images.
