//! Image decoding and model preprocessing. JPEGs decode through
//! libjpeg-turbo with DCT-domain downscaling, so a 24 MP photo costs roughly
//! what a 0.4 MP one does; formats the image crate lacks go through ffmpeg.

use std::cell::RefCell;
use std::io::{BufRead, Cursor};
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};
use half::f16;
use image::codecs::{gif::GifDecoder, png::PngDecoder, webp::WebPDecoder};
use image::metadata::Orientation;
use image::{
	AnimationDecoder, DynamicImage, Frames, GrayImage, ImageDecoder,
	ImageError, ImageFormat, Limits, RgbImage,
};

use crate::model::{GRID, PATCH, PATCH_LEN, SIDE, TOKENS};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Short side the crop is taken from, as in DINOv2's preprocessing.
const SHORT: u32 = 256;
/// Luma standard deviation below which a frame is treated as blank.
const FLAT: f32 = 6.0;
/// Moments an animation is sampled at, spread evenly over its length.
pub const MOMENTS: usize = 8;
/// Memory one frame of an animation may take, as the image crate allows a
/// still.
const MAX_BYTES: u64 = 512 << 20;
/// What transparent pixels are laid over: black and white both show on it.
const BACKDROP: u32 = 128;
/// Side of the greyscale copies `difference` compares.
const DETAIL: u32 = 1024;
/// Side of the blocks it averages over.
const BLOCK: usize = 8;
/// How far, in pixels, `difference` lines blocks up.
const SHIFT: isize = 2;
/// Luma variance below which detail in a block counts for little, so noise in
/// a plain area isn't taken for a change.
const FAINT: f32 = 200.0;
/// Largest difference in luma or chroma between tiny copies, which tell a
/// photo from its brightened or black and white version.
const TINT: f32 = 16.0;

/// One model input: TOKENS x PATCH_LEN normalised patch rows.
pub struct Sample {
	pub patches: Vec<f16>,
	pub flat: bool,
}

pub struct Decoded {
	/// One for a still; for an animation, its moments that aren't flat.
	pub samples: Vec<Sample>,
	pub phash: u64,
	pub width: u32,
	pub height: u32,
	/// Also the pages of a TIFF, of which only the first is read, or 0 if
	/// they can't be counted or that one is a thumbnail.
	pub frames: u32,
	/// Seconds an animation runs for, 0 for a still.
	pub duration: f64,
	pub damaged: bool,
	pub lossless: bool,
}

/// A picture file's frames, at no less than a requested size.
struct Loaded {
	/// The picture, or an animation's MOMENTS.
	frames: Vec<RgbImage>,
	count: u32,
	duration: f64,
	/// Some of the picture could not be read.
	damaged: bool,
}

impl Loaded {
	fn still(img: RgbImage, damaged: bool) -> Self {
		Self {
			frames: vec![img],
			count: 1,
			duration: 0.0,
			damaged,
		}
	}
}

thread_local! {
	static RESIZER: RefCell<Resizer> = RefCell::new(Resizer::new());
	static JPEG: RefCell<Option<turbojpeg::Decompressor>> =
		const { RefCell::new(None) };
}

fn resize(src: &RgbImage, w: u32, h: u32, opts: &ResizeOptions) -> RgbImage {
	let mut dst = RgbImage::new(w, h);
	RESIZER.with_borrow_mut(|r| r.resize(src, &mut dst, opts).unwrap());
	dst
}

/// Decodes an image file and prepares it for the model and pHash.
pub fn image(path: &Path) -> Result<Decoded> {
	let bytes = std::fs::read(path)?;
	let (img, turn) = load(path, &bytes, SHORT)?;
	let (mut width, mut height) =
		full_size(&bytes).unwrap_or(img.frames[0].dimensions());
	if turn.is_some_and(transposes) {
		(width, height) = (height, width);
	}
	let regions: Vec<Region> = img.frames.iter().map(content).collect();
	let mut samples: Vec<Sample> = img
		.frames
		.iter()
		.zip(&regions)
		.map(|(f, r)| sample_in(f, r))
		.collect();
	// An animation often opens on a blank frame, which says nothing.
	let main = samples.iter().position(|s| !s.flat).unwrap_or(0);
	let phash = phash(&img.frames[main], &regions[main]);
	if samples.iter().any(|s| !s.flat) {
		samples.retain(|s| !s.flat);
	} else {
		samples.truncate(1);
	}
	Ok(Decoded {
		samples,
		phash,
		width,
		height,
		frames: img.count,
		duration: img.duration,
		damaged: img.damaged,
		lossless: lossless(&bytes),
	})
}

/// Decodes for display, bounded to roughly `short` pixels on the short side.
/// Animations show the middle of their run.
pub fn preview(path: &Path, short: u32) -> Result<DynamicImage> {
	let bytes = std::fs::read(path)?;
	let (mut img, _) = load(path, &bytes, short)?;
	let mid = img.frames.len() / 2;
	Ok(DynamicImage::ImageRgb8(img.frames.swap_remove(mid)))
}

/// What `difference` compares of one picture.
pub struct Detail {
	/// Reduced to at most DETAIL on each side.
	luma: GrayImage,
	/// Luma, blue and red chroma of a THUMB x THUMB copy.
	tint: Vec<[f32; 3]>,
	/// See `spread`.
	spread: f32,
}

/// The `Detail` of a picture, or of each of an animation's moments.
pub fn details(path: &Path) -> Result<Vec<Detail>> {
	let bytes = std::fs::read(path)?;
	let (img, _) = load(path, &bytes, DETAIL)?;
	Ok(img.frames.into_iter().map(detail).collect())
}

pub fn detail(img: RgbImage) -> Detail {
	let split = |p: &[u8; 3]| {
		let y = luma(p);
		[y, 0.564 * (p[2] as f32 - y), 0.713 * (p[0] as f32 - y)]
	};
	let small = tiny(&img);
	let tint = small.as_raw().as_chunks::<3>().0;
	let tint = tint.iter().map(split).collect();
	let (w, h) = img.dimensions();
	let opts = ResizeOptions::new()
		.resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
	let img = resize(&img, w.min(DETAIL), h.min(DETAIL), &opts);
	Detail {
		tint,
		spread: spread(&img),
		luma: DynamicImage::ImageRgb8(img).into_luma8(),
	}
}

fn scale(img: &GrayImage, w: u32, h: u32) -> GrayImage {
	if img.dimensions() == (w, h) {
		return img.clone();
	}
	let opts = ResizeOptions::new()
		.resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
	let mut out = GrayImage::new(w, h);
	RESIZER.with_borrow_mut(|r| r.resize(img, &mut out, &opts).unwrap());
	out
}

/// How much two `details` differ where they differ most, from 0 to about 2.
/// Copies differ a little everywhere; two documents on one letterhead, or
/// one form with another date, differ a lot in a few places. Infinite when
/// the colours are not the same.
pub fn difference(a: &[Detail], b: &[Detail]) -> f32 {
	if a.len() != b.len() {
		return f32::INFINITY;
	}
	a.iter().zip(b)
		.map(|(a, b)| differ(a, b))
		.fold(0.0, f32::max)
}

/// For every value of a `C`-channel picture `w` pixels wide, its sum with the
/// eight around it. Pixels at an edge stand in for those beyond it.
fn box_sums<const C: usize>(px: &[u8], w: usize) -> Vec<u16> {
	let rows: Vec<&[u8]> = px.chunks_exact(w * C).collect();
	let mut out = Vec::with_capacity(px.len());
	// Sums down each column, with one more pixel at both ends.
	let mut wide = vec![0u16; (w + 2) * C];
	for (y, row) in rows.iter().enumerate() {
		let up = rows[y.saturating_sub(1)];
		let down = rows[(y + 1).min(rows.len() - 1)];
		let around = row.iter().zip(up).zip(down);
		for (sum, ((&a, &b), &c)) in wide[C..].iter_mut().zip(around) {
			*sum = a as u16 + b as u16 + c as u16;
		}
		wide.copy_within(C..2 * C, 0);
		wide.copy_within(w * C..(w + 1) * C, (w + 1) * C);
		let across = wide.iter().zip(&wide[C..]).zip(&wide[2 * C..]);
		out.extend(across.map(|((a, b), c)| a + b + c));
	}
	out
}

/// The widest gap between channels anywhere, 0 when all is grey. Softened, so
/// that one noisy pixel counts for little.
fn spread(img: &RgbImage) -> f32 {
	let sums = box_sums::<3>(img.as_raw(), img.width() as usize);
	let gap = |[r, g, b]: &[u16; 3]| r.max(g).max(b) - r.min(g).min(b);
	let widest = sums.as_chunks::<3>().0.iter().map(gap).max();
	widest.unwrap_or(0) as f32 / 9.0
}

/// Whether one picture has colour the other has lost. Compression weakens
/// colours, but hardly ever by more than half.
fn faded(a: &Detail, b: &Detail) -> bool {
	const PLAIN: f32 = 12.0;
	let (low, high) = (a.spread.min(b.spread), a.spread.max(b.spread));
	high >= PLAIN && low * 2.2 <= high
}

fn differ(a: &Detail, b: &Detail) -> f32 {
	if faded(a, b) {
		return f32::INFINITY;
	}
	let tinted = |(a, b): (&[f32; 3], &[f32; 3])| {
		(0..3).any(|c| (a[c] - b[c]).abs() > TINT)
	};
	if a.tint.iter().zip(&b.tint).any(tinted) {
		return f32::INFINITY;
	}
	// Detail only one of them has the pixels for proves nothing, so both
	// lose it first.
	let w = a.luma.width().min(b.luma.width());
	let h = a.luma.height().min(b.luma.height());
	let level = |img| soften(&scale(&scale(img, w, h), DETAIL, DETAIL));
	worst_block(&level(&a.luma), &level(&b.luma))
}

/// 3 x 3 box blur, so resampling and compression noise count for less.
fn soften(img: &GrayImage) -> Vec<f32> {
	box_sums::<1>(img.as_raw(), img.width() as usize)
		.into_iter()
		.map(|sum| sum as f32 / 9.0)
		.collect()
}

/// The largest `block` anywhere, each lined up to within SHIFT pixels first:
/// ffmpeg drops the last row or column of odd-sized HEICs.
fn worst_block(a: &[f32], b: &[f32]) -> f32 {
	const N: usize = DETAIL as usize;
	let mut worst = 0f32;
	for y in (0..N).step_by(BLOCK) {
		for x in (0..N).step_by(BLOCK) {
			let best = block(a, b, (x, y), (0, 0));
			if best > worst {
				worst = worst.max(lined_up(a, b, (x, y), best));
			}
		}
	}
	worst
}

fn lined_up(a: &[f32], b: &[f32], at: (usize, usize), unmoved: f32) -> f32 {
	let mut best = unmoved;
	for dy in -SHIFT..=SHIFT {
		for dx in -SHIFT..=SHIFT {
			best = best.min(block(a, b, at, (dx, dy)));
		}
	}
	best
}

/// How unlike the block of `a` at `at` is to that of `b` moved by `shift`:
/// the variance of their difference as a share of the detail in them. Where
/// there is detail, compression and resizing keep its shape, but other text
/// does not.
fn block(
	a: &[f32],
	b: &[f32],
	at: (usize, usize),
	shift: (isize, isize),
) -> f32 {
	const N: usize = DETAIL as usize;
	const AREA: f32 = (BLOCK * BLOCK) as f32;
	let moved = |v: usize, d: isize| v.saturating_add_signed(d).min(N - 1);
	let (mut sa, mut sb, mut saa, mut sbb) = (0.0, 0.0, 0.0, 0.0);
	let (mut sd, mut sdd) = (0.0, 0.0);
	for y in at.1..at.1 + BLOCK {
		let row = moved(y, shift.1) * N;
		for x in at.0..at.0 + BLOCK {
			let p = a[y * N + x];
			let q = b[row + moved(x, shift.0)];
			sa += p;
			sb += q;
			saa += p * p;
			sbb += q * q;
			sd += p - q;
			sdd += (p - q) * (p - q);
		}
	}
	let var = |sum: f32, squares: f32| {
		(squares / AREA - (sum / AREA) * (sum / AREA)).max(0.0)
	};
	var(sd, sdd) / (var(sa, saa) + var(sb, sbb) + FAINT)
}

fn transposes(o: Orientation) -> bool {
	matches!(
		o,
		Orientation::Rotate90
			| Orientation::Rotate270
			| Orientation::Rotate90FlipH
			| Orientation::Rotate270FlipH
	)
}

/// Returns the picture upright, possibly DCT-downscaled to no less than
/// `short` on its short side, and the EXIF turn applied to it. ffmpeg
/// applies HEIF's own rotation, which supersedes any EXIF tag.
fn load(
	path: &Path,
	bytes: &[u8],
	short: u32,
) -> Result<(Loaded, Option<Orientation>)> {
	let (mut img, oriented) = decode(path, bytes, short)?;
	if image::guess_format(bytes).ok() == Some(ImageFormat::Tiff) {
		img.count = tiff(bytes).map_or(0, |t| t.1);
	}
	let turn = orientation(bytes).filter(|_| !oriented);
	if let Some(o) = turn {
		for f in &mut img.frames {
			let rgb = std::mem::take(f);
			let mut rgb = DynamicImage::ImageRgb8(rgb);
			rgb.apply_orientation(o);
			*f = rgb.into_rgb8();
		}
	}
	Ok((img, turn))
}

/// The stored picture, and whether it is already upright.
fn decode(path: &Path, bytes: &[u8], short: u32) -> Result<(Loaded, bool)> {
	let mut damaged = false;
	if bytes.starts_with(&[0xff, 0xd8]) {
		// Nothing is missing if only the end marker is.
		let img = jpeg(bytes, short).or_else(|e| {
			jpeg(&[bytes, &[0xff, 0xd9]].concat(), short)
				.map_err(|_| e)
		});
		match img {
			Ok(img) => {
				return Ok((Loaded::still(img, false), false));
			}
			Err(e) => damaged = incomplete(&e),
		}
	}
	let closed;
	let mut bytes = bytes;
	if bytes.starts_with(b"GIF8") && !bytes.ends_with(b";") {
		// Likewise a GIF's trailer.
		closed = [bytes, b";"].concat();
		bytes = &closed;
	}
	if animated(bytes).is_some() {
		check_size(bytes)?;
	}
	if let Some(img) = animation(bytes, short) {
		return Ok((img, false));
	}
	match image::load_from_memory(bytes) {
		Ok(img) => Ok((Loaded::still(opaque(img), damaged), false)),
		Err(e) => {
			// Not merely a format the crate lacks: ffmpeg fills in
			// whatever is missing without complaint.
			damaged |= matches!(
				e,
				ImageError::Decoding(_)
					| ImageError::IoError(_)
			);
			let img = ffmpeg_still(path)?;
			Ok((Loaded::still(img, damaged), true))
		}
	}
}

/// Whether libjpeg-turbo's complaint means part of the picture is gone. It
/// also objects to stray bytes that some cameras write and nobody misses.
fn incomplete(e: &anyhow::Error) -> bool {
	let msg = e.to_string();
	(msg.contains("Premature end") || msg.contains("Corrupt JPEG"))
		&& !msg.contains("extraneous bytes")
}

fn opaque(img: DynamicImage) -> RgbImage {
	if !img.color().has_alpha() {
		return img.into_rgb8();
	}
	let rgba = img.into_rgba8();
	let mut out = RgbImage::new(rgba.width(), rgba.height());
	for (to, from) in out.pixels_mut().zip(rgba.pixels()) {
		let a = from[3] as u32;
		for c in 0..3 {
			let v = from[c] as u32 * a + BACKDROP * (255 - a);
			to[c] = ((v + 127) / 255) as u8;
		}
	}
	out
}

fn limits() -> Limits {
	let mut limits = Limits::default();
	// Compositing holds two frames besides the canvas.
	limits.max_alloc = Some(MAX_BYTES * 3);
	limits
}

/// The frames of a GIF, or of an animated WebP or PNG.
fn animated(bytes: &[u8]) -> Option<Frames<'_>> {
	let r = Cursor::new(bytes);
	match image::guess_format(bytes).ok()? {
		ImageFormat::Gif => {
			// A frame may claim to be larger than the canvas.
			let mut d = GifDecoder::new(r).ok()?;
			d.set_limits(limits()).ok()?;
			Some(d.into_frames())
		}
		ImageFormat::WebP => {
			let d = WebPDecoder::new(r).ok()?;
			d.has_animation().then(|| d.into_frames())
		}
		ImageFormat::Png => {
			let d = PngDecoder::with_limits(r, limits()).ok()?;
			if !d.is_apng().ok()? {
				return None;
			}
			Some(d.apng().ok()?.into_frames())
		}
		_ => None,
	}
}

/// Refuses canvases over MAX_BYTES, which the image crate only does for
/// stills.
fn check_size(bytes: &[u8]) -> Result<()> {
	let (w, h) = full_size(bytes).context("no dimensions")?;
	if w as u64 * h as u64 * 4 > MAX_BYTES {
		bail!("animation too large at {w}x{h}");
	}
	Ok(())
}

/// Reduces the short side to `short`, and long strips further, so that an
/// animation's MOMENTS fit in MAX_BYTES together.
fn shrink(img: RgbImage, short: u32) -> RgbImage {
	let (w, h) = img.dimensions();
	let area = w as f64 * h as f64;
	let room = (MAX_BYTES / MOMENTS as u64 / 3) as f64;
	let by = (short as f64 / w.min(h) as f64).min((room / area).sqrt());
	if by >= 1.0 {
		return img;
	}
	let to = |v: u32| ((v as f64 * by) as u32).max(1);
	let opts = ResizeOptions::new()
		.resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
	resize(&img, to(w), to(h), &opts)
}

/// Samples an animation at MOMENTS. `None` for stills, and for anything
/// whose first frame won't decode.
fn animation(bytes: &[u8], short: u32) -> Option<Loaded> {
	let mut damaged = false;
	let mut clock = 0.0;
	let mut ends = Vec::new();
	for f in animated(bytes)? {
		let Ok(f) = f else {
			damaged = true;
			break;
		};
		let (num, den) = f.delay().numer_denom_ms();
		let ms = num as f64 / den.max(1) as f64;
		// Players show frames with no delay for 100 ms.
		clock += if ms > 0.0 { ms / 1000.0 } else { 0.1 };
		ends.push(clock);
	}
	if ends.len() < 2 {
		let first = animated(bytes)?.next()?.ok()?;
		let img = opaque(first.into_buffer().into());
		return Some(Loaded::still(img, damaged));
	}
	let picks: Vec<usize> = (0..MOMENTS)
		.map(|k| {
			let at = (k as f64 + 0.5) / MOMENTS as f64 * clock;
			ends.partition_point(|&e| e <= at).min(ends.len() - 1)
		})
		.collect();
	let mut frames = Vec::with_capacity(MOMENTS);
	for (i, f) in animated(bytes)?.take(ends.len()).enumerate() {
		let shown = picks.iter().filter(|&&p| p == i).count();
		if shown > 0 {
			let img = opaque(f.ok()?.into_buffer().into());
			let img = shrink(img, short);
			frames.extend(std::iter::repeat_n(img, shown));
		}
	}
	Some(Loaded {
		frames,
		count: ends.len() as u32,
		duration: clock,
		damaged,
	})
}

/// The largest libjpeg-turbo DCT scaling that keeps the short side at or
/// above `short`.
fn jpeg(bytes: &[u8], short: u32) -> Result<RgbImage> {
	JPEG.with_borrow_mut(|slot| {
		if slot.is_none() {
			*slot = Some(turbojpeg::Decompressor::new()?);
		}
		let dec = slot.as_mut().unwrap();
		let header = dec.read_header(bytes)?;
		let min = header.width.min(header.height);
		let denom = [8, 4, 2]
			.into_iter()
			.find(|d| min.div_ceil(*d) >= short as usize)
			.unwrap_or(1);
		let factor = turbojpeg::ScalingFactor::new(1, denom);
		dec.set_scaling_factor(factor)?;
		let h = header.scaled(factor);
		let mut out = turbojpeg::Image {
			pixels: vec![0u8; 3 * h.width * h.height],
			width: h.width,
			pitch: 3 * h.width,
			height: h.height,
			format: turbojpeg::PixelFormat::RGB,
		};
		dec.decompress(bytes, out.as_deref_mut())?;
		RgbImage::from_raw(h.width as u32, h.height as u32, out.pixels)
			.context("bad JPEG buffer")
	})
}

/// Pixel dimensions of the stored image, before any decode-time scaling.
fn full_size(bytes: &[u8]) -> Option<(u32, u32)> {
	if bytes.starts_with(&[0xff, 0xd8]) {
		let h = turbojpeg::read_header(bytes).ok()?;
		return Some((h.width as u32, h.height as u32));
	}
	image::ImageReader::new(Cursor::new(bytes))
		.with_guessed_format()
		.ok()?
		.into_dimensions()
		.ok()
}

/// Whether a file's format keeps every pixel it is given. Palettes and
/// shallow depths don't count: they are often reductions of a fuller copy.
fn lossless(bytes: &[u8]) -> bool {
	let short = |at: usize| {
		let b = bytes.get(at..at + 2)?;
		Some(u16::from_le_bytes([b[0], b[1]]))
	};
	match image::guess_format(bytes) {
		// Bit depth and colour type, 3 being a palette.
		Ok(ImageFormat::Png) => {
			bytes.get(24).is_some_and(|&depth| depth >= 8)
				&& bytes.get(25).is_some_and(|&c| c != 3)
		}
		// Bits per pixel.
		Ok(ImageFormat::Bmp) => short(28).is_some_and(|n| n >= 24),
		Ok(ImageFormat::WebP) => webp_lossless(bytes),
		Ok(ImageFormat::Tiff) => tiff(bytes).is_some_and(|t| t.0),
		_ => false,
	}
}

/// Whether a still WebP's picture is in a VP8L chunk.
fn webp_lossless(bytes: &[u8]) -> bool {
	let mut at = 12;
	while let Some(head) = bytes.get(at..at + 8) {
		match &head[..4] {
			b"VP8L" => return true,
			b"VP8 " | b"ANMF" => return false,
			_ => {}
		}
		let len = u32::from_le_bytes(head[4..].try_into().unwrap());
		// Chunks are padded to an even length.
		at += 8 + (len as usize).next_multiple_of(2);
	}
	false
}

/// Whether a TIFF's first page is stored without loss, and its page count, or
/// 0 if that first page is only a thumbnail of another.
/// `None` for anything malformed, and for BigTIFF.
fn tiff(bytes: &[u8]) -> Option<(bool, u32)> {
	const PALETTE: u32 = 3;
	const SHORT_TYPE: u32 = 3;
	const MAX_PAGES: u32 = 10_000;
	let little = bytes.starts_with(b"II");
	let int = |at: usize, len: usize| {
		let b = bytes.get(at..at.checked_add(len)?)?;
		let add = |n: u32, b: &u8| n << 8 | *b as u32;
		Some(if little {
			b.iter().rev().fold(0, add)
		} else {
			b.iter().fold(0, add)
		})
	};
	if int(2, 2)? != 42 {
		return None;
	}
	// The first value of a page's tag; short ones that fit sit in place.
	let get = |page: usize, tag: u32| {
		let at = (0..int(page, 2)? as usize)
			.map(|k| page + 2 + 12 * k)
			.find(|&at| int(at, 2) == Some(tag))?;
		if int(at + 2, 2)? != SHORT_TYPE {
			return int(at + 8, 4);
		}
		if int(at + 4, 4)? > 2 {
			return int(int(at + 8, 4)? as usize, 2);
		}
		int(at + 8, 2)
	};
	let first = int(4, 4)? as usize;
	// None, LZW, Deflate (both codes), PackBits and Zstandard.
	let kept = [1, 5, 8, 32946, 32773, 50000];
	let lossless = kept.contains(&get(first, 259).unwrap_or(1))
		&& get(first, 258).unwrap_or(1) >= 8
		&& get(first, 262) != Some(PALETTE);
	let thumbnail = |page| get(page, 254).unwrap_or(0) & 1 == 1;
	if thumbnail(first) {
		return Some((lossless, 0));
	}
	let (mut pages, mut page) = (0, first);
	for _ in 0..MAX_PAGES {
		pages += !thumbnail(page) as u32;
		page = int(page + 2 + 12 * int(page, 2)? as usize, 4)? as usize;
		if page == 0 {
			break;
		}
	}
	Some((lossless, pages))
}

fn orientation(bytes: &[u8]) -> Option<Orientation> {
	let exif = exif::Reader::new()
		.read_from_container(&mut Cursor::new(bytes))
		.ok()?;
	let field =
		exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)?;
	let v = field.value.get_uint(0)?;
	Orientation::from_exif(v as u8)
}

/// HEIC, AVIF, JXL and anything else the image crate cannot handle.
fn ffmpeg_still(path: &Path) -> Result<RgbImage> {
	let out = Command::new("ffmpeg")
		.args(["-nostdin", "-v", "error", "-i"])
		.arg(path)
		.args([
			"-frames:v",
			"1",
			"-f",
			"image2pipe",
			"-pix_fmt",
			"rgba",
			"-compression_level",
			"1",
			"-c:v",
			"png",
			"-",
		])
		.stdin(Stdio::null())
		.stderr(Stdio::null())
		.output()
		.context("running ffmpeg")?;
	if !out.status.success() {
		bail!("ffmpeg could not decode");
	}
	let img = image::load_from_memory_with_format(
		&out.stdout,
		ImageFormat::Png,
	)
	.map_err(|e| anyhow!("ffmpeg gave no frame: {e}"))?;
	Ok(opaque(img))
}

/// Reads one binary PPM (P6) frame; `None` at a clean end of stream.
pub fn read_ppm(r: &mut impl BufRead) -> Result<Option<RgbImage>> {
	let mut fields = [0u32; 3];
	let mut magic = [0u8; 2];
	match r.read_exact(&mut magic) {
		Ok(()) => {}
		Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
			return Ok(None);
		}
		Err(e) => return Err(e.into()),
	}
	if &magic != b"P6" {
		bail!("not a PPM stream");
	}
	for f in &mut fields {
		*f = ppm_number(r)?;
	}
	let [w, h, max] = fields;
	if max != 255 {
		bail!("unsupported PPM depth {max}");
	}
	let mut buf = vec![0u8; 3 * w as usize * h as usize];
	r.read_exact(&mut buf)?;
	Ok(RgbImage::from_raw(w, h, buf))
}

fn ppm_number(r: &mut impl BufRead) -> Result<u32> {
	let mut n = None::<u32>;
	let mut b = [0u8];
	loop {
		r.read_exact(&mut b)?;
		match b[0] {
			c @ b'0'..=b'9' => {
				let d = (c - b'0') as u32;
				n = Some(n.unwrap_or(0) * 10 + d);
			}
			_ if n.is_some() => return Ok(n.unwrap()),
			_ => {}
		}
	}
}

/// The picture inside any letterbox, pillarbox or mat border.
struct Region {
	x: u32,
	y: u32,
	w: u32,
	h: u32,
}

/// Whether a line of pixels is a uniform near-black or near-white bar.
fn bar<'a>(pixels: impl Iterator<Item = &'a image::Rgb<u8>>) -> bool {
	let (mut lo, mut hi, mut sum, mut n) = (255u8, 0u8, 0u32, 0u32);
	for p in pixels {
		let y = luma(&p.0) as u8;
		(lo, hi) = (lo.min(y), hi.max(y));
		sum += y as u32;
		n += 1;
	}
	let mean = sum / n.max(1);
	hi - lo <= 12 && (mean <= 20 || mean >= 235)
}

/// Trims bars of at least 2% from each side, up to 40% per side, so a
/// letterboxed or bordered copy crops the same picture as its original.
fn content(img: &RgbImage) -> Region {
	let (w, h) = img.dimensions();
	let row = |y: u32| bar((0..w).step_by(2).map(|x| img.get_pixel(x, y)));
	let (mut top, mut bottom) = (0, h);
	while top < h * 2 / 5 && row(top) {
		top += 1;
	}
	while bottom > h * 3 / 5 && row(bottom - 1) {
		bottom -= 1;
	}
	if top < h / 50 {
		top = 0;
	}
	if h - bottom < h / 50 {
		bottom = h;
	}
	let col = |x: u32| {
		bar((top..bottom).step_by(2).map(|y| img.get_pixel(x, y)))
	};
	let (mut left, mut right) = (0, w);
	while left < w * 2 / 5 && col(left) {
		left += 1;
	}
	while right > w * 3 / 5 && col(right - 1) {
		right -= 1;
	}
	if left < w / 50 {
		left = 0;
	}
	if w - right < w / 50 {
		right = w;
	}
	Region {
		x: left,
		y: top,
		w: right - left,
		h: bottom - top,
	}
}

/// Model input for a decoded video frame.
pub fn sample(img: &RgbImage) -> Sample {
	sample_in(img, &content(img))
}

/// Side of a `thumb`.
const THUMB: usize = 32;
/// Bytes in one.
pub const THUMB_LEN: usize = THUMB * THUMB;

fn tiny(img: &RgbImage) -> RgbImage {
	let opts = ResizeOptions::new()
		.resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
	resize(img, THUMB as u32, THUMB as u32, &opts)
}

/// A tiny greyscale copy of a whole video frame.
pub fn thumb(img: &RgbImage) -> Vec<u8> {
	let small = tiny(img);
	let px = small.as_raw().as_chunks::<3>().0;
	px.iter().map(|p| luma(p).round() as u8).collect()
}

/// Centre square covering SIDE/SHORT of the region's short side, resampled
/// to SIDE x SIDE: the region DINOv2's resize-then-crop keeps.
fn sample_in(img: &RgbImage, r: &Region) -> Sample {
	let (w, h) = (r.w as f64, r.h as f64);
	let side = w.min(h) * SIDE as f64 / SHORT as f64;
	let (x, y) =
		(r.x as f64 + (w - side) / 2.0, r.y as f64 + (h - side) / 2.0);
	let opts = ResizeOptions::new()
		.resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom))
		.crop(x, y, side, side);
	let crop = resize(img, SIDE as u32, SIDE as u32, &opts);
	patchify(&crop)
}

/// Lays a SIDE x SIDE crop out as patch rows matching the conv weight's
/// (channel, ky, kx) flattening.
fn patchify(crop: &RgbImage) -> Sample {
	let mut patches = Vec::with_capacity(TOKENS * PATCH_LEN);
	let px = crop.as_raw();
	for t in 0..TOKENS {
		let (py, pxo) = (t / GRID * PATCH, t % GRID * PATCH);
		for c in 0..3 {
			for ky in 0..PATCH {
				let row = ((py + ky) * SIDE + pxo) * 3 + c;
				for kx in 0..PATCH {
					let v = px[row + kx * 3] as f32 / 255.0;
					let v = (v - MEAN[c]) / STD[c];
					patches.push(f16::from_f32(v));
				}
			}
		}
	}
	Sample {
		patches,
		flat: luma_std(crop) < FLAT,
	}
}

fn luma(p: &[u8; 3]) -> f32 {
	0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
}

fn luma_std(img: &RgbImage) -> f32 {
	let n = (img.width() * img.height()) as f32;
	let (mut s, mut s2) = (0.0f64, 0.0f64);
	for p in img.as_raw().as_chunks::<3>().0 {
		let y = luma(p) as f64;
		s += y;
		s2 += y * y;
	}
	let mean = s / n as f64;
	((s2 / n as f64 - mean * mean).max(0.0) as f32).sqrt()
}

/// 64-bit DCT perceptual hash (imagehash-style) of the whole picture.
fn phash(img: &RgbImage, r: &Region) -> u64 {
	const N: usize = 32;
	const K: usize = 8;
	let opts = ResizeOptions::new()
		.resize_alg(ResizeAlg::Convolution(FilterType::Box))
		.crop(r.x as f64, r.y as f64, r.w as f64, r.h as f64);
	let small = resize(img, N as u32, N as u32, &opts);
	let gray: Vec<f32> =
		small.as_raw().as_chunks::<3>().0.iter().map(luma).collect();
	let cos = |k: usize, n: usize| {
		(std::f32::consts::PI * (2 * n + 1) as f32 * k as f32
			/ (2 * N) as f32)
			.cos()
	};
	let mut rows = [[0f32; N]; K];
	for (u, row) in rows.iter_mut().enumerate() {
		for (x, out) in row.iter_mut().enumerate() {
			*out = (0..N)
				.map(|y| cos(u, y) * gray[y * N + x])
				.sum();
		}
	}
	let mut coef = [0f32; K * K];
	for u in 0..K {
		for v in 0..K {
			coef[u * K + v] =
				(0..N).map(|x| cos(v, x) * rows[u][x]).sum();
		}
	}
	let mut sorted = coef;
	sorted.sort_by(f32::total_cmp);
	let median = (sorted[K * K / 2 - 1] + sorted[K * K / 2]) / 2.0;
	coef.iter()
		.enumerate()
		.fold(0, |h, (i, &c)| h | ((c > median) as u64) << i)
}

#[cfg(test)]
mod tests {
	use super::*;
	use image::codecs::gif::GifEncoder;
	use image::{Delay, Frame, Rgb, Rgba, RgbaImage, imageops};

	/// Small, repeatable pseudo-random numbers.
	struct Dice(u64);

	impl Dice {
		fn roll(&mut self, below: u32) -> u32 {
			self.0 = self.0.wrapping_mul(6364136223846793005) + 1;
			(self.0 >> 33) as u32 % below
		}
	}

	fn fill(img: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, v: u8) {
		for y in y..(y + h).min(img.height()) {
			for x in x..(x + w).min(img.width()) {
				img.put_pixel(x, y, Rgb([v; 3]));
			}
		}
	}

	/// A letterhead with ruled rows of word-like marks.
	fn document(seed: u64) -> RgbImage {
		let mut dice = Dice(seed);
		let mut img = RgbImage::from_pixel(1240, 1754, Rgb([255; 3]));
		fill(&mut img, 0, 0, 1240, 250, 60);
		fill(&mut img, 0, 1500, 500, 254, 120);
		for row in 0..14 {
			let y = 300 + row * 90;
			fill(&mut img, 60, y - 20, 1120, 2, 170);
			let mut x = 60;
			for _ in 0..2 + dice.roll(6) {
				let letters = 3 + dice.roll(6);
				for _ in 0..letters {
					let tall = 12 + dice.roll(14);
					fill(&mut img, x, y, 4, tall, 0);
					fill(&mut img, x, y + 12, 10, 3, 0);
					x += 16;
				}
				x += 14;
			}
		}
		img
	}

	fn save(img: impl Into<DynamicImage>, path: &Path) -> Decoded {
		img.into().save(path).unwrap();
		image(path).unwrap()
	}

	fn apart(a: &Path, b: &Path) -> f32 {
		difference(&details(a).unwrap(), &details(b).unwrap())
	}

	#[test]
	fn box_sums_repeat_the_edges() {
		// 1 2 3
		// 4 5 6
		let sums = box_sums::<1>(&[1, 2, 3, 4, 5, 6], 3);
		assert_eq!(sums, [21, 27, 33, 30, 36, 42]);
		let pairs = [1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60];
		let sums = box_sums::<2>(&pairs, 3);
		assert_eq!(sums[..4], [21, 210, 27, 270]);
		assert_eq!(box_sums::<1>(&[255], 1), [2295]);
	}

	#[test]
	fn tells_documents_on_one_template_apart() {
		let dir = tempfile::tempdir().unwrap();
		let at = |name: &str| dir.path().join(name);
		let one = save(document(1), &at("1.png"));
		let two = save(document(2), &at("2.png"));
		// What makes this case hard: the pHashes agree.
		assert!((one.phash ^ two.phash).count_ones() <= 8);
		let limit = crate::group::NEAR_DIFF;
		assert!(apart(&at("1.png"), &at("2.png")) > limit);
		let mut dated = document(1);
		fill(&mut dated, 60, 300, 10, 14, 255);
		save(dated, &at("dated.png"));
		assert!(apart(&at("1.png"), &at("dated.png")) > limit);
		save(document(1), &at("1.jpg"));
		assert!(apart(&at("1.png"), &at("1.jpg")) <= limit);

		let small = imageops::resize(
			&document(1),
			620,
			877,
			imageops::FilterType::Lanczos3,
		);
		save(small, &at("small.jpg"));
		assert!(apart(&at("1.png"), &at("small.jpg")) <= limit);
	}

	#[test]
	fn lines_up_odd_sizes_and_checks_colour() {
		let dir = tempfile::tempdir().unwrap();
		let at = |name: &str| dir.path().join(name);
		let mut img = document(1);
		for (_, y, p) in img.enumerate_pixels_mut() {
			p[1] = if y < 877 { p[1] / 2 } else { p[1] };
		}
		let small = imageops::thumbnail(&img, 640, 627);
		save(small.clone(), &at("a.png"));
		// As ffmpeg decodes an odd-sized HEIC.
		let cut = imageops::crop_imm(&small, 0, 0, 640, 626);
		save(cut.to_image(), &at("cut.png"));
		let limit = crate::group::NEAR_DIFF;
		assert!(apart(&at("a.png"), &at("cut.png")) <= limit);
		save(DynamicImage::from(small).into_luma8(), &at("grey.png"));
		assert!(apart(&at("a.png"), &at("grey.png")) > limit);
	}

	#[test]
	fn sees_shapes_drawn_on_transparency() {
		let dir = tempfile::tempdir().unwrap();
		let shape = |name: &str, inside: fn(i32, i32) -> bool| {
			let img = RgbaImage::from_fn(300, 300, |x, y| {
				let on = inside(x as i32 - 150, y as i32 - 150);
				Rgba([0, 0, 0, if on { 255 } else { 0 }])
			});
			let path = dir.path().join(name);
			assert!(!save(img, &path).samples[0].flat);
			path
		};
		let disc = shape("disc.png", |x, y| x * x + y * y < 10_000);
		let bar =
			shape("bar.png", |x, y| x.abs() < 130 && y.abs() < 20);
		assert!(apart(&disc, &bar) > crate::group::NEAR_DIFF);
	}

	/// A square crossing the screen after a black opening frame.
	fn film(path: &Path, shade: u8, frames: u32) {
		let f = std::fs::File::create(path).unwrap();
		let mut gif = GifEncoder::new(f);
		for i in 0..frames {
			let mut img = RgbImage::new(200, 120);
			if i > 0 {
				fill(&mut img, 0, 0, 200, 120, shade);
				fill(&mut img, 70, 0, 60, 20, 128);
				let x = i * 180 / frames;
				fill(&mut img, x, 40, 30, 30, 255 - shade);
			}
			let img = DynamicImage::ImageRgb8(img).into_rgba8();
			let delay = Delay::from_numer_denom_ms(100, 1);
			gif.encode_frame(Frame::from_parts(img, 0, 0, delay))
				.unwrap();
		}
	}

	#[test]
	fn refuses_animations_of_absurd_size() {
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("a.gif");
		film(&path, 40, 3);
		let mut gif = std::fs::read(&path).unwrap();
		// The canvas size, which costs no bytes in the file.
		gif[6..10].fill(0xff);
		std::fs::write(&path, gif).unwrap();
		assert!(image(&path).is_err());

		// Or the first frame's, on a canvas of a fair size.
		film(&path, 40, 3);
		let mut gif = std::fs::read(&path).unwrap();
		let at = gif
			.windows(9)
			.position(|w| w == [0x2c, 0, 0, 0, 0, 200, 0, 120, 0]);
		let at = at.unwrap() + 5;
		gif[at..at + 4].fill(0xff);
		let first = animated(&gif).unwrap().next().unwrap();
		assert!(matches!(first, Err(ImageError::Limits(_))));
	}

	#[test]
	fn shrinks_long_strips_too() {
		let strip = RgbImage::new(1000, 60_000);
		let (w, h) = shrink(strip, 1024).dimensions();
		let all = w as u64 * h as u64 * 3 * MOMENTS as u64;
		assert!(all <= MAX_BYTES && w > 500);
	}

	#[test]
	fn looks_past_an_animations_first_frame() {
		let dir = tempfile::tempdir().unwrap();
		let at = |name: &str| dir.path().join(name);
		film(&at("a.gif"), 40, 10);
		film(&at("b.gif"), 200, 10);
		let whole = std::fs::read(at("a.gif")).unwrap();
		assert_eq!(whole.last(), Some(&b';'));
		std::fs::write(at("c.gif"), &whole[..whole.len() - 1]).unwrap();
		assert!(!image(&at("c.gif")).unwrap().damaged);
		std::fs::write(at("c.gif"), &whole[..whole.len() - 40])
			.unwrap();
		assert!(image(&at("c.gif")).unwrap().damaged);
		let a = image(&at("a.gif")).unwrap();
		assert_eq!((a.frames, a.samples.len()), (10, MOMENTS - 1));
		assert!((a.duration - 1.0).abs() < 0.01);
		assert_eq!(apart(&at("a.gif"), &at("a.gif")), 0.0);
		assert!(apart(&at("a.gif"), &at("b.gif"))
			> crate::group::NEAR_DIFF);
	}

	#[test]
	fn knows_which_files_are_lossless() {
		let dir = tempfile::tempdir().unwrap();
		let at = |name: &str| dir.path().join(name);
		let page = document(1);
		for name in ["a.png", "a.bmp", "a.tiff", "a.webp"] {
			let d = save(page.clone(), &at(name));
			assert!(d.lossless, "{name}");
		}
		assert!(!save(page.clone(), &at("a.jpg")).lossless);
		film(&at("a.gif"), 40, 2);
		assert!(!image(&at("a.gif")).unwrap().lossless);
		// A palette, and a lossy WebP behind an extended header.
		let mut png = std::fs::read(at("a.png")).unwrap();
		png[25] = 3;
		assert!(!lossless(&png));
		let webp = b"RIFF\x20\0\0\0WEBPVP8X\x03\0\0\0abc\0VP8 \0\0\0\0";
		assert!(!lossless(webp));
	}

	#[test]
	fn counts_tiff_pages() {
		// Two pages of uncompressed 8-bit grey, then a thumbnail.
		let mut b = b"II*\0\x08\0\0\0".to_vec();
		for (k, kind) in [0u32, 0, 1].into_iter().enumerate() {
			let tags = [(254, 4, kind), (258, 3, 8), (259, 3, 1)];
			b.extend((tags.len() as u16).to_le_bytes());
			for (tag, typ, value) in tags {
				b.extend((tag as u16).to_le_bytes());
				b.extend((typ as u16).to_le_bytes());
				b.extend(1u32.to_le_bytes());
				b.extend(value.to_le_bytes());
			}
			let next = if k < 2 { b.len() as u32 + 4 } else { 0 };
			b.extend(next.to_le_bytes());
		}
		assert_eq!(tiff(&b), Some((true, 2)));
		// Tag 254 is the first of the first page.
		let mut first = b.clone();
		first[18] = 1;
		assert_eq!(tiff(&first), Some((true, 0)));
		// A chain that loops must still end.
		let at = b.len() - 4;
		b[at] = 8;
		assert!(tiff(&b).is_some());
		b.truncate(60);
		assert_eq!(tiff(&b), None);
	}

	#[test]
	fn tells_a_grey_version_from_a_copy() {
		let dir = tempfile::tempdir().unwrap();
		let at = |name: &str| dir.path().join(name);
		let mut page = document(1);
		for (x, y) in (500..800).flat_map(|x| [(x, 1300), (x, 1301)]) {
			page.put_pixel(x, y, Rgb([20, 40, 200]));
		}
		save(page.clone(), &at("a.jpg"));
		save(
			DynamicImage::from(page.clone()).into_luma8(),
			&at("g.png"),
		);
		save(page, &at("a.png"));
		let limit = crate::group::NEAR_DIFF;
		assert!(apart(&at("a.jpg"), &at("a.png")) <= limit);
		assert!(apart(&at("a.jpg"), &at("g.png")) > limit);

		// Compression can add colour to a pale tint, which is no loss.
		let mut cream = document(1);
		for p in cream.pixels_mut() {
			p[2] = (p[2] as u32 * 231 / 255) as u8;
		}
		save(cream.clone(), &at("c.png"));
		let f = std::fs::File::create(at("c.jpg")).unwrap();
		image::codecs::jpeg::JpegEncoder::new_with_quality(f, 40)
			.encode_image(&cream)
			.unwrap();
		assert!(apart(&at("c.png"), &at("c.jpg")) <= limit);
	}

	#[test]
	fn flags_files_cut_short() {
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("a.jpg");
		assert!(!save(document(1), &path).damaged);
		let whole = std::fs::read(&path).unwrap();
		std::fs::write(&path, &whole[..whole.len() * 7 / 8]).unwrap();
		assert!(image(&path).unwrap().damaged);
		std::fs::write(&path, &whole[..whole.len() - 2]).unwrap();
		assert!(!image(&path).unwrap().damaged);
		// Stray bytes before a marker, as some cameras write.
		let mut odd = whole[..whole.len() - 2].to_vec();
		odd.extend([0, 1, 2, 0xff, 0xd9]);
		std::fs::write(&path, odd).unwrap();
		assert!(!image(&path).unwrap().damaged);
	}
}
