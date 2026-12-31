//! Video probing and frame sampling through ffmpeg. Frames are taken at a
//! fixed interval, so two encodes of the same footage are compared at the
//! same moments whatever their keyframe placement. With VAAPI the whole
//! stream decodes on the GPU's VCN engines and only sampled frames are
//! copied back. They are scaled in software either way: the GPU scales
//! slightly differently, and matches would then vary with the decoder.

use std::io::BufReader;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use image::{DynamicImage, RgbImage, imageops};
use serde_json::Value;

use crate::cache::Info;
use crate::decode::{self, Detail, MOMENTS, Sample};

/// Minimum spacing between sampled frames, in seconds.
const INTERVAL: f64 = 2.0;
const MAX_FRAMES: f64 = 600.0;
/// Short side frames are scaled to before border trimming and cropping.
const SHORT: u32 = 320;

pub struct Probe {
	/// Display geometry, i.e. after rotation.
	pub info: Info,
	/// Clockwise rotation needed for display: 0, 90, 180 or 270.
	turn: u32,
	/// ffmpeg's name for how the decoded pixels are stored.
	pixels: String,
	/// Length of the video track, which the file's own sound may outlast.
	track: f64,
}

/// One sampled frame: its model input and its miniature.
pub struct Shot {
	pub sample: Sample,
	pub thumb: Vec<u8>,
}

/// Reads a file's header, and the packets around its last keyframe and at its
/// start.
pub fn probe(path: &Path) -> Result<Probe> {
	// Past the end of anything, which leaves it at the last keyframe, then
	// back for the first packet. It has to be this way round: ffprobe
	// stops once it has read as many packets as an interval asks for.
	const ENDS: &str = "999999%,0%+#1";
	let out = Command::new("ffprobe")
		.args(["-v", "error", "-select_streams", "v:0"])
		.args(["-read_intervals", ENDS, "-show_entries"])
		.arg(concat!(
			"stream=codec_name,width,height,pix_fmt,duration:",
			"packet=pts_time,duration_time:",
			"stream_tags=DURATION:",
			"stream_side_data=rotation:",
			"format=format_name,duration,start_time,bit_rate"
		))
		.args(["-of", "json"])
		.arg(path)
		.stdin(Stdio::null())
		.stderr(Stdio::null())
		.output()
		.context("running ffprobe")?;
	let v: Value = serde_json::from_slice(&out.stdout)?;
	let stream = v["streams"].get(0).context("no video stream")?;
	let num = |v: &Value| {
		v.as_f64()
			.or_else(|| v.as_str().and_then(|s| s.parse().ok()))
	};
	let mut width = num(&stream["width"]).context("no width")? as u32;
	let mut height = num(&stream["height"]).context("no height")? as u32;
	let rotation = stream["side_data_list"]
		.as_array()
		.into_iter()
		.flatten()
		.find_map(|d| num(&d["rotation"]))
		.unwrap_or(0.0);
	// ffprobe reports counter-clockwise degrees.
	let turn =
		((-rotation / 90.0).round() as i64).rem_euclid(4) as u32 * 90;
	if turn % 180 == 90 {
		(width, height) = (height, width);
	}
	let mut info = Info {
		width,
		height,
		duration: num(&v["format"]["duration"]).unwrap_or(0.0),
		codec: stream["codec_name"].as_str().unwrap_or("?").to_owned(),
		bitrate: num(&v["format"]["bit_rate"]).unwrap_or(0.0) as u64,
		..Default::default()
	};
	let opens = num(&v["format"]["start_time"]).unwrap_or(0.0);
	let packets = v["packets"].as_array().into_iter().flatten();
	let ends = span(packets.filter_map(|p| {
		let start = num(&p["pts_time"])?;
		Some((start, num(&p["duration_time"]).unwrap_or(0.0)))
	}));
	let start = ends.map_or(opens, |(first, _)| first);
	let stored = num(&stream["duration"]).unwrap_or(info.duration);
	let container = v["format"]["format_name"].as_str().unwrap_or("");
	let track = if container.contains("matroska") {
		// Lengths count from zero here, however late the file starts,
		// and only the tag is sure to be the track's own.
		let tag = stream["tags"]["DURATION"].as_str().and_then(clock);
		tag.map_or(stored, |t| t.min(stored)) - start
	} else {
		stored.min(info.duration - (start - opens))
	};
	if let Some((first, end)) = ends {
		info.footage = end - first;
	}
	Ok(Probe {
		info,
		turn,
		pixels: stream["pix_fmt"].as_str().unwrap_or("").to_owned(),
		track,
	})
}

/// When the first of some (start, length) packets starts and the last ends.
/// They come in no fixed order. The length a file states doesn't tell: it may
/// include a late start, or sound that outlasts the picture.
fn span(packets: impl Iterator<Item = (f64, f64)>) -> Option<(f64, f64)> {
	packets.map(|(start, len)| (start, start + len))
		.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// Seconds in Matroska's HH:MM:SS.fraction.
fn clock(s: &str) -> Option<f64> {
	s.split(':').try_fold(0.0, |t, part| {
		Some(t * 60.0 + part.parse::<f64>().ok()?)
	})
}

/// Seconds between sampled frames. Goes up in steps, so that copies whose
/// lengths differ slightly are still sampled at the same moments.
fn interval(p: &Probe) -> f64 {
	INTERVAL.max((p.info.duration / MAX_FRAMES * 2.0).ceil() / 2.0)
}

/// Whether `n` sampled frames are too few for the footage's length, which
/// ffmpeg rounds to a whole number of intervals.
pub fn incomplete(p: &Probe, n: usize) -> bool {
	n as f64 + 0.75 < p.track / interval(p) * 0.99
}

/// Stored (pre-rotation) frame size scaled to SHORT on the short side.
fn scaled(p: &Probe) -> (u32, u32) {
	let (mut w, mut h) = (p.info.width.max(1), p.info.height.max(1));
	if p.turn % 180 == 90 {
		(w, h) = (h, w);
	}
	let even = |v: u64| ((v / 2).max(1) * 2) as u32;
	if w <= h {
		(SHORT, even(h as u64 * SHORT as u64 / w as u64))
	} else {
		(even(w as u64 * SHORT as u64 / h as u64), SHORT)
	}
}

fn upright(img: RgbImage, turn: u32) -> RgbImage {
	match turn {
		90 => imageops::rotate90(&img),
		180 => imageops::rotate180(&img),
		270 => imageops::rotate270(&img),
		_ => img,
	}
}

/// Streams sampled frames to `sink`; returns how many were produced. When
/// VAAPI cannot handle the stream, or gives up partway, software decoding
/// supplies the rest.
pub fn frames(
	path: &Path,
	probe: &Probe,
	vaapi: bool,
	mut sink: impl FnMut(Shot),
) -> Result<usize> {
	let mut done = 0;
	if vaapi {
		let res = sampled(path, probe, true, &mut done, &mut sink);
		if res.is_ok() && done > 0 && !incomplete(probe, done) {
			return Ok(done);
		}
	}
	let res = sampled(path, probe, false, &mut done, &mut sink);
	if done == 0 {
		res?;
	}
	Ok(done)
}

/// The layout VAAPI keeps 4:2:0 frames in, which is the only one a copy can
/// ask for. Any other fails, and software decoding takes over.
fn surface(pixels: &str) -> &'static str {
	if pixels.contains("p10") {
		"p010"
	} else {
		"nv12"
	}
}

/// Runs one decoder, passing on the frames after the first `done`.
fn sampled(
	path: &Path,
	probe: &Probe,
	vaapi: bool,
	done: &mut usize,
	sink: &mut impl FnMut(Shot),
) -> Result<()> {
	let every = interval(probe);
	let (w, h) = scaled(probe);
	let mut cmd = Command::new("ffmpeg");
	cmd.args(["-nostdin", "-v", "error", "-noautorotate"]);
	let mut filter = format!("fps=1/{every},");
	if vaapi {
		cmd.args([
			"-hwaccel",
			"vaapi",
			"-hwaccel_output_format",
			"vaapi",
		]);
		let surface = surface(&probe.pixels);
		filter += &format!("hwdownload,format={surface},");
	} else {
		cmd.args(["-threads", "4"]);
	}
	filter += &format!("scale={w}:{h}");
	let mut child = cmd
		.arg("-i")
		.arg(path)
		.args(["-map", "0:v:0", "-an", "-sn", "-dn", "-vf", &filter])
		.args(["-fps_mode", "passthrough", "-f", "image2pipe"])
		.args(["-pix_fmt", "rgb24", "-c:v", "ppm", "-"])
		.stdin(Stdio::null())
		.stderr(Stdio::null())
		.stdout(Stdio::piped())
		.spawn()
		.context("running ffmpeg")?;
	let mut out = BufReader::new(child.stdout.take().unwrap());
	let mut n = 0;
	let res = loop {
		match decode::read_ppm(&mut out) {
			Ok(Some(img)) => {
				n += 1;
				if n <= *done {
					continue;
				}
				let img = upright(img, probe.turn);
				sink(Shot {
					sample: decode::sample(&img),
					thumb: decode::thumb(&img),
				});
				*done = n;
			}
			Ok(None) => break Ok(()),
			Err(e) => break Err(e),
		}
	};
	drop(out);
	let status = child.wait()?;
	res?;
	if n == 0 && !status.success() {
		bail!("ffmpeg could not decode");
	}
	Ok(())
}

/// A representative frame for the review UI.
pub fn still(path: &Path, info: &Info) -> Result<DynamicImage> {
	let img = frame_at(path, info.duration * 0.2, "scale=-2:720")?;
	Ok(DynamicImage::ImageRgb8(img))
}

/// Scales each side down to decode::DETAIL, where it is longer.
const FIT: &str = "scale=w='min(1024,iw)':h='min(1024,ih)':flags=bilinear";

/// Large frames from MOMENTS spread over a video, for
/// `decode::difference`.
pub fn details(path: &Path, info: &Info) -> Result<Vec<Detail>> {
	// Whole seconds, so that copies agree on the moments.
	let step = info.duration.floor() / MOMENTS as f64;
	(0..MOMENTS)
		.map(|k| {
			let at = (k as f64 + 0.5) * step;
			Ok(decode::detail(frame_at(path, at, FIT)?))
		})
		.collect()
}

fn frame_at(path: &Path, at: f64, filter: &str) -> Result<RgbImage> {
	let at = format!("{at:.2}");
	let out = Command::new("ffmpeg")
		.args(["-nostdin", "-v", "error", "-ss", &at, "-i"])
		.arg(path)
		.args(["-frames:v", "1", "-vf", filter])
		.args(["-f", "image2pipe", "-pix_fmt", "rgb24"])
		.args(["-c:v", "ppm", "-"])
		.stdin(Stdio::null())
		.stderr(Stdio::null())
		.output()
		.context("running ffmpeg")?;
	decode::read_ppm(&mut std::io::Cursor::new(out.stdout))?
		.context("ffmpeg gave no frame")
}

#[cfg(test)]
mod tests {
	use super::*;

	fn lasting(duration: f64) -> Probe {
		let info = Info {
			duration,
			..Default::default()
		};
		Probe {
			info,
			turn: 0,
			pixels: "yuv420p".to_owned(),
			track: duration,
		}
	}

	#[test]
	fn missing_frames_mean_damage() {
		let p = lasting(40.0);
		assert!(incomplete(&p, 17));
		assert!(!incomplete(&p, 20));
		assert!(!incomplete(&lasting(39.0), 19));
		assert!(!incomplete(&lasting(3.0), 1));
		assert!(incomplete(&lasting(10.0), 4));
		assert!(!incomplete(&lasting(10.0), 5));
	}

	#[test]
	fn copies_are_sampled_alike() {
		assert_eq!(interval(&lasting(30.0)), 2.0);
		let (a, b) = (lasting(7000.0), lasting(7001.5));
		assert_eq!(interval(&a), interval(&b));
	}

	#[test]
	fn copies_ten_bit_frames_whole() {
		assert_eq!(surface("yuv420p"), "nv12");
		assert_eq!(surface("yuvj420p"), "nv12");
		assert_eq!(surface("yuv420p10le"), "p010");
	}

	#[test]
	fn finds_the_first_and_last_frames() {
		// The end comes first, and B-frames out of order.
		let packets = [(9.0, 0.5), (10.0, 0.5), (9.5, 0.5), (0.1, 0.5)];
		assert_eq!(span(packets.into_iter()), Some((0.1, 10.5)));
		assert_eq!(span([(3.0, 0.0)].into_iter()), Some((3.0, 3.0)));
		assert_eq!(span([].into_iter()), None);
	}

	#[test]
	fn reads_matroska_lengths() {
		assert_eq!(clock("01:02:03.500000000"), Some(3723.5));
		assert_eq!(clock("N/A"), None);
	}
}
