//! Video probing and frame sampling through ffmpeg. Frames are taken at a
//! fixed interval, so two encodes of the same footage are compared at the
//! same moments whatever their keyframe placement. With VAAPI the whole
//! stream decodes and scales on the GPU's VCN engines and only sampled
//! frames are copied back.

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
	/// Length of the video track, which the file's own sound may outlast.
	track: f64,
}

/// One sampled frame: its model input and its miniature.
pub struct Shot {
	pub sample: Sample,
	pub thumb: Vec<u8>,
}

pub fn probe(path: &Path) -> Result<Probe> {
	let out = Command::new("ffprobe")
		.args([
			"-v",
			"error",
			"-select_streams",
			"v:0",
			"-read_intervals",
			"%+#1",
			"-show_entries",
		])
		.arg(concat!(
			"stream=codec_name,width,height,duration:packet=pts_time:",
			"stream_tags=DURATION:",
			"stream_side_data=rotation:format=format_name,duration,start_time,bit_rate"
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
	let start = num(&v["packets"][0]["pts_time"]).unwrap_or(opens);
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
	let first = num(&v["packets"][0]["pts_time"]);
	if let Some((first, end)) = first.zip(footage_end(path)) {
		info.footage = end - first;
	}
	Ok(Probe { info, turn, track })
}

/// When the last frame ends. The stated length doesn't tell: it may include a
/// late start, or sound that outlasts the picture. `None` where ffprobe can't
/// go to the end, or finds no timestamps there.
fn footage_end(path: &Path) -> Option<f64> {
	// Past the end of anything, which leaves it at the last keyframe.
	const END: &str = "999999%";
	let out = Command::new("ffprobe")
		.args(["-v", "error", "-select_streams", "v:0"])
		.args(["-read_intervals", END, "-of", "csv=p=0"])
		.args(["-show_entries", "packet=pts_time,duration_time"])
		.arg(path)
		.stdin(Stdio::null())
		.stderr(Stdio::null())
		.output()
		.ok()?;
	last_end(&String::from_utf8_lossy(&out.stdout))
}

/// The latest end among lines of "start,length", in no fixed order.
fn last_end(packets: &str) -> Option<f64> {
	packets.lines()
		.filter_map(|line| {
			let mut parts = line.split(',');
			let start: f64 = parts.next()?.parse().ok()?;
			let len = parts.next().and_then(|l| l.parse().ok());
			Some(start + len.unwrap_or(0.0))
		})
		.reduce(f64::max)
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
	let filter = if vaapi {
		cmd.args([
			"-hwaccel",
			"vaapi",
			"-hwaccel_output_format",
			"vaapi",
		]);
		format!("fps=1/{every},scale_vaapi=w={w}:h={h}:format=nv12,\
			hwdownload,format=nv12")
	} else {
		cmd.args(["-threads", "4"]);
		format!("fps=1/{every},scale={w}:{h}")
	};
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
	fn finds_the_last_frame() {
		// B-frames come out of order.
		let packets = "9.0,0.5\n10.0,0.5\n9.5,0.5\nN/A,N/A\n";
		assert_eq!(last_end(packets), Some(10.5));
		assert_eq!(last_end("3.0,N/A\n"), Some(3.0));
		assert_eq!(last_end(""), None);
	}

	#[test]
	fn reads_matroska_lengths() {
		assert_eq!(clock("01:02:03.500000000"), Some(3723.5));
		assert_eq!(clock("N/A"), None);
	}
}
