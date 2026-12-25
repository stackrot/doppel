use std::borrow::Cow;
use std::io::{IsTerminal, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use anyhow::Result;
use clap::Parser;
use serde::Serialize;

use doppel::analyse::Options;
use doppel::cache::Info;
use doppel::group::{self, Group, Link, Thresholds};
use doppel::library::{self, Found, Settings};
use doppel::progress::Progress;
use doppel::scan::Kind;
use doppel::ui;

/// Find duplicate and near-duplicate images and videos.
#[derive(Parser)]
#[command(version)]
struct Args {
	/// Directories to scan. Without any, the window asks for them.
	#[arg(required_if_eq("json", "true"))]
	paths: Vec<PathBuf>,
	/// How alike two images must be to match, from 0 to 1. Lower values
	/// catch heavier edits but also more look-alike photos.
	#[arg(short, long, default_value_t = 0.70)]
	threshold: f32,
	/// How alike two video frames must be to match, from 0 to 1.
	#[arg(long, default_value_t = 0.60)]
	frame_threshold: f32,
	/// Only find byte-identical files. Skips decoding and needs no GPU.
	#[arg(short, long)]
	exact: bool,
	/// Print the groups as JSON instead of opening a window.
	#[arg(long)]
	json: bool,
	/// Decode video on the CPU instead of with VAAPI.
	#[arg(long)]
	no_vaapi: bool,
	/// Number of video decoders (VAAPI unless --no-vaapi).
	#[arg(long, default_value_t = 4)]
	video_jobs: usize,
	/// Number of extra CPU video decoders [default: a third of the CPU
	/// threads].
	#[arg(long)]
	cpu_video_jobs: Option<usize>,
	/// Number of hashing threads [default: CPU threads].
	#[arg(long)]
	hash_jobs: Option<usize>,
}

impl Args {
	fn settings(&self) -> Settings {
		let threads = thread::available_parallelism();
		let threads = threads.map_or(4, |n| n.get());
		Settings {
			thresholds: Thresholds {
				image: self.threshold,
				frame: self.frame_threshold,
			},
			exact: self.exact,
			options: Options {
				vaapi: !self.no_vaapi,
				video_jobs: self.video_jobs.max(1),
				cpu_video_jobs: self
					.cpu_video_jobs
					.unwrap_or(threads / 3),
				hash_jobs: self
					.hash_jobs
					.unwrap_or(threads)
					.max(1),
			},
		}
	}
}

#[derive(Serialize)]
struct JsonMember<'a> {
	path: Cow<'a, str>,
	/// The exact name, when `path` had to replace bytes that aren't UTF-8.
	#[serde(skip_serializing_if = "Option::is_none")]
	path_bytes: Option<&'a [u8]>,
	size: u64,
	link: Link,
	score: f32,
	keep: bool,
	leader: bool,
	/// Byte-identical copies within the group share a set number.
	#[serde(skip_serializing_if = "Option::is_none")]
	set: Option<usize>,
	#[serde(flatten)]
	info: Option<&'a Info>,
}

#[derive(Serialize)]
struct JsonGroup<'a> {
	kind: Kind,
	link: Link,
	members: Vec<JsonMember<'a>>,
}

fn print_json(found: &Found, groups: &[Group]) -> Result<()> {
	let Found { entries, records } = found;
	let out: Vec<JsonGroup> = groups
		.iter()
		.map(|g| JsonGroup {
			kind: g.kind,
			link: g.link,
			members: g
				.members
				.iter()
				.zip(group::default_marks(g))
				.map(|(m, trash)| {
					let e = &entries[m.entry];
					let path = e.path.to_string_lossy();
					let raw = e.path.as_os_str().as_bytes();
					let lossy = e.path.to_str().is_none();
					JsonMember {
						path,
						path_bytes: lossy
							.then_some(raw),
						size: e.size,
						link: m.link,
						score: m.score,
						keep: !trash,
						leader: m.leader,
						set: m.set,
						info: records[m.entry]
							.info
							.as_ref(),
					}
				})
				.collect(),
		})
		.collect();
	serde_json::to_writer_pretty(std::io::stdout().lock(), &out)?;
	println!();
	Ok(())
}

/// Runs `work` with its progress on one line of the terminal, if there is one.
fn watched<T>(progress: &Progress, work: impl FnOnce() -> T) -> T {
	if !std::io::stderr().is_terminal() {
		return work();
	}
	let (done, wait) = mpsc::channel::<()>();
	thread::scope(|s| {
		s.spawn(move || {
			const TICK: Duration = Duration::from_millis(500);
			while wait.recv_timeout(TICK)
				== Err(RecvTimeoutError::Timeout)
			{
				eprint!("\r\x1b[K{}", line(progress));
				std::io::stderr().flush().ok();
			}
			eprint!("\r\x1b[K");
		});
		let out = work();
		drop(done);
		out
	})
}

fn line(progress: &Progress) -> String {
	let stages: Vec<String> = progress
		.tallies()
		.iter()
		.filter(|t| t.fraction < 1.0)
		.map(|t| {
			let percent = t.fraction * 100.0;
			format!("{} {percent:.0}%", t.stage.label())
		})
		.collect();
	stages.join(", ")
}

fn main() -> Result<()> {
	let args = Args::parse();
	let settings = args.settings();
	if !args.json {
		ui::run(args.paths, settings);
		return Ok(());
	}
	let progress = Progress::default();
	let found = watched(&progress, || {
		library::find(&args.paths, &settings, &progress)
	});
	for note in progress.take_notes() {
		eprintln!("{note}");
	}
	let (found, groups) = found?;
	print_json(&found, &groups)
}
