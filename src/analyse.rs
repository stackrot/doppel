//! Runs every analysis stage at once so all hardware stays busy: BLAKE3
//! hashing on its own I/O pool, image decoding across every core, several
//! ffmpeg/VAAPI video decoders, and GPU embedding workers, all feeding a
//! single collector that owns the records and the cache.

use std::collections::HashMap;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};
use half::f16;
use indicatif::{MultiProgress, ProgressBar, ProgressState, ProgressStyle};
use rayon::prelude::*;

use crate::cache::{Cache, Info, Record};
use crate::decode;
use crate::model::{BATCH, DIM, Dino, PATCH_LEN, TOKENS};
use crate::scan::{Entry, Kind};
use crate::video;

pub struct Options {
	pub vaapi: bool,
	/// ffmpeg decoders on the VCN engines (when `vaapi`).
	pub video_jobs: usize,
	/// Extra software decoders, so idle cores help once images are done.
	pub cpu_video_jobs: usize,
	pub hash_jobs: usize,
}

const GPU_WORKERS: usize = 2;
/// Results are cached whenever this many are waiting, or this long has
/// passed, so an interrupted run loses little.
const FLUSH: usize = 512;
const FLUSH_EVERY: Duration = Duration::from_secs(5);

enum Event {
	Hashed(usize, [u8; 32]),
	/// Sent once a file's frames have been queued, with their number.
	Decoded(usize, Pending, usize),
	Embedded(usize, Vec<f32>),
	Failed(usize),
	Skipped,
}

struct Job {
	owner: usize,
	patches: Vec<f16>,
}

#[derive(Default)]
struct Pending {
	info: Option<Info>,
	phash: Option<u64>,
	flat: bool,
	thumbs: Option<Vec<u8>>,
	expected: Option<usize>,
	embed: Vec<f16>,
}

fn hash(path: &Path, size: u64) -> std::io::Result<[u8; 32]> {
	let mut h = blake3::Hasher::new();
	if size >= 16 << 20 {
		h.update_mmap_rayon(path)?;
	} else {
		h.update_mmap(path)?;
	}
	Ok(*h.finalize().as_bytes())
}

/// Files sharing a size with another file and lacking a cached hash.
fn hash_todo(entries: &[Entry], records: &[Record]) -> Vec<usize> {
	let mut sizes: HashMap<u64, usize> = HashMap::new();
	for e in entries {
		*sizes.entry(e.size).or_default() += 1;
	}
	(0..entries.len())
		.filter(|&i| {
			sizes[&entries[i].size] > 1 && records[i].hash.is_none()
		})
		.collect()
}

fn todo(entries: &[Entry], records: &[Record], kind: Kind) -> Vec<usize> {
	(0..entries.len())
		.filter(|&i| entries[i].kind == kind && !records[i].analysed())
		.collect()
}

/// Whole items per second; indicatif's own per_sec prints every decimal.
fn rate(state: &ProgressState, w: &mut dyn std::fmt::Write) {
	write!(w, "{:.0}/s", state.per_sec()).ok();
}

pub fn bar(
	mp: &MultiProgress,
	prefix: &'static str,
	len: usize,
) -> ProgressBar {
	let style = ProgressStyle::with_template(
		"{prefix:>7} {bar:40.cyan/blue} {pos:>6}/{len:6} \
		{rate:>8} eta {eta}",
	)
	.unwrap()
	.with_key("rate", rate)
	.progress_chars("━╸ ");
	let pb = mp.add(ProgressBar::new(len as u64));
	pb.set_style(style);
	pb.set_prefix(prefix);
	pb
}

pub fn run(
	entries: &[Entry],
	records: &mut [Record],
	cache: &mut Cache,
	model: Option<&Dino>,
	opts: &Options,
) -> Result<()> {
	let hashes = hash_todo(entries, records);
	let (images, mut videos) = match model {
		Some(_) => (
			todo(entries, records, Kind::Image),
			todo(entries, records, Kind::Video),
		),
		None => (Vec::new(), Vec::new()),
	};
	// Largest first, so one long film doesn't start last and leave the
	// other decoders idle.
	videos.sort_by_key(|&i| std::cmp::Reverse(entries[i].size));
	let mp = MultiProgress::new();
	let bars = [
		bar(&mp, "hash", hashes.len()),
		bar(&mp, "images", images.len()),
		bar(&mp, "videos", videos.len()),
	];
	let frames = mp.add(ProgressBar::new_spinner());
	frames.set_style(
		ProgressStyle::with_template(
			"{prefix:>7} {pos} embedded, {rate}",
		)
		.unwrap()
		.with_key("rate", rate),
	);
	frames.set_prefix("gpu");
	let (ev_tx, ev_rx) = bounded::<Event>(4096);
	let (job_tx, job_rx) = bounded::<Job>(BATCH * 4);
	let pool = rayon::ThreadPoolBuilder::new()
		.num_threads(opts.hash_jobs)
		.build()?;
	thread::scope(|s| {
		let tx = ev_tx.clone();
		s.spawn(move || {
			pool.install(|| {
				hashes.par_iter().for_each(|&i| {
					let e = &entries[i];
					let ev = match hash(&e.path, e.size) {
						Ok(h) => Event::Hashed(i, h),
						Err(_) => Event::Skipped,
					};
					tx.send(ev).ok();
				})
			})
		});
		if let Some(model) = model {
			for _ in 0..GPU_WORKERS {
				let (rx, tx) = (job_rx.clone(), ev_tx.clone());
				s.spawn(move || gpu(model, rx, tx));
			}
			let (tx, jobs) = (ev_tx.clone(), job_tx.clone());
			s.spawn(move || {
				images.par_iter().for_each(|&i| {
					analyse_image(
						&entries[i],
						i,
						&tx,
						&jobs,
					)
				})
			});
			let (queue_tx, queue_rx) =
				bounded::<usize>(videos.len());
			for &i in &videos {
				queue_tx.send(i).unwrap();
			}
			drop(queue_tx);
			let hw = if opts.vaapi { opts.video_jobs } else { 0 };
			let sw = if opts.vaapi { 0 } else { opts.video_jobs };
			for w in 0..hw + sw + opts.cpu_video_jobs {
				let queue = queue_rx.clone();
				let (tx, jobs) =
					(ev_tx.clone(), job_tx.clone());
				s.spawn(move || {
					for i in queue {
						let e = &entries[i];
						analyse_video(
							e,
							i,
							w < hw,
							&tx,
							&jobs,
						);
					}
				});
			}
		}
		drop((ev_tx, job_tx, job_rx));
		collect(entries, records, cache, ev_rx, &bars, &frames)
	});
	mp.clear().ok();
	Ok(())
}

fn analyse_image(e: &Entry, i: usize, tx: &Sender<Event>, jobs: &Sender<Job>) {
	let Ok(d) = decode::image(&e.path) else {
		tx.send(Event::Failed(i)).ok();
		return;
	};
	let info = Info {
		width: d.width,
		height: d.height,
		duration: d.duration,
		frames: d.frames,
		damaged: d.damaged,
		..Default::default()
	};
	let done = Pending {
		info: Some(info),
		phash: Some(d.phash),
		flat: d.samples.iter().all(|s| s.flat),
		..Default::default()
	};
	tx.send(Event::Decoded(i, done, d.samples.len())).ok();
	for s in d.samples {
		jobs.send(Job {
			owner: i,
			patches: s.patches,
		})
		.ok();
	}
}

fn analyse_video(
	e: &Entry,
	i: usize,
	vaapi: bool,
	tx: &Sender<Event>,
	jobs: &Sender<Job>,
) {
	let Ok(mut probe) = video::probe(&e.path) else {
		tx.send(Event::Failed(i)).ok();
		return;
	};
	let mut queued = 0;
	let mut thumbs = Vec::new();
	let res = video::frames(&e.path, &probe, vaapi, |s| {
		thumbs.extend(s.thumb);
		if !s.sample.flat {
			jobs.send(Job {
				owner: i,
				patches: s.sample.patches,
			})
			.ok();
			queued += 1;
		}
	});
	let ev = match res {
		Ok(n) => {
			probe.info.damaged = video::incomplete(&probe, n);
			if probe.info.duration <= 0.0 {
				probe.info.duration = video::length(&probe, n);
			}
			let done = Pending {
				info: Some(probe.info),
				thumbs: Some(thumbs),
				..Default::default()
			};
			Event::Decoded(i, done, queued)
		}
		Err(_) => Event::Failed(i),
	};
	tx.send(ev).ok();
}

/// Gathers jobs into fixed-size batches (padding the tail) so the GPU
/// kernels are autotuned once and reused.
fn gpu(model: &Dino, jobs: Receiver<Job>, tx: Sender<Event>) {
	fn push(j: Job, owners: &mut Vec<usize>, buf: &mut Vec<f16>) {
		owners.push(j.owner);
		buf.extend_from_slice(&j.patches);
	}
	let mut owners = Vec::with_capacity(BATCH);
	let mut buf = Vec::with_capacity(BATCH * TOKENS * PATCH_LEN);
	while let Ok(first) = jobs.recv() {
		push(first, &mut owners, &mut buf);
		while owners.len() < BATCH {
			match jobs.recv_timeout(Duration::from_millis(20)) {
				Ok(j) => push(j, &mut owners, &mut buf),
				Err(_) => break,
			}
		}
		buf.resize(BATCH * TOKENS * PATCH_LEN, f16::ZERO);
		let input = std::mem::replace(
			&mut buf,
			Vec::with_capacity(BATCH * TOKENS * PATCH_LEN),
		);
		match model.embed(input, BATCH) {
			Ok(out) => {
				for (k, owner) in owners.drain(..).enumerate() {
					let row = out[k * DIM..(k + 1) * DIM]
						.to_vec();
					tx.send(Event::Embedded(owner, row))
						.ok();
				}
			}
			Err(e) => {
				// Left pending, so nothing is cached and the next
				// run retries.
				eprintln!("GPU batch failed: {e:#}");
				owners.clear();
			}
		}
	}
}

fn collect(
	entries: &[Entry],
	records: &mut [Record],
	cache: &mut Cache,
	events: Receiver<Event>,
	bars: &[ProgressBar; 3],
	frames: &ProgressBar,
) {
	let mut pending: HashMap<usize, Pending> = HashMap::new();
	let mut dirty = Vec::new();
	let progress = |i: usize| match entries[i].kind {
		Kind::Image => &bars[1],
		Kind::Video => &bars[2],
	};
	let mut saving = true;
	let mut saved = Instant::now();
	loop {
		if dirty.len() >= FLUSH || saved.elapsed() >= FLUSH_EVERY {
			save(entries, records, cache, &mut dirty, &mut saving);
			saved = Instant::now();
		}
		let ev = match events.recv_timeout(FLUSH_EVERY) {
			Ok(ev) => ev,
			Err(RecvTimeoutError::Timeout) => continue,
			Err(RecvTimeoutError::Disconnected) => break,
		};
		let idx = match ev {
			Event::Hashed(i, h) => {
				records[i].hash = Some(h);
				dirty.push(i);
				bars[0].inc(1);
				None
			}
			Event::Skipped => {
				bars[0].inc(1);
				None
			}
			Event::Failed(i) => {
				records[i].failed = true;
				progress(i).inc(1);
				None
			}
			Event::Decoded(i, done, n) => {
				// Some rows may have come back already.
				let p = pending.entry(i).or_default();
				let embed = std::mem::take(&mut p.embed);
				*p = Pending {
					expected: Some(n),
					embed,
					..done
				};
				Some(i)
			}
			Event::Embedded(i, row) => {
				frames.inc(1);
				let p = pending.entry(i).or_default();
				p.embed.extend(row
					.into_iter()
					.map(f16::from_f32));
				Some(i)
			}
		};
		if let Some(i) = idx {
			let p = &pending[&i];
			if p.expected == Some(p.embed.len() / DIM) {
				let p = pending.remove(&i).unwrap();
				let r = &mut records[i];
				(r.info, r.phash, r.embed) =
					(p.info, p.phash, Some(p.embed));
				(r.flat, r.thumbs) = (p.flat, p.thumbs);
				dirty.push(i);
				progress(i).inc(1);
			}
		}
	}
	save(entries, records, cache, &mut dirty, &mut saving);
}

/// Caches the `dirty` records. After a failure (a full disk, say) the run
/// carries on without the cache: its results are still worth showing.
fn save(
	entries: &[Entry],
	records: &mut [Record],
	cache: &mut Cache,
	dirty: &mut Vec<usize>,
	saving: &mut bool,
) {
	if *saving && let Err(e) = flush(entries, records, cache, dirty) {
		*saving = false;
		eprintln!(
			"cannot save to the cache, carrying on without: {e:#}"
		);
	}
	dirty.clear();
}

fn flush(
	entries: &[Entry],
	records: &mut [Record],
	cache: &mut Cache,
	dirty: &[usize],
) -> Result<()> {
	cache.store(dirty
		.iter()
		.map(|&i| (entries[i].path.as_path(), &records[i])))?;
	for &i in dirty {
		records[i].thumbs = None;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	fn entry(i: usize) -> Entry {
		Entry {
			path: format!("/r/{i}.jpg").into(),
			size: 1,
			mtime: 1,
			kind: Kind::Image,
		}
	}

	fn hidden() -> ([ProgressBar; 3], ProgressBar) {
		let bar = ProgressBar::hidden;
		([bar(), bar(), bar()], bar())
	}

	#[test]
	fn saves_long_before_the_end_and_skips_failures() {
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("c.sqlite");
		let mut cache = Cache::open(&path).unwrap();
		let entries = [entry(0), entry(1)];
		let mut records = vec![Record::fresh(1, 1); 2];
		let (bars, frames) = hidden();
		let (tx, rx) = bounded(4);
		tx.send(Event::Hashed(0, [1; 32])).unwrap();
		tx.send(Event::Failed(1)).unwrap();
		thread::scope(|s| {
			s.spawn(|| {
				let (e, r) = (&entries, &mut records);
				collect(e, r, &mut cache, rx, &bars, &frames)
			});
			// The run is still going: `tx` is open.
			thread::sleep(FLUSH_EVERY + Duration::from_secs(1));
			let other = Cache::open(&path).unwrap();
			let rows = other.load(&["/r".into()], true).unwrap();
			assert_eq!(rows.len(), 1);
			drop(tx);
		});
		assert!(records[1].failed);
		let rows = cache.load(&["/r".into()], true).unwrap();
		assert!(!rows.contains_key(&entries[1].path));
	}

	#[test]
	fn carries_on_when_the_cache_fails() {
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("c.sqlite");
		let mut cache = Cache::open(&path).unwrap();
		rusqlite::Connection::open(&path)
			.unwrap()
			.execute_batch("DROP TABLE files")
			.unwrap();
		let n = FLUSH + 1;
		let entries: Vec<Entry> = (0..n).map(entry).collect();
		let mut records = vec![Record::fresh(1, 1); n];
		let (bars, frames) = hidden();
		let (tx, rx) = bounded(n);
		for i in 0..n {
			tx.send(Event::Hashed(i, [1; 32])).unwrap();
		}
		drop(tx);
		let r = &mut records;
		collect(&entries, r, &mut cache, rx, &bars, &frames);
		assert!(records.iter().all(|r| r.hash.is_some()));
	}
}
