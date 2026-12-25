//! Runs every analysis stage at once so all hardware stays busy: BLAKE3
//! hashing on its own I/O pool, image decoding across every core, several
//! ffmpeg/VAAPI video decoders, and GPU embedding workers, all feeding a
//! single collector that owns the records and the cache.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};
use half::f16;
use rayon::prelude::*;

use crate::cache::{Cache, Info, Record};
use crate::decode;
use crate::model::{BATCH, DIM, Dino, PATCH_LEN, TOKENS};
use crate::progress::{Progress, Stage};
use crate::scan::{Entry, Kind};
use crate::video;

pub struct Options {
	pub vaapi: bool,
	/// ffmpeg decoders on the VCN engines (when `vaapi`).
	pub video_jobs: usize,
	/// Extra software decoders: the VCN engines alone keep neither the
	/// cores nor the model busy.
	pub cpu_video_jobs: usize,
	pub hash_jobs: usize,
}

const GPU_WORKERS: usize = 2;
/// How long to wait for a batch to fill. A batch takes the GPU as long with one
/// picture in it as with BATCH, and video frames only trickle in.
const LINGER: Duration = Duration::from_millis(500);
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
	Skipped(usize),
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

fn size(entries: &[Entry], files: &[usize]) -> u64 {
	files.iter().map(|&i| entries[i].size).sum()
}

/// `load` fetches the model, which happens once the first picture is ready
/// for it. Without one, files are only hashed.
pub fn run(
	entries: &[Entry],
	records: &mut [Record],
	cache: &mut Cache,
	load: Option<&(dyn Fn() -> Result<Dino> + Sync)>,
	opts: &Options,
	progress: &Progress,
) -> Result<()> {
	let hashes = hash_todo(entries, records);
	let (images, mut videos) = match load {
		Some(_) => (
			todo(entries, records, Kind::Image),
			todo(entries, records, Kind::Video),
		),
		None => (Vec::new(), Vec::new()),
	};
	// Largest first, so one long film doesn't start last and leave the
	// other decoders idle.
	videos.sort_by_key(|&i| std::cmp::Reverse(entries[i].size));
	for (stage, files) in [
		(Stage::Hash, &hashes),
		(Stage::Images, &images),
		(Stage::Videos, &videos),
	] {
		progress.begin(stage, files.len(), size(entries, files));
	}
	let (ev_tx, ev_rx) = bounded::<Event>(4096);
	let (job_tx, job_rx) = bounded::<Job>(BATCH * 4);
	let pool = rayon::ThreadPoolBuilder::new()
		.num_threads(opts.hash_jobs)
		.build()?;
	let loaded: OnceLock<Result<Dino>> = OnceLock::new();
	let queued = Mutex::new(job_rx);
	let model = &loaded;
	let hopeless = || matches!(model.get(), Some(Err(_)));
	thread::scope(|s| {
		let tx = ev_tx.clone();
		s.spawn(move || {
			pool.install(|| {
				hashes.par_iter().for_each(|&i| {
					let e = &entries[i];
					let ev = match hash(&e.path, e.size) {
						Ok(h) => Event::Hashed(i, h),
						Err(_) => Event::Skipped(i),
					};
					tx.send(ev).ok();
				})
			})
		});
		if let Some(load) = load {
			let ready =
				move || model.get_or_init(load).as_ref().ok();
			for _ in 0..GPU_WORKERS {
				let tx = ev_tx.clone();
				let jobs = &queued;
				s.spawn(move || gpu(ready, jobs, tx, progress));
			}
			let (tx, jobs) = (ev_tx.clone(), job_tx.clone());
			s.spawn(move || {
				images.par_iter().for_each(|&i| {
					if hopeless() {
						return;
					}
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
						if hopeless() {
							return;
						}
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
		drop((ev_tx, job_tx));
		collect(entries, records, cache, ev_rx, progress)
	});
	match loaded.into_inner() {
		Some(Err(e)) => Err(e),
		_ => Ok(()),
	}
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
		lossless: d.lossless,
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

/// Takes up to BATCH jobs, or `None` once there are no more to come. One worker
/// at a time, or they would share out the few there are.
fn gather(jobs: &Mutex<Receiver<Job>>) -> Option<Vec<Job>> {
	let jobs = jobs.lock().unwrap();
	let mut batch = Vec::with_capacity(BATCH);
	batch.push(jobs.recv().ok()?);
	let until = Instant::now() + LINGER;
	while batch.len() < BATCH {
		match jobs.recv_deadline(until) {
			Ok(j) => batch.push(j),
			Err(_) => break,
		}
	}
	Some(batch)
}

/// Embeds jobs in fixed-size batches (padding the tail) so the GPU kernels are
/// autotuned once and reused.
fn gpu<'a>(
	ready: impl Fn() -> Option<&'a Dino>,
	jobs: &Mutex<Receiver<Job>>,
	tx: Sender<Event>,
	progress: &Progress,
) {
	while let Some(batch) = gather(jobs) {
		let Some(model) = ready() else {
			// Decoders may be waiting for room before they see that
			// it's hopeless.
			jobs.lock().unwrap().iter().for_each(drop);
			return;
		};
		let mut input = Vec::with_capacity(BATCH * TOKENS * PATCH_LEN);
		for j in &batch {
			input.extend_from_slice(&j.patches);
		}
		input.resize(BATCH * TOKENS * PATCH_LEN, f16::ZERO);
		match model.embed(input, BATCH) {
			Ok(out) => {
				for (j, row) in batch
					.iter()
					.zip(out.as_chunks::<DIM>().0)
				{
					let row = row.to_vec();
					tx.send(Event::Embedded(j.owner, row))
						.ok();
				}
			}
			// Left pending, so nothing is cached and the next run
			// retries.
			Err(e) => {
				progress.note(format!(
					"GPU batch failed: {e:#}"
				));
			}
		}
	}
}

fn collect(
	entries: &[Entry],
	records: &mut [Record],
	cache: &mut Cache,
	events: Receiver<Event>,
	progress: &Progress,
) {
	let mut pending: HashMap<usize, Pending> = HashMap::new();
	let mut dirty = Vec::new();
	let hashed = |i: usize| progress.add(Stage::Hash, 1, entries[i].size);
	let analysed = |i: usize| {
		let stage = match entries[i].kind {
			Kind::Image => Stage::Images,
			Kind::Video => Stage::Videos,
		};
		progress.add(stage, 1, entries[i].size);
	};
	let mut saving = true;
	let mut saved = Instant::now();
	loop {
		if dirty.len() >= FLUSH || saved.elapsed() >= FLUSH_EVERY {
			save(
				entries,
				records,
				cache,
				&mut dirty,
				&mut saving,
				progress,
			);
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
				hashed(i);
				None
			}
			Event::Skipped(i) => {
				hashed(i);
				None
			}
			Event::Failed(i) => {
				records[i].failed = true;
				analysed(i);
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
				analysed(i);
			}
		}
	}
	save(entries, records, cache, &mut dirty, &mut saving, progress);
}

/// Caches the `dirty` records. After a failure (a full disk, say) the run
/// carries on without the cache: its results are still worth showing.
fn save(
	entries: &[Entry],
	records: &mut [Record],
	cache: &mut Cache,
	dirty: &mut Vec<usize>,
	saving: &mut bool,
	progress: &Progress,
) {
	if *saving && let Err(e) = flush(entries, records, cache, dirty) {
		*saving = false;
		progress.note(format!(
			"Cannot save to the cache, carrying on without: {e:#}"
		));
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

	#[test]
	fn saves_long_before_the_end_and_skips_failures() {
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("c.sqlite");
		let mut cache = Cache::open(&path).unwrap();
		let entries = [entry(0), entry(1)];
		let mut records = vec![Record::fresh(1, 1); 2];
		let progress = Progress::default();
		let (tx, rx) = bounded(4);
		tx.send(Event::Hashed(0, [1; 32])).unwrap();
		tx.send(Event::Failed(1)).unwrap();
		thread::scope(|s| {
			s.spawn(|| {
				let (e, r) = (&entries, &mut records);
				collect(e, r, &mut cache, rx, &progress)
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
	fn batches_fill_even_when_frames_trickle_in() {
		let (tx, rx) = bounded(BATCH * 2);
		let job = |owner| Job {
			owner,
			patches: Vec::new(),
		};
		let rx = Mutex::new(rx);
		thread::scope(|s| {
			s.spawn(move || {
				for i in 0..BATCH + 3 {
					thread::sleep(Duration::from_millis(2));
					tx.send(job(i)).unwrap();
				}
			});
			let sizes: Vec<usize> =
				std::iter::from_fn(|| gather(&rx))
					.map(|b| b.len())
					.collect();
			assert_eq!(sizes, [BATCH, 3]);
		});
	}

	#[test]
	fn a_missing_model_ends_the_scan() {
		let dir = tempfile::tempdir().unwrap();
		let mut cache =
			Cache::open(&dir.path().join("c.sqlite")).unwrap();
		// More than the queue holds, so decoders have to wait.
		for i in 0..BATCH * 8 {
			let path = dir.path().join(format!("{i}.png"));
			image::RgbImage::from_fn(32, 32, |x, y| {
				image::Rgb([(x * 8) as u8, (y * 8) as u8, 0])
			})
			.save(path)
			.unwrap();
		}
		let entries =
			crate::scan::walk(&[dir.path().to_owned()]).entries;
		let mut records = vec![Record::fresh(1, 1); entries.len()];
		let opts = Options {
			vaapi: false,
			video_jobs: 1,
			cpu_video_jobs: 0,
			hash_jobs: 1,
		};
		let fail = || anyhow::bail!("no weights");
		let res = run(
			&entries,
			&mut records,
			&mut cache,
			Some(&fail),
			&opts,
			&Progress::default(),
		);
		assert_eq!(res.unwrap_err().to_string(), "no weights");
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
		let progress = Progress::default();
		let (tx, rx) = bounded(n);
		for i in 0..n {
			tx.send(Event::Hashed(i, [1; 32])).unwrap();
		}
		drop(tx);
		let r = &mut records;
		collect(&entries, r, &mut cache, rx, &progress);
		assert_eq!(progress.take_notes().len(), 1);
		assert!(records.iter().all(|r| r.hash.is_some()));
	}
}
