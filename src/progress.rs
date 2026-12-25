//! How far a scan has got. The scan's threads write to it, and whatever is
//! showing it reads it when it likes.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
	Download,
	Hash,
	Images,
	Videos,
	Compare,
}

impl Stage {
	pub const ALL: [Stage; 5] = [
		Stage::Download,
		Stage::Hash,
		Stage::Images,
		Stage::Videos,
		Stage::Compare,
	];

	pub fn label(self) -> &'static str {
		match self {
			Stage::Download => "Downloading the model",
			Stage::Hash => "Hashing files",
			Stage::Images => "Reading images",
			Stage::Videos => "Reading videos",
			Stage::Compare => "Comparing pictures",
		}
	}
}

/// How long a stage runs, and how much of it is done, before an estimate is
/// worth giving.
const SETTLE: Duration = Duration::from_secs(4);
const SHARE: f32 = 0.02;

#[derive(Default)]
struct Counter {
	files: AtomicUsize,
	of_files: AtomicUsize,
	/// Bytes, or files again where size says nothing about the work.
	work: AtomicU64,
	of_work: AtomicU64,
	started: Mutex<Option<Instant>>,
}

/// One stage as it stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tally {
	pub stage: Stage,
	pub files: usize,
	pub of_files: usize,
	/// How much of the work is done, from 0 to 1.
	pub fraction: f32,
	pub left: Option<Duration>,
}

#[derive(Default)]
pub struct Progress {
	counters: [Counter; Stage::ALL.len()],
	notes: Mutex<Vec<String>>,
}

impl Progress {
	/// Starts a stage of `files` files, `work` bytes in all.
	pub fn begin(&self, stage: Stage, files: usize, work: u64) {
		let c = &self.counters[stage as usize];
		c.files.store(0, Relaxed);
		c.work.store(0, Relaxed);
		c.of_work.store(work, Relaxed);
		c.of_files.store(files, Relaxed);
		*c.started.lock().unwrap() = Some(Instant::now());
	}

	pub fn add(&self, stage: Stage, files: usize, work: u64) {
		let c = &self.counters[stage as usize];
		c.files.fetch_add(files, Relaxed);
		c.work.fetch_add(work, Relaxed);
	}

	/// Something the user should hear about that didn't stop the scan.
	pub fn note(&self, text: String) {
		self.notes.lock().unwrap().push(text);
	}

	pub fn take_notes(&self) -> Vec<String> {
		std::mem::take(&mut self.notes.lock().unwrap())
	}

	/// The stages with anything to do.
	pub fn tallies(&self) -> Vec<Tally> {
		Stage::ALL
			.into_iter()
			.filter_map(|stage| self.tally(stage))
			.collect()
	}

	fn tally(&self, stage: Stage) -> Option<Tally> {
		let c = &self.counters[stage as usize];
		let of_files = c.of_files.load(Relaxed);
		if of_files == 0 {
			return None;
		}
		let done = c.work.load(Relaxed) as f32;
		let all = c.of_work.load(Relaxed).max(1) as f32;
		let fraction = (done / all).clamp(0.0, 1.0);
		let started = *c.started.lock().unwrap();
		Some(Tally {
			stage,
			files: c.files.load(Relaxed),
			of_files,
			fraction,
			left: left(started?.elapsed(), fraction),
		})
	}
}

fn left(spent: Duration, fraction: f32) -> Option<Duration> {
	if spent < SETTLE || fraction < SHARE || fraction >= 1.0 {
		return None;
	}
	Some(spent.mul_f32((1.0 - fraction) / fraction))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn only_stages_with_work_are_shown() {
		let p = Progress::default();
		p.begin(Stage::Hash, 0, 0);
		p.begin(Stage::Videos, 2, 100);
		p.add(Stage::Videos, 1, 75);
		let t = p.tallies();
		assert_eq!(t.len(), 1);
		assert_eq!((t[0].files, t[0].of_files), (1, 2));
		assert_eq!(t[0].fraction, 0.75);
	}

	#[test]
	fn estimates_from_the_work_done() {
		let spent = Duration::from_secs(30);
		let left = |f| super::left(spent, f).map(|d| d.as_secs());
		assert_eq!(left(0.75), Some(10));
		assert_eq!(left(0.0), None);
		assert_eq!(left(0.001), None);
		assert_eq!(left(1.0), None);
		assert_eq!(super::left(Duration::from_secs(1), 0.5), None);
	}
}
