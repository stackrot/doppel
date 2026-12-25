//! What to keep and what to move to the Trash.

use std::sync::Arc;

use crate::format::{bytes, count};
use crate::group::{Group, default_marks};
use crate::library::Found;
use crate::scan::Entry;

/// The groups still to be settled. Cheap to clone, so that moving files can
/// work on a copy while the window goes on showing the original.
#[derive(Clone)]
pub struct Review {
	pub found: Arc<Found>,
	pub groups: Vec<Group>,
	/// Per group, per member: marked for the Trash.
	pub marks: Vec<Vec<bool>>,
	pub freed: u64,
}

impl Review {
	pub fn new(found: Found, groups: Vec<Group>) -> Self {
		Self {
			found: Arc::new(found),
			marks: groups.iter().map(default_marks).collect(),
			groups,
			freed: 0,
		}
	}

	pub fn entry(&self, i: usize) -> &Entry {
		&self.found.entries[i]
	}

	/// The files marked in one group, and their size.
	pub fn marked(&self, g: usize) -> (usize, u64) {
		let marks = self.groups[g].members.iter().zip(&self.marks[g]);
		marks.filter(|(_, on)| **on).fold(
			(0, 0),
			|(n, size), (m, _)| {
				(n + 1, size + self.entry(m.entry).size)
			},
		)
	}

	pub fn all_marked(&self) -> (usize, u64) {
		(0..self.groups.len())
			.map(|g| self.marked(g))
			.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
	}

	pub fn toggle(&mut self, g: usize, m: usize) {
		self.marks[g][m] ^= true;
	}

	pub fn keep_best(&mut self, g: usize) {
		let n = self.marks[g].len();
		self.marks[g] = (0..n).map(|i| i > 0).collect();
	}

	pub fn keep_all(&mut self, g: usize) {
		self.marks[g].fill(false);
	}

	/// Whether member `m` of group `g` can go: a file that stays must be
	/// as it was scanned, and an identical one if any was to stay.
	fn spare(&self, g: usize, m: usize) -> bool {
		let members = &self.groups[g].members;
		let set = members[m].set;
		let stays = |same: bool| {
			members.iter().zip(&self.marks[g]).filter(
				move |(o, on)| !**on && (!same || o.set == set),
			)
		};
		let same = set.is_some() && stays(true).next().is_some();
		stays(same).any(|(o, _)| self.entry(o.entry).unchanged())
	}

	/// Moves the marked members of `groups` to the Trash and says how it
	/// went. Skips any group where every copy is marked, so at least one
	/// always survives, any file whose kept copy is gone, and any that has
	/// changed since the scan.
	pub fn trash(&mut self, groups: &[usize]) -> String {
		let (mut moved, mut skipped, mut failed) = (0, 0, 0);
		let (mut lost, mut changed) = (0, 0);
		for &g in groups {
			if self.marks[g].iter().all(|&m| m) {
				skipped += 1;
				continue;
			}
			let spare: Vec<bool> = (0..self.marks[g].len())
				.map(|m| self.marks[g][m] && self.spare(g, m))
				.collect();
			let mut keep = Vec::new();
			let mut marks = Vec::new();
			let members =
				std::mem::take(&mut self.groups[g].members);
			let on = self.marks[g].iter().zip(spare);
			for (m, (on, spare)) in members.into_iter().zip(on) {
				let e = &self.found.entries[m.entry];
				if *on && !spare {
					lost += 1;
				} else if *on && !e.unchanged() {
					changed += 1;
				} else if *on && trash::delete(&e.path).is_ok()
				{
					moved += 1;
					self.freed += e.size;
					continue;
				} else {
					failed += *on as usize;
				}
				marks.push(*on);
				keep.push(m);
			}
			self.groups[g].members = keep;
			self.marks[g] = marks;
		}
		self.drop_settled();
		let mut said =
			format!("Moved {} to the Trash", count(moved, "file"));
		let mut add = |n: usize, noun: &str, why: &str| {
			if n > 0 {
				said += &format!(", {} {why}", count(n, noun));
			}
		};
		add(skipped, "group", "skipped with every file marked");
		add(lost, "file", "left whose kept copy has changed or gone");
		add(changed, "file", "left that changed since the scan");
		add(failed, "file", "could not be moved");
		said
	}

	/// Drops the groups with nothing left to compare.
	fn drop_settled(&mut self) {
		let mut left = self.groups.iter().map(|g| g.members.len() > 1);
		self.marks.retain(|_| left.next().unwrap());
		self.groups.retain(|g| g.members.len() > 1);
	}

	/// "12 files, 3.4 MiB"
	pub fn sum((n, size): (usize, u64)) -> String {
		format!("{}, {}", count(n, "file"), bytes(size))
	}
}

#[cfg(test)]
pub mod tests {
	use super::*;
	use crate::cache::Record;
	use crate::group::{Link, Member};
	use crate::scan::Kind;
	use std::path::Path;

	pub fn group(entries: std::ops::Range<usize>) -> Group {
		let first = entries.start;
		let members = entries.map(|entry| Member {
			entry,
			link: Link::Near,
			score: 1.0,
			leader: entry == first,
			set: None,
		});
		Group {
			kind: Kind::Image,
			link: Link::Near,
			members: members.collect(),
		}
	}

	fn scanned(dir: &Path) -> Vec<Entry> {
		let mut e = crate::scan::walk(&[dir.to_path_buf()]).entries;
		e.sort_by(|a, b| a.path.cmp(&b.path));
		e
	}

	fn review(entries: Vec<Entry>, groups: Vec<Group>) -> Review {
		let found = Found {
			records: vec![Record::fresh(1, 0); entries.len()],
			entries,
		};
		Review::new(found, groups)
	}

	#[test]
	fn an_edit_does_not_stand_in_for_the_original() {
		let dir = tempfile::tempdir().unwrap();
		for name in ["a.jpg", "b.jpg", "crop.jpg"] {
			std::fs::write(dir.path().join(name), "x").unwrap();
		}
		let mut g = group(0..3);
		g.link = Link::Similar;
		(g.members[0].set, g.members[1].set) = (Some(0), Some(0));
		let mut r = review(scanned(dir.path()), vec![g]);
		assert_eq!(r.marks[0], [false, true, false]);
		assert!(r.spare(0, 1));
		std::fs::remove_file(&r.entry(0).path).unwrap();
		r.trash(&[0]);
		assert!(r.entry(1).path.exists());
	}

	#[test]
	fn never_trashes_the_last_copy() {
		let dir = tempfile::tempdir().unwrap();
		for name in ["a.jpg", "b.jpg"] {
			std::fs::write(dir.path().join(name), "same").unwrap();
		}
		let mut r = review(scanned(dir.path()), vec![group(0..2)]);
		assert!(r.spare(0, 1));
		let kept = r.entry(0).path.clone();
		std::fs::remove_file(&kept).unwrap();
		assert!(!r.spare(0, 1));
		r.trash(&[0]);
		assert!(r.entry(1).path.exists());
		assert_eq!(r.groups[0].members.len(), 2);

		// The kept file is back, but the marked one is now another.
		std::fs::write(&kept, "same").unwrap();
		let mut r = review(scanned(dir.path()), vec![group(0..2)]);
		std::fs::write(&r.entry(1).path, "different").unwrap();
		r.trash(&[0]);
		assert!(r.entry(1).path.exists());
	}

	#[test]
	fn leaves_a_group_with_every_file_marked() {
		let dir = tempfile::tempdir().unwrap();
		for name in ["a.jpg", "b.jpg"] {
			std::fs::write(dir.path().join(name), "same").unwrap();
		}
		let mut r = review(scanned(dir.path()), vec![group(0..2)]);
		r.toggle(0, 0);
		let said = r.trash(&[0]);
		assert!(said.contains("1 group skipped"), "{said}");
		assert!(r.entry(0).path.exists() && r.entry(1).path.exists());
	}

	#[test]
	fn settled_groups_go_with_their_marks() {
		let mut r = review(Vec::new(), vec![group(0..1), group(1..3)]);
		r.drop_settled();
		assert_eq!(r.groups.len(), 1);
		assert_eq!(r.marks, [[false, true]]);
	}
}
