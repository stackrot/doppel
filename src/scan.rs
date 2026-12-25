//! Filesystem walk: finds image and video files under the given roots.

use std::collections::HashSet;
use std::fs::{File, Metadata};
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
	Image,
	Video,
}

const IMAGES: &[&str] = &[
	"jpg", "jpeg", "jpe", "jfif", "png", "webp", "gif", "bmp", "tif",
	"tiff", "heic", "heif", "avif", "jxl",
];
const VIDEOS: &[&str] = &[
	"mp4", "m4v", "mkv", "webm", "mov", "avi", "wmv", "flv", "mpg", "mpeg",
	"ts", "mts", "m2ts", "3gp", "ogv",
];

/// Extensions MPEG transport streams share with TypeScript sources.
const STREAMS: &[&str] = &["ts", "mts", "m2ts"];

/// Whether a file starts with two transport stream packets, each opening
/// with a sync byte. Blu-ray's put a 4-byte timestamp before every packet.
fn transport_stream(path: &Path) -> bool {
	let mut head = [0u8; 197];
	let Ok(mut f) = File::open(path) else {
		return false;
	};
	if f.read_exact(&mut head).is_err() {
		return false;
	}
	[(0, 188), (4, 196)]
		.iter()
		.any(|&(a, b)| head[a] == 0x47 && head[b] == 0x47)
}

fn kind_of(path: &Path) -> Option<Kind> {
	let ext = path.extension()?.to_str()?.to_ascii_lowercase();
	if IMAGES.contains(&ext.as_str()) {
		Some(Kind::Image)
	} else if VIDEOS.contains(&ext.as_str())
		&& (!STREAMS.contains(&ext.as_str()) || transport_stream(path))
	{
		Some(Kind::Video)
	} else {
		None
	}
}

pub struct Entry {
	pub path: PathBuf,
	pub size: u64,
	/// Nanoseconds since the epoch.
	pub mtime: i64,
	pub kind: Kind,
}

impl Entry {
	/// Whether the file on disk is still the one that was scanned.
	pub fn unchanged(&self) -> bool {
		std::fs::symlink_metadata(&self.path).is_ok_and(|md| {
			md.len() == self.size && mtime(&md) == self.mtime
		})
	}
}

fn mtime(md: &Metadata) -> i64 {
	md.mtime() * 1_000_000_000 + md.mtime_nsec()
}

pub struct Walk {
	pub entries: Vec<Entry>,
	/// Paths that could not be read, or roots with nothing in them (an
	/// unmounted drive, say), and why. Files under them may still exist.
	pub missed: Vec<(PathBuf, String)>,
}

/// Walks every root in parallel. Hidden directories (including Trash) are
/// skipped, symlinks are not followed, and hardlinks to an already-seen
/// inode are dropped since removing them frees nothing.
pub fn walk(roots: &[PathBuf]) -> Walk {
	let mut found = Vec::new();
	let mut missed = Vec::new();
	for root in roots {
		let before = found.len();
		let mut miss = |e: &jwalk::Error| {
			let path = e.path().unwrap_or(root).to_path_buf();
			missed.push((path, e.to_string()));
		};
		let walk = jwalk::WalkDir::new(root)
			.skip_hidden(true)
			.follow_links(false);
		for e in walk {
			let e = match e {
				Ok(e) => e,
				Err(e) => {
					miss(&e);
					continue;
				}
			};
			// A directory that cannot be listed is still yielded.
			let unread = e.read_children.as_ref();
			if let Some(e) = unread.and_then(|r| r.error()) {
				miss(e);
			}
			if !e.file_type().is_file() {
				continue;
			}
			let path = e.path();
			if let Some(kind) = kind_of(&path) {
				found.push((path, kind));
			}
		}
		if found.len() == before {
			let why = "no images or videos found".to_owned();
			missed.push((root.clone(), why));
		}
	}
	let stats: Vec<_> = found
		.into_par_iter()
		.map(|(path, kind)| {
			let md = std::fs::symlink_metadata(&path);
			(path, kind, md)
		})
		.collect();
	let mut inodes = HashSet::new();
	let mut entries = Vec::new();
	for (path, kind, md) in stats {
		let md = match md {
			Ok(md) => md,
			Err(e) => {
				missed.push((path, e.to_string()));
				continue;
			}
		};
		if md.len() == 0 || !inodes.insert((md.dev(), md.ino())) {
			continue;
		}
		entries.push(Entry {
			kind,
			size: md.len(),
			mtime: mtime(&md),
			path,
		});
	}
	Walk { entries, missed }
}

#[cfg(test)]
mod tests {
	use super::*;

	fn packets(lead: usize) -> Vec<u8> {
		let mut b = vec![0; 400];
		b[lead] = 0x47;
		b[lead + 188 + lead] = 0x47;
		b
	}

	#[test]
	fn typescript_is_not_video() {
		let dir = tempfile::tempdir().unwrap();
		let write = |name: &str, bytes: &[u8]| {
			let path = dir.path().join(name);
			std::fs::write(&path, bytes).unwrap();
			kind_of(&path)
		};
		let code = "export const x = 1;\n".repeat(20);
		assert_eq!(write("index.d.ts", code.as_bytes()), None);
		assert_eq!(write("a.mts", code.as_bytes()), None);
		assert_eq!(write("short.ts", b"G"), None);
		assert_eq!(write("tv.ts", &packets(0)), Some(Kind::Video));
		assert_eq!(write("disc.m2ts", &packets(4)), Some(Kind::Video));
	}

	#[test]
	fn reports_what_it_could_not_read() {
		let dir = tempfile::tempdir().unwrap();
		let empty = dir.path().join("empty");
		let full = dir.path().join("full");
		std::fs::create_dir(&empty).unwrap();
		std::fs::create_dir(&full).unwrap();
		std::fs::write(full.join("a.jpg"), b"x").unwrap();
		let gone = dir.path().join("gone");
		let w = walk(&[empty.clone(), full, gone.clone()]);
		assert_eq!(w.entries.len(), 1);
		let missed: Vec<_> = w.missed.iter().map(|m| &m.0).collect();
		assert!(missed.contains(&&empty) && missed.contains(&&gone));
	}
}
