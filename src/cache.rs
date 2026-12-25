//! Persistent per-file analysis cache in SQLite, keyed by path and
//! invalidated by size or mtime changes.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use anyhow::Result;
use half::f16;
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

/// Bump when the model or preprocessing changes so stale embeddings are
/// recomputed.
const EMBED_TAG: &str = "dinov2-base/224/255p/gem4/v6";

#[derive(Clone, Debug, Default, Serialize)]
pub struct Info {
	pub width: u32,
	pub height: u32,
	/// As the file states it.
	pub duration: f64,
	/// From a video's first frame to its last, or 0 if unknown.
	pub footage: f64,
	pub codec: String,
	pub bitrate: u64,
	/// Frames or pages in an image file, usually 1. 0 for videos, and for
	/// TIFFs whose pages can't be counted.
	pub frames: u32,
	/// Part of the picture or footage is missing or unreadable.
	pub damaged: bool,
	/// An image stored without loss, going by its format.
	pub lossless: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Record {
	pub size: u64,
	pub mtime: i64,
	pub hash: Option<[u8; 32]>,
	pub phash: Option<u64>,
	pub info: Option<Info>,
	/// One DIM-wide row per image, or per usable frame of an animation or
	/// video. `Some` with
	/// no rows means analysed but nothing usable (e.g. an all-black video).
	pub embed: Option<Vec<f16>>,
	/// An image with next to no detail, which looks like any other.
	pub flat: bool,
	/// Every sampled frame of a video in miniature, back to back. Held
	/// only until the cache has them.
	pub thumbs: Option<Vec<u8>>,
	/// Could not be decoded this run. Not cached, so the next one retries.
	pub failed: bool,
}

impl Record {
	pub fn fresh(size: u64, mtime: i64) -> Self {
		Self {
			size,
			mtime,
			..Default::default()
		}
	}

	pub fn analysed(&self) -> bool {
		self.failed || self.embed.is_some()
	}
}

pub struct Cache {
	conn: Connection,
}

fn key(path: &Path) -> &[u8] {
	path.as_os_str().as_bytes()
}

/// Adds the columns that caches from older versions lack.
fn upgrade(conn: &Connection) -> Result<()> {
	for (name, kind) in [
		("frames", "INTEGER NOT NULL DEFAULT 0"),
		("damaged", "INTEGER NOT NULL DEFAULT 0"),
		("lossless", "INTEGER NOT NULL DEFAULT 0"),
		("footage", "REAL NOT NULL DEFAULT 0"),
		("flat", "INTEGER NOT NULL DEFAULT 0"),
		("thumbs", "BLOB"),
	] {
		if !conn.column_exists(None, "files", name)? {
			conn.execute_batch(&format!(
				"ALTER TABLE files ADD COLUMN {name} {kind}"
			))?;
		}
	}
	Ok(())
}

impl Cache {
	pub fn open(path: &Path) -> Result<Self> {
		if let Some(dir) = path.parent() {
			std::fs::create_dir_all(dir)?;
		}
		let conn = Connection::open(path)?;
		conn.execute_batch(
			"PRAGMA journal_mode = WAL;
			PRAGMA synchronous = NORMAL;
			CREATE TABLE IF NOT EXISTS meta (
				key TEXT PRIMARY KEY, value TEXT NOT NULL);
			CREATE TABLE IF NOT EXISTS files (
				path BLOB PRIMARY KEY,
				size INTEGER NOT NULL,
				mtime INTEGER NOT NULL,
				hash BLOB, phash INTEGER,
				width INTEGER, height INTEGER, duration REAL,
				codec TEXT, bitrate INTEGER,
				embed BLOB,
				frames INTEGER NOT NULL DEFAULT 0,
				damaged INTEGER NOT NULL DEFAULT 0,
				lossless INTEGER NOT NULL DEFAULT 0,
				footage REAL NOT NULL DEFAULT 0,
				flat INTEGER NOT NULL DEFAULT 0,
				thumbs BLOB);
			CREATE TABLE IF NOT EXISTS pairs (
				pair BLOB PRIMARY KEY, diff REAL NOT NULL)
				WITHOUT ROWID;",
		)?;
		upgrade(&conn)?;
		let tag: Option<String> = conn
			.query_row(
				"SELECT value FROM meta WHERE key = 'embed'",
				[],
				|r| r.get(0),
			)
			.optional()?;
		if tag.as_deref() != Some(EMBED_TAG) {
			conn.execute_batch(
				"UPDATE files SET embed = NULL, thumbs = NULL;
				DELETE FROM pairs;",
			)?;
			conn.execute(
				"INSERT OR REPLACE INTO meta VALUES ('embed', ?1)",
				[EMBED_TAG],
			)?;
		}
		Ok(Self { conn })
	}

	/// Rows for files under `roots`, with their embeddings only when
	/// `embeds` is set. Thumbnails are left out; see `thumbs`.
	pub fn load(
		&self,
		roots: &[PathBuf],
		embeds: bool,
	) -> Result<HashMap<PathBuf, Record>> {
		let embed = if embeds { "embed" } else { "NULL" };
		let mut stmt = self.conn.prepare(&format!(
			"SELECT path, size, mtime, hash, phash, width, height,
				duration, codec, bitrate, {embed}, frames,
				damaged, flat, lossless, footage
			FROM files WHERE path = ?1 OR path > ?2 AND path < ?3",
		))?;
		let mut out = HashMap::new();
		for root in roots {
			// Everything below a directory sorts between "dir/" and
			// "dir0", '0' being the byte after '/'.
			let root = key(root);
			let dir = root.strip_suffix(b"/").unwrap_or(root);
			let (from, to) =
				([dir, b"/"].concat(), [dir, b"0"].concat());
			let rows =
				stmt.query_map(params![root, from, to], row)?;
			for r in rows {
				let (path, rec) = r?;
				out.insert(path, rec);
			}
		}
		Ok(out)
	}

	/// Saves rows, keeping the embedding and thumbnails already stored for
	/// a file that is unchanged but was loaded without them.
	pub fn store<'a>(
		&mut self,
		items: impl IntoIterator<Item = (&'a Path, &'a Record)>,
	) -> Result<()> {
		let tx = self.conn.transaction()?;
		{
			let mut stmt = tx.prepare_cached(
				"INSERT INTO files (path, size, mtime, hash, phash,
					width, height, duration, codec, bitrate,
					embed, frames, damaged, flat, thumbs,
					lossless, footage)
				VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10,
					?11, ?12, ?13, ?14, ?15, ?16, ?17)
				ON CONFLICT (path) DO UPDATE SET
					hash = excluded.hash,
					phash = excluded.phash,
					width = excluded.width,
					height = excluded.height,
					duration = excluded.duration,
					codec = excluded.codec,
					bitrate = excluded.bitrate,
					frames = excluded.frames,
					damaged = excluded.damaged,
					lossless = excluded.lossless,
					footage = excluded.footage,
					flat = excluded.flat,
					embed = iif(size = excluded.size
						AND mtime = excluded.mtime,
						ifnull(excluded.embed, embed),
						excluded.embed),
					thumbs = iif(size = excluded.size
						AND mtime = excluded.mtime,
						ifnull(excluded.thumbs, thumbs),
						excluded.thumbs),
					size = excluded.size,
					mtime = excluded.mtime",
			)?;
			for (path, r) in items {
				let info = r.info.as_ref();
				let embed = r.embed.as_ref().map(|e| {
					e.iter().flat_map(|v| {
						v.to_bits().to_le_bytes()
					})
					.collect::<Vec<u8>>()
				});
				stmt.execute(params![
					key(path),
					r.size as i64,
					r.mtime,
					r.hash.as_ref().map(|h| h.as_slice()),
					r.phash.map(|p| p as i64),
					info.map(|i| i.width),
					info.map(|i| i.height),
					info.map(|i| i.duration),
					info.map(|i| i.codec.as_str()),
					info.map(|i| i.bitrate as i64),
					embed,
					info.map_or(0, |i| i.frames),
					info.is_some_and(|i| i.damaged),
					r.flat,
					r.thumbs,
					info.is_some_and(|i| i.lossless),
					info.map_or(0.0, |i| i.footage),
				])?;
			}
		}
		tx.commit()?;
		Ok(())
	}

	/// Drops the rows for files that no longer exist.
	pub fn forget(
		&mut self,
		paths: impl IntoIterator<Item = PathBuf>,
	) -> Result<()> {
		let tx = self.conn.transaction()?;
		{
			let mut stmt = tx
				.prepare("DELETE FROM files WHERE path = ?1")?;
			for path in paths {
				stmt.execute([key(&path)])?;
			}
		}
		tx.commit()?;
		Ok(())
	}

	/// The thumbnails stored for a video.
	pub fn thumbs(&self, path: &Path) -> Result<Option<Vec<u8>>> {
		let mut stmt = self.conn.prepare_cached(
			"SELECT thumbs FROM files WHERE path = ?1",
		)?;
		let row =
			stmt.query_row([key(path)], |r| r.get(0)).optional()?;
		Ok(row.flatten())
	}

	/// A picture comparison stored by `put_diffs`.
	pub fn diff(&self, pair: &[u8; 32]) -> Result<Option<f32>> {
		let mut stmt = self.conn.prepare_cached(
			"SELECT diff FROM pairs WHERE pair = ?1",
		)?;
		Ok(stmt.query_row([pair], |r| r.get(0)).optional()?)
	}

	pub fn put_diffs(&self, diffs: &[([u8; 32], f32)]) -> Result<()> {
		let tx = self.conn.unchecked_transaction()?;
		{
			let mut stmt = tx.prepare(
				"INSERT OR REPLACE INTO pairs VALUES (?1, ?2)",
			)?;
			for (pair, diff) in diffs {
				stmt.execute(params![pair, diff])?;
			}
		}
		tx.commit()?;
		Ok(())
	}
}

fn row(r: &rusqlite::Row) -> rusqlite::Result<(PathBuf, Record)> {
	let path: Vec<u8> = r.get(0)?;
	let hash: Option<Vec<u8>> = r.get(3)?;
	let width: Option<u32> = r.get(5)?;
	let embed: Option<Vec<u8>> = r.get(10)?;
	let info = match width {
		Some(width) => Some(Info {
			width,
			height: r.get(6)?,
			duration: r.get(7)?,
			codec: r.get(8)?,
			bitrate: r.get::<_, i64>(9)? as u64,
			frames: r.get(11)?,
			damaged: r.get(12)?,
			lossless: r.get(14)?,
			footage: r.get(15)?,
		}),
		None => None,
	};
	let rec = Record {
		size: r.get::<_, i64>(1)? as u64,
		mtime: r.get(2)?,
		hash: hash.and_then(|h| h.try_into().ok()),
		phash: r.get::<_, Option<i64>>(4)?.map(|p| p as u64),
		info,
		embed: embed.map(|b| {
			b.as_chunks::<2>()
				.0
				.iter()
				.map(|v| f16::from_le_bytes(*v))
				.collect()
		}),
		flat: r.get(13)?,
		thumbs: None,
		failed: false,
	};
	Ok((PathBuf::from(OsStr::from_bytes(&path)), rec))
}

#[cfg(test)]
mod tests {
	use super::*;

	fn record(mtime: i64) -> Record {
		Record {
			embed: Some(vec![f16::ONE; 4]),
			thumbs: Some(vec![7; 3]),
			..Record::fresh(10, mtime)
		}
	}

	#[test]
	fn loads_only_the_roots_and_keeps_embeddings() {
		let dir = tempfile::tempdir().unwrap();
		let mut c = Cache::open(&dir.path().join("c.sqlite")).unwrap();
		let paths = ["/a/x.jpg", "/a/b/y.jpg", "/a-b/z.jpg", "/ab.jpg"];
		let rec = record(1);
		c.store(paths.map(|p| (Path::new(p), &rec))).unwrap();
		let root = [PathBuf::from("/a")];
		let rows = c.load(&root, false).unwrap();
		assert_eq!(rows.len(), 2);
		assert_eq!(
			c.load(&[PathBuf::from("/")], true).unwrap().len(),
			4
		);

		// As an --exact run would: a new hash, no embedding to hand.
		let x = Path::new(paths[0]);
		let mut seen = rows[x].clone();
		assert!(seen.embed.is_none());
		seen.hash = Some([1; 32]);
		c.store([(x, &seen)]).unwrap();
		let back = &c.load(&root, true).unwrap()[x];
		assert_eq!(back.hash, Some([1; 32]));
		assert_eq!(back.embed, rec.embed);
		assert_eq!(c.thumbs(x).unwrap(), rec.thumbs);

		// A changed file's old embedding must not survive.
		c.store([(x, &Record::fresh(10, 2))]).unwrap();
		assert!(c.load(&root, true).unwrap()[x].embed.is_none());
		assert_eq!(c.thumbs(x).unwrap(), None);
	}

	#[test]
	fn upgrades_an_older_cache() {
		let dir = tempfile::tempdir().unwrap();
		let path = dir.path().join("c.sqlite");
		Connection::open(&path)
			.unwrap()
			.execute_batch(
				"CREATE TABLE files (
					path BLOB PRIMARY KEY, size INTEGER NOT NULL,
					mtime INTEGER NOT NULL, hash BLOB,
					phash INTEGER, width INTEGER, height INTEGER,
					duration REAL, codec TEXT, bitrate INTEGER,
					embed BLOB,
					failed INTEGER NOT NULL DEFAULT 0);
				INSERT INTO files (path, size, mtime, hash, failed)
				VALUES (CAST('/a/x' AS BLOB), 1, 1, zeroblob(32), 1);",
			)
			.unwrap();
		let mut c = Cache::open(&path).unwrap();
		let rows = c.load(&[PathBuf::from("/a")], true).unwrap();
		let old = &rows[Path::new("/a/x")];
		assert!(old.hash.is_some() && !old.analysed());
		c.store([(Path::new("/a/y"), &record(1))]).unwrap();
	}
}
