//! Turns hashes and embeddings into duplicate groups.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::os::unix::ffi::OsStrExt;

use anyhow::Result;
use burn_tensor::Device;
use half::f16;
use rayon::prelude::*;
use serde::Serialize;

use crate::cache::{Cache, Record};
use crate::decode::{self, Detail};
use crate::model::DIM;
use crate::progress::{Progress, Stage};
use crate::scan::{Entry, Kind};
use crate::similar;
use crate::video;

/// Ordered strongest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Link {
	/// Byte-identical.
	Exact,
	/// Same picture or footage re-encoded, resized or recompressed.
	Near,
	/// Edited: cropped, filtered, overlaid, trimmed.
	Similar,
}

impl Link {
	pub fn label(self) -> &'static str {
		match self {
			Link::Exact => "exact",
			Link::Near => "near",
			Link::Similar => "similar",
		}
	}
}

#[derive(Clone)]
pub struct Member {
	pub entry: usize,
	/// Link to the group's leader (for the leader, its strongest link).
	pub link: Link,
	pub score: f32,
	pub leader: bool,
	/// Byte-identical copies within the group share a set number.
	pub set: Option<usize>,
}

#[derive(Clone)]
pub struct Group {
	pub kind: Kind,
	/// Loosest link holding the group together.
	pub link: Link,
	/// Suggested keeper first: the best-ranked member, or in similar
	/// groups the leader.
	pub members: Vec<Member>,
}

const NEIGHBOURS: usize = 32;
/// pHash Hamming distance at or below which a match counts as near.
const NEAR_PHASH: u32 = 8;
/// Lowest whitened cosine similarity at which a pHash agreement is trusted.
const PHASH_FLOOR: f32 = 0.45;
/// Fraction of the shorter video's frames that must appear in the other.
const MIN_COVER: f32 = 0.5;
const NEAR_COVER: f32 = 0.8;
/// Largest `decode::difference` between two saves of one picture.
pub const NEAR_DIFF: f32 = 0.25;
/// Largest difference in any pixel between two copies of a video frame's
/// thumbnail.
const NEAR_THUMB: u8 = 16;
/// Cosine between consecutive frames' raw descriptors at or above which
/// nothing has happened in between.
const SAME_SHOT: f32 = 0.98;
/// Picture pairs decoded at a time.
const CHUNK: usize = 128;

/// Seconds by which copies of one video can differ in length.
const ROUNDING: f64 = 0.5;

type Edge = (usize, usize, Link, f32);

/// Whitened cosine thresholds for counting two images, or two video
/// frames, as the same picture.
pub struct Thresholds {
	pub image: f32,
	pub frame: f32,
}

pub fn build(
	entries: &[Entry],
	records: &[Record],
	cache: &Cache,
	device: Option<&Device>,
	t: &Thresholds,
	progress: &Progress,
) -> Result<Vec<Group>> {
	let mut edges = exact_edges(records);
	if let Some(dev) = device {
		edges.extend(image_edges(
			dev, entries, records, cache, t.image, progress,
		)?);
		edges.extend(video_edges(
			dev, entries, records, cache, t.frame, progress,
		)?);
	}
	Ok(components(entries, records, &edges))
}

fn exact_edges(records: &[Record]) -> Vec<Edge> {
	let mut by_hash: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
	for (i, r) in records.iter().enumerate() {
		if let Some(h) = r.hash {
			by_hash.entry(h).or_default().push(i);
		}
	}
	by_hash.values()
		.flat_map(|v| {
			v.windows(2).map(|w| (w[0], w[1], Link::Exact, 1.0))
		})
		.collect()
}

/// Entries of `kind` with embeddings, plus their stacked rows.
fn embedded(
	entries: &[Entry],
	records: &[Record],
	kind: Kind,
) -> (Vec<usize>, Vec<f16>, Vec<u32>) {
	let mut ids = Vec::new();
	let mut vecs = Vec::new();
	let mut owners = Vec::new();
	for (i, r) in records.iter().enumerate() {
		let Some(e) = r.embed.as_ref().filter(|e| !e.is_empty()) else {
			continue;
		};
		if entries[i].kind != kind {
			continue;
		}
		let n = e.len() / DIM;
		owners.extend(std::iter::repeat_n(ids.len() as u32, n));
		ids.push(i);
		vecs.extend_from_slice(e);
	}
	(ids, vecs, owners)
}

/// The similarity at least half of `rows` reach, given the best match of
/// those that have one. For stills, one row each, simply their similarity.
fn typical(sims: &mut [f32], rows: usize) -> f32 {
	sims.sort_by(|a, b| b.total_cmp(a));
	sims.get(rows.div_ceil(2) - 1).copied().unwrap_or(0.0)
}

fn image_edges(
	dev: &Device,
	entries: &[Entry],
	records: &[Record],
	cache: &Cache,
	threshold: f32,
	progress: &Progress,
) -> Result<Vec<Edge>> {
	let (ids, vecs, owners) = embedded(entries, records, Kind::Image);
	let floor = threshold.min(PHASH_FLOOR);
	let hits =
		similar::search(dev, &vecs, &vecs, &owners, NEIGHBOURS, floor)?;
	// Best match per row and other image: animations have several rows.
	let mut rows: HashMap<(usize, u32), f32> = HashMap::new();
	for h in hits {
		let s = rows.entry((h.row, owners[h.col])).or_insert(h.sim);
		*s = s.max(h.sim);
	}
	let mut sims: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
	for ((row, other), sim) in rows {
		let key = (ids[owners[row] as usize], ids[other as usize]);
		sims.entry(key).or_default().push(sim);
	}
	let mut best: HashMap<(usize, usize), f32> = HashMap::new();
	for ((a, b), mut s) in sims {
		let n = records[a].embed.as_ref().map_or(1, |e| e.len() / DIM);
		let sim = typical(&mut s, n);
		let s = best.entry((a.min(b), a.max(b))).or_insert(sim);
		*s = s.max(sim);
	}
	let maybe: Vec<(usize, usize)> = best
		.iter()
		.filter(|&(&(a, b), &sim)| {
			sim >= floor && maybe_near(&records[a], &records[b])
		})
		.map(|(&pair, _)| pair)
		.collect();
	let near = same_picture(entries, records, cache, &maybe, progress)?;
	let maybe: HashSet<(usize, usize)> = maybe.into_iter().collect();
	// Heavy downscales or blur lower the embedding similarity of what is
	// plainly the same picture; an agreeing pHash vouches for those, and
	// matching detail for their being near.
	Ok(best.into_iter()
		.filter_map(|((a, b), sim)| {
			if near.contains(&(a, b)) {
				Some((a, b, Link::Near, sim))
			} else if sim >= threshold || maybe.contains(&(a, b)) {
				Some((a, b, Link::Similar, sim))
			} else {
				None
			}
		})
		.collect())
}

/// Whether two images could be saves of one picture, going by what the
/// records hold. A pHash only sees the rough layout, so forms and letters
/// agree on it; `same_picture` settles those.
fn maybe_near(a: &Record, b: &Record) -> bool {
	let (Some(x), Some(y)) = (a.phash, b.phash) else {
		return false;
	};
	let animated =
		|r: &Record| r.info.as_ref().is_some_and(|i| i.frames > 1);
	let paged = |r: &Record| {
		r.info.as_ref()
			.is_some_and(|i| i.frames != 1 && i.duration <= 0.0)
	};
	(x ^ y).count_ones() <= NEAR_PHASH
		// Blank pictures are alike whatever they were meant to show.
		&& !(a.flat && b.flat)
		&& animated(a) == animated(b)
		&& same_length(a, b, 0.1)
		// Only the first page of several has been looked at.
		&& !paged(a)
		&& !paged(b)
		// Byte-identical files are linked already.
		&& (a.hash.is_none() || a.hash != b.hash)
}

/// The pairs whose pictures, or moments, also agree in detail. Decodes each file again,
/// so the outcome is cached.
fn same_picture(
	entries: &[Entry],
	records: &[Record],
	cache: &Cache,
	pairs: &[(usize, usize)],
	progress: &Progress,
) -> Result<HashSet<(usize, usize)>> {
	let mut near = HashSet::new();
	let mut todo = Vec::new();
	for &(a, b) in pairs {
		let key = pair_key(&entries[a], &entries[b]);
		match cache.diff(&key)? {
			Some(d) if d <= NEAR_DIFF => {
				near.insert((a, b));
			}
			Some(_) => {}
			None => todo.push((a, b, key)),
		}
	}
	if todo.is_empty() {
		return Ok(near);
	}
	// Keeps an image's pairs together, so few are decoded twice.
	let mut parent: Vec<usize> = (0..entries.len()).collect();
	for &(a, b, _) in &todo {
		let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
		parent[ra] = rb;
	}
	todo.sort_by_key(|&(a, b, _)| (find(&mut parent, a), a, b));
	progress.begin(Stage::Compare, todo.len(), todo.len() as u64);
	let mut saving = true;
	for chunk in todo.chunks(CHUNK) {
		let files: HashSet<usize> =
			chunk.iter().flat_map(|&(a, b, _)| [a, b]).collect();
		let details: HashMap<usize, Vec<Detail>> = files
			.into_par_iter()
			.filter_map(|i| {
				let d = details(&entries[i], &records[i]);
				Some((i, d.ok()?))
			})
			.collect();
		let diffs: Vec<Option<f32>> = chunk
			.par_iter()
			.map(|(a, b, _)| {
				let (a, b) = (details.get(a)?, details.get(b)?);
				Some(decode::difference(a, b))
			})
			.collect();
		let mut known = Vec::new();
		for (&(a, b, key), diff) in chunk.iter().zip(diffs) {
			let Some(diff) = diff else {
				continue;
			};
			known.push((key, diff));
			if diff <= NEAR_DIFF {
				near.insert((a, b));
			}
		}
		// Only costs the next run time; saving results reports a
		// broken cache.
		saving = saving && cache.put_diffs(&known).is_ok();
		progress.add(Stage::Compare, chunk.len(), chunk.len() as u64);
	}
	Ok(near)
}

fn details(e: &Entry, r: &Record) -> Result<Vec<Detail>> {
	match (e.kind, &r.info) {
		(Kind::Video, Some(info)) => video::details(&e.path, info),
		_ => decode::details(&e.path),
	}
}

/// Identifies two files as they are now, in either order.
fn pair_key(a: &Entry, b: &Entry) -> [u8; 32] {
	let one = |e: &Entry| {
		let mut h = blake3::Hasher::new();
		h.update(&e.size.to_le_bytes());
		h.update(&e.mtime.to_le_bytes());
		h.update(e.path.as_os_str().as_bytes());
		*h.finalize().as_bytes()
	};
	let mut both = [one(a), one(b)];
	both.sort();
	*blake3::hash(both.as_flattened()).as_bytes()
}

/// `vecs` without rows that barely differ from the last one kept.
fn distinct(vecs: &[f16]) -> Vec<f16> {
	let mut out: Vec<f16> = Vec::new();
	for row in vecs.as_chunks::<DIM>().0 {
		let last = &out[out.len().saturating_sub(DIM)..];
		// Descriptors are unit length.
		let cos: f32 = row
			.iter()
			.zip(last)
			.map(|(a, b)| a.to_f32() * b.to_f32())
			.sum();
		if cos < SAME_SHOT {
			out.extend_from_slice(row);
		}
	}
	out
}

/// Two videos match when most sampled frames of the shorter one have a
/// close frame in the other, which also catches trimmed clips.
fn video_edges(
	dev: &Device,
	entries: &[Entry],
	records: &[Record],
	cache: &Cache,
	threshold: f32,
	progress: &Progress,
) -> Result<Vec<Edge>> {
	let (ids, vecs, owners) = embedded(entries, records, Kind::Video);
	if ids.len() < 2 {
		return Ok(Vec::new());
	}
	// Frames from a handful of films are too uniform to whiten against on
	// their own; images, when present, broaden the basis.
	// Repeats of one static shot would dominate the statistics, and hide
	// what its copies share, so they count once.
	let mut basis = distinct(&vecs);
	basis.extend(embedded(entries, records, Kind::Image).1);
	let hits = similar::search(
		dev, &vecs, &basis, &owners, NEIGHBOURS, threshold,
	)?;
	let mut frames = vec![0u32; ids.len()];
	for &o in &owners {
		frames[o as usize] += 1;
	}
	// Distinct (frame, other video) matches, counted per video pair.
	let mut seen = HashSet::new();
	let mut cover: HashMap<(u32, u32), u32> = HashMap::new();
	for h in &hits {
		let (va, vb) = (owners[h.row], owners[h.col]);
		if seen.insert((h.row, vb)) {
			*cover.entry((va, vb)).or_default() += 1;
		}
	}
	let mut edges = Vec::new();
	// Near so far, but with little moving, so any difference may be too
	// small for a thumbnail.
	let mut still = Vec::new();
	for (&(a, b), &n) in &cover {
		if a > b {
			continue;
		}
		let back = cover.get(&(b, a)).copied().unwrap_or(0);
		let (na, nb) = (frames[a as usize], frames[b as usize]);
		let (ca, cb) = (n as f32 / na as f32, back as f32 / nb as f32);
		let short = if na <= nb { ca } else { cb };
		if short < MIN_COVER || na.min(nb) == 1 && na.max(nb) > 2 {
			continue;
		}
		let (ia, ib) = (ids[a as usize], ids[b as usize]);
		let mut link = Link::Similar;
		if ca >= NEAR_COVER
			&& cb >= NEAR_COVER
			&& same_run(&records[ia], &records[ib])
		{
			let ta = thumbs(entries, records, cache, ia)?;
			let tb = thumbs(entries, records, cache, ib)?;
			if same_footage(&ta, &tb) {
				link = Link::Near;
				if is_static(&ta) || is_static(&tb) {
					still.push((ia.min(ib), ia.max(ib)));
				}
			}
		}
		edges.push((ia, ib, link, short));
	}
	let near = same_picture(entries, records, cache, &still, progress)?;
	let still: HashSet<(usize, usize)> = still.into_iter().collect();
	for (a, b, link, _) in &mut edges {
		let pair = (*a.min(b), *a.max(b));
		if still.contains(&pair) && !near.contains(&pair) {
			*link = Link::Similar;
		}
	}
	Ok(edges)
}

fn thumbs(
	entries: &[Entry],
	records: &[Record],
	cache: &Cache,
	i: usize,
) -> Result<Vec<u8>> {
	if let Some(t) = &records[i].thumbs {
		return Ok(t.clone());
	}
	Ok(cache.thumbs(&entries[i].path)?.unwrap_or_default())
}

/// Whether two videos show the same thing at the same moments. Descriptors
/// can't tell: a fixed camera or a screen recording scores alike whatever
/// happens in it. One differing frame is enough to say no, though a copy at
/// another frame rate can have those too, either side of a cut.
fn same_footage(a: &[u8], b: &[u8]) -> bool {
	let a = a.as_chunks::<{ decode::THUMB_LEN }>().0;
	let b = b.as_chunks::<{ decode::THUMB_LEN }>().0;
	!a.is_empty()
		&& !b.is_empty()
		// Otherwise one stops short, whatever it states.
		&& a.len().abs_diff(b.len()) <= 1
		&& a.iter().zip(b).all(|(a, b)| same_thumb(a, b))
}

fn same_thumb(a: &[u8], b: &[u8]) -> bool {
	a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= NEAR_THUMB)
}

/// Whether at least half of a video's sampled frames look like the next.
fn is_static(thumbs: &[u8]) -> bool {
	let frames = thumbs.as_chunks::<{ decode::THUMB_LEN }>().0;
	let same = frames.windows(2).filter(|w| same_thumb(&w[0], &w[1]));
	same.count() * 2 >= frames.len() - 1
}

/// Whether nothing suggests that one of two videos has more to it: both the
/// length they state and the footage found in them agree. Where either is
/// unknown there is no telling. Files written to a pipe or streamed live state
/// none, and an unfinished download still states all of it.
fn same_run(a: &Record, b: &Record) -> bool {
	let (Some(a), Some(b)) = (&a.info, &b.info) else {
		return false;
	};
	let agree = |a: f64, b: f64| {
		a > 0.0 && b > 0.0 && (a - b).abs() <= ROUNDING
	};
	agree(a.duration, b.duration) && agree(a.footage, b.footage)
}

/// Lengths within 2%, or `slack` seconds.
fn same_length(a: &Record, b: &Record, slack: f64) -> bool {
	let (Some(a), Some(b)) = (&a.info, &b.info) else {
		return false;
	};
	(a.duration - b.duration).abs() <= slack.max(a.duration * 0.02)
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
	while parent[i] != i {
		parent[i] = parent[parent[i]];
		i = parent[i];
	}
	i
}

/// Strongest first.
fn stronger(a: (Link, f32), b: (Link, f32)) -> bool {
	a.0 < b.0 || a.0 == b.0 && a.1 > b.1
}

/// Leader clustering: byte-identical files collapse into one unit, then
/// the best-connected unclaimed unit claims the unclaimed units it matches
/// directly, and so on. Unlike connected components this cannot chain
/// look-alikes (hundreds of screenshots of one desktop) into one group, and
/// every score is relative to the leader. The suggested keeper is the
/// best-ranked member, which need not be the leader.
fn components(
	entries: &[Entry],
	records: &[Record],
	edges: &[Edge],
) -> Vec<Group> {
	let mut parent: Vec<usize> = (0..entries.len()).collect();
	for &(a, b, link, _) in edges {
		if link == Link::Exact {
			let (ra, rb) =
				(find(&mut parent, a), find(&mut parent, b));
			parent[ra] = rb;
		}
	}
	let mut units: HashMap<usize, Vec<usize>> = HashMap::new();
	let mut adj: HashMap<usize, HashMap<usize, (Link, f32)>> =
		HashMap::new();
	for &(a, b, link, score) in edges {
		for i in [a, b] {
			let unit =
				units.entry(find(&mut parent, i)).or_default();
			if !unit.contains(&i) {
				unit.push(i);
			}
		}
		let (ua, ub) = (find(&mut parent, a), find(&mut parent, b));
		if ua == ub {
			continue;
		}
		for (x, y) in [(ua, ub), (ub, ua)] {
			let e = adj
				.entry(x)
				.or_default()
				.entry(y)
				.or_insert((link, score));
			if stronger((link, score), *e) {
				*e = (link, score);
			}
		}
	}
	let by_bulk = |a: &usize, b: &usize| bulk(entries, records, *a, *b);
	for unit in units.values_mut() {
		unit.sort_by(by_bulk);
	}
	let degree = |u: &usize| adj.get(u).map_or(0, |n| n.len());
	let mut order: Vec<usize> = units.keys().copied().collect();
	order.sort_by(|a, b| {
		degree(b)
			.cmp(&degree(a))
			.then(by_bulk(&units[a][0], &units[b][0]))
	});
	let mut claimed = HashSet::new();
	let mut groups = Vec::new();
	for u in order {
		if claimed.contains(&u) {
			continue;
		}
		let near: Vec<(usize, (Link, f32))> = adj
			.get(&u)
			.into_iter()
			.flatten()
			.filter(|(v, _)| !claimed.contains(*v))
			.map(|(&v, &e)| (v, e))
			.collect();
		if near.is_empty() && units[&u].len() < 2 {
			continue;
		}
		claimed.insert(u);
		let own =
			if units[&u].len() > 1 {
				(Link::Exact, 1.0)
			} else {
				near.iter()
					.map(|n| n.1)
					.reduce(|a, b| {
						if stronger(b, a) {
							b
						} else {
							a
						}
					})
					.unwrap()
			};
		let mut sets = 0;
		let mut set_of = |unit: &[usize]| {
			(unit.len() > 1).then(|| {
				sets += 1;
				sets - 1
			})
		};
		let set = set_of(&units[&u]);
		let mut members: Vec<Member> = units[&u]
			.iter()
			.enumerate()
			.map(|(k, &i)| {
				let (link, score) = if k == 0 {
					own
				} else {
					(Link::Exact, 1.0)
				};
				Member {
					entry: i,
					link,
					score,
					leader: k == 0,
					set,
				}
			})
			.collect();
		for (v, (link, score)) in near {
			claimed.insert(v);
			let set = set_of(&units[&v]);
			members.extend(units[&v].iter().map(|&i| Member {
				entry: i,
				link,
				score,
				leader: false,
				set,
			}));
		}
		sort_best_first(entries, records, &mut members);
		let link = members.iter().map(|m| m.link).max().unwrap();
		// Edits can outrank their source (a border adds pixels, a
		// re-save adds bytes), so suggest the leader instead: the file
		// everything else matched, usually the original.
		if link == Link::Similar {
			let lead =
				members.iter().position(|m| m.leader).unwrap();
			let leader = members.remove(lead);
			members.insert(0, leader);
		}
		groups.push(Group {
			kind: entries[members[0].entry].kind,
			link,
			members,
		});
	}
	groups.sort_by(|a, b| {
		(a.link, a.kind as u8)
			.cmp(&(b.link, b.kind as u8))
			.then(reclaimable(entries, b)
				.cmp(&reclaimable(entries, a)))
	});
	groups
}

/// Exact and near groups: everything but the keeper. Otherwise only the
/// redundant byte-identical copies, keeping the best-ranked of each set.
pub fn default_marks(g: &Group) -> Vec<bool> {
	if g.link <= Link::Near {
		return (0..g.members.len()).map(|i| i > 0).collect();
	}
	let mut seen = HashSet::new();
	g.members
		.iter()
		.map(|m| m.set.is_some_and(|s| !seen.insert(s)))
		.collect()
}

/// Bytes freed by keeping only the suggested keeper.
pub fn reclaimable(entries: &[Entry], g: &Group) -> u64 {
	g.members[1..].iter().map(|m| entries[m.entry].size).sum()
}

/// Best first: undamaged, most pixels, lossless, largest file, then by
/// `older`. A JPEG can outweigh the PNG it was made from, so size alone can't
/// tell which copy is the better one. Length doesn't come into it, as only
/// videos that agree on it are near copies.
fn sort_best_first(
	entries: &[Entry],
	records: &[Record],
	members: &mut [Member],
) {
	let key = |m: &Member| {
		let info = records[m.entry].info.clone().unwrap_or_default();
		(
			!info.damaged,
			info.width as u64 * info.height as u64,
			info.lossless,
			entries[m.entry].size,
		)
	};
	members.sort_by(|a, b| {
		key(b).cmp(&key(a))
			.then_with(|| older(entries, a.entry, b.entry))
	});
}

fn older(entries: &[Entry], a: usize, b: usize) -> Ordering {
	let (a, b) = (&entries[a], &entries[b]);
	let len = |e: &Entry| e.path.as_os_str().len();
	a.mtime.cmp(&b.mtime).then(len(a).cmp(&len(b)))
}

/// For choosing a group's leader: undamaged, most pixels, longest, highest
/// bitrate, largest file, then by `older`.
fn bulk(entries: &[Entry], records: &[Record], a: usize, b: usize) -> Ordering {
	let key = |i: usize| {
		let info = records[i].info.clone().unwrap_or_default();
		(
			!info.damaged,
			info.width as u64 * info.height as u64,
			(info.duration * 10.0) as u64,
			info.bitrate,
			entries[i].size,
		)
	};
	key(b).cmp(&key(a)).then_with(|| older(entries, a, b))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::cache::Info;

	fn image(phash: u64) -> Record {
		let info = Info {
			width: 100,
			height: 100,
			frames: 1,
			..Default::default()
		};
		Record {
			phash: Some(phash),
			info: Some(info),
			..Default::default()
		}
	}

	#[test]
	fn animations_are_not_copies_of_stills_or_other_lengths() {
		let still = image(1);
		assert!(maybe_near(&still, &image(3)));
		assert!(!maybe_near(&still, &image(!0)));
		let run = |duration| {
			let mut r = image(1);
			let info = r.info.as_mut().unwrap();
			(info.frames, info.duration) = (20, duration);
			r
		};
		assert!(!maybe_near(&still, &run(2.0)));
		assert!(maybe_near(&run(2.0), &run(2.0)));
		assert!(!maybe_near(&run(2.0), &run(4.0)));
		// Pages of a TIFF, which have no length.
		assert!(!maybe_near(&run(0.0), &run(0.0)));
		assert!(!maybe_near(&still, &run(0.0)));
		// 0 when they can't be counted, whichever file comes first.
		let mut unknown = image(1);
		unknown.info.as_mut().unwrap().frames = 0;
		assert!(!maybe_near(&still, &unknown));
		assert!(!maybe_near(&unknown, &still));
	}

	#[test]
	fn blank_pictures_are_not_copies() {
		let blank = Record {
			flat: true,
			..image(1)
		};
		assert!(!maybe_near(&blank, &blank.clone()));
		assert!(maybe_near(&blank, &image(1)));
	}

	#[test]
	fn a_static_shot_counts_once() {
		let row = |k: usize| {
			let mut r = vec![f16::ZERO; DIM];
			r[k] = f16::ONE;
			r
		};
		let vecs = [row(0), row(0), row(1), row(1), row(0)].concat();
		let want = [row(0), row(1), row(0)].concat();
		assert_eq!(distinct(&vecs), want);
	}

	#[test]
	fn footage_must_agree_all_the_way_through() {
		let a = vec![100; 20 * decode::THUMB_LEN];
		let mut b: Vec<u8> = a.iter().map(|v| v + 3).collect();
		assert!(same_footage(&a, &b));
		// Someone crosses a small part of one frame.
		b[5 * decode::THUMB_LEN + 77] = 180;
		assert!(!same_footage(&a, &b));
		assert!(!same_footage(&[], &[]));
		assert!(is_static(&a));
		let cuts: Vec<u8> = (0..20u8)
			.flat_map(|f| [f % 2 * 90; decode::THUMB_LEN])
			.collect();
		assert!(!is_static(&cuts));
	}

	#[test]
	fn ranks_damaged_files_last() {
		let entry = |path: &str| Entry {
			path: path.into(),
			size: 1,
			mtime: 1,
			kind: Kind::Image,
		};
		let entries = [entry("/big"), entry("/small")];
		let mut records = [image(1), image(1)];
		let big = records[0].info.as_mut().unwrap();
		(big.width, big.damaged) = (900, true);
		let edge = [(0, 1, Link::Near, 1.0)];
		let groups = components(&entries, &records, &edge);
		assert_eq!(groups[0].members[0].entry, 1);
		assert_eq!(default_marks(&groups[0]), [false, true]);
	}

	#[test]
	fn ranks_lossless_above_a_larger_lossy_file() {
		let entry = |path: &str, size| Entry {
			path: path.into(),
			size,
			mtime: 1,
			kind: Kind::Image,
		};
		let entries = [entry("/q40.jpg", 900), entry("/page.png", 100)];
		let mut records = [image(1), image(1)];
		records[1].info.as_mut().unwrap().lossless = true;
		let edge = [(0, 1, Link::Near, 1.0)];
		let kept = |records: &[Record]| {
			let g = components(&entries, records, &edge);
			g[0].members[0].entry
		};
		assert_eq!(kept(&records), 1);
		// More pixels still win.
		records[0].info.as_mut().unwrap().width = 200;
		assert_eq!(kept(&records), 0);
	}

	#[test]
	fn videos_must_agree_on_their_length() {
		let video = |duration, footage| {
			let mut r = image(1);
			let info = r.info.as_mut().unwrap();
			(info.duration, info.footage) = (duration, footage);
			r
		};
		let full = video(90.0, 60.0);
		assert!(same_run(&full, &video(90.1, 60.1)));
		// Less sound, less picture, or nothing known.
		assert!(!same_run(&full, &video(60.0, 60.0)));
		assert!(!same_run(&full, &video(90.0, 57.0)));
		assert!(!same_run(&full, &video(90.0, 0.0)));
		assert!(!same_run(&video(0.0, 60.0), &video(0.0, 60.0)));
		// A file that states more than it holds.
		let frames = |n| vec![100; n * decode::THUMB_LEN];
		assert!(same_footage(&frames(20), &frames(19)));
		assert!(!same_footage(&frames(20), &frames(18)));
	}

	#[test]
	fn marks_only_spare_copies_among_edits() {
		let member = |link, set| Member {
			entry: 0,
			link,
			score: 1.0,
			leader: false,
			set,
		};
		let g = Group {
			kind: Kind::Image,
			link: Link::Similar,
			members: vec![
				member(Link::Exact, Some(0)),
				member(Link::Exact, Some(0)),
				member(Link::Similar, None),
			],
		};
		assert_eq!(default_marks(&g), [false, true, false]);
	}
}
