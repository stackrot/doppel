//! Loads pictures and video stills in the background, a few at a time, and
//! keeps the latest.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use gpui::{AppContext, Context, RenderImage, Window};
use image::{DynamicImage, Frame};

use crate::cache::Info;
use crate::decode;
use crate::review::Review;
use crate::scan::Kind;
use crate::video;

use super::review::ReviewView;

/// Loads running at once.
const LOADERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Size {
	/// For the list of groups.
	Thumb,
	/// For comparing.
	Full,
}

impl Size {
	/// Pixels to decode at least, on the short side, and then to keep at
	/// most, on the long one.
	fn pixels(self) -> (u32, u32) {
		match self {
			Size::Thumb => (96, 192),
			Size::Full => (720, 1600),
		}
	}

	/// How many to keep.
	pub const fn room(self) -> usize {
		match self {
			Size::Thumb => 400,
			Size::Full => 32,
		}
	}
}

/// An entry's picture at one size.
pub type Key = (usize, Size);

pub enum Slot {
	Loading,
	Ready(Arc<RenderImage>),
	Failed,
}

#[derive(Default)]
pub struct Previews {
	slots: HashMap<Key, Slot>,
	/// Ready ones, oldest first.
	order: VecDeque<Key>,
	loading: usize,
}

impl Previews {
	pub fn get(&self, key: Key) -> &Slot {
		self.slots.get(&key).unwrap_or(&Slot::Loading)
	}

	/// Starts on the first of `wanted` that aren't here yet, as far as
	/// there are loaders free. Each finished load draws the window again,
	/// which asks for the rest.
	pub fn want(
		&mut self,
		wanted: &[Key],
		review: &Review,
		window: &Window,
		cx: &mut Context<ReviewView>,
	) {
		for &key in wanted {
			if self.loading >= LOADERS {
				return;
			}
			if self.slots.contains_key(&key) {
				continue;
			}
			self.slots.insert(key, Slot::Loading);
			self.loading += 1;
			let (entry, size) = key;
			let e = review.entry(entry);
			let (path, kind) = (e.path.clone(), e.kind);
			let info = review.found.records[entry].info.clone();
			let load = cx.background_spawn(async move {
				load(&path, kind, info, size)
			});
			cx.spawn_in(window, async move |view, cx| {
				let img = load.await.ok();
				view.update_in(cx, |view, window, cx| {
					view.previews
						.done(key, img, window, cx);
					cx.notify();
				})
				.ok();
			})
			.detach();
		}
	}

	fn done(
		&mut self,
		key: Key,
		img: Option<RenderImage>,
		window: &mut Window,
		cx: &mut Context<ReviewView>,
	) {
		self.loading -= 1;
		let Some(img) = img else {
			self.slots.insert(key, Slot::Failed);
			return;
		};
		self.slots.insert(key, Slot::Ready(Arc::new(img)));
		self.order.push_back(key);
		if let Some(old) = oldest_over(&self.order, key.1) {
			self.order.retain(|k| *k != old);
			if let Some(Slot::Ready(i)) = self.slots.remove(&old) {
				cx.drop_image(i, Some(window));
			}
		}
	}
}

/// The oldest of one size, once there are more than it has room for.
fn oldest_over(order: &VecDeque<Key>, size: Size) -> Option<Key> {
	let mut same = order.iter().filter(|k| k.1 == size);
	let oldest = same.next().copied();
	oldest.filter(|_| same.count() >= size.room())
}

fn load(
	path: &Path,
	kind: Kind,
	info: Option<Info>,
	size: Size,
) -> Result<RenderImage> {
	let (short, long) = size.pixels();
	let img = match (kind, &info) {
		(Kind::Video, Some(info)) => video::still(path, info)?,
		_ => decode::preview(path, short)?,
	};
	let img = if img.width().max(img.height()) > long {
		img.thumbnail(long, long)
	} else {
		img
	};
	Ok(upload(img))
}

/// GPUI takes its pixels as BGRA.
fn upload(img: DynamicImage) -> RenderImage {
	let mut px = img.into_rgba8();
	for p in px.pixels_mut() {
		p.0.swap(0, 2);
	}
	RenderImage::new(vec![Frame::new(px)])
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn makes_room_for_one_size_at_a_time() {
		let room = Size::Full.room();
		let mut order: VecDeque<Key> =
			(0..room).map(|i| (i, Size::Full)).collect();
		order.push_front((900, Size::Thumb));
		assert_eq!(oldest_over(&order, Size::Full), None);
		order.push_back((901, Size::Full));
		let old = oldest_over(&order, Size::Full);
		assert_eq!(old, Some((0, Size::Full)));
		assert_eq!(oldest_over(&order, Size::Thumb), None);
	}
}
