//! Colours, following the desktop's light or dark setting.

use gpui::{Rgba, Window, WindowAppearance, rgb};

use crate::group::Link;

#[derive(Clone, Copy)]
pub struct Theme {
	pub back: Rgba,
	/// Side bars, cards and buttons.
	pub panel: Rgba,
	pub hover: Rgba,
	pub selected: Rgba,
	pub line: Rgba,
	/// Behind pictures.
	pub mat: Rgba,
	pub text: Rgba,
	pub dim: Rgba,
	pub accent: Rgba,
	pub on_accent: Rgba,
	pub keep: Rgba,
	pub trash: Rgba,
	pub near: Rgba,
	pub similar: Rgba,
}

impl Theme {
	pub fn of(window: &Window) -> Self {
		match window.appearance() {
			WindowAppearance::Light
			| WindowAppearance::VibrantLight => Self::light(),
			_ => Self::dark(),
		}
	}

	fn dark() -> Self {
		Self {
			back: rgb(0x17181c),
			panel: rgb(0x202228),
			hover: rgb(0x2a2d35),
			selected: rgb(0x30405a),
			line: rgb(0x30333c),
			mat: rgb(0x101114),
			text: rgb(0xe6e7ea),
			dim: rgb(0x9a9ea9),
			accent: rgb(0x7db0ff),
			on_accent: rgb(0x0e1a2e),
			keep: rgb(0x7fcf9a),
			trash: rgb(0xff8f8a),
			near: rgb(0xe8c26a),
			similar: rgb(0xc5a5f5),
		}
	}

	fn light() -> Self {
		Self {
			back: rgb(0xffffff),
			panel: rgb(0xf3f4f6),
			hover: rgb(0xe6e8ec),
			selected: rgb(0xd3e3fd),
			line: rgb(0xd9dce2),
			mat: rgb(0xe9ebef),
			text: rgb(0x1c1e22),
			dim: rgb(0x5d6370),
			accent: rgb(0x1f5fbf),
			on_accent: rgb(0xffffff),
			keep: rgb(0x1c7a40),
			trash: rgb(0xb3261e),
			near: rgb(0x855a00),
			similar: rgb(0x6b3fb0),
		}
	}

	pub fn link(&self, link: Link) -> Rgba {
		match link {
			Link::Exact => self.keep,
			Link::Near => self.near,
			Link::Similar => self.similar,
		}
	}
}
