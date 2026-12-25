//! The few controls the window is built from.

use gpui::{
	Div, ElementId, Rgba, ScrollHandle, SharedString, Stateful, div,
	prelude::*, px, relative,
};

use super::theme::Theme;

/// A button, with the key that does the same shown on it.
pub fn button(
	id: impl Into<ElementId>,
	label: impl Into<SharedString>,
	key: &'static str,
	t: &Theme,
) -> Stateful<Div> {
	let hover = t.hover;
	base(id, label, key, t.dim)
		.bg(t.panel)
		.border_color(t.line)
		.text_color(t.text)
		.hover(move |s| s.bg(hover))
}

/// The one action a screen is about.
pub fn primary(
	id: impl Into<ElementId>,
	label: impl Into<SharedString>,
	key: &'static str,
	t: &Theme,
) -> Stateful<Div> {
	base(id, label, key, t.on_accent)
		.bg(t.accent)
		.border_color(t.accent)
		.text_color(t.on_accent)
		.hover(|s| s.opacity(0.9))
}

fn base(
	id: impl Into<ElementId>,
	label: impl Into<SharedString>,
	key: &'static str,
	hint: Rgba,
) -> Stateful<Div> {
	div().id(id)
		.flex()
		.flex_none()
		.items_center()
		.gap_2()
		.h(px(30.0))
		.px_3()
		.border_1()
		.rounded_md()
		.cursor_pointer()
		.whitespace_nowrap()
		.child(label.into())
		.when(!key.is_empty(), |b| {
			b.child(div().text_xs().text_color(hint).child(key))
		})
}

/// A bar filled to `fraction`.
pub fn meter(fraction: f32, t: &Theme) -> Div {
	div().h(px(6.0))
		.w_full()
		.rounded_full()
		.bg(t.hover)
		.overflow_hidden()
		.child(div()
			.h_full()
			.w(relative(fraction))
			.rounded_full()
			.bg(t.accent))
}

/// A small coloured label.
pub fn tag(label: impl Into<SharedString>, colour: Rgba) -> Div {
	div().flex_none()
		.text_xs()
		.text_color(colour)
		.child(label.into())
}

/// Where a list is scrolled to, drawn over its right edge. The parent must be
/// `relative`.
pub fn scroll_mark(handle: &ScrollHandle, t: &Theme) -> Option<Div> {
	let seen = handle.bounds().size.height;
	let hidden = handle.max_offset().y;
	if seen <= px(0.0) || hidden <= px(0.0) {
		return None;
	}
	let (top, height) = mark(
		f32::from(seen),
		f32::from(hidden),
		f32::from(-handle.offset().y),
	);
	Some(div()
		.absolute()
		.top(px(top))
		.right(px(2.0))
		.w(px(4.0))
		.h(px(height))
		.rounded_full()
		.bg(t.dim)
		.opacity(0.5))
}

/// The top and height of a scroll mark, never too short to see.
fn mark(seen: f32, hidden: f32, scrolled: f32) -> (f32, f32) {
	let height = (seen * seen / (seen + hidden)).max(24.0).min(seen);
	let share = (scrolled / hidden).clamp(0.0, 1.0);
	(share * (seen - height), height)
}

#[cfg(test)]
mod tests {
	use super::mark;

	#[test]
	fn marks_stay_inside_and_visible() {
		assert_eq!(mark(100.0, 100.0, 0.0), (0.0, 50.0));
		assert_eq!(mark(100.0, 100.0, 100.0), (50.0, 50.0));
		assert_eq!(mark(100.0, 99_900.0, 99_900.0), (76.0, 24.0));
	}
}
