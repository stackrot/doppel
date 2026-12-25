//! The review screen: a list of groups, the selected file next to the best
//! one, and the group's files below.

use std::cmp::Ordering;
use std::ops::Range;

use gpui::{
	AnyElement, Context, EventEmitter, FocusHandle, FontWeight,
	IntoElement, KeyDownEvent, ObjectFit, Render, ScrollHandle,
	ScrollStrategy, SharedString, UniformListScrollHandle, Window, div,
	img, prelude::*, px, uniform_list,
};

use crate::cache::Info;
use crate::format;
use crate::group::{Link, reclaimable};
use crate::review::Review;
use crate::scan::Kind;

use super::preview::{Key, Previews, Size, Slot};
use super::theme::Theme;
use super::widgets::{button, primary, scroll_mark, tag};

/// Members of the next group loaded ahead.
const NEXT: usize = 4;
const GROUP_ROW: f32 = 60.0;
const FILE_ROW: f32 = 34.0;
/// Files shown before the table scrolls.
const FILES: usize = 7;

/// Emitted when the user is finished with these results.
pub struct Done;

impl EventEmitter<Done> for ReviewView {}

/// What the user is asked to confirm: moving the marked files of these
/// groups.
struct Prompt {
	groups: Vec<usize>,
	text: SharedString,
}

pub struct ReviewView {
	review: Review,
	pub previews: Previews,
	group: usize,
	member: usize,
	/// Files are being moved, so nothing may change meanwhile.
	busy: bool,
	prompt: Option<Prompt>,
	status: SharedString,
	/// What went wrong during the scan.
	notes: Vec<SharedString>,
	show_notes: bool,
	focus: FocusHandle,
	group_list: UniformListScrollHandle,
	file_list: UniformListScrollHandle,
}

impl ReviewView {
	pub fn new(
		review: Review,
		notes: Vec<String>,
		window: &mut Window,
		cx: &mut Context<Self>,
	) -> Self {
		let focus = cx.focus_handle();
		focus.focus(window, cx);
		Self {
			show_notes: review.groups.is_empty(),
			review,
			previews: Previews::default(),
			group: 0,
			member: 1,
			busy: false,
			prompt: None,
			status: SharedString::default(),
			notes: notes.into_iter().map(Into::into).collect(),
			focus,
			group_list: UniformListScrollHandle::new(),
			file_list: UniformListScrollHandle::new(),
		}
	}

	fn select_group(&mut self, g: usize) {
		self.group = g.min(self.review.groups.len().saturating_sub(1));
		self.group_list
			.scroll_to_item(self.group, ScrollStrategy::Nearest);
		// The best file is on show whichever is selected.
		self.select_member(1);
	}

	fn select_member(&mut self, m: usize) {
		let Some(group) = self.review.groups.get(self.group) else {
			return;
		};
		self.member = m.min(group.members.len() - 1);
		self.file_list
			.scroll_to_item(self.member, ScrollStrategy::Nearest);
	}

	fn key(
		&mut self,
		e: &KeyDownEvent,
		window: &mut Window,
		cx: &mut Context<Self>,
	) {
		let mods = e.keystroke.modifiers;
		if mods.control || mods.alt || mods.platform {
			return;
		}
		let key = e.keystroke.key.as_str();
		cx.notify();
		if self.prompt.is_some() {
			match key {
				"enter" | "y" => self.confirm(window, cx),
				"escape" | "n" => self.prompt = None,
				_ => {}
			}
			return;
		}
		self.hush();
		if key == "escape" {
			self.show_notes = false;
		}
		if self.review.groups.is_empty() {
			return;
		}
		let (g, m) = (self.group, self.member);
		match key {
			"down" | "j" => self.select_member(m + 1),
			"up" | "k" => self.select_member(m.saturating_sub(1)),
			"tab" if mods.shift => {
				self.select_group(g.saturating_sub(1))
			}
			"right" | "l" | "tab" => self.select_group(g + 1),
			"left" | "h" => self.select_group(g.saturating_sub(1)),
			"pagedown" => self.select_group(g + 10),
			"pageup" => self.select_group(g.saturating_sub(10)),
			"home" => self.select_group(0),
			"end" => self.select_group(usize::MAX),
			"o" | "enter" => self.open(m, cx),
			"space" => self.toggle(m),
			"a" => self.keep_best(),
			"u" => self.keep_all(),
			"t" if mods.shift => self.ask_all(),
			"t" => self.ask(vec![g]),
			_ => {}
		}
	}

	/// Takes down the last message once something else is done.
	fn hush(&mut self) {
		if !self.busy {
			self.status = SharedString::default();
		}
	}

	fn toggle(&mut self, m: usize) {
		if !self.busy {
			self.review.toggle(self.group, m);
		}
	}

	fn keep_best(&mut self) {
		if !self.busy {
			self.review.keep_best(self.group);
		}
	}

	fn keep_all(&mut self) {
		if !self.busy {
			self.review.keep_all(self.group);
		}
	}

	fn open(&self, m: usize, cx: &mut Context<Self>) {
		let entry = self.review.groups[self.group].members[m].entry;
		cx.open_with_system(&self.review.entry(entry).path);
	}

	fn ask_all(&mut self) {
		self.ask((0..self.review.groups.len()).collect());
	}

	fn ask(&mut self, groups: Vec<usize>) {
		if self.busy {
			return;
		}
		let (n, size) = groups
			.iter()
			.map(|&g| self.review.marked(g))
			.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
		if n == 0 {
			self.status = "Nothing is marked for the Trash".into();
			return;
		}
		let text = format!(
			"Move {} ({}) to the Trash?",
			format::count(n, "file"),
			format::bytes(size)
		);
		self.prompt = Some(Prompt {
			groups,
			text: text.into(),
		});
	}

	fn confirm(&mut self, window: &mut Window, cx: &mut Context<Self>) {
		let Some(prompt) = self.prompt.take() else {
			return;
		};
		self.busy = true;
		self.status = "Moving files to the Trash…".into();
		let mut review = self.review.clone();
		let work = cx.background_spawn(async move {
			let said = review.trash(&prompt.groups);
			(review, said)
		});
		cx.spawn_in(window, async move |this, cx| {
			let (review, said) = work.await;
			this.update(cx, |this, cx| {
				this.review = review;
				this.status = said.into();
				this.busy = false;
				this.select_group(this.group);
				cx.notify();
			})
			.ok();
		})
		.detach();
		cx.notify();
	}

	/// Pictures to have ready, most urgent first: the two on show, the
	/// selected file's neighbours, then the start of the next group.
	fn wanted(&self) -> Vec<Key> {
		let groups = &self.review.groups;
		let Some(group) = groups.get(self.group) else {
			return Vec::new();
		};
		let next = groups.get(self.group + 1);
		nearest(group.members.len(), self.member)
			.into_iter()
			.take(Size::Full.room() - NEXT)
			.map(|i| &group.members[i])
			.chain(next
				.into_iter()
				.flat_map(|n| &n.members)
				.take(NEXT))
			.map(|m| (m.entry, Size::Full))
			.collect()
	}

	fn header(
		&self,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let groups = self.review.groups.len();
		let marked = self.review.all_marked();
		let notes = self.notes.len();
		div().flex()
			.flex_none()
			.items_center()
			.gap_3()
			.h(px(52.0))
			.px_4()
			.border_b_1()
			.border_color(t.line)
			.child(div()
				.font_weight(FontWeight::SEMIBOLD)
				.child(format::count(groups, "group")))
			.when(self.review.freed > 0, |d| {
				d.child(div().text_color(t.dim).child(format!(
					"{} moved to the Trash",
					format::bytes(self.review.freed)
				)))
			})
			.child(div().flex_1())
			.when(notes > 0, |d| {
				let label = format::count(notes, "problem");
				d.child(button("notes", label, "", t).on_click(
					cx.listener(|this, _, _, cx| {
						this.show_notes ^= true;
						cx.notify();
					}),
				))
			})
			.child(button("again", "New scan", "", t).on_click(
				cx.listener(|this, _, _, cx| {
					if !this.busy {
						cx.emit(Done);
					}
				}),
			))
			.when(marked.0 > 0, |d| {
				let label = format!(
					"Trash all marked ({})",
					Review::sum(marked)
				);
				d.child(primary("all", label, "⇧T", t)
					.on_click(cx.listener(
						|this, _, _, cx| {
							this.ask_all();
							cx.notify();
						},
					)))
			})
	}

	fn group_rows(
		&mut self,
		range: Range<usize>,
		window: &mut Window,
		cx: &mut Context<Self>,
	) -> Vec<AnyElement> {
		let t = Theme::of(window);
		let thumbs: Vec<Key> = self.review.groups[range.clone()]
			.iter()
			.map(|g| (g.members[0].entry, Size::Thumb))
			.collect();
		self.previews.want(&thumbs, &self.review, window, cx);
		range.map(|g| self.group_row(g, &t, cx).into_any_element())
			.collect()
	}

	fn group_row(
		&self,
		g: usize,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let group = &self.review.groups[g];
		let best = group.members[0].entry;
		let size = reclaimable(&self.review.found.entries, group);
		let hover = t.hover;
		let on = g == self.group;
		let detail = format!(
			"{}, {}",
			format::count(group.members.len(), "file"),
			format::bytes(size)
		);
		div().id(g)
			.flex()
			.items_center()
			.gap_3()
			.h(px(GROUP_ROW))
			.w_full()
			.px_3()
			.cursor_pointer()
			.when(on, |d| d.bg(t.selected))
			.when(!on, |d| d.hover(move |s| s.bg(hover)))
			.on_click(cx.listener(move |this, _, _, cx| {
				this.hush();
				this.select_group(g);
				cx.notify();
			}))
			.child(div()
				.relative()
				.flex_none()
				.size(px(44.0))
				.rounded_sm()
				.overflow_hidden()
				.bg(t.mat)
				.child(self.picture(
					(best, Size::Thumb),
					ObjectFit::Cover,
					t,
				)))
			.child(div()
				.flex_1()
				.min_w_0()
				.child(div().truncate().child(format::name(
					&self.review.entry(best).path,
				)))
				.child(div()
					.flex()
					.justify_between()
					.text_xs()
					.text_color(t.dim)
					.child(detail)
					.child(tag(
						group.link.label(),
						t.link(group.link),
					))))
	}

	fn picture(&self, key: Key, fit: ObjectFit, t: &Theme) -> AnyElement {
		let small = key.1 == Size::Thumb;
		let say = |text: &'static str| {
			div().size_full()
				.flex()
				.items_center()
				.justify_center()
				.text_sm()
				.text_color(t.dim)
				.when(!small, |d| d.child(text))
				.into_any_element()
		};
		match self.previews.get(key) {
			// Out of the layout, or a tall picture stretches it.
			Slot::Ready(i) => img(i.clone())
				.absolute()
				.inset_0()
				.size_full()
				.object_fit(fit)
				.into_any_element(),
			Slot::Loading => say("Loading…"),
			Slot::Failed => say("No preview"),
		}
	}

	fn group_bar(
		&self,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let group = &self.review.groups[self.group];
		let what = match group.link {
			Link::Exact => "Identical files",
			Link::Near => "The same, saved again",
			Link::Similar => "Similar, so worth a look",
		};
		let marked = self.review.marked(self.group);
		div().flex()
			.flex_none()
			.items_center()
			.gap_2()
			.child(div()
				.flex_1()
				.min_w_0()
				.truncate()
				.text_color(t.link(group.link))
				.child(what))
			.child(button("best", "Keep best", "A", t).on_click(
				cx.listener(|this, _, _, cx| {
					this.keep_best();
					cx.notify();
				}),
			))
			.child(button("keep", "Keep all", "U", t).on_click(
				cx.listener(|this, _, _, cx| {
					this.keep_all();
					cx.notify();
				}),
			))
			.when(marked.0 > 0, |d| {
				let label = format!("Trash {}", marked.0);
				d.child(button("trash", label, "T", t)
					.on_click(cx.listener(
						|this, _, _, cx| {
							this.ask(vec![
								this.group
							]);
							cx.notify();
						},
					)))
			})
	}

	/// One side of the comparison.
	fn pane(
		&self,
		m: usize,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let entry = self.review.groups[self.group].members[m].entry;
		let e = self.review.entry(entry);
		let what = if m == 0 { "Best: " } else { "" };
		div().flex_1()
			.min_w_0()
			.flex()
			.flex_col()
			.gap_2()
			.child(div()
				.flex()
				.items_center()
				.gap_2()
				.child(self.mark(m, "pane", t, cx))
				.child(div()
					.flex_1()
					.min_w_0()
					.truncate()
					.child(format!(
						"{what}{}",
						format::name(&e.path)
					))))
			.child(div()
				.id(("open", m))
				.relative()
				.flex_1()
				.min_h_0()
				.overflow_hidden()
				.bg(t.mat)
				.rounded_md()
				.cursor_pointer()
				.child(self.picture(
					(entry, Size::Full),
					ObjectFit::ScaleDown,
					t,
				))
				.on_click(cx.listener(
					move |this, _, _, cx| this.open(m, cx),
				)))
	}

	/// Whether a file stays, as a button that changes it.
	fn mark(
		&self,
		m: usize,
		place: &'static str,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let (label, colour) = if self.review.marks[self.group][m] {
			("Trash", t.trash)
		} else {
			("Keep", t.keep)
		};
		let hover = t.hover;
		div().id((place, m))
			.flex_none()
			.w(px(56.0))
			.py(px(2.0))
			.text_center()
			.text_xs()
			.rounded_md()
			.border_1()
			.border_color(colour)
			.text_color(colour)
			.cursor_pointer()
			.hover(move |s| s.bg(hover))
			.child(label)
			.on_click(cx.listener(move |this, _, _, cx| {
				cx.stop_propagation();
				this.toggle(m);
				cx.notify();
			}))
	}

	fn file_row(
		&self,
		m: usize,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let member = &self.review.groups[self.group].members[m];
		let e = self.review.entry(member.entry);
		let info = self.review.found.records[member.entry]
			.info
			.clone()
			.unwrap_or_default();
		let match_ = match member.link {
			Link::Exact => "exact".to_owned(),
			l => format!("{} {:.2}", l.label(), member.score),
		};
		// Identical files share a letter.
		let set = member.set.map_or(String::new(), |s| {
			char::from(b'A' + (s % 26) as u8).to_string()
		});
		let hover = t.hover;
		let on = m == self.member;
		let cell = |w: f32, text: String| {
			div().flex_none()
				.w(px(w))
				.text_color(t.dim)
				.text_sm()
				.whitespace_nowrap()
				.child(text)
		};
		div().id(m)
			.flex()
			.items_center()
			.gap_3()
			.h(px(FILE_ROW))
			.w_full()
			.px_2()
			.rounded_md()
			.cursor_pointer()
			.when(on, |d| d.bg(t.selected))
			.when(!on, |d| d.hover(move |s| s.bg(hover)))
			.on_click(cx.listener(move |this, e, _, cx| {
				this.click(m, e, cx)
			}))
			.child(self.mark(m, "row", t, cx))
			.child(div()
				.flex_1()
				.min_w_0()
				.flex()
				.gap_2()
				.when(info.damaged, |d| {
					d.child(tag("damaged", t.trash))
				})
				.child(div()
					.flex_none()
					.max_w(gpui::relative(0.6))
					.truncate()
					.child(format::name(&e.path)))
				.child(div()
					.flex_1()
					.min_w_0()
					.text_ellipsis_start()
					.overflow_hidden()
					.whitespace_nowrap()
					.text_color(t.dim)
					.child(format::folder(&e.path))))
			.child(cell(14.0, set))
			.child(cell(84.0, match_)
				.text_color(t.link(member.link)))
			.child(cell(86.0, shape(&info)))
			.child(cell(52.0, length(e.kind, &info)))
			.child(cell(72.0, format::bytes(e.size)))
			.child(cell(84.0, format::date(e.mtime)))
	}

	fn click(
		&mut self,
		m: usize,
		e: &gpui::ClickEvent,
		cx: &mut Context<Self>,
	) {
		self.select_member(m);
		if e.click_count() == 2 {
			self.open(m, cx);
		}
		cx.notify();
	}

	fn main(&self, t: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
		let files = self.review.groups[self.group].members.len();
		let table = FILE_ROW * files.min(FILES) as f32;
		let rows = cx.processor(
			|this: &mut Self, range: Range<usize>, window, cx| {
				let t = Theme::of(window);
				range.map(|m| {
					this.file_row(m, &t, cx)
						.into_any_element()
				})
				.collect::<Vec<_>>()
			},
		);
		div().flex_1()
			.min_w_0()
			.h_full()
			.flex()
			.flex_col()
			.gap_3()
			.p_4()
			.child(self.group_bar(t, cx))
			.child(div()
				.flex_1()
				.min_h_0()
				.flex()
				.gap_4()
				.child(self.pane(0, t, cx))
				.child(self.pane(self.member.max(1), t, cx)))
			.child(div()
				.relative()
				.flex_none()
				.h(px(table))
				.child(uniform_list("files", files, rows)
					.size_full()
					.track_scroll(&self.file_list))
				.children(scroll_mark(
					&base(&self.file_list),
					t,
				)))
	}

	fn problems(&self, t: &Theme) -> impl IntoElement {
		div().id("problems")
			.flex_1()
			.min_w_0()
			.h_full()
			.overflow_y_scroll()
			.p_4()
			.flex()
			.flex_col()
			.gap_2()
			.child(div()
				.font_weight(FontWeight::SEMIBOLD)
				.child("Files the scan could not use"))
			.children(self.notes.iter().map(|n| {
				div().flex_none()
					.text_sm()
					.text_color(t.dim)
					.child(n.clone())
			}))
	}

	fn dialog(
		&self,
		prompt: &Prompt,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		div().absolute()
			.inset_0()
			.occlude()
			.flex()
			.items_center()
			.justify_center()
			.bg(gpui::black().opacity(0.5))
			.child(div()
				.w(px(420.0))
				.p_5()
				.flex()
				.flex_col()
				.gap_3()
				.rounded_lg()
				.border_1()
				.border_color(t.line)
				.bg(t.back)
				.child(div()
					.font_weight(FontWeight::SEMIBOLD)
					.child(prompt.text.clone()))
				.child(div().text_color(t.dim).child(
					"Nothing is deleted until you empty the Trash.",
				))
				.child(div()
					.flex()
					.justify_end()
					.gap_2()
					.child(button(
						"cancel", "Cancel", "Esc", t,
					)
					.on_click(cx.listener(
						|this, _, _, cx| {
							this.prompt = None;
							cx.notify();
						},
					)))
					.child(primary(
						"move",
						"Move to Trash",
						"Enter",
						t,
					)
					.on_click(cx.listener(
						|this, _, window, cx| {
							this.confirm(window, cx)
						},
					)))))
	}
}

/// Members in the order their pictures are wanted: the selected one, the two
/// it is shown against, then its neighbours outwards.
fn nearest(members: usize, selected: usize) -> Vec<usize> {
	let mut near: Vec<usize> = (0..members).collect();
	near.sort_by(|&a, &b| {
		let rank = |i: usize| match i {
			_ if i == selected => 0,
			0 | 1 => 1,
			_ => 1 + i.abs_diff(selected),
		};
		match rank(a).cmp(&rank(b)) {
			Ordering::Equal => a.cmp(&b),
			other => other,
		}
	});
	near
}

fn base(list: &UniformListScrollHandle) -> ScrollHandle {
	list.0.borrow().base_handle.clone()
}

fn shape(info: &Info) -> String {
	if info.width == 0 {
		return String::new();
	}
	format!("{}×{}", info.width, info.height)
}

fn length(kind: Kind, info: &Info) -> String {
	match kind {
		Kind::Video => format::length(info.duration),
		Kind::Image => String::new(),
	}
}

impl Render for ReviewView {
	fn render(
		&mut self,
		window: &mut Window,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let t = Theme::of(window);
		let wanted = self.wanted();
		self.previews.want(&wanted, &self.review, window, cx);
		let groups = self.review.groups.len();
		let rows = cx.processor(Self::group_rows);
		let body = if self.show_notes && !self.notes.is_empty() {
			self.problems(&t).into_any_element()
		} else if groups == 0 {
			div().flex_1()
				.h_full()
				.flex()
				.items_center()
				.justify_center()
				.child("Nothing left to review")
				.into_any_element()
		} else {
			self.main(&t, cx).into_any_element()
		};
		div().id("review")
			.track_focus(&self.focus)
			.on_key_down(cx.listener(Self::key))
			.relative()
			.size_full()
			.flex()
			.flex_col()
			.child(self.header(&t, cx))
			.child(div()
				.flex_1()
				.min_h_0()
				.flex()
				.child(div()
					.relative()
					.flex_none()
					.w(px(290.0))
					.h_full()
					.bg(t.panel)
					.border_r_1()
					.border_color(t.line)
					.child(uniform_list(
						"groups", groups, rows,
					)
					.size_full()
					.track_scroll(&self.group_list))
					.children(scroll_mark(
						&base(&self.group_list),
						&t,
					)))
				.child(body))
			.when(!self.status.is_empty(), |d| {
				d.child(div()
					.flex_none()
					.px_4()
					.py_2()
					.border_t_1()
					.border_color(t.line)
					.text_sm()
					.child(self.status.clone()))
			})
			.when_some(self.prompt.as_ref(), |d, p| {
				d.child(self.dialog(p, &t, cx))
			})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn loads_what_is_on_show_first() {
		assert_eq!(nearest(6, 4), [4, 0, 1, 3, 5, 2]);
		assert_eq!(nearest(3, 0), [0, 1, 2]);
		assert_eq!(nearest(60, 59)[..3], [59, 0, 1]);
	}
}
