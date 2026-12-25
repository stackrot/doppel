//! The window: choose folders, watch the scan, review what it found.

mod preview;
mod review;
mod theme;
mod widgets;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use gpui::{
	App, Bounds, Context, Decorations, Entity, ExternalPaths, FontWeight,
	IntoElement, KeyBinding, MouseButton, PathPromptOptions, Render,
	SharedString, TitlebarOptions, Window, WindowBounds, WindowDecorations,
	WindowOptions, actions, div, prelude::*, px, size,
};

use crate::format::{count, number, shorten, wait};
use crate::group::Group;
use crate::library::{self, Found, Settings};
use crate::progress::{Progress, Tally};
use crate::review::Review;

use review::{Done, ReviewView};
use theme::Theme;
use widgets::{button, meter, primary};

actions!(doppel, [Quit]);

const TICK: Duration = Duration::from_millis(100);

enum Screen {
	/// Asking for folders, with a word on how the last scan ended.
	Start(Option<SharedString>),
	Scanning(Arc<Progress>),
	Review(Entity<ReviewView>),
}

struct Doppel {
	settings: Arc<Settings>,
	paths: Vec<PathBuf>,
	screen: Screen,
}

/// Opens the window, scanning `paths` straight away if there are any.
/// Returns once it is closed.
pub fn run(paths: Vec<PathBuf>, settings: Settings) {
	gpui_platform::application().run(move |cx: &mut App| {
		cx.on_action(|_: &Quit, cx| cx.quit());
		cx.bind_keys([
			KeyBinding::new("ctrl-q", Quit, None),
			KeyBinding::new("ctrl-w", Quit, None),
		]);
		cx.on_window_closed(|cx, _| cx.quit()).detach();
		let bounds =
			Bounds::centered(None, size(px(1280.0), px(820.0)), cx);
		let options = WindowOptions {
			window_bounds: Some(WindowBounds::Windowed(bounds)),
			window_min_size: Some(size(px(860.0), px(560.0))),
			window_decorations: Some(WindowDecorations::Server),
			titlebar: Some(TitlebarOptions {
				title: Some("doppel".into()),
				..Default::default()
			}),
			app_id: Some("doppel".into()),
			..Default::default()
		};
		let opened = cx.open_window(options, |window, cx| {
			cx.new(|cx| {
				let mut d = Doppel {
					settings: Arc::new(settings),
					paths: Vec::new(),
					screen: Screen::Start(None),
				};
				if !paths.is_empty() {
					d.scan(paths, window, cx);
				}
				d
			})
		});
		cx.spawn(async move |cx| {
			if let Err(e) = opened.await {
				eprintln!("cannot open a window: {e:#}");
				cx.update(|cx| cx.quit());
			}
		})
		.detach();
		cx.activate(true);
	});
}

impl Doppel {
	fn scan(
		&mut self,
		paths: Vec<PathBuf>,
		window: &mut Window,
		cx: &mut Context<Self>,
	) {
		let progress = Arc::new(Progress::default());
		self.paths = paths.clone();
		self.screen = Screen::Scanning(progress.clone());
		let settings = self.settings.clone();
		let watched = progress.clone();
		let scan = cx.background_spawn(async move {
			library::find(&paths, &settings, &progress)
		});
		cx.spawn_in(window, async move |this, cx| {
			let found = scan.await;
			this.update_in(cx, |this, window, cx| {
				let notes = watched.take_notes();
				this.show(found, notes, window, cx);
			})
			.ok();
		})
		.detach();
		cx.spawn(async move |this, cx| {
			loop {
				cx.background_executor().timer(TICK).await;
				let going = this.update(cx, |this, cx| {
					cx.notify();
					matches!(
						this.screen,
						Screen::Scanning(_)
					)
				});
				if !going.unwrap_or(false) {
					break;
				}
			}
		})
		.detach();
		cx.notify();
	}

	fn show(
		&mut self,
		found: Result<(Found, Vec<Group>)>,
		notes: Vec<String>,
		window: &mut Window,
		cx: &mut Context<Self>,
	) {
		let (found, groups) = match found {
			Ok(f) => f,
			Err(e) => {
				let why = format!("The scan failed: {e:#}");
				self.screen = Screen::Start(Some(why.into()));
				cx.notify();
				return;
			}
		};
		if groups.is_empty() && notes.is_empty() {
			let files = count(found.entries.len(), "file");
			let said = format!("No duplicates in {files}.");
			self.screen = Screen::Start(Some(said.into()));
			cx.notify();
			return;
		}
		let review = Review::new(found, groups);
		let view =
			cx.new(|cx| ReviewView::new(review, notes, window, cx));
		cx.subscribe(&view, |this, _, _: &Done, cx| {
			this.screen = Screen::Start(None);
			cx.notify();
		})
		.detach();
		self.screen = Screen::Review(view);
		cx.notify();
	}

	fn choose(&mut self, window: &mut Window, cx: &mut Context<Self>) {
		let picked = cx.prompt_for_paths(PathPromptOptions {
			files: false,
			directories: true,
			multiple: true,
			prompt: Some("Scan".into()),
		});
		cx.spawn_in(window, async move |this, cx| {
			let picked = picked.await;
			this.update_in(cx, |this, window, cx| match picked {
				Ok(Ok(Some(paths))) => {
					this.scan(paths, window, cx)
				}
				Ok(Err(e)) => {
					let why = format!(
						"Cannot open the folder \
						picker: {e:#}"
					);
					this.screen =
						Screen::Start(Some(why.into()));
					cx.notify();
				}
				_ => {}
			})
			.ok();
		})
		.detach();
	}

	fn start(
		&self,
		said: Option<SharedString>,
		t: &Theme,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let hover = t.hover;
		div().id("start")
			.size_full()
			.flex()
			.flex_col()
			.items_center()
			.justify_center()
			.gap_4()
			.px_8()
			.drag_over::<ExternalPaths>(move |s, _, _, _| {
				s.bg(hover)
			})
			.on_drop(cx.listener(
				|this, dropped: &ExternalPaths, window, cx| {
					let paths = dropped.paths().to_vec();
					this.scan(paths, window, cx);
				},
			))
			.child(div()
				.text_2xl()
				.font_weight(FontWeight::SEMIBOLD)
				.child("Find duplicate images and videos"))
			.child(div().max_w(px(560.0)).text_center().child(said
				.unwrap_or_else(|| {
					"Choose the folders to look in, or drop \
					them here."
						.into()
				})))
			.child(primary("choose", "Choose folders", "", t)
				.on_click(cx.listener(
					|this, _, window, cx| {
						this.choose(window, cx)
					},
				)))
	}

	fn scanning(&self, progress: &Progress, t: &Theme) -> impl IntoElement {
		let places: Vec<String> =
			self.paths.iter().map(|p| shorten(p)).collect();
		let tallies = progress.tallies();
		let left = tallies.iter().filter_map(|t| t.left).max();
		let busy = tallies.iter().any(|t| t.fraction < 1.0);
		let state = match left {
			_ if tallies.is_empty() => "Getting ready".to_owned(),
			_ if !busy => "Grouping what matches".to_owned(),
			Some(left) => wait(left),
			None => "Working out how long this will take".into(),
		};
		div().size_full()
			.flex()
			.flex_col()
			.items_center()
			.justify_center()
			.child(div()
				.w(px(460.0))
				.flex()
				.flex_col()
				.gap_5()
				.child(div()
					.flex()
					.flex_col()
					.gap_1()
					.child(div()
						.text_2xl()
						.font_weight(
							FontWeight::SEMIBOLD,
						)
						.child("Scanning"))
					.child(div()
						.text_ellipsis_middle()
						.overflow_hidden()
						.whitespace_nowrap()
						.child(places.join(", "))))
				.child(div().text_color(t.dim).child(state))
				.children(tallies.iter().map(|s| stage(s, t)))
				.child(div()
					.text_sm()
					.text_color(t.dim)
					.child("You can close the window at \
						any time. The next scan carries \
						on from here.")))
	}

	/// Only where the desktop draws no title bar itself.
	fn title_bar(&self, t: &Theme) -> impl IntoElement {
		div().id("title")
			.flex()
			.flex_none()
			.items_center()
			.justify_between()
			.h(px(38.0))
			.pl_4()
			.pr_1()
			.bg(t.panel)
			.border_b_1()
			.border_color(t.line)
			.on_mouse_down(MouseButton::Left, |_, window, _| {
				window.start_window_move()
			})
			.child("doppel")
			.child(button("close", "Close", "", t).on_click(
				|_, window, _| window.remove_window(),
			))
	}
}

fn stage(s: &Tally, t: &Theme) -> impl IntoElement {
	let done = if s.of_files == 1 {
		format!("{:.0}%", s.fraction * 100.0)
	} else {
		format!("{} of {}", number(s.files), number(s.of_files))
	};
	div().flex()
		.flex_col()
		.gap_2()
		.child(div()
			.flex()
			.justify_between()
			.child(s.stage.label())
			.child(div().text_color(t.dim).child(done)))
		.child(meter(s.fraction, t))
}

impl Render for Doppel {
	fn render(
		&mut self,
		window: &mut Window,
		cx: &mut Context<Self>,
	) -> impl IntoElement {
		let t = Theme::of(window);
		let bare = matches!(
			window.window_decorations(),
			Decorations::Client { .. }
		);
		let screen = match &self.screen {
			Screen::Start(said) => self
				.start(said.clone(), &t, cx)
				.into_any_element(),
			Screen::Scanning(p) => {
				self.scanning(p, &t).into_any_element()
			}
			Screen::Review(view) => view.clone().into_any_element(),
		};
		div().size_full()
			.flex()
			.flex_col()
			.bg(t.back)
			.text_color(t.text)
			.text_size(px(14.0))
			.when(bare, |d| d.child(self.title_bar(&t)))
			.child(div().flex_1().min_h_0().child(screen))
	}
}
