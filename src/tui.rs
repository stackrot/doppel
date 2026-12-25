//! Review UI: browse groups, compare previews side by side (kitty graphics
//! where available), mark files and move them to the freedesktop Trash.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use image::DynamicImage;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
	Block, Cell, List, ListItem, ListState, Paragraph, Row, Table,
	TableState,
};
use ratatui::{DefaultTerminal, Frame};
use ratatui_image::StatefulImage;
use ratatui_image::picker::Picker;
use ratatui_image::protocol::StatefulProtocol;

use crate::cache::{Info, Record};
use crate::decode;
use crate::group::{Group, Link, default_marks, reclaimable};
use crate::scan::{Entry, Kind};
use crate::video;

const PREVIEW_SHORT: u32 = 720;
const PREVIEW_CACHE: usize = 48;
/// Members of the next group loaded ahead. With the selected member's
/// neighbours these must fit in PREVIEW_CACHE, or previews evict each other.
const PREVIEW_NEXT: usize = 6;

struct Request {
	entry: usize,
	path: PathBuf,
	kind: Kind,
	info: Option<Info>,
}

struct Previews {
	picker: Picker,
	tx: Sender<Request>,
	rx: Receiver<(usize, Option<DynamicImage>)>,
	ready: HashMap<usize, StatefulProtocol>,
	order: VecDeque<usize>,
	asked: HashSet<usize>,
	failed: HashSet<usize>,
}

impl Previews {
	fn new(picker: Picker) -> Self {
		let (tx, jobs) = unbounded::<Request>();
		let (done, rx) = unbounded();
		for _ in 0..2 {
			let (jobs, done) = (jobs.clone(), done.clone());
			thread::spawn(move || {
				for r in jobs {
					let img = load(&r).ok();
					if done.send((r.entry, img)).is_err() {
						break;
					}
				}
			});
		}
		Self {
			picker,
			tx,
			rx,
			ready: HashMap::new(),
			order: VecDeque::new(),
			asked: HashSet::new(),
			failed: HashSet::new(),
		}
	}

	fn want(&mut self, entry: usize, e: &Entry, r: &Record) {
		if !self.asked.insert(entry) {
			return;
		}
		self.tx.send(Request {
			entry,
			path: e.path.clone(),
			kind: e.kind,
			info: r.info.clone(),
		})
		.ok();
	}

	/// Folds finished loads in, making room by dropping the oldest that
	/// isn't in `wanted`; returns whether anything changed.
	fn poll(&mut self, wanted: &[usize]) -> bool {
		let mut changed = false;
		while let Ok((entry, img)) = self.rx.try_recv() {
			changed = true;
			let Some(img) = img else {
				self.failed.insert(entry);
				continue;
			};
			self.ready.insert(
				entry,
				self.picker.new_resize_protocol(img),
			);
			self.order.push_back(entry);
			if self.order.len() > PREVIEW_CACHE {
				let spare = self
					.order
					.iter()
					.position(|e| !wanted.contains(e))
					.unwrap_or(0);
				let old = self.order.remove(spare).unwrap();
				self.ready.remove(&old);
				self.asked.remove(&old);
			}
		}
		changed
	}
}

fn load(r: &Request) -> Result<DynamicImage> {
	let img = match (r.kind, &r.info) {
		(Kind::Video, Some(info)) => video::still(&r.path, info)?,
		_ => decode::preview(&r.path, PREVIEW_SHORT)?,
	};
	Ok(img.thumbnail(1600, 1600))
}

enum Prompt {
	Group,
	All,
}

struct App<'a> {
	entries: &'a [Entry],
	records: &'a [Record],
	groups: Vec<Group>,
	/// Per group, per member: marked for the Trash.
	marks: Vec<Vec<bool>>,
	groups_state: ListState,
	members_state: TableState,
	previews: Previews,
	prompt: Option<Prompt>,
	status: String,
	freed: u64,
}

pub fn run(
	entries: &[Entry],
	records: &[Record],
	groups: Vec<Group>,
) -> Result<()> {
	let mut term = ratatui::init();
	let picker = Picker::from_query_stdio()
		.unwrap_or_else(|_| Picker::halfblocks());
	let mut app = App {
		entries,
		records,
		marks: groups.iter().map(default_marks).collect(),
		groups,
		groups_state: ListState::default().with_selected(Some(0)),
		members_state: TableState::default().with_selected(Some(0)),
		previews: Previews::new(picker),
		prompt: None,
		status: String::new(),
		freed: 0,
	};
	let res = app.event_loop(&mut term);
	ratatui::restore();
	res
}

fn human(bytes: u64) -> String {
	let units = ["B", "KiB", "MiB", "GiB", "TiB"];
	let mut v = bytes as f64;
	let mut u = 0;
	while v >= 1024.0 && u + 1 < units.len() {
		v /= 1024.0;
		u += 1;
	}
	if u == 0 {
		format!("{bytes} B")
	} else {
		format!("{v:.1} {}", units[u])
	}
}

pub fn count(n: usize, noun: &str) -> String {
	if n == 1 {
		format!("1 {noun}")
	} else {
		format!("{n} {noun}s")
	}
}

/// Civil date from nanoseconds since the epoch (Howard Hinnant's algorithm).
fn date(ns: i64) -> String {
	let days = ns.div_euclid(86_400_000_000_000);
	let z = days + 719_468;
	let era = z.div_euclid(146_097);
	let doe = z - era * 146_097;
	let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
	let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
	let mp = (5 * doy + 2) / 153;
	let d = doy - (153 * mp + 2) / 5 + 1;
	let m = if mp < 10 { mp + 3 } else { mp - 9 };
	let y = yoe + era * 400 + (m <= 2) as i64;
	format!("{y:04}-{m:02}-{d:02}")
}

fn link_colour(l: Link) -> Color {
	match l {
		Link::Exact => Color::Green,
		Link::Near => Color::Yellow,
		Link::Similar => Color::Magenta,
	}
}

/// Keeps the tail of `s`, which for paths is the informative end.
fn tail(s: &str, width: usize) -> String {
	let n = s.chars().count();
	if n <= width {
		return s.to_owned();
	}
	let skip = n - width.saturating_sub(1);
	format!("…{}", s.chars().skip(skip).collect::<String>())
}

impl App<'_> {
	fn group(&self) -> usize {
		self.groups_state.selected().unwrap_or(0)
	}

	fn member(&self) -> usize {
		self.members_state.selected().unwrap_or(0)
	}

	fn event_loop(&mut self, term: &mut DefaultTerminal) -> Result<()> {
		loop {
			self.prefetch();
			term.draw(|f| self.draw(f))?;
			let mut dirty = false;
			while !dirty {
				if event::poll(Duration::from_millis(50))? {
					if let Event::Key(k) = event::read()? {
						if k.kind != KeyEventKind::Press
						{
							continue;
						}
						if !self.key(k.code) {
							return Ok(());
						}
					}
					dirty = true;
				}
				dirty |= self.previews.poll(&self.wanted());
			}
		}
	}

	fn prefetch(&mut self) {
		for e in self.wanted() {
			self.previews.want(
				e,
				&self.entries[e],
				&self.records[e],
			);
		}
	}

	/// Entries to have previews ready for, most urgent first: the
	/// selected member, the two it is shown against, its neighbours,
	/// then the start of the next group.
	fn wanted(&self) -> Vec<usize> {
		let (g, m) = (self.group(), self.member());
		let Some(group) = self.groups.get(g) else {
			return Vec::new();
		};
		let mut near: Vec<usize> = (0..group.members.len()).collect();
		near.sort_by_key(|&i| match i {
			_ if i == m => 0,
			0 | 1 => 1,
			_ => 1 + i.abs_diff(m),
		});
		near.truncate(PREVIEW_CACHE - PREVIEW_NEXT);
		let next = self.groups.get(g + 1);
		near.iter()
			.map(|&i| &group.members[i])
			.chain(next
				.into_iter()
				.flat_map(|n| &n.members)
				.take(PREVIEW_NEXT))
			.map(|m| m.entry)
			.collect()
	}

	/// Returns false to quit.
	fn key(&mut self, code: KeyCode) -> bool {
		if let Some(p) = self.prompt.take() {
			if matches!(
				code,
				KeyCode::Char('y') | KeyCode::Char('Y')
			) {
				match p {
					Prompt::Group => {
						self.trash(&[self.group()])
					}
					Prompt::All => {
						let all: Vec<usize> =
							(0..self.groups.len())
								.collect();
						self.trash(&all);
					}
				}
			} else {
				self.status = "cancelled".into();
			}
			return true;
		}
		// Messages last until the next key, then the key help returns.
		self.status.clear();
		if self.groups.is_empty() {
			return !matches!(
				code,
				KeyCode::Char('q') | KeyCode::Esc
			);
		}
		let (g, m) = (self.group(), self.member());
		let members = self.groups[g].members.len();
		match code {
			KeyCode::Char('q') | KeyCode::Esc => return false,
			KeyCode::Down | KeyCode::Char('j') => self
				.members_state
				.select(Some((m + 1).min(members - 1))),
			KeyCode::Up | KeyCode::Char('k') => self
				.members_state
				.select(Some(m.saturating_sub(1))),
			KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
				self.select_group(g as isize + 1)
			}
			KeyCode::BackTab
			| KeyCode::Left
			| KeyCode::Char('h') => self.select_group(g as isize - 1),
			KeyCode::PageDown => self.select_group(g as isize + 10),
			KeyCode::PageUp => self.select_group(g as isize - 10),
			KeyCode::Home => self.select_group(0),
			KeyCode::End => {
				self.select_group(self.groups.len() as isize)
			}
			KeyCode::Char(' ') => self.marks[g][m] ^= true,
			KeyCode::Char('a') => {
				self.marks[g] =
					(0..members).map(|i| i > 0).collect()
			}
			KeyCode::Char('u') => {
				self.marks[g] = vec![false; members]
			}
			KeyCode::Char('o') => self.open(g, m),
			KeyCode::Char('t') => self.ask(Prompt::Group),
			KeyCode::Char('T') => self.ask(Prompt::All),
			_ => {}
		}
		true
	}

	fn select_group(&mut self, g: isize) {
		let g = g.clamp(0, self.groups.len() as isize - 1) as usize;
		self.groups_state.select(Some(g));
		self.members_state.select(Some(0));
	}

	fn open(&mut self, g: usize, m: usize) {
		let path = &self.entries[self.groups[g].members[m].entry].path;
		let res = Command::new("xdg-open")
			.arg(path)
			.stdin(Stdio::null())
			.stdout(Stdio::null())
			.stderr(Stdio::null())
			.spawn();
		if let Err(e) = res {
			self.status = format!("xdg-open: {e}");
		}
	}

	fn marked(&self, groups: &[usize]) -> (usize, u64) {
		let mut n = 0;
		let mut bytes = 0;
		for &g in groups {
			for (m, &on) in self.groups[g]
				.members
				.iter()
				.zip(&self.marks[g])
			{
				if on {
					n += 1;
					bytes += self.entries[m.entry].size;
				}
			}
		}
		(n, bytes)
	}

	fn ask(&mut self, p: Prompt) {
		let groups: Vec<usize> = match p {
			Prompt::Group => vec![self.group()],
			Prompt::All => (0..self.groups.len()).collect(),
		};
		let (n, bytes) = self.marked(&groups);
		if n == 0 {
			self.status = "nothing marked".into();
			return;
		}
		self.status = format!(
			"move {} ({}) to Trash? y/n",
			count(n, "file"),
			human(bytes)
		);
		self.prompt = Some(p);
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
		stays(same).any(|(o, _)| self.entries[o.entry].unchanged())
	}

	/// Trashes marked members of `groups`, skipping any group where every
	/// copy is marked so at least one always survives, any file whose kept
	/// copy is gone, and any that has changed since the scan.
	fn trash(&mut self, groups: &[usize]) {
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
				let e = &self.entries[m.entry];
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
		let mut g = 0;
		while g < self.groups.len() {
			if self.groups[g].members.len() < 2 {
				self.groups.remove(g);
				self.marks.remove(g);
			} else {
				g += 1;
			}
		}
		self.status =
			format!("moved {} to Trash", count(moved, "file"));
		if skipped > 0 {
			self.status += &format!(
				", skipped {} with every file marked",
				count(skipped, "group")
			);
		}
		if lost > 0 {
			self.status += &format!(
				", left {} whose kept copy has changed or gone",
				count(lost, "file")
			);
		}
		if changed > 0 {
			self.status += &format!(
				", left {} changed since the scan",
				count(changed, "file")
			);
		}
		if failed > 0 {
			self.status += &format!(", {failed} failed");
		}
		if self.groups.is_empty() {
			self.groups_state.select(None);
			return;
		}
		self.select_group(self.group() as isize);
	}

	fn draw(&mut self, f: &mut Frame) {
		let [head, body, foot] = Layout::vertical([
			Constraint::Length(1),
			Constraint::Fill(1),
			Constraint::Length(1),
		])
		.areas(f.area());
		let all: Vec<usize> = (0..self.groups.len()).collect();
		let (n, bytes) = self.marked(&all);
		let title = format!(
			" doppel · {} groups · {n} marked ({}) · {} freed",
			self.groups.len(),
			human(bytes),
			human(self.freed)
		);
		f.render_widget(Paragraph::new(title).bold(), head);
		let help = "↑↓ file  ←→ group  space mark  a keep best  u keep all  \
			o open  t trash group  T trash all  q quit";
		let foot_text = if self.status.is_empty() {
			Line::from(help).dim()
		} else {
			Line::from(self.status.as_str()).yellow()
		};
		f.render_widget(Paragraph::new(foot_text), foot);
		if self.groups.is_empty() {
			f.render_widget(
				Paragraph::new("all groups resolved"),
				body,
			);
			return;
		}
		let [list, right] = Layout::horizontal([
			Constraint::Length(42),
			Constraint::Fill(1),
		])
		.areas(body);
		self.draw_groups(f, list);
		let [table, previews] = Layout::vertical([
			Constraint::Percentage(35),
			Constraint::Fill(1),
		])
		.areas(right);
		self.draw_members(f, table);
		self.draw_previews(f, previews);
	}

	fn draw_groups(&mut self, f: &mut Frame, area: Rect) {
		let items: Vec<ListItem> = self
			.groups
			.iter()
			.map(|g| {
				let keeper =
					&self.entries[g.members[0].entry].path;
				let name = keeper
					.file_name()
					.map(|n| {
						n.to_string_lossy().into_owned()
					})
					.unwrap_or_default();
				ListItem::new(Line::from(vec![
					Span::styled(
						format!(
							"{:7} ",
							g.link.label()
						),
						Style::new().fg(link_colour(
							g.link,
						)),
					),
					Span::raw(format!(
						"{:>2}× {:>9}  ",
						g.members.len(),
						human(reclaimable(
							self.entries,
							g
						))
					)),
					Span::raw(name).dim(),
				]))
			})
			.collect();
		let list = List::new(items)
			.block(Block::bordered().title(" groups "))
			.highlight_style(
				Style::new().add_modifier(Modifier::REVERSED),
			);
		f.render_stateful_widget(list, area, &mut self.groups_state);
	}

	fn draw_members(&mut self, f: &mut Frame, area: Rect) {
		let g = self.group();
		let group = &self.groups[g];
		// Fixed columns, eight gaps and two borders.
		let path_width = (area.width as usize).saturating_sub(65);
		let rows = group
			.members
			.iter()
			.zip(&self.marks[g])
			.enumerate()
			.map(|(i, (m, &on))| {
				let e = &self.entries[m.entry];
				let info = self.records[m.entry]
					.info
					.clone()
					.unwrap_or_default();
				let mark = if on {
					Span::styled(
						"trash",
						Style::new()
							.fg(Color::Red)
							.bold(),
					)
				} else {
					Span::styled(
						"keep ",
						Style::new().fg(Color::Green),
					)
				};
				let len = match e.kind {
					Kind::Video => {
						format!("{:.0}s", info.duration)
					}
					Kind::Image => String::new(),
				};
				let set = m.set.map_or(String::new(), |s| {
					char::from(b'A' + (s % 26) as u8)
						.to_string()
				});
				let path = e.path.to_string_lossy();
				let path =
					if info.damaged {
						let warn = "damaged ";
						Line::from(vec![
								warn.red().bold(),
								tail(&path, path_width.saturating_sub(warn.len())).into(),
							])
					} else {
						tail(&path, path_width).into()
					};
				Row::new(vec![
					Cell::from(mark),
					Cell::from(if i == 0 {
						"★"
					} else {
						""
					}),
					Cell::from(Span::raw(set).cyan()),
					Cell::from(Span::styled(
						format!(
							"{} {:.2}",
							m.link.label(),
							m.score
						),
						Style::new().fg(link_colour(
							m.link,
						)),
					)),
					Cell::from(format!(
						"{}×{}",
						info.width, info.height
					)),
					Cell::from(len),
					Cell::from(human(e.size)),
					Cell::from(date(e.mtime)),
					Cell::from(path),
				])
			});
		let widths = [
			Constraint::Length(5),
			Constraint::Length(1),
			Constraint::Length(1),
			Constraint::Length(12),
			Constraint::Length(11),
			Constraint::Length(5),
			Constraint::Length(10),
			Constraint::Length(10),
			Constraint::Fill(1),
		];
		let title = format!(
			" {} · {} ",
			group.link.label(),
			match group.kind {
				Kind::Image => "images",
				Kind::Video => "videos",
			}
		);
		let header = Row::new([
			"", "", "≡", "match", "pixels", "len", "size",
			"modified", "path",
		])
		.dim();
		let table = Table::new(rows, widths)
			.header(header)
			.block(Block::bordered().title(title))
			.row_highlight_style(
				Style::new().add_modifier(Modifier::REVERSED),
			);
		f.render_stateful_widget(table, area, &mut self.members_state);
	}

	fn draw_previews(&mut self, f: &mut Frame, area: Rect) {
		let g = self.group();
		let m = self.member();
		let members = &self.groups[g].members;
		let other = if m == 0 { 1 } else { 0 };
		let panes = [
			(m, "selected"),
			(other, if other == 0 { "best" } else { "next" }),
		];
		let [l, r] = Layout::horizontal([Constraint::Fill(1); 2])
			.areas(area);
		for ((idx, label), area) in panes.into_iter().zip([l, r]) {
			let entry = members[idx].entry;
			let name = self.entries[entry]
				.path
				.file_name()
				.map(|n| n.to_string_lossy().into_owned())
				.unwrap_or_default();
			let block = Block::bordered()
				.title(format!(" {label}: {name} "));
			let inner = block.inner(area);
			f.render_widget(block, area);
			if let Some(p) = self.previews.ready.get_mut(&entry) {
				f.render_stateful_widget(
					StatefulImage::default(),
					inner,
					p,
				);
			} else if self.previews.failed.contains(&entry) {
				f.render_widget(
					Paragraph::new("no preview").dim(),
					inner,
				);
			} else {
				f.render_widget(
					Paragraph::new("loading…").dim(),
					inner,
				);
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::group::Member;

	fn group(entries: std::ops::Range<usize>) -> Group {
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

	fn app<'a>(
		entries: &'a [Entry],
		records: &'a [Record],
		groups: Vec<Group>,
	) -> App<'a> {
		App {
			entries,
			records,
			marks: groups.iter().map(default_marks).collect(),
			groups,
			groups_state: ListState::default()
				.with_selected(Some(0)),
			members_state: TableState::default()
				.with_selected(Some(0)),
			previews: Previews::new(Picker::halfblocks()),
			prompt: None,
			status: String::new(),
			freed: 0,
		}
	}

	#[test]
	fn survives_an_empty_list() {
		let mut app = app(&[], &[], Vec::new());
		app.prefetch();
		assert!(app.key(KeyCode::Char(' ')));
		assert!(app.key(KeyCode::Down));
		assert!(!app.key(KeyCode::Char('q')));
	}

	#[test]
	fn previews_wanted_at_once_fit_the_cache() {
		let mut app = app(&[], &[], vec![group(0..60), group(60..120)]);
		for m in [0, 30, 59] {
			app.members_state.select(Some(m));
			let wanted = app.wanted();
			assert!(wanted.len() <= PREVIEW_CACHE);
			assert_eq!(wanted[0], m);
			for shown in [0, 1] {
				assert!(wanted.contains(&shown));
			}
			assert!(wanted.contains(&60));
		}
	}

	#[test]
	fn an_edit_does_not_stand_in_for_the_original() {
		let dir = tempfile::tempdir().unwrap();
		for name in ["a.jpg", "b.jpg", "crop.jpg"] {
			std::fs::write(dir.path().join(name), "x").unwrap();
		}
		let mut entries =
			crate::scan::walk(&[dir.path().to_path_buf()]).entries;
		entries.sort_by(|a, b| a.path.cmp(&b.path));
		let records = vec![Record::fresh(1, 0); 3];
		let mut g = group(0..3);
		g.link = Link::Similar;
		(g.members[0].set, g.members[1].set) = (Some(0), Some(0));
		let mut app = app(&entries, &records, vec![g]);
		assert_eq!(app.marks[0], [false, true, false]);
		assert!(app.spare(0, 1));
		std::fs::remove_file(&entries[0].path).unwrap();
		app.trash(&[0]);
		assert!(entries[1].path.exists());
	}

	#[test]
	fn never_trashes_the_last_copy() {
		let dir = tempfile::tempdir().unwrap();
		for name in ["a.jpg", "b.jpg"] {
			std::fs::write(dir.path().join(name), "same").unwrap();
		}
		let mut entries =
			crate::scan::walk(&[dir.path().to_path_buf()]).entries;
		entries.sort_by(|a, b| a.path.cmp(&b.path));
		let records = vec![Record::fresh(4, 0); 2];
		let mut app = app(&entries, &records, vec![group(0..2)]);
		assert!(app.spare(0, 1));
		std::fs::remove_file(&entries[0].path).unwrap();
		assert!(!app.spare(0, 1));
		app.trash(&[0]);
		assert!(entries[1].path.exists());
		assert_eq!(app.groups[0].members.len(), 2);

		// The kept file is back, but the marked one is now another.
		std::fs::write(&entries[0].path, "same").unwrap();
		let entries = [
			crate::scan::walk(&[entries[0].path.clone()])
				.entries
				.remove(0),
			entries.remove(1),
		];
		std::fs::write(&entries[1].path, "different").unwrap();
		let mut app = self::app(&entries, &records, vec![group(0..2)]);
		app.trash(&[0]);
		assert!(entries[1].path.exists());
	}
}
