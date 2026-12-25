//! Numbers, dates and paths as people read them.

use std::path::Path;
use std::time::Duration;

pub fn bytes(n: u64) -> String {
	let units = ["B", "KiB", "MiB", "GiB", "TiB"];
	let mut v = n as f64;
	let mut u = 0;
	while v >= 1024.0 && u + 1 < units.len() {
		v /= 1024.0;
		u += 1;
	}
	if u == 0 {
		format!("{n} B")
	} else {
		format!("{v:.1} {}", units[u])
	}
}

/// Digits in groups of three.
pub fn number(n: usize) -> String {
	let digits = n.to_string();
	let mut out = String::new();
	for (i, c) in digits.chars().enumerate() {
		if i > 0 && (digits.len() - i).is_multiple_of(3) {
			out.push(',');
		}
		out.push(c);
	}
	out
}

pub fn count(n: usize, noun: &str) -> String {
	let s = if n == 1 { "" } else { "s" };
	format!("{} {noun}{s}", number(n))
}

/// Civil date from nanoseconds since the epoch (Howard Hinnant's algorithm).
pub fn date(ns: i64) -> String {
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

/// A clip's length, as players show it.
pub fn length(seconds: f64) -> String {
	let s = seconds.round() as u64;
	let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
	if h > 0 {
		format!("{h}:{m:02}:{s:02}")
	} else {
		format!("{m}:{s:02}")
	}
}

/// A rough wait.
pub fn wait(d: Duration) -> String {
	let s = d.as_secs();
	if s < 60 {
		format!("{} s left", s.max(1))
	} else {
		format!("{} min left", s.div_ceil(60))
	}
}

pub fn name(path: &Path) -> String {
	path.file_name()
		.map(|n| n.to_string_lossy().into_owned())
		.unwrap_or_default()
}

/// The folder a file is in, with the home directory as `~`.
pub fn folder(path: &Path) -> String {
	let dir = path.parent().unwrap_or(path);
	shorten(dir)
}

pub fn shorten(dir: &Path) -> String {
	let home = dirs::home_dir();
	match home.and_then(|h| dir.strip_prefix(h).ok().map(Path::to_owned)) {
		Some(rest) if rest.as_os_str().is_empty() => "~".into(),
		Some(rest) => format!("~/{}", rest.to_string_lossy()),
		None => dir.to_string_lossy().into_owned(),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn reads_well() {
		assert_eq!(bytes(512), "512 B");
		assert_eq!(bytes(1536), "1.5 KiB");
		assert_eq!(number(999), "999");
		assert_eq!(number(1_234_567), "1,234,567");
		assert_eq!(count(1, "file"), "1 file");
		assert_eq!(count(1200, "file"), "1,200 files");
		assert_eq!(date(0), "1970-01-01");
		assert_eq!(date(1_709_164_800_000_000_000), "2024-02-29");
		assert_eq!(length(59.6), "1:00");
		assert_eq!(length(3725.0), "1:02:05");
		assert_eq!(wait(Duration::from_secs(61)), "2 min left");
	}
}
