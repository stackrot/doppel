//! A whole scan, from folders to groups of duplicates.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use burn_tensor::wgpu::WgpuBackend;
use burn_tensor::{Device, DeviceKind};
use cubecl::config::cache::CacheConfig;
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use sha2::{Digest, Sha256};

use crate::analyse::{self, Options};
use crate::cache::{Cache, Record};
use crate::group::{self, Group, Thresholds};
use crate::model::Dino;
use crate::progress::{Progress, Stage};
use crate::scan::{self, Entry, Walk};

const WEIGHTS_URL: &str = concat!(
	"https://huggingface.co/facebook/dinov2-base/resolve/",
	"f9e44c814b77203eaa57a6bdbbd535f21ede1415/model.safetensors"
);
const WEIGHTS_SHA256: &str =
	"d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841";
const WEIGHTS_LEN: u64 = 346_345_912;

pub struct Settings {
	pub thresholds: Thresholds,
	/// Only find byte-identical files. Skips decoding and needs no GPU.
	pub exact: bool,
	pub options: Options,
}

/// The files a scan covered, with what is known of each.
pub struct Found {
	pub entries: Vec<Entry>,
	pub records: Vec<Record>,
}

fn cache_dir() -> Result<PathBuf> {
	Ok(dirs::cache_dir()
		.context("cannot find a cache directory")?
		.join("doppel"))
}

/// Scans `paths` and groups what matches. Whatever went wrong along the way
/// without stopping it ends up in `progress`'s notes.
pub fn find(
	paths: &[PathBuf],
	settings: &Settings,
	progress: &Progress,
) -> Result<(Found, Vec<Group>)> {
	let mut roots = Vec::new();
	for p in paths {
		roots.push(p
			.canonicalize()
			.with_context(|| format!("{p:?}"))?);
	}
	let similar = !settings.exact;
	// Finding the GPU and the tools takes as long as listing the files, so
	// they go together.
	let (device, files) = thread::scope(|s| {
		let device = similar.then(|| s.spawn(gpu));
		let tools = similar.then(|| s.spawn(check_ffmpeg));
		let files = list(&roots, similar, progress);
		if let Some(t) = tools {
			t.join().unwrap()?;
		}
		let device = device.map(|d| d.join().unwrap()).transpose()?;
		anyhow::Ok((device, files?))
	})?;
	let (entries, mut records, mut cache) = files;
	let load = device
		.as_ref()
		.map(|dev| move || Dino::load(&weights(progress)?, dev));
	analyse::run(
		&entries,
		&mut records,
		&mut cache,
		load.as_ref().map(|l| l as _),
		&settings.options,
		progress,
	)?;
	for (e, r) in entries.iter().zip(&records) {
		if r.failed {
			// Quoted, so a name can't send a terminal commands.
			progress.note(format!(
				"Could not be decoded: {:?}",
				e.path
			));
		}
	}
	let groups = group::build(
		&entries,
		&records,
		&cache,
		device.as_ref(),
		&settings.thresholds,
		progress,
	)?;
	Ok((Found { entries, records }, groups))
}

/// The files under `roots`, with what the cache knows of them.
fn list(
	roots: &[PathBuf],
	embeds: bool,
	progress: &Progress,
) -> Result<(Vec<Entry>, Vec<Record>, Cache)> {
	let mut cache = Cache::open(&cache_dir()?.join("cache.sqlite"))?;
	let (walk, cached) = thread::scope(|s| {
		let walk = s.spawn(|| scan::walk(roots));
		let cached = cache.load(roots, embeds);
		(walk.join().unwrap(), cached)
	});
	let (Walk { entries, missed }, mut cached) = (walk, cached?);
	for (path, why) in &missed {
		progress.note(format!("{path:?}: {}", why.escape_debug()));
	}
	let records = entries
		.iter()
		.map(|e| match cached.remove(&e.path) {
			Some(r) if r.size == e.size && r.mtime == e.mtime => r,
			_ => Record::fresh(e.size, e.mtime),
		})
		.collect();
	// What is left are files the walk no longer found.
	cache.forget(cached.into_keys().filter(|path| {
		!missed.iter().any(|(m, _)| path.starts_with(m))
	}))?;
	Ok((entries, records, cache))
}

/// Has the GPU library remember the kernels it compiled and which of them ran
/// fastest. Working that out takes it far longer than most repeat scans. Left
/// to itself it would look for settings in the current directory, and put the
/// results there too inside a Cargo project.
fn remember_kernels() -> Result<()> {
	let mut config = CubeClRuntimeConfig::default();
	config.environment.path =
		CacheConfig::Directory(cache_dir()?.join("kernels"));
	config.compilation.cache = true;
	// Refused after the first scan, which has set it already.
	CubeClRuntimeConfig::try_set(config);
	Ok(())
}

/// The first discrete, else integrated, Vulkan GPU. Software rasterisers
/// such as lavapipe are skipped: they would take hours.
fn gpu() -> Result<Device> {
	remember_kernels()?;
	for kind in [DeviceKind::DiscreteGpu(0), DeviceKind::IntegratedGpu(0)] {
		let dev = Device::wgpu_options()
			.graphics_api(WgpuBackend::Vulkan)
			.device_kind(kind)
			.init();
		if let Ok(dev) = dev {
			return Ok(dev);
		}
	}
	bail!("no Vulkan GPU found; similarity matching needs one \
		(--exact works without)")
}

fn check_ffmpeg() -> Result<()> {
	let runs = |tool: &str| {
		Command::new(tool)
			.arg("-version")
			.stdout(Stdio::null())
			.stderr(Stdio::null())
			.status()
			.is_ok_and(|s| s.success())
	};
	if !runs("ffmpeg") || !runs("ffprobe") {
		bail!("ffmpeg and ffprobe are needed for similarity \
			matching (--exact works without)");
	}
	Ok(())
}

fn sha256(path: &Path) -> Result<String> {
	let mut f = std::fs::File::open(path)?;
	let mut h = Sha256::new();
	let mut buf = vec![0u8; 1 << 20];
	loop {
		let n = f.read(&mut buf)?;
		if n == 0 {
			break;
		}
		h.update(&buf[..n]);
	}
	Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Fetches the pinned DINOv2 weights on first use.
fn weights(progress: &Progress) -> Result<PathBuf> {
	let dir = cache_dir()?;
	let path = dir.join("dinov2-base.safetensors");
	if path.exists() {
		return Ok(path);
	}
	std::fs::create_dir_all(&dir)?;
	let part = path.with_extension("part");
	download(&part, progress)?;
	if sha256(&part)? != WEIGHTS_SHA256 {
		std::fs::remove_file(&part).ok();
		bail!("downloaded weights failed their checksum");
	}
	std::fs::rename(&part, &path)?;
	Ok(path)
}

fn download(part: &Path, progress: &Progress) -> Result<()> {
	progress.begin(Stage::Download, 1, WEIGHTS_LEN);
	std::fs::remove_file(part).ok();
	let mut curl = Command::new("curl")
		.args(["-fsSL", "-o"])
		.arg(part)
		.arg(WEIGHTS_URL)
		.stdin(Stdio::null())
		.spawn()
		.context("running curl")?;
	let mut seen = 0;
	loop {
		let done = curl.try_wait()?;
		let len = part.metadata().map_or(0, |m| m.len());
		progress.add(Stage::Download, 0, len.saturating_sub(seen));
		seen = seen.max(len);
		match done {
			Some(status) if status.success() => break,
			Some(_) => bail!("weights download failed"),
			None => thread::sleep(Duration::from_millis(200)),
		}
	}
	progress.add(Stage::Download, 1, 0);
	Ok(())
}
