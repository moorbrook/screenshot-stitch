//! PNG boundary, including the colour profile and physical pixel dimensions.
use crate::Frame;
use anyhow::{Context, Result, anyhow, ensure};
use png::{
    BitDepth, ColorType, Compression, Decoder, Encoder, Info, PixelDimensions, SrgbRenderingIntent,
};
use std::{
    borrow::Cow,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, ErrorKind, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Default)]
pub struct Metadata {
    pub srgb: Option<SrgbRenderingIntent>,
    pub icc: Option<Vec<u8>>,
    pub dimensions: Option<PixelDimensions>,
}

/// The largest image read, in pixels: 16384 x 16384, 1 GiB of RGBA.
pub const MAX_PIXELS: usize = 1 << 28;

// Opens without blocking, so a FIFO swapped in for a file after a directory
// listing cannot hang a scan, then checks the opened file itself.
fn open(path: &Path) -> Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NONBLOCK);
    let file = options.open(path)?;
    ensure!(file.metadata()?.is_file(), "not a regular file");
    Ok(file)
}

/// # Errors
/// Reports unreadable files, files that are not regular files, corrupt PNG
/// data, unsupported image formats and images over [`MAX_PIXELS`].
pub fn read(path: &Path) -> Result<(Frame, Metadata)> {
    decode(BufReader::new(open(path)?))
}

/// [`read`] over any seekable buffered reader.
/// # Errors
/// Reports corrupt PNG data, unsupported image formats and images over
/// [`MAX_PIXELS`].
pub fn decode<R: std::io::BufRead + std::io::Seek>(input: R) -> Result<(Frame, Metadata)> {
    let mut decoder = Decoder::new(input);
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info()?;
    let info = reader.info();
    ensure!(
        info.bit_depth == BitDepth::Eight
            && matches!(info.color_type, ColorType::Rgb | ColorType::Rgba),
        "unsupported PNG: {:?} {:?}; expected 8-bit RGB or RGBA",
        info.bit_depth,
        info.color_type
    );
    ensure!(
        info.animation_control.is_none(),
        "animated PNG is unsupported"
    );
    let width = usize::try_from(info.width)?;
    let count = width
        .checked_mul(usize::try_from(info.height)?)
        .filter(|&count| count <= MAX_PIXELS)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "image is {}x{}, over the limit of {MAX_PIXELS} pixels",
                info.width,
                info.height
            )
        })?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(count)?;
    pixels.resize(count, [0u8; 4]);
    let output = reader.next_frame(bytemuck::cast_slice_mut(&mut pixels))?;
    if output.color_type == ColorType::Rgb {
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut pixels);
        for i in (0..count).rev() {
            bytes.copy_within(3 * i..3 * i + 3, 4 * i);
            bytes[4 * i + 3] = 255;
        }
    }
    reader.finish()?;
    let info = reader.info();
    let metadata = Metadata {
        srgb: info.srgb,
        icc: info.icc_profile.as_deref().map(<[u8]>::to_vec),
        dimensions: info.pixel_dims,
    };
    Ok((Frame::new(width, pixels)?, metadata))
}

/// # Errors
/// Reports unsupported dimensions, encoding failures and file write errors.
pub fn write(path: &Path, frame: &Frame, metadata: &Metadata) -> Result<()> {
    publish(
        path,
        true,
        |file| write_to(file, frame, metadata),
        || Ok(()),
    )
}

/// Creates `path` by writing into a new temporary file beside it, then
/// linking that file to `path`, which fails if the name exists, or with
/// `replace` renaming it over `path`, keeping a replaced file's permissions.
/// A failed write leaves nothing under `path`, and neither step writes
/// through a symlink at `path`: a rename replaces the link itself.
/// `ready` runs once the file is staged, just before it is published, and
/// can refuse.
/// # Errors
/// Reports an existing `path` (unless `replace`), and errors from creating
/// the temporary file, from `write` or `ready`, and from linking or renaming.
pub fn publish(
    path: &Path,
    replace: bool,
    write: impl FnOnce(File) -> Result<()>,
    ready: impl FnOnce() -> Result<()>,
) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let before = fs::symlink_metadata(path).ok();
    // Never a pipe, device or folder: only a file or a symlink is replaced.
    if let Some(entry) = before.as_ref().filter(|_| replace) {
        ensure!(
            entry.is_file() || entry.is_symlink(),
            "{} is not a regular file; not replacing it",
            path.display()
        );
    }
    let kept = before.as_ref().filter(|m| replace && m.is_file());
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    // A file that replaces another is staged owner-only, so the image is
    // never readable by more users than the old file was while it encodes.
    #[cfg(unix)]
    if kept.is_some() {
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    }
    // Unique per call, so overlapping writes in one process do not collide,
    // and short, so a long output name cannot push it past a 255-byte limit.
    let (temp, file) = loop {
        let name = format!(
            ".stitch-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        // Compared ignoring case, as a case-insensitive file system would.
        if path
            .file_name()
            .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(&name))
        {
            continue;
        }
        let temp = dir.join(name);
        match options.open(&temp) {
            Ok(file) => break (temp, file),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(anyhow::Error::new(err).context(format!("creating {}", temp.display())));
            }
        }
    };
    // Metadata goes through the handle that received the image, never the
    // staging path, which someone sharing the folder could swap.
    let staged = match file.try_clone() {
        Ok(staged) => staged,
        Err(err) => {
            // The staging file was created by this call and holds nothing;
            // the clone error is the one to report.
            let _ = fs::remove_file(&temp);
            return Err(anyhow::Error::new(err).context(format!("opening {}", temp.display())));
        }
    };
    let written = write(file)
        .with_context(|| format!("writing {}", temp.display()))
        .and_then(|()| {
            if replace {
                // Replace only what was there at the start, with its access
                // as it is now; a file that appeared meanwhile is someone's.
                let now = fs::symlink_metadata(path).ok();
                ensure!(
                    before.is_some() || now.is_none(),
                    "{} appeared while stitching; not replacing it",
                    path.display()
                );
                if let Some(old) = now.as_ref().filter(|m| m.is_file()).or(kept) {
                    keep_access(&staged, old)
                        .with_context(|| format!("setting permissions on {}", temp.display()))?;
                }
            }
            ready()?;
            if replace {
                fs::rename(&temp, path).with_context(|| format!("creating {}", path.display()))
            } else {
                link_new(&temp, path)
            }
        });
    let removed = match fs::remove_file(&temp) {
        Err(err) if err.kind() != ErrorKind::NotFound => {
            Err(anyhow::Error::new(err).context(format!("removing {}", temp.display())))
        }
        _ => Ok(()),
    };
    written?;
    removed
}

// Gives the staged file the replaced file's group and mode. Where the group
// cannot be kept, only the owner's bits are, so no one else gains access.
#[cfg(unix)]
fn keep_access(staged: &File, old: &fs::Metadata) -> std::io::Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let mut mode = old.mode() & 0o7777;
    if staged.metadata()?.gid() != old.gid()
        && std::os::unix::fs::fchown(staged, None, Some(old.gid())).is_err()
    {
        mode &= 0o700;
    }
    staged.set_permissions(fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn keep_access(staged: &File, old: &fs::Metadata) -> std::io::Result<()> {
    staged.set_permissions(old.permissions())
}

// Gives `temp` the name `path` only if no file has it.
fn link_new(temp: &Path, path: &Path) -> Result<()> {
    match fs::hard_link(temp, path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            Err(anyhow!("{} exists; not overwriting", path.display()))
        }
        // A file system without hard links (exFAT, FAT): create the name
        // exclusively, which fails if anything has it, a symlink included,
        // and copy the finished image into it.
        Err(_) => {
            let mut out = match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(out) => out,
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                    return Err(anyhow!("{} exists; not overwriting", path.display()));
                }
                Err(err) => {
                    return Err(
                        anyhow::Error::new(err).context(format!("creating {}", path.display()))
                    );
                }
            };
            let copied = File::open(temp)
                .and_then(|mut source| std::io::copy(&mut source, &mut out))
                .and_then(|_| out.flush());
            if let Err(err) = copied {
                // This call created the file, so removing it deletes nothing
                // of anyone else's; the copy error is the one to report.
                let _ = fs::remove_file(path);
                return Err(anyhow::Error::new(err).context(format!("writing {}", path.display())));
            }
            Ok(())
        }
    }
}

/// Encodes into `out`, such as an opened file or a buffer.
/// # Errors
/// Reports unsupported dimensions, encoding failures and file write errors.
pub fn write_to(out: impl Write, frame: &Frame, metadata: &Metadata) -> Result<()> {
    let mut info = Info::with_size(frame.width().try_into()?, frame.height().try_into()?);
    info.color_type = ColorType::Rgba;
    info.srgb = metadata.srgb;
    info.icc_profile = metadata.icc.as_deref().map(Cow::Borrowed);
    info.pixel_dims = metadata.dimensions;
    let mut output = BufWriter::new(out);
    let mut encoder = Encoder::with_info(&mut output, info)?;
    encoder.set_compression(Compression::Fast);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(bytemuck::cast_slice(&frame.pixels))?;
    writer.finish()?;
    output.flush()?;
    Ok(())
}
