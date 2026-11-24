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
};

#[derive(Default)]
pub struct Metadata {
    pub srgb: Option<SrgbRenderingIntent>,
    pub icc: Option<Vec<u8>>,
    pub dimensions: Option<PixelDimensions>,
}

/// # Errors
/// Reports unreadable files, corrupt PNG data and unsupported image formats.
pub fn read(path: &Path) -> Result<(Frame, Metadata)> {
    let mut decoder = Decoder::new(BufReader::new(File::open(path)?));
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
        .ok_or_else(|| anyhow::anyhow!("image too large"))?;
    let mut pixels = vec![[0u8; 4]; count];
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
    publish(path, true, |file| write_to(file, frame, metadata))
}

/// Creates `path` by writing into a new temporary file beside it, then
/// linking that file to `path`, which fails if the name exists, or with
/// `replace` renaming it over `path`. A failed write leaves nothing under
/// `path`, and neither step writes through a symlink at `path`: a rename
/// replaces the link itself.
/// # Errors
/// Reports an existing `path` (unless `replace`), and errors from creating
/// the temporary file, from `write`, and from linking or renaming.
pub fn publish(path: &Path, replace: bool, write: impl FnOnce(File) -> Result<()>) -> Result<()> {
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    // Short, so a long output name cannot push it past a 255-byte name limit.
    let temp = dir.join(format!(".stitch-{}.tmp", std::process::id()));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .with_context(|| format!("creating {}", temp.display()))?;
    let written = write(file)
        .with_context(|| format!("writing {}", temp.display()))
        .and_then(|()| {
            let placed = if replace {
                fs::rename(&temp, path)
            } else {
                fs::hard_link(&temp, path)
            };
            placed.map_err(|err| {
                if err.kind() == ErrorKind::AlreadyExists {
                    anyhow!("{} exists; not overwriting", path.display())
                } else {
                    anyhow::Error::new(err).context(format!("creating {}", path.display()))
                }
            })
        });
    if !(replace && written.is_ok()) {
        let removed =
            fs::remove_file(&temp).with_context(|| format!("removing {}", temp.display()));
        written?;
        removed?;
    }
    Ok(())
}

/// Writes into an already opened file.
/// # Errors
/// Reports unsupported dimensions, encoding failures and file write errors.
pub fn write_to(file: File, frame: &Frame, metadata: &Metadata) -> Result<()> {
    let mut info = Info::with_size(frame.width().try_into()?, frame.height().try_into()?);
    info.color_type = ColorType::Rgba;
    info.srgb = metadata.srgb;
    info.icc_profile = metadata.icc.as_deref().map(Cow::Borrowed);
    info.pixel_dims = metadata.dimensions;
    let mut output = BufWriter::new(file);
    let mut encoder = Encoder::with_info(&mut output, info)?;
    encoder.set_compression(Compression::Fast);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(bytemuck::cast_slice(&frame.pixels))?;
    writer.finish()?;
    output.flush()?;
    Ok(())
}
