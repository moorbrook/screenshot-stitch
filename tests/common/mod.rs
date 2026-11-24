//! Hostile PNG bytes shared by the integration tests.

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = u32::try_from(data.len())
        .unwrap_or(0)
        .to_be_bytes()
        .to_vec();
    out.extend(kind);
    out.extend(data);
    let mut body = kind.to_vec();
    body.extend(data);
    out.extend(crc32(&body).to_be_bytes());
    out
}

/// A valid PNG header declaring an 8-bit RGBA image of `width` x `height`,
/// followed by one IDAT of a few compressed bytes and IEND: under 100 bytes
/// however large the declared size.
pub fn header_only_png(width: u32, height: u32) -> Vec<u8> {
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend(height.to_be_bytes());
    ihdr.extend([8, 6, 0, 0, 0]);
    // zlib stream of one stored block holding a filter byte and 7 zeros.
    let mut idat = vec![0x78, 0x01, 0x01, 0x08, 0x00, 0xf7, 0xff];
    idat.extend([0; 8]);
    idat.extend([0x00, 0x00, 0x00, 0x01]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend(chunk(*b"IHDR", &ihdr));
    png.extend(chunk(*b"IDAT", &idat));
    png.extend(chunk(*b"IEND", &[]));
    png
}
