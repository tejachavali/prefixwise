//! Images in a block (fingerprint.py's `image_shape` and `pictured_text`): each base64 data string whose bytes are a
//! PNG, JPEG, GIF or WebP image, read as its format and size in pixels from its header. Nothing is decoded beyond
//! the first IMAGE_HEAD_BYTES, and no picture: two pictures of one format and size read alike.

use crate::masks;

const IMAGE_HEAD_BYTES: usize = 192 * 1024;
const IMAGE_MARK: &str = "\u{2}image:";
const SOF: [u8; 13] = [
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
];

fn sextet(c: u8) -> Option<u32> {
    Some(match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' | b'-' => 62,
        b'/' | b'_' => 63,
        _ => return None,
    } as u32)
}

/// Base64 (either alphabet) of a length that is a multiple of 4, as `base64.b64decode(validate=True)` reads it:
/// padding only at the end, at most two. None for anything else.
fn decode(text: &[u8]) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let groups = text.len() / 4;
    for (g, quad) in text.chunks(4).enumerate() {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && g + 1 != groups) {
            return None;
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = n << 6 | sextet(c)?;
        }
        n <<= 6 * pad as u32;
        let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        out.extend_from_slice(&bytes[..3 - pad]);
    }
    Some(out)
}

fn be16(b: &[u8], i: usize) -> usize {
    (b[i] as usize) << 8 | b[i + 1] as usize
}

fn le(b: &[u8], i: usize, n: usize) -> usize {
    (0..n).fold(0, |acc, k| acc | (b[i + k] as usize) << (8 * k))
}

fn jpeg_size(b: &[u8]) -> Option<(usize, usize)> {
    let mut i = 2;
    while i + 9 <= b.len() {
        if b[i] != 0xFF {
            return None;
        }
        let m = b[i + 1];
        if m == 0xFF {
            i += 1;
            continue;
        }
        if m == 0x01 || (0xD0..=0xD7).contains(&m) {
            i += 2;
            continue;
        }
        if SOF.contains(&m) {
            return Some((be16(b, i + 7), be16(b, i + 5)));
        }
        if m == 0xDA {
            return None;
        }
        i += 2 + be16(b, i + 2);
    }
    None
}

/// `image_shape`: an image's format and size as `png:800x600`, from a data string as the data pattern finds it.
pub fn image_shape(data: &str) -> Option<String> {
    let b64 = match data.strip_prefix("data:") {
        Some(rest) => &rest[rest.find(',')? + 1..],
        None => data,
    };
    let head = &b64.as_bytes()[..b64.len().min(IMAGE_HEAD_BYTES * 4 / 3)];
    let b = decode(&head[..head.len() / 4 * 4])?;
    let (kind, size) = if b.len() >= 24 && b[..8] == *b"\x89PNG\r\n\x1a\n" && b[12..16] == *b"IHDR"
    {
        let be32 = |i: usize| (0..4).fold(0usize, |acc, k| acc << 8 | b[i + k] as usize);
        ("png", Some((be32(16), be32(20))))
    } else if b.len() >= 10 && (b[..6] == *b"GIF87a" || b[..6] == *b"GIF89a") {
        ("gif", Some((le(&b, 6, 2), le(&b, 8, 2))))
    } else if b.len() >= 16 && b[..4] == *b"RIFF" && b[8..12] == *b"WEBP" {
        let size = match &b[12..16] {
            b"VP8 " if b.len() >= 30 && b[23..26] == [0x9d, 0x01, 0x2a] => {
                Some((le(&b, 26, 2) & 0x3FFF, le(&b, 28, 2) & 0x3FFF))
            }
            b"VP8L" if b.len() >= 25 && b[20] == 0x2F => {
                let bits = le(&b, 21, 4);
                Some(((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1))
            }
            b"VP8X" if b.len() >= 30 => Some((le(&b, 24, 3) + 1, le(&b, 27, 3) + 1)),
            _ => None,
        };
        ("webp", size)
    } else if b.len() >= 3 && b[..3] == [0xFF, 0xD8, 0xFF] {
        ("jpeg", jpeg_size(&b))
    } else {
        return None;
    };
    match size {
        Some((w, h)) if w > 0 && h > 0 => Some(format!("{kind}:{w}x{h}")),
        _ => None,
    }
}

/// `pictured_text`: canonical JSON text with each image in it replaced by a mark and its format and size; None
/// when the text holds no such image.
pub fn pictured_text(canonical: &str) -> Option<String> {
    if canonical.chars().count() < 1024 {
        return None;
    }
    let mut out = String::with_capacity(canonical.len());
    let mut last = 0;
    let mut found = false;
    for (start, end) in masks::data_spans(canonical) {
        if let Some(shape) = image_shape(&canonical[start..end]) {
            out.push_str(&canonical[last..start]);
            out.push_str(IMAGE_MARK);
            out.push_str(&shape);
            last = end;
            found = true;
        }
    }
    if !found {
        return None;
    }
    out.push_str(&canonical[last..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_reads_padding_only_at_the_end() {
        assert_eq!(decode(b"aGk="), Some(b"hi".to_vec()));
        assert_eq!(decode(b"aA=="), Some(b"h".to_vec()));
        assert_eq!(decode(b"_-8A"), Some(vec![0xff, 0xef, 0x00]));
        assert_eq!(decode(b"aA==aGk="), None);
        assert_eq!(decode(b"aGk"), None);
        assert_eq!(decode(b"a!k="), None);
    }

    #[test]
    fn a_png_header_gives_its_size() {
        let mut png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR".to_vec();
        png.extend_from_slice(&[0, 0, 0, 40, 0, 0, 0, 30, 8, 2, 0, 0, 0]);
        let b64 = {
            let mut s = String::new();
            for chunk in png.chunks(3) {
                let mut n = 0u32;
                for (k, &c) in chunk.iter().enumerate() {
                    n |= (c as u32) << (16 - 8 * k);
                }
                let abc = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                for k in 0..4 {
                    s.push(if k <= chunk.len() {
                        abc[(n >> (18 - 6 * k) & 63) as usize] as char
                    } else {
                        '='
                    });
                }
            }
            s
        };
        assert_eq!(image_shape(&b64).as_deref(), Some("png:40x30"));
        assert_eq!(image_shape("aGk=").as_deref(), None);
    }
}
