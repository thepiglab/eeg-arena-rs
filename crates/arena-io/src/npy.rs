use crate::error::IoError;
use arena_core::atomic_write_bytes;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Pure-Rust NumPy `.npy` (v1.0/v2.0) and raw `.f32` reader/writer.
/// Enables seamless zero-dependency interoperability with Python `numpy.save`/`numpy.load`.

#[derive(Debug, Clone)]
pub struct NpyMatrixF32 {
    pub data: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone)]
pub struct NpyTensorF32 {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Read an arbitrary-rank C-contiguous `.npy` float tensor (`<f4` or `<f8`).
pub fn read_npy_tensor_f32(path: &Path) -> Result<NpyTensorF32, IoError> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let hdr = parse_npy_header(&bytes)?;
    if hdr.fortran_order {
        return Err(IoError::Npy(
            "Fortran-order NPY tensors not supported; save C-contiguous".into(),
        ));
    }
    let n: usize = hdr.shape.iter().product();
    let body = &bytes[hdr.data_offset..];
    let mut data = Vec::with_capacity(n);
    match hdr.descr.as_str() {
        "<f4" | "=f4" | "f4" => {
            if body.len() < n * 4 {
                return Err(IoError::Npy("truncated <f4 tensor payload".into()));
            }
            for chunk in body[..n * 4].chunks_exact(4) {
                data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        "<f8" | "=f8" | "f8" => {
            if body.len() < n * 8 {
                return Err(IoError::Npy("truncated <f8 tensor payload".into()));
            }
            for chunk in body[..n * 8].chunks_exact(8) {
                data.push(f64::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
        }
        other => {
            return Err(IoError::Npy(format!(
                "unsupported tensor dtype '{}'",
                other
            )));
        }
    }
    Ok(NpyTensorF32 {
        shape: hdr.shape,
        data,
    })
}

/// Write an arbitrary-rank C-contiguous `f32` tensor atomically as a NumPy `.npy` v1.0 file.
pub fn write_npy_tensor_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<(), IoError> {
    let expected: usize = shape.iter().product();
    if data.len() != expected {
        return Err(IoError::Npy(format!(
            "tensor len {} != prod({:?}) = {}",
            data.len(),
            shape,
            expected
        )));
    }
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("({})", dims.join(", "))
    };
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': {}, }}",
        shape_str
    );
    let mut hdr = dict.into_bytes();
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(b' ');
    }
    hdr.push(b'\n');
    let mut out = Vec::with_capacity(10 + hdr.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(&hdr);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    atomic_write_bytes(path, &out)?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct NpyArray1D {
    pub as_i64: Vec<i64>,
    pub as_f64: Vec<f64>,
    pub is_integer: bool,
}

struct NpyHeader {
    descr: String,
    fortran_order: bool,
    shape: Vec<usize>,
    data_offset: usize,
}

fn parse_npy_header(bytes: &[u8]) -> Result<NpyHeader, IoError> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(IoError::Npy("missing \\x93NUMPY magic bytes".into()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => {
            let l = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (l, 10usize)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(IoError::Npy("truncated v2/v3 npy header".into()));
            }
            let l = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (l, 12usize)
        }
        _ => {
            return Err(IoError::Npy(format!("unsupported NPY version {}", major)));
        }
    };
    if bytes.len() < hdr_start + hdr_len {
        return Err(IoError::Npy("truncated NPY header dict".into()));
    }
    let hdr_str = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len])
        .map_err(|_| IoError::Npy("non-UTF8 NPY header".into()))?;

    // Extract 'descr': '...'
    let extract_str = |key: &str| -> Result<String, IoError> {
        let needle = format!("'{}':", key);
        let pos = hdr_str
            .find(&needle)
            .ok_or_else(|| IoError::Npy(format!("missing {} in header: {}", key, hdr_str)))?;
        let rest = &hdr_str[pos + needle.len()..];
        let q1 = rest
            .find(['\'', '"'])
            .ok_or_else(|| IoError::Npy(format!("unquoted {}", key)))?;
        let quote = rest.as_bytes()[q1] as char;
        let rest2 = &rest[q1 + 1..];
        let q2 = rest2
            .find(quote)
            .ok_or_else(|| IoError::Npy(format!("unterminated {}", key)))?;
        Ok(rest2[..q2].to_string())
    };

    let descr = extract_str("descr")?;
    let fortran_order = hdr_str.contains("'fortran_order': True");

    // Extract 'shape': (d0, d1, ...)
    let sh_pos = hdr_str
        .find("'shape':")
        .ok_or_else(|| IoError::Npy("missing 'shape' in NPY header".into()))?;
    let rest = &hdr_str[sh_pos + 8..];
    let lp = rest
        .find('(')
        .ok_or_else(|| IoError::Npy("missing '(' in shape".into()))?;
    let rp = rest
        .find(')')
        .ok_or_else(|| IoError::Npy("missing ')' in shape".into()))?;
    let mut shape = Vec::new();
    for tok in rest[lp + 1..rp].split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            let v: usize = t
                .parse()
                .map_err(|_| IoError::Npy(format!("invalid shape dim '{}'", t)))?;
            shape.push(v);
        }
    }

    Ok(NpyHeader {
        descr,
        fortran_order,
        shape,
        data_offset: hdr_start + hdr_len,
    })
}

/// Read a 2D feature matrix from `.npy` (`<f4` or `<f8`, C-contiguous) OR raw `.f32` (with explicit `cols`).
pub fn read_feature_matrix_f32(path: &Path, raw_cols_hint: Option<usize>) -> Result<NpyMatrixF32, IoError> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;

    if bytes.len() >= 6 && &bytes[0..6] == b"\x93NUMPY" {
        let hdr = parse_npy_header(&bytes)?;
        if hdr.fortran_order {
            return Err(IoError::Npy("Fortran-order NPY arrays not supported; save C-contiguous".into()));
        }
        if hdr.shape.len() != 2 {
            return Err(IoError::Npy(format!("expected 2D feature matrix, got shape {:?}", hdr.shape)));
        }
        let (rows, cols) = (hdr.shape[0], hdr.shape[1]);
        let n = rows * cols;
        let body = &bytes[hdr.data_offset..];
        let mut data = Vec::with_capacity(n);
        match hdr.descr.as_str() {
            "<f4" | "=f4" | "f4" => {
                if body.len() < n * 4 {
                    return Err(IoError::Npy("truncated <f4 payload".into()));
                }
                for chunk in body[..n * 4].chunks_exact(4) {
                    data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            "<f8" | "=f8" | "f8" => {
                if body.len() < n * 8 {
                    return Err(IoError::Npy("truncated <f8 payload".into()));
                }
                for chunk in body[..n * 8].chunks_exact(8) {
                    data.push(f64::from_le_bytes(chunk.try_into().unwrap()) as f32);
                }
            }
            other => {
                return Err(IoError::Npy(format!("unsupported feature dtype '{}'", other)));
            }
        }
        Ok(NpyMatrixF32 { data, rows, cols })
    } else {
        // Raw little-endian f32 flat matrix
        let cols = raw_cols_hint.ok_or_else(|| {
            IoError::Npy("raw .f32 feature file requires --dim / cols hint".into())
        })?;
        if bytes.len() % (cols * 4) != 0 {
            return Err(IoError::Npy(format!(
                "raw .f32 size {} not divisible by cols*4 ({})",
                bytes.len(),
                cols * 4
            )));
        }
        let rows = bytes.len() / (cols * 4);
        let mut data = Vec::with_capacity(rows * cols);
        for chunk in bytes.chunks_exact(4) {
            data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(NpyMatrixF32 { data, rows, cols })
    }
}

/// Read a 1D label array from `.npy` (`<i2`, `<i4`, `<i8`, `<u4`, `<u8`, `<f4`, `<f8`).
pub fn read_labels_1d(path: &Path) -> Result<NpyArray1D, IoError> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;

    if bytes.len() >= 6 && &bytes[0..6] == b"\x93NUMPY" {
        let hdr = parse_npy_header(&bytes)?;
        let n: usize = hdr.shape.iter().product();
        let body = &bytes[hdr.data_offset..];
        let mut as_i64 = Vec::with_capacity(n);
        let mut as_f64 = Vec::with_capacity(n);
        let mut is_integer = true;
        match hdr.descr.as_str() {
            "<i2" | "=i2" => {
                for ch in body[..n * 2].chunks_exact(2) {
                    let v = i16::from_le_bytes(ch.try_into().unwrap()) as i64;
                    as_i64.push(v);
                    as_f64.push(v as f64);
                }
            }
            "<i4" | "=i4" => {
                for ch in body[..n * 4].chunks_exact(4) {
                    let v = i32::from_le_bytes(ch.try_into().unwrap()) as i64;
                    as_i64.push(v);
                    as_f64.push(v as f64);
                }
            }
            "<i8" | "=i8" => {
                for ch in body[..n * 8].chunks_exact(8) {
                    let v = i64::from_le_bytes(ch.try_into().unwrap());
                    as_i64.push(v);
                    as_f64.push(v as f64);
                }
            }
            "<u4" | "=u4" => {
                for ch in body[..n * 4].chunks_exact(4) {
                    let v = u32::from_le_bytes(ch.try_into().unwrap()) as i64;
                    as_i64.push(v);
                    as_f64.push(v as f64);
                }
            }
            "<u8" | "=u8" => {
                for ch in body[..n * 8].chunks_exact(8) {
                    let v = u64::from_le_bytes(ch.try_into().unwrap()) as i64;
                    as_i64.push(v);
                    as_f64.push(v as f64);
                }
            }
            "<f4" | "=f4" => {
                is_integer = false;
                for ch in body[..n * 4].chunks_exact(4) {
                    let v = f32::from_le_bytes(ch.try_into().unwrap()) as f64;
                    as_i64.push(v.round() as i64);
                    as_f64.push(v);
                }
            }
            "<f8" | "=f8" => {
                is_integer = false;
                for ch in body[..n * 8].chunks_exact(8) {
                    let v = f64::from_le_bytes(ch.try_into().unwrap());
                    as_i64.push(v.round() as i64);
                    as_f64.push(v);
                }
            }
            other => {
                return Err(IoError::Npy(format!("unsupported label dtype '{}'", other)));
            }
        }
        Ok(NpyArray1D {
            as_i64,
            as_f64,
            is_integer,
        })
    } else {
        // Fallback: plain-text newline-separated numbers or raw .f32
        let text = String::from_utf8(bytes.clone());
        if let Ok(s) = text {
            let mut as_i64 = Vec::new();
            let mut as_f64 = Vec::new();
            let mut is_integer = true;
            for line in s.lines() {
                let l = line.trim();
                if l.is_empty() { continue; }
                if let Ok(iv) = l.parse::<i64>() {
                    as_i64.push(iv);
                    as_f64.push(iv as f64);
                } else if let Ok(fv) = l.parse::<f64>() {
                    is_integer = false;
                    as_i64.push(fv.round() as i64);
                    as_f64.push(fv);
                } else {
                    return Err(IoError::Npy(format!("cannot parse label '{}'", l)));
                }
            }
            return Ok(NpyArray1D { as_i64, as_f64, is_integer });
        }
        Err(IoError::Npy("unrecognized label file format (expected .npy or text)".into()))
    }
}

/// Write a 2D `f32` matrix cleanly as a standard NumPy `.npy` v1.0 file (atomically).
pub fn write_npy_matrix_f32(path: &Path, data: &[f32], rows: usize, cols: usize) -> Result<(), IoError> {
    if data.len() != rows * cols {
        return Err(IoError::Npy(format!(
            "data len {} != rows({}) * cols({})",
            data.len(),
            rows,
            cols
        )));
    }
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}",
        rows, cols
    );
    let mut hdr = dict.into_bytes();
    // Pad with spaces + newline so (10 + hdr.len()) is a multiple of 64 bytes
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(b' ');
    }
    hdr.push(b'\n');

    let mut out = Vec::with_capacity(10 + hdr.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(&hdr);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    atomic_write_bytes(path, &out)?;
    Ok(())
}

/// Write a 1D `i64` label array cleanly as a standard NumPy `.npy` v1.0 file (atomically).
pub fn write_npy_i64_1d(path: &Path, data: &[i64]) -> Result<(), IoError> {
    let dict = format!(
        "{{'descr': '<i8', 'fortran_order': False, 'shape': ({},), }}",
        data.len()
    );
    let mut hdr = dict.into_bytes();
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(b' ');
    }
    hdr.push(b'\n');

    let mut out = Vec::with_capacity(10 + hdr.len() + data.len() * 8);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(&hdr);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    atomic_write_bytes(path, &out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_npy_roundtrip() {
        let dir = std::env::temp_dir().join(format!("arena_npy_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let xp = dir.join("X.npy");
        let yp = dir.join("y.npy");

        let x = vec![1.5f32, -2.25, 3.0, 4.5, 5.125, -6.0];
        let y = vec![0i64, 2, 1];
        write_npy_matrix_f32(&xp, &x, 3, 2).unwrap();
        write_npy_i64_1d(&yp, &y).unwrap();

        let xr = read_feature_matrix_f32(&xp, None).unwrap();
        assert_eq!((xr.rows, xr.cols), (3, 2));
        assert_eq!(xr.data, x);

        let yr = read_labels_1d(&yp).unwrap();
        assert!(yr.is_integer);
        assert_eq!(yr.as_i64, y);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
