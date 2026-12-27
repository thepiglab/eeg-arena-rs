use crate::error::IoError;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

// MATLAB Level-5 data types
const MI_INT8: u32 = 1;
const MI_UINT8: u32 = 2;
const MI_INT16: u32 = 3;
const MI_UINT16: u32 = 4;
const MI_INT32: u32 = 5;
const MI_UINT32: u32 = 6;
const MI_SINGLE: u32 = 7;
const MI_DOUBLE: u32 = 9;
const MI_INT64: u32 = 12;
const MI_UINT64: u32 = 13;
const MI_MATRIX: u32 = 14;
const MI_COMPRESSED: u32 = 15;
const MI_UTF8: u32 = 16;
const MI_UTF16: u32 = 17;
const MI_UTF32: u32 = 18;

// MATLAB mxArray classes
const MX_CELL_CLASS: u8 = 1;
const MX_STRUCT_CLASS: u8 = 2;
const MX_OBJECT_CLASS: u8 = 3;
const MX_CHAR_CLASS: u8 = 4;
const MX_SPARSE_CLASS: u8 = 5;
const MX_DOUBLE_CLASS: u8 = 6;
const MX_SINGLE_CLASS: u8 = 7;
const MX_INT8_CLASS: u8 = 8;
const MX_UINT8_CLASS: u8 = 9;
const MX_INT16_CLASS: u8 = 10;
const MX_UINT16_CLASS: u8 = 11;
const MX_INT32_CLASS: u8 = 12;
const MX_UINT32_CLASS: u8 = 13;
const MX_INT64_CLASS: u8 = 14;
const MX_UINT64_CLASS: u8 = 15;

/// Parsed MATLAB Level-5 value (recursive support for numeric arrays, strings, cells, and structs).
#[derive(Debug, Clone)]
pub enum MatValue {
    /// Column-major numeric array (stored as `f64` for exact lossless representation of i8..i32, f32, f64).
    Numeric {
        shape: Vec<usize>,
        /// Column-major (Fortran order) elements, matching MATLAB memory layout.
        data_col_major: Vec<f64>,
    },
    /// Character array (rows concatenated or single string; 2D char matrices split into lines via `as_strings`).
    Char {
        shape: Vec<usize>,
        rows: Vec<String>,
    },
    /// Cell array in MATLAB column-major order.
    Cell {
        shape: Vec<usize>,
        elements: Vec<MatValue>,
    },
    /// Struct array: `fields[field_name]` has length `prod(shape)` (1 for a 1x1 scalar struct).
    Struct {
        shape: Vec<usize>,
        fields: BTreeMap<String, Vec<MatValue>>,
    },
    /// Empty or unsupported opaque MATLAB object placeholder.
    Empty,
}

impl MatValue {
    /// Look up field `name` on a 1x1 (or element `0`) MATLAB struct.
    pub fn field(&self, name: &str) -> Option<&MatValue> {
        self.field_at(name, 0)
    }

    /// Look up field `name` at linear struct index `idx`.
    pub fn field_at(&self, name: &str, idx: usize) -> Option<&MatValue> {
        match self {
            MatValue::Struct { fields, .. } => fields.get(name).and_then(|v| v.get(idx)),
            _ => None,
        }
    }

    /// Case-insensitive field lookup on element `idx` of a MATLAB struct.
    pub fn field_ci_at(&self, name: &str, idx: usize) -> Option<&MatValue> {
        match self {
            MatValue::Struct { fields, .. } => fields
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .and_then(|(_, v)| v.get(idx)),
            _ => None,
        }
    }

    /// Number of struct elements (`prod(shape)`) or cell elements or numeric elements.
    pub fn len(&self) -> usize {
        match self {
            MatValue::Numeric { data_col_major, .. } => data_col_major.len(),
            MatValue::Char { rows, .. } => rows.len(),
            MatValue::Cell { elements, .. } => elements.len(),
            MatValue::Struct { shape, .. } => shape.iter().product(),
            MatValue::Empty => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Extract a scalar `f64` from a 1-element numeric array.
    pub fn as_scalar_f64(&self) -> Option<f64> {
        match self {
            MatValue::Numeric { data_col_major, .. } if !data_col_major.is_empty() => {
                Some(data_col_major[0])
            }
            MatValue::Cell { elements, .. } if elements.len() == 1 => elements[0].as_scalar_f64(),
            _ => None,
        }
    }

    /// Extract flattened numeric vector (`f64`).
    pub fn as_f64_vec(&self) -> Option<&[f64]> {
        match self {
            MatValue::Numeric { data_col_major, .. } => Some(data_col_major.as_slice()),
            _ => None,
        }
    }

    /// Extract flattened integer vector (`i64`, rounded).
    pub fn as_i64_vec(&self) -> Option<Vec<i64>> {
        self.as_f64_vec()
            .map(|v| v.iter().map(|&x| x.round() as i64).collect())
    }

    /// Extract 2D numeric matrix shape `(nrows, ncols)` and column-major data.
    pub fn as_2d_col_major(&self) -> Option<(usize, usize, &[f64])> {
        match self {
            MatValue::Numeric {
                shape,
                data_col_major,
            } => {
                if shape.len() == 2 {
                    Some((shape[0], shape[1], data_col_major.as_slice()))
                } else if shape.len() == 1 {
                    Some((shape[0], 1, data_col_major.as_slice()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Convert a 2D MATLAB numeric matrix into row-major `[C, T]` `f32` samples.
    /// If `rows_are_channels` is true, input shape is `(C, T)`; otherwise input shape is `(T, C)`
    /// (MATLAB standard for EEG like `cnt` `(T, 59)` -> transposed to `[59, T]`).
    pub fn to_ct_f32(&self, rows_are_channels: bool) -> Result<(Vec<f32>, usize, usize), IoError> {
        let (nrows, ncols, col_major) = self
            .as_2d_col_major()
            .ok_or_else(|| IoError::MatParse("expected 2D numeric matrix".into()))?;
        if nrows * ncols != col_major.len() {
            return Err(IoError::MatParse(format!(
                "matrix shape ({}, {}) does not match len {}",
                nrows,
                ncols,
                col_major.len()
            )));
        }
        if rows_are_channels {
            let (c, t) = (nrows, ncols);
            let mut out = vec![0.0f32; c * t];
            for col in 0..t {
                let src_base = col * c;
                for row in 0..c {
                    out[row * t + col] = col_major[src_base + row] as f32;
                }
            }
            Ok((out, c, t))
        } else {
            // Input is (T, C) in column-major order: column `ch` is ALREADY contiguous length `T`!
            let (t, c) = (nrows, ncols);
            let mut out = Vec::with_capacity(c * t);
            for &v in col_major {
                out.push(v as f32);
            }
            Ok((out, c, t))
        }
    }

    /// Extract a single string (trimming trailing whitespace).
    pub fn as_string(&self) -> Option<String> {
        match self {
            MatValue::Char { rows, .. } => {
                if rows.is_empty() {
                    Some(String::new())
                } else {
                    Some(rows[0].trim().to_string())
                }
            }
            MatValue::Cell { elements, .. } if elements.len() == 1 => elements[0].as_string(),
            _ => None,
        }
    }

    /// Extract a flat list of strings from a cell array of strings or a 2D char matrix.
    pub fn as_string_vec(&self) -> Option<Vec<String>> {
        match self {
            MatValue::Char { rows, .. } => {
                Some(rows.iter().map(|s| s.trim().to_string()).collect())
            }
            MatValue::Cell { elements, .. } => {
                let mut out = Vec::with_capacity(elements.len());
                for el in elements {
                    if let Some(s) = el.as_string() {
                        out.push(s);
                    } else if let Some(v) = el.as_scalar_f64() {
                        out.push(format!("{}", v));
                    } else {
                        out.push(String::new());
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }
}

/// Parsed MATLAB Level-5 `.mat` file (map from top-level variable name to `MatValue`).
#[derive(Debug, Clone)]
pub struct MatFile {
    pub description: String,
    pub variables: BTreeMap<String, MatValue>,
}

impl MatFile {
    pub fn get(&self, name: &str) -> Option<&MatValue> {
        self.variables.get(name)
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
    le: bool,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8], le: bool) -> Self {
        Self { buf, pos: 0, le }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], IoError> {
        if self.pos + n > self.buf.len() {
            return Err(IoError::MatParse(format!(
                "unexpected EOF reading {} bytes at offset {} (len={})",
                n,
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn align8(&mut self) {
        let rem = self.pos % 8;
        if rem != 0 {
            self.pos = (self.pos + (8 - rem)).min(self.buf.len());
        }
    }

    fn read_u32(&mut self) -> Result<u32, IoError> {
        let b = self.read_bytes(4)?;
        Ok(if self.le {
            u32::from_le_bytes(b.try_into().unwrap())
        } else {
            u32::from_be_bytes(b.try_into().unwrap())
        })
    }

    /// Read a MATLAB data element tag (supports both normal 8-byte tags and 4-byte small data elements).
    /// Returns `(data_type, payload_bytes, is_small)` and advances cursor past padding!
    fn read_element(&mut self) -> Result<(u32, &'a [u8]), IoError> {
        let first_u32 = self.read_u32()?;
        let upper = (first_u32 >> 16) & 0xFFFF;
        if upper != 0 {
            // Small Data Element (SDE): upper 16 bits = num_bytes (0..=4), lower 16 bits = data_type
            let nbytes = upper as usize;
            let dtype = first_u32 & 0xFFFF;
            if nbytes > 4 {
                return Err(IoError::MatParse(format!(
                    "invalid SDE byte count {} > 4",
                    nbytes
                )));
            }
            let raw4 = self.read_bytes(4)?;
            Ok((dtype, &raw4[..nbytes]))
        } else {
            let dtype = first_u32;
            let nbytes = self.read_u32()? as usize;
            let data = self.read_bytes(nbytes)?;
            // Pad to 8-byte boundary (except miCOMPRESSED whose stream may end unaligned at EOF)
            if dtype != MI_COMPRESSED {
                let pad = (8 - (nbytes % 8)) % 8;
                if self.pos + pad <= self.buf.len() {
                    self.pos += pad;
                }
            }
            Ok((dtype, data))
        }
    }
}

fn decode_numeric_bytes(dtype: u32, raw: &[u8], le: bool) -> Result<Vec<f64>, IoError> {
    let mut out = Vec::new();
    match dtype {
        MI_INT8 => {
            out.reserve(raw.len());
            for &b in raw {
                out.push((b as i8) as f64);
            }
        }
        MI_UINT8 => {
            out.reserve(raw.len());
            for &b in raw {
                out.push(b as f64);
            }
        }
        MI_INT16 => {
            out.reserve(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let v = if le {
                    i16::from_le_bytes([ch[0], ch[1]])
                } else {
                    i16::from_be_bytes([ch[0], ch[1]])
                };
                out.push(v as f64);
            }
        }
        MI_UINT16 => {
            out.reserve(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let v = if le {
                    u16::from_le_bytes([ch[0], ch[1]])
                } else {
                    u16::from_be_bytes([ch[0], ch[1]])
                };
                out.push(v as f64);
            }
        }
        MI_INT32 => {
            out.reserve(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = if le {
                    i32::from_le_bytes(ch.try_into().unwrap())
                } else {
                    i32::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v as f64);
            }
        }
        MI_UINT32 => {
            out.reserve(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = if le {
                    u32::from_le_bytes(ch.try_into().unwrap())
                } else {
                    u32::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v as f64);
            }
        }
        MI_INT64 => {
            out.reserve(raw.len() / 8);
            for ch in raw.chunks_exact(8) {
                let v = if le {
                    i64::from_le_bytes(ch.try_into().unwrap())
                } else {
                    i64::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v as f64);
            }
        }
        MI_UINT64 => {
            out.reserve(raw.len() / 8);
            for ch in raw.chunks_exact(8) {
                let v = if le {
                    u64::from_le_bytes(ch.try_into().unwrap())
                } else {
                    u64::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v as f64);
            }
        }
        MI_SINGLE => {
            out.reserve(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = if le {
                    f32::from_le_bytes(ch.try_into().unwrap())
                } else {
                    f32::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v as f64);
            }
        }
        MI_DOUBLE => {
            out.reserve(raw.len() / 8);
            for ch in raw.chunks_exact(8) {
                let v = if le {
                    f64::from_le_bytes(ch.try_into().unwrap())
                } else {
                    f64::from_be_bytes(ch.try_into().unwrap())
                };
                out.push(v);
            }
        }
        other => {
            return Err(IoError::MatParse(format!(
                "unsupported numeric data type {} in miMATRIX",
                other
            )));
        }
    }
    Ok(out)
}

fn decode_char_units(dtype: u32, raw: &[u8], le: bool) -> Vec<char> {
    match dtype {
        MI_UTF8 | MI_UINT8 | MI_INT8 => String::from_utf8_lossy(raw).chars().collect(),
        MI_UTF16 | MI_UINT16 | MI_INT16 => {
            let units: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| {
                    if le {
                        u16::from_le_bytes([c[0], c[1]])
                    } else {
                        u16::from_be_bytes([c[0], c[1]])
                    }
                })
                .collect();
            String::from_utf16_lossy(&units).chars().collect()
        }
        MI_UTF32 | MI_UINT32 | MI_INT32 => raw
            .chunks_exact(4)
            .map(|c| {
                let cp = if le {
                    u32::from_le_bytes(c.try_into().unwrap())
                } else {
                    u32::from_be_bytes(c.try_into().unwrap())
                };
                char::from_u32(cp).unwrap_or('?')
            })
            .collect(),
        _ => raw.iter().map(|&b| b as char).collect(),
    }
}

fn parse_mi_matrix(payload: &[u8], le: bool) -> Result<(String, MatValue), IoError> {
    if payload.is_empty() {
        return Ok((String::new(), MatValue::Empty));
    }
    let mut cur = Cursor::new(payload, le);

    // 1. Array Flags (8 bytes -> two u32)
    let (_flags_dt, flags_raw) = cur.read_element()?;
    if flags_raw.len() < 8 {
        return Err(IoError::MatParse("miMATRIX array flags shorter than 8 bytes".into()));
    }
    let flags0 = if le {
        u32::from_le_bytes(flags_raw[0..4].try_into().unwrap())
    } else {
        u32::from_be_bytes(flags_raw[0..4].try_into().unwrap())
    };
    let mx_class = (flags0 & 0xFF) as u8;
    let is_complex = ((flags0 >> 11) & 1) != 0;

    // 2. Dimensions Array (i32[])
    let (_dim_dt, dim_raw) = cur.read_element()?;
    let mut shape = Vec::with_capacity(dim_raw.len() / 4);
    for ch in dim_raw.chunks_exact(4) {
        let d = if le {
            i32::from_le_bytes(ch.try_into().unwrap())
        } else {
            i32::from_be_bytes(ch.try_into().unwrap())
        };
        shape.push(d.max(0) as usize);
    }
    let total_elems: usize = shape.iter().product();

    // 3. Array Name (miINT8)
    let (_name_dt, name_raw) = cur.read_element()?;
    let var_name = String::from_utf8_lossy(name_raw)
        .trim_end_matches('\0')
        .to_string();

    // 4. Class-specific payload
    let val = match mx_class {
        MX_DOUBLE_CLASS | MX_SINGLE_CLASS | MX_INT8_CLASS | MX_UINT8_CLASS | MX_INT16_CLASS
        | MX_UINT16_CLASS | MX_INT32_CLASS | MX_UINT32_CLASS | MX_INT64_CLASS
        | MX_UINT64_CLASS => {
            if total_elems == 0 || cur.remaining() == 0 {
                MatValue::Numeric {
                    shape,
                    data_col_major: Vec::new(),
                }
            } else {
                let (pr_dt, pr_raw) = cur.read_element()?;
                let data_col_major = decode_numeric_bytes(pr_dt, pr_raw, le)?;
                if is_complex && cur.remaining() > 0 {
                    let _ = cur.read_element()?; // skip imaginary part
                }
                MatValue::Numeric {
                    shape,
                    data_col_major,
                }
            }
        }
        MX_CHAR_CLASS => {
            if total_elems == 0 || cur.remaining() == 0 {
                MatValue::Char {
                    shape,
                    rows: Vec::new(),
                }
            } else {
                let (ch_dt, ch_raw) = cur.read_element()?;
                let chars = decode_char_units(ch_dt, ch_raw, le);
                let nrows = shape.first().copied().unwrap_or(1);
                let ncols = if shape.len() >= 2 { shape[1] } else { chars.len() };
                let mut rows = Vec::with_capacity(nrows);
                for r in 0..nrows {
                    let mut s = String::with_capacity(ncols);
                    for c in 0..ncols {
                        let idx = c * nrows + r; // column-major!
                        if let Some(&ch) = chars.get(idx) {
                            if ch != '\0' {
                                s.push(ch);
                            }
                        }
                    }
                    rows.push(s);
                }
                MatValue::Char { shape, rows }
            }
        }
        MX_CELL_CLASS => {
            let mut elements = Vec::with_capacity(total_elems);
            for _ in 0..total_elems {
                if cur.remaining() < 4 {
                    elements.push(MatValue::Empty);
                    continue;
                }
                let (el_dt, el_raw) = cur.read_element()?;
                if el_dt == MI_MATRIX {
                    let (_, el_val) = parse_mi_matrix(el_raw, le)?;
                    elements.push(el_val);
                } else {
                    elements.push(MatValue::Empty);
                }
            }
            MatValue::Cell { shape, elements }
        }
        MX_STRUCT_CLASS | MX_OBJECT_CLASS => {
            if mx_class == MX_OBJECT_CLASS {
                // Skip class name subelement for mxOBJECT_CLASS
                let _ = cur.read_element()?;
            }
            // Field name length (i32)
            let (_fnl_dt, fnl_raw) = cur.read_element()?;
            let field_name_len = if fnl_raw.len() >= 4 {
                (if le {
                    i32::from_le_bytes(fnl_raw[0..4].try_into().unwrap())
                } else {
                    i32::from_be_bytes(fnl_raw[0..4].try_into().unwrap())
                }) as usize
            } else {
                32
            };
            // Field names (miINT8, n_fields * field_name_len bytes)
            let (_fn_dt, fn_raw) = cur.read_element()?;
            let mut field_names = Vec::new();
            if field_name_len > 0 {
                for chunk in fn_raw.chunks_exact(field_name_len) {
                    let end = chunk.iter().position(|&b| b == 0).unwrap_or(chunk.len());
                    let fname = String::from_utf8_lossy(&chunk[..end]).to_string();
                    field_names.push(fname);
                }
            }
            let mut fields: BTreeMap<String, Vec<MatValue>> = BTreeMap::new();
            for fname in &field_names {
                fields.insert(fname.clone(), Vec::with_capacity(total_elems));
            }
            // Struct field data stored element-major (for each struct element, for each field)
            for _elem in 0..total_elems {
                for fname in &field_names {
                    let v = if cur.remaining() >= 4 {
                        let (el_dt, el_raw) = cur.read_element()?;
                        if el_dt == MI_MATRIX {
                            parse_mi_matrix(el_raw, le)?.1
                        } else {
                            MatValue::Empty
                        }
                    } else {
                        MatValue::Empty
                    };
                    if let Some(vec) = fields.get_mut(fname) {
                        vec.push(v);
                    }
                }
            }
            MatValue::Struct { shape, fields }
        }
        MX_SPARSE_CLASS => MatValue::Empty,
        _ => MatValue::Empty,
    };

    Ok((var_name, val))
}

/// Pure-Rust MATLAB Level-5 `.mat` file reader (supports both uncompressed and zlib-compressed
/// `miMATRIX` variables, numeric arrays, strings, cell arrays, and nested structs).
pub fn read_mat5_file(path: &Path) -> Result<MatFile, IoError> {
    let mut file = File::open(path)?;
    let mut all = Vec::new();
    file.read_to_end(&mut all)?;
    read_mat5_bytes(&all)
}

pub fn read_mat5_bytes(all: &[u8]) -> Result<MatFile, IoError> {
    if all.len() < 128 {
        return Err(IoError::MatParse(
            "file shorter than 128-byte MATLAB Level-5 header".into(),
        ));
    }
    let description = String::from_utf8_lossy(&all[0..116])
        .trim_end_matches('\0')
        .trim()
        .to_string();

    let endian = &all[126..128];
    let le = match endian {
        b"IM" => true,
        b"MI" => false,
        other => {
            return Err(IoError::MatParse(format!(
                "invalid MATLAB Level-5 endian indicator {:?} (note: MATLAB v7.3 HDF5 .mat files are not Level-5)",
                other
            )));
        }
    };

    let mut cur = Cursor::new(&all[128..], le);
    let mut variables = BTreeMap::new();

    while cur.remaining() >= 8 {
        let (dtype, payload) = cur.read_element()?;
        match dtype {
            MI_MATRIX => {
                let (name, val) = parse_mi_matrix(payload, le)?;
                if !name.is_empty() {
                    variables.insert(name, val);
                }
            }
            MI_COMPRESSED => {
                let mut decoder = ZlibDecoder::new(payload);
                let mut decompressed = Vec::new();
                decoder.read_to_end(&mut decompressed).map_err(|e| {
                    IoError::MatParse(format!("zlib decompression of miCOMPRESSED failed: {}", e))
                })?;
                let mut sub = Cursor::new(&decompressed, le);
                if sub.remaining() >= 8 {
                    let (sub_dt, sub_payload) = sub.read_element()?;
                    if sub_dt == MI_MATRIX {
                        let (name, val) = parse_mi_matrix(sub_payload, le)?;
                        if !name.is_empty() {
                            variables.insert(name, val);
                        }
                    }
                }
            }
            _ => {
                // Skip non-matrix top-level elements (e.g. subsystem data)
                cur.align8();
            }
        }
    }

    Ok(MatFile {
        description,
        variables,
    })
}

// =========================================================================
// Pure-Rust MATLAB Level-5 Writer (for deterministic unit tests & fixtures)
// =========================================================================

fn write_element(out: &mut Vec<u8>, dtype: u32, payload: &[u8]) {
    out.extend_from_slice(&dtype.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let pad = (8 - (payload.len() % 8)) % 8;
    out.extend(std::iter::repeat_n(0u8, pad));
}

fn encode_mi_matrix(name: &str, val: &MatValue) -> Vec<u8> {
    let mut body = Vec::new();
    let push_header = |dst: &mut Vec<u8>, mx_class: u8, shape: &[usize], name: &str| {
        let mut flags = [0u8; 8];
        flags[0] = mx_class;
        write_element(dst, MI_UINT32, &flags);

        let mut dims = Vec::with_capacity(shape.len() * 4);
        for &d in shape {
            dims.extend_from_slice(&(d as i32).to_le_bytes());
        }
        write_element(dst, MI_INT32, &dims);
        write_element(dst, MI_INT8, name.as_bytes());
    };

    match val {
        MatValue::Numeric {
            shape,
            data_col_major,
        } => {
            let sh = if shape.len() < 2 {
                vec![shape.first().copied().unwrap_or(0), 1]
            } else {
                shape.clone()
            };
            push_header(&mut body, MX_DOUBLE_CLASS, &sh, name);
            let mut raw = Vec::with_capacity(data_col_major.len() * 8);
            for &x in data_col_major {
                raw.extend_from_slice(&x.to_le_bytes());
            }
            write_element(&mut body, MI_DOUBLE, &raw);
        }
        MatValue::Char { shape, rows } => {
            let nrows = rows.len().max(1);
            let ncols = rows.iter().map(|s| s.chars().count()).max().unwrap_or(0);
            let sh = if shape.len() == 2 {
                shape.clone()
            } else {
                vec![nrows, ncols]
            };
            push_header(&mut body, MX_CHAR_CLASS, &sh, name);
            let mut raw = Vec::with_capacity(sh[0] * sh[1] * 2);
            for c in 0..sh[1] {
                for r in 0..sh[0] {
                    let ch = rows
                        .get(r)
                        .and_then(|s| s.chars().nth(c))
                        .unwrap_or(' ') as u16;
                    raw.extend_from_slice(&ch.to_le_bytes());
                }
            }
            write_element(&mut body, MI_UTF16, &raw);
        }
        MatValue::Cell { shape, elements } => {
            let sh = if shape.len() < 2 {
                vec![1, elements.len()]
            } else {
                shape.clone()
            };
            push_header(&mut body, MX_CELL_CLASS, &sh, name);
            for el in elements {
                let encoded = encode_mi_matrix("", el);
                write_element(&mut body, MI_MATRIX, &encoded);
            }
        }
        MatValue::Struct { shape, fields } => {
            let sh = if shape.len() < 2 {
                vec![1, 1]
            } else {
                shape.clone()
            };
            let n_elems: usize = sh.iter().product();
            push_header(&mut body, MX_STRUCT_CLASS, &sh, name);
            let field_name_len = 32usize;
            write_element(&mut body, MI_INT32, &(field_name_len as i32).to_le_bytes());
            let mut fn_buf = Vec::with_capacity(fields.len() * field_name_len);
            let keys: Vec<&String> = fields.keys().collect();
            for k in &keys {
                let mut slot = [0u8; 32];
                let kb = k.as_bytes();
                let n = kb.len().min(31);
                slot[..n].copy_from_slice(&kb[..n]);
                fn_buf.extend_from_slice(&slot);
            }
            write_element(&mut body, MI_INT8, &fn_buf);
            for idx in 0..n_elems {
                for k in &keys {
                    let el = fields
                        .get(*k)
                        .and_then(|v| v.get(idx))
                        .unwrap_or(&MatValue::Empty);
                    let encoded = encode_mi_matrix("", el);
                    write_element(&mut body, MI_MATRIX, &encoded);
                }
            }
        }
        MatValue::Empty => {
            push_header(&mut body, MX_DOUBLE_CLASS, &[0, 0], name);
            write_element(&mut body, MI_DOUBLE, &[]);
        }
    }

    body
}

/// Write a valid MATLAB Level-5 `.mat` file (optionally zlib-compressed per variable).
pub fn write_mat5_file(
    path: &Path,
    variables: &BTreeMap<String, MatValue>,
    compress: bool,
) -> Result<(), IoError> {
    let mut out = vec![0u8; 128];
    let desc = b"MATLAB 5.0 MAT-file, Created by eeg-arena-rs";
    out[..desc.len()].copy_from_slice(desc);
    for b in &mut out[desc.len()..116] {
        *b = b' ';
    }
    out[124..126].copy_from_slice(&0x0100u16.to_le_bytes());
    out[126..128].copy_from_slice(b"IM");

    for (name, val) in variables {
        let matrix_body = encode_mi_matrix(name, val);
        if compress {
            let mut full_el = Vec::with_capacity(8 + matrix_body.len() + 8);
            write_element(&mut full_el, MI_MATRIX, &matrix_body);
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&full_el)?;
            let compressed = enc.finish()?;
            out.extend_from_slice(&MI_COMPRESSED.to_le_bytes());
            out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            out.extend_from_slice(&compressed);
        } else {
            write_element(&mut out, MI_MATRIX, &matrix_body);
        }
    }

    let mut f = File::create(path)?;
    f.write_all(&out)?;
    f.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mat5_compressed_struct_cell_and_matrix_roundtrip() {
        let dir = std::env::temp_dir().join(format!("arena_mat5_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nested.mat");

        // Build a BCIC-IV-1-like nested .mat: cnt (T=4, C=2), mrk.pos, mrk.y, nfo.fs, nfo.clab
        let mut mrk_fields = BTreeMap::new();
        mrk_fields.insert(
            "pos".into(),
            vec![MatValue::Numeric {
                shape: vec![1, 2],
                data_col_major: vec![100.0, 500.0],
            }],
        );
        mrk_fields.insert(
            "y".into(),
            vec![MatValue::Numeric {
                shape: vec![1, 2],
                data_col_major: vec![-1.0, 1.0],
            }],
        );

        let mut nfo_fields = BTreeMap::new();
        nfo_fields.insert(
            "fs".into(),
            vec![MatValue::Numeric {
                shape: vec![1, 1],
                data_col_major: vec![1000.0],
            }],
        );
        nfo_fields.insert(
            "clab".into(),
            vec![MatValue::Cell {
                shape: vec![1, 2],
                elements: vec![
                    MatValue::Char {
                        shape: vec![1, 3],
                        rows: vec!["C3 ".into()],
                    },
                    MatValue::Char {
                        shape: vec![1, 4],
                        rows: vec!["CFC7".into()],
                    },
                ],
            }],
        );

        let mut vars = BTreeMap::new();
        vars.insert(
            "cnt".into(),
            MatValue::Numeric {
                shape: vec![4, 2],
                // col 0 (C3): [10, 20, 30, 40], col 1 (CFC7): [-5, -15, -25, -35]
                data_col_major: vec![10.0, 20.0, 30.0, 40.0, -5.0, -15.0, -25.0, -35.0],
            },
        );
        vars.insert(
            "mrk".into(),
            MatValue::Struct {
                shape: vec![1, 1],
                fields: mrk_fields,
            },
        );
        vars.insert(
            "nfo".into(),
            MatValue::Struct {
                shape: vec![1, 1],
                fields: nfo_fields,
            },
        );

        write_mat5_file(&path, &vars, true).unwrap();
        let mat = read_mat5_file(&path).unwrap();

        let (ct, c, t) = mat.get("cnt").unwrap().to_ct_f32(false).unwrap();
        assert_eq!((c, t), (2, 4));
        assert_eq!(ct, vec![10.0, 20.0, 30.0, 40.0, -5.0, -15.0, -25.0, -35.0]);

        let mrk = mat.get("mrk").unwrap();
        assert_eq!(mrk.field("pos").unwrap().as_i64_vec().unwrap(), vec![100, 500]);
        assert_eq!(mrk.field("y").unwrap().as_i64_vec().unwrap(), vec![-1, 1]);

        let nfo = mat.get("nfo").unwrap();
        assert_eq!(nfo.field("fs").unwrap().as_scalar_f64().unwrap(), 1000.0);
        assert_eq!(
            nfo.field("clab").unwrap().as_string_vec().unwrap(),
            vec!["C3", "CFC7"]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
