//! Stream data and random-access byte sources (`CosSource`) that can stream from paged storage
//! instead of materializing an entire multi-hundred-MiB file on the heap.

use std::any::Any;
use std::borrow::Cow;
use std::ops::{Deref, Range};
use std::sync::{Arc, OnceLock};

const STREAM_WRITE_CHUNK_BYTES: usize = 64 * 1024;

/// Zero-`unsafe`, thread-safe random-access byte source for `cos::Document` (`500 MB–2 GB+` PDFs).
pub trait CosSource: Send + Sync + std::fmt::Debug + 'static {
    /// Total byte length of this PDF source.
    fn len(&self) -> u64;

    /// Returns `true` when `self.len() == 0`.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads up to `dst.len()` bytes starting at `offset` using the source's cache (if any).
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<usize>;

    /// Reads up to `dst.len()` bytes starting at `offset` bypassing LRU caches where supported.
    fn read_at_uncached(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
        self.read_at(offset, dst)
    }

    /// Contiguous in-memory slice if already resident without copying (`None` when paged or overlaid).
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }

    /// Backing `Arc<Vec<u8>>` if this source wraps one directly with no tail overlay.
    fn as_arc_vec(&self) -> Option<&Arc<Vec<u8>>> {
        None
    }

    /// Downcast handle so outer wrappers can recover their concrete source without copying.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
}

impl CosSource for Arc<Vec<u8>> {
    fn len(&self) -> u64 {
        Vec::len(self) as u64
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
        let Ok(off) = usize::try_from(offset) else { return Ok(0) };
        let Some(rest) = self.get(off..) else { return Ok(0) };
        let n = rest.len().min(dst.len());
        dst[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(Vec::as_slice(self))
    }

    fn as_arc_vec(&self) -> Option<&Arc<Vec<u8>>> {
        Some(self)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Prefix-bounded read-only view over an existing [`CosSource`] (e.g. an earlier signed revision)
/// that avoids copying `0..end` onto the heap.
#[derive(Debug)]
pub struct SubCosSource {
    inner: Arc<dyn CosSource>,
    len: u64,
}

impl SubCosSource {
    /// Creates a view covering `0..len.min(inner.len())` of `inner`.
    pub fn prefix(inner: Arc<dyn CosSource>, len: u64) -> Self {
        let len = len.min(inner.len());
        Self { inner, len }
    }
}

impl CosSource for SubCosSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
        if offset >= self.len || dst.is_empty() {
            return Ok(0);
        }
        let want = (self.len - offset).min(dst.len() as u64) as usize;
        self.inner.read_at(offset, &mut dst[..want])
    }

    fn read_at_uncached(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
        if offset >= self.len || dst.is_empty() {
            return Ok(0);
        }
        let want = (self.len - offset).min(dst.len() as u64) as usize;
        self.inner.read_at_uncached(offset, &mut dst[..want])
    }

    fn as_slice(&self) -> Option<&[u8]> {
        let s = self.inner.as_slice()?;
        let end = usize::try_from(self.len).ok()?;
        s.get(..end)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

pub(crate) fn empty_source() -> Arc<dyn CosSource> {
    Arc::new(Arc::new(Vec::<u8>::new()))
}

pub(crate) fn same_source(a: &Arc<dyn CosSource>, b: &Arc<dyn CosSource>) -> bool {
    std::ptr::addr_eq(Arc::as_ptr(a) as *const (), Arc::as_ptr(b) as *const ())
}

pub(crate) fn read_exact_at(source: &dyn CosSource, mut offset: u64, mut dst: &mut [u8], uncached: bool) -> std::io::Result<()> {
    while !dst.is_empty() {
        let n = if uncached { source.read_at_uncached(offset, dst)? } else { source.read_at(offset, dst)? };
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "unexpected EOF while reading CosSource"));
        }
        offset = offset.saturating_add(n as u64);
        dst = &mut dst[n..];
    }
    Ok(())
}

pub(crate) fn read_up_to(source: &dyn CosSource, mut offset: u64, max_len: usize, uncached: bool) -> std::io::Result<Vec<u8>> {
    let total = source.len();
    if offset >= total || max_len == 0 {
        return Ok(Vec::new());
    }
    let avail = usize::try_from(total - offset).unwrap_or(usize::MAX).min(max_len);
    let mut out = vec![0u8; avail];
    let mut filled = 0usize;
    while filled < avail {
        let n = if uncached { source.read_at_uncached(offset, &mut out[filled..])? } else { source.read_at(offset, &mut out[filled..])? };
        if n == 0 {
            break;
        }
        filled += n;
        offset = offset.saturating_add(n as u64);
    }
    out.truncate(filled);
    Ok(out)
}

pub(crate) fn read_stack_window<const N: usize>(
    source: &dyn CosSource,
    mut offset: u64,
    buf: &mut [u8; N],
    uncached: bool,
) -> std::io::Result<usize> {
    let total = source.len();
    if offset >= total {
        return Ok(0);
    }
    let want = usize::try_from(total - offset).unwrap_or(usize::MAX).min(N);
    let mut filled = 0usize;
    while filled < want {
        let n = if uncached { source.read_at_uncached(offset, &mut buf[filled..want])? } else { source.read_at(offset, &mut buf[filled..want])? };
        if n == 0 {
            break;
        }
        filled += n;
        offset = offset.saturating_add(n as u64);
    }
    Ok(filled)
}

pub(crate) fn source_read_range<'a>(source: &'a dyn CosSource, range: Range<u64>, uncached: bool) -> std::io::Result<Cow<'a, [u8]>> {
    let total = source.len();
    let start = range.start.min(total);
    let end = range.end.min(total);
    if end <= start {
        return Ok(Cow::Borrowed(&[]));
    }
    if let Some(s) = source.as_slice() {
        return Ok(Cow::Borrowed(&s[start as usize..end as usize]));
    }
    let len = usize::try_from(end - start).map_err(|_| std::io::Error::new(std::io::ErrorKind::FileTooLarge, "range exceeds addressable memory"))?;
    let mut buf = vec![0u8; len];
    read_exact_at(source, start, &mut buf, uncached)?;
    Ok(Cow::Owned(buf))
}

#[derive(Clone)]
enum BytesInner {
    InMemory { buf: Arc<Vec<u8>>, range: Range<usize> },
    SourceRange { source: Arc<dyn CosSource>, offset: u64, len: usize, cached: Arc<OnceLock<Arc<Vec<u8>>>> },
}

/// A stream's bytes: a buffer of their own, a view into a larger shared in-memory buffer, or a
/// lazy byte range backed by a [`CosSource`] that loads on demand and streams directly on save.
#[derive(Clone)]
pub struct Bytes(BytesInner);

impl Default for Bytes {
    fn default() -> Self {
        Self(BytesInner::InMemory { buf: Arc::new(Vec::new()), range: 0..0 })
    }
}

impl Bytes {
    /// `range` of `buf`, without copying; `None` when the range is not within `buf`.
    pub(crate) fn view(buf: &Arc<Vec<u8>>, range: Range<usize>) -> Option<Self> {
        (range.start <= range.end && range.end <= Vec::len(buf)).then(|| Self(BytesInner::InMemory { buf: buf.clone(), range }))
    }

    /// Lazy stream view backed by `source` at `offset..offset + len` without reading `len` bytes.
    pub fn from_source_range(source: &Arc<dyn CosSource>, offset: u64, len: usize) -> Option<Self> {
        let len_u64 = u64::try_from(len).ok()?;
        let end = offset.checked_add(len_u64)?;
        if end > source.len() {
            return None;
        }
        if let Some(buf) = source.as_arc_vec() {
            let start = usize::try_from(offset).ok()?;
            return Self::view(buf, start..start + len);
        }
        Some(Self(BytesInner::SourceRange { source: Arc::clone(source), offset, len, cached: Arc::new(OnceLock::new()) }))
    }

    /// Number of bytes in this stream payload (does not trigger materialization on paged ranges).
    pub fn len(&self) -> usize {
        match &self.0 {
            BytesInner::InMemory { range, .. } => range.len(),
            BytesInner::SourceRange { len, .. } => *len,
        }
    }

    /// Returns `true` if the payload length is `0`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if payload bytes are already materialized in heap memory.
    pub fn is_materialized(&self) -> bool {
        match &self.0 {
            BytesInner::InMemory { .. } => true,
            BytesInner::SourceRange { cached, .. } => cached.get().is_some(),
        }
    }

    /// Whether these bytes keep alive a larger buffer than themselves that isn't `owner`.
    #[cfg(test)]
    pub(crate) fn borrows_other_than(&self, owner: &Arc<Vec<u8>>) -> bool {
        match &self.0 {
            BytesInner::InMemory { buf, range } => range.len() < Vec::len(buf) && !Arc::ptr_eq(buf, owner),
            BytesInner::SourceRange { .. } => true,
        }
    }

    /// Whether these bytes borrow from a `CosSource` or buffer other than `owner`.
    pub(crate) fn borrows_other_than_source(&self, owner: &Arc<dyn CosSource>) -> bool {
        match &self.0 {
            BytesInner::InMemory { buf, range } => range.len() < Vec::len(buf) && !owner.as_arc_vec().is_some_and(|v| Arc::ptr_eq(buf, v)),
            BytesInner::SourceRange { source, .. } => !same_source(source, owner),
        }
    }

    /// Whether these bytes are an unmaterialized view into `owner`, holding `0` heap payload bytes.
    pub(crate) fn shares_source(&self, owner: &Arc<dyn CosSource>) -> bool {
        match &self.0 {
            BytesInner::InMemory { buf, .. } => owner.as_arc_vec().is_some_and(|v| Arc::ptr_eq(buf, v)),
            BytesInner::SourceRange { source, cached, .. } => cached.get().is_none() && same_source(source, owner),
        }
    }

    /// Whether these bytes are an unmaterialized `SourceRange` backed by `owner` (holding `0` heap payload bytes).
    pub(crate) fn is_unmaterialized_source_range(&self, owner: &Arc<dyn CosSource>) -> bool {
        matches!(&self.0, BytesInner::SourceRange { source, cached, .. } if cached.get().is_none() && same_source(source, owner))
    }

    /// Resolves payload bytes into memory on demand without poisoning `OnceLock` on transient or
    /// permanent I/O errors or short reads.
    pub fn try_as_slice(&self) -> std::io::Result<&[u8]> {
        match &self.0 {
            BytesInner::InMemory { buf, range } => Ok(buf.get(range.clone()).unwrap_or_default()),
            BytesInner::SourceRange { source, offset, len, cached } => {
                if let Some(v) = cached.get()
                    && Vec::len(v) == *len
                {
                    return Ok(Vec::as_slice(v));
                }
                if *len == 0 {
                    return Ok(&[]);
                }
                if let Some(slice) = source.as_slice() {
                    let start = usize::try_from(*offset)
                        .map_err(|_| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "stream offset exceeds addressable memory"))?;
                    let end =
                        start.checked_add(*len).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "stream range overflow"))?;
                    return slice
                        .get(start..end)
                        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "stream range past end of slice"));
                }
                let mut buf = vec![0u8; *len];
                read_exact_at(source.as_ref(), *offset, &mut buf, false)?;
                let _ = cached.set(Arc::new(buf));
                cached
                    .get()
                    .filter(|v| Vec::len(v) == *len)
                    .map(|v| Vec::as_slice(v))
                    .ok_or_else(|| std::io::Error::other("stream cache inconsistent after read"))
            }
        }
    }

    /// Streams payload bytes directly into `out` in `<= 64 KiB` uncached chunks without populating
    /// `OnceLock` on unmaterialized `SourceRange` views.
    pub fn write_to(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        match &self.0 {
            BytesInner::InMemory { buf, range } => out.write_all(buf.get(range.clone()).unwrap_or_default()),
            BytesInner::SourceRange { len, cached, .. } if cached.get().is_some_and(|v| Vec::len(v) == *len) => {
                out.write_all(cached.get().map_or(&[][..], |v| Vec::as_slice(v)))
            }
            BytesInner::SourceRange { source, offset, len, .. } => {
                if *len == 0 {
                    return Ok(());
                }
                let mut chunk = vec![0u8; (*len).min(STREAM_WRITE_CHUNK_BYTES)];
                let mut written = 0usize;
                while written < *len {
                    let take = (*len - written).min(chunk.len());
                    read_exact_at(source.as_ref(), offset.saturating_add(written as u64), &mut chunk[..take], true)?;
                    out.write_all(&chunk[..take])?;
                    written += take;
                }
                Ok(())
            }
        }
    }

    /// The same bytes, in a buffer of their own.
    pub(crate) fn detached(&self) -> Self {
        if let BytesInner::SourceRange { len, cached, .. } = &self.0
            && let Some(v) = cached.get()
            && Vec::len(v) == *len
        {
            return Self::from(Arc::clone(v));
        }
        Self::from(self.to_vec())
    }

    /// Fallible version of [`Self::detached`], propagating any I/O failure from a `SourceRange`.
    pub fn try_detached(&self) -> std::io::Result<Self> {
        if let BytesInner::SourceRange { len, cached, .. } = &self.0
            && let Some(v) = cached.get()
            && Vec::len(v) == *len
        {
            return Ok(Self::from(Arc::clone(v)));
        }
        self.try_as_slice().map(|s| Self::from(s.to_vec()))
    }

    fn resident_slice(&self) -> Option<&[u8]> {
        match &self.0 {
            BytesInner::InMemory { buf, range } => Some(buf.get(range.clone()).unwrap_or_default()),
            BytesInner::SourceRange { source, offset, len, cached } => {
                if let Some(v) = cached.get()
                    && Vec::len(v) == *len
                {
                    return Some(Vec::as_slice(v));
                }
                let slice = source.as_slice()?;
                let start = usize::try_from(*offset).ok()?;
                let end = start.checked_add(*len)?;
                slice.get(start..end)
            }
        }
    }

    fn read_chunk<'a>(&'a self, pos: usize, take: usize, buf: &'a mut [u8]) -> std::io::Result<&'a [u8]> {
        if let Some(s) = self.resident_slice() {
            return s.get(pos..pos + take).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "stream range past end"));
        }
        match &self.0 {
            BytesInner::SourceRange { source, offset, .. } => {
                read_exact_at(source.as_ref(), offset.saturating_add(pos as u64), &mut buf[..take], true)?;
                Ok(&buf[..take])
            }
            BytesInner::InMemory { buf: mem, range } => mem
                .get(range.clone())
                .unwrap_or_default()
                .get(pos..pos + take)
                .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "in-memory range past end")),
        }
    }

    /// Streams unmaterialized `SourceRange` payloads in `<= 64 KiB` uncached chunks to compare
    /// two byte views without populating `OnceLock` caches or masking I/O errors as inequality.
    pub(crate) fn try_eq(&self, other: &Self) -> std::io::Result<bool> {
        let total = self.len();
        if total != other.len() {
            return Ok(false);
        }
        if total == 0 {
            return Ok(true);
        }
        match (&self.0, &other.0) {
            (BytesInner::InMemory { buf: a, range: ra }, BytesInner::InMemory { buf: b, range: rb }) if Arc::ptr_eq(a, b) && ra == rb => {
                return Ok(true);
            }
            (BytesInner::SourceRange { source: sa, offset: oa, len: la, .. }, BytesInner::SourceRange { source: sb, offset: ob, len: lb, .. })
                if same_source(sa, sb) && oa == ob && la == lb =>
            {
                return Ok(true);
            }
            _ => {}
        }
        if let (Some(a), Some(b)) = (self.resident_slice(), other.resident_slice()) {
            return Ok(a == b);
        }
        let chunk_len = total.min(STREAM_WRITE_CHUNK_BYTES);
        let mut buf_a = if self.resident_slice().is_none() { vec![0u8; chunk_len] } else { Vec::new() };
        let mut buf_b = if other.resident_slice().is_none() { vec![0u8; chunk_len] } else { Vec::new() };
        let mut pos = 0usize;
        while pos < total {
            let take = (total - pos).min(chunk_len);
            let a_chunk = self.read_chunk(pos, take, &mut buf_a)?;
            let b_chunk = other.read_chunk(pos, take, &mut buf_b)?;
            if a_chunk != b_chunk {
                return Ok(false);
            }
            pos += take;
        }
        Ok(true)
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Self {
        let range = 0..v.len();
        Self(BytesInner::InMemory { buf: Arc::new(v), range })
    }
}

impl From<Arc<Vec<u8>>> for Bytes {
    fn from(buf: Arc<Vec<u8>>) -> Self {
        let range = 0..Vec::len(&buf);
        Self(BytesInner::InMemory { buf, range })
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.try_as_slice().unwrap_or(&[])
    }
}

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl PartialEq for Bytes {
    fn eq(&self, other: &Self) -> bool {
        self.try_eq(other).unwrap_or(false)
    }
}

impl Eq for Bytes {}

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            BytesInner::InMemory { .. } => (**self).fmt(f),
            BytesInner::SourceRange { cached, offset, len, .. } => match cached.get() {
                Some(v) => v.as_slice().fmt(f),
                None => f.debug_struct("SourceRange").field("offset", offset).field("len", len).finish(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_share_their_buffer_and_compare_by_content() {
        let file = Arc::new(b"0123456789".to_vec());
        let view = Bytes::view(&file, 2..5).expect("in range");
        assert_eq!(&*view, b"234");
        assert_eq!(view.as_ptr(), file[2..].as_ptr(), "no copy");
        assert_eq!(view, Bytes::from(b"234".to_vec()));
        assert!(Bytes::view(&file, 5..11).is_none() && Bytes::view(&file, Range { start: 6, end: 5 }).is_none());
        let other = Arc::new(Vec::new());
        assert!(view.borrows_other_than(&other) && !view.borrows_other_than(&file));
        let own = view.detached();
        assert!(!own.borrows_other_than(&other) && own == view && own.as_ptr() != view.as_ptr());
        assert!(!Bytes::from(file.clone()).borrows_other_than(&other), "a whole buffer is its own");
    }

    #[derive(Debug)]
    struct DummyPaged(Vec<u8>);

    impl CosSource for DummyPaged {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
            let Ok(off) = usize::try_from(offset) else { return Ok(0) };
            let Some(rest) = self.0.get(off..) else { return Ok(0) };
            let n = rest.len().min(dst.len());
            dst[..n].copy_from_slice(&rest[..n]);
            Ok(n)
        }
    }

    #[test]
    fn source_range_streams_without_materializing_oncelock() {
        let payload: Arc<dyn CosSource> = Arc::new(DummyPaged(b"headerSTREAM_PAYLOADtail".to_vec()));
        let lazy = Bytes::from_source_range(&payload, 6, 14).expect("in range");
        assert!(!lazy.is_materialized());
        assert!(lazy.shares_source(&payload));
        assert_eq!(lazy.len(), 14);
        assert!(!lazy.is_materialized());

        let mut streamed = Vec::new();
        lazy.write_to(&mut streamed).expect("stream write");
        assert_eq!(streamed, b"STREAM_PAYLOAD");
        assert!(!lazy.is_materialized(), "write_to must not populate OnceLock");
        assert!(lazy.shares_source(&payload));

        assert_eq!(&*lazy, b"STREAM_PAYLOAD");
        assert!(lazy.is_materialized(), "Deref populates OnceLock");
        assert!(!lazy.shares_source(&payload));
    }

    #[test]
    fn materialized_source_range_detaches_without_retaining_foreign_source() {
        let source_a: Arc<dyn CosSource> = Arc::new(DummyPaged(b"prefixCACHED_STREAM_BYTESsuffix".to_vec()));
        let source_b: Arc<dyn CosSource> = Arc::new(DummyPaged(b"other".to_vec()));
        let mut lazy = Some(Bytes::from_source_range(&source_a, 6, 19).expect("in range"));
        let lazy_ref = lazy.as_ref().expect("present");
        let cached_ptr = lazy_ref.try_as_slice().expect("materialize").as_ptr();
        assert!(lazy_ref.is_materialized());
        assert_eq!(Arc::strong_count(&source_a), 2);
        assert!(lazy_ref.borrows_other_than(&Arc::new(Vec::new())));
        assert!(!lazy_ref.borrows_other_than_source(&source_a));
        assert!(lazy_ref.borrows_other_than_source(&source_b));

        let detached = lazy_ref.detached();
        let try_detached = lazy_ref.try_detached().expect("try_detached");
        assert_eq!(detached.as_ptr(), cached_ptr, "detached should reuse cached Arc<Vec<u8>> in O(1)");
        assert_eq!(try_detached.as_ptr(), cached_ptr, "try_detached should reuse cached Arc<Vec<u8>> in O(1)");
        assert!(!detached.borrows_other_than_source(&source_b));
        assert!(!try_detached.borrows_other_than_source(&source_b));

        drop(lazy.take());
        assert_eq!(Arc::strong_count(&source_a), 1, "detaching must drop foreign CosSource reference");
        assert_eq!(&*detached, b"CACHED_STREAM_BYTES");
        assert_eq!(&*try_detached, b"CACHED_STREAM_BYTES");
    }

    #[test]
    fn partial_eq_across_distinct_sources_streams_without_materializing() {
        let data = vec![0x5Au8; 96 * 1024];
        let mut diff_data = data.clone();
        diff_data[80 * 1024] = 0xA5;

        let source_a: Arc<dyn CosSource> = Arc::new(DummyPaged(data.clone()));
        let source_b: Arc<dyn CosSource> = Arc::new(DummyPaged(data));
        let source_c: Arc<dyn CosSource> = Arc::new(DummyPaged(diff_data));

        let view_a = Bytes::from_source_range(&source_a, 0, 96 * 1024).expect("range a");
        let view_b = Bytes::from_source_range(&source_b, 0, 96 * 1024).expect("range b");
        let view_c = Bytes::from_source_range(&source_c, 0, 96 * 1024).expect("range c");

        assert!(view_a == view_b);
        assert!(view_a != view_c);
        assert!(!view_a.is_materialized(), "eq must not populate OnceLock on source_a");
        assert!(!view_b.is_materialized(), "eq must not populate OnceLock on source_b");
        assert!(!view_c.is_materialized(), "eq must not populate OnceLock on source_c");
    }
}
