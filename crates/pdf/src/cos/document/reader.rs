use std::borrow::Cow;

#[cfg(test)]
use super::state::SECTION_READS;
use super::state::Unreadable;
use super::xref::{
    MAX_COMPACT_XREF_BYTES, MAX_COMPACT_XREF_ROWS, Revision, XrefEntry, XrefIndex, XrefRange, XrefRevisionSection, XrefSection, XrefSectionData,
};
use super::{Arc, BTreeMap, CosError, Dict, Document, HashMap, HashSet, Lexer, ObjRef, Object, is_whitespace, parse_indirect_from_source};
use crate::cos::bytes::{CosSource, read_stack_window, read_up_to, source_read_range};
use crate::cos::parser::parse_indirect;

const COMPACT_ROW_CHUNK: usize = 64 * 1024;
const RECONSTRUCT_CHUNK: usize = 256 * 1024;
const RECONSTRUCT_OVERLAP: usize = 4096;

impl Document {
    #[allow(clippy::type_complexity)]
    pub(super) fn read_xref_chain(&self, log: &mut Vec<String>) -> Result<(XrefIndex, Dict, Vec<Revision>, Vec<(u64, u32)>), CosError> {
        if let Some(data) = self.source.as_slice() {
            let mut compact_log = Vec::new();
            if let Ok(Some((index, trailer, revisions))) = self.read_compact_xref_chain(data, &mut compact_log) {
                let size = trailer.int(b"Size").unwrap_or(0).max(0);
                if size > 0 && size <= i64::from(u32::MAX) && u64::from(index.max_num()) < size as u64 {
                    log.extend(compact_log);
                    // The compact reader declines any section with set-aside entries, so there are none here.
                    return Ok((index, trailer, revisions, Vec::new()));
                }
            }
        }
        let (entries, trailer, revisions, oddities, generation_repairs) = self.read_xref_chain_materialized(log)?;
        Ok((XrefIndex::Materialized(Arc::new(entries), Arc::new(generation_repairs)), trailer, revisions, oddities))
    }

    fn read_compact_xref_chain(&self, data: &[u8], log: &mut Vec<String>) -> Result<Option<(XrefIndex, Dict, Vec<Revision>)>, CosError> {
        let tail_start = data.len().saturating_sub(4096);
        let sx = rfind(data, b"startxref", tail_start).ok_or(CosError::Syntax { offset: data.len(), detail: "no startxref".into() })?;
        let mut lx = Lexer::new(data, sx + 9);
        let first = match lx.object() {
            Ok(Object::Int(n)) if n >= 0 => n as u64,
            _ => return Err(CosError::Syntax { offset: sx, detail: "bad startxref value".into() }),
        };
        let mut sections = Vec::new();
        let mut retained_rows = 0usize;
        let mut retained_bytes = 0usize;
        let mut trailer: Option<Dict> = None;
        let mut revisions = Vec::new();
        let mut visited = HashSet::new();
        let mut next = Some(first);
        while let Some(off) = next.take() {
            if !visited.insert(off) || visited.len() > 10_000 {
                log.push(format!("cross-reference chain loops at offset {off}; stopped"));
                break;
            }
            let ((primary, sect_trailer, is_stream), header_relative) = match self.read_compact_section(data, off as usize) {
                Ok(Some(v)) => (v, false),
                Ok(None) => return Ok(None),
                Err(e) if self.header_offset > 0 => {
                    log.push(format!("xref at {off} unreadable ({e}); retrying relative to the header"));
                    match self.read_compact_section(data, off as usize + self.header_offset)? {
                        Some(v) => (v, true),
                        None => return Ok(None),
                    }
                }
                // An unreadable older section loses every object only it locates: the
                // materialized reader logs it and the file is rebuilt from object headers (#1656).
                Err(e) => return Err(e),
            };
            revisions.push(Revision { xref_offset: off, is_stream, header_relative });
            if primary.renumbered {
                log.push(format!("xref subsection at {off} is numbered from 1 but begins with object 0's entry; read from 0"));
            }
            let Some(rows) = retained_rows.checked_add(primary.row_count).filter(|rows| *rows <= MAX_COMPACT_XREF_ROWS) else { return Ok(None) };
            let Some(bytes) = retained_bytes.checked_add(primary.retained_bytes()).filter(|bytes| *bytes <= MAX_COMPACT_XREF_BYTES) else {
                return Ok(None);
            };
            retained_rows = rows;
            retained_bytes = bytes;
            let hybrid = if let Some(x) = sect_trailer.int(b"XRefStm").filter(|x| *x >= 0) {
                match self.read_compact_section(data, x as usize) {
                    Ok(Some((section, _, _))) => {
                        let Some(rows) = retained_rows.checked_add(section.row_count).filter(|rows| *rows <= MAX_COMPACT_XREF_ROWS) else {
                            return Ok(None);
                        };
                        let Some(bytes) = retained_bytes.checked_add(section.retained_bytes()).filter(|bytes| *bytes <= MAX_COMPACT_XREF_BYTES)
                        else {
                            return Ok(None);
                        };
                        retained_rows = rows;
                        retained_bytes = bytes;
                        Some(section)
                    }
                    Ok(None) => return Ok(None),
                    Err(e) => {
                        log.push(format!("hybrid /XRefStm at {x} unreadable: {e}"));
                        None
                    }
                }
            } else {
                None
            };
            if let Some(hybrid) = &hybrid {
                // A hybrid entry that disagrees with the table is set aside by the materialized reader.
                let mut numbers = Vec::new();
                hybrid.extend_numbers(&mut numbers);
                for num in numbers {
                    let Some(entry) = hybrid.lookup(num, data) else { continue };
                    if primary.lookup(num, data).is_some_and(|old| !matches!(old, XrefEntry::Free { .. }) && old != entry) {
                        return Ok(None);
                    }
                }
            }
            sections.push(XrefRevisionSection { primary, hybrid });
            next = prev_offset(data, &sect_trailer, off, |num| sections.iter().find_map(|s| s.lookup(num, data)), log);
            if trailer.is_none() {
                trailer = Some(sect_trailer);
            }
        }
        revisions.reverse();
        let mut trailer = trailer.ok_or(CosError::Syntax { offset: 0, detail: "no trailer".into() })?;
        for k in [&b"Prev"[..], b"XRefStm", b"Type", b"W", b"Index", b"Filter", b"DecodeParms", b"Length"] {
            trailer.remove(k);
        }
        let mut max_num = 0;
        let mut has_entries = false;
        for revision in &sections {
            max_num = max_num.max(revision.primary.max_num);
            has_entries |= revision.primary.has_entries;
            if let Some(hybrid) = &revision.hybrid {
                max_num = max_num.max(hybrid.max_num);
                has_entries |= hybrid.has_entries;
            }
        }
        Ok(Some((XrefIndex::Compact { revisions: sections, max_num, has_entries }, trailer, revisions)))
    }

    fn read_compact_section(&self, data: &[u8], off: usize) -> Result<Option<(XrefSection, Dict, bool)>, CosError> {
        let mut lx = Lexer::new(data, off);
        if lx.eat_keyword(b"xref") {
            let mut ranges = Vec::new();
            let mut layout_ok = true;
            let mut max_num = 0;
            let mut has_entries = false;
            let mut previous_end = None;
            let mut row_count = 0usize;
            let mut renumbered = false;
            loop {
                lx.skip_ws();
                if lx.eat_keyword(b"trailer") {
                    let t = lx.object()?;
                    let d = t.as_dict().cloned().ok_or(CosError::Syntax { offset: lx.pos, detail: "trailer is not a dictionary".into() })?;
                    if !layout_ok {
                        return Ok(None);
                    }
                    return Ok(Some((XrefSection { data: XrefSectionData::Table, ranges, row_count, max_num, has_entries, renumbered }, d, false)));
                }
                let (Ok(Object::Int(start)), Ok(Object::Int(count))) = (lx.object(), lx.object()) else {
                    return Err(CosError::Syntax { offset: lx.pos, detail: "bad xref subsection header".into() });
                };
                if !valid_xref_range(start, count) || count > 10_000_000 {
                    return Err(CosError::Syntax { offset: lx.pos, detail: "invalid xref object range".into() });
                }
                let shifted = subsection_start(data, self.header_offset, lx.pos, start, count);
                renumbered |= shifted != start;
                let start = shifted;
                let Some(next_rows) = usize::try_from(count).ok().and_then(|count| row_count.checked_add(count)) else { return Ok(None) };
                if next_rows > MAX_COMPACT_XREF_ROWS {
                    return Ok(None);
                }
                row_count = next_rows;
                let mut range_offset = None;
                let mut stride = None;
                let mut previous_record = None;
                for i in 0..count {
                    lx.skip_ws();
                    let record = lx.pos;
                    if range_offset.is_none() {
                        range_offset = Some(record);
                    }
                    if let Some(previous) = previous_record {
                        let Some(delta) = record.checked_sub(previous) else {
                            layout_ok = false;
                            continue;
                        };
                        if stride.is_some_and(|known| known != delta) {
                            layout_ok = false;
                        }
                        stride.get_or_insert(delta);
                    }
                    previous_record = Some(record);
                    let o = lx.token();
                    lx.skip_ws();
                    let _generation = lx.token();
                    lx.skip_ws();
                    let kind = lx.token();
                    let num = (start + i) as u32;
                    let offset = std::str::from_utf8(o).ok().and_then(|s| s.parse::<u64>().ok());
                    match (kind, offset) {
                        (b"n", Some(offset)) if offset != 0 => {
                            has_entries = true;
                            max_num = max_num.max(num);
                        }
                        (b"n", Some(_)) => {
                            if num != 0 {
                                return Ok(None);
                            }
                        }
                        (b"f", _) => {
                            has_entries = true;
                            max_num = max_num.max(num);
                        }
                        _ => return Err(CosError::Syntax { offset: lx.pos, detail: "bad xref entry".into() }),
                    }
                }
                if count > 0 {
                    let range_start = start as u32;
                    let range_count = count as u32;
                    let end = u64::from(range_start) + u64::from(range_count);
                    if previous_end.is_some_and(|previous| u64::from(range_start) < previous) {
                        layout_ok = false;
                    }
                    previous_end = Some(end);
                    ranges.push(XrefRange {
                        start: range_start,
                        count: range_count,
                        offset: range_offset.unwrap_or(lx.pos),
                        stride: stride.unwrap_or(1),
                    });
                }
            }
        }
        let (_, obj) = parse_indirect(data, off, &|_| None)?;
        let Object::Stream(stream) = obj else { return Err(CosError::Syntax { offset: off, detail: "expected xref table or stream".into() }) };
        if stream.dict.name(b"Type") != Some(b"XRef") {
            return Err(CosError::Syntax { offset: off, detail: "stream at startxref is not /Type /XRef".into() });
        }
        let w: Vec<usize> = stream
            .dict
            .get(b"W")
            .and_then(Object::as_array)
            .map(|a| a.iter().map(|x| x.as_int().unwrap_or(0).clamp(0, 8) as usize).collect())
            .unwrap_or_default();
        if w.len() < 3 {
            return Err(CosError::Syntax { offset: off, detail: "xref stream /W invalid".into() });
        }
        let widths = [w[0], w[1], w[2]];
        let row = widths.iter().sum::<usize>();
        if row == 0 {
            return Err(CosError::Syntax { offset: off, detail: "xref stream row width 0".into() });
        }
        let size = stream.dict.int(b"Size").unwrap_or(0).max(0);
        let index: Vec<i64> = match stream.dict.get(b"Index").and_then(Object::as_array) {
            Some(a) => a.iter().filter_map(Object::as_int).collect(),
            None => vec![0, size],
        };
        let mut requested_rows = 0usize;
        let mut previous_end = None;
        for pair in index.chunks(2) {
            let [start, count] = pair else { break };
            if !valid_xref_range(*start, *count) {
                return Err(CosError::Syntax { offset: off, detail: "invalid xref object range".into() });
            }
            let Ok(count) = usize::try_from(*count) else { return Ok(None) };
            let Some(next) = requested_rows.checked_add(count).filter(|rows| *rows <= MAX_COMPACT_XREF_ROWS) else { return Ok(None) };
            if count > 0 {
                let end = (*start as u64).saturating_add(count as u64);
                if previous_end.is_some_and(|previous| (*start as u64) < previous) {
                    return Ok(None);
                }
                previous_end = Some(end);
            }
            requested_rows = next;
        }
        if requested_rows.checked_mul(row).is_none_or(|bytes| bytes > MAX_COMPACT_XREF_BYTES) {
            return Ok(None);
        }
        let raw = stream.decoded_within(MAX_XREF_OBJECTS.saturating_mul(row).min(self.stream_limit).min(MAX_COMPACT_XREF_BYTES))?;
        if raw.capacity() > MAX_COMPACT_XREF_BYTES {
            return Ok(None);
        }
        let mut ranges = Vec::new();
        let mut row_start = 0usize;
        let available_rows = raw.len() / row;
        for pair in index.chunks(2) {
            let [start, count] = pair else { break };
            let range_start = *start as u32;
            let Ok(requested) = usize::try_from(*count) else { return Ok(None) };
            let range_count = requested.min(available_rows.saturating_sub(row_start));
            if range_count > 0 {
                let Ok(range_count_u32) = u32::try_from(range_count) else { return Ok(None) };
                let Some(byte_offset) = row_start.checked_mul(row) else { return Ok(None) };
                ranges.push(XrefRange { start: range_start, count: range_count_u32, offset: byte_offset, stride: row });
            }
            let Some(next) = row_start.checked_add(range_count) else { return Ok(None) };
            row_start = next;
        }
        for range in &ranges {
            for i in 0..range.count as usize {
                let at = range.offset + i * row;
                let Some(r) = raw.get(at..at + row) else { break };
                let field = |from: usize, width: usize, default: u64| -> u64 {
                    if width == 0 {
                        return default;
                    }
                    r[from..from + width].iter().fold(0u64, |acc, byte| acc << 8 | u64::from(*byte))
                };
                let kind = field(0, widths[0], 1);
                let offset = field(widths[0], widths[1], 0);
                if kind > 2 || (kind == 1 && offset == 0 && range.start + i as u32 != 0) {
                    return Ok(None);
                }
            }
        }
        let max_num = ranges.iter().filter_map(|range| range.start.checked_add(range.count.saturating_sub(1))).max().unwrap_or(0);
        let row_count = row_start;
        let section = XrefSection {
            data: XrefSectionData::Stream { bytes: Arc::new(raw), widths },
            ranges,
            row_count,
            max_num,
            has_entries: false,
            renumbered: false,
        };
        let has_entries = section.has_any_entry();
        let section = XrefSection { has_entries, ..section };
        Ok(Some((section, stream.dict.clone(), true)))
    }

    /// Read the cross-reference chain from `startxref` into one map of entries, newer sections
    /// winning, with the trailer, the revisions oldest first and the set-aside entries. A chain
    /// that lists more than [`MAX_XREF_OBJECTS`] rows in all is refused with
    /// [`CosError::Syntax`], and the caller rebuilds the file from object headers (#5082).
    #[allow(clippy::type_complexity)]
    pub(super) fn read_xref_chain_materialized(
        &self,
        log: &mut Vec<String>,
    ) -> Result<(BTreeMap<u32, XrefEntry>, Dict, Vec<Revision>, Vec<(u64, u32)>, Vec<String>), CosError> {
        self.read_xref_chain_materialized_with_limit(log, MAX_XREF_OBJECTS)
    }

    /// [`Self::read_xref_chain_materialized`] refusing a chain past `row_limit` rows in all
    /// instead of [`MAX_XREF_OBJECTS`], so tests can reach the limit with a few rows.
    #[allow(clippy::type_complexity)]
    pub(super) fn read_xref_chain_materialized_with_limit(
        &self,
        log: &mut Vec<String>,
        row_limit: usize,
    ) -> Result<(BTreeMap<u32, XrefEntry>, Dict, Vec<Revision>, Vec<(u64, u32)>, Vec<String>), CosError> {
        let first = find_startxref(self.source.as_ref())?;
        let mut entries = BTreeMap::new();
        let mut trailer: Option<Dict> = None;
        let mut revisions = Vec::new();
        let mut oddities = Vec::new();
        let mut visited = HashSet::new();
        let mut hybrids: HashMap<i64, Option<BTreeMap<u32, XrefEntry>>> = HashMap::new();
        let (mut hybrid_rows, mut noted) = (0usize, HashSet::new());
        let mut generation_repairs = Vec::new();
        let mut recorded = HashSet::new();
        // Paged sources avoid eager per-object header seeks on open and check generations lazily.
        let mut diagnose = self.source.as_slice().is_some();
        let mut merged_rows = 0usize;
        let mut next = Some(first);
        while let Some(off) = next.take() {
            if !visited.insert(off) || visited.len() > 10_000 {
                log.push(format!("cross-reference chain loops at offset {off}; stopped"));
                break;
            }
            let mut sect = BTreeMap::new();
            let mut odd = Vec::new();
            let rows_before = merged_rows;
            let ((sect_trailer, is_stream), header_relative) = match self.read_section(off, &mut sect, &mut odd, &mut merged_rows, log) {
                Ok(v) => (v, false),
                Err(e) if self.header_offset > 0 => {
                    log.push(format!("xref at {off} unreadable ({e}); retrying relative to the header"));
                    sect.clear();
                    odd.clear();
                    merged_rows = rows_before;
                    (self.read_section(off.saturating_add(self.header_offset as u64), &mut sect, &mut odd, &mut merged_rows, log)?, true)
                }
                Err(e) => {
                    if !revisions.is_empty() {
                        log.push(format!("older cross-reference section at {off} is unreadable: {e}"));
                    }
                    return Err(e);
                }
            };
            revisions.push(Revision { xref_offset: off, is_stream, header_relative });
            for (&num, &entry) in &sect {
                if !diagnose {
                    break;
                }
                diagnose = self.inspect_xref_generation_repair(num, entry, &mut recorded, &mut generation_repairs);
            }
            let mut hybrid_ctx = HybridMergeContext {
                hybrids: &mut hybrids,
                hybrid_rows: &mut hybrid_rows,
                noted: &mut noted,
                recorded: &mut recorded,
                generation_repairs: &mut generation_repairs,
                diagnose: &mut diagnose,
                merged_rows: &mut merged_rows,
                log,
            };
            self.merge_hybrid_materialized(off, &sect_trailer, &mut sect, &mut odd, &mut hybrid_ctx);
            if merged_rows > row_limit {
                return Err(CosError::Syntax {
                    offset: usize::try_from(off).unwrap_or(usize::MAX),
                    detail: format!("cross-reference chain lists more than {row_limit} entries"),
                });
            }
            oddities.extend(odd.into_iter().map(|num| (off, num)));
            for (num, e) in sect {
                entries.entry(num).or_insert(e);
            }
            next = prev_offset_source(&self.source, &sect_trailer, off, |num| entries.get(&num).copied(), log);
            if trailer.is_none() {
                trailer = Some(sect_trailer);
            }
        }
        revisions.reverse();
        let mut trailer = trailer.ok_or(CosError::Syntax { offset: 0, detail: "no trailer".into() })?;
        for k in [&b"Prev"[..], b"XRefStm", b"Type", b"W", b"Index", b"Filter", b"DecodeParms", b"Length"] {
            trailer.remove(k);
        }
        Ok((entries, trailer, revisions, oddities, generation_repairs))
    }

    fn merge_hybrid_materialized(
        &self,
        off: u64,
        sect_trailer: &Dict,
        sect: &mut BTreeMap<u32, XrefEntry>,
        odd: &mut Vec<u32>,
        ctx: &mut HybridMergeContext<'_>,
    ) {
        let Some(x) = sect_trailer.int(b"XRefStm").filter(|x| *x >= 0) else {
            return;
        };
        if let Some(read) = ctx.hybrids.get(&x) {
            if ctx.noted.insert(x) {
                ctx.log.push(format!("hybrid /XRefStm at {x} named again by the section at {off}; read once"));
            }
            if let Some(stm) = read {
                for (num, old) in sect.iter() {
                    if !matches!(old, XrefEntry::Free { .. }) && stm.get(num).is_some_and(|e| e != old) {
                        odd.push(*num);
                    }
                }
            }
            return;
        }
        let mut stm = BTreeMap::new();
        let read = match self.read_section(x as u64, &mut stm, odd, ctx.merged_rows, ctx.log) {
            Ok(_) => {
                for (&num, &entry) in &stm {
                    if !*ctx.diagnose {
                        break;
                    }
                    *ctx.diagnose = self.inspect_xref_generation_repair(num, entry, ctx.recorded, ctx.generation_repairs);
                }
                for (&num, &e) in &stm {
                    match sect.get(&num) {
                        None | Some(XrefEntry::Free { .. }) => {
                            sect.insert(num, e);
                        }
                        Some(old) if *old != e => odd.push(num),
                        Some(_) => {}
                    }
                }
                Some(stm)
            }
            Err(e) => {
                ctx.log.push(format!("hybrid /XRefStm at {x} unreadable: {e}"));
                None
            }
        };
        let rows = read.as_ref().map_or(0, BTreeMap::len);
        if let Some(total) = ctx.hybrid_rows.checked_add(rows).filter(|t| *t <= MAX_XREF_OBJECTS) {
            *ctx.hybrid_rows = total;
            ctx.hybrids.insert(x, read);
        }
    }

    fn read_section(
        &self,
        off: u64,
        entries: &mut BTreeMap<u32, XrefEntry>,
        odd: &mut Vec<u32>,
        counted: &mut usize,
        log: &mut Vec<String>,
    ) -> Result<(Dict, bool), CosError> {
        #[cfg(test)]
        SECTION_READS.with(|c| c.set(c.get() + 1));
        let mut cur = XrefCursor::new(self.source.as_ref(), off)?;
        if cur.eat_keyword(b"xref")? {
            return self.read_section_table(off, &mut cur, entries, odd, counted, log);
        }
        let (_, obj) = parse_indirect_from_source(&self.source, off, &|_| None, Some(&self.endstreams))?;
        let off_usize = usize::try_from(off).unwrap_or(usize::MAX);
        let Object::Stream(s) = obj else {
            return Err(CosError::Syntax { offset: off_usize, detail: "expected xref table or stream".into() });
        };
        self.read_section_stream(off_usize, &s, entries, odd, counted)
    }

    fn read_section_table(
        &self,
        off: u64,
        cur: &mut XrefCursor<'_>,
        entries: &mut BTreeMap<u32, XrefEntry>,
        odd: &mut Vec<u32>,
        counted: &mut usize,
        log: &mut Vec<String>,
    ) -> Result<(Dict, bool), CosError> {
        loop {
            cur.skip_ws()?;
            if cur.eat_keyword(b"trailer")? {
                return Ok((cur.read_trailer_dict()?, false));
            }
            let (start, count) = cur.read_subsection_header()?;
            let shifted = subsection_start_source(self.source.as_ref(), self.header_offset, cur.abs_pos(), start, count);
            if shifted != start {
                log.push(format!("xref subsection at {off} is numbered from 1 but begins with object 0's entry; read from 0"));
            }
            let start = shifted;
            for i in 0..count {
                *counted = counted.saturating_add(1);
                let (_, entry) = cur.read_table_entry()?;
                let num = (start + i) as u32;
                if matches!(entry, XrefEntry::InFile { offset: 0, .. }) {
                    if num != 0 {
                        odd.push(num);
                    }
                    continue;
                }
                if *entries.entry(num).or_insert(entry) != entry {
                    odd.push(num);
                }
            }
        }
    }

    fn read_section_stream(
        &self,
        off: usize,
        s: &crate::cos::Stream,
        entries: &mut BTreeMap<u32, XrefEntry>,
        odd: &mut Vec<u32>,
        counted: &mut usize,
    ) -> Result<(Dict, bool), CosError> {
        if s.dict.name(b"Type") != Some(b"XRef") {
            return Err(CosError::Syntax { offset: off, detail: "stream at startxref is not /Type /XRef".into() });
        }
        let w: Vec<usize> = s
            .dict
            .get(b"W")
            .and_then(Object::as_array)
            .map(|a| a.iter().map(|x| x.as_int().unwrap_or(0).clamp(0, 8) as usize).collect())
            .unwrap_or_default();
        if w.len() < 3 {
            return Err(CosError::Syntax { offset: off, detail: "xref stream /W invalid".into() });
        }
        let size = s.dict.int(b"Size").unwrap_or(0).max(0);
        let index: Vec<i64> = match s.dict.get(b"Index").and_then(Object::as_array) {
            Some(a) => a.iter().filter_map(Object::as_int).collect(),
            None => vec![0, size],
        };
        let row = w[0] + w[1] + w[2];
        if row == 0 {
            return Err(CosError::Syntax { offset: off, detail: "xref stream row width 0".into() });
        }
        let raw = s.decoded_within(MAX_XREF_OBJECTS.saturating_mul(row).min(self.stream_limit))?;
        let field = |r: &[u8], from: usize, len: usize, default: u64| -> u64 {
            if len == 0 {
                return default;
            }
            r[from..from + len].iter().fold(0u64, |acc, b| acc << 8 | *b as u64)
        };
        let mut rows = raw.chunks_exact(row);
        for pair in index.chunks(2) {
            let [start, count] = pair else { break };
            if !valid_xref_range(*start, *count) {
                return Err(CosError::Syntax { offset: off, detail: "invalid xref object range".into() });
            }
            for i in 0..*count {
                let Some(r) = rows.next() else { break };
                *counted = counted.saturating_add(1);
                let t = field(r, 0, w[0], 1);
                let a = field(r, w[0], w[1], 0);
                let b = field(r, w[0] + w[1], w[2], 0);
                let num = (*start + i) as u32;
                let entry = match t {
                    0 => XrefEntry::Free { next_generation: b.min(u16::MAX as u64) as u16 },
                    1 => XrefEntry::InFile { offset: a, generation: b.min(u16::MAX as u64) as u16 },
                    2 => XrefEntry::InStream { stream: a.min(u32::MAX as u64) as u32, index: b.min(u32::MAX as u64) as u32 },
                    _ => {
                        odd.push(num);
                        continue;
                    }
                };
                if matches!(entry, XrefEntry::InFile { offset: 0, .. }) {
                    if num != 0 {
                        odd.push(num);
                    }
                    continue;
                }
                if *entries.entry(num).or_insert(entry) != entry {
                    odd.push(num);
                }
            }
        }
        Ok((s.dict.clone(), true))
    }

    pub(super) fn fill_xref_gaps(&mut self, log: &mut Vec<String>) {
        let data = self.source.as_slice().unwrap_or(&[]);
        let shifted = matches!(self.entries.lookup(0, data), Some(XrefEntry::InFile { .. }));
        let set_aside = self.xref_oddities.iter().any(|(_, num)| self.entries.lookup(*num, data).is_none());
        if !(shifted || set_aside) {
            return;
        }
        let source = self.source.as_ref();
        let headers = if let Some(slice) = self.source.as_slice() {
            object_headers(slice).into_iter().map(|(n, o, g, _)| (n, o, g)).collect::<Vec<_>>()
        } else {
            scan_damaged_chunked(source).headers.into_iter().map(|(n, o, g, _)| (n, o, g)).collect()
        };
        let mut located = BTreeMap::new();
        for (num, offset, generation) in headers {
            located.insert(num, (offset, generation));
        }
        let mut filled = self.entries.to_map(data);
        let past_shift: HashSet<u32> = if shifted {
            self.revisions
                .iter()
                .filter(|r| !r.is_stream)
                .map(|r| if r.header_relative { r.xref_offset.saturating_add(self.header_offset as u64) } else { r.xref_offset })
                .filter_map(|at| shifted_subsection_end_source(source, at))
                .collect()
        } else {
            HashSet::new()
        };
        let odd: HashSet<u32> = self.xref_oddities.iter().map(|(_, n)| *n).collect();
        let mut found = 0usize;
        for (&num, &(offset, generation)) in &located {
            let left_out = past_shift.contains(&num) || odd.contains(&num);
            if num != 0 && !filled.contains_key(&num) && left_out {
                filled.insert(num, XrefEntry::InFile { offset, generation });
                found += 1;
            }
        }
        if found > 0 {
            log.push(format!("the cross-reference data leaves out {found} objects the file contains; located them by their object headers"));
            self.entries = Arc::new(XrefIndex::Materialized(Arc::new(filled), Arc::default()));
        }
        self.located = Arc::new(located);
    }

    /// Rebuild the cross-reference index by scanning for `N G obj` headers (§7.5.4 recovery).
    pub(super) fn reconstruct(&mut self, log: &mut Vec<String>) -> Result<(), CosError> {
        let scan = scan_damaged_source(self.source.as_ref());
        let mut entries: BTreeMap<u32, XrefEntry> = BTreeMap::new();
        let mut objstms = Vec::new();
        let mut xref_streams = Vec::new();
        let total = self.source.len();
        for &(num, offset, generation, body) in &scan.headers {
            entries.insert(num, XrefEntry::InFile { offset, generation });
            objstms.push(num);
            let first = scan.xref_marks.partition_point(|&p| p < body);
            if scan.xref_marks.get(first).is_some_and(|&p| p.saturating_add(5) <= body.saturating_add(1024).min(total)) {
                xref_streams.push(offset);
            }
        }
        if entries.is_empty() {
            return Err(CosError::Syntax { offset: 0, detail: "no objects found".into() });
        }
        self.entries = Arc::new(XrefIndex::Materialized(Arc::new(entries.clone()), Arc::default()));
        self.cache.lock().map_err(|_| CosError::Poisoned)?.clear();
        *self.unreadable.lock().map_err(|_| CosError::Poisoned)? = Unreadable::default();
        for num in objstms {
            if let Ok(o) = self.try_get(num)
                && let Object::Stream(s) = &*o
                && s.dict.name(b"Type") == Some(b"ObjStm")
                && let Ok(stm) = self.objstm(num)
            {
                for (idx, member) in stm.index.iter().enumerate() {
                    if let Some((inner, _)) = member {
                        entries.entry(*inner).or_insert(XrefEntry::InStream { stream: num, index: idx as u32 });
                    }
                }
            }
        }
        let object_count = entries.len();
        self.entries = Arc::new(XrefIndex::Materialized(Arc::new(entries), Arc::default()));
        self.cache.lock().map_err(|_| CosError::Poisoned)?.clear();
        let mut trailer = self.recover_reconstruct_trailer(&scan.trailers, &xref_streams)?;
        for k in [&b"Prev"[..], b"XRefStm", b"Type", b"W", b"Index", b"Filter", b"DecodeParms", b"Length"] {
            trailer.remove(k);
        }
        self.trailer = trailer;
        self.revisions = Arc::new(Vec::new());
        log.push(format!("rebuilt cross-reference index from {object_count} object headers"));
        Ok(())
    }

    fn recover_reconstruct_trailer(&self, trailer_positions: &[u64], xref_streams: &[u64]) -> Result<Dict, CosError> {
        let rank = |at: u64, d: &Dict| {
            let root = self.try_get_reference(d.reference(b"Root")?).ok()?;
            let Object::Dict(c) = &*root else { return None };
            Some((c.name(b"Type") == Some(b"Catalog") || c.contains(b"Pages"), at))
        };
        let mut trailer: Option<((bool, u64), Dict)> = None;
        for &p in trailer_positions {
            if let Ok(mut cur) = XrefCursor::new(self.source.as_ref(), p.saturating_add(7))
                && let Ok(d) = cur.read_trailer_dict()
                && let Some(r) = rank(p, &d)
                && trailer.as_ref().is_none_or(|(best, _)| r > *best)
            {
                trailer = Some((r, d));
            }
        }
        for &at in xref_streams {
            if trailer.as_ref().is_some_and(|((catalog, p), _)| *catalog && *p > at) {
                continue;
            }
            if let Ok((_, Object::Stream(s))) = parse_indirect_from_source(&self.source, at, &|_| None, Some(&self.endstreams))
                && s.dict.name(b"Type") == Some(b"XRef")
                && let Some(r) = rank(at, &s.dict)
                && trailer.as_ref().is_none_or(|(best, _)| r > *best)
            {
                trailer = Some((r, s.dict));
            }
        }
        match trailer {
            Some((_, t)) => Ok(t),
            None => {
                let catalog = self
                    .entries
                    .object_numbers(self.source.as_slice().unwrap_or(&[]))
                    .into_iter()
                    .find(|n| matches!(self.try_get(*n).as_deref(), Ok(Object::Dict(d)) if d.name(b"Type") == Some(b"Catalog")));
                let Some(c) = catalog else {
                    return Err(CosError::Syntax { offset: 0, detail: "no document catalog found".into() });
                };
                let mut t = Dict::new();
                t.set(b"Root".to_vec(), Object::Ref(ObjRef::new(c, self.generation(c))));
                Ok(t)
            }
        }
    }
}

struct HybridMergeContext<'a> {
    hybrids: &'a mut HashMap<i64, Option<BTreeMap<u32, XrefEntry>>>,
    hybrid_rows: &'a mut usize,
    noted: &'a mut HashSet<i64>,
    recorded: &'a mut HashSet<u32>,
    generation_repairs: &'a mut Vec<String>,
    diagnose: &'a mut bool,
    merged_rows: &'a mut usize,
    log: &'a mut Vec<String>,
}

struct XrefCursor<'a> {
    source: &'a dyn CosSource,
    buf: Cow<'a, [u8]>,
    base: u64,
    pos: usize,
    at_eof: bool,
}

impl<'a> XrefCursor<'a> {
    fn new(source: &'a dyn CosSource, offset: u64) -> Result<Self, CosError> {
        if let Some(slice) = source.as_slice() {
            let off = usize::try_from(offset).unwrap_or(slice.len()).min(slice.len());
            return Ok(Self { source, buf: Cow::Borrowed(&slice[off..]), base: offset, pos: 0, at_eof: true });
        }
        let data = read_up_to(source, offset, COMPACT_ROW_CHUNK, false)
            .map_err(|e| CosError::Syntax { offset: usize::try_from(offset).unwrap_or(usize::MAX), detail: e.to_string() })?;
        let at_eof = offset.saturating_add(data.len() as u64) >= source.len();
        Ok(Self { source, buf: Cow::Owned(data), base: offset, pos: 0, at_eof })
    }

    fn abs_pos(&self) -> u64 {
        self.base.saturating_add(self.pos as u64)
    }

    fn abs_err_pos(&self, rel: usize) -> usize {
        usize::try_from(self.base.saturating_add(rel as u64)).unwrap_or(usize::MAX)
    }

    fn ensure_bytes(&mut self, min_avail: usize) -> Result<(), CosError> {
        if self.at_eof || self.buf.len().saturating_sub(self.pos) >= min_avail {
            return Ok(());
        }
        let mut owned = std::mem::take(&mut self.buf).into_owned();
        if self.pos > 0 {
            let drain = self.pos.min(owned.len());
            owned.drain(..drain);
            self.base = self.base.saturating_add(drain as u64);
            self.pos = 0;
        }
        let want = min_avail.max(COMPACT_ROW_CHUNK).saturating_sub(owned.len());
        let read_from = self.base.saturating_add(owned.len() as u64);
        let more = read_up_to(self.source, read_from, want, false)
            .map_err(|e| CosError::Syntax { offset: usize::try_from(read_from).unwrap_or(usize::MAX), detail: e.to_string() })?;
        let eof_hit = more.is_empty();
        owned.extend_from_slice(&more);
        self.at_eof = eof_hit || self.base.saturating_add(owned.len() as u64) >= self.source.len();
        self.buf = Cow::Owned(owned);
        Ok(())
    }

    fn skip_ws(&mut self) -> Result<(), CosError> {
        loop {
            self.ensure_bytes(64)?;
            let mut lx = Lexer::new(&self.buf, self.pos);
            lx.skip_ws();
            self.pos = lx.pos;
            if self.at_eof || self.pos + 8 < self.buf.len() {
                return Ok(());
            }
            self.ensure_bytes(4096)?;
        }
    }

    fn eat_keyword(&mut self, kw: &[u8]) -> Result<bool, CosError> {
        self.skip_ws()?;
        self.ensure_bytes(kw.len() + 4)?;
        let mut lx = Lexer::new(&self.buf, self.pos);
        let ok = lx.eat_keyword(kw);
        self.pos = lx.pos;
        Ok(ok)
    }

    fn read_table_token(&mut self, min_avail: usize) -> Result<String, CosError> {
        self.skip_ws()?;
        self.ensure_bytes(min_avail)?;
        let mut lx = Lexer::new(&self.buf, self.pos);
        let tok = lx.token();
        let out = std::str::from_utf8(tok).unwrap_or("").to_owned();
        self.pos = lx.pos;
        Ok(out)
    }

    fn read_subsection_header(&mut self) -> Result<(i64, i64), CosError> {
        self.skip_ws()?;
        self.ensure_bytes(64)?;
        let mut lx = Lexer::new(&self.buf, self.pos);
        let Ok(Object::Int(start)) = lx.object() else {
            return Err(CosError::Syntax { offset: self.abs_err_pos(lx.pos), detail: "bad xref subsection header".into() });
        };
        self.pos = lx.pos;
        self.skip_ws()?;
        self.ensure_bytes(64)?;
        let mut lx = Lexer::new(&self.buf, self.pos);
        let Ok(Object::Int(count)) = lx.object() else {
            return Err(CosError::Syntax { offset: self.abs_err_pos(lx.pos), detail: "bad xref subsection header".into() });
        };
        let err_pos = self.abs_err_pos(lx.pos);
        self.pos = lx.pos;
        if !valid_xref_range(start, count) || count > 10_000_000 {
            return Err(CosError::Syntax { offset: err_pos, detail: "invalid xref object range".into() });
        }
        Ok((start, count))
    }

    fn read_table_entry(&mut self) -> Result<(u64, XrefEntry), CosError> {
        self.skip_ws()?;
        let record = self.abs_pos();
        let o = self.read_table_token(64)?;
        let g = self.read_table_token(64)?;
        let kind = self.read_table_token(16)?;
        let err_pos = self.abs_err_pos(self.pos);
        let offset = o.parse::<u64>().ok();
        let generation = g.parse::<u32>().unwrap_or(0).min(u16::MAX as u32) as u16;
        let entry = match (kind.as_bytes(), offset) {
            (b"n", Some(offset)) => XrefEntry::InFile { offset, generation },
            (b"f", _) => XrefEntry::Free { next_generation: generation },
            _ => return Err(CosError::Syntax { offset: err_pos, detail: "bad xref entry".into() }),
        };
        Ok((record, entry))
    }

    fn read_trailer_dict(&mut self) -> Result<Dict, CosError> {
        let mut win = 8 * 1024;
        loop {
            self.ensure_bytes(win)?;
            let mut lx = Lexer::new(&self.buf, self.pos);
            let res = lx.object();
            if !self.at_eof && (lx.hit_end() || (res.is_err() && lx.pos >= self.buf.len().saturating_sub(8))) {
                if win >= crate::cos::parser::MAX_OBJECT_WINDOW {
                    return Err(CosError::LimitExceeded("trailer dictionary exceeds 64 MiB window".into()));
                }
                win = win.saturating_mul(8).min(crate::cos::parser::MAX_OBJECT_WINDOW);
                continue;
            }
            let t = res?;
            let err_pos = self.abs_err_pos(lx.pos);
            self.pos = lx.pos;
            return t.as_dict().cloned().ok_or(CosError::Syntax { offset: err_pos, detail: "trailer is not a dictionary".into() });
        }
    }
}

fn find_startxref(source: &dyn CosSource) -> Result<u64, CosError> {
    let total = source.len();
    let tail_start = total.saturating_sub(4096);
    let tail = source_read_range(source, tail_start..total, false)
        .map_err(|e| CosError::Syntax { offset: usize::try_from(total).unwrap_or(usize::MAX), detail: e.to_string() })?;
    let sx = rfind(&tail, b"startxref", 0)
        .ok_or(CosError::Syntax { offset: usize::try_from(total).unwrap_or(usize::MAX), detail: "no startxref".into() })?;
    let mut lx = Lexer::new(&tail, sx + 9);
    match lx.object() {
        Ok(Object::Int(n)) if n >= 0 => Ok(n as u64),
        _ => Err(CosError::Syntax {
            offset: usize::try_from(tail_start.saturating_add(sx as u64)).unwrap_or(usize::MAX),
            detail: "bad startxref value".into(),
        }),
    }
}

fn shifted_subsection_end_source(source: &dyn CosSource, at: u64) -> Option<u32> {
    if let Some(slice) = source.as_slice() {
        return usize::try_from(at).ok().and_then(|o| shifted_subsection_end(slice, o));
    }
    let mut stack = [0u8; 256];
    let n = read_stack_window(source, at, &mut stack, false).ok()?;
    shifted_subsection_end(&stack[..n], 0)
}

fn shifted_subsection_end(data: &[u8], at: usize) -> Option<u32> {
    let mut lx = Lexer::new(data, at);
    if !lx.eat_keyword(b"xref") {
        return None;
    }
    let (Ok(Object::Int(0)), Ok(Object::Int(count))) = (lx.object(), lx.object()) else { return None };
    lx.skip_ws();
    let offset = std::str::from_utf8(lx.token()).ok().and_then(|s| s.parse::<u64>().ok());
    lx.skip_ws();
    lx.token();
    lx.skip_ws();
    match (offset, lx.token()) {
        (Some(offset), b"n") if offset != 0 => u32::try_from(count).ok().filter(|n| *n > 0),
        _ => None,
    }
}

struct DamagedScan {
    headers: Vec<(u32, u64, u16, u64)>,
    xref_marks: Vec<u64>,
    trailers: Vec<u64>,
}

fn scan_damaged_source(source: &dyn CosSource) -> DamagedScan {
    if let Some(data) = source.as_slice() {
        let headers = object_headers(data).into_iter().map(|(n, o, g, b)| (n, o, g, b as u64)).collect();
        let mut xref_marks = Vec::new();
        let mut mark_from = 0;
        while let Some(p) = find(data, b"/XRef", mark_from, data.len()) {
            xref_marks.push(p as u64);
            mark_from = p + 1;
        }
        let mut trailers = Vec::new();
        let mut tr_from = 0;
        while let Some(p) = find(data, b"trailer", tr_from, data.len()) {
            trailers.push(p as u64);
            tr_from = p + 7;
        }
        return DamagedScan { headers, xref_marks, trailers };
    }
    scan_damaged_chunked(source)
}

fn scan_damaged_chunked(source: &dyn CosSource) -> DamagedScan {
    let mut scan = DamagedScan { headers: Vec::new(), xref_marks: Vec::new(), trailers: Vec::new() };
    let total = source.len();
    let mut pos = 0u64;
    let mut last_hdr_end = 0u64;
    let mut last_xref_mark = None;
    let mut last_trailer_end = 0u64;
    while pos < total {
        let prefix = usize::from(pos > 0);
        let read_from = pos - prefix as u64;
        let Ok(buf) = read_up_to(source, read_from, prefix + RECONSTRUCT_CHUNK + RECONSTRUCT_OVERLAP, true) else { break };
        if buf.len() <= prefix {
            break;
        }
        let at_eof = read_from.saturating_add(buf.len() as u64) >= total;
        let scan_end = if at_eof { buf.len() } else { buf.len().saturating_sub(RECONSTRUCT_OVERLAP) };
        if scan_end <= prefix {
            break;
        }
        for (num, rel_off, generation, rel_body) in object_headers(&buf) {
            let abs = read_from.saturating_add(rel_off);
            let abs_body = read_from.saturating_add(rel_body as u64);
            if rel_off >= prefix as u64 && rel_off < scan_end as u64 && abs >= last_hdr_end {
                scan.headers.push((num, abs, generation, abs_body));
                last_hdr_end = abs_body;
            }
        }
        let mut from = prefix;
        while let Some(p) = find(&buf, b"/XRef", from, scan_end.saturating_add(5).min(buf.len())) {
            if p >= scan_end {
                break;
            }
            let abs = read_from.saturating_add(p as u64);
            if last_xref_mark.is_none_or(|prev| abs > prev) {
                scan.xref_marks.push(abs);
                last_xref_mark = Some(abs);
            }
            from = p + 1;
        }
        let mut tr_from = prefix;
        while let Some(p) = find(&buf, b"trailer", tr_from, scan_end.saturating_add(7).min(buf.len())) {
            if p >= scan_end {
                break;
            }
            let abs = read_from.saturating_add(p as u64);
            if abs >= last_trailer_end {
                scan.trailers.push(abs);
                last_trailer_end = abs + 7;
            }
            tr_from = p + 7;
        }
        pos = read_from.saturating_add(scan_end as u64);
    }
    scan
}

/// Every `N G obj` header in `data`, in file order, as (number, offset, generation, position
/// after `obj`).
fn object_headers(data: &[u8]) -> Vec<(u32, u64, u16, usize)> {
    let mut headers = Vec::new();
    let mut i = 0;
    while i < data.len() {
        // Object headers start at a line start (or after whitespace).
        let at_start = i == 0 || is_whitespace(data[i - 1]) || data[i - 1] == b'>';
        if at_start && data[i].is_ascii_digit() {
            let mut lx = Lexer::new(data, i);
            let n = lx.token();
            lx.skip_ws();
            let g = lx.token();
            if !n.is_empty() && !g.is_empty() && n.iter().all(u8::is_ascii_digit) && g.iter().all(u8::is_ascii_digit) && lx.eat_keyword(b"obj") {
                let num = std::str::from_utf8(n).ok().and_then(|s| s.parse::<u32>().ok());
                let generation = std::str::from_utf8(g).ok().and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
                if let Some(num) = num {
                    headers.push((num, i as u64, generation, lx.pos));
                }
                i = lx.pos;
                continue;
            }
        }
        i += 1;
    }
    headers
}

fn prev_offset(data: &[u8], trailer: &Dict, off: u64, lookup: impl Fn(u32) -> Option<XrefEntry>, log: &mut Vec<String>) -> Option<u64> {
    match trailer.get(b"Prev") {
        Some(Object::Int(p)) if *p >= 0 => Some(*p as u64),
        Some(Object::Ref(r)) => {
            let held = match lookup(r.num) {
                Some(XrefEntry::InFile { offset, generation }) if generation == r.generation => {
                    usize::try_from(offset).ok().and_then(|at| parse_indirect(data, at, &|_| None).ok()).and_then(|(at, value)| match value {
                        Object::Int(p) if at == *r && p >= 0 => Some(p as u64),
                        _ => None,
                    })
                }
                _ => None,
            };
            format_prev_ref(r, off, held, log)
        }
        Some(_) => {
            log.push(format!("the trailer at {off} has a /Prev that is not an offset; the sections before it are unreachable"));
            None
        }
        None => None,
    }
}

fn prev_offset_source(
    source: &Arc<dyn CosSource>,
    trailer: &Dict,
    off: u64,
    lookup: impl Fn(u32) -> Option<XrefEntry>,
    log: &mut Vec<String>,
) -> Option<u64> {
    if let Some(data) = source.as_slice() {
        return prev_offset(data, trailer, off, lookup, log);
    }
    match trailer.get(b"Prev") {
        Some(Object::Int(p)) if *p >= 0 => Some(*p as u64),
        Some(Object::Ref(r)) => {
            let held = match lookup(r.num) {
                Some(XrefEntry::InFile { offset, generation }) if generation == r.generation => {
                    parse_indirect_from_source(source, offset, &|_| None, None).ok().and_then(|(at, value)| match value {
                        Object::Int(p) if at == *r && p >= 0 => Some(p as u64),
                        _ => None,
                    })
                }
                _ => None,
            };
            format_prev_ref(r, off, held, log)
        }
        Some(_) => {
            log.push(format!("the trailer at {off} has a /Prev that is not an offset; the sections before it are unreachable"));
            None
        }
        None => None,
    }
}

fn format_prev_ref(r: &ObjRef, off: u64, held: Option<u64>, log: &mut Vec<String>) -> Option<u64> {
    match held {
        Some(p) => {
            log.push(format!("the trailer at {off} gives /Prev as the reference {} {} R; reading the offset {p} it holds", r.num, r.generation));
            Some(p)
        }
        None => {
            log.push(format!("the trailer at {off} gives /Prev as the reference {} {} R; reading it as offset {}", r.num, r.generation, r.num));
            Some(u64::from(r.num))
        }
    }
}

pub(crate) fn find(hay: &[u8], needle: &[u8], from: usize, to: usize) -> Option<usize> {
    let to = to.min(hay.len());
    if from >= to || needle.is_empty() || to - from < needle.len() {
        return None;
    }
    let hay = &hay[from..to];
    // Look for the needle's rarest byte first, a plain byte scan, and compare the rest only there.
    const COMMON: &[u8] = b" etaoinsrhldcumfpgwybvkxjqz";
    let (k, rare) =
        needle.iter().copied().enumerate().max_by_key(|&(_, b)| COMMON.iter().position(|&c| c == b).unwrap_or(COMMON.len())).unwrap_or((0, 0));
    let mut i = k;
    while let Some(p) = hay.get(i..).and_then(|rest| position_of(rest, rare)) {
        let start = i + p - k;
        if hay.get(start..start + needle.len()) == Some(needle) {
            return Some(start + from);
        }
        i += p + 1;
    }
    None
}

/// The first position of `byte` in `hay`. Whole 32-byte blocks are tested without branching, which
/// the compiler turns into vector compares; only a block that holds the byte is searched.
fn position_of(hay: &[u8], byte: u8) -> Option<usize> {
    const BLOCK: usize = 32;
    let (blocks, rest) = hay.as_chunks::<BLOCK>();
    for (i, block) in blocks.iter().enumerate() {
        if block.iter().fold(false, |any, &b| any | (b == byte)) {
            return block.iter().position(|&b| b == byte).map(|p| i * BLOCK + p);
        }
    }
    rest.iter().position(|&b| b == byte).map(|p| blocks.len() * BLOCK + p)
}

pub(super) fn rfind(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if hay.len() < needle.len() {
        return None;
    }
    (from..=hay.len() - needle.len()).rev().find(|&i| &hay[i..i + needle.len()] == needle)
}

fn subsection_start(data: &[u8], header_offset: usize, rows: usize, start: i64, count: i64) -> i64 {
    if start != 1 || count < 2 {
        return start;
    }
    let mut lx = Lexer::new(data, rows);
    let mut row = || {
        lx.skip_ws();
        let offset = std::str::from_utf8(lx.token()).ok().and_then(|s| s.parse::<u64>().ok());
        lx.skip_ws();
        let generation = std::str::from_utf8(lx.token()).ok().and_then(|s| s.parse::<u32>().ok());
        lx.skip_ws();
        (offset, generation, lx.token() == b"f")
    };
    let (Some(0), Some(65535), true) = row() else { return start };
    let (Some(second), _, false) = row() else { return start };
    let object_one = |at: usize| {
        if at >= data.len() {
            return false;
        }
        let mut obj = Lexer::new(data, at);
        matches!((obj.object(), obj.object()), (Ok(Object::Int(1)), Ok(Object::Int(_)))) && obj.eat_keyword(b"obj")
    };
    let Ok(second) = usize::try_from(second) else { return start };
    if object_one(second) || (header_offset != 0 && object_one(second.saturating_add(header_offset))) { 0 } else { start }
}

fn subsection_start_source(source: &dyn CosSource, header_offset: usize, rows: u64, start: i64, count: i64) -> i64 {
    if let Some(data) = source.as_slice() {
        return usize::try_from(rows).ok().map_or(start, |off| subsection_start(data, header_offset, off, start, count));
    }
    if start != 1 || count < 2 {
        return start;
    }
    let mut row_stack = [0u8; 128];
    let Ok(n) = read_stack_window(source, rows, &mut row_stack, false) else { return start };
    let mut lx = Lexer::new(&row_stack[..n], 0);
    let mut row = || {
        lx.skip_ws();
        let offset = std::str::from_utf8(lx.token()).ok().and_then(|s| s.parse::<u64>().ok());
        lx.skip_ws();
        let generation = std::str::from_utf8(lx.token()).ok().and_then(|s| s.parse::<u32>().ok());
        lx.skip_ws();
        (offset, generation, lx.token() == b"f")
    };
    let (Some(0), Some(65535), true) = row() else { return start };
    let (Some(second), _, false) = row() else { return start };
    let object_one = |at: u64| {
        if at >= source.len() {
            return false;
        }
        let mut obj_stack = [0u8; 64];
        let Ok(n) = read_stack_window(source, at, &mut obj_stack, false) else { return false };
        let mut obj = Lexer::new(&obj_stack[..n], 0);
        matches!((obj.object(), obj.object()), (Ok(Object::Int(1)), Ok(Object::Int(_)))) && obj.eat_keyword(b"obj")
    };
    if object_one(second) || (header_offset != 0 && object_one(second.saturating_add(header_offset as u64))) { 0 } else { start }
}

/// Object numbers must fit the representation used by references and the xref map.
/// Validate the whole subsection before adding entries, so neither arithmetic overflow nor
/// truncation can turn a damaged range into entries for unrelated objects.
fn valid_xref_range(start: i64, count: i64) -> bool {
    u32::try_from(start).is_ok() && count >= 0 && start.checked_add(count).is_some_and(|end| end <= i64::from(u32::MAX) + 1)
}

/// The most indirect objects a document can have (the classic implementation limit, ISO
/// 32000-1 Annex C): it bounds how much data a cross-reference stream can hold.
const MAX_XREF_OBJECTS: usize = 8_388_607;
