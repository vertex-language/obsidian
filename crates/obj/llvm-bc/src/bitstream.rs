//! The bitstream: LLVM's container ("LLVM Bitcode File Format"). Fields are written least
//! significant bit first into 32-bit little-endian words; blocks nest, each with the width of
//! its abbreviation IDs, and are word-aligned with their length in words up front.

use alloc::vec::Vec;

const ABBREV_END_BLOCK: u64 = 0;
const ABBREV_ENTER_BLOCK: u64 = 1;
const ABBREV_DEFINE: u64 = 2;
const ABBREV_UNABBREV_RECORD: u64 = 3;
const FIRST_USER_ABBREV: u32 = 4;

/// One operand of an abbreviation.
#[derive(Copy, Clone, Debug)]
pub(crate) enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Blob,
}

struct OpenBlock {
    width: u32,
    size_pos: usize,
    abbrevs: Vec<Vec<AbbrevOp>>,
}

pub(crate) struct Writer {
    buf: Vec<u8>,
    cur: u64,
    nbits: u32,
    width: u32,
    blocks: Vec<OpenBlock>,
    abbrevs: Vec<Vec<AbbrevOp>>,
}

impl Writer {
    pub(crate) fn new(width: u32) -> Self {
        Self { buf: Vec::new(), cur: 0, nbits: 0, width, blocks: Vec::new(), abbrevs: Vec::new() }
    }

    pub(crate) fn emit(&mut self, mut v: u64, mut n: u32) {
        while n > 0 {
            let take = n.min(32);
            let mask = if take == 64 { u64::MAX } else { (1u64 << take) - 1 };
            self.cur |= (v & mask) << self.nbits;
            self.nbits += take;
            v = if take >= 64 { 0 } else { v >> take };
            n -= take;
            while self.nbits >= 32 {
                self.buf.extend_from_slice(&(self.cur as u32).to_le_bytes());
                self.cur >>= 32;
                self.nbits -= 32;
            }
        }
    }

    pub(crate) fn vbr(&mut self, mut v: u64, n: u32) {
        let hi = 1u64 << (n - 1);
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, n);
            v >>= n - 1;
        }
        self.emit(v, n);
    }

    /// Bits written so far.
    pub(crate) fn bit_pos(&self) -> u64 {
        self.buf.len() as u64 * 8 + u64::from(self.nbits)
    }

    fn align32(&mut self) {
        if self.nbits > 0 {
            self.emit(0, 32 - self.nbits);
        }
    }

    pub(crate) fn enter(&mut self, id: u64, width: u32) {
        self.emit(ABBREV_ENTER_BLOCK, self.width);
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align32();
        let abbrevs = core::mem::take(&mut self.abbrevs);
        self.blocks.push(OpenBlock { width: self.width, size_pos: self.buf.len(), abbrevs });
        self.emit(0, 32); // the length, patched on exit
        self.width = width;
    }

    pub(crate) fn exit(&mut self) {
        self.emit(ABBREV_END_BLOCK, self.width);
        self.align32();
        let b = self.blocks.pop().expect("bitstream: exit with no open block");
        let words = ((self.buf.len() - b.size_pos - 4) / 4) as u32;
        self.buf[b.size_pos..b.size_pos + 4].copy_from_slice(&words.to_le_bytes());
        self.width = b.width;
        self.abbrevs = b.abbrevs;
    }

    /// Adds an abbreviation to the current block and returns its ID.
    pub(crate) fn define(&mut self, ops: &[AbbrevOp]) -> u32 {
        self.emit(ABBREV_DEFINE, self.width);
        self.vbr(ops.len() as u64, 5);
        for op in ops {
            match *op {
                AbbrevOp::Literal(v) => {
                    self.emit(1, 1);
                    self.vbr(v, 8);
                }
                AbbrevOp::Fixed(w) => {
                    self.emit(0, 1);
                    self.emit(1, 3);
                    self.vbr(u64::from(w), 5);
                }
                AbbrevOp::Blob => {
                    self.emit(0, 1);
                    self.emit(5, 3);
                }
            }
        }
        self.abbrevs.push(ops.to_vec());
        FIRST_USER_ABBREV + self.abbrevs.len() as u32 - 1
    }

    /// An unabbreviated record.
    pub(crate) fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(ABBREV_UNABBREV_RECORD, self.width);
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &op in ops {
            self.vbr(op, 6);
        }
    }

    /// A record whose abbreviation is a literal code and fixed-width fields. Returns the bit
    /// position of its first field, for backpatching.
    pub(crate) fn fixed_record(&mut self, id: u32, fields: &[u64]) -> u64 {
        self.emit(u64::from(id), self.width);
        let pos = self.bit_pos();
        let ops = self.abbrevs[(id - FIRST_USER_ABBREV) as usize].clone();
        let mut i = 0;
        for op in ops {
            match op {
                AbbrevOp::Literal(_) => {}
                AbbrevOp::Fixed(w) => {
                    self.emit(fields[i], w);
                    i += 1;
                }
                AbbrevOp::Blob => panic!("bitstream: fixed_record with a blob field"),
            }
        }
        pos
    }

    /// A record whose abbreviation is a literal code and a blob.
    pub(crate) fn blob_record(&mut self, id: u32, blob: &[u8]) {
        self.emit(u64::from(id), self.width);
        self.vbr(blob.len() as u64, 6);
        self.align32();
        for &c in blob {
            self.emit(u64::from(c), 8);
        }
        self.align32();
    }

    /// Overwrites a 32-bit field written at bit position `pos` (already flushed to `buf`).
    pub(crate) fn patch32(&mut self, pos: u64, v: u32) {
        if pos % 32 == 0 {
            let at = (pos / 8) as usize;
            self.buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
            return;
        }
        for i in 0..32u64 {
            let bit = pos + i;
            let byte = (bit / 8) as usize;
            let mask = 1u8 << (bit % 8);
            if (v >> i) & 1 == 1 {
                self.buf[byte] |= mask;
            } else {
                self.buf[byte] &= !mask;
            }
        }
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        assert!(
            self.nbits == 0 && self.blocks.is_empty(),
            "bitstream: {} bits pending in {} open blocks",
            self.nbits,
            self.blocks.len()
        );
        self.buf
    }
}

/// A string as record operands, one per byte.
pub(crate) fn chars(s: &str) -> impl Iterator<Item = u64> + '_ {
    s.bytes().map(u64::from)
}

/// LLVM's signed VBR operand: the magnitude shifted up, the sign in the low bit.
pub(crate) fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}
