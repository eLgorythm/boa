//! Read accessors + hot code-block registry (split from jit_internals.rs, no logic change).
#![allow(missing_docs)]

use crate::vm::{CallFrame, Stack, Vm};
use boa_gc::{Gc, WeakGc};
use std::cell::RefCell;

pub use crate::vm::CodeBlock;
pub use crate::vm::inline_cache::{CacheEntry, InlineCache};
pub use crate::vm::opcode::{
    Address, Bytecode, IndexOperand, Instruction, InstructionIterator, Opcode, RegisterOperand,
};


/// NaN-boxing tag layout of `JsValue` (default representation), mirrored
/// from `value::inner::nan_boxed` so codegen can emit tag guards.
/// A differential test in the fork gate must keep these in sync.
#[allow(missing_docs)]
pub mod nan_box_tags {
    pub const MASK_NAN: u64 = 0x7FF0_0000_0000_0000;
    pub const MASK_KIND: u64 = MASK_NAN | 0xF_0000_0000_0000;
    pub const TAG_INT32: u64 = 0x9_0000_0000_0000;
    pub const TAG_BOOLEAN: u64 = 0xA_0000_0000_0000;
    pub const TAG_OTHER: u64 = 0xB_0000_0000_0000;
    pub const TAG_OBJECT: u64 = 0xC_0000_0000_0000;
    pub const TAG_STRING: u64 = 0xD_0000_0000_0000;
    pub const TAG_SYMBOL: u64 = 0xE_0000_0000_0000;
    pub const TAG_BIGINT: u64 = 0xF_0000_0000_0000;
    pub const MASK_POINTER_VALUE: u64 = 0x0000_FFFF_FFFF_FFFF;
}

/// JIT27a: real property-instruction scans performed (cache
/// misses only); proof surface for tests, never reset by the fork.
pub static PROPERTY_SCANS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// JIT27b: real Completed resume-pc scans performed (cache
/// misses only); proof surface for tests, never reset by the fork.
pub static RET_PC_SCANS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

impl CodeBlock {
    /// Entry + loop back-edge executions recorded for tier-up.
    #[must_use]
    pub fn jit_hot_count(&self) -> u64 {
        self.hot_count.get()
    }
    #[must_use]
    pub fn jit_debug_id(&self) -> u64 {
        self.debug_id
    }
    #[must_use]
    pub fn jit_bytecode_bytes(&self) -> &[u8] {
        &self.bytecode.bytes
    }
    #[must_use]
    pub fn jit_bytecode(&self) -> &Bytecode {
        &self.bytecode
    }
    #[must_use]
    pub const fn jit_register_count(&self) -> u32 {
        self.register_count
    }
    #[must_use]
    pub const fn jit_parameter_length(&self) -> u32 {
        self.parameter_length
    }
    #[must_use]
    pub fn jit_inline_caches(&self) -> &[InlineCache] {
        &self.ic
    }
    #[must_use]
    pub fn jit_handler_count(&self) -> usize {
        self.handlers.len()
    }
    #[must_use]
    pub fn jit_constant_count(&self) -> usize {
        self.constants.len()
    }
    /// JIT27a: `(has_ic, has_define)` property-instruction flags,
    /// scanned once per code block and cached in the block (see
    /// `jit_property_scan`); re-entry runs pay one `Cell` read
    /// instead of an O(bytecode) `InstructionIterator` walk.
    /// Early exit once both flags are known. The scan counter
    /// makes "scanned once" provable from tests.
    #[must_use]
    pub fn jit_property_scan_flags(&self) -> (bool, bool) {
        if let Some(flags) = self.jit_property_scan.get() {
            return (flags & 1 != 0, flags & 2 != 0);
        }
        PROPERTY_SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut flags = 0u8;
        for (_, _, ins) in InstructionIterator::new(&self.bytecode) {
            match ins {
                Instruction::GetPropertyByName { .. }
                | Instruction::SetPropertyByName { .. }
                // JIT-27b length/index: GetLengthProperty reads the
                // IC name table ("length"); without this arm a
                // length-only function reported has_ic=false, no
                // name table was built, and the length helper would
                // deopt forever into the K=3 blacklist.
                | Instruction::GetLengthProperty { .. } => flags |= 1,
                Instruction::DefineOwnPropertyByName { .. } => flags |= 2,
                _ => {}
            }
            if flags == 3 {
                break;
            }
        }
        self.jit_property_scan.set(Some(flags));
        (flags & 1 != 0, flags & 2 != 0)
    }
    /// JIT27b: Completed resume pc (first CheckReturn for A10
    /// constructor semantics, else first Return), scanned once
    /// per code block and cached in the block (see `jit_ret_pc`);
    /// re-entry Completed pays one `Cell` read instead of up to
    /// two O(bytecode) `InstructionIterator` walks.
    #[must_use]
    pub fn jit_ret_pc(&self) -> Option<u32> {
        if let Some(ret_pc) = self.jit_ret_pc.get() {
            return ret_pc;
        }
        RET_PC_SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut first_return = None;
        let mut ret_pc = None;
        for (pc, _, ins) in InstructionIterator::new(&self.bytecode) {
            match ins {
                Instruction::CheckReturn => {
                    ret_pc = Some(pc as u32);
                    break;
                }
                Instruction::Return if first_return.is_none() => {
                    first_return = Some(pc as u32);
                }
                _ => {}
            }
        }
        let ret_pc = ret_pc.or(first_return);
        self.jit_ret_pc.set(Some(ret_pc));
        ret_pc
    }
    /// JIT-26: string constant by index, `None` when out of range or
    /// the constant is not a string (unlike the interpreter's
    /// `constant_string`, this never panics on crafted indices).
    #[must_use]
    pub fn jit_constant_string(&self, index: usize) -> Option<crate::JsString> {
        match self.constants.get(index) {
            Some(crate::vm::Constant::String(value)) => Some(value.clone()),
            _ => None,
        }
    }
}

impl CallFrame {
    #[must_use]
    pub const fn jit_pc(&self) -> u32 {
        self.pc
    }
    #[must_use]
    pub const fn jit_frame_pointer(&self) -> u32 {
        self.fp
    }
    #[must_use]
    pub const fn jit_register_pointer(&self) -> u32 {
        self.rp
    }
    #[must_use]
    pub const fn jit_argument_count(&self) -> u32 {
        self.argument_count
    }
    #[must_use]
    pub const fn jit_loop_iteration_count(&self) -> u64 {
        self.loop_iteration_count
    }
}

impl Vm {
    #[must_use]
    pub fn jit_frames(&self) -> &[CallFrame] {
        &self.frames
    }
    #[must_use]
    pub fn jit_stack(&self) -> &Stack {
        &self.stack
    }
    #[must_use]
    pub fn jit_has_pending_exception(&self) -> bool {
        self.pending_exception.is_some()
    }
}

impl Stack {
    /// Register value by index relative to `frame`'s register pointer.
    #[must_use]
    pub fn jit_register(&self, frame: &CallFrame, index: usize) -> Option<&crate::JsValue> {
        self.get_register(frame, index)
    }
}

impl InlineCache {
    #[must_use]
    pub fn jit_name(&self) -> crate::JsString {
        self.name.clone()
    }
    #[must_use]
    pub fn jit_megamorphic(&self) -> bool {
        self.megamorphic.get()
    }
    /// (shape address, slot index, slot attribute bits) per entry.
    #[must_use]
    pub fn jit_entries(&self) -> Vec<(usize, u32, u8)> {
        self.entries
            .borrow()
            .iter()
            .map(|e| (e.jit_shape_addr(), e.jit_slot_index(), e.jit_slot_attributes()))
            .collect()
    }
}

impl CacheEntry {
    #[must_use]
    pub fn jit_shape_addr(&self) -> usize {
        self.shape.to_addr_usize()
    }
    #[must_use]
    pub const fn jit_slot_index(&self) -> u32 {
        self.slot.index
    }
    #[must_use]
    pub const fn jit_slot_attributes(&self) -> u8 {
        self.slot.attributes.bits()
    }
}

thread_local! {
    static REGISTRY: RefCell<std::collections::HashMap<u64, WeakGc<CodeBlock>>> = RefCell::new(std::collections::HashMap::new());
}

/// Called when a function object is created; weak, so dead code blocks
/// drop out of snapshots instead of leaking.
pub(crate) fn register_code_block(code: &Gc<CodeBlock>) {
    REGISTRY.with(|r| {
        let mut reg = r.borrow_mut();
        // A14: O(1) dedup by debug_id, was O(n) scan per registration.
        reg.entry(code.debug_id).or_insert_with(|| WeakGc::new(code));
    });
}

/// One hot-code-block snapshot row: (debug_id, name, hot_count).
#[must_use]
pub fn hot_code_blocks() -> Vec<(u64, String, u64)> {
    REGISTRY.with(|r| {
        let mut reg = r.borrow_mut();
        reg.retain(|_, w| w.upgrade().is_some());
        let mut rows: Vec<(u64, String, u64)> = reg
            .values()
            .filter_map(|w| w.upgrade())
            .map(|cb| (cb.debug_id, cb.name().to_std_string_escaped(), cb.jit_hot_count()))
            .collect();
        rows.sort_by_key(|row| std::cmp::Reverse(row.2));
        rows.dedup_by_key(|row| row.0);
        rows
    })
}

/// Hot code block handles: (code block, name, hot_count), hottest first,
/// deduplicated by debug_id. Weak registry upgraded; dead blocks pruned.
#[must_use]
pub fn hot_code_block_handles() -> Vec<(Gc<CodeBlock>, String, u64)> {
    REGISTRY.with(|r| {
        let mut reg = r.borrow_mut();
        reg.retain(|_, w| w.upgrade().is_some());
        let mut rows: Vec<(Gc<CodeBlock>, String, u64)> = reg
            .values()
            .filter_map(|w| w.upgrade())
            .map(|cb| {
                let name = cb.name().to_std_string_escaped();
                let hot = cb.jit_hot_count();
                (cb, name, hot)
            })
            .collect();
        rows.sort_by_key(|row| std::cmp::Reverse(row.2));
        rows.dedup_by_key(|row| row.0.debug_id);
        rows
    })
}
