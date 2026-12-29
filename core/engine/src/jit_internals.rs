//! veyra-boa fork surface (feature `jit-internals`, off by default).
//!
//! Exposes the minimum VM internals the external `veyra-jit` crate needs
//! (JIT-0 audit list) plus per-`CodeBlock` hot counters for tier-up
//! calibration. No JIT logic and no interpreter semantic changes live here;
//! every item is a read accessor or a re-export.
#![allow(missing_docs)]

use crate::vm::{CallFrame, Stack, Vm};
use boa_gc::{Gc, WeakGc};
use std::cell::{Cell, RefCell};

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
    static REGISTRY: RefCell<Vec<WeakGc<CodeBlock>>> = const { RefCell::new(Vec::new()) };
}

/// Called when a function object is created; weak, so dead code blocks
/// drop out of snapshots instead of leaking.
pub(crate) fn register_code_block(code: &Gc<CodeBlock>) {
    REGISTRY.with(|r| {
        let mut reg = r.borrow_mut();
        if !reg.iter().any(|w| w.upgrade().is_some_and(|cb| cb.debug_id == code.debug_id)) {
            reg.push(WeakGc::new(code));
        }
    });
}

/// One hot-code-block snapshot row: (debug_id, name, hot_count).
#[must_use]
pub fn hot_code_blocks() -> Vec<(u64, String, u64)> {
    REGISTRY.with(|r| {
        let mut reg = r.borrow_mut();
        reg.retain(|w| w.upgrade().is_some());
        let mut rows: Vec<(u64, String, u64)> = reg
            .iter()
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
        reg.retain(|w| w.upgrade().is_some());
        let mut rows: Vec<(Gc<CodeBlock>, String, u64)> = reg
            .iter()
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

/// Tier-up hook: (code block, OSR entry pc, register file) -> accumulator.
/// Register layout: rc registers, accumulator at rc, 64 stack slots,
/// stack pointer at rc+65, up to 32 arguments at rc+66.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TierUpOutcome { Completed(f64), Deopt(u32), Bail }
pub type TierUpHook = fn(&CodeBlock, u32, &mut [f64]) -> TierUpOutcome;
thread_local! {
    static TIER_UP_HOOK: Cell<Option<TierUpHook>> = const { Cell::new(None) };
}
pub fn register_tier_up_hook(hook: TierUpHook) {
    TIER_UP_HOOK.with(|h| h.set(Some(hook)));
}
pub(crate) fn tier_up_hook() -> Option<TierUpHook> {
    TIER_UP_HOOK.with(Cell::get)
}

/// Root map at tier-up entry: bit i set = slot i holds a non-numeric
/// (masked NaN in the native register file); the original JsValue clones
/// held by the VM frame during the native run are the GC roots. Native
/// code never holds GC pointers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RootMap { pub regs: u64, pub args: u32, pub stack: u64, pub acc: bool }
/// Register-file contract: native code may touch rc+VISIBLE slots
/// (acc, 64 stack, sp/argc, 32 args, deopt pc, safepoint counter);
/// allocating only rc+98 would put the last two slots out of bounds.
pub const VISIBLE_REGISTER_FILE_EXTRA: usize = 100;
pub const DEOPT_PC_OFFSET: usize = 98;
#[must_use]
pub const fn register_file_len(register_count: usize) -> usize {
    register_count + VISIBLE_REGISTER_FILE_EXTRA
}
thread_local! {
    static CURRENT_ROOT_MAP: Cell<Option<RootMap>> = const { Cell::new(None) };
}
pub fn set_current_root_map(map: Option<RootMap>) {
    CURRENT_ROOT_MAP.with(|c| c.set(map));
}
#[must_use]
pub fn current_root_map() -> Option<RootMap> {
    CURRENT_ROOT_MAP.with(Cell::get)
}
/// Safepoint root hook: force a collection while the current root map
/// describes the masked slots and the caller frame holds the originals.
pub fn jit_force_gc() {
    boa_gc::force_collect();
}

/// Runtime-helper roots: objects allocated by native helper calls live
/// here (indexed by destination register) until deopt restore or the
/// native run ends. Native code holds only the masked NaN slot.
thread_local! {
    static HELPER_ROOTS: RefCell<Vec<Option<crate::JsValue>>> = const { RefCell::new(Vec::new()) };
    static HELPER_TEMPLATE: RefCell<Option<crate::object::shape::shared_shape::template::ObjectTemplate>> = const { RefCell::new(None) };
}
pub(crate) fn set_helper_template(t: Option<crate::object::shape::shared_shape::template::ObjectTemplate>) {
    HELPER_TEMPLATE.with(|c| *c.borrow_mut() = t);
    HELPER_ROOTS.with(|r| r.borrow_mut().clear());
}
/// Allocate an empty ordinary object into helper root `dst`.
pub fn jit_alloc_empty_object(dst: usize) {
    jit_alloc_empty_object_two(dst, None);
}
/// Allocate one empty ordinary object rooted under two destination
/// slots (same JsValue clone = same identity), e.g. an allocation
/// immediately copied to a second register.
pub fn jit_alloc_empty_object_two(dst: usize, dst2: Option<usize>) {
    let obj = HELPER_TEMPLATE.with(|c| {
        c.borrow().as_ref().map(|t| t.create(crate::builtins::OrdinaryObject, Vec::default()))
    });
    if let Some(o) = obj {
        let v: crate::JsValue = o.into();
        HELPER_ROOTS.with(|r| {
            let mut roots = r.borrow_mut();
            for d in std::iter::once(dst).chain(dst2) {
                if roots.len() <= d { roots.resize_with(d + 1, || None); }
                roots[d] = Some(v.clone());
            }
        });
    }
}
#[must_use]
pub fn helper_root(dst: usize) -> Option<crate::JsValue> {
    HELPER_ROOTS.with(|r| r.borrow().get(dst).cloned().flatten())
}
pub(crate) fn clear_helper_roots() {
    HELPER_ROOTS.with(|r| r.borrow_mut().clear());
    HELPER_TEMPLATE.with(|c| *c.borrow_mut() = None);
    ENTRY_ROOTS.with(|r| r.borrow_mut().clear());
}

/// Masked-NaN payload roots (Fase 3): native slots hold a quiet NaN whose
/// payload encodes the root: kind 1 = helper root index, 2 = entry root
/// index (regs 0..64, args 64..96, accumulator 96), 3 = undefined.
/// Copies (Move/Push/Pop/SetAccumulator) preserve the payload, so object
/// identity survives Completed escape and deopt restore. Native code
/// still never holds a GC pointer.
pub const MASKED_NAN_BASE: u64 = 0x7ff8_0000_0000_0000;
#[must_use]
pub fn masked_nan(kind: u64, index: usize) -> f64 {
    f64::from_bits(MASKED_NAN_BASE | (kind << 20) | (index as u64 & 0xF_FFFF))
}
thread_local! {
    static ENTRY_ROOTS: RefCell<Vec<Option<crate::JsValue>>> = const { RefCell::new(Vec::new()) };
}
pub(crate) fn set_entry_roots(roots: Vec<Option<crate::JsValue>>) {
    ENTRY_ROOTS.with(|r| *r.borrow_mut() = roots);
}
/// Masked-NaN kind of a slot, if it is one: 1 helper, 2 entry,
/// 3 undefined. A plain numeric NaN returns None.
#[must_use]
pub fn masked_kind(v: f64) -> Option<u64> {
    let bits = v.to_bits();
    if bits & 0xFFFF_FFF0_0000_0000 != MASKED_NAN_BASE { return None; }
    match (bits >> 20) & 0xF { k @ 1..=3 => Some(k), _ => None }
}
/// Decode a masked-NaN slot back to its rooted JsValue, if it is one.
#[must_use]
pub fn decode_masked(v: f64) -> Option<crate::JsValue> {
    let bits = v.to_bits();
    let kind = masked_kind(v)?;
    let index = (bits & 0xF_FFFF) as usize;
    match kind {
        1 => helper_root(index),
        2 => ENTRY_ROOTS.with(|r| r.borrow().get(index).cloned().flatten()),
        3 => Some(crate::JsValue::undefined()),
        _ => None,
    }
}
