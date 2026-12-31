//! Root map, helper/entry roots, masked-NaN payloads (split from jit_internals.rs, no logic change).
#![allow(missing_docs)]

use std::cell::{Cell, RefCell};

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
/// here (indexed by unique append index) until prune, deopt restore or
/// the native run ends. Native code holds only the masked NaN slot.
/// One thread-local state: alloc pays one TLS access + one borrow.
#[derive(Default)]
struct HelperState {
    roots: Vec<Option<crate::JsValue>>,
    template: Option<crate::object::shape::shared_shape::template::ObjectTemplate>,
    /// Roots[..watermark] already pruned once; only `last_live`
    /// indices there can still be Some.
    watermark: usize,
    last_live: Vec<usize>,
    /// JIT24 conditional force-GC: native allocs since the last
    /// real force, and safepoints since it (backstop counter).
    /// Part of HelperState, so the A9 snapshot carries both.
    allocs_since_force: usize,
    safepoints_since_force: usize,
}
thread_local! {
    static HELPER_STATE: RefCell<HelperState> = const { RefCell::new(HelperState { roots: Vec::new(), template: None, watermark: 0, last_live: Vec::new(), allocs_since_force: 0, safepoints_since_force: 0 }) };
}
pub(crate) fn set_helper_template(t: Option<crate::object::shape::shared_shape::template::ObjectTemplate>) {
    HELPER_STATE.with(|c| {
        let mut st = c.borrow_mut();
        st.template = t;
        st.roots.clear();
        st.watermark = 0;
        st.last_live.clear();
        st.allocs_since_force = 0;
        st.safepoints_since_force = 0;
        // JIT24 entry trim: the 8192 reserve moves to the first
        // native alloc, so numeric/property runs do not pay it
        // per tier-up (re-entry makes entry cost per-call).
    });
}
/// Allocate an empty ordinary object into helper root `dst`.
pub fn jit_alloc_empty_object(dst: usize) -> usize {
    jit_alloc_empty_object_two(dst, None)
}
/// Allocate one empty ordinary object rooted under two destination
/// slots (same JsValue clone = same identity), e.g. an allocation
/// immediately copied to a second register.
pub fn jit_alloc_empty_object_two(_dst: usize, _dst2: Option<usize>) -> usize {
    // A1: unique append index per allocation. Indexing by destination
    // register let a later alloc overwrite the root an earlier copy
    // still pointed at, collapsing distinct objects to one identity.
    HELPER_STATE.with(|c| {
        // Create under immutable borrow, then push under mutable:
        // one TLS access, no template clone per alloc.
        let v: crate::JsValue = {
            let st = c.borrow();
            let Some(t) = st.template.as_ref() else { return usize::MAX };
            // A4 overflow guard: never hand out an index that does
            // not fit the 48-bit payload; MAX makes native deopt.
            if st.roots.len() as u64 >= MASKED_PAYLOAD_LIMIT { return usize::MAX; }
            t.create(crate::builtins::OrdinaryObject, Vec::default()).into()
        };
        let mut st = c.borrow_mut();
        // Alloc loops append per iteration; avoid early realloc
        // copies, but only once an alloc shape actually runs.
        let cap = st.roots.capacity();
        if cap < 8192 { st.roots.reserve(8192 - cap); }
        st.allocs_since_force = st.allocs_since_force.saturating_add(1);
        st.roots.push(Some(v));
        st.roots.len() - 1
    })
}
#[must_use]
pub fn helper_root(dst: usize) -> Option<crate::JsValue> {
    HELPER_STATE.with(|r| r.borrow().roots.get(dst).cloned().flatten())
}
/// JIT-21 safepoint prune: drop helper roots whose payload is no
/// longer in any native slot (`live` sorted+deduped by caller).
/// Incremental: only previously-live indices plus appends since the
/// last prune are examined, O(interval + live) instead of O(total)
/// per safepoint. Indices stay stable (dead slots become None), so
/// payloads still in slots keep naming the same root. Without this,
/// every force_collect at a safepoint marks all objects allocated
/// so far in the run: O(n^2 / interval) for an alloc loop.
pub fn prune_helper_roots(live: &[usize]) {
    HELPER_STATE.with(|c| {
        let mut st = c.borrow_mut();
        let last_live = std::mem::take(&mut st.last_live);
        for &idx in &last_live {
            if live.binary_search(&idx).is_err() {
                if let Some(slot) = st.roots.get_mut(idx) { *slot = None; }
            }
        }
        for idx in st.watermark..st.roots.len() {
            if live.binary_search(&idx).is_err() { st.roots[idx] = None; }
        }
        st.watermark = st.roots.len();
        st.last_live.extend_from_slice(live);
    });
}
/// JIT24 conditional force-GC decision, called after prune at
/// every safepoint. Prune always (cheap); force only when there
/// is something to free: native allocs since the last force, a
/// large live root set, or the periodic backstop (every 100
/// safepoints = 1M iterations, for interpreter garbage made
/// before tier-up). A pure numeric loop therefore forces once
/// per 1M iterations instead of every 10k. Returns true iff a
/// real force_collect ran.
pub fn jit_maybe_force_gc(live_roots: usize) -> bool {
    let force = HELPER_STATE.with(|c| {
        let mut st = c.borrow_mut();
        st.safepoints_since_force = st.safepoints_since_force.saturating_add(1);
        let force = st.allocs_since_force > 0
            || live_roots > 8192
            || st.safepoints_since_force >= 100;
        if force {
            st.allocs_since_force = 0;
            st.safepoints_since_force = 0;
        }
        force
    });
    if force { boa_gc::force_collect(); }
    force
}
#[must_use]
pub fn helper_roots_live() -> usize {
    HELPER_STATE.with(|r| r.borrow().roots.iter().filter(|v| v.is_some()).count())
}
/// A9 nested save/restore: helper/entry roots + template are
/// thread-global; an inner tier-up must not clobber an outer run's.
pub(crate) struct RootsSnapshot {
    helper: HelperState,
    entry: Vec<Option<crate::JsValue>>,
}
pub(crate) fn take_roots_snapshot() -> RootsSnapshot {
    RootsSnapshot {
        helper: HELPER_STATE.with(|r| std::mem::take(&mut *r.borrow_mut())),
        entry: ENTRY_ROOTS.with(|r| std::mem::take(&mut *r.borrow_mut())),
    }
}
pub(crate) fn restore_roots_snapshot(snap: RootsSnapshot) {
    HELPER_STATE.with(|r| *r.borrow_mut() = snap.helper);
    ENTRY_ROOTS.with(|r| *r.borrow_mut() = snap.entry);
}
pub(crate) fn clear_helper_roots() {
    HELPER_STATE.with(|r| *r.borrow_mut() = HelperState::default());
    ENTRY_ROOTS.with(|r| r.borrow_mut().clear());
}

/// Masked-NaN payload roots (Fase 3): native slots hold a quiet NaN whose
/// payload encodes the root: kind 1 = helper root index, 2 = entry root
/// index (regs 0..64, args 64..96, accumulator 96), 3 = undefined.
/// Copies (Move/Push/Pop/SetAccumulator) preserve the payload, so object
/// identity survives Completed escape and deopt restore. Native code
/// still never holds a GC pointer.
/// A4 payload-48 layout: sign 1 | exponent all-1 | quiet 1 |
/// kind bits 50..48 | payload bits 47..0. Base 0xFFF8_....
pub const MASKED_NAN_BASE: u64 = 0xFFF8_0000_0000_0000;
pub const MASKED_PAYLOAD_MASK: u64 = (1 << 48) - 1;
pub const MASKED_PAYLOAD_LIMIT: u64 = 1 << 48;
#[must_use]
pub fn masked_nan(kind: u64, index: usize) -> f64 {
    f64::from_bits(MASKED_NAN_BASE | (kind << 48) | (index as u64 & MASKED_PAYLOAD_MASK))
}
/// A16: kind-2 entry payload bit 47 = ToBoolean(original). Entry
/// roots are any non-numeric value (null/false/""/0n are falsy,
/// object/string/symbol truthy); native JumpIfTrue/False must not
/// assume kind 2 = object = true. Index stays in bits 46..0
/// (entry indices are < 97); decode strips the flag.
pub const ENTRY_TRUTHY_BIT: u64 = 1 << 47;
#[must_use]
pub fn masked_entry_nan(index: usize, truthy: bool) -> f64 {
    let flag = if truthy { ENTRY_TRUTHY_BIT } else { 0 };
    f64::from_bits(MASKED_NAN_BASE | (2 << 48) | flag | (index as u64 & (ENTRY_TRUTHY_BIT - 1)))
}
/// A16 entry encoding: undefined kind3/0, null kind3/1, boolean
/// kind4 payload (so native truthiness AND StrictEq vs StoreTrue/
/// StoreFalse/void 0 are exact), everything else kind2 entry root
/// with ENTRY_TRUTHY_BIT from ToBoolean.
#[must_use]
pub fn masked_entry_value(v: &crate::JsValue, index: usize) -> f64 {
    if v.is_undefined() { masked_nan(3, 0) }
    else if v.is_null() { masked_nan(3, 1) }
    else if let Some(b) = v.as_boolean() { masked_nan(4, usize::from(b)) }
    else { masked_entry_nan(index, v.to_boolean()) }
}
thread_local! {
    static ENTRY_ROOTS: RefCell<Vec<Option<crate::JsValue>>> = const { RefCell::new(Vec::new()) };
}
pub(crate) fn set_entry_roots(roots: Vec<Option<crate::JsValue>>) {
    ENTRY_ROOTS.with(|r| *r.borrow_mut() = roots);
}
/// Masked-NaN kind of a slot, if it is one: 1 helper, 2 entry,
/// 3 undefined, 4 boolean (payload 0/1). A plain numeric NaN returns None.
#[must_use]
pub fn masked_kind(v: f64) -> Option<u64> {
    // JIT22: kinds 1..=4 are exactly top-16 0xFFF9..=0xFFFC.
    let top = v.to_bits() >> 48;
    if (0xFFF9..=0xFFFC).contains(&top) { Some(top & 0x7) } else { None }
}
/// Decode a masked-NaN slot back to its rooted JsValue, if it is one.
#[must_use]
pub fn decode_masked(v: f64) -> Option<crate::JsValue> {
    let bits = v.to_bits();
    let kind = masked_kind(v)?;
    let index = (bits & MASKED_PAYLOAD_MASK) as usize;
    match kind {
        1 => helper_root(index),
        2 => ENTRY_ROOTS.with(|r| r.borrow().get(index & ((ENTRY_TRUTHY_BIT - 1) as usize)).cloned().flatten()),
        3 => Some(if index == 0 { crate::JsValue::undefined() } else { crate::JsValue::null() }),
        4 => Some(crate::JsValue::from(index != 0)),
        _ => None,
    }
}
#[must_use]
pub fn helper_roots_len() -> usize { HELPER_STATE.with(|r| r.borrow().roots.len()) }
