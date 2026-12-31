//! JIT-22 property helper (parent-verification equivalent build).
//! Native code holds only masked-NaN slots; this helper resolves an
//! own, data, numeric property through the current code block's
//! inline cache. Anything else (missing, prototype, accessor,
//! non-numeric, non-object, IC miss) returns the masked-undefined
//! sentinel and native code deopts at the property pc, so the
//! interpreter re-executes with exact semantics (getter called once,
//! by the interpreter only).
#![allow(missing_docs)]

use std::cell::RefCell;

use crate::object::shape::slot::SlotAttributes;
use crate::vm::inline_cache::InlineCache;

thread_local! {
    static CURRENT_IC: RefCell<Vec<InlineCache>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn set_current_ic(ic: Vec<InlineCache>) {
    CURRENT_IC.with(|c| *c.borrow_mut() = ic);
}

pub(crate) fn take_current_ic() -> Vec<InlineCache> {
    CURRENT_IC.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

pub(crate) fn restore_current_ic(ic: Vec<InlineCache>) {
    CURRENT_IC.with(|c| *c.borrow_mut() = ic);
}

pub(crate) fn clear_current_ic() {
    CURRENT_IC.with(|c| c.borrow_mut().clear());
}

/// Returns f64 bits of the numeric property value, or masked
/// kind-3/0 bits as the deopt sentinel (a real numeric NaN value
/// has different bits and passes through).
#[must_use]
pub fn jit_get_property_number(bits: u64, ic_index: usize) -> u64 {
    let deopt = super::roots::masked_nan(3, 0).to_bits();
    let Some(value) = super::roots::decode_masked(f64::from_bits(bits)) else {
        return deopt;
    };
    let Some(object) = value.as_object() else {
        return deopt;
    };
    CURRENT_IC.with(|c| {
        let ics = c.borrow();
        let Some(ic) = ics.get(ic_index) else {
            return deopt;
        };
        let borrowed = object.borrow();
        let Some((_shape, slot)) = ic.get(borrowed.shape()) else {
            return deopt;
        };
        if slot.attributes.contains(SlotAttributes::PROTOTYPE)
            || slot.attributes.has_get()
            || slot.attributes.has_set()
        {
            return deopt;
        }
        let Some(result) = borrowed.properties().storage.get(slot.index as usize) else {
            return deopt;
        };
        match result.as_number() {
            Some(n) => n.to_bits(),
            None => deopt,
        }
    })
}
