//! JIT-23 property helper: numeric data-property read by name for
//! native code, without a Context. Sound subset only: receiver and
//! every prototype level must be ordinary objects; the property must
//! be a data slot (own or inherited). Getter/accessor, proxy/exotic,
//! primitive receiver, missing name table entry, or a non-numeric
//! result all return the deopt sentinel, and the interpreter
//! re-executes the instruction with full semantics. No user code
//! ever runs here, so a deopt after this read repeats nothing.
#![allow(missing_docs)]

use std::cell::RefCell;

use super::roots::{decode_masked, masked_nan};

/// Deopt sentinel slot: kind-5 masked NaN (outside the kind 1..=4
/// range native `is_masked` accepts as a value).
pub const PROPERTY_DEOPT: f64 = f64::from_bits(0xFFFD_0000_0000_0000);

thread_local! {
    /// IC names of the code block currently running natively, set by
    /// the tier-up door before the run and restored after (nested
    /// runs swap their own table in/out).
    static PROPERTY_NAMES: RefCell<Vec<crate::JsString>> = const { RefCell::new(Vec::new()) };
}

/// Install `names` as the active IC name table; returns the previous
/// table so the caller can restore it after the native run.
pub fn set_property_names(names: Vec<crate::JsString>) -> Vec<crate::JsString> {
    PROPERTY_NAMES.with(|n| std::mem::replace(&mut *n.borrow_mut(), names))
}

/// Read `receiver.<ic name>` where `receiver_slot` is a masked-NaN
/// native slot. Returns the numeric result as a plain f64 slot, or
/// PROPERTY_DEOPT for anything outside the sound subset above.
#[must_use]
pub fn jit_get_property_by_name(receiver_slot: f64, ic_index: usize) -> f64 {
    let Some(name) = PROPERTY_NAMES.with(|n| n.borrow().get(ic_index).cloned()) else {
        return PROPERTY_DEOPT;
    };
    let Some(receiver) = decode_masked(receiver_slot) else { return PROPERTY_DEOPT };
    let Some(mut object) = receiver.as_object() else { return PROPERTY_DEOPT };
    let key: crate::property::PropertyKey = name.into();
    loop {
        // Proxy/exotic/array/function receivers: full [[Get]] may
        // trap, synthesize, or consult dense elements. Deopt.
        if !object.is_ordinary() { return PROPERTY_DEOPT; }
        let (found, prototype) = {
            let borrowed = object.borrow();
            let slot = borrowed.shape().lookup(&key);
            let found = slot.map(|slot| {
                if slot.attributes.is_accessor_descriptor() {
                    None
                } else {
                    Some(borrowed.properties().storage[slot.index as usize].clone())
                }
            });
            (found, borrowed.prototype())
        };
        match found {
            // Accessor: getter would run user code. Deopt.
            Some(None) => return PROPERTY_DEOPT,
            Some(Some(value)) => {
                return match value.as_number() {
                    // Canonicalize NaN so a numeric result can never
                    // alias a masked payload.
                    Some(n) => if n.is_nan() { f64::NAN } else { n },
                    // Non-numeric result: deopt; interpreter re-reads
                    // and produces the exact value/identity.
                    None => PROPERTY_DEOPT,
                };
            }
            None => match prototype {
                Some(proto) => object = proto,
                // Whole chain ordinary, property absent: undefined.
                // Native treats masked result as deopt too, so the
                // interpreter materializes it exactly.
                None => return masked_nan(3, 0),
            },
        }
    }
}

/// JIT-25 set helper tier-1: own data writable property write by IC
/// name, without a Context. Returns 0 = stored, 1 = deopt (nothing
/// written, no user code ran; interpreter re-executes `[[Set]]` with
/// full semantics and decides create/setter/throw/no-op itself).
/// Only the one safe branch is taken natively: receiver ordinary
/// object, own slot exists, data descriptor, writable. Missing slot
/// (proto data/setter, create, `__proto__`), accessor, non-writable
/// (frozen), primitive/array/function/proxy/exotic receiver all
/// deopt before any write, so strict/sloppy need no flag here: the
/// success path is identical in both modes. Shape does not change,
/// so interpreter ICs stay valid.
#[must_use]
pub fn jit_set_property_by_name(receiver_slot: f64, value_slot: f64, ic_index: usize) -> i64 {
    let Some(name) = PROPERTY_NAMES.with(|n| n.borrow().get(ic_index).cloned()) else {
        return 1;
    };
    let Some(receiver) = decode_masked(receiver_slot) else { return 1 };
    let Some(object) = receiver.as_object() else { return 1 };
    if !object.is_ordinary() { return 1; }
    // Value: masked decodes to the rooted JsValue (identity exact);
    // plain numeric stores as-is, NaN canonicalized so it can never
    // alias a masked payload when read back.
    let value = match decode_masked(value_slot) {
        Some(v) => v,
        None => crate::JsValue::from(if value_slot.is_nan() { f64::NAN } else { value_slot }),
    };
    let key: crate::property::PropertyKey = name.into();
    let mut borrowed = object.borrow_mut();
    let Some(slot) = borrowed.shape().lookup(&key) else { return 1 };
    if slot.attributes.is_accessor_descriptor()
        || !slot.attributes.contains(crate::object::shape::slot::SlotAttributes::WRITABLE)
    {
        return 1;
    }
    borrowed.properties_mut().storage[slot.index as usize] = value;
    0
}
