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
