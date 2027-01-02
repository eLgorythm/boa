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
use std::rc::Rc;

use super::roots::{decode_masked, masked_nan};

/// Deopt sentinel slot: kind-5 masked NaN (outside the kind 1..=4
/// range native `is_masked` accepts as a value).
pub const PROPERTY_DEOPT: f64 = f64::from_bits(0xFFFD_0000_0000_0000);

thread_local! {
    /// IC names of the code block currently running natively, set by
    /// the tier-up door before the run and restored after (nested
    /// runs swap their own table in/out).
    /// JIT27b: `Rc` table built once per compiled tier; the
    /// tier-up door swaps the `Rc` (O(1)) instead of cloning a
    /// `Vec<JsString>` on every native re-entry.
    static PROPERTY_NAMES: RefCell<Rc<Vec<crate::JsString>>> =
        RefCell::new(Rc::new(Vec::new()));
    /// JIT-26: constant-string names for DefineOwnPropertyByName,
    /// whose `name_index` addresses the constants table, not the IC
    /// table. Separate table: the index spaces differ. `None` =
    /// non-string constant, helper deopts.
    static CONSTANT_NAMES: RefCell<Rc<Vec<Option<crate::JsString>>>> =
        RefCell::new(Rc::new(Vec::new()));
}

/// Install `names` as the active IC name table; returns the previous
/// table so the caller can restore it after the native run.
pub fn set_property_names(names: Rc<Vec<crate::JsString>>) -> Rc<Vec<crate::JsString>> {
    PROPERTY_NAMES.with(|n| std::mem::replace(&mut *n.borrow_mut(), names))
}

/// Install `names` as the active constant-name table; returns the
/// previous table so the caller can restore it after the native run.
pub fn set_constant_names(
    names: Rc<Vec<Option<crate::JsString>>>,
) -> Rc<Vec<Option<crate::JsString>>> {
    CONSTANT_NAMES.with(|n| std::mem::replace(&mut *n.borrow_mut(), names))
}

/// Native slot -> JsValue: masked decodes to the rooted value
/// (identity exact, truthy bit stripped); plain numeric stores
/// as-is, NaN canonicalized so it can never alias a masked payload.
fn decode_value_slot(value_slot: f64) -> crate::JsValue {
    match decode_masked(value_slot) {
        Some(v) => v,
        None => crate::JsValue::from(if value_slot.is_nan() { f64::NAN } else { value_slot }),
    }
}

/// JIT-26 shared insert core for set-create and DefineOwn.
/// 0 = created, 1 = deopt (nothing written, no user code ran).
/// All checks run before the write, and own-missing + extensible
/// are re-checked under the write borrow: ordinary receiver,
/// non-Index key, extensible, own slot absent. Insert goes through
/// the same `properties_mut().insert` as the interpreter (shape
/// forward-transition cache, storage push, key-order append).
fn jit_create_data_property(
    object: &crate::object::JsObject,
    key: &crate::property::PropertyKey,
    value: crate::JsValue,
) -> i64 {
    if !object.is_ordinary() { return 1; }
    if matches!(key, crate::property::PropertyKey::Index(_)) { return 1; }
    let mut borrowed = object.borrow_mut();
    if !borrowed.extensible { return 1; }
    if borrowed.shape().lookup(key).is_some() { return 1; }
    borrowed.properties_mut().insert(
        key,
        crate::property::PropertyDescriptor::builder()
            .value(value)
            .writable(true)
            .enumerable(true)
            .configurable(true)
            .build(),
    );
    0
}

/// Ordinary-chain numeric data-property walk shared by the
/// by-name read (JIT-23) and the length read (JIT-27b): every
/// level ordinary, data slot own/inherited, accessor/non-numeric/
/// non-ordinary level deopts, chain exhausted returns masked
/// undefined (native deopts on it too, interpreter materializes).
fn walk_numeric_data(
    mut object: crate::object::JsObject,
    key: &crate::property::PropertyKey,
) -> f64 {
    loop {
        // Proxy/exotic/array/function receivers: full [[Get]] may
        // trap, synthesize, or consult dense elements. Deopt.
        if !object.is_ordinary() { return PROPERTY_DEOPT; }
        let (found, prototype) = {
            let borrowed = object.borrow();
            let slot = borrowed.shape().lookup(key);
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

/// Read `receiver.<ic name>` where `receiver_slot` is a masked-NaN
/// native slot. Returns the numeric result as a plain f64 slot, or
/// PROPERTY_DEOPT for anything outside the sound subset above.
#[must_use]
pub fn jit_get_property_by_name(receiver_slot: f64, ic_index: usize) -> f64 {
    let Some(name) = PROPERTY_NAMES.with(|n| n.borrow().get(ic_index).cloned()) else {
        return PROPERTY_DEOPT;
    };
    let Some(receiver) = decode_masked(receiver_slot) else { return PROPERTY_DEOPT };
    let Some(object) = receiver.as_object() else { return PROPERTY_DEOPT };
    let key: crate::property::PropertyKey = name.into();
    walk_numeric_data(object, &key)
}

/// JIT-27b length tier-1: `receiver.length` without a Context,
/// mirroring `get_by_name::<true>` branch order. Native branches:
/// string primitive (code-unit length), array exotic (storage
/// slot 0, read with `get` so a crafted empty storage deopts
/// instead of panicking like the interpreter's direct index), and
/// ordinary object numeric data `length` own/inherited via the
/// JIT-23 walk. The IC name must be exactly "length" so a crafted
/// ic_index cannot turn the opcode into another get. Accessor,
/// proxy, typed array, function arity, arguments, non-numeric,
/// missing, and null/undefined receivers all deopt before any
/// write; no user code runs here.
#[must_use]
pub fn jit_get_length_property(receiver_slot: f64, ic_index: usize) -> f64 {
    let Some(name) = PROPERTY_NAMES.with(|n| n.borrow().get(ic_index).cloned()) else {
        return PROPERTY_DEOPT;
    };
    if name != "length" { return PROPERTY_DEOPT; }
    let Some(receiver) = decode_masked(receiver_slot) else { return PROPERTY_DEOPT };
    if let Some(string) = receiver.as_string() {
        return string.len() as f64;
    }
    let Some(object) = receiver.as_object() else { return PROPERTY_DEOPT };
    if object.is_array() {
        let value = object.borrow().properties().storage.get(0).cloned();
        return match value.and_then(|v| v.as_number()) {
            Some(n) => if n.is_nan() { f64::NAN } else { n },
            None => PROPERTY_DEOPT,
        };
    }
    if !object.is_ordinary() { return PROPERTY_DEOPT; }
    let key: crate::property::PropertyKey = name.into();
    walk_numeric_data(object, &key)
}

/// JIT-27b index tier-1: `receiver[key]` dense-array element
/// without a Context. The key is accepted only as a plain numeric
/// integer slot in `0 <= k < 2^32-1` (`-0` is index 0), where
/// `to_property_key` is known to be `Index(k)` with no user code;
/// masked/float/negative/NaN/oversized keys deopt and the
/// interpreter runs the exact conversion (incl. `to_primitive`).
/// Receiver and object must decode to the identical array exotic;
/// the element must be dense and numeric (NaN canonicalized, `-0`
/// preserved). Hole/sparse/out-of-bounds/non-numeric element and
/// every non-array receiver deopt, so proto elements, getters,
/// traps and undefined are materialized by the interpreter's full
/// `__get__`, never skipped. Read-only; storage is read live on
/// every call, so element/length mutation and dense->sparse
/// transitions are seen immediately.
#[must_use]
pub fn jit_get_property_by_value(receiver_slot: f64, object_slot: f64, key_slot: f64) -> f64 {
    if decode_masked(key_slot).is_some() { return PROPERTY_DEOPT; }
    let k = key_slot;
    if !k.is_finite() || k.trunc() != k || k < 0.0 || k >= 4_294_967_295.0 {
        return PROPERTY_DEOPT;
    }
    let index = k as u32;
    let Some(receiver) = decode_masked(receiver_slot) else { return PROPERTY_DEOPT };
    let Some(object_value) = decode_masked(object_slot) else { return PROPERTY_DEOPT };
    if !crate::JsValue::strict_equals(&receiver, &object_value) {
        return PROPERTY_DEOPT;
    }
    let Some(object) = object_value.as_object() else { return PROPERTY_DEOPT };
    if !object.is_array() { return PROPERTY_DEOPT; }
    let element = object.borrow().properties().get_dense_property(index);
    match element.and_then(|v| v.as_number()) {
        Some(n) => if n.is_nan() { f64::NAN } else { n },
        None => PROPERTY_DEOPT,
    }
}

/// JIT-25 set helper tier-1 + JIT-26 tier-2 set-create: property
/// write by IC name, without a Context. Returns 0 = stored/created,
/// 1 = deopt (nothing written, no user code ran; interpreter
/// re-executes `[[Set]]` with full semantics and decides
/// setter/throw/no-op itself). Native branches: own data writable
/// (tier-1, shape unchanged), or own missing with a prototype walk
/// that permits create (tier-2): every chain level ordinary, an
/// accessor (incl. `__proto__`) or non-writable data descriptor in
/// the chain deopts, writable proto data permits shadowing create,
/// chain end permits create. The shared insert core then requires
/// an extensible receiver. Primitive/array/function/proxy/exotic
/// receiver or chain level deopts before any write, so
/// strict/sloppy need no flag: success paths are identical in both
/// modes. Create changes the receiver shape; interpreter ICs are
/// shape-keyed, so stale entries simply miss and recache.
#[must_use]
pub fn jit_set_property_by_name(receiver_slot: f64, value_slot: f64, ic_index: usize) -> i64 {
    let Some(name) = PROPERTY_NAMES.with(|n| n.borrow().get(ic_index).cloned()) else {
        return 1;
    };
    let Some(receiver) = decode_masked(receiver_slot) else { return 1 };
    let Some(object) = receiver.as_object() else { return 1 };
    if !object.is_ordinary() { return 1; }
    let value = decode_value_slot(value_slot);
    let key: crate::property::PropertyKey = name.into();
    // Own slot first (tier-1), borrow released before the walk.
    let (own, prototype) = {
        let borrowed = object.borrow();
        (borrowed.shape().lookup(&key), borrowed.prototype())
    };
    if let Some(slot) = own {
        if slot.attributes.is_accessor_descriptor()
            || !slot.attributes.contains(crate::object::shape::slot::SlotAttributes::WRITABLE)
        {
            return 1;
        }
        object.borrow_mut().properties_mut().storage[slot.index as usize] = value;
        return 0;
    }
    // Tier-2 create: walk the prototype chain, borrow per level.
    let mut level = prototype;
    while let Some(proto) = level {
        if !proto.is_ordinary() { return 1; }
        let (found, next) = {
            let borrowed = proto.borrow();
            (borrowed.shape().lookup(&key), borrowed.prototype())
        };
        match found {
            // Accessor (setter or not): [[Set]] belongs to it.
            Some(slot) if slot.attributes.is_accessor_descriptor() => return 1,
            // Writable proto data: shadowing create is permitted.
            Some(slot)
                if slot.attributes.contains(crate::object::shape::slot::SlotAttributes::WRITABLE) =>
            {
                break;
            }
            // Non-writable proto data blocks create.
            Some(_) => return 1,
            None => level = next,
        }
    }
    jit_create_data_property(&object, &key, value)
}

/// JIT-26 DefineOwn helper: `[[DefineOwnProperty]]` by constant
/// name, without a Context. Returns 0 = created/overwritten,
/// 1 = deopt (nothing written, no user code ran; interpreter
/// re-executes the opcode exactly). The prototype chain is never
/// consulted (a proto setter must not block a literal). Native
/// branches: own data writable+enumerable+configurable overwrite
/// in the same slot (duplicate literal key; extensible irrelevant),
/// or own missing + extensible via the shared insert core.
/// Accessor/partial-attrs own slot, non-extensible create,
/// Index key, primitive/array/function/proxy/exotic receiver, and
/// missing/non-string constant all deopt.
#[must_use]
pub fn jit_define_own_property_by_name(receiver_slot: f64, value_slot: f64, name_index: usize) -> i64 {
    let Some(name) = CONSTANT_NAMES.with(|n| n.borrow().get(name_index).cloned().flatten()) else {
        return 1;
    };
    let Some(receiver) = decode_masked(receiver_slot) else { return 1 };
    let Some(object) = receiver.as_object() else { return 1 };
    if !object.is_ordinary() { return 1; }
    let value = decode_value_slot(value_slot);
    let key: crate::property::PropertyKey = name.into();
    if matches!(key, crate::property::PropertyKey::Index(_)) { return 1; }
    let own = object.borrow().shape().lookup(&key);
    if let Some(slot) = own {
        use crate::object::shape::slot::SlotAttributes;
        let w_e_c = SlotAttributes::WRITABLE
            | SlotAttributes::ENUMERABLE
            | SlotAttributes::CONFIGURABLE;
        if slot.attributes.is_accessor_descriptor() || !slot.attributes.contains(w_e_c) {
            return 1;
        }
        object.borrow_mut().properties_mut().storage[slot.index as usize] = value;
        return 0;
    }
    jit_create_data_property(&object, &key, value)
}
