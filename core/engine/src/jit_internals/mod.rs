//! veyra-boa fork surface (feature `jit-internals`, off by default).
//!
//! Exposes the minimum VM internals the external `veyra-jit` crate needs
//! (JIT-0 audit list) plus per-`CodeBlock` hot counters for tier-up
//! calibration. No JIT logic and no interpreter semantic changes live here;
//! every item is a read accessor or a re-export.
#![allow(missing_docs)]


mod accessors;
mod hook;
mod property;
mod roots;

pub use accessors::{
    hot_code_block_handles, hot_code_blocks, nan_box_tags, Address, Bytecode, CacheEntry,
    CodeBlock, IndexOperand, InlineCache, Instruction, InstructionIterator, Opcode,
    RegisterOperand, PROPERTY_SCANS, RET_PC_SCANS,
};
pub(crate) use accessors::register_code_block;
pub use hook::{register_tier_up_hook, TierUpHook, TierUpOutcome};
pub use property::{jit_define_own_property_by_name, jit_get_length_property, jit_get_property_by_name, jit_get_property_by_value, jit_set_property_by_name, set_constant_names, set_property_names, PROPERTY_DEOPT};
pub(crate) use hook::tier_up_hook;
pub use roots::{
    current_root_map, decode_masked, helper_root, helper_roots_len, helper_roots_live,
    prune_helper_roots, jit_alloc_empty_object,
    jit_alloc_empty_object_two, jit_force_gc, jit_maybe_force_gc, masked_entry_nan, masked_entry_value, masked_kind, masked_nan,
    register_file_len, ENTRY_TRUTHY_BIT,
    set_current_root_map, RootMap, DEOPT_PC_OFFSET, MASKED_NAN_BASE, MASKED_PAYLOAD_LIMIT,
    MASKED_PAYLOAD_MASK,
    VISIBLE_REGISTER_FILE_EXTRA,
};
pub(crate) use roots::{
    clear_helper_roots, restore_roots_snapshot, set_entry_roots, set_helper_template,
    take_roots_snapshot,
};
