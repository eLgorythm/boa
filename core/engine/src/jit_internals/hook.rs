//! Tier-up hook registration (split from jit_internals.rs, no logic change).
#![allow(missing_docs)]

use super::accessors::CodeBlock;
use std::cell::Cell;

/// Tier-up hook: (code block, OSR entry pc, register file) -> accumulator.
/// Register layout: rc registers, accumulator at rc, 64 stack slots,
/// stack pointer at rc+65, up to 32 arguments at rc+66.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TierUpOutcome { Completed(f64), Deopt(u32), Bail }
/// Budget: remaining IncrementLoopIteration executions the interpreter
/// would still allow (max+1-count); u64::MAX = no loop limit.
pub type TierUpHook = fn(&CodeBlock, u32, &mut [f64], u64) -> TierUpOutcome;
thread_local! {
    static TIER_UP_HOOK: Cell<Option<TierUpHook>> = const { Cell::new(None) };
}
pub fn register_tier_up_hook(hook: TierUpHook) {
    TIER_UP_HOOK.with(|h| h.set(Some(hook)));
}
pub(crate) fn tier_up_hook() -> Option<TierUpHook> {
    TIER_UP_HOOK.with(Cell::get)
}
