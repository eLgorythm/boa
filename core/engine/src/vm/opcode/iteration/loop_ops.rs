use crate::error::RuntimeLimitError;
use crate::{Context, JsResult, vm::opcode::Operation};

/// `IncrementLoopIteration` implements the Opcode Operation for `Opcode::IncrementLoopIteration`.
///
/// Operation:
///  - Increment loop iteration count.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IncrementLoopIteration;

impl IncrementLoopIteration {
    #[inline(always)]
    pub(crate) fn operation((): (), context: &mut Context) -> JsResult<()> {
        let max = context.vm.runtime_limits.loop_iteration_limit();
        let frame = context.vm.frame_mut();
        let previous_iteration_count = frame.loop_iteration_count;

        if previous_iteration_count > max {
            return Err(RuntimeLimitError::LoopIteration.into());
        }

        frame.loop_iteration_count = previous_iteration_count.wrapping_add(1);
        #[cfg(feature = "jit-internals")]
        {
            frame.code_block.bump_hot_count();
            // JIT24 re-entry: explicit next_tier_at schedule
            // instead of hot % interval (push_frame bumps could
            // skip the modulo point). Completed re-enters on the
            // next call (cache hit, no recompile); Deopt retries
            // with backoff and blacklists only after K=3
            // consecutive deopts; Bail keeps JIT22 backoff.
            let hot = frame.code_block.jit_hot_count();
            let bails = frame.code_block.jit_bails.get();
            if hot >= frame.code_block.jit_next_tier_at.get()
                && !frame.code_block.jit_blacklisted.get() {
                // Default reschedule; outcome handling below
                // overwrites it when the hook actually runs.
                frame.code_block.jit_next_tier_at.set(hot.saturating_add(1000));
                if let Some(hook) = crate::jit_internals::tier_up_hook() {
                    let frame = context.vm.frame().clone();
                    let rc = frame.code_block.register_count as usize;
                    if frame.argument_count <= 32 && rc <= 64 {
                        // Guard mask: non-numeric slots (incl. undefined)
                        // are NaN-masked; originals kept for restore.
                        let mut regs = vec![0.0f64; crate::jit_internals::register_file_len(rc)];
                        for r in regs.iter_mut().take(rc) { *r = f64::NAN; }
                        for r in regs.iter_mut().skip(rc + 66) { *r = f64::NAN; }
                        let mut orig: Vec<Option<crate::JsValue>> = vec![None; rc];
                        let mut entry_roots: Vec<Option<crate::JsValue>> = vec![None; 97];
                        // JIT19: same value in two entry slots must share
                        // one root index, else masked bits differ and
                        // native StrictEq says false (999 vs 20000).
                        fn canon(roots: &[Option<crate::JsValue>], v: &crate::JsValue, own: usize) -> usize {
                            roots.iter().position(|r| r.as_ref().is_some_and(|r| r.strict_equals(v))).unwrap_or(own)
                        }
                        for i in 0..rc {
                            if let Some(v) = context.vm.stack.get_register(&frame, i) {
                                orig[i] = Some(v.clone());
                                if let Some(n) = v.as_number() { regs[i] = n; }
                                // A15: undefined encodes as kind-3 so
                                // native StrictEq vs void 0 matches;
                                // entry-root kind-2 never equals it.
                                else { regs[i] = crate::jit_internals::masked_entry_value(&v, canon(&entry_roots, &v, i)); entry_roots[i] = Some(v.clone()); }
                            }
                        }
                        // Argument originals are GC roots for the native run.
                        let mut orig_args: Vec<Option<crate::JsValue>> = Vec::new();
                        for (j, idx) in frame.arguments_range().enumerate() {
                            let v = context.vm.stack.stack.get(idx).cloned();
                            if let Some(n) = v.as_ref().and_then(crate::JsValue::as_number) {
                                regs[rc + 66 + j] = n;
                            } else if let Some(av) = &v {
                                regs[rc + 66 + j] = crate::jit_internals::masked_entry_value(av, canon(&entry_roots, av, 64 + j));
                                entry_roots[64 + j] = v.clone();
                            }
                            orig_args.push(v);
                        }
                        let _roots = (&orig, &orig_args);
                        // Accumulator entry root (index 96) for deopt restore.
                        let acc_entry = context.vm.get_return_value();
                        regs[rc] = match acc_entry.as_number() { Some(n) => n, None => crate::jit_internals::masked_entry_value(&acc_entry, canon(&entry_roots, &acc_entry, 96)) };
                        entry_roots[96] = Some(acc_entry);
                        // A9: save outer roots state before installing ours.
                        let roots_snapshot = crate::jit_internals::take_roots_snapshot();
                        crate::jit_internals::set_entry_roots(entry_roots);
                        regs[rc + 65] = frame.argument_count as f64;
                        crate::jit_internals::set_helper_template(Some(context.intrinsics().templates().ordinary_object().clone()));
                        // A5: native budget = executions still allowed
                        // (prev in count..=max), so native deopts exactly
                        // where the interpreter would throw RuntimeLimit.
                        let budget = if max == u64::MAX { u64::MAX }
                            else { (max + 1).saturating_sub(frame.loop_iteration_count) };
                        let outcome = hook(&frame.code_block, frame.pc, &mut regs, budget);
                        if !matches!(outcome, crate::jit_internals::TierUpOutcome::Bail)
                            && budget != u64::MAX {
                            let remaining = regs[rc + 99];
                            if remaining.is_finite() && remaining >= 0.0 {
                                let consumed = budget.saturating_sub(remaining as u64);
                                context.vm.frame_mut().loop_iteration_count =
                                    frame.loop_iteration_count.saturating_add(consumed);
                            }
                        }
                        match outcome {
                            crate::jit_internals::TierUpOutcome::Completed(acc) => {
                                // A10: resume at CheckReturn, not Return, so
                                // constructor return semantics (primitive ->
                                // this, derived -> TypeError) run in the
                                // interpreter on the native accumulator.
                                let ret_pc = crate::jit_internals::InstructionIterator::new(&frame.code_block.bytecode)
                                    .find(|(_, _, ins)| matches!(ins, crate::jit_internals::Instruction::CheckReturn))
                                    .or_else(|| crate::jit_internals::InstructionIterator::new(&frame.code_block.bytecode)
                                        .find(|(_, _, ins)| matches!(ins, crate::jit_internals::Instruction::Return)))
                                    .map(|(pc, _, _)| pc as u32);
                                if let Some(ret_pc) = ret_pc {
                                    // Completed escape: decode masked acc root.
                                    let v = crate::jit_internals::decode_masked(acc)
                                        .unwrap_or_else(|| acc.into());
                                    context.vm.set_return_value(v);
                                    context.vm.frame_mut().pc = ret_pc;
                                }
                            }
                            crate::jit_internals::TierUpOutcome::Deopt(deopt_pc) => {
                                // Restore register/stack/pc, resume interpreter
                                // at the same pc.
                                for i in 0..rc {
                                    // A6: masked payload decodes to its root;
                                    // a plain NaN is a real NaN written by
                                    // native, never resurrect the stale
                                    // non-numeric original under it.
                                    let v = if let Some(d) = crate::jit_internals::decode_masked(regs[i]) { d }
                                    else { regs[i].into() };
                                    context.vm.stack.set_register(&frame, i, v);
                                }
                                // Restore accumulator + operand stack slots
                                // written above the entry depth, then pc.
                                let acc_v = crate::jit_internals::decode_masked(regs[rc])
                                    .unwrap_or_else(|| regs[rc].into());
                                context.vm.set_return_value(acc_v);
                                let sp = regs[rc + 65];
                                // A7: only an integer sp in range names
                                // operand slots worth restoring.
                                if sp.is_finite() && sp.fract() == 0.0
                                    && sp > frame.argument_count as f64
                                    && sp <= frame.argument_count as f64 + 64.0 {
                                    let depth = ((sp as usize) - frame.argument_count as usize).min(64);
                                    let base = frame.rp as usize + rc;
                                    context.vm.stack.stack.truncate(base);
                                    for k in 0..depth {
                                        let slot = regs[rc + 1 + frame.argument_count as usize + k];
                                        let v = crate::jit_internals::decode_masked(slot)
                                            .unwrap_or_else(|| slot.into());
                                        context.vm.stack.stack.push(v);
                                    }
                                }
                                context.vm.frame_mut().pc = deopt_pc;
                            }
                            crate::jit_internals::TierUpOutcome::Bail => {}
                        }
                        match outcome {
                            crate::jit_internals::TierUpOutcome::Completed(_) => {
                                frame.code_block.jit_deopts.set(0);
                                frame.code_block.jit_bails.set(0);
                                // Next call tiers up at its first
                                // back-edge (hot only grows).
                                frame.code_block.jit_next_tier_at.set(hot);
                            }
                            crate::jit_internals::TierUpOutcome::Deopt(_) => {
                                let deopts = frame.code_block.jit_deopts.get().saturating_add(1);
                                frame.code_block.jit_deopts.set(deopts);
                                frame.code_block.jit_bails.set(0);
                                if deopts >= 3 {
                                    frame.code_block.jit_blacklisted.set(true);
                                } else {
                                    frame.code_block.jit_next_tier_at
                                        .set(hot.saturating_add(1000u64 << deopts.min(6)));
                                }
                            }
                            crate::jit_internals::TierUpOutcome::Bail => {
                                frame.code_block.jit_bails.set(bails.saturating_add(1));
                                frame.code_block.jit_next_tier_at
                                    .set(hot.saturating_add(1000u64 << bails.min(6)));
                            }
                        }
                        crate::jit_internals::clear_helper_roots();
                        crate::jit_internals::restore_roots_snapshot(roots_snapshot);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Operation for IncrementLoopIteration {
    const NAME: &'static str = "IncrementLoopIteration";
    const INSTRUCTION: &'static str = "INST - IncrementLoopIteration";
    const COST: u8 = 3;
}
