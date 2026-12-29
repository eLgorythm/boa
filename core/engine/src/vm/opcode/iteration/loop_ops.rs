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
            if frame.code_block.jit_hot_count() == 1000 {
                if let Some(hook) = crate::jit_internals::tier_up_hook() {
                    let frame = context.vm.frame().clone();
                    let rc = frame.code_block.register_count as usize;
                    if frame.argument_count <= 32 && rc <= 64 {
                        // Guard mask: non-numeric slots (incl. undefined)
                        // are NaN-masked; originals kept for restore.
                        let mut regs = vec![0.0f64; rc + 100];
                        for r in regs.iter_mut().take(rc) { *r = f64::NAN; }
                        for r in regs.iter_mut().skip(rc + 66) { *r = f64::NAN; }
                        let mut orig: Vec<Option<crate::JsValue>> = vec![None; rc];
                        for i in 0..rc {
                            if let Some(v) = context.vm.stack.get_register(&frame, i) {
                                orig[i] = Some(v.clone());
                                if let Some(n) = v.as_number() { regs[i] = n; }
                            }
                        }
                        // Argument originals are GC roots for the native run.
                        let mut orig_args: Vec<Option<crate::JsValue>> = Vec::new();
                        for (j, idx) in frame.arguments_range().enumerate() {
                            let v = context.vm.stack.stack.get(idx).cloned();
                            if let Some(n) = v.as_ref().and_then(crate::JsValue::as_number) {
                                regs[rc + 66 + j] = n;
                            }
                            orig_args.push(v);
                        }
                        let _roots = (&orig, &orig_args);
                        regs[rc + 65] = frame.argument_count as f64;
                        crate::jit_internals::set_helper_template(Some(context.intrinsics().templates().ordinary_object().clone()));
                        match hook(&frame.code_block, frame.pc, &mut regs) {
                            crate::jit_internals::TierUpOutcome::Completed(acc) => {
                                let ret_pc = crate::jit_internals::InstructionIterator::new(&frame.code_block.bytecode)
                                    .find(|(_, _, ins)| matches!(ins, crate::jit_internals::Instruction::Return))
                                    .map(|(pc, _, _)| pc as u32);
                                if let Some(ret_pc) = ret_pc {
                                    context.vm.set_return_value(acc.into());
                                    context.vm.frame_mut().pc = ret_pc;
                                }
                            }
                            crate::jit_internals::TierUpOutcome::Deopt(deopt_pc) => {
                                // Restore register/stack/pc, resume interpreter
                                // at the same pc.
                                for i in 0..rc {
                                    // NaN slot + non-numeric original = mask,
                                    // keep original; NaN written by native
                                    // over a numeric original is a real NaN.
                                    let v = if regs[i].is_nan() {
                                        if let Some(h) = crate::jit_internals::helper_root(i) { h }
                                        else if orig[i].as_ref().is_some_and(|o| o.as_number().is_none()) {
                                            orig[i].clone().unwrap_or_else(crate::JsValue::undefined)
                                        } else { regs[i].into() }
                                    } else { regs[i].into() };
                                    context.vm.stack.set_register(&frame, i, v);
                                }
                                context.vm.frame_mut().pc = deopt_pc;
                            }
                            crate::jit_internals::TierUpOutcome::Bail => {}
                        }
                        crate::jit_internals::clear_helper_roots();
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
