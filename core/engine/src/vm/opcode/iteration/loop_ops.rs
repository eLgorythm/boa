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
                    if frame.argument_count <= 32 {
                        let mut regs = vec![0.0f64; rc + 98];
                        let mut numeric = true;
                        for i in 0..rc {
                            match context.vm.stack.get_register(&frame, i).and_then(crate::JsValue::as_number) {
                                Some(v) => regs[i] = v,
                                // Undefined dead registers read as 0; other
                                // non-numerics abort to the interpreter.
                                None if context.vm.stack.get_register(&frame, i).is_some_and(crate::JsValue::is_undefined) => {}
                                None => { numeric = false; break; }
                            }
                        }
                        if numeric {
                            for (j, idx) in frame.arguments_range().enumerate() {
                                match context.vm.stack.stack.get(idx).and_then(crate::JsValue::as_number) {
                                    Some(v) => regs[rc + 66 + j] = v,
                                    None => { numeric = false; break; }
                                }
                            }
                        }
                        if numeric {
                            if let Some(acc) = hook(&frame.code_block, frame.pc, &regs) {
                                // Jump to the Return instruction; accumulator
                                // becomes the frame return value.
                                let ret_pc = crate::jit_internals::InstructionIterator::new(&frame.code_block.bytecode)
                                    .find(|(_, _, ins)| matches!(ins, crate::jit_internals::Instruction::Return))
                                    .map(|(pc, _, _)| pc as u32);
                                if let Some(ret_pc) = ret_pc {
                                    context.vm.set_return_value(acc.into());
                                    context.vm.frame_mut().pc = ret_pc;
                                }
                            }
                        }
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
