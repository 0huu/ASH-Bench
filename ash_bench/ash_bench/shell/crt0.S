/* Bare-metal RV32IM startup for ASH-Bench PicoRV32 scalar controller */
    .section .init, "ax"
    .global _start
_start:
    /* Deterministic register file initialization (prevents X-propagation in 4-state sim) */
    li x1, 0
    li x2, 0x00010400   /* ASH_STACK_TOP (end of 1 KiB scalar scratchpad SRAM) */
    li x3, 0
    li x4, 0
    li x5, 0
    li x6, 0
    li x7, 0
    li x8, 0
    li x9, 0
    li x10, 0
    li x11, 0
    li x12, 0
    li x13, 0
    li x14, 0
    li x15, 0
    li x16, 0
    li x17, 0
    li x18, 0
    li x19, 0
    li x20, 0
    li x21, 0
    li x22, 0
    li x23, 0
    li x24, 0
    li x25, 0
    li x26, 0
    li x27, 0
    li x28, 0
    li x29, 0
    li x30, 0
    li x31, 0

    /* Zero .bss section */
    la t0, __bss_start
    la t1, __bss_end
1:
    bgeu t0, t1, 2f
    sw zero, 0(t0)
    addi t0, t0, 4
    j 1b
2:
    call ash_kernel_main

    /* Signal completion if kernel returns without writing ASH_SYS_DONE_REG */
    li t0, 0x40010008
    li t1, 1
    sw t1, 0(t0)
3:
    j 3b
