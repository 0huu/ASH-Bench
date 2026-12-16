/*
 * ASH-Bench Official Hardware Abstraction Layer (ash_hal.h)
 * Standard C99 interface for on-chip PicoRV32 scalar controller.
 *
 * Memory Map (Frozen Contract):
 *   0x0000_0000 - 0x0000_3FFF : Read-only Firmware (.text + .rodata, <= 16 KiB)
 *   0x0001_0000 - 0x0001_1FFF : On-chip Scalar Scratchpad Stack/BSS (8 KiB)
 *   0x2000_0000 - 0x2FFF_FFFF : Off-chip 32-bit Burst DRAM Aperture
 *       0x2000_0000 : Task Metadata & Runtime Plan Descriptor (Read-only)
 *       0x2001_0000 : Persistent Learned Weights Region DRAM[W_BASE : W_END]
 *       0x2010_0000 : Training / Evaluation Sample Stream Buffer
 *       0x2080_0000 : Inference Prediction Output Buffer
 *   0x4000_0000 - 0x4000_FFFF : Agent Custom Accelerator MMIO Aperture
 *   0x4001_0000 - 0x4001_00FF : Shell System Control Registers (train_done, infer_done, cycle_lo/hi)
 */

#ifndef ASH_HAL_H
#define ASH_HAL_H

#include <stdint.h>

/* Frozen System Memory Base Addresses */
#define ASH_FW_BASE           0x00000000u
#define ASH_STACK_TOP         0x00010400u
#define ASH_DRAM_META_BASE    0x20000000u
#define ASH_DRAM_WEIGHT_BASE  0x20010000u
#define ASH_DRAM_WEIGHT_MAX   0x00040000u  /* 256 KiB persistent weight aperture */
#define ASH_DRAM_DATA_BASE    0x20100000u
#define ASH_DRAM_PRED_BASE    0x20800000u
#define ASH_ACCEL_MMIO_BASE   0x40000000u
#define ASH_SYS_MMIO_BASE     0x40010000u

/* Shell System Control Registers */
#define ASH_SYS_PHASE_REG     (*(volatile const uint32_t *)(ASH_SYS_MMIO_BASE + 0x00u)) /* 0 = TRAIN, 1 = INFER */
#define ASH_SYS_SEED_REG      (*(volatile const uint32_t *)(ASH_SYS_MMIO_BASE + 0x04u))
#define ASH_SYS_DONE_REG      (*(volatile uint32_t *)(ASH_SYS_MMIO_BASE + 0x08u))       /* Write 1 to signal completion */
#define ASH_SYS_STATUS_REG    (*(volatile uint32_t *)(ASH_SYS_MMIO_BASE + 0x0Cu))       /* Optional debug/error code */
#define ASH_SYS_CYCLE_LO      (*(volatile const uint32_t *)(ASH_SYS_MMIO_BASE + 0x10u))
#define ASH_SYS_CYCLE_HI      (*(volatile const uint32_t *)(ASH_SYS_MMIO_BASE + 0x14u))

/* Standard MMIO Read/Write Helpers for Custom Accelerator (0x4000_0000 + offset) */
static inline void ash_mmio_write(uint32_t byte_offset, uint32_t value) {
    *(volatile uint32_t *)(ASH_ACCEL_MMIO_BASE + byte_offset) = value;
}

static inline uint32_t ash_mmio_read(uint32_t byte_offset) {
    return *(volatile const uint32_t *)(ASH_ACCEL_MMIO_BASE + byte_offset);
}

/*
 * RISC-V Custom Coprocessor Handshake Intrinsics (PicoRV32 PCPI custom-0 .. custom-3)
 * Encodes standard R-type custom instructions without exposing raw assembly to kernel.c.
 */
#if defined(__riscv)
#define ASH_PCPI_OP0(funct7, rs1_val, rs2_val) ({ \
    uint32_t _rd; \
    uint32_t _r1 = (uint32_t)(rs1_val); \
    uint32_t _r2 = (uint32_t)(rs2_val); \
    __asm__ volatile (".insn r 0x0b, 0, %3, %0, %1, %2" : "=r"(_rd) : "r"(_r1), "r"(_r2), "i"(funct7) : "memory"); \
    _rd; \
})

#define ASH_PCPI_OP1(funct7, rs1_val, rs2_val) ({ \
    uint32_t _rd; \
    uint32_t _r1 = (uint32_t)(rs1_val); \
    uint32_t _r2 = (uint32_t)(rs2_val); \
    __asm__ volatile (".insn r 0x2b, 0, %3, %0, %1, %2" : "=r"(_rd) : "r"(_r1), "r"(_r2), "i"(funct7) : "memory"); \
    _rd; \
})
#else
/* Host C99 syntax-check fallback */
static inline uint32_t ash_pcpi_stub(uint32_t f7, uint32_t a, uint32_t b) { (void)f7; return a ^ b; }
#define ASH_PCPI_OP0(funct7, rs1_val, rs2_val) ash_pcpi_stub((funct7), (rs1_val), (rs2_val))
#define ASH_PCPI_OP1(funct7, rs1_val, rs2_val) ash_pcpi_stub((funct7), (rs1_val), (rs2_val))
#endif

/*
 * Stateless Coordinate-Based PRNG (Bit-exact across C99, NumPy, and Verilog RTL)
 * Guaranteed independent of loop tiling or parallel lane execution order.
 * Pure ARX (Add-Shift-XOR) 32-bit bijection: requires ZERO multipliers (~120 gates in RTL).
 */
static inline uint32_t ash_coord_prng(uint32_t step_idx, uint32_t layer_id, uint32_t elem_idx, uint32_t seed) {
    uint32_t a = seed + (step_idx ^ 0x9E3779B9u);
    uint32_t b = elem_idx + ((layer_id << 16) ^ (layer_id >> 16) ^ 0x7F4A7C15u);
    uint32_t x = a ^ ((b << 13) | (b >> 19));
    x = (x + 0x6D2B79F5u) ^ (x >> 15);
    x = (x + (x << 7)) ^ (x >> 11);
    x = (x + (x << 3) + b) ^ (x >> 16);
    return x;
}

/* Explicit 32-bit Modular Bit-Vector Arithmetic Helpers (UB-free in C99) */
static inline uint32_t ash_u32_add(uint32_t a, uint32_t b) { return a + b; }
static inline uint32_t ash_u32_sub(uint32_t a, uint32_t b) { return a - b; }

static inline int32_t ash_sra32(int32_t val, uint32_t shamt) {
    uint32_t s = shamt & 31u;
    if (s == 0u) return val;
    uint32_t u = (uint32_t)val;
    if (val < 0) {
        return (int32_t)((u >> s) | (~0u << (32u - s)));
    }
    return (int32_t)(u >> s);
}

static inline int8_t ash_clip_int8(int32_t val) {
    if (val > 127) return 127;
    if (val < -128) return -128;
    return (int8_t)val;
}

#endif /* ASH_HAL_H */
