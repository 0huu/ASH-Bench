/*
 * M1 Smoke & Baseline Pure C99 Kernel (`kernel.c`)
 * Exercises:
 *   - ash_hal.h MMIO Burst DMA transfers (DRAM <-> 1 KiB Tile OpenRAM)
 *   - ash_hal.h PCPI custom instructions:
 *       funct7=0: 4-way int8 SIMD dot-product
 *       funct7=1: Tile SRAM read
 *       funct7=2: Tile SRAM write
 *   - Parameterized across arbitrary vector dimensions `dim` (multiple of 4, e.g. 16, 32, 64, 256)
 *   - Cold-restart training -> DRAM[W_BASE] persistence -> cold-restart inference
 */

#include "ash_hal.h"

#define REG_DMA_DRAM_WADDR  0x00u
#define REG_DMA_SRAM_WADDR  0x04u
#define REG_DMA_CTRL        0x08u

static inline void dma_load_words(uint32_t dram_byte_addr, uint32_t sram_word_idx, uint32_t num_words) {
    uint32_t waddr = (dram_byte_addr - 0x20000000u) >> 2;
    while (num_words > 0u) {
        uint32_t chunk = (num_words > 16u) ? 16u : num_words;
        ash_mmio_write(REG_DMA_DRAM_WADDR, waddr);
        ash_mmio_write(REG_DMA_SRAM_WADDR, sram_word_idx);
        ash_mmio_write(REG_DMA_CTRL, (chunk - 1u));
        while (ash_mmio_read(REG_DMA_CTRL) & 1u) {}
        waddr         += chunk;
        sram_word_idx += chunk;
        num_words     -= chunk;
    }
}

static inline void dma_store_words(uint32_t sram_word_idx, uint32_t dram_byte_addr, uint32_t num_words) {
    uint32_t waddr = (dram_byte_addr - 0x20000000u) >> 2;
    while (num_words > 0u) {
        uint32_t chunk = (num_words > 16u) ? 16u : num_words;
        ash_mmio_write(REG_DMA_DRAM_WADDR, waddr);
        ash_mmio_write(REG_DMA_SRAM_WADDR, sram_word_idx);
        ash_mmio_write(REG_DMA_CTRL, (1u << 8) | (chunk - 1u));
        while (ash_mmio_read(REG_DMA_CTRL) & 1u) {}
        waddr         += chunk;
        sram_word_idx += chunk;
        num_words     -= chunk;
    }
}

static inline int32_t simd_dot4(uint32_t packed_a, uint32_t packed_b) {
    return (int32_t)ASH_PCPI_OP0(0, packed_a, packed_b);
}

static inline uint32_t tile_sram_read(uint32_t idx) {
    return ASH_PCPI_OP0(1, idx, 0u);
}

static inline void tile_sram_write(uint32_t idx, uint32_t val) {
    (void)ASH_PCPI_OP0(2, idx, val);
}

void ash_kernel_main(void) {
    volatile const uint32_t *meta = (volatile const uint32_t *)ASH_DRAM_META_BASE;
    uint32_t phase_infer = ASH_SYS_PHASE_REG;
    uint32_t n_samples   = meta[3];
    uint32_t dim_bytes   = meta[4];   /* Parameterized input byte length (e.g. 16, 64, 256) */
    uint32_t n_classes   = meta[5];   /* e.g. 8 classes */
    uint32_t max_steps   = meta[8];   /* Planned training steps */
    uint32_t lr_shift    = meta[9];   /* Learning rate shift */

    if (n_classes > 16u) n_classes = 16u;
    uint32_t words_per_vec = dim_bytes >> 2;
    if (words_per_vec == 0u) words_per_vec = 1u;

    /* Tile size in words: up to 16 words (64 int8 features) per tile so weights + input fit in 256-word SRAM */
    uint32_t tile_words = (words_per_vec > 16u) ? 16u : words_per_vec;

    if (phase_infer == 0u) {
        /* ==================== ON-CHIP TRAINING PHASE ==================== */
        uint32_t total_steps = (max_steps > 0u) ? max_steps : n_samples;
        for (uint32_t step = 0u; step < total_steps; step++) {
            uint32_t sample_idx = step % n_samples;
            /* Sample layout in DRAM_DATA: [dim_bytes features | 4-byte aligned label word] */
            uint32_t stride_bytes = dim_bytes + 4u;
            uint32_t sample_addr  = ASH_DRAM_DATA_BASE + sample_idx * stride_bytes;
            uint32_t target_cls   = *(volatile const uint32_t *)(sample_addr + dim_bytes) & 0xFFu;

            int32_t scores[16];
            for (uint32_t c = 0u; c < n_classes; c++) scores[c] = 0;

            /* Loop Tiling over feature dimension */
            for (uint32_t w_off = 0u; w_off < words_per_vec; w_off += tile_words) {
                uint32_t cur_tw = (words_per_vec - w_off < tile_words) ? (words_per_vec - w_off) : tile_words;
                /* Load input tile into SRAM[0 .. cur_tw-1] */
                dma_load_words(sample_addr + (w_off << 2), 0u, cur_tw);

                for (uint32_t c = 0u; c < n_classes; c++) {
                    uint32_t w_dram = ASH_DRAM_WEIGHT_BASE + ((c * words_per_vec + w_off) << 2);
                    /* Load class weight tile into SRAM[32 .. 32+cur_tw-1] */
                    dma_load_words(w_dram, 32u, cur_tw);
                    int32_t acc = scores[c];
                    for (uint32_t k = 0u; k < cur_tw; k++) {
                        acc = (int32_t)ash_u32_add((uint32_t)acc, (uint32_t)simd_dot4(tile_sram_read(k), tile_sram_read(32u + k)));
                    }
                    scores[c] = acc;
                }
            }

            /* Find predicted class argmax */
            uint32_t pred_cls = 0u;
            int32_t  best_sc  = scores[0];
            for (uint32_t c = 1u; c < n_classes; c++) {
                if (scores[c] > best_sc) {
                    best_sc  = scores[c];
                    pred_cls = c;
                }
            }

            /* Margin / Perceptron update if misclassified or margin < 64 */
            if (pred_cls != target_cls || (scores[target_cls] - best_sc) < 64) {
                for (uint32_t w_off = 0u; w_off < words_per_vec; w_off += tile_words) {
                    uint32_t cur_tw = (words_per_vec - w_off < tile_words) ? (words_per_vec - w_off) : tile_words;
                    dma_load_words(sample_addr + (w_off << 2), 0u, cur_tw);

                    /* Positive update on target_cls, negative update on pred_cls (if != target_cls) */
                    uint32_t cls_pair[2] = { target_cls, pred_cls };
                    uint32_t num_upd = (pred_cls != target_cls) ? 2u : 1u;
                    for (uint32_t u = 0u; u < num_upd; u++) {
                        uint32_t c = cls_pair[u];
                        int32_t dir = (u == 0u) ? 1 : -1;
                        uint32_t w_dram = ASH_DRAM_WEIGHT_BASE + ((c * words_per_vec + w_off) << 2);
                        dma_load_words(w_dram, 64u, cur_tw);
                        for (uint32_t k = 0u; k < cur_tw; k++) {
                            uint32_t x_pack = tile_sram_read(k);
                            uint32_t w_pack = tile_sram_read(64u + k);
                            uint32_t nw = 0u;
                            for (uint32_t lane = 0u; lane < 4u; lane++) {
                                int32_t xi = (int8_t)((x_pack >> (lane * 8u)) & 0xFFu);
                                int32_t wi = (int8_t)((w_pack >> (lane * 8u)) & 0xFFu);
                                int32_t delta = ash_sra32(dir * xi, lr_shift);
                                if (delta == 0 && xi != 0) delta = (dir * xi > 0) ? 1 : -1;
                                int8_t  wn = ash_clip_int8(wi + delta);
                                nw |= ((uint32_t)(uint8_t)wn) << (lane * 8u);
                            }
                            tile_sram_write(64u + k, nw);
                        }
                        dma_store_words(64u, w_dram, cur_tw);
                    }
                }
            }
        }
    } else {
        /* ==================== COLD-RESTART INFERENCE PHASE ==================== */
        volatile uint8_t *pred_out = (volatile uint8_t *)ASH_DRAM_PRED_BASE;
        for (uint32_t i = 0u; i < n_samples; i++) {
            uint32_t sample_addr = ASH_DRAM_DATA_BASE + i * dim_bytes;
            int32_t scores[16];
            for (uint32_t c = 0u; c < n_classes; c++) scores[c] = 0;

            for (uint32_t w_off = 0u; w_off < words_per_vec; w_off += tile_words) {
                uint32_t cur_tw = (words_per_vec - w_off < tile_words) ? (words_per_vec - w_off) : tile_words;
                dma_load_words(sample_addr + (w_off << 2), 0u, cur_tw);
                for (uint32_t c = 0u; c < n_classes; c++) {
                    uint32_t w_dram = ASH_DRAM_WEIGHT_BASE + ((c * words_per_vec + w_off) << 2);
                    dma_load_words(w_dram, 32u, cur_tw);
                    int32_t acc = scores[c];
                    for (uint32_t k = 0u; k < cur_tw; k++) {
                        acc = (int32_t)ash_u32_add((uint32_t)acc, (uint32_t)simd_dot4(tile_sram_read(k), tile_sram_read(32u + k)));
                    }
                    scores[c] = acc;
                }
            }

            uint32_t pred_cls = 0u;
            int32_t  best_sc  = scores[0];
            for (uint32_t c = 1u; c < n_classes; c++) {
                if (scores[c] > best_sc) {
                    best_sc  = scores[c];
                    pred_cls = c;
                }
            }
            pred_out[i] = (uint8_t)pred_cls;
        }
    }

    ASH_SYS_DONE_REG = 1u;
}
