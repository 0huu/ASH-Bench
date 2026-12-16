#include "ash_hal.h"

#define MODEL_MAGIC 0x534f4c31u
#define MAX_EXEMPLARS 512u
#define MASK_OFFSET 0x100u
#define EXEMPLAR_OFFSET 0x200u
#define RECORD_WORDS 10u
#define NEIGHBORS 8u
#define MAX_CLASSES 10u

enum transfer_kind {
    RAW = 0,
    LOAD_MASK = 1,
    SAVE_MASK = 2,
    SCAN = 3,
    LOAD_QUERY = 4
};

static uint32_t word_address(uint32_t address)
{
    return (address - ASH_DRAM_META_BASE) >> 2;
}

static void transfer(enum transfer_kind kind, uint32_t address, uint32_t words)
{
    (void)ASH_PCPI_OP0(3, word_address(address), ((uint32_t)kind << 16) | words);
}

static uint32_t record_address(uint32_t index)
{
    return ASH_DRAM_WEIGHT_BASE + EXEMPLAR_OFFSET + (4u * RECORD_WORDS) * index;
}

static void configure_scan(uint32_t words)
{
    uint32_t dim_shift = words == 64u ? 0u : (words == 16u ? 2u : 4u);
    ash_mmio_write(0x00u, (dim_shift << 16) | 0x3ffu);
}

static int32_t class_score(uint32_t label)
{
    return (int32_t)ASH_PCPI_OP0(5, label, 0u);
}

static uint32_t coefficient_update(uint32_t packed, uint32_t label, int32_t delta)
{
    uint32_t shift = 3u * label;
    uint32_t bits = (packed >> shift) & 7u;
    int32_t old = (int32_t)(bits ^ 4u) - 4;
    int32_t next = old + delta;
    if (next < -4 || next > 3) return packed;
    return (packed & ~(7u << shift)) | (((uint32_t)next & 7u) << shift);
}

static uint32_t margin_update(uint32_t packed, uint32_t label, uint32_t classes)
{
    uint32_t rival = 0u;
    int32_t runner_score = -10000000;
    int32_t known_score = class_score(label);
    for (uint32_t c = 0u; c < classes; ++c) {
        if (c != label) {
            int32_t score = class_score(c);
            if (score > runner_score) {
                rival = c;
                runner_score = score;
            }
        }
    }
    if (known_score - runner_score < 180) {
        uint32_t raised = coefficient_update(packed, label, 1);
        uint32_t lowered = coefficient_update(raised, rival, -1);
        if (raised != packed && lowered != raised) return lowered;
    }
    return packed;
}

static void train(uint32_t count, uint32_t dim, uint32_t classes, uint32_t rounds)
{
    volatile uint32_t *model = (volatile uint32_t *)ASH_DRAM_WEIGHT_BASE;
    uint32_t words = dim >> 2;
    uint32_t stride = dim + 4u;
    uint32_t calibration_count = count < 112u ? count : 112u;

    model[0] = 0u;
    (void)ASH_PCPI_OP0(4, words, 2u);
    for (uint32_t i = 0u; i < calibration_count; ++i) {
        transfer(RAW, ASH_DRAM_DATA_BASE + i * stride, words);
        (void)ASH_PCPI_OP0(4, words, 1u);
    }
    transfer(SAVE_MASK, ASH_DRAM_WEIGHT_BASE + MASK_OFFSET, words);
    configure_scan(words);

    // A full exemplar dictionary is installed at every budget. At 2M only
    // the early prefix receives the additional discriminative kernel update.
    uint32_t active = rounds == 0u && count > 260u ? 260u : count;
    uint32_t source = ASH_DRAM_DATA_BASE;
    for (uint32_t i = 0u; i < count; ++i, source += stride) {
        uint32_t label = *(volatile const uint32_t *)(source + dim);
        if (label >= classes) label = 0u;
        transfer(RAW, source, words);
        (void)ASH_PCPI_OP0(4, words, 0u);
        uint32_t coefficients = 0u;
        if (i < active) {
            transfer(SCAN, record_address(0u), i * RECORD_WORDS);
            coefficients = margin_update(0u, label, classes);
        }
        uint32_t destination = word_address(record_address(i));
        (void)ASH_PCPI_OP0(7, destination | (label << 24), coefficients);
    }

    // At the largest budget, revisit packed dual coefficients in place.
    // Scan includes the exemplar's current coefficient, as in the kernel
    // perceptron's ordinary prediction before each update.
    if (rounds > 1u) {
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            for (uint32_t k = 0u; k < count; ++k) {
                if (ASH_SYS_CYCLE_LO > 31500000u) break;
                uint32_t i = pass == 0u ? count - 1u - k : k;
                uint32_t address = record_address(i);
                volatile uint32_t *record = (volatile uint32_t *)address;
                uint32_t previous = record[8];
                uint32_t label = record[9];
                transfer(LOAD_QUERY, address, 8u);
                transfer(SCAN, record_address(0u), count * RECORD_WORDS);
                uint32_t updated = margin_update(previous, label, classes);
                if (updated != previous) record[8] = updated;
            }
        }
    }

    model[1] = count;
    model[2] = dim;
    model[3] = classes;
    model[4] = rounds;
    model[0] = MODEL_MAGIC;
}

static uint32_t predict(uint32_t classes, uint32_t words, uint32_t rounds)
{
    volatile int32_t votes[MAX_CLASSES];
    for (uint32_t c = 0u; c < classes; ++c) votes[c] = 0;
    uint32_t best_distance = ASH_PCPI_OP0(6, 0u, 0u) & 0x3fffu;
    uint32_t scale = words == 64u ? 6u : (words == 16u ? 4u : 2u);
    for (uint32_t rank = 0u; rank < NEIGHBORS; ++rank) {
        uint32_t neighbor = ASH_PCPI_OP0(6, rank, 0u);
        uint32_t distance = neighbor & 0x3fffu;
        uint32_t label = neighbor >> 14;
        if (distance < 0x3fffu && label < classes) {
            uint32_t bucket = (distance - best_distance) >> scale;
            votes[label] += (int32_t)(192u / (1u + bucket));
        }
    }

    uint32_t result = 0u;
    int32_t maximum = -10000000;
    for (uint32_t c = 0u; c < classes; ++c) {
        int32_t kernel = class_score(c);
        // A larger support set increases the scale of the signed kernel sum.
        kernel /= rounds == 0u ? 2 : 4;
        int32_t score = votes[c] * 2 + kernel;
        if (score > maximum) {
            maximum = score;
            result = c;
        }
    }
    return result;
}

static void infer(uint32_t count, uint32_t dim, uint32_t classes)
{
    volatile const uint32_t *model = (volatile const uint32_t *)ASH_DRAM_WEIGHT_BASE;
    volatile uint8_t *predictions = (volatile uint8_t *)ASH_DRAM_PRED_BASE;
    uint32_t exemplars = model[1];
    if (model[0] != MODEL_MAGIC || model[2] != dim || model[3] != classes ||
        exemplars == 0u || exemplars > MAX_EXEMPLARS) {
        for (uint32_t i = 0u; i < count; ++i) predictions[i] = 0u;
        return;
    }

    uint32_t words = dim >> 2;
    uint32_t rounds = model[4];
    transfer(LOAD_MASK, ASH_DRAM_WEIGHT_BASE + MASK_OFFSET, words);
    configure_scan(words);
    uint32_t source = ASH_DRAM_DATA_BASE;
    for (uint32_t i = 0u; i < count; ++i, source += dim) {
        transfer(RAW, source, words);
        (void)ASH_PCPI_OP0(4, words, 0u);
        transfer(SCAN, record_address(0u), exemplars * RECORD_WORDS);
        predictions[i] = (uint8_t)predict(classes, words, rounds);
    }
}

void ash_kernel_main(void)
{
    volatile const uint32_t *meta = (volatile const uint32_t *)ASH_DRAM_META_BASE;
    uint32_t count = meta[3];
    uint32_t dim = meta[4];
    uint32_t classes = meta[5];

    if ((dim == 16u || dim == 64u || dim == 256u) && (classes == 8u || classes == 10u)) {
        if (ASH_SYS_PHASE_REG != 0u) {
            infer(count, dim, classes);
        } else {
            uint32_t planned = meta[8];
            if (planned != 0u && planned < count) count = planned;
            if (count > MAX_EXEMPLARS) count = MAX_EXEMPLARS;
            train(count, dim, classes, meta[9]);
        }
    }
    ASH_SYS_DONE_REG = 1u;
}
