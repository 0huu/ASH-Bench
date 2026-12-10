#include "ash_hal.h"

static void transfer(uint32_t dram, uint32_t tile, uint32_t n, uint32_t write) {
    uint32_t addr = (dram - 0x20000000u) >> 2;
    while (n) {
        uint32_t count = n > 16 ? 16 : n;
        ash_mmio_write(0, addr);
        ash_mmio_write(4, tile);
        ash_mmio_write(8, (write << 8) | (count - 1));
        while (ash_mmio_read(8) & 1) {}
        addr += count; tile += count; n -= count;
    }
}
static uint32_t rd(uint32_t a) { return ASH_PCPI_OP0(1,a,0); }
static void wr(uint32_t a, uint32_t x) { (void)ASH_PCPI_OP0(2,a,x); }
static int32_t dot(uint32_t a, uint32_t b, uint32_t n) {
    return (int32_t)ASH_PCPI_OP0(3,a | (b << 8),n);
}
void ash_kernel_main(void) {
    volatile const uint32_t *m = (volatile const uint32_t *)ASH_DRAM_META_BASE;
    uint32_t infer = ASH_SYS_PHASE_REG, n=m[3], dim=m[4], classes=m[5], steps=m[8];
    uint32_t words=dim>>2;
    if (!infer) {
        for (uint32_t k=0;k<words;k++) wr(64+k,0);
        for (uint32_t c=0;c<classes;c++) transfer(ASH_DRAM_WEIGHT_BASE+c*dim,64,words,1);
        for (uint32_t step=0;step<steps;step++) {
            uint32_t i=step % n;
            uint32_t addr=ASH_DRAM_DATA_BASE+i*(dim+4);
            uint32_t c=*(volatile const uint32_t *)(addr+dim);
            if (c>=classes) continue;
            transfer(addr,0,words,0);
            transfer(ASH_DRAM_WEIGHT_BASE+c*dim,64,words,0);
            for (uint32_t k=0;k<words;k++) {
                uint32_t x=rd(k), w=rd(64+k);
                wr(64+k, ASH_PCPI_OP0(4,x,w));
            }
            transfer(ASH_DRAM_WEIGHT_BASE+c*dim,64,words,1);
        }
    } else {
        volatile uint8_t *out=(volatile uint8_t *)ASH_DRAM_PRED_BASE;
        for (uint32_t i=0;i<n;i++) {
            transfer(ASH_DRAM_DATA_BASE+i*dim,0,words,0);
            int32_t best=-2147483647; uint32_t pred=0;
            for (uint32_t c=0;c<classes;c++) {
                transfer(ASH_DRAM_WEIGHT_BASE+c*dim,64,words,0);
                int32_t d=dot(0,64,words), norm=dot(64,64,words);
                int32_t score=16*d-norm;
                if (score>best) { best=score; pred=c; }
            }
            out[i]=(uint8_t)pred;
        }
    }
    ASH_SYS_DONE_REG=1;
}
