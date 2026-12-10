#include "ash_hal.h"

#define REG_DMA_DRAM_WADDR 0x00u
#define REG_DMA_SRAM_WADDR 0x04u
#define REG_DMA_CTRL 0x08u
#define MAX_DIM 256u
#define MAX_CLASSES 10u
#define SUM_BASE ASH_DRAM_WEIGHT_BASE
#define COUNT_BASE (ASH_DRAM_WEIGHT_BASE + 0x8000u)

static inline void dma_load(uint32_t da, uint32_t sa, uint32_t n) {
    uint32_t wa=(da-0x20000000u)>>2;
    while(n){uint32_t k=n>16u?16u:n;ash_mmio_write(REG_DMA_DRAM_WADDR,wa);
        ash_mmio_write(REG_DMA_SRAM_WADDR,sa);ash_mmio_write(REG_DMA_CTRL,k-1u);
        while(ash_mmio_read(REG_DMA_CTRL)&1u){} wa+=k;sa+=k;n-=k;}
}
static inline uint32_t tile_read(uint32_t i){return ASH_PCPI_OP0(1,i,0u);}
static inline uint32_t dist4(uint32_t a,uint32_t b){return ASH_PCPI_OP0(3,a,b);}
static inline uint32_t sum_addr(uint32_t c,uint32_t f){return SUM_BASE+((c*MAX_DIM+f)*2u);}
static inline int32_t get_sum(uint32_t c,uint32_t f){return (int16_t)*(volatile uint16_t*)sum_addr(c,f);}
static inline void put_sum(uint32_t c,uint32_t f,int32_t v){*(volatile uint16_t*)sum_addr(c,f)=(uint16_t)(int16_t)v;}

void ash_kernel_main(void) {
    volatile const uint32_t *meta=(volatile const uint32_t*)ASH_DRAM_META_BASE;
    uint32_t infer=ASH_SYS_PHASE_REG, n=meta[3], dim=meta[4], classes=meta[5];
    uint32_t steps=meta[8], words=(dim+3u)>>2;
    if(classes>MAX_CLASSES) classes=MAX_CLASSES;
    if(dim>MAX_DIM) dim=MAX_DIM;
    if(!infer){
        volatile uint16_t *cnt=(volatile uint16_t*)COUNT_BASE;
        for(uint32_t c=0;c<classes;c++) cnt[c]=0;
        for(uint32_t c=0;c<classes;c++) for(uint32_t f=0;f<dim;f++) put_sum(c,f,0);
        uint32_t it=steps<n?steps:n;
        for(uint32_t s=0;s<it;s++){
            uint32_t a=ASH_DRAM_DATA_BASE+s*(dim+4u);
            uint32_t y=*(volatile const uint32_t*)(a+dim)&255u;
            if(y>=classes) continue;
            cnt[y]++;
            for(uint32_t f=0;f<dim;f++){
                int32_t x=(int8_t)*(volatile const uint8_t*)(a+f);
                put_sum(y,f,get_sum(y,f)+x);
            }
        }
        /* Persist rounded class means as byte prototypes in the same aperture. */
        volatile int8_t *proto=(volatile int8_t*)(ASH_DRAM_WEIGHT_BASE+0x4000u);
        for(uint32_t c=0;c<classes;c++){
            uint32_t den=cnt[c]?cnt[c]:1u;
            for(uint32_t f=0;f<dim;f++){
                int32_t v=get_sum(c,f), q=v>=0?(v+(int32_t)den/2)/(int32_t)den:
                    -((-v+(int32_t)den/2)/(int32_t)den);
                proto[c*MAX_DIM+f]=(int8_t)q;
            }
        }
    } else {
        volatile uint8_t *out=(volatile uint8_t*)ASH_DRAM_PRED_BASE;
        volatile int8_t *proto=(volatile int8_t*)(ASH_DRAM_WEIGHT_BASE+0x4000u);
        for(uint32_t s=0;s<n;s++){
            uint32_t a=ASH_DRAM_DATA_BASE+s*dim, best=0;
            uint32_t bestd=0xffffffffu;
            for(uint32_t c=0;c<classes;c++){
                uint32_t d=0;
                /* Pack input and prototype tiles in SRAM; the custom op computes
                   four signed absolute differences per instruction. */
                for(uint32_t w=0;w<words;w++){
                    uint32_t x=*(volatile const uint32_t*)(a+4u*w);
                    uint32_t p=*(volatile const uint32_t*)(proto+c*MAX_DIM+4u*w);
                    d+=dist4(x,p);
                }
                if(d<bestd){bestd=d;best=c;}
            }
            out[s]=(uint8_t)best;
        }
    }
    ASH_SYS_DONE_REG=1u;
}
