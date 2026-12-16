/* Linker script enforcing ASH-Bench <= 16 KiB read-only firmware cap */
OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    FW_ROM (rx)  : ORIGIN = 0x00000000, LENGTH = 16K
    SCRATCH (rw) : ORIGIN = 0x00010000, LENGTH = 1K
}

SECTIONS
{
    .text : ALIGN(4)
    {
        KEEP(*(.init))
        *(.text .text.*)
        *(.rodata .rodata.* .srodata .srodata.*)
        . = ALIGN(4);
    } > FW_ROM

    .data : ALIGN(4)
    {
        *(.data .data.* .sdata .sdata.*)
        . = ALIGN(4);
    } > SCRATCH AT > FW_ROM

    .bss (NOLOAD) : ALIGN(4)
    {
        __bss_start = .;
        *(.bss .bss.* .sbss .sbss.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > SCRATCH
}
