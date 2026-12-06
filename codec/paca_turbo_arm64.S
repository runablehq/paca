// ============================================================================
// PACA-Turbo Hand-Scheduled ARM64 NEON Decoder Kernels (Apple M4)
//
// Struct layout (ptb_dec_state_t):
//   +0   lit_p
//   +8   lit_end
//   +16  off_p
//   +24  off_end
//   +32  ext_p
//   +40  ext_end
//   +48  rep_p
//   +56  tok_p
//   +64  tok_end
//   +72  dst_base
//   +80  op
//   +88  blk_end
//   +96  repeat_tbl
//   +104 repeat_step
//   +112 rep0 (uint32_t)
//
// Return value (w0): 0 = OK (pointers updated in *st), -1 = corrupt stream
// ============================================================================

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(PACA_PORTABLE_C)

#ifdef __APPLE__
#  define PACA_ASM_SYM(name) _##name
#else
#  define PACA_ASM_SYM(name) name
#endif


.text
.p2align 5

// ============================================================================
// int ptb_decode_norep_arm64(ptb_dec_state_t *st)
// ============================================================================
.globl PACA_ASM_SYM(ptb_decode_norep_arm64)
PACA_ASM_SYM(ptb_decode_norep_arm64):
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]

    ldp     x1, x2, [x0, #0]        // x1=lit_p, x2=lit_end
    ldr     x3, [x0, #16]           // x3=off_p
    ldp     x4, x5, [x0, #32]       // x4=ext_p, x5=ext_end
    ldp     x6, x12, [x0, #56]      // x6=tok_p, x12=tok_end
    ldp     x8, x9, [x0, #72]       // x8=dst_base, x9=op
    ldr     x11, [x0, #88]          // x11=blk_end
    ldp     x19, x20, [x0, #96]     // x19=repeat_tbl, x20=repeat_step
    ldr     w21, [x0, #112]         // w21=rep0

    // Compute fast horizons: tok_fast_end = tok_end - 32, op_fast_end = blk_end - 64
    sub     x7, x12, #32
    sub     x10, x11, #64
    // Guard against small blocks where tok_end < tok_p + 32 or blk_end < op + 64
    add     x13, x6, #32
    add     x14, x9, #64
    cmp     x12, x13
    ccmp    x11, x14, #0, hi
    b.ls    L_norep_done

    cmp     x6, x7
    ccmp    x9, x10, #2, lo
    ccmp    x1, x2, #2, lo
    b.hi    L_norep_done

    // Check if (op - dst_base) >= 65536: if so, use ultra-lean 25-insn bounds-free loop!
    sub     x13, x9, x8
    cmp     x13, #0x10, lsl #12     // 65536
    b.hs    L_nhi_enter

.p2align 5
L_norep_loop:
    ldrb    w13, [x6], #1           // tok = *tok_p++
    ldrh    w14, [x3], #2           // dist = *(u16*)off_p; off_p += 2
    lsr     w15, w13, #4            // ll = tok >> 4
    and     w16, w13, #15           // ml = tok & 15
    cmp     w15, #15
    b.eq    L_norep_ll_ext

    // Fast literal copy (ll in 0..14): 16B NEON load/store
    ldr     q0, [x1]
    str     q0, [x9]
    add     x1, x1, x15
    add     x9, x9, x15

L_norep_match:
    cmp     w16, #15
    b.eq    L_norep_ml_ext

    // Combined dist==0 (far24) and dist > (op - dst_base) check
    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_norep_dist_cold

L_norep_match_copy:
    mov     w21, w14                // rep0 = dist
    sub     x22, x9, x14            // match = op - dist
    add     x16, x16, #4            // ml += 4
    cmp     w14, #18
    b.lo    L_norep_small_dist

    // Fast match copy (ml in 4..18, dist >= 18): 16B NEON + 2B
    ldr     q0, [x22]
    ldrh    w13, [x22, #16]
    str     q0, [x9]
    strh    w13, [x9, #16]
    add     x9, x9, x16

L_norep_next:
    cmp     x6, x7                  // tok_p < tok_fast_end
    ccmp    x9, x10, #2, lo         // && op < op_fast_end
    ccmp    x1, x2, #2, lo          // && lit_p <= lit_end
    b.ls    L_norep_loop

L_norep_done:
    str     x1, [x0, #0]            // lit_p
    str     x3, [x0, #16]           // off_p
    str     x4, [x0, #32]           // ext_p
    str     x6, [x0, #56]           // tok_p
    str     x9, [x0, #80]           // op
    str     w21, [x0, #112]         // rep0
    mov     w0, #0
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

L_norep_err:
    mov     w0, #-1
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// --- Cold: ll == 15 ---
L_norep_ll_ext:
    cmp     x4, x5
    b.hs    L_norep_err
    ldrb    w15, [x4], #1
    cmp     w15, #255
    b.eq    L_norep_ll_u32
    add     w15, w15, #15
L_norep_ll_copy:
    add     x22, x1, x15            // lit_next = lit_p + ll
    add     x23, x9, x15            // op_next  = op + ll
    cmp     x22, x2                 // lit_next <= lit_end?
    ccmp    x23, x11, #2, ls        // && op_next <= blk_end?
    b.hi    L_norep_err
    // Can we do 64B NEON wildcopy? Need op_next + 64 <= blk_end && lit_next + 64 <= tok_end
    add     x17, x23, #64
    add     x24, x22, #64
    cmp     x17, x11
    ccmp    x24, x12, #2, ls
    b.hi    L_norep_ll_byte
L_norep_ll_wc64:
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    add     x1, x1, #64
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    L_norep_ll_wc64
    mov     x1, x22
    mov     x9, x23
    cmp     x9, x10                 // if op >= op_fast_end, finish this match safely then exit
    b.lo    L_norep_match
    b       L_norep_finish_one_match

L_norep_ll_u32:
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_norep_err
    ldr     w15, [x4], #4
    b       L_norep_ll_copy

L_norep_ll_byte:
    cbz     w15, L_norep_ll_byte_done
L_norep_ll_byte_loop:
    ldrb    w13, [x1], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_norep_ll_byte_loop
L_norep_ll_byte_done:
    cmp     x9, x10
    b.lo    L_norep_match
    b       L_norep_finish_one_match

// --- Cold: dist == 0 (far24) or OOB ---
L_norep_dist_cold:
    cbnz    w14, L_norep_err
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_norep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
    sub     w17, w14, #1
    cmp     x22, x17
    b.ls    L_norep_err
    b       L_norep_match_copy

// --- Cold: small dist (< 18) with ml in 4..18 ---
L_norep_small_dist:
    cmp     w14, #16
    b.hs    L_norep_dist16_17
    ldr     q0, [x22]
    ldr     q1, [x19, x14, lsl #4]
    tbl v0.16b, { v0.16b }, v1.16b
    str     q0, [x9]
    cmp     w16, #16
    b.ls    L_norep_sd_done
    ldrb    w17, [x20, x14]         // step in 9..16
    add     x23, x9, x16            // end = op + ml
    add     x24, x9, x17
L_norep_sd_loop:
    str     q0, [x24]
    add     x24, x24, x17
    cmp     x24, x23
    b.lo    L_norep_sd_loop
L_norep_sd_done:
    add     x9, x9, x16
    b       L_norep_next

L_norep_dist16_17:
    ldr     q0, [x22]
    str     q0, [x9]
    ldr     q1, [x22, #16]
    str     q1, [x9, #16]
    add     x9, x9, x16
    b       L_norep_next

// --- Cold: ml == 15 (ml >= 19) ---
L_norep_ml_ext:
    cmp     x4, x5
    b.hs    L_norep_err
    ldrb    w16, [x4], #1
    cmp     w16, #255
    b.eq    L_norep_ml_u32
    add     w16, w16, #15
L_norep_ml_have:
    cbnz    w14, L_norep_ml_chk
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_norep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
L_norep_ml_chk:
    mov     w21, w14
    add     x16, x16, #4            // ml += 4
    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_norep_err
    add     x23, x9, x16            // op_end = op + ml
    cmp     x23, x11
    b.hi    L_norep_err
    sub     x22, x9, x14            // match = op - dist
    add     x17, x23, #64
    cmp     x17, x11
    b.hi    L_norep_ml_byte
    cmp     w14, #64
    b.lo    L_norep_ml_lt64
L_norep_ml_wc64:
    ldp     q0, q1, [x22]
    ldp     q2, q3, [x22, #32]
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    add     x22, x22, #64
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    L_norep_ml_wc64
    mov     x9, x23
    b       L_norep_next

L_norep_ml_u32:
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_norep_err
    ldr     w16, [x4], #4
    b       L_norep_ml_have

L_norep_ml_lt64:
    cmp     w14, #16
    b.lo    L_norep_ml_small
L_norep_ml_wc16:
    ldr     q0, [x22], #16
    str     q0, [x9], #16
    cmp     x9, x23
    b.lo    L_norep_ml_wc16
    mov     x9, x23
    b       L_norep_next

L_norep_ml_small:
    ldr     q0, [x22]
    ldr     q1, [x19, x14, lsl #4]
    tbl v0.16b, { v0.16b }, v1.16b
    ldrb    w17, [x20, x14]
L_norep_ml_sloop:
    str     q0, [x9]
    add     x9, x9, x17
    cmp     x9, x23
    b.lo    L_norep_ml_sloop
    mov     x9, x23
    b       L_norep_next

L_norep_ml_byte:
    ldrb    w13, [x22], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_norep_ml_byte
    b       L_norep_next

// --- Finish current sequence's match safely after long literal hit op_fast_end ---
L_norep_finish_one_match:
    cmp     w16, #15
    b.ne    L_norep_f1_dist
    cmp     x4, x5
    b.hs    L_norep_err
    ldrb    w16, [x4], #1
    cmp     w16, #255
    b.ne    L_norep_f1_add15
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_norep_err
    ldr     w16, [x4], #4
    b       L_norep_f1_dist
L_norep_f1_add15:
    add     w16, w16, #15
L_norep_f1_dist:
    cbnz    w14, L_norep_f1_copy
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_norep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
L_norep_f1_copy:
    mov     w21, w14
    add     x16, x16, #4
    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_norep_err
    add     x23, x9, x16
    cmp     x23, x11
    b.hi    L_norep_err
    sub     x22, x9, x14
L_norep_f1_bloop:
    ldrb    w13, [x22], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_norep_f1_bloop
    b       L_norep_done

// ============================================================================
// Ultra-lean 25-instruction NOREP loop when (op - dst_base) >= 65536!
// Every 16-bit dist in [1..65535] is guaranteed <= (op - dst_base), so ONE
// single `cmp w14, #18; b.lo` checks BOTH dist==0 (far24) AND dist<18!
// ============================================================================
L_nhi_enter:
    mov     w14, w21                // preserve rep0 if 0 iterations (actually >=1 guaranteed)

.p2align 5
L_nhi_loop:
    ldrb    w13, [x6], #1           // 1. tok
    ldrh    w14, [x3], #2           // 2. dist (0..65535)
    lsr     w15, w13, #4            // 3. ll
    and     w16, w13, #15           // 4. ml
    cmp     w15, #15                // 5.
    b.eq    L_nhi_ll_ext            // 6.
    ldr     q0, [x1]                // 7.
    str     q0, [x9]                // 8.
    add     x1, x1, x15             // 9.
    add     x9, x9, x15             // 10.
L_nhi_match:
    cmp     w16, #15                // 11.
    b.eq    L_nhi_ml_ext            // 12.
L_nhi_match_copy:
    sub     x22, x9, x14            // 13. match = op - dist
    add     x16, x16, #4            // 14. ml += 4
    cmp     w14, #18                // 15. catches dist==0 (far24) AND dist<18!
    b.lo    L_nhi_small_or_far      // 16.
    ldr     q0, [x22]               // 17.
    ldrh    w13, [x22, #16]         // 18.
    str     q0, [x9]                // 19.
    strh    w13, [x9, #16]          // 20.
    add     x9, x9, x16             // 21.
L_nhi_next:
    cmp     x6, x7                  // 22. tok_p < tok_fast_end
    ccmp    x9, x10, #2, lo         // 23. && op < op_fast_end
    ccmp    x1, x2, #2, lo          // 24. && lit_p <= lit_end
    b.ls    L_nhi_loop              // 25. SINGLE BRANCH LATCH!
    mov     w21, w14                // save last dist as rep0
    b       L_norep_done

L_nhi_small_or_far:
    cbz     w14, L_nhi_far24
    cmp     w14, #16
    b.hs    L_nhi_dist16_17
    ldr     q0, [x22]
    ldr     q1, [x19, x14, lsl #4]
    tbl v0.16b, { v0.16b }, v1.16b
    str     q0, [x9]
    cmp     w16, #16
    b.ls    L_nhi_sd_done
    ldrb    w17, [x20, x14]
    add     x23, x9, x16
    add     x24, x9, x17
L_nhi_sd_loop:
    str     q0, [x24]
    add     x24, x24, x17
    cmp     x24, x23
    b.lo    L_nhi_sd_loop
L_nhi_sd_done:
    add     x9, x9, x16
    b       L_nhi_next

L_nhi_dist16_17:
    ldr     q0, [x22]
    str     q0, [x9]
    ldr     q1, [x22, #16]
    str     q1, [x9, #16]
    add     x9, x9, x16
    b       L_nhi_next

L_nhi_far24:
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_norep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
    cmp     w14, #18
    b.lo    L_norep_err
    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_norep_err
    // x16 already had +4 added! Copy 18B since far24 > 65535 >= 18!
    sub     x22, x9, x14
    ldr     q0, [x22]
    ldrh    w13, [x22, #16]
    str     q0, [x9]
    strh    w13, [x9, #16]
    add     x9, x9, x16
    b       L_nhi_next

L_nhi_ll_ext:
    cmp     x4, x5
    b.hs    L_norep_err
    ldrb    w15, [x4], #1
    cmp     w15, #255
    b.eq    L_nhi_ll_u32
    add     w15, w15, #15
L_nhi_ll_copy:
    add     x22, x1, x15
    add     x23, x9, x15
    cmp     x22, x2
    ccmp    x23, x11, #2, ls
    b.hi    L_norep_err
    add     x17, x23, #64
    add     x24, x22, #64
    cmp     x17, x11
    ccmp    x24, x12, #2, ls
    b.hi    L_nhi_ll_byte
L_nhi_ll_wc64:
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    add     x1, x1, #64
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    L_nhi_ll_wc64
    mov     x1, x22
    mov     x9, x23
    cmp     x9, x10
    b.lo    L_nhi_match
    b       L_norep_finish_one_match

L_nhi_ll_u32:
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_norep_err
    ldr     w15, [x4], #4
    b       L_nhi_ll_copy

L_nhi_ll_byte:
    cbz     w15, L_nhi_ll_byte_done
L_nhi_ll_byte_loop:
    ldrb    w13, [x1], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_nhi_ll_byte_loop
L_nhi_ll_byte_done:
    cmp     x9, x10
    b.lo    L_nhi_match
    b       L_norep_finish_one_match

L_nhi_ml_ext:
    cmp     x4, x5
    b.hs    L_norep_err
    ldrb    w16, [x4], #1
    cmp     w16, #255
    b.eq    L_nhi_ml_u32
    add     w16, w16, #15
L_nhi_ml_have:
    cbnz    w14, L_nhi_ml_chk
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_norep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
L_nhi_ml_chk:
    add     x16, x16, #4
    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_norep_err
    add     x23, x9, x16
    cmp     x23, x11
    b.hi    L_norep_err
    sub     x22, x9, x14
    add     x17, x23, #64
    cmp     x17, x11
    b.hi    L_nhi_ml_byte
    cmp     w14, #64
    b.lo    L_nhi_ml_lt64
L_nhi_ml_wc64:
    ldp     q0, q1, [x22]
    ldp     q2, q3, [x22, #32]
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    add     x22, x22, #64
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    L_nhi_ml_wc64
    mov     x9, x23
    b       L_nhi_next

L_nhi_ml_u32:
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_norep_err
    ldr     w16, [x4], #4
    b       L_nhi_ml_have

L_nhi_ml_lt64:
    cmp     w14, #16
    b.lo    L_nhi_ml_small
L_nhi_ml_wc16:
    ldr     q0, [x22], #16
    str     q0, [x9], #16
    cmp     x9, x23
    b.lo    L_nhi_ml_wc16
    mov     x9, x23
    b       L_nhi_next

L_nhi_ml_small:
    ldr     q0, [x22]
    ldr     q1, [x19, x14, lsl #4]
    tbl v0.16b, { v0.16b }, v1.16b
    ldrb    w17, [x20, x14]
L_nhi_ml_sloop:
    str     q0, [x9]
    add     x9, x9, x17
    cmp     x9, x23
    b.lo    L_nhi_ml_sloop
    mov     x9, x23
    b       L_nhi_next

L_nhi_ml_byte:
    ldrb    w13, [x22], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_nhi_ml_byte
    b       L_nhi_next

// ============================================================================
// int ptb_decode_rep_arm64(ptb_dec_state_t *st)
// ============================================================================
.p2align 5
.globl PACA_ASM_SYM(ptb_decode_rep_arm64)
PACA_ASM_SYM(ptb_decode_rep_arm64):
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]

    ldp     x1, x2, [x0, #0]        // x1=lit_p, x2=lit_end
    ldp     x3, x24, [x0, #16]      // x3=off_p, x24=off_end
    ldp     x4, x5, [x0, #32]       // x4=ext_p, x5=ext_end
    ldr     x25, [x0, #48]          // x25=rep_p
    ldp     x6, x12, [x0, #56]      // x6=tok_p, x12=tok_end
    ldp     x8, x9, [x0, #72]       // x8=dst_base, x9=op
    ldr     x11, [x0, #88]          // x11=blk_end
    ldp     x19, x20, [x0, #96]     // x19=repeat_tbl, x20=repeat_step
    ldr     w21, [x0, #112]         // w21=rep0

    // Outer chunk horizon: need tok_p + 64 <= tok_end - 32 => tok_p <= tok_end - 96
    add     x13, x6, #96
    add     x14, x9, #64
    cmp     x12, x13
    ccmp    x11, x14, #0, hs
    b.ls    L_rep_done

    sub     x7, x12, #96            // x7 = tok_chunk_limit
    sub     x10, x11, #64           // x10 = op_fast_end

L_rep_outer:
    cmp     x6, x7                  // tok_p <= tok_end - 96
    ccmp    x9, x10, #2, ls         // && op < op_fast_end
    ccmp    x1, x2, #2, lo          // && lit_p <= lit_end
    ccmp    x3, x24, #2, ls         // && off_p <= off_end
    b.hi    L_rep_done

    ldr     x26, [x25], #8          // rmask = *(u64*)rep_p; rep_p += 8
    mov     w27, #64                // chunk_cnt = 64

.p2align 5
L_rep_loop:
    ldrb    w13, [x6], #1           // tok = *tok_p++
    ldrh    w14, [x3]               // speculative d16 = *(u16*)off_p
    lsr     w15, w13, #4            // ll = tok >> 4
    and     w16, w13, #15           // ml = tok & 15
    tst     x26, #1                 // is_rep?
    lsr     x26, x26, #1            // rmask >>= 1
    add     x17, x3, #2
    csel    x3, x3, x17, ne         // off_p += is_rep ? 0 : 2
    csel    w14, w21, w14, ne       // dist = is_rep ? rep0 : d16
    cmp     w15, #15
    b.eq    L_rep_ll_ext

    // Fast literal copy (ll in 0..14)
    ldr     q0, [x1]
    str     q0, [x9]
    add     x1, x1, x15
    add     x9, x9, x15

L_rep_match:
    cmp     w16, #15
    b.eq    L_rep_ml_ext

    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_rep_dist_cold

L_rep_match_copy:
    mov     w21, w14                // rep0 = dist
    sub     x22, x9, x14            // match = op - dist
    add     x16, x16, #4            // ml += 4
    cmp     w14, #18
    b.lo    L_rep_small_dist

    ldr     q0, [x22]
    ldrh    w13, [x22, #16]
    str     q0, [x9]
    strh    w13, [x9, #16]
    add     x9, x9, x16

L_rep_next:
    subs    w27, w27, #1
    ccmp    x9, x10, #2, ne         // chunk_cnt != 0 && op < op_fast_end
    ccmp    x1, x2, #2, lo          // && lit_p <= lit_end
    ccmp    x3, x24, #2, ls         // && off_p <= off_end
    b.ls    L_rep_loop
    cbz     w27, L_rep_outer        // finished 64-seq chunk -> load next rmask!

L_rep_done:
    str     x1, [x0, #0]            // lit_p
    str     x3, [x0, #16]           // off_p
    str     x4, [x0, #32]           // ext_p
    str     x25, [x0, #48]          // rep_p
    str     x6, [x0, #56]           // tok_p
    str     x9, [x0, #80]           // op
    str     w21, [x0, #112]         // rep0
    mov     w0, #0
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

L_rep_err:
    mov     w0, #-1
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// --- Cold: ll == 15 ---
L_rep_ll_ext:
    cmp     x4, x5
    b.hs    L_rep_err
    ldrb    w15, [x4], #1
    cmp     w15, #255
    b.eq    L_rep_ll_u32
    add     w15, w15, #15
L_rep_ll_copy:
    add     x22, x1, x15
    add     x23, x9, x15
    cmp     x22, x2
    ccmp    x23, x11, #2, ls
    b.hi    L_rep_err
    add     x17, x23, #64
    add     x28, x22, #64
    cmp     x17, x11
    ccmp    x28, x12, #2, ls
    b.hi    L_rep_ll_byte
L_rep_ll_wc64:
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    add     x1, x1, #64
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    L_rep_ll_wc64
    mov     x1, x22
    mov     x9, x23
    cmp     x9, x10
    b.lo    L_rep_match
    b       L_rep_finish_one_match

L_rep_ll_u32:
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_rep_err
    ldr     w15, [x4], #4
    b       L_rep_ll_copy

L_rep_ll_byte:
    cbz     w15, L_rep_ll_byte_done
L_rep_ll_byte_loop:
    ldrb    w13, [x1], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_rep_ll_byte_loop
L_rep_ll_byte_done:
    cmp     x9, x10
    b.lo    L_rep_match
    b       L_rep_finish_one_match

// --- Cold: dist == 0 (far24) or OOB ---
L_rep_dist_cold:
    cbnz    w14, L_rep_err
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_rep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
    sub     w17, w14, #1
    cmp     x22, x17
    b.ls    L_rep_err
    b       L_rep_match_copy

// --- Cold: small dist (< 18) with ml in 4..18 ---
L_rep_small_dist:
    cmp     w14, #16
    b.hs    L_rep_dist16_17
    ldr     q0, [x22]
    ldr     q1, [x19, x14, lsl #4]
    tbl v0.16b, { v0.16b }, v1.16b
    str     q0, [x9]
    cmp     w16, #16
    b.ls    L_rep_sd_done
    ldrb    w17, [x20, x14]
    add     x23, x9, x16
    add     x28, x9, x17
L_rep_sd_loop:
    str     q0, [x28]
    add     x28, x28, x17
    cmp     x28, x23
    b.lo    L_rep_sd_loop
L_rep_sd_done:
    add     x9, x9, x16
    b       L_rep_next

L_rep_dist16_17:
    ldr     q0, [x22]
    str     q0, [x9]
    ldr     q1, [x22, #16]
    str     q1, [x9, #16]
    add     x9, x9, x16
    b       L_rep_next

// --- Cold: ml == 15 (ml >= 19) ---
L_rep_ml_ext:
    cmp     x4, x5
    b.hs    L_rep_err
    ldrb    w16, [x4], #1
    cmp     w16, #255
    b.eq    L_rep_ml_u32
    add     w16, w16, #15
L_rep_ml_have:
    cbnz    w14, L_rep_ml_chk
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_rep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
L_rep_ml_chk:
    mov     w21, w14
    add     x16, x16, #4
    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_rep_err
    add     x23, x9, x16
    cmp     x23, x11
    b.hi    L_rep_err
    sub     x22, x9, x14
    add     x17, x23, #64
    cmp     x17, x11
    b.hi    L_rep_ml_byte
    cmp     w14, #64
    b.lo    L_rep_ml_lt64
L_rep_ml_wc64:
    ldp     q0, q1, [x22]
    ldp     q2, q3, [x22, #32]
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    add     x22, x22, #64
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    L_rep_ml_wc64
    mov     x9, x23
    b       L_rep_next

L_rep_ml_u32:
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_rep_err
    ldr     w16, [x4], #4
    b       L_rep_ml_have

L_rep_ml_lt64:
    cmp     w14, #16
    b.lo    L_rep_ml_small
L_rep_ml_wc16:
    ldr     q0, [x22], #16
    str     q0, [x9], #16
    cmp     x9, x23
    b.lo    L_rep_ml_wc16
    mov     x9, x23
    b       L_rep_next

L_rep_ml_small:
    ldr     q0, [x22]
    ldr     q1, [x19, x14, lsl #4]
    tbl v0.16b, { v0.16b }, v1.16b
    ldrb    w17, [x20, x14]
L_rep_ml_sloop:
    str     q0, [x9]
    add     x9, x9, x17
    cmp     x9, x23
    b.lo    L_rep_ml_sloop
    mov     x9, x23
    b       L_rep_next

L_rep_ml_byte:
    ldrb    w13, [x22], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_rep_ml_byte
    b       L_rep_next

// --- Finish current sequence's match safely after long literal hit op_fast_end ---
L_rep_finish_one_match:
    cmp     w16, #15
    b.ne    L_rep_f1_dist
    cmp     x4, x5
    b.hs    L_rep_err
    ldrb    w16, [x4], #1
    cmp     w16, #255
    b.ne    L_rep_f1_add15
    add     x17, x4, #4
    cmp     x17, x5
    b.hi    L_rep_err
    ldr     w16, [x4], #4
    b       L_rep_f1_dist
L_rep_f1_add15:
    add     w16, w16, #15
L_rep_f1_dist:
    cbnz    w14, L_rep_f1_copy
    add     x17, x4, #3
    cmp     x17, x5
    b.hi    L_rep_err
    ldrh    w14, [x4]
    ldrb    w13, [x4, #2]
    add     x4, x4, #3
    orr     w14, w14, w13, lsl #16
L_rep_f1_copy:
    mov     w21, w14
    add     x16, x16, #4
    sub     w17, w14, #1
    sub     x22, x9, x8
    cmp     x22, x17
    b.ls    L_rep_err
    add     x23, x9, x16
    cmp     x23, x11
    b.hi    L_rep_err
    sub     x22, x9, x14
L_rep_f1_bloop:
    ldrb    w13, [x22], #1
    strb    w13, [x9], #1
    cmp     x9, x23
    b.lo    L_rep_f1_bloop
    b       L_rep_done

#endif // ARM64 && !PACA_PORTABLE_C
