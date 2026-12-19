/*
 * Copyright 2026, ember arlynx
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

/* vCPU tests for the RISC-V hypervisor extension. A helper thread bound to a
 * vCPU runs in VS-mode with vsatp Bare, so it executes the test's code at the
 * same addresses; its only way out is a fault, which these tests receive on
 * the helper's fault endpoint. */

#include <autoconf.h>
#include <sel4test-driver/gen_config.h>
#include <sel4/sel4.h>
#include <vka/object.h>
#include <vka/capops.h>
#include <vspace/vspace.h>
#include <utils/util.h>

#include "../helpers.h"

#ifdef CONFIG_RISCV_HYPERVISOR_SUPPORT

#define CAUSE_ECALL_VS          10
#define CAUSE_VIRTUAL_INST      22
#define CAUSE_ILLEGAL_INST      2
#define INSN_WFI                0x10500073
#define INSN_CSRR_T0_SSTATUS    0x100022f3
#define SSTATUS_FS_INITIAL      0x2000
#define SSTATUS_SPP             0x100

/* The guest: a0 = result buffer, a1 = a 64-byte-aligned block to zero.
 * result[0] = sscratch, result[1] = sstatus, result[2] = stimecmp, then WFI
 * (a virtual-instruction fault: hstatus.VTW), cbo.zero (a1) (executes:
 * henvcfg.CBZE), ecall (a VS ecall fault). */
extern char vcpu_guest[];
/* An sstatus read in VU-mode is a virtual-instruction exception: a vCPU
 * fault for a thread with a vCPU (its VMM decides), an illegal instruction
 * for a thread without one. */
extern char vcpu_native_csr[];
asm(
    "    .text\n"
    "    .align 2\n"
    "    .global vcpu_guest\n"
    "vcpu_guest:\n"
    "    csrr t0, sscratch\n"
    "    sd t0, 0(a0)\n"
    "    csrr t0, sstatus\n"
    "    sd t0, 8(a0)\n"
    "    csrr t0, 0x14d\n"              /* stimecmp: vstimecmp with henvcfg.STCE */
    "    sd t0, 16(a0)\n"
    "    wfi\n"
    "    .word 0x0045a00f\n"            /* cbo.zero (a1) */
    "    ecall\n"
    "1:  j 1b\n"
    "    .global vcpu_native_csr\n"
    "vcpu_native_csr:\n"
    "    csrr t0, sstatus\n"
    "2:  j 2b\n"
);

static seL4_Word guest_result[2][4];
static uint8_t guest_block[2][64] ALIGN(64);

static int alloc_vcpu(env_t env, vka_object_t *vcpu)
{
    return vka_alloc_object(&env->vka, seL4_RISCV_VCPUObject, seL4_VCPUBits, vcpu);
}

static seL4_Word read_vcpu_reg(seL4_CPtr vcpu, seL4_Word reg)
{
    seL4_RISCV_VCPU_ReadRegs_t r = seL4_RISCV_VCPU_ReadRegs(vcpu, reg);
    assert(r.error == seL4_NoError);
    return r.value;
}

/* VCPU0101: a vCPU's registers hold what the hardware would: SIE and SIP keep
 * the VS-level interrupt bits only, TIMECMP starts with no timer. */
static int test_vcpu_regs(env_t env)
{
    vka_object_t vcpu;
    int error = alloc_vcpu(env, &vcpu);
    test_eq(error, 0);

    test_eq(read_vcpu_reg(vcpu.cptr, seL4_VCPUReg_TIMECMP), ~(seL4_Word)0);
    test_eq(read_vcpu_reg(vcpu.cptr, seL4_VCPUReg_SSCRATCH), (seL4_Word)0);

    error = seL4_RISCV_VCPU_WriteRegs(vcpu.cptr, seL4_VCPUReg_SIP, ~(seL4_Word)0);
    test_eq(error, seL4_NoError);
    test_eq(read_vcpu_reg(vcpu.cptr, seL4_VCPUReg_SIP), (seL4_Word)0x222);
    error = seL4_RISCV_VCPU_WriteRegs(vcpu.cptr, seL4_VCPUReg_SIE, ~(seL4_Word)0);
    test_eq(error, seL4_NoError);
    test_eq(read_vcpu_reg(vcpu.cptr, seL4_VCPUReg_SIE), (seL4_Word)0x222);
    error = seL4_RISCV_VCPU_WriteRegs(vcpu.cptr, seL4_VCPUReg_TIMECMP, 12345);
    test_eq(error, seL4_NoError);
    test_eq(read_vcpu_reg(vcpu.cptr, seL4_VCPUReg_TIMECMP), (seL4_Word)12345);

    error = seL4_RISCV_VCPU_WriteRegs(vcpu.cptr, seL4_VCPUReg_Num, 0);
    test_eq(error, seL4_InvalidArgument);

    vka_free_object(&env->vka, &vcpu);
    return sel4test_get_result();
}
DEFINE_TEST(VCPU0101, "RISC-V vCPU registers keep what the hardware would", test_vcpu_regs, true)

/* A thread's privilege is sstatus.SPP in its user context: VS-mode when set,
 * which the kernel grants only to a thread with a vCPU. */
static int set_privilege(seL4_CPtr tcb, bool supervisor)
{
    seL4_UserContext regs;
    int error = seL4_TCB_ReadRegisters(tcb, false, 0, sizeof(regs) / sizeof(seL4_Word), &regs);
    if (error) {
        return error;
    }
    regs.sstatus = supervisor ? SSTATUS_SPP : 0;
    return seL4_TCB_WriteRegisters(tcb, false, 0, sizeof(regs) / sizeof(seL4_Word), &regs);
}

static bool in_supervisor(seL4_CPtr tcb)
{
    seL4_UserContext regs;
    int error = seL4_TCB_ReadRegisters(tcb, false, 0, sizeof(regs) / sizeof(seL4_Word), &regs);
    assert(error == seL4_NoError);
    return (regs.sstatus & SSTATUS_SPP) != 0;
}

/* Advance the faulting thread past its 4-byte instruction and resume it. */
static int skip_and_reply(env_t env, seL4_CPtr tcb, seL4_CPtr reply)
{
    seL4_UserContext regs;
    int error = seL4_TCB_ReadRegisters(tcb, false, 0, sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    regs.pc += 4;
    error = seL4_TCB_WriteRegisters(tcb, false, 0, sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    api_reply(reply, seL4_MessageInfo_new(0, 0, 0, 0));
    return sel4test_get_result();
}

/* Start helper i bound to vcpu in VS-mode, with sscratch = tag, and run it to
 * its VS ecall: check the WFI fault on the way. Returns with the helper
 * blocked on its ecall fault. */
static int run_guest(env_t env, helper_thread_t *helper, seL4_CPtr vcpu, seL4_CPtr fault_ep,
                     seL4_CPtr reply, int i, seL4_Word tag)
{
    int error;
    seL4_MessageInfo_t tag_info;

    create_helper_thread(env, helper);
    seL4_Word guard = seL4_WordBits - env->cspace_size_bits;
    error = api_tcb_set_space(get_helper_tcb(helper), fault_ep, env->cspace_root,
                              api_make_guard_skip_word(guard), env->page_directory, seL4_NilData);
    test_eq(error, seL4_NoError);

    error = seL4_RISCV_VCPU_WriteRegs(vcpu, seL4_VCPUReg_SSCRATCH, tag);
    test_eq(error, seL4_NoError);
    error = seL4_RISCV_VCPU_WriteRegs(vcpu, seL4_VCPUReg_SSTATUS, SSTATUS_FS_INITIAL);
    test_eq(error, seL4_NoError);

    /* without a vCPU a thread cannot be put in VS-mode */
    error = set_privilege(get_helper_tcb(helper), true);
    test_eq(error, seL4_NoError);
    test_assert(!in_supervisor(get_helper_tcb(helper)));

    /* binding a vCPU does not change the thread's mode */
    error = seL4_RISCV_VCPU_SetTCB(vcpu, get_helper_tcb(helper));
    test_eq(error, seL4_NoError);
    test_assert(!in_supervisor(get_helper_tcb(helper)));

    /* The helper has a lower priority than this thread: it first runs when
     * this thread waits for its fault, by then in VS-mode. */
    memset(guest_block[i], 0xa5, sizeof(guest_block[i]));
    start_helper(env, helper, (helper_fn_t) vcpu_guest, (seL4_Word) guest_result[i],
                 (seL4_Word) guest_block[i], 0, 0);
    error = set_privilege(get_helper_tcb(helper), true);
    test_eq(error, seL4_NoError);
    test_assert(in_supervisor(get_helper_tcb(helper)));

    tag_info = api_recv(fault_ep, NULL, reply);
    test_eq(seL4_MessageInfo_get_label(tag_info), (seL4_Word) seL4_Fault_VCPUFault);
    test_eq(seL4_GetMR(seL4_VCPUFault_Cause), (seL4_Word) CAUSE_VIRTUAL_INST);
    test_eq(seL4_GetMR(seL4_VCPUFault_Data), (seL4_Word) INSN_WFI);
    test_assert(in_supervisor(get_helper_tcb(helper)));
    error = skip_and_reply(env, get_helper_tcb(helper), reply);
    test_eq(error, SUCCESS);

    tag_info = api_recv(fault_ep, NULL, reply);
    test_eq(seL4_MessageInfo_get_label(tag_info), (seL4_Word) seL4_Fault_VCPUFault);
    test_eq(seL4_GetMR(seL4_VCPUFault_Cause), (seL4_Word) CAUSE_ECALL_VS);
    test_eq(seL4_GetMR(seL4_VCPUFault_Data), (seL4_Word) 0);

    test_eq(guest_result[i][0], tag);
    test_eq(guest_result[i][1] & SSTATUS_FS_INITIAL, (seL4_Word) SSTATUS_FS_INITIAL);
    test_eq(guest_result[i][2], ~(seL4_Word)0);
    for (int b = 0; b < sizeof(guest_block[i]); b++) {
        test_eq(guest_block[i][b], (uint8_t)0);
    }
    return sel4test_get_result();
}

/* VCPU0102: a thread bound to a vCPU and put in VS-mode runs on that vCPU's state;
 * WFI and VS ecalls come to its fault handler as vCPU faults (WFI with the
 * instruction from stval), cbo.zero executes; two vCPUs keep their own
 * state across switches; deleting a vCPU leaves its thread in VU-mode. */
static int test_vcpu_guest(env_t env)
{
    vka_object_t vcpu[2];
    helper_thread_t helper[2];
    seL4_CPtr fault_ep = vka_alloc_endpoint_leaky(&env->vka);
    seL4_CPtr reply = vka_alloc_reply_leaky(&env->vka);
    seL4_MessageInfo_t tag_info;
    int error;

    for (int i = 0; i < 2; i++) {
        error = alloc_vcpu(env, &vcpu[i]);
        test_eq(error, 0);
    }
    error = run_guest(env, &helper[0], vcpu[0].cptr, fault_ep, reply, 0, 0x5ca7c400);
    test_eq(error, SUCCESS);
    error = run_guest(env, &helper[1], vcpu[1].cptr, fault_ep, reply, 1, 0x5ca7c401);
    test_eq(error, SUCCESS);
    /* the first guest's state survived the second guest running */
    test_eq(read_vcpu_reg(vcpu[0].cptr, seL4_VCPUReg_SSCRATCH), (seL4_Word)0x5ca7c400);

    /* Put the second guest in VU-mode: its sstatus read is a vCPU fault
     * carrying the instruction, and it is still in VU-mode there. */
    seL4_UserContext regs;
    error = seL4_TCB_ReadRegisters(get_helper_tcb(&helper[1]), false, 0,
                                   sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    regs.pc = (seL4_Word) vcpu_native_csr;
    regs.sstatus = 0;
    error = seL4_TCB_WriteRegisters(get_helper_tcb(&helper[1]), false, 0,
                                    sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    api_reply(reply, seL4_MessageInfo_new(0, 0, 0, 0));
    tag_info = api_recv(fault_ep, NULL, reply);
    test_eq(seL4_MessageInfo_get_label(tag_info), (seL4_Word) seL4_Fault_VCPUFault);
    test_eq(seL4_GetMR(seL4_VCPUFault_Cause), (seL4_Word) CAUSE_VIRTUAL_INST);
    test_eq(seL4_GetMR(seL4_VCPUFault_Data), (seL4_Word) INSN_CSRR_T0_SSTATUS);
    test_assert(!in_supervisor(get_helper_tcb(&helper[1])));
    /* the first guest, last seen at its VS ecall, is still in VS-mode */
    test_assert(in_supervisor(get_helper_tcb(&helper[0])));

    /* Delete vcpu[0]: helper[0] is in VU-mode from now on. */
    vka_free_object(&env->vka, &vcpu[0]);
    test_assert(!in_supervisor(get_helper_tcb(&helper[0])));
    error = seL4_TCB_ReadRegisters(get_helper_tcb(&helper[0]), false, 0,
                                   sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    regs.pc = (seL4_Word) vcpu_native_csr;
    error = seL4_TCB_WriteRegisters(get_helper_tcb(&helper[0]), true, 0,
                                    sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    tag_info = api_recv(fault_ep, NULL, reply);
    test_eq(seL4_MessageInfo_get_label(tag_info), (seL4_Word) seL4_Fault_UserException);
    test_eq(seL4_GetMR(seL4_UserException_Number), (seL4_Word) CAUSE_ILLEGAL_INST);
    test_eq(seL4_GetMR(seL4_UserException_FaultIP), (seL4_Word) vcpu_native_csr);

    cleanup_helper(env, &helper[0]);
    cleanup_helper(env, &helper[1]);
    vka_free_object(&env->vka, &vcpu[1]);
    return sel4test_get_result();
}
DEFINE_TEST(VCPU0102, "RISC-V guest in VS-mode: vCPU faults, state per vCPU, deletion",
            test_vcpu_guest, true)

/* With the hypervisor extension a VSpace root is its own object and cap type,
 * as on AArch64: it is what an ASID pool takes and what pages and page tables
 * are mapped into, and a page table is neither. */
static int test_vspace_root_cap(env_t env)
{
    vka_object_t vspace, pt, pt2;
    cspacepath_t src, dst;
    int error;

    error = vka_alloc_vspace_root(&env->vka, &vspace);
    test_eq(error, 0);
    error = vka_alloc_page_table(&env->vka, &pt);
    test_eq(error, 0);
    error = vka_alloc_page_table(&env->vka, &pt2);
    test_eq(error, 0);
    vka_cspace_make_path(&env->vka, vspace.cptr, &src);
    error = vka_cspace_alloc_path(&env->vka, &dst);
    test_eq(error, 0);

    /* a root without an ASID cannot be copied, and nothing maps into it */
    error = vka_cnode_copy(&dst, &src, seL4_AllRights);
    test_eq(error, seL4_IllegalOperation);
    error = seL4_RISCV_PageTable_Map(pt.cptr, vspace.cptr, 0x40000000, seL4_RISCV_Default_VMAttributes);
    test_eq(error, seL4_InvalidCapability);

    /* a page table is not a VSpace root */
    error = seL4_RISCV_ASIDPool_Assign(env->asid_pool, pt.cptr);
    test_eq(error, seL4_InvalidCapability);
    error = seL4_RISCV_ASIDPool_Assign(env->asid_pool, vspace.cptr);
    test_eq(error, seL4_NoError);
    error = seL4_RISCV_ASIDPool_Assign(env->asid_pool, vspace.cptr);
    test_eq(error, seL4_InvalidCapability);
    error = vka_cnode_copy(&dst, &src, seL4_AllRights);
    test_eq(error, seL4_NoError);

    /* a VSpace root is not a page table: it has no invocations */
    error = seL4_RISCV_PageTable_Map(vspace.cptr, vspace.cptr, 0x40000000, seL4_RISCV_Default_VMAttributes);
    test_eq(error, seL4_IllegalOperation);
    error = seL4_RISCV_PageTable_Unmap(vspace.cptr);
    test_eq(error, seL4_IllegalOperation);

    /* page tables map into the root, through either cap to it, and not into
     * one another */
    error = seL4_RISCV_PageTable_Map(pt.cptr, dst.capPtr, 0x40000000, seL4_RISCV_Default_VMAttributes);
    test_eq(error, seL4_NoError);
    error = seL4_RISCV_PageTable_Map(pt2.cptr, pt.cptr, 0x40000000, seL4_RISCV_Default_VMAttributes);
    test_eq(error, seL4_InvalidCapability);
    error = seL4_RISCV_PageTable_Map(pt2.cptr, vspace.cptr, 0x40000000, seL4_RISCV_Default_VMAttributes);
    test_eq(error, seL4_NoError);

    /* the root goes with its last cap; its page tables then unmap */
    error = vka_cnode_delete(&dst);
    test_eq(error, seL4_NoError);
    vka_free_object(&env->vka, &vspace);
    error = seL4_RISCV_PageTable_Unmap(pt2.cptr);
    test_eq(error, seL4_NoError);
    error = seL4_RISCV_PageTable_Unmap(pt.cptr);
    test_eq(error, seL4_NoError);
    vka_free_object(&env->vka, &pt2);
    vka_free_object(&env->vka, &pt);
    vka_cspace_free(&env->vka, dst.capPtr);
    return sel4test_get_result();
}
DEFINE_TEST(VSPACE0100, "RISC-V H: the VSpace root is its own cap type", test_vspace_root_cap, true)

/* A page of code that is its own data: it loads the word at offset 64 of the
 * page it runs in and stops at an illegal instruction. */
extern char vmid_probe[], vmid_probe_end[];
asm(
    "    .text\n"
    "    .align 2\n"
    "    .option push\n"
    "    .option norvc\n"
    "    .global vmid_probe\n"
    "vmid_probe:\n"
    "    auipc t0, 0\n"
    "    ld a0, 64(t0)\n"
    "    .word 0\n"
    "    .global vmid_probe_end\n"
    "vmid_probe_end:\n"
    "    .option pop\n"
);

#define VMID_VSPACES        264
#define VMID_PROBE_VADDR    0x10000000ul

static vka_object_t vmid_root[VMID_VSPACES], vmid_pt[VMID_VSPACES][2];
static cspacepath_t vmid_frame[VMID_VSPACES];

/* VSPACE0101: the kernel tags the translations of a VSpace with a hardware
 * VMID, has at most 255 of them, and takes one from another VSpace when all
 * are in use. One thread runs in more VSpaces than that, twice over; the
 * same address is one of two pages in alternate VSpaces, and in each the
 * thread must read the page of that VSpace. */
static int test_more_vspaces_than_vmids(env_t env)
{
    helper_thread_t helper;
    seL4_CPtr fault_ep = vka_alloc_endpoint_leaky(&env->vka);
    seL4_CPtr reply = vka_alloc_reply_leaky(&env->vka);
    seL4_Word guard = seL4_WordBits - env->cspace_size_bits;
    seL4_Word *page[2];
    cspacepath_t src[2];
    int error;

    for (int k = 0; k < 2; k++) {
        page[k] = vspace_new_pages(&env->vspace, seL4_AllRights, 1, seL4_PageBits);
        test_assert(page[k] != NULL);
        memcpy(page[k], vmid_probe, vmid_probe_end - vmid_probe);
        page[k][8] = 0x5ca7c0de00 + k;
        vka_cspace_make_path(&env->vka, vspace_get_cap(&env->vspace, page[k]), &src[k]);
    }

    for (int i = 0; i < VMID_VSPACES; i++) {
        error = vka_alloc_vspace_root(&env->vka, &vmid_root[i]);
        test_eq(error, 0);
        error = seL4_RISCV_ASIDPool_Assign(env->asid_pool, vmid_root[i].cptr);
        test_eq(error, seL4_NoError);
        for (int l = 0; l < 2; l++) {
            error = vka_alloc_page_table(&env->vka, &vmid_pt[i][l]);
            test_eq(error, 0);
            error = seL4_RISCV_PageTable_Map(vmid_pt[i][l].cptr, vmid_root[i].cptr, VMID_PROBE_VADDR,
                                             seL4_RISCV_Default_VMAttributes);
            test_eq(error, seL4_NoError);
        }
        error = vka_cspace_alloc_path(&env->vka, &vmid_frame[i]);
        test_eq(error, 0);
        error = vka_cnode_copy(&vmid_frame[i], &src[i % 2], seL4_AllRights);
        test_eq(error, seL4_NoError);
        error = seL4_RISCV_Page_Map(vmid_frame[i].capPtr, vmid_root[i].cptr, VMID_PROBE_VADDR, seL4_AllRights,
                                    seL4_RISCV_Default_VMAttributes);
        test_eq(error, seL4_NoError);
    }

    create_helper_thread(env, &helper);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < VMID_VSPACES; i++) {
            seL4_UserContext regs = {0};
            error = api_tcb_set_space(get_helper_tcb(&helper), fault_ep, env->cspace_root,
                                      api_make_guard_skip_word(guard), vmid_root[i].cptr, seL4_NilData);
            test_eq(error, seL4_NoError);
            regs.pc = VMID_PROBE_VADDR;
            error = seL4_TCB_WriteRegisters(get_helper_tcb(&helper), true, 0,
                                            sizeof(regs) / sizeof(seL4_Word), &regs);
            test_eq(error, seL4_NoError);

            seL4_MessageInfo_t tag = api_recv(fault_ep, NULL, reply);
            test_eq(seL4_MessageInfo_get_label(tag), (seL4_Word) seL4_Fault_UserException);
            test_eq(seL4_GetMR(seL4_UserException_FaultIP), (seL4_Word)(VMID_PROBE_VADDR + 8));
            error = seL4_TCB_ReadRegisters(get_helper_tcb(&helper), false, 0,
                                           sizeof(regs) / sizeof(seL4_Word), &regs);
            test_eq(error, seL4_NoError);
            test_eq(regs.a0, (seL4_Word)(0x5ca7c0de00 + i % 2));
        }
    }
    cleanup_helper(env, &helper);

    /* deleting a VSpace frees its VMID */
    for (int i = 0; i < VMID_VSPACES; i++) {
        vka_free_object(&env->vka, &vmid_root[i]);
        for (int l = 0; l < 2; l++) {
            vka_free_object(&env->vka, &vmid_pt[i][l]);
        }
        error = vka_cnode_delete(&vmid_frame[i]);
        test_eq(error, seL4_NoError);
        vka_cspace_free(&env->vka, vmid_frame[i].capPtr);
    }
    return sel4test_get_result();
}
DEFINE_TEST(VSPACE0101, "RISC-V H: more VSpaces than hardware VMIDs", test_more_vspaces_than_vmids, true)

/* VSPACE0102: the root of a VSpace (Sv39x4) has 2048 entries, as the hart
 * walks it, and a thread's addresses go up to seL4_UserTop (2^41 less a
 * page). Probe pages at addresses that agree in the low nine bits of their
 * root index (and at the last page below seL4_UserTop) are distinct
 * mappings in one VSpace; unmapping uses the address a frame or page table
 * cap holds, all 41 bits of it. */
#define TOP_PROBES 3
static const seL4_Word top_probe_vaddr[TOP_PROBES] = {
    VMID_PROBE_VADDR,                       /* root index 0 */
    VMID_PROBE_VADDR + BIT(39),             /* root index 512 */
    seL4_UserTop - BIT(seL4_PageBits),      /* root index 2047 */
};

static int run_probe(env_t env, helper_thread_t *helper, seL4_CPtr fault_ep, seL4_CPtr reply,
                     seL4_Word vaddr, seL4_Word *a0)
{
    seL4_UserContext regs = {0};
    regs.pc = vaddr;
    int error = seL4_TCB_WriteRegisters(get_helper_tcb(helper), true, 0, sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    seL4_MessageInfo_t tag = api_recv(fault_ep, NULL, reply);
    if (seL4_MessageInfo_get_label(tag) != seL4_Fault_UserException) {
        *a0 = 0;
        return seL4_MessageInfo_get_label(tag);
    }
    test_eq(seL4_GetMR(seL4_UserException_FaultIP), vaddr + 8);
    error = seL4_TCB_ReadRegisters(get_helper_tcb(helper), false, 0, sizeof(regs) / sizeof(seL4_Word), &regs);
    test_eq(error, seL4_NoError);
    *a0 = regs.a0;
    return seL4_Fault_UserException;
}

static int test_vspace_top(env_t env)
{
    helper_thread_t helper;
    seL4_CPtr fault_ep = vka_alloc_endpoint_leaky(&env->vka);
    seL4_CPtr reply = vka_alloc_reply_leaky(&env->vka);
    seL4_Word guard = seL4_WordBits - env->cspace_size_bits;
    vka_object_t root, pt[TOP_PROBES][2], extra_pt;
    cspacepath_t frame[TOP_PROBES];
    seL4_Word a0;
    int error;

    error = vka_alloc_vspace_root(&env->vka, &root);
    test_eq(error, 0);
    error = seL4_RISCV_ASIDPool_Assign(env->asid_pool, root.cptr);
    test_eq(error, seL4_NoError);

    for (int k = 0; k < TOP_PROBES; k++) {
        seL4_Word *page = vspace_new_pages(&env->vspace, seL4_AllRights, 1, seL4_PageBits);
        test_assert(page != NULL);
        memcpy(page, vmid_probe, vmid_probe_end - vmid_probe);
        page[8] = 0x70bc0de00 + k;
        cspacepath_t src;
        vka_cspace_make_path(&env->vka, vspace_get_cap(&env->vspace, page), &src);
        error = vka_cspace_alloc_path(&env->vka, &frame[k]);
        test_eq(error, 0);
        error = vka_cnode_copy(&frame[k], &src, seL4_AllRights);
        test_eq(error, seL4_NoError);
        for (int l = 0; l < 2; l++) {
            error = vka_alloc_page_table(&env->vka, &pt[k][l]);
            test_eq(error, 0);
            error = seL4_RISCV_PageTable_Map(pt[k][l].cptr, root.cptr, top_probe_vaddr[k],
                                             seL4_RISCV_Default_VMAttributes);
            test_eq(error, seL4_NoError);
        }
        error = seL4_RISCV_Page_Map(frame[k].capPtr, root.cptr, top_probe_vaddr[k], seL4_AllRights,
                                    seL4_RISCV_Default_VMAttributes);
        test_eq(error, seL4_NoError);
    }

    /* nothing maps at or above seL4_UserTop */
    error = vka_alloc_page_table(&env->vka, &extra_pt);
    test_eq(error, 0);
    error = seL4_RISCV_PageTable_Map(extra_pt.cptr, root.cptr, seL4_UserTop, seL4_RISCV_Default_VMAttributes);
    test_eq(error, seL4_InvalidArgument);
    error = seL4_RISCV_PageTable_Map(extra_pt.cptr, root.cptr, BIT(41), seL4_RISCV_Default_VMAttributes);
    test_eq(error, seL4_InvalidArgument);

    create_helper_thread(env, &helper);
    error = api_tcb_set_space(get_helper_tcb(&helper), fault_ep, env->cspace_root,
                              api_make_guard_skip_word(guard), root.cptr, seL4_NilData);
    test_eq(error, seL4_NoError);
    for (int k = 0; k < TOP_PROBES; k++) {
        test_eq(run_probe(env, &helper, fault_ep, reply, top_probe_vaddr[k], &a0), seL4_Fault_UserException);
        test_eq(a0, (seL4_Word)(0x70bc0de00 + k));
    }

    /* the last page goes with its frame cap's address, the page tables at
     * root index 512 with theirs; the page at root index 0 stays */
    error = seL4_RISCV_Page_Unmap(frame[2].capPtr);
    test_eq(error, seL4_NoError);
    test_eq(run_probe(env, &helper, fault_ep, reply, top_probe_vaddr[2], &a0), seL4_Fault_VMFault);
    error = seL4_RISCV_PageTable_Unmap(pt[1][0].cptr);
    test_eq(error, seL4_NoError);
    test_eq(run_probe(env, &helper, fault_ep, reply, top_probe_vaddr[1], &a0), seL4_Fault_VMFault);
    test_eq(run_probe(env, &helper, fault_ep, reply, top_probe_vaddr[0], &a0), seL4_Fault_UserException);
    test_eq(a0, (seL4_Word)0x70bc0de00);
    cleanup_helper(env, &helper);

    vka_free_object(&env->vka, &root);
    vka_free_object(&env->vka, &extra_pt);
    for (int k = 0; k < TOP_PROBES; k++) {
        for (int l = 0; l < 2; l++) {
            vka_free_object(&env->vka, &pt[k][l]);
        }
        error = vka_cnode_delete(&frame[k]);
        test_eq(error, seL4_NoError);
        vka_cspace_free(&env->vka, frame[k].capPtr);
    }
    return sel4test_get_result();
}
DEFINE_TEST(VSPACE0102, "RISC-V H: the VSpace root has 2048 entries, up to seL4_UserTop", test_vspace_top, true)

#endif /* CONFIG_RISCV_HYPERVISOR_SUPPORT */
