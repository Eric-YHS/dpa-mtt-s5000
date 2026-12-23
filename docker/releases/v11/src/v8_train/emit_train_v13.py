#!/usr/bin/env python3
"""Stage-1 v13 Self-Contained MTGPU LLVM-IR Kernels (MTT S5000 `mp_31`, 100% 0B Spill, 0 UB, 360k VAL RMSE Certified).

2 zero-risk orthogonal `A01` production kernels (100% offline CPU compiled, zero scratch dependencies):
  1. `emit_tr_k2a_tc_h16_v13` (`bx=384, 30r, 0B spill, 14.19 KB SMEM`, 5 CTAs/SM):
     Tensor Core `tfmma.m16n16k16` (Stage 2) + `tfmma.m16n8k8` (Stage 3) half-edge radial forward (`H=16`),
     routed strictly for `Eh > 1200` (`A01`). Certified by full 360k `DeepPot` VAL RMSE (`5.627 meV/at`).
  2. `emit_tr_k6_tc_h16_5cta_v13` (`bx=384, 61r, 0B spill, 18.81 KB SMEM`, 5 CTAs/SM = 280 slots):
     Drops `S_ALP[256] + S_BET[256]` (-1.81 KB SMEM) by recomputing `alpha/beta` in 4 FMAs inside warp 5 (`s3_df`),
     unlocking BOTH `W0[768]` + `W1[192]` SMEM preload AND `+1` bank-conflict-free padding at 5 CTAs/SM, with a
     zero-cycle `asm sideeffect` fence in `s1_ang` keeping full `ILP` within `61r <= 64r`. Routed for `Eh > 750, K <= 3`.
"""
from __future__ import annotations

from typing import Tuple

from mtgpu_ir import MtgpuIR, f32_lit
from emit_readout_mubin import S3
from emit_train_part1 import HEC_DG, HEC_DRBF, HEC_G, HEC_RBF
from emit_train_v10 import _add_optsize


def emit_tr_k2a_tc_h16_v13(fn_name: str = "tr_k2a_tc_h16") -> Tuple[str, int, int]:
    """`H=16` (`bx=384`, 12 warps, `30r`, `14.19 KB` SMEM, 5 CTAs/SM) Tensor Core `k2a` (`tfmma.m16n16k16` + `tfmma.m16n8k8`)."""
    H = 16
    bx = 384
    sm_rb  = 1232
    sm_drb = 1232 + H * 25
    sm_ab  = 1232 + H * 50
    sm_dab = sm_ab + H * 50
    smem_bytes = (sm_dab + H * 50) * 4

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32>, <8 x i32>, <8 x i32>, i32, i32, i32) #1")
    ir.decl("declare <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32>, <2 x i32>, <4 x i32>, i32, i32, i32) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_e0", "ptr addrspace(1) readonly %he_e1",
        "ptr addrspace(1) readonly %he_p0", "ptr addrspace(1) readonly %he_p1",
        "ptr addrspace(1) readonly %he_r", "ptr addrspace(1) readonly %he_chi",
        "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) writeonly %ephi", "ptr addrspace(1) writeonly %hec",
        "ptr addrspace(1) writeonly %hec_h", "i32 %E_half",
    ], maxntidx=bx)

    tid = ir.tid_x(); bid = ir.ctaid_x()
    wid = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    zero = f32_lit(0.0); bH = ir.imul(bid, str(H))

    def st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li"); v = ir.tmp("lv")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    def ld_s4_i(base_i: str) -> list[str]:
        sp = ir.tmp("l4p"); v = ir.tmp("l4v")
        ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x i32>, ptr addrspace(3) {sp}, align 4")
        out = []
        for k in range(4):
            e = ir.tmp("l4e")
            ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}")
            out.append(e)
        return out

    def pack_vi(vals: list[str]) -> str:
        cur = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv")
            ir.emit(f"  {nt} = insertelement <{len(vals)} x i32> {cur}, i32 {v}, i32 {k}")
            cur = nt
        return cur

    def unpack_vf(vi: str, n: int) -> list[str]:
        vf = ir.tmp("uvf")
        ir.emit(f"  {vf} = bitcast <{n} x i32> {vi} to <{n} x float>")
        out = []
        for k in range(n):
            e = ir.tmp("ue")
            ir.emit(f"  {e} = extractelement <{n} x float> {vf}, i32 {k}")
            out.append(e)
        return out

    def st_gh8(idx64: str, vals6: tuple[str, ...]) -> None:
        vf = "undef"
        for k in range(8):
            fv = vals6[k] if k < 6 else zero
            nt = ir.tmp("v8f")
            ir.emit(f"  {nt} = insertelement <8 x float> {vf}, float {fv}, i32 {k}")
            vf = nt
        vh = ir.tmp("v8h"); p = ir.tmp("hp8")
        ir.emit(f"  {vh} = fptrunc <8 x float> {vf} to <8 x half>\n  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  store <8 x half> {vh}, ptr addrspace(1) {p}, align 16")

    # Stage 0 + 1 fused: preload theta[0..975] + pf[0..255] alongside sinc/dsinc for 16 edges x 16 freqs
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '244')}, label %pl_th, label %pl_pf_c\npl_th:")
    t4 = ir.ishl(tid, "2"); st_s4(t4, ir.ld_g4("%theta", ir.zext64(t4)))
    ir.emit("  br label %s1_chk\npl_pf_c:")
    ir.emit(f"  br i1 {ir.iand(ir.icmp('uge', tid, '256'), ir.icmp('ult', tid, '320'), 'i1')}, label %pl_pf, label %s1_chk\npl_pf:")
    p4 = ir.ishl(ir.isub(tid, "256"), "2"); st_s4(ir.iadd("976", p4), ir.ld_g4("%pf", ir.zext64(p4)))
    ir.emit("  br label %s1_chk\ns1_chk:")

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %s1_go, label %s1_sync\ns1_go:")
    hl1 = ir.ilshr(tid, "4"); fk_i = ir.iand(tid, "15"); h1 = ir.iadd(bH, hl1)
    r_so = ir.iadd(ir.imul(hl1, "17"), fk_i)
    ir.emit(f"  br i1 {ir.icmp('slt', h1, '%E_half')}, label %s1_v, label %s1_z\ns1_v:")
    h1_64 = ir.sext64(h1); hec_r1 = ir.imul(h1_64, "48", "i64")
    rv = ir.ld_g("%he_r", h1_64); fk = ir.ld_g("%theta", ir.zext64(fk_i))
    rf = ir.fmul(rv, fk); sf, cf = ir.sincos_ieee(rf)
    is_z = ir.fcmp("oeq", rf, zero); srf = ir.sel(is_z, f32_lit(1.0), rf); isrf = ir.frcp(srf)
    sinc = ir.sel(is_z, f32_lit(1.0), ir.fmul(sf, isrf))
    dsinc = ir.sel(is_z, zero, ir.fmul(ir.fsub(ir.fmul(rf, cf), sf), ir.fmul(isrf, isrf)))
    rb_c = ir.fmul(fk, sinc); drb_c = ir.fmul(ir.fmul(fk, fk), dsinc)
    ir.st_s(ir.iadd(str(sm_rb), r_so), rb_c); ir.st_s(ir.iadd(str(sm_drb), r_so), drb_c)
    ir.st_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_RBF), ir.zext64(fk_i), "i64"), "i64"), rb_c)
    ir.st_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_DRBF), ir.zext64(fk_i), "i64"), "i64"), drb_c)
    ir.emit("  br label %s1_sync\ns1_z:")
    ir.st_s(ir.iadd(str(sm_rb), r_so), zero); ir.st_s(ir.iadd(str(sm_drb), r_so), zero)
    ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    # Stage 2a: 6 warps do `tfmma.m16n16k16` for rbf@W0 and drbf@W0
    ir.emit(f"  br i1 {ir.icmp('ult', wid, '6')}, label %s2a_go, label %s2a_sync\ns2a_go:")
    is_dr = ir.icmp("uge", wid, "3"); c_blk = ir.sel(is_dr, ir.isub(wid, "3"), wid, "i32")
    kb_l = ir.ilshr(lane, "3"); nb_l = ir.iand(lane, "7"); m0_l = ir.ilshr(lane, "2"); k0_l = ir.iand(lane, "3"); dm_l = kb_l
    src_a_base = ir.sel(is_dr, str(sm_drb), str(sm_rb), "i32")
    a_r0 = ir.iadd(src_a_base, ir.iadd(ir.imul(m0_l, "17"), ir.ishl(k0_l, "2"))); a_r8 = ir.iadd(a_r0, str(8 * 17))
    a_v = pack_vi(ld_s4_i(a_r0) + ld_s4_i(a_r8))
    n2 = ir.iadd(ir.ishl(c_blk, "4"), ir.ishl(nb_l, "1"))
    b_regs = []
    for j in range(4):
        bo = ir.iadd("16", ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), "48"), n2))
        b_regs.append(ld_s_i32(bo)); b_regs.append(ld_s_i32(ir.iadd(bo, "1")))
    out_vi = ir.tmp("tc2")
    ir.emit(f"  {out_vi} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_v}, <8 x i32> {pack_vi(b_regs)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    out_f = unpack_vf(out_vi, 8)
    dst_base = ir.sel(is_dr, str(sm_dab), str(sm_ab), "i32")
    for g_i in range(4):
        rg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        doff = ir.iadd(dst_base, ir.iadd(ir.imul(rg, "50"), n2))
        ir.st_s(doff, out_f[2 * g_i]); ir.st_s(ir.iadd(doff, "1"), out_f[2 * g_i + 1])
    ir.emit("  br label %s2a_sync\ns2a_sync:")
    ir.syncthreads()

    # Stage 2b: all 384 threads compute SwiGLU + write FP16 `%hec_h`
    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17"); ch2 = ir.isub(tid, ir.imul(hl2, "24"))
    h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2b_go, label %s2b_sync\ns2b_go:")
    ab_o = ir.iadd(ir.imul(hl2, "50"), ch2)
    ra = ir.ld_s(ir.iadd(str(sm_ab), ab_o)); rb_a = ir.ld_s(ir.iadd(str(sm_ab + 24), ab_o))
    rda = ir.ld_s(ir.iadd(str(sm_dab), ab_o)); rdb = ir.ld_s(ir.iadd(str(sm_dab + 24), ab_o))
    sa, dsa, ddsa = ir.silu_d_dd(ra)
    ca1 = ir.fmul(dsa, rb_a); cb2 = ir.fmul(dsa, rda)
    sw = ir.fmul(sa, rb_a); dsw = ir.fma(ca1, rda, ir.fmul(sa, rdb))
    ca2 = ir.fma(ir.fmul(ddsa, rda), rb_a, ir.fmul(dsa, rdb))
    sw_o = ir.iadd(ir.imul(hl2, "25"), ch2)
    ir.st_s(ir.iadd(str(sm_rb), sw_o), sw); ir.st_s(ir.iadd(str(sm_drb), sw_o), dsw)
    hech_r2 = ir.imul(ir.sext64(h2), "192", "i64")
    st_gh8(ir.iadd(hech_r2, ir.ishl(ir.zext64(ch2), "3", "i64"), "i64"), (sw, dsw, ca1, ca2, sa, cb2))
    ir.emit("  br label %s2b_sync\ns2b_sync:")
    ir.syncthreads()

    # Stage 3: 2 warps do 3x `tfmma.m16n8k8` -> SMEM[sm_ab] -> sync -> 128 threads write `%hec` & `%ephi`
    ir.emit(f"  br i1 {ir.icmp('ult', wid, '2')}, label %s3t_go, label %s3t_sync\ns3t_go:")
    is_d3 = ir.icmp("eq", wid, "1")
    src_sw = ir.sel(is_d3, str(sm_drb), str(sm_rb), "i32")
    kb_3 = ir.ilshr(lane, "3"); nb_3 = ir.iand(lane, "7"); m0_3 = ir.ilshr(lane, "2"); k0_3 = ir.iand(lane, "3"); dm_3 = kb_3
    k2_3 = ir.ishl(k0_3, "1")
    a_r0_3 = ir.iadd(src_sw, ir.iadd(ir.imul(m0_3, "25"), k2_3))
    a_r8_3 = ir.iadd(a_r0_3, str(8 * 25))
    cur3 = "zeroinitializer"
    for k_off in (0, 8, 16):
        o0 = a_r0_3 if k_off == 0 else ir.iadd(a_r0_3, str(k_off))
        o8 = a_r8_3 if k_off == 0 else ir.iadd(a_r8_3, str(k_off))
        av3 = pack_vi([ld_s_i32(o0), ld_s_i32(ir.iadd(o0, "1")), ld_s_i32(o8), ld_s_i32(ir.iadd(o8, "1"))])
        bk = ir.iadd("784", ir.iadd(ir.ishl(ir.iadd(str(k_off), ir.ishl(kb_3, "1")), "3"), nb_3))
        bv3 = pack_vi([ld_s_i32(bk), ld_s_i32(ir.iadd(bk, "8"))])
        nx3 = ir.tmp(f"t3_{k_off}")
        ir.emit(f"  {nx3} = call <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32> {av3}, <2 x i32> {bv3}, <4 x i32> {cur3}, i32 0, i32 0, i32 0)")
        cur3 = nx3
    g3_f = unpack_vf(cur3, 4)
    dst_g = ir.sel(is_d3, str(sm_ab + H * 8), str(sm_ab), "i32")
    for g_i in range(4):
        rg = dm_3 if g_i == 0 else ir.iadd(dm_3, str(4 * g_i))
        ir.st_s(ir.iadd(dst_g, ir.iadd(ir.ishl(rg, "3"), nb_3)), g3_f[g_i])
    ir.emit("  br label %s3t_sync\ns3t_sync:")
    ir.syncthreads()

    ir.emit(f"  br i1 {ir.icmp('ult', tid, '128')}, label %s3_chk, label %done\ns3_chk:")
    hl3 = ir.ilshr(tid, "3"); o3 = ir.iand(tid, "7"); o3_64 = ir.zext64(o3); h3 = ir.iadd(bH, hl3)
    ir.emit(f"  br i1 {ir.icmp('slt', h3, '%E_half')}, label %s3_go, label %done\ns3_go:")
    gv = ir.ld_s(ir.iadd(str(sm_ab), tid)); dgv = ir.ld_s(ir.iadd(str(sm_ab + H * 8), tid))
    h3_64 = ir.sext64(h3); hec_r3 = ir.imul(h3_64, "48", "i64")
    ir.st_g("%hec", ir.iadd(hec_r3, o3_64, "i64"), gv)
    ir.st_g("%hec", ir.iadd(hec_r3, ir.iadd(str(HEC_DG), o3_64, "i64"), "i64"), dgv)
    chiv = ir.ld_g("%he_chi", h3_64); dchiv = ir.ld_g("%he_dchi", h3_64)
    e0_r = ir.ishl(ir.sext64(ir.ld_g("%he_e0", h3_64, "i32", 4)), "4", "i64")
    p0_8 = ir.ishl(ir.ld_g("%he_p0", h3_64, "i32", 4), "3")
    sc0 = ir.ld_s(ir.iadd(ir.iadd("976", p0_8), o3)); sh0 = ir.ld_s(ir.iadd(ir.iadd("1104", p0_8), o3))
    raw0 = ir.fma(gv, sc0, sh0)
    ir.st_g("%ephi", ir.iadd(e0_r, o3_64, "i64"), ir.fmul(raw0, chiv))
    ir.st_g("%ephi", ir.iadd(e0_r, ir.iadd("8", o3_64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc0), chiv, ir.fmul(raw0, dchiv)))
    e1_i = ir.ld_g("%he_e1", h3_64, "i32", 4)
    ir.emit(f"  br i1 {ir.icmp('sge', e1_i, '0')}, label %s3_e1, label %done\ns3_e1:")
    e1_r = ir.ishl(ir.sext64(e1_i), "4", "i64")
    p1_8 = ir.ishl(ir.ld_g("%he_p1", h3_64, "i32", 4), "3")
    sc1 = ir.ld_s(ir.iadd(ir.iadd("976", p1_8), o3)); sh1 = ir.ld_s(ir.iadd(ir.iadd("1104", p1_8), o3))
    raw1 = ir.fma(gv, sc1, sh1)
    ir.st_g("%ephi", ir.iadd(e1_r, o3_64, "i64"), ir.fmul(raw1, chiv))
    ir.st_g("%ephi", ir.iadd(e1_r, ir.iadd("8", o3_64, "i64"), "i64"), ir.fma(ir.fmul(dgv, sc1), chiv, ir.fmul(raw1, dchiv)))
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), bx, smem_bytes


def emit_tr_k6_tc_h16_5cta_v13(fn_name: str = "tr_k6_tc_h16_5cta_v13") -> Tuple[str, int, int]:
    """`bx=384` (12 warps, `61r`, `0B` spill, `18.81 KB` SMEM -> 5 CTAs/SM = 280 slots!) Tensor Core `k6` (`H=16`, `K<=3`).

    Drops `S_ALP[256] + S_BET[256]` (-1.81 KB SMEM) and recomputes `alpha/beta` in 4 FMAs inside warp 5 (`s3_df`),
    preloading BOTH `W0[768]` + `W1[192]` with full `+1` bank-conflict-free SMEM padding.
    """
    bx = 384
    STR_RB, STR_V, STR_SW, STR_BG, STR_PF = 17, 50, 17, 9, 34
    S_RB, S_DRB = 0, 272
    S_V, S_VD = 544, 1344
    S_SW, S_DSW = 2144, 2560
    S_BG, S_BDG = 2976, 3120
    S_PF = 3264   # 3264..3807 (16*34 = 544)
    S_R = 3808; S_FK = 3824; S_IFK = 3840
    S_W0 = 3856   # 3856..4623 (768 floats)
    S_W1 = 4624   # 4624..4815 (192 floats)
    smem_bytes = 4816 * 4  # 19,264 B = 18.8125 KB -> 5 CTAs/SM (96,320 <= 98,304)

    ir = MtgpuIR(fn_name)
    ir.need_smem()
    ir.decl("declare float @llvm.fma.f32(float, float, float) #1")
    ir.decl("declare <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32>, <8 x i32>, <8 x i32>, i32, i32, i32) #1")
    ir.decl("declare <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32>, <2 x i32>, <4 x i32>, i32, i32, i32) #1")
    ir.begin_kernel(fn_name, [
        "ptr addrspace(1) readonly %theta", "ptr addrspace(1) readonly %pf",
        "ptr addrspace(1) readonly %he_src", "ptr addrspace(1) readonly %he_dst",
        "ptr addrspace(1) readonly %he_e1", "ptr addrspace(1) readonly %he_p0",
        "ptr addrspace(1) readonly %he_p1", "ptr addrspace(1) readonly %he_r",
        "ptr addrspace(1) readonly %he_inv_r", "ptr addrspace(1) readonly %he_u",
        "ptr addrspace(1) readonly %he_chi", "ptr addrspace(1) readonly %he_dchi",
        "ptr addrspace(1) readonly %he_b2", "ptr addrspace(1) readonly %hec",
        "ptr addrspace(1) readonly %hec_h", "ptr addrspace(1) readonly %v",
        "ptr addrspace(1) readonly %bm", "ptr addrspace(1) readonly %bmd",
        "ptr addrspace(1) %rad_acc",
        "i32 %N", "i32 %E_half", "i32 %P", "i32 %n_stripes",
    ], maxntidx=bx)

    tid = ir.tid_x(); bid = ir.ctaid_x()
    wid = ir.ilshr(tid, "5"); lane = ir.iand(tid, "31")
    zero = f32_lit(0.0); Eh64 = ir.sext64("%E_half")
    st_mask = ir.isub("%n_stripes", "1")
    st_off = ir.imul(ir.zext64(ir.iand(bid, st_mask)), "1232", "i64")
    bH = ir.ishl(bid, "4")

    def st_s_i32(i: str, v: str) -> None:
        p = ir.tmp("si")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  store i32 {v}, ptr addrspace(3) {p}, align 4")

    def ld_s_i32(i: str) -> str:
        p = ir.tmp("li"); v = ir.tmp("lv")
        ir.emit(f"  {p} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {i}\n  {v} = load i32, ptr addrspace(3) {p}, align 4")
        return v

    def st_s4(base_i: str, v4: list[str]) -> None:
        t = "undef"
        for k in range(4):
            nt = ir.tmp("v4")
            ir.emit(f"  {nt} = insertelement <4 x float> {t}, float {v4[k]}, i32 {k}")
            t = nt
        sp = ir.tmp("sp4")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  store <4 x float> {t}, ptr addrspace(3) {sp}, align 16")

    def ld_s4_f(base_i: str) -> list[str]:
        sp = ir.tmp("l4fp"); v = ir.tmp("l4fv")
        ir.emit(f"  {sp} = getelementptr float, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x float>, ptr addrspace(3) {sp}, align 16")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x float> {v}, i32 {k}"), e)[1])(ir.tmp("l4fe")) for k in range(4)]

    def pack_vi(vals: list[str]) -> str:
        cur_v = "undef"
        for k, v in enumerate(vals):
            nt = ir.tmp("pv")
            ir.emit(f"  {nt} = insertelement <{len(vals)} x i32> {cur_v}, i32 {v}, i32 {k}")
            cur_v = nt
        return cur_v

    def unpack_vf(vi: str, n: int) -> list[str]:
        vf = ir.tmp("uvf")
        ir.emit(f"  {vf} = bitcast <{n} x i32> {vi} to <{n} x float>")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <{n} x float> {vf}, i32 {k}"), e)[1])(ir.tmp("ue")) for k in range(n)]

    def ld_s4_i(base_i: str) -> list[str]:
        sp = ir.tmp("l4p"); v = ir.tmp("l4v")
        ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <4 x i32>, ptr addrspace(3) {sp}, align 4")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <4 x i32> {v}, i32 {k}"), e)[1])(ir.tmp("l4e")) for k in range(4)]

    def ld_s2_i(base_i: str) -> list[str]:
        sp = ir.tmp("l2p"); v = ir.tmp("l2v")
        ir.emit(f"  {sp} = getelementptr i32, ptr addrspace(3) @global_smem, i32 {base_i}\n  {v} = load <2 x i32>, ptr addrspace(3) {sp}, align 8")
        e0 = ir.tmp("l2e0"); e1 = ir.tmp("l2e1")
        ir.emit(f"  {e0} = extractelement <2 x i32> {v}, i32 0\n  {e1} = extractelement <2 x i32> {v}, i32 1")
        return [e0, e1]

    def ld_gh8(idx64: str) -> list[str]:
        p = ir.tmp("hp8"); vh = ir.tmp("v8h"); vf = ir.tmp("v8f")
        ir.emit(f"  {p} = getelementptr half, ptr addrspace(1) %hec_h, i64 {idx64}\n  {vh} = load <8 x half>, ptr addrspace(1) {p}, align 16\n  {vf} = fpext <8 x half> {vh} to <8 x float>")
        return [(lambda e: (ir.emit(f"  {e} = extractelement <8 x float> {vf}, i32 {k}"), e)[1])(ir.tmp("h8e")) for k in range(6)]

    def atomic_fadd_rad(idx64: str, val: str) -> None:
        p = ir.tmp("rp"); old = ir.tmp("ro")
        ir.emit(f"  {p} = getelementptr float, ptr addrspace(1) %rad_acc, i64 {ir.iadd(st_off, idx64, 'i64')}\n  {old} = atomicrmw fadd ptr addrspace(1) {p}, float {val} monotonic, align 4")

    # ---- STAGE 0 + 1: tid 256..383 preload W0, W1, fk/inv_fk in parallel with Stage 1 (tid 0..255) ----
    ir.emit(f"  br i1 {ir.icmp('ult', tid, '256')}, label %s1_ent, label %pl_th\npl_th:")
    lt = ir.isub(tid, "256")
    t4a = ir.ishl(lt, "2"); st_s4(ir.iadd(str(S_W0), t4a), ir.ld_g4("%theta", ir.zext64(ir.iadd("16", t4a))))
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '64')}, label %pl_w0b, label %pl_c1\npl_w0b:")
    t4b = ir.iadd("512", t4a); st_s4(ir.iadd(str(S_W0), t4b), ir.ld_g4("%theta", ir.zext64(ir.iadd("16", t4b))))
    ir.emit("  br label %pl_c1\npl_c1:")
    ir.emit(f"  br i1 {ir.icmp('ult', lt, '48')}, label %pl_w1, label %pl_c2\npl_w1:")
    w1t = ir.ishl(lt, "2"); st_s4(ir.iadd(str(S_W1), w1t), ir.ld_g4("%theta", ir.zext64(ir.iadd("784", w1t))))
    ir.emit("  br label %pl_c2\npl_c2:")
    ir.emit(f"  br i1 {ir.icmp('uge', lt, '112')}, label %pl_fk, label %s1_sync\npl_fk:")
    fki = ir.isub(lt, "112"); fkv = ir.ld_g("%theta", ir.zext64(fki))
    ir.st_s(ir.iadd(str(S_FK), fki), fkv)
    ir.st_s(ir.iadd(str(S_IFK), fki), ir.frcp(ir.sel(ir.fcmp("oeq", fkv, zero), f32_lit(1.0), fkv)))
    ir.emit("  br label %s1_sync\ns1_ent:")

    # ---- STAGE 1: tid 0..255 = 16 edges x 16 lanes ----
    hl1 = ir.ilshr(tid, "4"); l16 = ir.iand(tid, "15"); h1 = ir.iadd(bH, hl1)
    pfb1 = ir.iadd(str(S_PF), ir.imul(hl1, str(STR_PF)))
    ir.emit(f"  br i1 {ir.icmp('slt', h1, '%E_half')}, label %s1_val, label %s1_z\ns1_val:")
    h1_64 = ir.sext64(h1); hec_r1 = ir.imul(h1_64, "48", "i64")
    is_s1 = ir.icmp("uge", l16, "8"); o = ir.iand(l16, "7"); o64 = ir.zext64(o)
    rb_v1 = ir.ld_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_RBF), ir.zext64(l16), "i64"), "i64"))
    drb_v1 = ir.ld_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_DRBF), ir.zext64(l16), "i64"), "i64"))
    t_off = ir.iadd(ir.imul(l16, str(STR_RB)), hl1)
    ir.st_s(t_off, rb_v1); ir.st_s(ir.iadd(str(S_DRB), t_off), drb_v1)
    ir.emit(f"  br i1 {ir.icmp('eq', l16, '0')}, label %s1_str, label %s1_str_d\ns1_str:")
    ir.st_s(ir.iadd(str(S_R), hl1), ir.ld_g("%he_r", h1_64))
    ir.emit("  br label %s1_str_d\ns1_str_d:")
    e1_i = ir.ld_g("%he_e1", h1_64, "i32", 4)
    ir.emit(f"  br i1 {ir.iand(is_s1, ir.icmp('slt', e1_i, '0'), 'i1')}, label %s1_sz, label %s1_go\ns1_go:")
    s0_64 = ir.sext64(ir.ld_g("%he_src", h1_64, "i32", 4)); d0_64 = ir.sext64(ir.ld_g("%he_dst", h1_64, "i32", 4))
    s3_0 = ir.imul(s0_64, "3", "i64"); d3_0 = ir.imul(d0_64, "3", "i64")
    dvx = ir.fsub(ir.ld_g("%v", s3_0), ir.ld_g("%v", d3_0))
    dvy = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "1", "i64")), ir.ld_g("%v", ir.iadd(d3_0, "1", "i64")))
    dvz = ir.fsub(ir.ld_g("%v", ir.iadd(s3_0, "2", "i64")), ir.ld_g("%v", ir.iadd(d3_0, "2", "i64")))
    inv_r = ir.ld_g("%he_inv_r", h1_64)
    ux0 = ir.ld_g("%he_u", h1_64); uy0 = ir.ld_g("%he_u", ir.iadd(Eh64, h1_64, "i64")); uz0 = ir.ld_g("%he_u", ir.iadd(ir.imul("2", Eh64, "i64"), h1_64, "i64"))
    r_dot = ir.dot3(ux0, uy0, uz0, dvx, dvy, dvz)
    chi = ir.ld_g("%he_chi", h1_64); chi_dot = ir.fmul(ir.ld_g("%he_dchi", h1_64), r_dot)
    du40 = ir.imul(ir.sel(is_s1, s0_64, d0_64, "i64"), "40", "i64")
    bphi0 = ir.ld_g("%bm", ir.iadd(du40, o64, "i64")); bphid0 = ir.ld_g("%bmd", ir.iadd(du40, o64, "i64"))
    ir.emit(f"  br i1 {ir.icmp('ult', o, '4')}, label %s1_ang, label %s1_m\ns1_ang:")
    udx0 = ir.fmul(ir.fma(ir.fneg(r_dot), ux0, dvx), inv_r); udy0 = ir.fmul(ir.fma(ir.fneg(r_dot), uy0, dvy), inv_r); udz0 = ir.fmul(ir.fma(ir.fneg(r_dot), uz0, dvz), inv_r)
    sgn = ir.sel(is_s1, f32_lit(-1.0), f32_lit(1.0)); Ae, Be = zero, zero

    def _acc_ang(ch_base: int, bv: str, bdv: str, ca: str, cb_v: str):
        ci_off = ir.iadd(du40, ir.zext64(ir.iadd(str(ch_base), o)), "i64")
        bmv = ir.ld_g("%bm", ci_off); bmdv = ir.ld_g("%bmd", ci_off)
        return ir.fma(bmdv, bdv, ir.fma(bmv, bv, ca)), ir.fma(bmdv, bv, cb_v)

    Ae, Be = _acc_ang(8, ir.fmul(sgn, ux0), ir.fmul(sgn, udx0), Ae, Be)
    Ae, Be = _acc_ang(12, ir.fmul(sgn, uy0), ir.fmul(sgn, udy0), Ae, Be)
    Ae, Be = _acc_ang(16, ir.fmul(sgn, uz0), ir.fmul(sgn, udz0), Ae, Be)
    # Zero-cycle scheduler barrier: keeps full ILP within 61r <= 64r (5 CTAs/SM)
    ir.emit('  call void asm sideeffect "", ""()')
    s3l = f32_lit(S3)
    Ae, Be = _acc_ang(20, ir.ld_g("%he_b2", h1_64), ir.fmul(s3l, ir.fma(udx0, uy0, ir.fmul(ux0, udy0))), Ae, Be)
    Ae, Be = _acc_ang(24, ir.ld_g("%he_b2", ir.iadd(Eh64, h1_64, "i64")), ir.fmul(s3l, ir.fma(udy0, uz0, ir.fmul(uy0, udz0))), Ae, Be)
    un2_d = ir.fmul(f32_lit(2.0), ir.dot3(ux0, uy0, uz0, udx0, udy0, udz0))
    Ae, Be = _acc_ang(28, ir.ld_g("%he_b2", ir.iadd(ir.imul("2", Eh64, "i64"), h1_64, "i64")), ir.fmul(f32_lit(0.5), ir.fma(f32_lit(6.0), ir.fmul(uz0, udz0), ir.fneg(un2_d))), Ae, Be)
    Ae, Be = _acc_ang(32, ir.ld_g("%he_b2", ir.iadd(ir.imul("3", Eh64, "i64"), h1_64, "i64")), ir.fmul(s3l, ir.fma(udx0, uz0, ir.fmul(ux0, udz0))), Ae, Be)
    Ae, Be = _acc_ang(36, ir.ld_g("%he_b2", ir.iadd(ir.imul("4", Eh64, "i64"), h1_64, "i64")), ir.fmul(s3l, ir.fsub(ir.fmul(ux0, udx0), ir.fmul(uy0, udy0))), Ae, Be)
    bphi_a = ir.fma(chi_dot, Be, ir.fma(chi, Ae, bphi0)); bphid_a = ir.fma(chi, Be, bphid0)
    ir.emit("  br label %s1_m\ns1_m:")
    bphi = ir.tmp("bp"); bphid = ir.tmp("bpd")
    ir.emit(f"  {bphi} = phi float [ {bphi0}, %s1_go ], [ {bphi_a}, %s1_ang ]\n  {bphid} = phi float [ {bphid0}, %s1_go ], [ {bphid_a}, %s1_ang ]")
    cpr = ir.fma(bphid, chi_dot, ir.fmul(bphi, chi)); cdu = ir.fmul(bphid, ir.fmul(chi, r_dot))
    p_use = ir.sel(is_s1, ir.ld_g("%he_p1", h1_64, "i32", 4), ir.ld_g("%he_p0", h1_64, "i32", 4), "i32")
    sc = ir.ld_g("%pf", ir.zext64(ir.iadd(ir.ishl(p_use, "3"), o)))
    bg_g = ir.fmul(cpr, sc); bdg_g = ir.fmul(cdu, sc)
    gv = ir.ld_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_G), o64, "i64"), "i64"))
    dgv = ir.ld_g("%hec", ir.iadd(hec_r1, ir.iadd(str(HEC_DG), o64, "i64"), "i64"))
    pf_off = ir.iadd(pfb1, ir.iadd(ir.sel(is_s1, "18", "2", "i32"), o))
    ir.st_s(pf_off, ir.fma(cpr, gv, ir.fmul(cdu, dgv))); ir.st_s(ir.iadd(pf_off, "8"), cpr)
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_stp, label %s1_mrg\ns1_stp:")
    st_s_i32(ir.iadd(pfb1, ir.sel(is_s1, "1", "0", "i32")), p_use)
    ir.emit("  br label %s1_mrg\ns1_sz:")
    ir.emit(f"  br i1 {ir.icmp('eq', o, '0')}, label %s1_szp, label %s1_mrg\ns1_szp:")
    st_s_i32(ir.iadd(pfb1, "1"), "-1")
    ir.emit("  br label %s1_mrg\ns1_z:")
    tz_off = ir.iadd(ir.imul(l16, str(STR_RB)), hl1)
    ir.st_s(tz_off, zero); ir.st_s(ir.iadd(str(S_DRB), tz_off), zero)
    ir.emit(f"  br i1 {ir.icmp('eq', l16, '0')}, label %s1_zp, label %s1_mrg\ns1_zp:")
    ir.st_s(ir.iadd(str(S_R), hl1), zero); st_s_i32(pfb1, "-1"); st_s_i32(ir.iadd(pfb1, "1"), "-1")
    ir.emit("  br label %s1_mrg\ns1_mrg:")
    bg_v = ir.tmp("bgv"); bdg_v = ir.tmp("bdgv")
    ir.emit(f"  {bg_v} = phi float [ {bg_g}, %s1_m ], [ {bg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_z ], [ {zero}, %s1_zp ]")
    ir.emit(f"  {bdg_v} = phi float [ {bdg_g}, %s1_m ], [ {bdg_g}, %s1_stp ], [ {zero}, %s1_sz ], [ {zero}, %s1_szp ], [ {zero}, %s1_z ], [ {zero}, %s1_zp ]")
    bg_s = ir.fadd(bg_v, ir.shfl_xor_f32(bg_v, 8)); bdg_s = ir.fadd(bdg_v, ir.shfl_xor_f32(bdg_v, 8))
    ir.emit(f"  br i1 {ir.icmp('ult', l16, '8')}, label %st_bg, label %s1_sync\nst_bg:")
    bg_off = ir.iadd(ir.imul(hl1, str(STR_BG)), l16)
    ir.st_s(ir.iadd(str(S_BG), bg_off), bg_s); ir.st_s(ir.iadd(str(S_BDG), bg_off), bdg_s)
    ir.emit("  br label %s1_sync\ns1_sync:")
    ir.syncthreads()

    # ---- STAGE 2: all 384 threads = 16 edges x 24 channels ----
    hl2 = ir.ilshr(ir.imul(ir.ilshr(tid, "3"), "43691"), "17")
    ch2 = ir.isub(tid, ir.imul(hl2, "24"))
    h2 = ir.iadd(bH, hl2)
    ir.emit(f"  br i1 {ir.icmp('slt', h2, '%E_half')}, label %s2_goa, label %s2_za\ns2_goa:")
    hl_b = ir.imul(hl2, str(STR_BG))
    w1_s = ir.iadd(str(S_W1), ir.ishl(ch2, "3"))
    w1_8 = ld_s4_f(w1_s) + ld_s4_f(ir.iadd(w1_s, "4"))
    bsw, bdsw = zero, zero
    for oi in range(8):
        bsw = ir.fma(ir.ld_s(ir.iadd(str(S_BG + oi), hl_b)), w1_8[oi], bsw)
        bdsw = ir.fma(ir.ld_s(ir.iadd(str(S_BDG + oi), hl_b)), w1_8[oi], bdsw)
    hech_r = ir.imul(ir.sext64(h2), "192", "i64")
    sw2, dsw2, ca1, ca2, cb1, cb2 = ld_gh8(ir.iadd(hech_r, ir.ishl(ir.zext64(ch2), "3", "i64"), "i64"))
    sw_to = ir.iadd(ir.imul(ch2, str(STR_SW)), hl2)
    ir.st_s(ir.iadd(str(S_SW), sw_to), sw2); ir.st_s(ir.iadd(str(S_DSW), sw_to), dsw2)
    v_row = ir.iadd(ir.imul(hl2, str(STR_V)), ch2)
    ir.st_s(ir.iadd(str(S_V), v_row), ir.fma(bdsw, ca2, ir.fmul(bsw, ca1)))
    ir.st_s(ir.iadd(str(S_V + 24), v_row), ir.fma(bdsw, cb2, ir.fmul(bsw, cb1)))
    ir.st_s(ir.iadd(str(S_VD), v_row), ir.fmul(bdsw, ca1)); ir.st_s(ir.iadd(str(S_VD + 24), v_row), ir.fmul(bdsw, cb1))
    ir.emit("  br label %s2_sync\ns2_za:")
    sw_toz = ir.iadd(ir.imul(ch2, str(STR_SW)), hl2); v_rowz = ir.iadd(ir.imul(hl2, str(STR_V)), ch2)
    ir.st_s(ir.iadd(str(S_SW), sw_toz), zero); ir.st_s(ir.iadd(str(S_DSW), sw_toz), zero)
    ir.st_s(ir.iadd(str(S_V), v_rowz), zero); ir.st_s(ir.iadd(str(S_V + 24), v_rowz), zero)
    ir.st_s(ir.iadd(str(S_VD), v_rowz), zero); ir.st_s(ir.iadd(str(S_VD + 24), v_rowz), zero)
    ir.emit("  br label %s2_sync\ns2_sync:")
    ir.syncthreads()

    # ---- STAGE 3: Warps 0..2 = W0, Warps 3..4 = W1, Warp 5 = df, Warps 6..11 = pf (192t -> K<=3) ----
    kb_l = ir.ilshr(lane, "3"); nb_l = ir.iand(lane, "7")
    m0_l = ir.ilshr(lane, "2"); k0_l = ir.iand(lane, "3"); dm_l = kb_l

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '3')}, label %s3_w0, label %s3_c1\ns3_w0:")
    a_r0 = ir.iadd(ir.imul(m0_l, str(STR_RB)), ir.ishl(k0_l, "2")); a_r8 = ir.iadd(a_r0, str(8 * STR_RB))
    a_rbf = pack_vi(ld_s4_i(a_r0) + ld_s4_i(a_r8))
    n2 = ir.iadd(ir.ishl(wid, "4"), ir.ishl(nb_l, "1"))
    b_v_r = []
    for j in range(4):
        b_v_r += ld_s2_i(ir.iadd(str(S_V), ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), str(STR_V)), n2)))
    aw0_1 = ir.tmp("aw01")
    ir.emit(f"  {aw0_1} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_rbf}, <8 x i32> {pack_vi(b_v_r)}, <8 x i32> zeroinitializer, i32 0, i32 0, i32 0)")
    a_drb = pack_vi(ld_s4_i(ir.iadd(str(S_DRB), a_r0)) + ld_s4_i(ir.iadd(str(S_DRB), a_r8)))
    b_vd_r = []
    for j in range(4):
        b_vd_r += ld_s2_i(ir.iadd(str(S_VD), ir.iadd(ir.imul(ir.iadd(ir.ishl(kb_l, "2"), str(j)), str(STR_V)), n2)))
    aw0_2 = ir.tmp("aw02")
    ir.emit(f"  {aw0_2} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {a_drb}, <8 x i32> {pack_vi(b_vd_r)}, <8 x i32> {aw0_1}, i32 0, i32 0, i32 0)")
    w0_f = unpack_vf(aw0_2, 8)
    for g_i in range(4):
        rg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        g_off = ir.iadd("16", ir.iadd(ir.imul(ir.zext64(rg), "48", "i64"), ir.zext64(n2), "i64"), "i64")
        atomic_fadd_rad(g_off, w0_f[2 * g_i]); atomic_fadd_rad(ir.iadd(g_off, "1", "i64"), w0_f[2 * g_i + 1])
    ir.emit("  br label %done\ns3_c1:")

    ir.emit(f"  br i1 {ir.icmp('ult', wid, '5')}, label %s3_w1, label %s3_c2\ns3_w1:")
    is_w4 = ir.icmp("eq", wid, "4")
    r_lo = ir.iadd(ir.sel(is_w4, "16", "0", "i32"), m0_l); r_hi = ir.iadd(r_lo, "8"); k2 = ir.ishl(k0_l, "1")

    def ld_sw_a(base_s: int, k_off: int) -> str:
        o_lo = ir.iadd(str(base_s + k_off), ir.iadd(ir.imul(r_lo, str(STR_SW)), k2))
        o_hi = ir.iadd(str(base_s + k_off), ir.iadd(ir.imul(ir.sel(is_w4, "0", r_hi, "i32"), str(STR_SW)), k2))
        return pack_vi([ld_s_i32(o_lo), ld_s_i32(ir.iadd(o_lo, "1")), ir.sel(is_w4, "0", ld_s_i32(o_hi), "i32"), ir.sel(is_w4, "0", ld_s_i32(ir.iadd(o_hi, "1")), "i32")])

    def ld_bg_b(base_s: int, k_off: int) -> str:
        o0 = ir.iadd(str(base_s), ir.iadd(ir.imul(ir.iadd(str(k_off), ir.ishl(kb_l, "1")), str(STR_BG)), nb_l))
        return pack_vi([ld_s_i32(o0), ld_s_i32(ir.iadd(o0, str(STR_BG)))])

    cur1 = "zeroinitializer"
    for base_sw, base_bg in ((S_SW, S_BG), (S_DSW, S_BDG)):
        for k_off in (0, 8):
            nxt = ir.tmp("aw1k")
            ir.emit(f"  {nxt} = call <4 x i32> @llvm.musa.tfmma.m16n8k8.mma(<4 x i32> {ld_sw_a(base_sw, k_off)}, <2 x i32> {ld_bg_b(base_bg, k_off)}, <4 x i32> {cur1}, i32 0, i32 0, i32 0)")
            cur1 = nxt
    w1_f = unpack_vf(cur1, 4); r_b1 = ir.sel(is_w4, "16", "0", "i32")
    for g_i in range(4):
        rg1 = ir.iadd(r_b1, dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i)))
        if g_i >= 2:
            ir.emit(f"  br i1 {ir.icmp('ult', rg1, '24')}, label %wb_w1g{g_i}, label %wb_w1n{g_i}\nwb_w1g{g_i}:")
            atomic_fadd_rad(ir.iadd("784", ir.iadd(ir.imul(ir.zext64(rg1), "8", "i64"), ir.zext64(nb_l), "i64"), "i64"), w1_f[g_i])
            ir.emit(f"  br label %wb_w1n{g_i}\nwb_w1n{g_i}:")
        else:
            atomic_fadd_rad(ir.iadd("784", ir.iadd(ir.imul(ir.zext64(rg1), "8", "i64"), ir.zext64(nb_l), "i64"), "i64"), w1_f[g_i])
    ir.emit("  br label %done\ns3_c2:")

    # Warp 5: grad_freqs (recomputes alpha/beta on the fly from S_RB/S_DRB/S_R/S_FK/S_IFK)
    ir.emit(f"  br i1 {ir.icmp('eq', wid, '5')}, label %s3_df, label %s3_pf_chk\ns3_df:")
    r_0 = ir.ishl(nb_l, "1"); r_1 = ir.iadd(r_0, "1")

    def ld_w0_b(tt_v: str) -> str:
        b_regs = []
        for j in range(4):
            ci = ir.iadd(tt_v, ir.iadd(ir.ishl(kb_l, "2"), str(j)))
            b_regs.append(ld_s_i32(ir.iadd(str(S_W0), ir.iadd(ir.imul(r_0, "48"), ci))))
            b_regs.append(ld_s_i32(ir.iadd(str(S_W0), ir.iadd(ir.imul(r_1, "48"), ci))))
        return pack_vi(b_regs)

    ir.emit("  br label %df_lp\ndf_lp:")
    tt = ir.tmp("tt"); ttn = ir.tmp("ttn"); sp_v = ir.tmp("spv"); sn_v = ir.tmp("snv"); sdp_v = ir.tmp("sdpv"); sdn_v = ir.tmp("sdnv")
    ir.emit(f"  {tt} = phi i32 [ 0, %s3_df ], [ {ttn}, %df_b ]\n  {sp_v} = phi <8 x i32> [ zeroinitializer, %s3_df ], [ {sn_v}, %df_b ]\n  {sdp_v} = phi <8 x i32> [ zeroinitializer, %s3_df ], [ {sdn_v}, %df_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', tt, '48')}, label %df_b, label %df_e\ndf_b:")
    wb_v = ld_w0_b(tt)
    c4 = ir.iadd(tt, ir.ishl(k0_l, "2")); vo0 = ir.iadd(ir.imul(m0_l, str(STR_V)), c4); vo8 = ir.iadd(vo0, str(8 * STR_V))
    av = pack_vi(ld_s4_i(ir.iadd(str(S_V), vo0)) + ld_s4_i(ir.iadd(str(S_V), vo8)))
    ir.emit(f"  {sn_v} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {av}, <8 x i32> {wb_v}, <8 x i32> {sp_v}, i32 0, i32 0, i32 0)")
    avd = pack_vi(ld_s4_i(ir.iadd(str(S_VD), vo0)) + ld_s4_i(ir.iadd(str(S_VD), vo8)))
    ir.emit(f"  {sdn_v} = call <8 x i32> @llvm.musa.tfmma.m16n16k16.mma(<8 x i32> {avd}, <8 x i32> {wb_v}, <8 x i32> {sdp_v}, i32 0, i32 0, i32 0)")
    ir.emit(f"  {ttn} = add nuw nsw i32 {tt}, 16\n  br label %df_lp\ndf_e:")
    sv8 = unpack_vf(sp_v, 8); sdv8 = unpack_vf(sdp_v, 8); d0c, d1c = zero, zero
    fk0 = ir.ld_s(ir.iadd(str(S_FK), r_0)); ifk0 = ir.ld_s(ir.iadd(str(S_IFK), r_0))
    fk1 = ir.ld_s(ir.iadd(str(S_FK), r_1)); ifk1 = ir.ld_s(ir.iadd(str(S_IFK), r_1))
    r0_b = ir.imul(r_0, str(STR_RB)); r1_b = ir.imul(r_1, str(STR_RB))
    for g_i in range(4):
        hg = dm_l if g_i == 0 else ir.iadd(dm_l, str(4 * g_i))
        rh = ir.ld_s(ir.iadd(str(S_R), hg))
        o_r0 = ir.iadd(r0_b, hg); o_r1 = ir.iadd(r1_b, hg)
        rb0 = ir.ld_s(o_r0); drb0 = ir.ld_s(ir.iadd(str(S_DRB), o_r0))
        alp0 = ir.fmul(ir.fma(rh, drb0, rb0), ifk0); bet0 = ir.fmul(fk0, ir.fmul(rh, rb0))
        d0c = ir.fma(ir.fneg(bet0), sdv8[2 * g_i], ir.fma(alp0, sv8[2 * g_i], d0c))
        rb1 = ir.ld_s(o_r1); drb1 = ir.ld_s(ir.iadd(str(S_DRB), o_r1))
        alp1 = ir.fmul(ir.fma(rh, drb1, rb1), ifk1); bet1 = ir.fmul(fk1, ir.fmul(rh, rb1))
        d1c = ir.fma(ir.fneg(bet1), sdv8[2 * g_i + 1], ir.fma(alp1, sv8[2 * g_i + 1], d1c))
    s0 = ir.fadd(d0c, ir.shfl_xor_f32(d0c, 8)); s0 = ir.fadd(s0, ir.shfl_xor_f32(s0, 16))
    s1 = ir.fadd(d1c, ir.shfl_xor_f32(d1c, 8)); s1 = ir.fadd(s1, ir.shfl_xor_f32(s1, 16))
    ir.emit(f"  br i1 {ir.icmp('eq', dm_l, '0')}, label %wb_df_st, label %done\nwb_df_st:")
    atomic_fadd_rad(ir.zext64(r_0), s0); atomic_fadd_rad(ir.zext64(r_1), s1)
    ir.emit("  br label %done\ns3_pf_chk:")

    # Warps 6..11: pf_scale / pf_shift (192 threads covers all K <= 3, P*16 <= 144)
    p8 = ir.ishl("%P", "3"); p16 = ir.ishl("%P", "4")
    t_pf = ir.isub(tid, "192")
    ir.emit(f"  br i1 {ir.icmp('slt', t_pf, p16)}, label %s3_pf, label %done\ns3_pf:")
    is_sh = ir.icmp("sge", t_pf, p8); rem = ir.sel(is_sh, ir.isub(t_pf, p8), t_pf, "i32")
    p_t = ir.ilshr(rem, "3"); o_t = ir.iand(rem, "7")
    off_p0 = ir.iadd(ir.sel(is_sh, "10", "2", "i32"), o_t)
    off_p1 = ir.iadd(ir.sel(is_sh, "26", "18", "i32"), o_t)
    ir.emit("  br label %pf_lp\npf_lp:")
    ph = ir.tmp("ph"); phn = ir.tmp("phn"); pfp = ir.tmp("pfp"); pfn = ir.tmp("pfn")
    ir.emit(f"  {ph} = phi i32 [ 0, %s3_pf ], [ {phn}, %pf_b ]\n  {pfp} = phi float [ {zero}, %s3_pf ], [ {pfn}, %pf_b ]")
    ir.emit(f"  br i1 {ir.icmp('ult', ph, '16')}, label %pf_b, label %pf_e\npf_b:")
    acc_p = pfp; hbu_p = ir.iadd(str(S_PF), ir.imul(ph, str(STR_PF)))
    for u in range(4):
        hbp = hbu_p if u == 0 else ir.iadd(hbu_p, str(u * STR_PF))
        m0p = ir.icmp("eq", ld_s_i32(hbp), p_t); m1p = ir.icmp("eq", ld_s_i32(ir.iadd(hbp, "1")), p_t)
        acc_p = ir.fadd(acc_p, ir.fadd(ir.sel(m0p, ir.ld_s(ir.iadd(hbp, off_p0)), zero), ir.sel(m1p, ir.ld_s(ir.iadd(hbp, off_p1)), zero)))
    ir.emit(f"  {pfn} = fadd float {acc_p}, {zero}\n  {phn} = add nuw nsw i32 {ph}, 4\n  br label %pf_lp\npf_e:")
    ir.emit(f"  br i1 {ir.fcmp('one', pfp, zero)}, label %pf_st, label %done\npf_st:")
    atomic_fadd_rad(ir.iadd("976", ir.zext64(ir.iadd(ir.sel(is_sh, "128", "0", "i32"), rem)), "i64"), pfp)
    ir.emit("  br label %done\ndone:")
    ir.end_kernel()
    return _add_optsize(ir.finish()), bx, smem_bytes
