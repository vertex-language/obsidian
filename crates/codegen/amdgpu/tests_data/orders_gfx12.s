rmw_d_relaxed:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	global_atomic_add_u32 v2, v1, v2, s[8:9] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_d_relaxed:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	global_atomic_add_u32 v1, v2, s[8:9] scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_d_relaxed:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_wait_kmcnt 0x0
	v_dual_mov_b32 v1, s7 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	v_mov_b32_e32 v4, s6
	v_mov_b32_e32 v0, s6
	global_load_b32 v3, v3, s[0:1]
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_atomic_cmpswap_b32 v0, v2, v[0:1], s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
load_d_relaxed:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	global_load_b32 v2, v1, s[8:9] scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
store_d_relaxed:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b96 s[4:6], s[4:5], 0x10
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s6
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	global_store_b32 v1, v2, s[4:5] scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_d_acquire:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	global_atomic_add_u32 v2, v1, v2, s[8:9] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_d_acquire:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	global_atomic_add_u32 v1, v2, s[8:9] scope:SCOPE_DEV
	s_wait_storecnt 0x0
	global_inv scope:SCOPE_DEV
	s_wait_loadcnt 0x1
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_d_acquire:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_wait_kmcnt 0x0
	v_dual_mov_b32 v1, s7 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	v_mov_b32_e32 v4, s6
	v_mov_b32_e32 v0, s6
	global_load_b32 v3, v3, s[0:1]
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_atomic_cmpswap_b32 v0, v2, v[0:1], s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
load_d_acquire:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	global_load_b32 v2, v1, s[8:9] scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_d_release:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_add_u32 v2, v1, v2, s[8:9] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_d_release:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_add_u32 v1, v2, s[8:9] scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_d_release:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_wait_kmcnt 0x0
	v_dual_mov_b32 v1, s7 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	v_mov_b32_e32 v4, s6
	v_mov_b32_e32 v0, s6
	global_load_b32 v3, v3, s[0:1]
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_cmpswap_b32 v0, v2, v[0:1], s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
store_d_release:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b96 s[4:6], s[4:5], 0x10
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s6
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	s_clause 0x1
	global_store_b32 v1, v2, s[4:5] scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_d_acqrel:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_add_u32 v2, v1, v2, s[8:9] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_d_acqrel:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_add_u32 v1, v2, s[8:9] scope:SCOPE_DEV
	s_wait_storecnt 0x0
	global_inv scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_d_acqrel:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_wait_kmcnt 0x0
	v_dual_mov_b32 v1, s7 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	v_mov_b32_e32 v4, s6
	v_mov_b32_e32 v0, s6
	global_load_b32 v3, v3, s[0:1]
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_cmpswap_b32 v0, v2, v[0:1], s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
rmw_d_seqcst:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_add_u32 v2, v1, v2, s[8:9] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_d_seqcst:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_add_u32 v1, v2, s[8:9] scope:SCOPE_DEV
	s_wait_storecnt 0x0
	global_inv scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_d_seqcst:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_wait_kmcnt 0x0
	v_dual_mov_b32 v1, s7 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	v_mov_b32_e32 v4, s6
	v_mov_b32_e32 v0, s6
	global_load_b32 v3, v3, s[0:1]
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_atomic_cmpswap_b32 v0, v2, v[0:1], s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
load_d_seqcst:
	s_clause 0x1
	s_load_b96 s[8:10], s[4:5], 0x10
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v2, s10
	global_load_b32 v0, v0, s[0:1]
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_load_b32 v2, v1, s[8:9] scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
store_d_seqcst:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b96 s[4:6], s[4:5], 0x10
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s6
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	s_clause 0x1
	global_store_b32 v1, v2, s[4:5] scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_g_relaxed:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_add_rtn_u32 v2, v1, v2 offset:4
	s_wait_dscnt 0x0
	global_store_b32 v1, v2, s[2:3] offset:20
	s_wait_loadcnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_g_relaxed:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_add_u32 v1, v2 offset:4
	s_wait_loadcnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_g_relaxed:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b64 s[4:5], s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_dual_mov_b32 v2, s4 :: v_dual_mov_b32 v3, s5
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_cmpstore_rtn_b32 v2, v1, v2, v3 offset:4
	s_wait_dscnt 0x0
	global_store_b32 v1, v2, s[2:3] offset:20
	s_wait_loadcnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
load_g_relaxed:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_load_b32 v2, v1 offset:4
	s_wait_dscnt 0x0
	global_store_b32 v1, v2, s[2:3] offset:20
	s_wait_loadcnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
store_g_relaxed:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_store_b32 v1, v2 offset:4
	s_wait_loadcnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_g_acquire:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_add_rtn_u32 v2, v1, v2 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	global_store_b32 v1, v2, s[2:3] offset:20
	s_wait_loadcnt 0x1
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_g_acquire:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_add_u32 v1, v2 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	s_wait_loadcnt 0x1
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_g_acquire:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b64 s[4:5], s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_dual_mov_b32 v2, s4 :: v_dual_mov_b32 v3, s5
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_cmpstore_rtn_b32 v2, v1, v2, v3 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	global_store_b32 v1, v2, s[2:3] offset:20
	s_wait_loadcnt 0x1
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
load_g_acquire:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	ds_load_b32 v2, v1 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	global_store_b32 v1, v2, s[2:3] offset:20
	s_wait_loadcnt 0x1
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_g_release:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_add_rtn_u32 v2, v1, v2 offset:4
	s_wait_dscnt 0x0
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_g_release:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_add_u32 v1, v2 offset:4
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_g_release:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b64 s[4:5], s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_dual_mov_b32 v2, s4 :: v_dual_mov_b32 v3, s5
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_cmpstore_rtn_b32 v2, v1, v2, v3 offset:4
	s_wait_dscnt 0x0
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
store_g_release:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_store_b32 v1, v2 offset:4
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_g_acqrel:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_add_rtn_u32 v2, v1, v2 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_g_acqrel:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_add_u32 v1, v2 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_g_acqrel:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b64 s[4:5], s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_dual_mov_b32 v2, s4 :: v_dual_mov_b32 v3, s5
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_cmpstore_rtn_b32 v2, v1, v2, v3 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_g_seqcst:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_add_rtn_u32 v2, v1, v2 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmwn_g_seqcst:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_add_u32 v1, v2 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
cas_g_seqcst:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b64 s[4:5], s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_dual_mov_b32 v2, s4 :: v_dual_mov_b32 v3, s5
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_cmpstore_rtn_b32 v2, v1, v2, v3 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
load_g_seqcst:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_load_b32 v2, v1 offset:4
	s_wait_dscnt 0x0
	global_inv scope:SCOPE_SE
	s_clause 0x1
	global_store_b32 v1, v2, s[2:3] offset:20
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
store_g_seqcst:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	ds_store_b32 v1, v2 offset:4
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
rmw_f_relaxed:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	flat_atomic_add_u32 v0, v[0:1], v4 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
rmwn_f_relaxed:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	flat_atomic_add_u32 v[0:1], v4 scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
cas_f_relaxed:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v1, s7
	s_cselect_b32 s4, s4, 4
	s_cselect_b32 s5, s5, s9
	v_dual_mov_b32 v4, 0 :: v_dual_lshlrev_b32 v5, 2, v0
	v_dual_mov_b32 v6, s6 :: v_dual_mov_b32 v3, s5
	v_mov_b32_e32 v0, s6
	v_mov_b32_e32 v2, s4
	global_load_b32 v5, v5, s[0:1]
	global_store_b32 v4, v6, s[2:3]
	ds_store_b32 v4, v6
	flat_atomic_cmpswap_b32 v0, v[2:3], v[0:1] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	s_clause 0x1
	global_store_b32 v4, v0, s[2:3] offset:20
	global_store_b32 v4, v5, s[2:3] offset:40
	s_endpgm
load_f_relaxed:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	flat_load_b32 v0, v[0:1] scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
store_f_relaxed:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_dual_mov_b32 v3, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v2, v0, s[0:1]
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s0, s5, s9
	s_cselect_b32 s1, s4, 4
	s_delay_alu instid0(SALU_CYCLE_1)
	v_dual_mov_b32 v1, s0 :: v_dual_mov_b32 v0, s1
	global_store_b32 v3, v4, s[2:3]
	ds_store_b32 v3, v4
	flat_store_b32 v[0:1], v4 scope:SCOPE_DEV
	s_wait_loadcnt 0x0
	global_store_b32 v3, v2, s[2:3] offset:40
	s_endpgm
rmw_f_acquire:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	flat_atomic_add_u32 v0, v[0:1], v4 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
rmwn_f_acquire:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	flat_atomic_add_u32 v[0:1], v4 scope:SCOPE_DEV
	s_wait_storecnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_wait_loadcnt 0x1
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
cas_f_acquire:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v1, s7
	s_cselect_b32 s4, s4, 4
	s_cselect_b32 s5, s5, s9
	v_dual_mov_b32 v4, 0 :: v_dual_lshlrev_b32 v5, 2, v0
	v_dual_mov_b32 v6, s6 :: v_dual_mov_b32 v3, s5
	v_mov_b32_e32 v0, s6
	v_mov_b32_e32 v2, s4
	global_load_b32 v5, v5, s[0:1]
	global_store_b32 v4, v6, s[2:3]
	ds_store_b32 v4, v6
	flat_atomic_cmpswap_b32 v0, v[2:3], v[0:1] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v4, v0, s[2:3] offset:20
	global_store_b32 v4, v5, s[2:3] offset:40
	s_endpgm
load_f_acquire:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	flat_load_b32 v0, v[0:1] scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
rmw_f_release:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_add_u32 v0, v[0:1], v4 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
rmwn_f_release:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_add_u32 v[0:1], v4 scope:SCOPE_DEV
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
cas_f_release:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v1, s7
	s_cselect_b32 s4, s4, 4
	s_cselect_b32 s5, s5, s9
	v_dual_mov_b32 v4, 0 :: v_dual_lshlrev_b32 v5, 2, v0
	v_dual_mov_b32 v6, s6 :: v_dual_mov_b32 v3, s5
	v_mov_b32_e32 v0, s6
	v_mov_b32_e32 v2, s4
	global_load_b32 v5, v5, s[0:1]
	global_store_b32 v4, v6, s[2:3]
	ds_store_b32 v4, v6
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_cmpswap_b32 v0, v[2:3], v[0:1] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	s_clause 0x1
	global_store_b32 v4, v0, s[2:3] offset:20
	global_store_b32 v4, v5, s[2:3] offset:40
	s_endpgm
store_f_release:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_dual_mov_b32 v3, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v2, v0, s[0:1]
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s0, s5, s9
	s_cselect_b32 s1, s4, 4
	s_delay_alu instid0(SALU_CYCLE_1)
	v_dual_mov_b32 v1, s0 :: v_dual_mov_b32 v0, s1
	global_store_b32 v3, v4, s[2:3]
	ds_store_b32 v3, v4
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_store_b32 v[0:1], v4 scope:SCOPE_DEV
	global_store_b32 v3, v2, s[2:3] offset:40
	s_endpgm
rmw_f_acqrel:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_add_u32 v0, v[0:1], v4 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
rmwn_f_acqrel:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_add_u32 v[0:1], v4 scope:SCOPE_DEV
	s_wait_storecnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
cas_f_acqrel:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v1, s7
	s_cselect_b32 s4, s4, 4
	s_cselect_b32 s5, s5, s9
	v_dual_mov_b32 v4, 0 :: v_dual_lshlrev_b32 v5, 2, v0
	v_dual_mov_b32 v6, s6 :: v_dual_mov_b32 v3, s5
	v_mov_b32_e32 v0, s6
	v_mov_b32_e32 v2, s4
	global_load_b32 v5, v5, s[0:1]
	global_store_b32 v4, v6, s[2:3]
	ds_store_b32 v4, v6
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_cmpswap_b32 v0, v[2:3], v[0:1] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v4, v0, s[2:3] offset:20
	global_store_b32 v4, v5, s[2:3] offset:40
	s_endpgm
rmw_f_seqcst:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_add_u32 v0, v[0:1], v4 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
rmwn_f_seqcst:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_add_u32 v[0:1], v4 scope:SCOPE_DEV
	s_wait_storecnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
cas_f_seqcst:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v1, s7
	s_cselect_b32 s4, s4, 4
	s_cselect_b32 s5, s5, s9
	v_dual_mov_b32 v4, 0 :: v_dual_lshlrev_b32 v5, 2, v0
	v_dual_mov_b32 v6, s6 :: v_dual_mov_b32 v3, s5
	v_mov_b32_e32 v0, s6
	v_mov_b32_e32 v2, s4
	global_load_b32 v5, v5, s[0:1]
	global_store_b32 v4, v6, s[2:3]
	ds_store_b32 v4, v6
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_atomic_cmpswap_b32 v0, v[2:3], v[0:1] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v4, v0, s[2:3] offset:20
	global_store_b32 v4, v5, s[2:3] offset:40
	s_endpgm
load_f_seqcst:
	s_load_b256 s[0:7], s[4:5], 0x0
	s_mov_b64 s[8:9], src_shared_base
	s_wait_kmcnt 0x0
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s5, s5, s9
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)
	v_dual_mov_b32 v1, s5 :: v_dual_and_b32 v0, 0x3ff, v0
	s_cselect_b32 s4, s4, 4
	v_dual_mov_b32 v2, 0 :: v_dual_lshlrev_b32 v3, 2, v0
	s_wait_alu depctr_sa_sdst(0)
	v_mov_b32_e32 v0, s4
	global_store_b32 v2, v4, s[2:3]
	ds_store_b32 v2, v4
	global_load_b32 v3, v3, s[0:1]
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_load_b32 v0, v[0:1] scope:SCOPE_DEV
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	s_clause 0x1
	global_store_b32 v2, v0, s[2:3] offset:20
	global_store_b32 v2, v3, s[2:3] offset:40
	s_endpgm
store_f_seqcst:
	s_load_b256 s[0:7], s[4:5], 0x0
	v_dual_mov_b32 v3, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_mov_b64 s[8:9], src_shared_base
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v2, v0, s[0:1]
	s_cmp_eq_u32 s7, 0x4d
	v_mov_b32_e32 v4, s6
	s_cselect_b32 s0, s5, s9
	s_cselect_b32 s1, s4, 4
	s_delay_alu instid0(SALU_CYCLE_1)
	v_dual_mov_b32 v1, s0 :: v_dual_mov_b32 v0, s1
	global_store_b32 v3, v4, s[2:3]
	ds_store_b32 v3, v4
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	flat_store_b32 v[0:1], v4 scope:SCOPE_DEV
	global_store_b32 v3, v2, s[2:3] offset:40
	s_endpgm
fence_acquire:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
fence_release:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
fence_acqrel:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
fence_seqcst:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	global_inv scope:SCOPE_DEV
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
barrier_dg:
	s_load_b128 s[0:3], s[4:5], 0x0
	v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v0, 0x3ff, v0
	s_load_b32 s4, s[4:5], 0x18
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v0, 2, v0
	s_wait_kmcnt 0x0
	global_load_b32 v0, v0, s[0:1]
	v_mov_b32_e32 v2, s4
	global_store_b32 v1, v2, s[2:3]
	ds_store_b32 v1, v2
	s_wait_storecnt 0x0
	s_wait_loadcnt_dscnt 0x0
	s_barrier_signal -1
	s_barrier_wait -1
	global_inv scope:SCOPE_SE
	global_store_b32 v1, v0, s[2:3] offset:40
	s_endpgm
