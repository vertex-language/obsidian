rmw_d_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s8
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	global_atomic_add v1, v0, v1, s[6:7] sc0
	s_waitcnt vmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_d_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	global_atomic_add v0, v2, s[6:7]
	s_waitcnt vmcnt(2)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_d_relaxed:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	global_store_dword v2, v0, s[10:11]
	ds_write_b32 v2, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	global_atomic_cmpswap v0, v2, v[0:1], s[12:13] sc0
	s_waitcnt vmcnt(0)
	global_store_dword v2, v0, s[10:11] offset:20
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
load_d_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	global_load_dword v2, v0, s[6:7] sc1
	s_waitcnt vmcnt(0)
	global_store_dword v0, v2, s[2:3] offset:20
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
store_d_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	s_load_dword s0, s[4:5], 0x18
	v_mov_b32_e32 v0, 0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v2, s0
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	global_store_dword v0, v2, s[6:7] sc1
	s_waitcnt vmcnt(2)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_d_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s8
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	global_atomic_add v1, v0, v1, s[6:7] sc0
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:20
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_d_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	global_atomic_add v0, v2, s[6:7]
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_d_acquire:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	global_store_dword v2, v0, s[10:11]
	ds_write_b32 v2, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	global_atomic_cmpswap v0, v2, v[0:1], s[12:13] sc0
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v2, v0, s[10:11] offset:20
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
load_d_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	global_load_dword v2, v0, s[6:7] sc1
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v2, s[2:3] offset:20
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_d_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s8
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_add v1, v0, v1, s[6:7] sc0
	s_waitcnt vmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_d_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_add v0, v2, s[6:7]
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_d_release:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	global_store_dword v2, v0, s[10:11]
	ds_write_b32 v2, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_cmpswap v0, v2, v[0:1], s[12:13] sc0
	s_waitcnt vmcnt(0)
	global_store_dword v2, v0, s[10:11] offset:20
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
store_d_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	s_load_dword s0, s[4:5], 0x18
	v_mov_b32_e32 v0, 0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v2, s0
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v0, v2, s[6:7] sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_d_acqrel:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s8
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_add v1, v0, v1, s[6:7] sc0
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:20
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_d_acqrel:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_add v0, v2, s[6:7]
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_d_acqrel:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	global_store_dword v2, v0, s[10:11]
	ds_write_b32 v2, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_cmpswap v0, v2, v[0:1], s[12:13] sc0
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v2, v0, s[10:11] offset:20
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
rmw_d_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s8
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_add v1, v0, v1, s[6:7] sc0
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:20
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_d_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_add v0, v2, s[6:7]
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_d_seqcst:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	global_store_dword v2, v0, s[10:11]
	ds_write_b32 v2, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_atomic_cmpswap v0, v2, v[0:1], s[12:13] sc0
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v2, v0, s[10:11] offset:20
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
load_d_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	s_load_dword s8, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s8
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_load_dword v2, v0, s[6:7] sc1
	s_waitcnt vmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v2, s[2:3] offset:20
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
store_d_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x10
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	s_load_dword s0, s[4:5], 0x18
	v_mov_b32_e32 v0, 0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v2, s0
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v0, v2, s[6:7] sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_g_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	ds_add_rtn_u32 v1, v0, v1 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_g_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	ds_add_u32 v0, v2 offset:4
	s_waitcnt vmcnt(1)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_g_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	v_mov_b32_e32 v1, s7
	v_mov_b32_e32 v2, s6
	ds_cmpst_rtn_b32 v1, v0, v1, v2 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v3, s[2:3] offset:40
	s_endpgm
load_g_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	ds_read_b32 v2, v0 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v2, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
store_g_relaxed:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	ds_write_b32 v0, v2 offset:4
	s_waitcnt vmcnt(1)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_g_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	ds_add_rtn_u32 v1, v0, v1 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_g_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	ds_add_u32 v0, v2 offset:4
	s_waitcnt vmcnt(1) lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_g_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	v_mov_b32_e32 v1, s7
	v_mov_b32_e32 v2, s6
	ds_cmpst_rtn_b32 v1, v0, v1, v2 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v3, s[2:3] offset:40
	s_endpgm
load_g_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	ds_read_b32 v2, v0 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v2, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_g_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	s_waitcnt lgkmcnt(0)
	ds_add_rtn_u32 v1, v0, v1 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_g_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt lgkmcnt(0)
	ds_add_u32 v0, v2 offset:4
	s_waitcnt vmcnt(1)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_g_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	v_mov_b32_e32 v1, s7
	v_mov_b32_e32 v2, s6
	s_waitcnt lgkmcnt(0)
	ds_cmpst_rtn_b32 v1, v0, v1, v2 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v3, s[2:3] offset:40
	s_endpgm
store_g_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt lgkmcnt(0)
	ds_write_b32 v0, v2 offset:4
	s_waitcnt vmcnt(1)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_g_acqrel:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	s_waitcnt lgkmcnt(0)
	ds_add_rtn_u32 v1, v0, v1 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_g_acqrel:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt lgkmcnt(0)
	ds_add_u32 v0, v2 offset:4
	s_waitcnt vmcnt(1) lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_g_acqrel:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	v_mov_b32_e32 v1, s7
	v_mov_b32_e32 v2, s6
	s_waitcnt lgkmcnt(0)
	ds_cmpst_rtn_b32 v1, v0, v1, v2 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v3, s[2:3] offset:40
	s_endpgm
rmw_g_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	s_waitcnt lgkmcnt(0)
	ds_add_rtn_u32 v1, v0, v1 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v2, s[2:3] offset:40
	s_endpgm
rmwn_g_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt lgkmcnt(0)
	ds_add_u32 v0, v2 offset:4
	s_waitcnt vmcnt(1) lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
cas_g_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dwordx2 s[6:7], s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s6
	global_store_dword v0, v1, s[2:3]
	ds_write_b32 v0, v1
	v_mov_b32_e32 v1, s7
	v_mov_b32_e32 v2, s6
	s_waitcnt lgkmcnt(0)
	ds_cmpst_rtn_b32 v1, v0, v1, v2 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v3, s[2:3] offset:40
	s_endpgm
load_g_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt lgkmcnt(0)
	ds_read_b32 v2, v0 offset:4
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v2, s[2:3] offset:20
	s_waitcnt vmcnt(2)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
store_g_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt lgkmcnt(0)
	ds_write_b32 v0, v2 offset:4
	s_waitcnt vmcnt(1)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
rmw_f_relaxed:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v4, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v1, s[10:11]
	ds_write_b32 v0, v1
	flat_atomic_add v1, v[2:3], v1 sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v0, v1, s[10:11] offset:20
	global_store_dword v0, v4, s[10:11] offset:40
	s_endpgm
rmwn_f_relaxed:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	flat_atomic_add v[2:3], v4
	s_waitcnt vmcnt(0)
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
cas_f_relaxed:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v4, 0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v5, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v4, v0, s[10:11]
	ds_write_b32 v4, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	flat_atomic_cmpswap v0, v[2:3], v[0:1] sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v4, v0, s[10:11] offset:20
	global_store_dword v4, v5, s[10:11] offset:40
	s_endpgm
load_f_relaxed:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	flat_load_dword v2, v[2:3] sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v0, v2, s[10:11] offset:20
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
store_f_relaxed:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_mov_b64 s[0:1], src_shared_base
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	v_mov_b32_e32 v0, s1
	v_mov_b32_e32 v1, s0
	v_mov_b32_e32 v4, s14
	global_store_dword v2, v4, s[10:11]
	ds_write_b32 v2, v4
	flat_store_dword v[0:1], v4 sc1
	s_waitcnt vmcnt(0)
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
rmw_f_acquire:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v4, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v1, s[10:11]
	ds_write_b32 v0, v1
	flat_atomic_add v1, v[2:3], v1 sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[10:11] offset:20
	global_store_dword v0, v4, s[10:11] offset:40
	s_endpgm
rmwn_f_acquire:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	flat_atomic_add v[2:3], v4
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
cas_f_acquire:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v4, 0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v5, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v4, v0, s[10:11]
	ds_write_b32 v4, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	flat_atomic_cmpswap v0, v[2:3], v[0:1] sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v4, v0, s[10:11] offset:20
	global_store_dword v4, v5, s[10:11] offset:40
	s_endpgm
load_f_acquire:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	flat_load_dword v2, v[2:3] sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v2, s[10:11] offset:20
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
rmw_f_release:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v4, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v1, s[10:11]
	ds_write_b32 v0, v1
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_add v1, v[2:3], v1 sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v0, v1, s[10:11] offset:20
	global_store_dword v0, v4, s[10:11] offset:40
	s_endpgm
rmwn_f_release:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_add v[2:3], v4
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
cas_f_release:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v4, 0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v5, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v4, v0, s[10:11]
	ds_write_b32 v4, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_cmpswap v0, v[2:3], v[0:1] sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v4, v0, s[10:11] offset:20
	global_store_dword v4, v5, s[10:11] offset:40
	s_endpgm
store_f_release:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_mov_b64 s[0:1], src_shared_base
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	v_mov_b32_e32 v0, s1
	v_mov_b32_e32 v1, s0
	v_mov_b32_e32 v4, s14
	global_store_dword v2, v4, s[10:11]
	ds_write_b32 v2, v4
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_store_dword v[0:1], v4 sc1
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
rmw_f_acqrel:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v4, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v1, s[10:11]
	ds_write_b32 v0, v1
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_add v1, v[2:3], v1 sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[10:11] offset:20
	global_store_dword v0, v4, s[10:11] offset:40
	s_endpgm
rmwn_f_acqrel:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_add v[2:3], v4
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
cas_f_acqrel:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v4, 0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v5, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v4, v0, s[10:11]
	ds_write_b32 v4, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_cmpswap v0, v[2:3], v[0:1] sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v4, v0, s[10:11] offset:20
	global_store_dword v4, v5, s[10:11] offset:40
	s_endpgm
rmw_f_seqcst:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v4, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v1, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v1, s[10:11]
	ds_write_b32 v0, v1
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_add v1, v[2:3], v1 sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[10:11] offset:20
	global_store_dword v0, v4, s[10:11] offset:40
	s_endpgm
rmwn_f_seqcst:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_add v[2:3], v4
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
cas_f_seqcst:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	v_mov_b32_e32 v4, 0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v5, v0, s[8:9]
	v_mov_b32_e32 v0, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v4, v0, s[10:11]
	ds_write_b32 v4, v0
	v_mov_b64_e32 v[0:1], s[14:15]
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_atomic_cmpswap v0, v[2:3], v[0:1] sc0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v4, v0, s[10:11] offset:20
	global_store_dword v4, v5, s[10:11] offset:40
	s_endpgm
load_f_seqcst:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	s_mov_b64 s[0:1], src_shared_base
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	global_load_dword v1, v0, s[8:9]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v4, s14
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, s0
	global_store_dword v0, v4, s[10:11]
	ds_write_b32 v0, v4
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_load_dword v2, v[2:3] sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v2, s[10:11] offset:20
	global_store_dword v0, v1, s[10:11] offset:40
	s_endpgm
store_f_seqcst:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_mov_b64 s[0:1], src_shared_base
	v_mov_b32_e32 v2, 0
	s_waitcnt lgkmcnt(0)
	global_load_dword v3, v0, s[8:9]
	s_cmpk_eq_i32 s15, 0x4d
	s_cselect_b32 s0, s13, s1
	s_cselect_b32 s1, s12, 4
	v_mov_b32_e32 v0, s1
	v_mov_b32_e32 v1, s0
	v_mov_b32_e32 v4, s14
	global_store_dword v2, v4, s[10:11]
	ds_write_b32 v2, v4
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	flat_store_dword v[0:1], v4 sc1
	global_store_dword v2, v3, s[10:11] offset:40
	s_endpgm
fence_acquire:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
fence_release:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
fence_acqrel:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
fence_seqcst:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	buffer_wbl2 sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc1
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
barrier_dg:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s6, s[4:5], 0x18
	v_and_b32_e32 v0, 0x3ff, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v0, s[0:1]
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, s6
	global_store_dword v0, v2, s[2:3]
	ds_write_b32 v0, v2
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt vmcnt(1)
	global_store_dword v0, v1, s[2:3] offset:40
	s_endpgm
