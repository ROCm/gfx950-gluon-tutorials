# v10_beyond_hotloop — Optimizations Beyond the Hot Loop

<p align="center">
  <img src="../v9_cache_reuse/images/maturity_radar.png" alt="v9_cache_reuse optimization maturity (previous)" width="300">
  &nbsp;&nbsp;
  <img src="images/maturity_radar.png" alt="v10_beyond_hotloop optimization maturity (current)" width="300">
</p>

**Optimization maturity (rough).** Left = previous (`v9_cache_reuse`), right = this version (`v10_beyond_hotloop`). Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../v0_naive/README.md); each version pushes the axes it improves toward the dashed "optimal" envelope.


## 1. Directory Structure

```
v10_beyond_hotloop/
├── matmul_kernel.py    # The kernel implementation
└── README.md           # This file
```

## 2. Motivation

All versions up to v9 work on the loop. This version leaves the loop as it is and looks at what runs before and after it. Every workgroup computes its tile coordinates and issues its first loads (the prologue), and after the loop it runs the last two K steps and stores its C tile (the epilogue). This work does not shrink with K, so it weighs most on short launches: at M = N = 4096 (bf16), v9's MFMAs fill only 37% of the cycles of a K = 512 launch, against 89% at K = 8192.

- **A shorter prologue** (Section 3): the division in the tile mapping becomes a multiply by a magic number computed on the host.
- **A shorter epilogue** (Section 4): quadrant-major order, VGPR results for the last K step, stores straight from the MFMA registers, and write-through C stores.
- **C stores spread over the memory** (Section 5): the half of a tile that a workgroup starts with also depends on the tile, so that the stores of all workgroups together reach all memory channels.

## 3. A Shorter Prologue

Before its first load, a workgroup has to find out which tile of C it computes and set up the load addresses. All it knows at the start is its number, `pid`. The tile mapping turns that number into the tile's row and column, `pid_m` and `pid_n`.

### 3.1 Tile Mapping Without a Runtime Division

v9 hands out the tiles in groups of `GROUP_SIZE_M` rows ([v9 §3.3](../v9_cache_reuse/README.md#33-workgroup-swizzling-with-group_size_m)). `get_pids`, the direct way to write this mapping, divides by `num_pid_in_group = GROUP_SIZE_M * cdiv(N, BN)`, a runtime value. The GPU has no integer divide instruction, so the compiler emits a reciprocal-and-correct sequence (`v_rcp_iflag_f32`, conversions, multiply-highs and fix-up steps), and it needs a second one for `% group_size_m`, which is also a runtime value because the last group may be short. Every workgroup runs both before it can compute its first load address.

hipBLASLt has a way around such divisions: the host computes a magic number, and the kernel multiplies by it instead of dividing.[^magic] For a divisor `d`, `magic = ceil(2^32 / d)` gives `(pid * magic) >> 32 == pid // d` for every `pid` with `pid * d < 2^32` (proof in `group_div_magic`). When `cdiv(M, BM)` is a multiple of `GROUP_SIZE_M`, every group is full, so `group_size_m` is the constexpr `GROUP_SIZE_M` and the second division becomes a shift and a mask. `get_pids_magic` in [`kernels/gemm/utils/common.py`](../../../utils/common.py) is `get_pids` written that way:

```python
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = ((pid.to(gl.int64) * MAGIC) >> 32).to(gl.int32)  # pid // num_pid_in_group
pid_in_group = pid - group_id * num_pid_in_group
pid_m = group_id * GROUP_SIZE_M + pid_in_group % GROUP_SIZE_M
pid_n = pid_in_group // GROUP_SIZE_M
```

The launcher computes `MAGIC = group_div_magic(M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)`. It returns `None` when the groups are not all full, and the kernel then falls back to `get_pids` (`USE_MAGIC=False`). The tile assignment is identical either way, so the output is bit-identical. On grids with more than 16 rows of tiles, `get_pids_blocks` ([v9 §4.2](../v9_cache_reuse/README.md#42-larger-grids-tiles-in-blocks-of-16--16)) divides by the number of tiles in one row of blocks instead, and a magic number replaces that division too.

This makes the prologue 39 instructions shorter than with `get_pids`, and no `v_rcp` is left. On its own it does not shorten a launch measurably, even at K = 512: the first loads also wait for the kernel arguments to arrive from memory.

## 4. A Shorter Epilogue

After the loop, each wave still runs the last two K steps (256 MFMAs, 4,096 cycles) and stores its share of the 256x256 C tile (32 `buffer_store_dwordx4`). In v9, which still has v8's epilogue, this takes about 14.4k cycles at M = N = 4096 (bf16, median of six thread traces), so the MFMAs are busy less than a third of the time. v10's epilogue takes about 11.5k. Four things make v9's long:

1. **Stores start late.** The last two K steps run region by region, as in the loop (tl, bl, tr, br per K step). No quadrant is final until the second K step. In the compiled kernel the first store comes after 216 of the 256 MFMAs, and all 32 stores then compete in a short burst at the end.
2. **AGPR copies.** The register allocator moves accumulators between AGPRs around the final MFMAs: 212 `v_accvgpr_mov` plus 32 extra `v_accvgpr_read`.
3. **An LDS round trip.** `convert_layout` from the MFMA accumulator layout to the 16-byte store layout goes through shared memory: 32 `ds_write`, 32 `ds_read` and their barriers.
4. **A write-back at kernel end.** C stores are write-back, so lines stay dirty in L2. At kernel end half of C (16 MiB at 4096x4096 bf16) is still in L2 and has to be written back before the launch completes.

### 4.1 Quadrant-Major Order

v10's epilogue finishes one quadrant at a time: both K steps of tl, then its store, then tr, bl and br. The first store can issue after 64 of the 256 MFMAs (after 73 in the compiled kernel), and each quadrant's stores overlap the next quadrant's MFMAs. The order tl, tr, bl, br lets consecutive quadrants share an A operand, and each LDS operand is loaded once:

```python
acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
gl.amd.cdna4.async_copy.wait_group(2)
a_top_g = smemA_top.index(g_idx).load(dotOpLayoutA)
b_left_g = smemB_left.index(g_idx).load(dotOpLayoutB)
acc_tl = gl.amd.cdna3.mfma(a_top_g, b_left_g, acc_tl, cd_regclass="v")
b_right = smemB_right.index(l_idx).load(dotOpLayoutB)

c_tl = acc_tl.to(a_ptr.dtype.element_ty)
c_tl = _unpermute_n(c_tl, layout=gStoreLayoutC)
c_tl_base = c_base + (m_top * stride_cm + n_left * stride_cn)
gl.amd.cdna3.buffer_store(ptr=c_tl_base, offsets=c_offsets, stored_value=c_tl, cache=".wt")
# ... tr, bl, br in the same pattern
```

`m_top` and `n_left` say which half of the A tile and of the B tile a workgroup loads first ([v9 §4](../v9_cache_reuse/README.md#4-reuse-across-xcds-start-on-different-halves)).

### 4.2 VGPR Results for the Last K Step

Each quadrant's final MFMA passes `cd_regclass="v"`, so its result lands in VGPRs, where the conversion to bf16/fp16 reads it. An MFMA reads its accumulator input from the same register class it writes, so each AGPR is read into a VGPR exactly once (256 `v_accvgpr_read`) and no `v_accvgpr_mov` remains.

> [!NOTE]
> This result is sensitive to register allocation: other combinations of these epilogue changes compiled with 224–500 `v_accvgpr_mov` in our experiments. Computing the four quadrant pointers of C together, instead of each one right before its store, is enough to bring back 240. Check the instruction counts after changing this code.

### 4.3 Storing Straight From the MFMA Registers

A 16-byte store writes 8 consecutive columns of one row from one lane, because each element of C has 2 bytes. The MFMA does not hand out its results that way. One MFMA multiplies 16 rows of A by 16 columns of B over 32 values of K and adds the result to a 16×16 tile of C, and each of the wave's 64 lanes gets only 4 consecutive columns of one row. Two MFMAs of the same wave give a lane 8 columns, but not 8 consecutive ones:

![B's columns loaded in order. After two MFMAs lane 0 holds columns 0-3 and 32-35 of C, two separate pieces of 8 bytes, so v9 swaps halves between lanes through LDS before it stores.](images/b_columns_in_order.svg)

*Column j of C is computed from column j of B, so the number in each element of C is the B column it comes from. In each group of 16 lanes, every lane holds one row. Both MFMAs use the same 16 rows of A, which are not drawn.*

Lane 0 holds columns 0-3 and 32-35: halves of two different stores. Columns 4-7 come out of the same MFMA, but in lane 16. That is why v9 converts the layout through LDS.

The fix is an idea from hipBLASLt.[^vectorwidth] Column j of C depends only on column j of B, and the MFMA does not care which column it is given: whatever is loaded into a position comes out in the same position of C. So the kernel loads B's columns in an order that puts two matching halves in the same lane:

![B's columns permuted. After the same two MFMAs lanes 0, 16, 32 and 48 hold columns 0-7, 8-15, 16-23 and 24-31 of C, and each lane writes them with one 16-byte store.](images/b_columns_permuted.svg)

*The same two MFMAs with B's columns permuted. The highlighted columns moved; of the columns shown, only 0-3 are where they were. The lanes hold the same positions of each tile as before. The wave's other tiles repeat the pattern.*

The kernel permutes B's columns only in the addresses it loads them from. A, B and C in memory stay as they are, and so does the hot loop. The epilogue only has to tell the compiler which column of C each register holds, which costs no instructions, and the LDS round trip for C is gone. For the details, see `offs_bn`, `_unpermute_n` and `gStoreLayoutC` in [`matmul_kernel.py`](matmul_kernel.py).

### 4.4 Write-Through C Stores

`cache=".wt"` (`sc0 sc1` on gfx950) writes each C line through L2 as it is stored, instead of leaving it dirty until the end-of-kernel write-back. The write-back counter (`TCC_ALL_TC_OP_WB_WRITEBACK`) drops from 131k lines (16 MiB) per launch in v9 to zero. At K = 1024, v10 with write-back stores and everything else the same is 5.7% slower.

## 5. Spread the C Stores Over the Memory

All workgroups reach their epilogue at about the same time, and each stores its C tile one quadrant after the other. The quadrant that comes first follows from the halves of A and B the workgroup starts with ([v9 §4](../v9_cache_reuse/README.md#4-reuse-across-xcds-start-on-different-halves)). So the start halves also decide which lines of C the GPU writes at the same time.

v9 takes the start from the XCD number alone. That is enough for the loads, but it can send all stores to the same part of the memory: at M = N = 4096 they reach only 64 of the 128 memory channels at a time. v10 therefore also changes the start from tile to tile (`SPREAD_STORES` in `get_half_starts`, [`common.py`](../../../utils/common.py)):

```python
half_m = (pid >> SPLIT_A[0]) ^ (pid_m >> 2)
m_top = (half_m & 1) * (BM // 2)
half_n = (pid >> SPLIT_B[0]) ^ (pid_n >> 1)
n_left = (half_n & 1) * (BN // 2)
```

![A 16 by 16 grid of workgroups with the quadrant each one computes first, and the quadrant order for each of the four starts.](images/half_starts.svg)

*M = N = 4096. Each square is one workgroup, drawn at its tile of C. The blue corner is the quadrant it computes first.*

The loads keep what v9 gave them. Workgroups that share an A tile have the same `pid_m`, so `pid_m` turns the start around for all of them or for none: XCDs that share the tile still start on different halves, and workgroups of one XCD that share it still start on the same one. The same holds for B and `pid_n`.

Change in TFLOPS against v10 with the XCD bits alone, at K = 512 (bf16, median of five runs). The channel counts are calculated from the address map in the Linux driver:

| M × N | Channels at a time, XCD bits alone | With the tile numbers | Change in TFLOPS |
|---|---|---|---|
| 4096 × 4096 | 64 of 128 | 128 | +20.5% |
| 4096 × 8192 | 64 | 128 | +13.0% |
| 8192 × 4096 | 64 | 128 | +18.1% |
| 8192 × 8192 | 128 | 128 | +1.6% |
| 12288 × 8192 | 128 | 128 | +1.4% |

- **The tile numbers help where the XCD bits alone use only half of the channels.** On the other two grids they add little.
- **`pid_m >> 2` does the work.** With it alone, v10 gains 19.9% at M = N = 4096. With `pid_n >> 1` alone the change is +0.5%.
- **It is the stores that gain.** We also timed two test versions that use the tile numbers only for the store addresses, or only for the load addresses. (Their results are wrong, so they are good for timing only.) The first changes the TFLOPS by +20.6%, the second by −2.9%.
- **The gain fades with K**, like everything outside the loop: +5.1% at K = 1024, +2.0% at K = 2048 and +0.1% at K = 8192.

### 5.1 Which Bit of `pid_m`

All workgroups store the same quadrant at about the same time, and the bit decides which rows of C are written together. An HBM bank can write quickly only to the row it has open, and opening another row takes time. So two things are good: lines that lie in the same bank row should be stored together, and the lines stored together should cover all banks.

Which bit does that depends on how long a row of C is. We timed v10 with bits 0, 1 and 2 at K = 512 (bf16, median of three runs). Change in TFLOPS against bit 2:

| M × N | One row of C | Bit 0 | Bit 1 |
|---|---|---|---|
| 4096 × 4096 | 8 KiB | −2.7% | +1.2% |
| 4096 × 8192 | 16 KiB | +5.0% | +4.0% |
| 4096 × 16384 | 32 KiB | −14.5% | +2.1% |
| 8192 × 8192 | 16 KiB | −1.6% | −7.2% |
| 12288 × 8192 | 16 KiB | −2.4% | −10.5% |

- **Bit 0 is slow when a row of C is 8 KiB.** There, one bank row holds lines of C from two A tiles that lie on top of each other. With bit 0 these two tiles start on opposite halves, so their lines are stored at different times, and the bank opens the row twice as often.
- **Bit 0 at 32 KiB and bit 1 at 16 KiB use only half of the banks at a time.** Every channel still gets work, but half of its banks get none, and the others have twice as many rows to open.
- **Bit 2 has neither problem.** It is not the fastest at every size: at 4096 × 8192, bits 0 and 1 are 4–5% faster, and we don't know why. But it is never far behind, and one fixed bit keeps the kernel simple.
- **Above M = 4096, bit 2 needs the blocks of 16 × 16 tiles** ([v9 §4.2](../v9_cache_reuse/README.md#42-larger-grids-tiles-in-blocks-of-16--16)). At M = N = 8192 without the blocks, bit 2 of `pid_m` is always equal to bit 0 of the XCD number. The two cancel, and all workgroups start on the top half of A. On grids that do not divide into blocks, the better bit depends on the grid: at K = 512, bit 2 is 4% slower than bit 1 at 5120 × 8192.
- **On grids of up to 256 tiles** the bit makes little difference in v10: at K = 512, bits 0 and 1 are within 1.3% of bit 2 on the nine grids we timed. In a8w8 and a4w4 it matters more, and no bit is always best: bit 0 is 7% faster than bit 2 at 8192 × 2048, but 3–6% slower at 2048 × 8192.

This matters only at small K. From K = 8192 on we measured no difference between the three bits.

### 5.2 What `pid_n` Is For

For the stores `pid_n` hardly changes anything. But when a row of A, and a column of B, is exactly 64 KiB long, it speeds up the loads. Change in TFLOPS from adding it to the XCD bits at K = 32768 (bf16, four to eight runs):

| 2048 × 2048 | 1024 × 4096 | 2048 × 4096 | 4096 × 2048 | 8192 × 1024 | 1024 × 8192 | 4096 × 4096 |
|---|---|---|---|---|---|---|
| +7.4% | +6.6% | +8.6% | +5.9% | +1.9% | −1.4% | +1.7% |

- **Any bit of `pid_n` works.** Bits 0, 1 and 2 are about equally fast on the first four grids. Adding a bit of `pid_m` instead changes at most 2%.
- **It is an HBM effect.** The L2s fetch the same number of lines with and without it, so the HBM serves the same traffic faster. With 256 more bytes per row, the gain drops to 1% or less. In the 8-wave kernel it also disappears when A or B is already in the memory-side cache.
- **The gain depends on where the buffers lie.** At 2048 × 2048 it was 4% in some processes and 11% in others. We don't know why `pid_n` helps and `pid_m` does not.

## 6. Performance

![TFLOPS of v9 and v10 against K from 512 to 65536, for M = N = 4096 and M = N = 8192. At 4096 x 4096 v10 is 20.2% above v9 at K = 512, 10.3% at K = 1024 and 1.0% at K = 8192. At 8192 x 8192 it is 13.6% above v9 at K = 512 and 0.8% at K = 8192.](images/v9_v10_tflops.svg)

*bf16, both kernels with `llir+amdgcnas`, on one MI355X at its 1400 W power cap with Triton `gfx950-tutorial-v3.1`. Timed by graph replay of back-to-back dispatches over rotating cold input sets, with a 0.25 s warm-up and a 1 s window ([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)). Each point is the median of nine runs. The values are in [`scripts/plot_tflops_vs_k.py`](../../../../../scripts/plot_tflops_vs_k.py).*

- **Short launches gain most**: 20.2% at M = N = 4096, K = 512, and 13.6% at M = N = 8192. v10 saves a fixed amount of work per workgroup, so its lead shrinks as K grows. At K = 8192 it is 1% or less.
- **At M = N = 4096 the two parts need each other.** With the shorter epilogue alone, and v9's start halves, v10 would be no faster than v9 at K = 512, because the stores would still go to half of the memory channels at a time. At M = N = 8192 v9's start halves already reach all channels (§5), and the shorter epilogue alone brings +12.1%.
- **At K = 32768 v10 is 2.2% and 2.4% faster.** The shorter epilogue does not help there: on its own it changes the TFLOPS by −0.5% and −0.2%. The gain comes from the tile numbers in the start halves, which speed up the loads when a row of A is 64 KiB long (§5.2).

## 7. Summary

This version optimizes what happens outside the hot loop:

- **A shorter prologue** (§3): a magic number computed on the host replaces the division in the tile mapping.
- **A shorter epilogue** (§4): quadrant-major order, VGPR results for the last K step, B columns permuted so that C is stored straight from the MFMA registers, and write-through C stores. The epilogue has no AGPR copies, no LDS round trip and no end-of-kernel write-back.
- **C stores spread over the memory** (§5): the half of a tile that a workgroup starts with also depends on the tile number, so that the stores of all workgroups together reach all 128 memory channels.

The hot loop is unchanged from v8. At M = N = 4096 in bf16, v10 is 20.2% faster than v9 at K = 512, 10.3% at K = 1024 and 1.0% at K = 8192. It is the last and the fastest version of this series.

[^magic]: The host side is in [`MagicDivision.hpp`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/include/Tensile/MagicDivision.hpp#L11-L12). hipBLASLt's kernels use it in StreamK, for example, to find the tile that an iteration belongs to ([`StreamK.py`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/tensilelite/Components/StreamK.py#L797-L824)).

[^vectorwidth]: There it is the parameter `VectorWidthA` / `VectorWidthB`, the number of contiguous elements of C that one thread works on; 16 bytes per thread suits the stores ([`ValidParameters.py`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/tensilelite/Common/ValidParameters.py#L1084-L1096)). hipBLASLt picks the rows or columns when it reads the operand from LDS ([`LraTileAssignment.py`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/tensilelite/Components/LraTileAssignment.py#L1190-L1192)), v10 when it loads B from memory.
