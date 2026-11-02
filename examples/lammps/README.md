# LAMMPS (KOKKOS package, SYCL backend) with ParaS

LAMMPS runs on SYCL through its KOKKOS package with Kokkos' SYCL backend
(Kokkos 5.2.1, bundled in LAMMPS stable_30Sep2026_update1). Kokkos is
written for DPC++, so it is compiled through `parascc-kokkos`, which drops
the DPC++-only options and adds what the ParaS backend needs.

## Build (CPU backend, serial, no MPI)

```bash
export PATH=<paras-prefix>/bin:$PATH
git clone -b stable --depth 1 https://github.com/lammps/lammps.git
mkdir build-paras && cd build-paras
cmake ../lammps/cmake \
  -DCMAKE_CXX_COMPILER=<paras-src>/examples/lammps/parascc-kokkos \
  -DCMAKE_BUILD_TYPE=Release \
  -DPKG_KOKKOS=on -DKokkos_ENABLE_SYCL=on -DKokkos_ENABLE_SERIAL=on \
  -DKokkos_ENABLE_ONEDPL=OFF -DBUILD_MPI=off -DBUILD_OMP=off \
  -DPKG_MOLECULE=on -DPKG_KSPACE=off
make -j8 lmp
```

For a GPU, set the device before cmake (and keep it set for `make`):
`export PARAS_KK_DEVICE=cuda:sm_70` (V100) or `hip:gfx942` (MI300X).

## Run

```bash
cp ../lammps/bench/in.lj . && sed -i 's/^run.*/run 100/' in.lj
./lmp -k on g 1 -sf kk -in in.lj
```

Kokkos counts the SYCL device as a GPU, so use `-k on g 1` (`t 1` stops with
"GPU-enabled backend but no GPUs are requested") even on the CPU backend.

Step 100 must match `bench/log.15Jul25.lj.fixed.g++.1`:

```
   Step          Temp          E_pair         E_mol          TotEng         Press
         0   1.44          -6.7733681      0             -4.6134356     -5.0197073
       100   0.7574531     -5.7585055      0             -4.6223613      0.20726105
```

## What ParaS needed

- `sycl::ext::oneapi` (`sycl/ext_oneapi.hpp`): `experimental::printf`,
  `this_work_item::get_nd_item` / `get_sub_group` (and the older
  `experimental::this_nd_item` / `this_sub_group`), `sub_group_mask` with
  `group_ballot`, `group_local_memory_for_overwrite`;
  `queue::ext_oneapi_submit_barrier` (also on the rewritten queue);
  `backend::ext_oneapi_cuda / ext_oneapi_hip / ext_oneapi_level_zero`.
- Core: `multi_ptr<void>` to `multi_ptr<T>` conversion,
  `info::device::reference_count`, printing a `backend`, `<cassert>`.
- `__SYCL_DEVICE_ONLY__` in GPU device code (SYCL 2020 5.6). Kokkos selects
  its device code paths with it.
- CPU backend: `sycl/paras_kokkos_compat.hpp`. Kokkos decides host or device
  at compile time; a ParaS host kernel is host code, so the decision is
  made at run time instead (inside a kernel = on a host-pool thread).
  Without it the View access check aborts: "attempt to access inaccessible
  memory space".
