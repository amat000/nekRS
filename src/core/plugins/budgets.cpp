/*
       - Budget script for nekRS v26 (AM 29.05.2026)
	   - Statistics set up for up to 4 scalars
	   - TKE budget
	   - THF budget only set up for up to 4 scalar
       - No mapping of pressure mesh so PN-PN only
       - 3D only
*/

//////////NEW//////////

#include "nrs.hpp"
#include "nekInterfaceAdapter.hpp"
#include "budgets.hpp"
#include "platform.hpp"
#include "linAlg.hpp"
#include "iofldFactory.hpp"

// private members
namespace
{
static ogs_t* ogs;
static nrs_t* nrs;

//////////////OCCA FIELDS///////////////

// standard
static occa::memory o_U_avg, o_U2_avg;
static occa::memory o_u_cov, o_v_cov, o_w_cov;
static occa::memory o_uu_avg, o_vv_avg, o_ww_avg;
static occa::memory o_vx, o_vy, o_vz;
static occa::memory o_uS_avg, o_vS_avg, o_wS_avg;
static occa::memory o_P_avg, o_P2_avg;
static occa::memory o_S_avg, o_S2_avg;

// derivatives
static occa::memory o_dvx, o_dvy, o_dvz;

//-------- Scalar 0-3
static occa::memory o_s0, o_ds0;
static occa::memory o_s1, o_ds1;
static occa::memory o_s2, o_ds2;
static occa::memory o_s3, o_ds3;

// if higher-order
static occa::memory o_U3_avg, o_U4_avg;
static occa::memory o_P3_avg, o_P4_avg;
static occa::memory o_S3_avg, o_S4_avg;

// if TKE budget
static occa::memory o_dxu2_avg, o_dxv2_avg, o_dxw2_avg;
static occa::memory o_PdxU_avg, o_PU_avg;
static occa::memory o_u2U_avg, o_v2U_avg, o_w2U_avg;

// if THF budget
static occa::memory o_PS_avg;
static occa::memory o_dxuS_avg, o_dxvS_avg, o_dxwS_avg;
static occa::memory o_udxS_avg, o_vdxS_avg, o_wdxS_avg;
static occa::memory o_PdxS_avg;
static occa::memory o_Sdxu_avg, o_Sdxv_avg, o_Sdxw_avg;
static occa::memory o_UUS_avg, o_uvS_avg;
static occa::memory o_SSU_avg;  // used for TT budget
static occa::memory o_dSS_avg;  // used for TT budget

//////////OCCA KERNELS//////////

// standard
static occa::kernel EXKernel;
static occa::kernel EXXKernel;
static occa::kernel EXYsameKernel;
static occa::kernel EXYdiffKernel;

// if higher-order
static occa::kernel EXXXKernel;
static occa::kernel EXXXXKernel;

// if TKE/THF budget
static occa::kernel EXXYsameKernel;
static occa::kernel EXXYdiffKernel;
static occa::kernel EXYZsameKernel;

//////////OTHER//////////

static bool buildKernelCalled = 0;
static bool setupCalled = 0;

static int counter = 0;

static dfloat atime;
static dfloat timel;

static int outfldCounter = 0;

static std::unique_ptr<iofld> ra1, ra2, ra3, ra4, ra5, ra6, ra7;
static std::unique_ptr<iofld> rk1, rk2, rk3, rk4, rk5, rk6;
static std::unique_ptr<iofld> r10, r11, r12, r13, r14, r15, r16, r17, r18, r19;
static std::unique_ptr<iofld> r20, r21, r22, r23, r24, r25, r26, r27, r28, r29;
static std::unique_ptr<iofld> r30, r31, r32, r33, r34, r35, r36, r37, r38, r39;
static std::unique_ptr<iofld> r40, r41, r42, r43, r44, r45, r46, r47, r48, r49;

}

void budgets::buildKernel(occa::properties &kernelInfo)
{
  auto buildKernel = [&kernelInfo](const std::string &kernelName) {
    const auto path = getenv("NEKRS_KERNEL_DIR") + std::string("/core/plugins/");
    const auto fileName = path + "budgets.okl";
    const auto reqName = "budgets::";
    if (platform->options.compareArgs("REGISTER ONLY", "TRUE")) {
      platform->kernelRequests.add(reqName, fileName, kernelInfo);
      return occa::kernel();
    } else {
      return platform->kernelRequests.load(reqName, kernelName);
    }
  };	
  
  EXKernel       = buildKernel("EX");
  EXXKernel      = buildKernel("EXX");
  EXXXKernel     = buildKernel("EXXX");
  EXXXXKernel    = buildKernel("EXXXX");
  EXYsameKernel  = buildKernel("EXYsame");
  EXYdiffKernel  = buildKernel("EXYdiff");
  EXXYsameKernel = buildKernel("EXXYsame");
  EXXYdiffKernel = buildKernel("EXXYdiff");
  EXYZsameKernel = buildKernel("EXYZsame");
  
  buildKernelCalled = 1;
}

void budgets::reset()
{
  counter = 0;
  atime   = 0;
}

void budgets::EX (dlong N, dfloat a, dfloat b, int nflds, occa::memory o_x, occa::memory o_EX)
{
  EXKernel(N, nrs->fieldOffset, nflds, a, b, o_x, o_EX);
}

void budgets::EXX(dlong N, dfloat a, dfloat b, int nflds, occa::memory o_x, occa::memory o_EXX)
{
  EXXKernel(N, nrs->fieldOffset, nflds, a, b, o_x, o_EXX);
}

void budgets::EXXX(dlong N, dfloat a, dfloat b, int nflds, occa::memory o_x, occa::memory o_EXXX)
{
  EXXXKernel(N, nrs->fieldOffset, nflds, a, b, o_x, o_EXXX);
}

void budgets::EXXXX(dlong N, dfloat a, dfloat b, int nflds, occa::memory o_x, occa::memory o_EXXXX)
{
  EXXXXKernel(N, nrs->fieldOffset, nflds, a, b, o_x, o_EXXXX);
}

void budgets::EXYsame(dlong N,
              dfloat a,
              dfloat b,
              int nflds,
              occa::memory o_x,
              occa::memory o_y,
              occa::memory o_EXYsame)
{
  EXYsameKernel(N, nrs->fieldOffset, nflds, a, b, o_x, o_y, o_EXYsame);
}

void budgets::EXYdiff(dlong N,
              dfloat a,
              dfloat b,
              int nflds_x,
              int nflds_y,
              occa::memory o_x,
              occa::memory o_y,
              occa::memory o_EXYdiff)
{
  EXYdiffKernel(N, nrs->fieldOffset, nflds_x, nflds_y, a, b, o_x, o_y, o_EXYdiff);
}

void budgets::EXXYsame(dlong N,
              dfloat a,
              dfloat b,
              int nflds,
              occa::memory o_x,
              occa::memory o_y,
              occa::memory o_EXXYsame)
{
  EXXYsameKernel(N, nrs->fieldOffset, nflds, a, b, o_x, o_y, o_EXXYsame);
}

void budgets::EXXYdiff(dlong N,
              dfloat a,
              dfloat b,
              int nflds_x,
              int nflds_y,
              occa::memory o_x,
              occa::memory o_y,
              occa::memory o_EXXYdiff)
{
  EXXYdiffKernel(N, nrs->fieldOffset, nflds_x, nflds_y, a, b, o_x, o_y, o_EXXYdiff);
}

void budgets::EXYZsame(dlong N,
              dfloat a,
              dfloat b,
              int nflds_xy,
              int nflds_z,
              occa::memory o_x,
              occa::memory o_y,
              occa::memory o_z,
              occa::memory o_EXYZsame)
{
  EXYZsameKernel(N, nrs->fieldOffset, nflds_xy, nflds_z, a, b, o_x, o_y, o_z, o_EXYZsame);
}

void budgets::run(dfloat time, bool comp_TKEbudget, bool comp_THFbudget)
{

  if(!nrs->timeStepConverged) return;

  nekrsCheck(!setupCalled || !buildKernelCalled, MPI_COMM_SELF, EXIT_FAILURE,
         "%s\n", "called prior to budgets::setup()!");

  if(!counter) {
    atime = 0;
    timel = time;
  }
  counter++;

  const dfloat dtime = time - timel;
  atime += dtime;

  if(atime == 0 || dtime == 0) return;

  const dfloat b = dtime / atime;
  const dfloat a = 1 - b;

  mesh_t* mesh = nrs->meshV;
  const dlong N = mesh->Nelements * mesh->Np;

//////////BASELINE//////////

  // velocity
  EX (N, a, b, mesh->dim, nrs->fluid->o_U, o_U_avg);
  EXX(N, a, b, mesh->dim, nrs->fluid->o_U, o_U2_avg);
  EXXX (N, a, b, mesh->dim, nrs->fluid->o_U, o_U3_avg);
  EXXXX(N, a, b, mesh->dim, nrs->fluid->o_U, o_U4_avg);
  const dlong offset = nrs->fieldOffset;
  o_vx = nrs->fluid->o_U + 0 * offset;
  o_vy = nrs->fluid->o_U + 1 * offset;
  o_vz = nrs->fluid->o_U + 2 * offset;
  
  o_uu_avg = o_U2_avg + 0 * offset;
  o_vv_avg = o_U2_avg + 1 * offset;
  o_ww_avg = o_U2_avg + 2 * offset;

  o_u_cov.copyFrom(o_uu_avg, mesh->Nlocal, 0*offset);
  EXYsame(N, a, b, 1, o_vx, o_vy, o_u_cov + 1 * offset);
  EXYsame(N, a, b, 1, o_vx, o_vz, o_u_cov + 2 * offset);
  o_v_cov.copyFrom(o_u_cov + 1 * offset, mesh->Nlocal, 0*offset);
  o_v_cov.copyFrom(o_vv_avg, mesh->Nlocal, 1*offset);
  EXYsame(N, a, b, 1, o_vy, o_vz, o_v_cov + 2 * offset);
  o_w_cov.copyFrom(o_u_cov + 2 * offset, mesh->Nlocal, 0*offset);
  o_w_cov.copyFrom(o_v_cov + 2 * offset, mesh->Nlocal, 1*offset);
  o_w_cov.copyFrom(o_ww_avg, mesh->Nlocal, 2*offset);

  // pressure
  EX (N, a, b, 1, nrs->fluid->o_P, o_P_avg);
  EXX(N, a, b, 1, nrs->fluid->o_P, o_P2_avg);
  EXXX (N, a, b, 1, nrs->fluid->o_P, o_P3_avg);
  EXXXX(N, a, b, 1, nrs->fluid->o_P, o_P4_avg);
  // scalars
  if(nrs->Nscalar) {

    auto& scalar = nrs->scalar;
    const dlong N = scalar->mesh(0)->Nelements * scalar->mesh(0)->Np;
    EX (N, a, b, scalar->NSfields, scalar->o_S, o_S_avg);
    EXX(N, a, b, scalar->NSfields, scalar->o_S, o_S2_avg);
    EXXX (N, a, b, scalar->NSfields, scalar->o_S, o_S3_avg);
    EXXXX(N, a, b, scalar->NSfields, scalar->o_S, o_S4_avg);	
    EXYdiff(N, a, b, 1, scalar->NSfields, o_vx, scalar->o_S, o_uS_avg);
    EXYdiff(N, a, b, 1, scalar->NSfields, o_vy, scalar->o_S, o_vS_avg);
    EXYdiff(N, a, b, 1, scalar->NSfields, o_vz, scalar->o_S, o_wS_avg);
    EXYdiff(N, a, b, 1, scalar->NSfields, nrs->fluid->o_P, scalar->o_S, o_PS_avg);
  }


//////////TKE BUDGET//////////

  if(comp_TKEbudget) {

    const dlong N = mesh->Nelements * mesh->Np;

	o_dvx = opSEM::strongGrad(mesh, nrs->fluid->fieldOffset, o_vx, true);
	o_dvy = opSEM::strongGrad(mesh, nrs->fluid->fieldOffset, o_vy, true);
	o_dvz = opSEM::strongGrad(mesh, nrs->fluid->fieldOffset, o_vz, true);
	
    EXX(N, a, b, mesh->dim, o_dvx, o_dxu2_avg);
    EXX(N, a, b, mesh->dim, o_dvy, o_dxv2_avg);
    EXX(N, a, b, mesh->dim, o_dvz, o_dxw2_avg);

    EXXYsame(N, a, b, 1, o_vx, o_vy, o_u2U_avg + 0 * offset);
    EXXYsame(N, a, b, 1, o_vx, o_vz, o_u2U_avg + 1 * offset);
    o_u2U_avg.copyFrom(o_U_avg + 0 * offset, mesh->Nlocal, 2*offset);
    EXXYsame(N, a, b, 1, o_vy, o_vx, o_v2U_avg + 0 * offset);
    EXXYsame(N, a, b, 1, o_vy, o_vz, o_v2U_avg + 1 * offset);
    o_v2U_avg.copyFrom(o_U_avg + 1 * offset, mesh->Nlocal, 2*offset);
    EXXYsame(N, a, b, 1, o_vz, o_vx, o_w2U_avg + 0 * offset);
    EXXYsame(N, a, b, 1, o_vz, o_vy, o_w2U_avg + 1 * offset);
    o_w2U_avg.copyFrom(o_U_avg + 2 * offset, mesh->Nlocal, 2*offset);

    EXYsame(N, a, b, 1, nrs->fluid->o_P, o_dvx + 0 * offset, o_PdxU_avg + 0 * offset);
    EXYsame(N, a, b, 1, nrs->fluid->o_P, o_dvy + 1 * offset, o_PdxU_avg + 1 * offset);
    EXYsame(N, a, b, 1, nrs->fluid->o_P, o_dvz + 2 * offset, o_PdxU_avg + 2 * offset);

    EXYdiff(N, a, b, mesh->dim, 1, nrs->fluid->o_U, nrs->fluid->o_P, o_PU_avg);
   }

//////////THF BUDGET//////////

  if(comp_THFbudget) {

    auto &scalar = nrs->scalar;
    const dlong N = mesh->Nelements * mesh->Np;
	int is = 0;

    EXYdiff(N, a, b, mesh->dim, scalar->NSfields, o_dvx, scalar->o_S, o_Sdxu_avg);
    EXYdiff(N, a, b, mesh->dim, scalar->NSfields, o_dvy, scalar->o_S, o_Sdxv_avg);
    EXYdiff(N, a, b, mesh->dim, scalar->NSfields, o_dvz, scalar->o_S, o_Sdxw_avg);
	
    EXXYdiff(N, a, b, mesh->dim, scalar->NSfields, nrs->fluid->o_U, scalar->o_S, o_UUS_avg);

//-------- Scalar 0
    is = 0;
    o_s0 = scalar->o_S + is * offset;
	o_ds0 = opSEM::strongGrad(mesh, nrs->fluid->fieldOffset, o_s0, true);
	
    EXYsame(N, a, b, mesh->dim, o_dvx, o_ds0, o_dxuS_avg + is * mesh->dim * offset);
    EXYsame(N, a, b, mesh->dim, o_dvy, o_ds0, o_dxvS_avg + is * mesh->dim * offset);
    EXYsame(N, a, b, mesh->dim, o_dvz, o_ds0, o_dxwS_avg + is * mesh->dim * offset);


    EXYdiff(N, a, b, mesh->dim, 1, o_ds0, o_vx, o_udxS_avg + is * mesh->dim * offset);
    EXYdiff(N, a, b, mesh->dim, 1, o_ds0, o_vy, o_vdxS_avg + is * mesh->dim * offset);
    EXYdiff(N, a, b, mesh->dim, 1, o_ds0, o_vz, o_wdxS_avg + is * mesh->dim * offset);

    EXYdiff(N, a, b, mesh->dim, 1, o_ds0, nrs->fluid->o_P, o_PdxS_avg + is * mesh->dim * offset);

    EXXYdiff(N, a, b, 1, mesh->dim, o_s0, nrs->fluid->o_U, o_SSU_avg + is * mesh->dim * offset); // used for TT budget
    EXX(N, a, b, mesh->dim, o_ds0, o_dSS_avg + is * mesh->dim * offset);  // used for TT budget

    EXYZsame(N, a, b, 1, 1, o_vx, o_vy, o_s0, o_uvS_avg + (is*3+0) * offset);
    EXYZsame(N, a, b, 1, 1, o_vy, o_vz, o_s0, o_uvS_avg + (is*3+1) * offset);
    EXYZsame(N, a, b, 1, 1, o_vx, o_vz, o_s0, o_uvS_avg + (is*3+2) * offset);

//-------- Scalar 1
    if(nrs->Nscalar > 1) {
      is = 1;
      o_s1 = scalar->o_S + is * offset;
      o_ds1 = opSEM::strongGrad(mesh, nrs->fluid->fieldOffset, o_s1, true);

      EXYsame(N, a, b, mesh->dim, o_dvx, o_ds1, o_dxuS_avg + is * mesh->dim * offset);
      EXYsame(N, a, b, mesh->dim, o_dvy, o_ds1, o_dxvS_avg + is * mesh->dim * offset);
      EXYsame(N, a, b, mesh->dim, o_dvz, o_ds1, o_dxwS_avg + is * mesh->dim * offset);

      EXYdiff(N, a, b, mesh->dim, 1, o_ds1, o_vx, o_udxS_avg + is * mesh->dim * offset);
      EXYdiff(N, a, b, mesh->dim, 1, o_ds1, o_vy, o_vdxS_avg + is * mesh->dim * offset);
      EXYdiff(N, a, b, mesh->dim, 1, o_ds1, o_vz, o_wdxS_avg + is * mesh->dim * offset);

      EXYdiff(N, a, b, mesh->dim, 1, o_ds1, nrs->fluid->o_P, o_PdxS_avg + is * mesh->dim * offset);

      EXXYdiff(N, a, b, 1, mesh->dim, o_s1, nrs->fluid->o_U, o_SSU_avg + is * mesh->dim * offset); // used for TT budget
      EXX(N, a, b, mesh->dim, o_ds1, o_dSS_avg + is * mesh->dim * offset);  // used for TT budget

      EXYZsame(N, a, b, 1, 1, o_vx, o_vy, o_s1, o_uvS_avg + (is*3+0) * offset);
      EXYZsame(N, a, b, 1, 1, o_vy, o_vz, o_s1, o_uvS_avg + (is*3+1) * offset);
      EXYZsame(N, a, b, 1, 1, o_vx, o_vz, o_s1, o_uvS_avg + (is*3+2) * offset);
    }

//-------- Scalar 3
    if(nrs->Nscalar > 2) {
      is = 2;
      o_s2 = scalar->o_S + is * offset;
	  o_ds2 = opSEM::strongGrad(mesh, nrs->fluid->fieldOffset, o_s2, true);

      EXYsame(N, a, b, mesh->dim, o_dvx, o_ds2, o_dxuS_avg + is * mesh->dim * offset);
      EXYsame(N, a, b, mesh->dim, o_dvy, o_ds2, o_dxvS_avg + is * mesh->dim * offset);
      EXYsame(N, a, b, mesh->dim, o_dvz, o_ds2, o_dxwS_avg + is * mesh->dim * offset);

      EXYdiff(N, a, b, mesh->dim, 1, o_ds2, o_vx, o_udxS_avg + is * mesh->dim * offset);
      EXYdiff(N, a, b, mesh->dim, 1, o_ds2, o_vy, o_vdxS_avg + is * mesh->dim * offset);
      EXYdiff(N, a, b, mesh->dim, 1, o_ds2, o_vz, o_wdxS_avg + is * mesh->dim * offset);

      EXYdiff(N, a, b, mesh->dim, 1, o_ds2, nrs->fluid->o_P, o_PdxS_avg + is * mesh->dim * offset);

      EXXYdiff(N, a, b, 1, mesh->dim, o_s2, nrs->fluid->o_U, o_SSU_avg + is * mesh->dim * offset); // used for TT budget
      EXX(N, a, b, mesh->dim, o_ds2, o_dSS_avg + is * mesh->dim * offset);  // used for TT budget

      EXYZsame(N, a, b, 1, 1, o_vx, o_vy, o_s2, o_uvS_avg + (is*3+0) * offset);
      EXYZsame(N, a, b, 1, 1, o_vy, o_vz, o_s2, o_uvS_avg + (is*3+1) * offset);
      EXYZsame(N, a, b, 1, 1, o_vx, o_vz, o_s2, o_uvS_avg + (is*3+2) * offset);
    }

//-------- Scalar 4
    if(nrs->Nscalar > 3) {
      is = 3;
      o_s3 = scalar->o_S + 1 * offset;
	  o_ds3 = opSEM::strongGrad(mesh, nrs->fluid->fieldOffset, o_s3, true);

      EXYsame(N, a, b, mesh->dim, o_dvx, o_ds3, o_dxuS_avg + is * mesh->dim * offset);
      EXYsame(N, a, b, mesh->dim, o_dvy, o_ds3, o_dxvS_avg + is * mesh->dim * offset);
      EXYsame(N, a, b, mesh->dim, o_dvz, o_ds3, o_dxwS_avg + is * mesh->dim * offset);

      EXYdiff(N, a, b, mesh->dim, 1, o_ds3, o_vx, o_udxS_avg + is * mesh->dim * offset);
      EXYdiff(N, a, b, mesh->dim, 1, o_ds3, o_vy, o_vdxS_avg + is * mesh->dim * offset);
      EXYdiff(N, a, b, mesh->dim, 1, o_ds3, o_vz, o_wdxS_avg + is * mesh->dim * offset);

      EXYdiff(N, a, b, mesh->dim, 1, o_ds3, nrs->fluid->o_P, o_PdxS_avg + is * mesh->dim * offset);

      EXXYdiff(N, a, b, 1, mesh->dim, o_s3, nrs->fluid->o_U, o_SSU_avg + is * mesh->dim * offset); // used for TT budget
      EXX(N, a, b, mesh->dim, o_ds3, o_dSS_avg + is * mesh->dim * offset);  // used for TT budget

      EXYZsame(N, a, b, 1, 1, o_vx, o_vy, o_s3, o_uvS_avg + (is*3+0) * offset);
      EXYZsame(N, a, b, 1, 1, o_vy, o_vz, o_s3, o_uvS_avg + (is*3+1) * offset);
      EXYZsame(N, a, b, 1, 1, o_vx, o_vz, o_s3, o_uvS_avg + (is*3+2) * offset);
    }

	if(nrs->Nscalar > 4) {
        nekrsCheck(1, MPI_COMM_SELF, EXIT_FAILURE,
            "%s\n", "Number of scalars more than 4(max in budgets.cpp)! ");		
    }
  } 

  timel = time;
}

void budgets::setup(nrs_t* nrs_, int FP64, bool comp_TKEbudget, bool comp_THFbudget)
{
  nekrsCheck(!buildKernelCalled, MPI_COMM_SELF, EXIT_FAILURE,
         "%s\n", "called prior budgets::buildKernel()!");
  nrs = nrs_;
  mesh_t* mesh = nrs->meshV;
  
  if(setupCalled) return;

  o_U_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
  o_U2_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
  o_U3_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
  o_U4_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
  platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_U_avg);
  platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_U2_avg);
  platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_U3_avg);
  platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_U4_avg);

  o_u_cov = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
  o_v_cov = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
  o_w_cov = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
  platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_u_cov);
  platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_v_cov);
  platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_w_cov);
  o_vx = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_vy = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_vz = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_uu_avg = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_vv_avg = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_ww_avg = platform->device.malloc<dfloat>(nrs->fieldOffset);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_vx);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_vy);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_vz);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_uu_avg);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_vv_avg);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_ww_avg);

  o_P_avg = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_P3_avg = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_P4_avg = platform->device.malloc<dfloat>(nrs->fieldOffset);
  o_P2_avg = platform->device.malloc<dfloat>(nrs->fieldOffset);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_P_avg);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_P2_avg);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_P3_avg);
  platform->linAlg->fill(nrs->fieldOffset, 0.0, o_P4_avg);

  if(nrs->Nscalar) {
    auto &scalar = nrs->scalar;
    o_S_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    o_S2_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    o_S3_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    o_S4_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    o_uS_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    o_vS_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    o_wS_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    o_PS_avg = platform->device.malloc<dfloat>(scalar->fieldOffsetSum);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_S_avg);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_S2_avg);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_S3_avg);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_S4_avg);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_uS_avg);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_vS_avg);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_wS_avg);
    platform->linAlg->fill(scalar->fieldOffsetSum, 0.0, o_PS_avg);
  }

   {         //ra1
	std::vector<occa::memory> o_iofldU, o_iofldP;
    ra1 = iofldFactory::create("nek");
    ra1->open(mesh, iofld::mode::write, "ra1");
	if(FP64>0) ra1->writeAttribute("precision", "64");
    ra1->addVariable("time", atime);
    o_iofldU.push_back(o_U_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    ra1->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
    ra1->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      ra1->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {         //ra2
	std::vector<occa::memory> o_iofldU, o_iofldP;
    ra2 = iofldFactory::create("nek");
    ra2->open(mesh, iofld::mode::write, "ra2");
    if(FP64>0) ra2->writeAttribute("precision", "64");
    ra2->addVariable("time", atime);
    o_iofldU.push_back(o_U2_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U2_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U2_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    ra2->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P2_avg.slice(0, mesh->Nlocal));
    ra2->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S2_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      ra2->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {         //ra3
	std::vector<occa::memory> o_iofldU, o_iofldP;
    ra3 = iofldFactory::create("nek");
    ra3->open(mesh, iofld::mode::write, "ra3");
    if(FP64>0) ra3->writeAttribute("precision", "64");
    ra3->addVariable("time", atime);
    o_iofldU.push_back(o_U3_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U3_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U3_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    ra3->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P3_avg.slice(0, mesh->Nlocal));
    ra3->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S3_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      ra3->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {         //ra4
	std::vector<occa::memory> o_iofldU, o_iofldP;
    ra4 = iofldFactory::create("nek");
    ra4->open(mesh, iofld::mode::write, "ra4");
    if(FP64>0) ra4->writeAttribute("precision", "64");
    ra4->addVariable("time", atime);
    o_iofldU.push_back(o_U4_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U4_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_U4_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    ra4->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P4_avg.slice(0, mesh->Nlocal));
    ra4->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S4_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      ra4->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {         //ra5
	std::vector<occa::memory> o_iofldU, o_iofldP;
    ra5 = iofldFactory::create("nek");
    ra5->open(mesh, iofld::mode::write, "ra5");
    if(FP64>0) ra5->writeAttribute("precision", "64");
    ra5->addVariable("time", atime);
    o_iofldU.push_back(o_u_cov.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_u_cov.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_u_cov.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    ra5->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
    ra5->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_uS_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      ra5->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {         //ra6
	std::vector<occa::memory> o_iofldU, o_iofldP;
    ra6 = iofldFactory::create("nek");
    ra6->open(mesh, iofld::mode::write, "ra6");
    if(FP64>0) ra6->writeAttribute("precision", "64");
    ra6->addVariable("time", atime);
    o_iofldU.push_back(o_v_cov.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_v_cov.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_v_cov.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    ra6->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
    ra6->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_vS_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      ra6->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {         //ra7
	std::vector<occa::memory> o_iofldU, o_iofldP;
    ra7 = iofldFactory::create("nek");
    ra7->open(mesh, iofld::mode::write, "ra7");
    if(FP64>0) ra7->writeAttribute("precision", "64");
    ra7->addVariable("time", atime);
    o_iofldU.push_back(o_w_cov.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_w_cov.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_w_cov.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    ra7->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
    ra7->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_wS_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      ra7->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }

  if(comp_TKEbudget || comp_THFbudget) {
    o_dvx = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_dvy = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_dvz = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_dvx);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_dvy);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_dvz);
  }

  if(comp_TKEbudget) {
 
    o_dxu2_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_dxv2_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_dxw2_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_PdxU_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_u2U_avg  = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_v2U_avg  = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    o_w2U_avg  = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_dxu2_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_dxv2_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_dxw2_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_PdxU_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_u2U_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_v2U_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_w2U_avg);

    o_PU_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_PU_avg);

   {    //rk1
    std::vector<occa::memory> o_iofldU, o_iofldP;
    rk1 = iofldFactory::create("nek");
    rk1->open(mesh, iofld::mode::write, "rk1");
    if(FP64>0) rk1->writeAttribute("precision", "64");
    rk1->addVariable("time", atime);
    o_iofldU.push_back(o_dxu2_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxu2_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxu2_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk1->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_PdxU_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    rk1->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      rk1->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //rk2
    std::vector<occa::memory> o_iofldU, o_iofldP;
    rk2 = iofldFactory::create("nek");
    rk2->open(mesh, iofld::mode::write, "rk2");
    if(FP64>0) rk2->writeAttribute("precision", "64");
    rk2->addVariable("time", atime);
    o_iofldU.push_back(o_dxv2_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxv2_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxv2_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk2->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_PdxU_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    rk2->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      rk2->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //rk3
    std::vector<occa::memory> o_iofldU, o_iofldP;
    rk3 = iofldFactory::create("nek");
    rk3->open(mesh, iofld::mode::write, "rk3");
    if(FP64>0) rk3->writeAttribute("precision", "64");
    rk3->addVariable("time", atime);
    o_iofldU.push_back(o_dxw2_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxw2_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxw2_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk3->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_PdxU_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk3->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      rk3->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //rk4
    std::vector<occa::memory> o_iofldU, o_iofldP;
    rk4 = iofldFactory::create("nek");
    rk4->open(mesh, iofld::mode::write, "rk4");
    if(FP64>0) rk4->writeAttribute("precision", "64");
    rk4->addVariable("time", atime);
    o_iofldU.push_back(o_u2U_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_u2U_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_u2U_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk4->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_PU_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    rk4->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      rk4->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //rk5
    std::vector<occa::memory> o_iofldU, o_iofldP;
    rk5 = iofldFactory::create("nek");
    rk5->open(mesh, iofld::mode::write, "rk5");
    if(FP64>0) rk5->writeAttribute("precision", "64");
    rk5->addVariable("time", atime);
    o_iofldU.push_back(o_v2U_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_v2U_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_v2U_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk5->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_PU_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    rk5->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      rk5->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //rk6
    std::vector<occa::memory> o_iofldU, o_iofldP;
    rk6 = iofldFactory::create("nek");
    rk6->open(mesh, iofld::mode::write, "rk6");
    if(FP64>0) rk6->writeAttribute("precision", "64");
    rk6->addVariable("time", atime);
    o_iofldU.push_back(o_w2U_avg.slice(0 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_w2U_avg.slice(1 * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_w2U_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk6->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_PU_avg.slice(2 * nrs->fieldOffset, mesh->Nlocal));
    rk6->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      rk6->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }

  }

  if(comp_THFbudget) {

    auto &scalar = nrs->scalar;

//-------- Scalar 0
    o_s0 = platform->device.malloc<dfloat>(nrs->fieldOffset);
    o_ds0 = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
    platform->linAlg->fill(nrs->fieldOffset, 0.0, o_s0);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_ds0);
    if(nrs->Nscalar > 1) {
      o_s1 = platform->device.malloc<dfloat>(nrs->fieldOffset);
      o_ds1 = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
      platform->linAlg->fill(nrs->fieldOffset, 0.0, o_s1);
      platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_ds1);
	}
    if(nrs->Nscalar > 2) {
      o_s2 = platform->device.malloc<dfloat>(nrs->fieldOffset);
      o_ds2 = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
      platform->linAlg->fill(nrs->fieldOffset, 0.0, o_s2);
      platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_ds2);
    }
    if(nrs->Nscalar > 3) {
      o_s3 = platform->device.malloc<dfloat>(nrs->fieldOffset);
      o_ds3 = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim);
      platform->linAlg->fill(nrs->fieldOffset, 0.0, o_s3);
      platform->linAlg->fill(nrs->fieldOffset * mesh->dim, 0.0, o_ds3);
    }
    
    o_dxuS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_dxvS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_dxwS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_Sdxu_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_Sdxv_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_Sdxw_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_udxS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_vdxS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_wdxS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_dxuS_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_dxvS_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_dxwS_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_Sdxu_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_Sdxv_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_Sdxw_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_udxS_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_vdxS_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_wdxS_avg);

    o_UUS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_uvS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    o_SSU_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);  // used for TT budget
    o_dSS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);  // used for TT budget
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_UUS_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_uvS_avg);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_SSU_avg);  // used for TT budget
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_dSS_avg);  // used for TT budget

    o_PdxS_avg = platform->device.malloc<dfloat>(nrs->fieldOffset * mesh->dim * scalar->NSfields);
    platform->linAlg->fill(nrs->fieldOffset * mesh->dim * scalar->NSfields, 0.0, o_PdxS_avg);

//-------- Scalar 0
    int dimn = mesh->dim;
	int is = 0;
   {    //r10
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r10 = iofldFactory::create("nek");
    r10->open(mesh, iofld::mode::write, "r10");
    if(FP64>0) r10->writeAttribute("precision", "64");
    r10->addVariable("time", atime);
    o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r10->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    r10->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      r10->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r11
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r11 = iofldFactory::create("nek");
    r11->open(mesh, iofld::mode::write, "r11");
    if(FP64>0) r11->writeAttribute("precision", "64");
    r11->addVariable("time", atime);
    o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r11->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    r11->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      r11->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r12
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r12 = iofldFactory::create("nek");
    r12->open(mesh, iofld::mode::write, "r12");
    if(FP64>0) r12->writeAttribute("precision", "64");
    r12->addVariable("time", atime);
    o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r12->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    r12->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      r12->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r13
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r13 = iofldFactory::create("nek");
    r13->open(mesh, iofld::mode::write, "r13");
    if(FP64>0) r13->writeAttribute("precision", "64");
    r13->addVariable("time", atime);
    o_iofldU.push_back(o_udxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_udxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_udxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r13->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    r13->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      r13->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r14
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r14 = iofldFactory::create("nek");
    r14->open(mesh, iofld::mode::write, "r14");
    if(FP64>0) r14->writeAttribute("precision", "64");
    r14->addVariable("time", atime);
    o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r14->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    r14->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      r14->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r15
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r15 = iofldFactory::create("nek");
    r15->open(mesh, iofld::mode::write, "r15");
    if(FP64>0) r15->writeAttribute("precision", "64");
    r15->addVariable("time", atime);
    o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r15->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    r15->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      r15->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r16
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r16 = iofldFactory::create("nek");
    r16->open(mesh, iofld::mode::write, "r16");
    if(FP64>0) r16->writeAttribute("precision", "64");
    r16->addVariable("time", atime);
    o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r16->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r16->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
      r16->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r17
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r17 = iofldFactory::create("nek");
    r17->open(mesh, iofld::mode::write, "r17");
    if(FP64>0) r17->writeAttribute("precision", "64");
    r17->addVariable("time", atime);
    o_iofldU.push_back(o_UUS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_UUS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_UUS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r17->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r17->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
//      o_iofldS.push_back(o_dSS_avg.slice((i*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r17->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r18
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r18 = iofldFactory::create("nek");
    r18->open(mesh, iofld::mode::write, "r18");
    if(FP64>0) r18->writeAttribute("precision", "64");
    r18->addVariable("time", atime);
    o_iofldU.push_back(o_uvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_uvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_uvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r18->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r18->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
//      o_iofldS.push_back(o_dSS_avg.slice((i*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r18->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }
   {    //r19 ------------ used for TT budget
    std::vector<occa::memory> o_iofldU, o_iofldP;
    r19 = iofldFactory::create("nek");
    r19->open(mesh, iofld::mode::write, "r19");
    if(FP64>0) r19->writeAttribute("precision", "64");
    r19->addVariable("time", atime);
    o_iofldU.push_back(o_SSU_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_SSU_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
    o_iofldU.push_back(o_SSU_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
    r19->addVariable("velocity", o_iofldU);
    o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
    r19->addVariable("pressure", o_iofldP);
    for (int i = 0; i < nrs->Nscalar; i++) {
      std::vector<occa::memory> o_iofldS;
	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
//      o_iofldS.push_back(o_dSS_avg.slice((i*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r19->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
    }
   }

    if(nrs->Nscalar > 1) {
     is = 1;
     {    //r20
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r20 = iofldFactory::create("nek");
      r20->open(mesh, iofld::mode::write, "r20");
      if(FP64>0) r20->writeAttribute("precision", "64");
      r20->addVariable("time", atime);
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r20->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r20->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r20->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }

     {    //r21
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r21 = iofldFactory::create("nek");
      r21->open(mesh, iofld::mode::write, "r21");
      if(FP64>0) r21->writeAttribute("precision", "64");
      r21->addVariable("time", atime);
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r21->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r21->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r21->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }

     {    //r22
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r22 = iofldFactory::create("nek");
      r22->open(mesh, iofld::mode::write, "r22");
      if(FP64>0) r22->writeAttribute("precision", "64");
      r22->addVariable("time", atime);
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r22->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r22->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r22->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r23
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r23 = iofldFactory::create("nek");
      r23->open(mesh, iofld::mode::write, "r23");
      if(FP64>0) r23->writeAttribute("precision", "64");
      r23->addVariable("time", atime);
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r23->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r23->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r23->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r24
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r24 = iofldFactory::create("nek");
      r24->open(mesh, iofld::mode::write, "r24");
      if(FP64>0) r24->writeAttribute("precision", "64");
      r24->addVariable("time", atime);
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r24->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r24->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r24->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r25
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r25 = iofldFactory::create("nek");
      r25->open(mesh, iofld::mode::write, "r25");
      if(FP64>0) r25->writeAttribute("precision", "64");
      r25->addVariable("time", atime);
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r25->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r25->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r25->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r26
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r26 = iofldFactory::create("nek");
      r26->open(mesh, iofld::mode::write, "r26");
      if(FP64>0) r26->writeAttribute("precision", "64");
      r26->addVariable("time", atime);
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r26->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r26->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r26->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r27
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r27 = iofldFactory::create("nek");
      r27->open(mesh, iofld::mode::write, "r27");
      if(FP64>0) r27->writeAttribute("precision", "64");
      r27->addVariable("time", atime);
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r27->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r27->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r27->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r28
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r28 = iofldFactory::create("nek");
      r28->open(mesh, iofld::mode::write, "r28");
      if(FP64>0) r28->writeAttribute("precision", "64");
      r28->addVariable("time", atime);
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r28->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r28->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r28->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r29 ------------ used for TT budget
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r29 = iofldFactory::create("nek");
      r29->open(mesh, iofld::mode::write, "r29");
      if(FP64>0) r29->writeAttribute("precision", "64");
      r29->addVariable("time", atime);
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r29->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
      r29->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r29->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
    }
	
    if(nrs->Nscalar > 2) {
     is = 2;
     {    //r30
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r30 = iofldFactory::create("nek");
      r30->open(mesh, iofld::mode::write, "r30");
      if(FP64>0) r30->writeAttribute("precision", "64");
      r30->addVariable("time", atime);
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r30->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r30->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r30->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r31
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r31 = iofldFactory::create("nek");
      r31->open(mesh, iofld::mode::write, "r31");
      if(FP64>0) r31->writeAttribute("precision", "64");
      r31->addVariable("time", atime);
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r31->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r31->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r31->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r32
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r32 = iofldFactory::create("nek");
      r32->open(mesh, iofld::mode::write, "r32");
      if(FP64>0) r32->writeAttribute("precision", "64");
      r32->addVariable("time", atime);
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r32->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r32->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r32->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r33
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r33 = iofldFactory::create("nek");
      r33->open(mesh, iofld::mode::write, "r33");
      if(FP64>0) r33->writeAttribute("precision", "64");
      r33->addVariable("time", atime);
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r33->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r33->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r33->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r34
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r34 = iofldFactory::create("nek");
      r34->open(mesh, iofld::mode::write, "r34");
      if(FP64>0) r34->writeAttribute("precision", "64");
      r34->addVariable("time", atime);
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r34->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r34->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r34->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r35
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r35 = iofldFactory::create("nek");
      r35->open(mesh, iofld::mode::write, "r35");
      if(FP64>0) r35->writeAttribute("precision", "64");
      r35->addVariable("time", atime);
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r35->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r35->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r35->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r36
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r36 = iofldFactory::create("nek");
      r36->open(mesh, iofld::mode::write, "r36");
      if(FP64>0) r36->writeAttribute("precision", "64");
      r36->addVariable("time", atime);
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r36->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r36->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r36->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r37
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r37 = iofldFactory::create("nek");
      r37->open(mesh, iofld::mode::write, "r37");
      if(FP64>0) r37->writeAttribute("precision", "64");
      r37->addVariable("time", atime);
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r37->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r37->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r37->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r38
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r38 = iofldFactory::create("nek");
      r38->open(mesh, iofld::mode::write, "r38");
      if(FP64>0) r38->writeAttribute("precision", "64");
      r38->addVariable("time", atime);
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r38->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r38->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r38->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r39 ------------ used for TT budget
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r39 = iofldFactory::create("nek");
      r39->open(mesh, iofld::mode::write, "r39");
      if(FP64>0) r39->writeAttribute("precision", "64");
      r39->addVariable("time", atime);
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r39->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
      r39->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r39->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
    }

    if(nrs->Nscalar > 3) {
     is = 3;
     {    //r40
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r40 = iofldFactory::create("nek");
      r40->open(mesh, iofld::mode::write, "r40");
      if(FP64>0) r40->writeAttribute("precision", "64");
      r40->addVariable("time", atime);
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxuS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r40->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r40->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r40->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r41
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r41 = iofldFactory::create("nek");
      r41->open(mesh, iofld::mode::write, "r41");
      if(FP64>0) r41->writeAttribute("precision", "64");
      r41->addVariable("time", atime);
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r41->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r41->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r41->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r42
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r42 = iofldFactory::create("nek");
      r42->open(mesh, iofld::mode::write, "r42");
      if(FP64>0) r42->writeAttribute("precision", "64");
      r42->addVariable("time", atime);
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_dxwS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r42->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      r42->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r42->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r43
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r43 = iofldFactory::create("nek");
      r43->open(mesh, iofld::mode::write, "r43");
      if(FP64>0) r43->writeAttribute("precision", "64");
      r43->addVariable("time", atime);
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_udxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r43->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r43->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r43->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r44
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r44 = iofldFactory::create("nek");
      r44->open(mesh, iofld::mode::write, "r44");
      if(FP64>0) r44->writeAttribute("precision", "64");
      r44->addVariable("time", atime);
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_vdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r44->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r44->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r44->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r45
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r45 = iofldFactory::create("nek");
      r45->open(mesh, iofld::mode::write, "r45");
      if(FP64>0) r45->writeAttribute("precision", "64");
      r45->addVariable("time", atime);
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_wdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r45->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      r45->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r45->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r46
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r46 = iofldFactory::create("nek");
      r46->open(mesh, iofld::mode::write, "r46");
      if(FP64>0) r46->writeAttribute("precision", "64");
      r46->addVariable("time", atime);
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_PdxS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r46->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxu_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r46->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r46->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r47
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r47 = iofldFactory::create("nek");
      r47->open(mesh, iofld::mode::write, "r47");
      if(FP64>0) r47->writeAttribute("precision", "64");
      r47->addVariable("time", atime);
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_UUS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r47->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxv_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r47->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r47->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r48
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r48 = iofldFactory::create("nek");
      r48->open(mesh, iofld::mode::write, "r48");
      if(FP64>0) r48->writeAttribute("precision", "64");
      r48->addVariable("time", atime);
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_uvS_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r48->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_Sdxw_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r48->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r48->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
     {    //r49 ------------ used for TT budget
      std::vector<occa::memory> o_iofldU, o_iofldP;
      r49 = iofldFactory::create("nek");
      r49->open(mesh, iofld::mode::write, "r49");
      if(FP64>0) r49->writeAttribute("precision", "64");
      r49->addVariable("time", atime);
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+0) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+1) * nrs->fieldOffset, mesh->Nlocal));
      o_iofldU.push_back(o_SSU_avg.slice((is*dimn+2) * nrs->fieldOffset, mesh->Nlocal));
      r49->addVariable("velocity", o_iofldU);
      o_iofldP.push_back(o_P_avg.slice(0, mesh->Nlocal));
      r49->addVariable("pressure", o_iofldP);
      for (int i = 0; i < nrs->Nscalar; i++) {
        std::vector<occa::memory> o_iofldS;
    	  o_iofldS.push_back(o_S_avg.slice(i * nrs->fieldOffset, mesh->Nlocal));
        r49->addVariable("scalar" + scalarDigitStr(i), o_iofldS);
      }
     }
    }
  }

  setupCalled = 1;
}

void budgets::outfld(bool comp_TKEbudget, bool comp_THFbudget)
{
  if(!nrs->timeStepConverged) return;

  auto &scalar = nrs->scalar;
  mesh_t* mesh = nrs->meshV;

  ra1->process();
  ra2->process();
  ra3->process();
  ra4->process();
  ra5->process();
  ra6->process();
  ra7->process();

  if (comp_TKEbudget) {
    rk1->process();
    rk2->process();
    rk3->process();
    rk4->process();
    rk5->process();
    rk6->process();
  } // if comp_TKEbudget

  if (comp_THFbudget) {
    r10->process();
    r11->process();
    r12->process();
    r13->process();
    r14->process();
    r15->process();
    r16->process();
    r17->process();
    r18->process();
    r19->process();

	if(nrs->Nscalar > 1) {
      r20->process();
      r21->process();
      r22->process();
      r23->process();
      r24->process();
      r25->process();
      r26->process();
      r27->process();
      r28->process();
      r29->process();
    }
	if(nrs->Nscalar > 2) {
      r30->process();
      r31->process();
      r32->process();
      r33->process();
      r34->process();
      r35->process();
      r36->process();
      r37->process();
      r38->process();
      r39->process();
    }
	if(nrs->Nscalar > 3) {
      r40->process();
      r41->process();
      r42->process();
      r43->process();
      r44->process();
      r45->process();
      r46->process();
      r47->process();
      r48->process();
      r49->process();
    }
	
  } // if comp_THFbudget

  atime = 0;
  outfldCounter++;
}

void budgets::close(bool comp_TKEbudget, bool comp_THFbudget)
{
  ra1->close();
  ra2->close();
  ra3->close();
  ra4->close();
  ra5->close();
  ra6->close();
  ra7->close();
  
  if (comp_TKEbudget) {
    rk1->close();
    rk2->close();
    rk3->close();
    rk4->close();
    rk5->close();
    rk6->close();
  }

  if (comp_THFbudget) {
    r10->close();
    r11->close();
    r12->close();
    r13->close();
    r14->close();
    r15->close();
    r16->close();
    r17->close();
    r18->close();
    r19->close();
	if(nrs->Nscalar > 1) {
      r20->close();
      r21->close();
      r22->close();
      r23->close();
      r24->close();
      r25->close();
      r26->close();
      r27->close();
      r28->close();
      r29->close();
    }
	if(nrs->Nscalar > 2) {
      r30->close();
      r31->close();
      r32->close();
      r33->close();
      r34->close();
      r35->close();
      r36->close();
      r37->close();
      r38->close();
      r39->close();
    }
	if(nrs->Nscalar > 3) {
      r40->close();
      r41->close();
      r42->close();
      r43->close();
      r44->close();
      r45->close();
      r46->close();
      r47->close();
      r48->close();
      r49->close();
    }
  }
}
