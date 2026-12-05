// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <pup.h>
#include <string>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/BoundaryConditions/Type.hpp"
#include "Evolution/Systems/Ccz4/BoundaryConditions/BoundaryCondition.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Options/String.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
template <size_t Dim>
class Element;
class TimeStepId;
namespace Tags {
struct TimeStepId;
}  // namespace Tags
/// \endcond

namespace Ccz4::GradientProjection::BoundaryConditions {
/*!
 * \brief The constraint-radiation-preserving outer boundary condition of the
 * CCZ4 gradient-projection scheme.
 *
 * \details The condition is imposed on the upper radial face of a
 * spherical-harmonic shell element whose face is a fixed round coordinate
 * sphere (see `Ccz4::GradientProjection::make_boundary_readout_face`). At
 * each face point the element evolves the ten boundary readouts
 * \f$z=WY\f$ (`Ccz4::GradientProjection::Tags::BoundaryReadouts`, see
 * `Ccz4::GradientProjection::boundary_readouts`): the incoming readouts of
 * the four constraint transport equations
 * \f[
 *   C_b=k^a\nabla_aZ_b+\chi Z_b+\tfrac{\kappa_1}{2}[Z_b+n_b(\Theta-Z_s)]=0,
 * \f]
 * of the two radiation equations \f$R_+=R_\times=0\f$ (the vanishing of the
 * incoming Weyl scalar \f$\Psi_0\f$ in the continuum) and the four gauge
 * readouts \f$G_\mu=\Gamma_{\mu ab}k^ak^b\f$ with
 * \f$\partial_tG_\mu=-\chi(\partial_tg_{\mu\nu})k^\nu\f$, where
 * \f$k=n+s\f$, \f$\chi\f$ the outward null expansion coefficient of the
 * sphere and \f$\kappa_1\f$ the local damping parameter.
 *
 * Every right-hand side:
 *
 * 1. `Ccz4::GradientProjection::PrepareBoundaryReadouts` projects the
 *    readouts onto total angular degree \f$J\le L-4\f$ and forms the exterior
 * trace \f$Y^*\f$ with
 *    \f$WY^*=z\f$ that differs from the interior trace only by incoming
 *    characteristic fields
 *    (`Ccz4::GradientProjection::boundary_exterior_trace`), as the exterior
 *    physical fields and gradients;
 * 2. `dg_ghost` returns this exterior state, and the boundary correction
 *    `BoundaryCorrections::UpwindGradientProjection` (whose external
 *    correction must be `Upwind`) lifts \f$A_NP_+(Y^*-Y)\f$;
 * 3. after `Ccz4::GradientProjection::FinalizeTimeDerivative`,
 *    `Ccz4::GradientProjection::ComputeBoundaryReadoutTimeDerivative`
 *    evaluates the readout rates from the fitted potential rates
 *    (`Ccz4::GradientProjection::boundary_readout_time_derivatives`), which
 *    the time stepper integrates together with the volume.
 *
 * `dg_ghost` returns the error message (and so `ERROR`s) if the exterior
 * state was not prepared for the current `TimeStepId`, or if it is applied on
 * a face other than the element's boundary-readout face. Elements using
 * finite differences do not support this condition: `fd_ghost` is an
 * `ERROR`.
 */
class ConstraintRadiationPreserving final
    : public ::Ccz4::BoundaryConditions::BoundaryCondition {
 public:
  using options = tmpl::list<>;
  static constexpr Options::String help{
      "Constraint-radiation-preserving outer boundary condition of the CCZ4 "
      "gradient-projection scheme on a round spherical-harmonic shell face, "
      "with evolved boundary readouts."};

  ConstraintRadiationPreserving() = default;
  explicit ConstraintRadiationPreserving(CkMigrateMessage* msg);

  WRAPPED_PUPable_decl_base_template(
      domain::BoundaryConditions::BoundaryCondition,
      ConstraintRadiationPreserving);

  auto get_clone() const -> std::unique_ptr<
      domain::BoundaryConditions::BoundaryCondition> override;

  static constexpr evolution::BoundaryConditions::Type bc_type =
      evolution::BoundaryConditions::Type::Ghost;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) override;

  using dg_interior_evolved_variables_tags = tmpl::list<>;
  using dg_interior_dt_vars_tags = tmpl::list<>;
  using dg_interior_temporary_tags = tmpl::list<>;
  using dg_gridless_tags =
      tmpl::list<Tags::BoundaryExteriorState,
                 Tags::BoundaryExteriorStateTimeStepId, ::Tags::TimeStepId,
                 Tags::BoundaryReadoutFace>;

  std::optional<std::string> dg_ghost(
      gsl::not_null<tnsr::ii<DataVector, 3>*> conformal_metric,
      gsl::not_null<Scalar<DataVector>*> conformal_factor,
      gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde,
      gsl::not_null<Scalar<DataVector>*> trace_extrinsic_curvature,
      gsl::not_null<Scalar<DataVector>*> theta,
      gsl::not_null<tnsr::I<DataVector, 3>*> gamma_hat,
      gsl::not_null<Scalar<DataVector>*> lapse,
      gsl::not_null<tnsr::I<DataVector, 3>*> shift,
      gsl::not_null<tnsr::I<DataVector, 3>*> b,
      gsl::not_null<Tags::PotentialGradients::type*> q,
      const std::optional<tnsr::I<DataVector, 3>>& face_mesh_velocity,
      const tnsr::i<DataVector, 3>& normal_covector,
      const BoundaryFaceState& exterior_state,
      const std::optional<TimeStepId>& exterior_state_time_step_id,
      const TimeStepId& time_step_id,
      const std::optional<BoundaryReadoutFace>& face) const;

  using fd_interior_evolved_variables_tags = tmpl::list<>;
  using fd_interior_temporary_tags = tmpl::list<>;
  using fd_gridless_tags = tmpl::list<domain::Tags::Element<3>>;

  [[noreturn]] void fd_ghost(
      gsl::not_null<tnsr::ii<DataVector, 3>*> conformal_metric,
      gsl::not_null<Scalar<DataVector>*> conformal_factor,
      gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde,
      gsl::not_null<Scalar<DataVector>*> trace_extrinsic_curvature,
      gsl::not_null<Scalar<DataVector>*> theta,
      gsl::not_null<tnsr::I<DataVector, 3>*> gamma_hat,
      gsl::not_null<Scalar<DataVector>*> lapse,
      gsl::not_null<tnsr::I<DataVector, 3>*> shift,
      gsl::not_null<tnsr::I<DataVector, 3>*> b, const Direction<3>& direction,
      const Element<3>& element) const;
};
}  // namespace Ccz4::GradientProjection::BoundaryConditions
