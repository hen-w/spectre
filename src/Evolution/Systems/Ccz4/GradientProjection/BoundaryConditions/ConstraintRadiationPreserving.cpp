// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/ConstraintRadiationPreserving.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <pup.h>
#include <sstream>
#include <string>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection::BoundaryConditions {
ConstraintRadiationPreserving::ConstraintRadiationPreserving(
    CkMigrateMessage* const msg)
    : BoundaryCondition(msg) {}

std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
ConstraintRadiationPreserving::get_clone() const {
  return std::make_unique<ConstraintRadiationPreserving>(*this);
}

void ConstraintRadiationPreserving::pup(PUP::er& p) {
  BoundaryCondition::pup(p);
}

// NOLINTNEXTLINE
PUP::able::PUP_ID ConstraintRadiationPreserving::my_PUP_ID = 0;

std::optional<std::string> ConstraintRadiationPreserving::dg_ghost(
    const gsl::not_null<tnsr::ii<DataVector, 3>*> conformal_metric,
    const gsl::not_null<Scalar<DataVector>*> conformal_factor,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde,
    const gsl::not_null<Scalar<DataVector>*> trace_extrinsic_curvature,
    const gsl::not_null<Scalar<DataVector>*> theta,
    const gsl::not_null<tnsr::I<DataVector, 3>*> gamma_hat,
    const gsl::not_null<Scalar<DataVector>*> lapse,
    const gsl::not_null<tnsr::I<DataVector, 3>*> shift,
    const gsl::not_null<tnsr::I<DataVector, 3>*> b,
    const gsl::not_null<Tags::PotentialGradients::type*> q,
    const std::optional<tnsr::I<DataVector, 3>>& /*face_mesh_velocity*/,
    const tnsr::i<DataVector, 3>& normal_covector,
    const BoundaryFaceState& exterior_state,
    const std::optional<TimeStepId>& exterior_state_time_step_id,
    const TimeStepId& time_step_id,
    const std::optional<BoundaryReadoutFace>& face) const {
  if (not face.has_value()) {
    return {
        "The constraint-radiation-preserving boundary condition is applied "
        "on an element without a boundary-readout face."};
  }
  if (exterior_state_time_step_id != time_step_id) {
    std::ostringstream message{};
    message << "The exterior state of the constraint-radiation-preserving "
               "boundary was not prepared for the current right-hand side "
               "(TimeStepId "
            << time_step_id << ")";
    return message.str();
  }
  const size_t number_of_points = face->number_of_points();
  if (get<0>(normal_covector).size() != number_of_points or
      exterior_state.number_of_grid_points() != number_of_points) {
    std::ostringstream message{};
    message << "The constraint-radiation-preserving boundary condition got a "
               "face with "
            << get<0>(normal_covector).size()
            << " points, but its exterior state has "
            << exterior_state.number_of_grid_points() << " points";
    return message.str();
  }
  double normal_difference = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    normal_difference =
        std::max(normal_difference,
                 max(abs(normal_covector.get(i) - face->normal.get(i))));
  }
  if (not(normal_difference <= 1.0e-12)) {
    std::ostringstream message{};
    message << "The constraint-radiation-preserving boundary condition is "
               "applied on a face whose normal differs from that of the "
               "boundary-readout face by "
            << normal_difference;
    return message.str();
  }
  *conformal_metric =
      get<::Ccz4::Tags::ConformalMetric<DataVector, 3>>(exterior_state);
  *conformal_factor =
      get<::Ccz4::Tags::ConformalFactor<DataVector>>(exterior_state);
  *a_tilde = get<::Ccz4::Tags::ATilde<DataVector, 3>>(exterior_state);
  *trace_extrinsic_curvature =
      get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(exterior_state);
  *theta = get<::Ccz4::Tags::Theta<DataVector>>(exterior_state);
  *gamma_hat = get<::Ccz4::Tags::GammaHat<DataVector, 3>>(exterior_state);
  *lapse = get<gr::Tags::Lapse<DataVector>>(exterior_state);
  *shift = get<gr::Tags::Shift<DataVector, 3>>(exterior_state);
  *b = get<::Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(exterior_state);
  *q = get<Tags::PotentialGradients>(exterior_state);
  return std::nullopt;
}

void ConstraintRadiationPreserving::fd_ghost(
    const gsl::not_null<tnsr::ii<DataVector, 3>*> /*conformal_metric*/,
    const gsl::not_null<Scalar<DataVector>*> /*conformal_factor*/,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> /*a_tilde*/,
    const gsl::not_null<Scalar<DataVector>*> /*trace_extrinsic_curvature*/,
    const gsl::not_null<Scalar<DataVector>*> /*theta*/,
    const gsl::not_null<tnsr::I<DataVector, 3>*> /*gamma_hat*/,
    const gsl::not_null<Scalar<DataVector>*> /*lapse*/,
    const gsl::not_null<tnsr::I<DataVector, 3>*> /*shift*/,
    const gsl::not_null<tnsr::I<DataVector, 3>*> /*b*/,
    const Direction<3>& direction, const Element<3>& element) const {
  ERROR(
      "The constraint-radiation-preserving boundary condition is not "
      "supported on elements using finite differences, but element "
      << element.id() << " uses finite differences and has it in direction "
      << direction);
}
}  // namespace Ccz4::GradientProjection::BoundaryConditions
