// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryReadoutActions.hpp"

#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/SliceTensorToVariables.hpp"
#include "DataStructures/SliceVariables.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryCorrections/UpwindGradientProjection.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection {
namespace {
BoundaryFaceState upper_radial_face_values(const BoundaryFaceState& volume,
                                           const Mesh<3>& mesh) {
  return data_on_slice(volume, mesh.extents(), 0, mesh.extents(0) - 1);
}
}  // namespace

void check_boundary_readout_discretization(
    const evolution::BoundaryCorrection& boundary_correction,
    const ::dg::Formulation formulation,
    const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>&
        grid_to_inertial_map,
    const ElementId<3>& element_id) {
  const auto* const correction =
      dynamic_cast<const BoundaryCorrections::UpwindGradientProjection*>(
          &boundary_correction);
  if (correction == nullptr) {
    ERROR("The constraint-radiation-preserving boundary condition on element "
          << element_id
          << " requires the UpwindGradientProjection boundary correction.");
  }
  if (correction->external_correction() !=
      BoundaryCorrections::ExternalCorrection::Upwind) {
    ERROR("The constraint-radiation-preserving boundary condition on element "
          << element_id
          << " requires ExternalCorrection: Upwind of the "
             "UpwindGradientProjection boundary correction, so that the "
             "exterior trace is lifted by A_N P_+, but got "
          << correction->external_correction());
  }
  if (formulation != ::dg::Formulation::StrongInertial) {
    ERROR("The constraint-radiation-preserving boundary condition on element "
          << element_id << " requires the strong formulation, but got "
          << formulation);
  }
  if (not grid_to_inertial_map.is_identity()) {
    ERROR("The constraint-radiation-preserving boundary condition on element "
          << element_id
          << " requires a stationary grid (identity grid-to-inertial map).");
  }
}

BoundaryFaceState initial_boundary_face_state(
    const BoundaryFaceState& volume_variables, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const BoundaryReadoutFace& face) {
  if (face.direction != Direction<3>::upper_xi()) {
    ERROR("The boundary-readout face must be the upper radial face, but is "
          << face.direction);
  }
  const size_t number_of_points = mesh.number_of_grid_points();
  const auto& conformal_factor =
      get<::Ccz4::Tags::ConformalFactor<DataVector>>(volume_variables);
  const auto& lapse = get<gr::Tags::Lapse<DataVector>>(volume_variables);
  const auto& shift = get<gr::Tags::Shift<DataVector, 3>>(volume_variables);
  LocalChartFields chart_fields{number_of_points};
  std::vector<LogMetricChart> charts{};
  local_chart_fields(
      make_not_null(&chart_fields), make_not_null(&charts),
      get<::Ccz4::Tags::ConformalMetric<DataVector, 3>>(volume_variables),
      conformal_factor,
      get<::Ccz4::Tags::ATilde<DataVector, 3>>(volume_variables), lapse);
  Tags::PotentialRateTarget::type potentials{number_of_points};
  for (size_t c = 0; c < 5; ++c) {
    potentials.get(PotentialIndex::log_metric + c) =
        get<Tags::LogConformalMetric>(chart_fields).get(c);
  }
  potentials.get(PotentialIndex::conformal_factor) = get(conformal_factor);
  potentials.get(PotentialIndex::lapse) = get(lapse);
  for (size_t i = 0; i < 3; ++i) {
    potentials.get(PotentialIndex::shift + i) = shift.get(i);
  }
  BoundaryFaceState state = volume_variables;
  potential_gradients(make_not_null(&get<Tags::PotentialGradients>(state)),
                      potentials, mesh, inverse_jacobian);
  return upper_radial_face_values(state, mesh);
}

void PrepareBoundaryReadouts::apply(
    const gsl::not_null<BoundaryReadoutValues*> readouts,
    const gsl::not_null<BoundaryFaceState*> exterior_state,
    const gsl::not_null<std::optional<TimeStepId>*> exterior_state_time_step_id,
    const std::optional<BoundaryReadoutFace>& face,
    const BoundaryFaceState& evolved_variables, const Mesh<3>& mesh,
    const TimeStepId& time_step_id) {
  if (not face.has_value()) {
    return;
  }
  filter_boundary_readouts(readouts, *face);
  boundary_exterior_state(exterior_state,
                          upper_radial_face_values(evolved_variables, mesh),
                          *readouts, *face, ::Ccz4::fd::System::f);
  *exterior_state_time_step_id = time_step_id;
}

void ComputeBoundaryReadoutTimeDerivative::apply(
    const gsl::not_null<BoundaryReadoutTimeDerivatives*> dt_readouts,
    const std::optional<BoundaryReadoutFace>& face,
    const BoundaryFaceState& exterior_state,
    const std::optional<TimeStepId>& exterior_state_time_step_id,
    const TimeStepId& time_step_id,
    const typename dt_variables_tag::type& dt_evolved_variables,
    const Mesh<3>& mesh, const Scalar<DataVector>& kappa_1,
    const Scalar<DataVector>& kappa_2, const double kappa_3,
    const Scalar<DataVector>& eta, const Scalar<DataVector>& k_0) {
  if (not face.has_value()) {
    if (dt_readouts->number_of_grid_points() != 0) {
      dt_readouts->initialize(0);
    }
    return;
  }
  if (exterior_state_time_step_id != time_step_id) {
    ERROR(
        "The exterior state of the boundary-readout face was not prepared "
        "for the current right-hand side (TimeStepId "
        << time_step_id
        << "): PrepareBoundaryReadouts must run in the same right-hand "
           "side before ComputeBoundaryReadoutTimeDerivative.");
  }
  using DtMetric = ::Tags::dt<::Ccz4::Tags::ConformalMetric<DataVector, 3>>;
  using DtPhi = ::Tags::dt<::Ccz4::Tags::ConformalFactor<DataVector>>;
  using DtLapse = ::Tags::dt<gr::Tags::Lapse<DataVector>>;
  using DtShift = ::Tags::dt<gr::Tags::Shift<DataVector, 3>>;
  using Eta = ::Ccz4::Tags::Eta<DataVector>;
  using K0 = ::Ccz4::Tags::K0<DataVector>;
  const auto face_fields =
      data_on_slice<DtMetric, DtPhi, DtLapse, DtShift, ::Ccz4::Tags::Kappa1,
                    ::Ccz4::Tags::Kappa2, Eta, K0>(
          mesh.extents(), 0, mesh.extents(0) - 1,
          get<DtMetric>(dt_evolved_variables), get<DtPhi>(dt_evolved_variables),
          get<DtLapse>(dt_evolved_variables),
          get<DtShift>(dt_evolved_variables), kappa_1, kappa_2, eta, k_0);
  boundary_readout_time_derivatives(
      dt_readouts, exterior_state, get<DtMetric>(face_fields),
      get<DtPhi>(face_fields), get<DtLapse>(face_fields),
      get<DtShift>(face_fields), get<::Ccz4::Tags::Kappa1>(face_fields),
      get<::Ccz4::Tags::Kappa2>(face_fields), kappa_3, get<Eta>(face_fields),
      get<K0>(face_fields), *face, ::Ccz4::fd::System::f);
}
}  // namespace Ccz4::GradientProjection
