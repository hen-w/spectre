// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryCorrections/UpwindGradientProjection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <ostream>
#include <pup.h>
#include <string>
#include <utility>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NormalOperator.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Options/ParseError.hpp"
#include "Options/ParseOptions.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection::BoundaryCorrections {
double external_upwind_factor(const ExternalCorrection external_correction) {
  switch (external_correction) {
    case ExternalCorrection::Central:
      return 0.0;
    case ExternalCorrection::Upwind:
      return 1.0;
    case ExternalCorrection::DoubledDissipation:
      return 2.0;
    default:
      ERROR("Invalid ExternalCorrection value "
            << static_cast<int>(external_correction));
  }
}

std::ostream& operator<<(std::ostream& os,
                         const ExternalCorrection external_correction) {
  switch (external_correction) {
    case ExternalCorrection::Central:
      return os << "Central";
    case ExternalCorrection::Upwind:
      return os << "Upwind";
    case ExternalCorrection::DoubledDissipation:
      return os << "DoubledDissipation";
    default:
      ERROR("Invalid ExternalCorrection value "
            << static_cast<int>(external_correction));
  }
}

UpwindGradientProjection::UpwindGradientProjection(
    const ExternalCorrection external_correction,
    const double propagating_scalar_penalty,
    const double stationary_gradient_scalar_penalty,
    const double gamma_hat_minus_b_scalar_penalty)
    : external_correction_(external_correction),
      propagating_scalar_penalty_(propagating_scalar_penalty),
      stationary_gradient_scalar_penalty_(stationary_gradient_scalar_penalty),
      gamma_hat_minus_b_scalar_penalty_(gamma_hat_minus_b_scalar_penalty) {
  if (not(propagating_scalar_penalty_ >= 0.0 and
          std::isfinite(propagating_scalar_penalty_) and
          stationary_gradient_scalar_penalty_ >= 0.0 and
          std::isfinite(stationary_gradient_scalar_penalty_) and
          gamma_hat_minus_b_scalar_penalty_ >= 0.0 and
          std::isfinite(gamma_hat_minus_b_scalar_penalty_))) {
    ERROR(
        "The scalar jump penalties must be finite and nonnegative, but are "
        "(propagating, stationary gradient, GammaHat-b) = ("
        << propagating_scalar_penalty_ << ", "
        << stationary_gradient_scalar_penalty_ << ", "
        << gamma_hat_minus_b_scalar_penalty_ << ").");
  }
}

UpwindGradientProjection::UpwindGradientProjection(CkMigrateMessage* msg)
    : BoundaryCorrection(msg) {}

std::unique_ptr<evolution::BoundaryCorrection>
UpwindGradientProjection::get_clone() const {
  return std::make_unique<UpwindGradientProjection>(*this);
}

void UpwindGradientProjection::pup(PUP::er& p) {
  BoundaryCorrection::pup(p);
  p | external_correction_;
  p | propagating_scalar_penalty_;
  p | stationary_gradient_scalar_penalty_;
  p | gamma_hat_minus_b_scalar_penalty_;
}

double UpwindGradientProjection::dg_package_data(
    const gsl::not_null<Tags::PackagedVelocities::type*> packaged_w,
    const gsl::not_null<Tags::PackagedGradients::type*> packaged_q,
    const gsl::not_null<Tags::PackagedPotentials::type*> packaged_u,
    const gsl::not_null<tnsr::i<DataVector, 3>*> packaged_normal_covector,
    const gsl::not_null<Scalar<DataVector>*> packaged_normal_dot_mesh_velocity,
    const tnsr::ii<DataVector, 3>& conformal_metric,
    const Scalar<DataVector>& conformal_factor,
    const tnsr::ii<DataVector, 3>& a_tilde,
    const Scalar<DataVector>& trace_extrinsic_curvature,
    const Scalar<DataVector>& theta, const tnsr::I<DataVector, 3>& gamma_hat,
    const Scalar<DataVector>& lapse, const tnsr::I<DataVector, 3>& shift,
    const tnsr::I<DataVector, 3>& b, const Tags::PotentialGradients::type& q,
    const tnsr::i<DataVector, 3>& normal_covector,
    const std::optional<tnsr::I<DataVector, 3>>& /*mesh_velocity*/,
    const std::optional<Scalar<DataVector>>& normal_dot_mesh_velocity,
    const Direction<3>& /*face_direction*/) const {
  *packaged_q = q;
  *packaged_normal_covector = normal_covector;
  if (normal_dot_mesh_velocity.has_value()) {
    *packaged_normal_dot_mesh_velocity = *normal_dot_mesh_velocity;
  } else {
    *packaged_normal_dot_mesh_velocity =
        Scalar<DataVector>{get(lapse).size(), 0.0};
  }
  double largest_speed = 0.0;
  for (size_t s = 0; s < get(lapse).size(); ++s) {
    PhysicalPointState state{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        state.conformal_metric(i, j) = conformal_metric.get(i, j)[s];
        state.a_tilde(i, j) = a_tilde.get(i, j)[s];
      }
      gsl::at(state.gamma_hat, i) = gamma_hat.get(i)[s];
      gsl::at(state.shift, i) = shift.get(i)[s];
      gsl::at(state.b, i) = b.get(i)[s];
    }
    state.conformal_factor = get(conformal_factor)[s];
    state.trace_extrinsic_curvature = get(trace_extrinsic_curvature)[s];
    state.theta = get(theta)[s];
    state.lapse = get(lapse)[s];
    PotentialVector u_s{};
    VelocityVector w_s{};
    LogMetricChart chart{};
    checked_chart_from_physical(make_not_null(&u_s), make_not_null(&w_s),
                                make_not_null(&chart), state, "face");
    set_potentials_at(packaged_u, s, u_s);
    set_velocities_at(packaged_w, s, w_s);
    largest_speed =
        std::max(largest_speed,
                 largest_characteristic_speed(
                     chart, u_s,
                     {{get<0>(normal_covector)[s], get<1>(normal_covector)[s],
                       get<2>(normal_covector)[s]}},
                     ::Ccz4::fd::System::f));
  }
  return largest_speed;
}

template <bool ForExternalBoundary>
void UpwindGradientProjection::dg_boundary_terms(
    const gsl::not_null<Tags::VelocityTarget::type*> w_correction,
    const gsl::not_null<Tags::GradientTarget::type*> q_correction,
    const gsl::not_null<Tags::PotentialRateTarget::type*> u_correction,
    const Tags::PackagedVelocities::type& w_int,
    const Tags::PackagedGradients::type& q_int,
    const Tags::PackagedPotentials::type& u_int,
    const tnsr::i<DataVector, 3>& normal_covector_int,
    const Scalar<DataVector>& normal_dot_mesh_velocity_int,
    const Tags::PackagedVelocities::type& w_ext,
    const Tags::PackagedGradients::type& q_ext,
    const Tags::PackagedPotentials::type& u_ext,
    const tnsr::i<DataVector, 3>& /*normal_covector_ext*/,
    const Scalar<DataVector>& /*normal_dot_mesh_velocity_ext*/,
    const dg::Formulation dg_formulation) const {
  if (dg_formulation != dg::Formulation::StrongInertial) {
    ERROR("UpwindGradientProjection supports only the strong formulation.");
  }
  const double upwind_factor =
      ForExternalBoundary ? external_upwind_factor(external_correction_) : 1.0;
  // An analytic exterior state need not match outgoing fields. Penalizing
  // their jumps would impose extra boundary data beyond ordinary upwinding.
  const double sigma_p =
      ForExternalBoundary ? 0.0 : propagating_scalar_penalty_;
  const double sigma_t =
      ForExternalBoundary ? 0.0 : stationary_gradient_scalar_penalty_;
  const double sigma_g =
      ForExternalBoundary ? 0.0 : gamma_hat_minus_b_scalar_penalty_;
  const bool apply_dissipation = upwind_factor != 0.0 or sigma_p != 0.0 or
                                 sigma_t != 0.0 or sigma_g != 0.0;
  const size_t number_of_points = get<0>(u_int).size();
  for (size_t s = 0; s < number_of_points; ++s) {
    const PotentialVector u_int_s = potentials_at(u_int, s);
    const PotentialVector u_ext_s = potentials_at(u_ext, s);
    const VelocityVector w_int_s = velocities_at(w_int, s);
    const VelocityVector w_ext_s = velocities_at(w_ext, s);
    const GradientVector q_int_s = gradients_at(q_int, s);
    const GradientVector q_ext_s = gradients_at(q_ext, s);
    const std::array<double, 3> normal{{get<0>(normal_covector_int)[s],
                                        get<1>(normal_covector_int)[s],
                                        get<2>(normal_covector_int)[s]}};
    // The local signed normal mesh velocity: the grid-time symbol is
    // A_n + v_n I.
    const double v_n = get(normal_dot_mesh_velocity_int)[s];
    PotentialVector u_average{};
    for (size_t a = 0; a < number_of_potentials; ++a) {
      gsl::at(u_average, a) = 0.5 * (gsl::at(u_int_s, a) + gsl::at(u_ext_s, a));
    }
    VelocityVector jump_w{};
    for (size_t a = 0; a < number_of_velocities; ++a) {
      gsl::at(jump_w, a) = gsl::at(w_ext_s, a) - gsl::at(w_int_s, a);
    }
    GradientVector jump_q{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < number_of_potentials; ++a) {
        gsl::at(gsl::at(jump_q, i), a) =
            gsl::at(gsl::at(q_ext_s, i), a) - gsl::at(gsl::at(q_int_s, i), a);
      }
    }
    const LogMetricChart chart{
        stf_decode(&u_average[PotentialIndex::log_metric])};
    const NormalSubspaceVector central = normal_flux(
        chart, u_average, normal, jump_w, jump_q, ::Ccz4::fd::System::f);
    VelocityVector dissipation_w{};
    GradientVector dissipation_q{};
    if (apply_dissipation) {
      const NormalCharacteristics characteristics{chart, u_average, normal,
                                                  ::Ccz4::fd::System::f};
      characteristics.apply_upwind_and_penalties(
          make_not_null(&dissipation_w), make_not_null(&dissipation_q), normal,
          jump_w, jump_q, central, upwind_factor, sigma_p, sigma_t, sigma_g,
          v_n);
    }
    // The central part (A_n + v_n I)[Y]: the transport v_n [Y] acts on all
    // 43 components, including the tangential gradients.
    VelocityVector correction_w{};
    for (size_t a = 0; a < number_of_velocities; ++a) {
      gsl::at(correction_w, a) =
          -0.5 * (gsl::at(central, a) + v_n * gsl::at(jump_w, a) +
                  gsl::at(dissipation_w, a));
    }
    GradientVector correction_q{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < number_of_potentials; ++a) {
        gsl::at(gsl::at(correction_q, i), a) =
            -0.5 *
            (gsl::at(normal, i) * gsl::at(central, number_of_velocities + a) +
             v_n * gsl::at(gsl::at(jump_q, i), a) +
             gsl::at(gsl::at(dissipation_q, i), a));
      }
    }
    // The potential has inertial speed zero: the grid-time weight is
    // (v_n + c |v_n|) / 2 with c = 1 and the unit penalty on internal faces,
    // and c of ExternalCorrection without penalty on external faces.
    const double potential_weight =
        0.5 * (v_n + upwind_factor * std::abs(v_n)) +
        (ForExternalBoundary ? 0.0 : 0.5);
    PotentialVector correction_u{};
    if (potential_weight != 0.0) {
      for (size_t a = 0; a < number_of_potentials; ++a) {
        gsl::at(correction_u, a) =
            -potential_weight * (gsl::at(u_ext_s, a) - gsl::at(u_int_s, a));
      }
    }
    set_velocities_at(w_correction, s, correction_w);
    set_gradients_at(q_correction, s, correction_q);
    set_potentials_at(u_correction, s, correction_u);
  }
}

// NOLINTNEXTLINE
PUP::able::PUP_ID UpwindGradientProjection::my_PUP_ID = 0;

#define INSTANTIATE(EXTERNAL)                                               \
  template void UpwindGradientProjection::dg_boundary_terms<EXTERNAL>(      \
      gsl::not_null<Tags::VelocityTarget::type*>,                           \
      gsl::not_null<Tags::GradientTarget::type*>,                           \
      gsl::not_null<Tags::PotentialRateTarget::type*>,                      \
      const Tags::PackagedVelocities::type&,                                \
      const Tags::PackagedGradients::type&,                                 \
      const Tags::PackagedPotentials::type&, const tnsr::i<DataVector, 3>&, \
      const Scalar<DataVector>&, const Tags::PackagedVelocities::type&,     \
      const Tags::PackagedGradients::type&,                                 \
      const Tags::PackagedPotentials::type&, const tnsr::i<DataVector, 3>&, \
      const Scalar<DataVector>&, dg::Formulation) const;
INSTANTIATE(false)
INSTANTIATE(true)
#undef INSTANTIATE
}  // namespace Ccz4::GradientProjection::BoundaryCorrections

template <>
Ccz4::GradientProjection::BoundaryCorrections::ExternalCorrection
Options::create_from_yaml<
    Ccz4::GradientProjection::BoundaryCorrections::ExternalCorrection>::
    create<void>(const Options::Option& options) {
  using ExternalCorrection =
      Ccz4::GradientProjection::BoundaryCorrections::ExternalCorrection;
  const auto value = options.parse_as<std::string>();
  for (const auto external_correction :
       {ExternalCorrection::Central, ExternalCorrection::Upwind,
        ExternalCorrection::DoubledDissipation}) {
    if (value == get_output(external_correction)) {
      return external_correction;
    }
  }
  PARSE_ERROR(options.context(),
              "Failed to convert \""
                  << value
                  << "\" to ExternalCorrection. Must be one of Central, "
                     "Upwind, or DoubledDissipation.");
}
