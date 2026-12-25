// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/FinalizeTimeDerivative.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/StageGeometry.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection {
void finalized_chart_rates(
    const gsl::not_null<Tags::PotentialRateTarget::type*> u_rate,
    const gsl::not_null<Tags::VelocityTarget::type*> w_rate,
    const gsl::not_null<Tags::GradientTarget::type*> fitted_gradient,
    const PotentialFields& u, const VelocityFields& w,
    const Tags::PotentialGradients::type& q,
    const Tags::PotentialRateTarget::type& dt_u_target,
    const Tags::VelocityTarget::type& dt_w_target,
    const Tags::GradientTarget::type& dt_q_target, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const LocalOperators& local_operators, const Scalar<DataVector>& eta,
    const double f) {
  finalized_chart_rates(u_rate, w_rate, fitted_gradient, u,
                        log_metric_charts(u), w, q, dt_u_target, dt_w_target,
                        dt_q_target, mesh, inverse_jacobian, local_operators,
                        eta, f);
}

void finalized_chart_rates(
    const gsl::not_null<Tags::PotentialRateTarget::type*> u_rate,
    const gsl::not_null<Tags::VelocityTarget::type*> w_rate,
    const gsl::not_null<Tags::GradientTarget::type*> fitted_gradient,
    const PotentialFields& u, const std::vector<LogMetricChart>& charts,
    const VelocityFields& w, const Tags::PotentialGradients::type& q,
    const Tags::PotentialRateTarget::type& dt_u_target,
    const Tags::VelocityTarget::type& dt_w_target,
    const Tags::GradientTarget::type& dt_q_target, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const LocalOperators& local_operators, const Scalar<DataVector>& eta,
    const double f, const StageGeometry& stage_geometry) {
  local_operators.check_mesh(mesh);
  const size_t number_of_points = mesh.number_of_grid_points();
  const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity =
      stage_geometry.mesh_velocity();

  // The geometric gradient rate g_i = (dt D_i) u, zero on a static mesh, and
  // the fit targets Q*_i - g_i.
  Tags::GradientTarget::type geometric_rate{};
  Tags::GradientTarget::type moving_fit_targets{};
  if (stage_geometry.is_moving()) {
    stage_geometry.geometric_gradient_rate(make_not_null(&geometric_rate), q);
    moving_fit_targets = Tags::GradientTarget::type{number_of_points};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < number_of_potentials; ++a) {
        moving_fit_targets.get(i, a) =
            dt_q_target.get(i, a) - geometric_rate.get(i, a);
      }
    }
  }
  const Tags::GradientTarget::type& fit_targets =
      stage_geometry.is_moving() ? moving_fit_targets : dt_q_target;

  // 1. The least-squares fit of the potential rates, completed from the
  // provisional rates.
  std::array<const DataVector*, number_of_potentials> provisional{};
  std::array<std::array<const DataVector*, number_of_potentials>, 3> targets{};
  for (size_t a = 0; a < number_of_potentials; ++a) {
    gsl::at(provisional, a) = &dt_u_target.get(a);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(gsl::at(targets, i), a) = &fit_targets.get(i, a);
    }
  }
  std::array<DataVector, number_of_potentials> fitted{};
  stage_geometry.fit_from_provisional(local_operators, make_not_null(&fitted),
                                      targets, provisional);
  for (size_t a = 0; a < number_of_potentials; ++a) {
    u_rate->get(a) = gsl::at(fitted, a);
  }
  // The gradient rate D_i r + g_i with the current derivative.
  potential_gradients(fitted_gradient, *u_rate, mesh, inverse_jacobian);
  if (stage_geometry.is_moving()) {
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < number_of_potentials; ++a) {
        fitted_gradient->get(i, a) += geometric_rate.get(i, a);
      }
    }
  }

  // 2. The compatibility correction.
  for (size_t s = 0; s < number_of_points; ++s) {
    const PotentialVector u_s = potentials_at(u, s);
    const VelocityVector w_s = velocities_at(w, s);
    const GradientVector q_s = gradients_at(q, s);
    const PotentialVector r_s = potentials_at(*u_rate, s);
    const GradientVector target_s = gradients_at(dt_q_target, s);
    const GradientVector fitted_gradient_s = gradients_at(*fitted_gradient, s);
    const LogMetricChart& chart = charts[s];
    const ShiftGradientTerms shift_terms{chart, q_s};
    // The provisional volume rate U_0 = R + v^i q_i.
    PotentialVector provisional_rate =
        potential_rhs(chart, shift_terms, u_s, w_s, q_s, f);
    if (mesh_velocity.has_value()) {
      for (size_t i = 0; i < 3; ++i) {
        const double v_i = mesh_velocity->get(i)[s];
        for (size_t a = 0; a < number_of_potentials; ++a) {
          gsl::at(provisional_rate, a) += v_i * gsl::at(gsl::at(q_s, i), a);
        }
      }
    }
    GradientVector defect{};
    PotentialVector provisional_minus_fit{};
    for (size_t a = 0; a < number_of_potentials; ++a) {
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(gsl::at(defect, i), a) =
            gsl::at(gsl::at(target_s, i), a) -
            gsl::at(gsl::at(fitted_gradient_s, i), a);
      }
      gsl::at(provisional_minus_fit, a) =
          gsl::at(provisional_rate, a) - gsl::at(r_s, a);
    }
    const PotentialVector gradient_defect_term =
        potential_rhs(chart, u_s, VelocityVector{}, defect, f);
    const PotentialVector nonlinear_term = potential_rhs_potential_derivative(
        chart, shift_terms, u_s, w_s, q_s, provisional_minus_fit);
    PotentialVector correction_input{};
    for (size_t a = 0; a < number_of_potentials; ++a) {
      gsl::at(correction_input, a) =
          gsl::at(gradient_defect_term, a) + gsl::at(nonlinear_term, a);
    }
    const VelocityVector correction = apply_rhs_inverse(
        u_s[PotentialIndex::lapse], u_s[PotentialIndex::conformal_factor],
        correction_input, f);
    for (size_t a = 0; a < number_of_velocities; ++a) {
      w_rate->get(a)[s] = dt_w_target.get(a)[s] + gsl::at(correction, a);
    }
    // Replace the volume source -eta b by -eta (r_beta - v^k D_k beta) / f,
    // with the inertial part of the complete fitted shift rate (including the
    // mean correction from internal value jumps).
    for (size_t i = 0; i < 3; ++i) {
      double inertial_shift_rate = gsl::at(r_s, PotentialIndex::shift + i);
      if (mesh_velocity.has_value()) {
        for (size_t k = 0; k < 3; ++k) {
          inertial_shift_rate -=
              mesh_velocity->get(k)[s] *
              gsl::at(gsl::at(q_s, k), PotentialIndex::shift + i);
        }
      }
      w_rate->get(VelocityIndex::b + i)[s] -=
          get(eta)[s] *
          (inertial_shift_rate / f - gsl::at(w_s, VelocityIndex::b + i));
    }
  }
}

void FinalizeTimeDerivative::apply(
    const gsl::not_null<tnsr::ii<DataVector, 3>*> dt_conformal_metric,
    const gsl::not_null<Scalar<DataVector>*> dt_conformal_factor,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> dt_a_tilde,
    const gsl::not_null<Scalar<DataVector>*> dt_trace_extrinsic_curvature,
    const gsl::not_null<Scalar<DataVector>*> dt_theta,
    const gsl::not_null<tnsr::I<DataVector, 3>*> dt_gamma_hat,
    const gsl::not_null<Scalar<DataVector>*> dt_lapse,
    const gsl::not_null<tnsr::I<DataVector, 3>*> dt_shift,
    const gsl::not_null<tnsr::I<DataVector, 3>*> dt_b,
    const typename Tags::StepChartFields::type& chart_fields,
    const std::vector<LogMetricChart>& charts,
    const Scalar<DataVector>& conformal_factor,
    const Scalar<DataVector>& trace_extrinsic_curvature,
    const Scalar<DataVector>& theta, const tnsr::I<DataVector, 3>& gamma_hat,
    const Scalar<DataVector>& lapse, const tnsr::I<DataVector, 3>& shift,
    const tnsr::I<DataVector, 3>& b, const Tags::PotentialGradients::type& q,
    const Tags::PotentialRateTarget::type& dt_u_target,
    const Tags::VelocityTarget::type& dt_w_target,
    const Tags::GradientTarget::type& dt_q_target, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const LocalOperators& local_operators, const Scalar<DataVector>& eta,
    const StageGeometry& stage_geometry) {
  const size_t number_of_points = mesh.number_of_grid_points();
  const PotentialFields u{get<Tags::LogConformalMetric>(chart_fields),
                          conformal_factor, lapse, shift};
  const VelocityFields w{get<Tags::TransformedATilde>(chart_fields),
                         trace_extrinsic_curvature, theta, gamma_hat, b};
  Tags::PotentialRateTarget::type u_rate{number_of_points};
  Tags::VelocityTarget::type w_rate{number_of_points};
  Tags::GradientTarget::type fitted_gradient{number_of_points};
  finalized_chart_rates(make_not_null(&u_rate), make_not_null(&w_rate),
                        make_not_null(&fitted_gradient), u, charts, w, q,
                        dt_u_target, dt_w_target, dt_q_target, mesh,
                        inverse_jacobian, local_operators, eta,
                        ::Ccz4::fd::System::f, stage_geometry);

  // 4. Conversion to the physical rates.
  for (size_t s = 0; s < number_of_points; ++s) {
    const VelocityVector w_s = velocities_at(w, s);
    const PotentialVector r_s = potentials_at(u_rate, s);
    const VelocityVector w_rate_s = velocities_at(w_rate, s);
    const LogMetricChart& chart = charts[s];
    // The H rate in the eigenbasis of H, converted once.
    const Matrix3 log_metric_rate_hat =
        chart.to_eigenbasis(stf_decode(&r_s[PotentialIndex::log_metric]));
    const Matrix3 metric_rate =
        chart.from_eigenbasis(chart.eigenbasis_tangent(log_metric_rate_hat));
    const Matrix3 a_tilde_rate =
        0.5 * chart.from_eigenbasis(
                  chart.eigenbasis_tangent(chart.to_eigenbasis(
                      stf_decode(&w_rate_s[VelocityIndex::a]))) +
                  chart.eigenbasis_second_derivative(
                      log_metric_rate_hat,
                      chart.to_eigenbasis(stf_decode(&w_s[VelocityIndex::a]))));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = i; j < 3; ++j) {
        dt_conformal_metric->get(i, j)[s] = metric_rate(i, j);
        dt_a_tilde->get(i, j)[s] = a_tilde_rate(i, j);
      }
    }
    get(*dt_conformal_factor)[s] = r_s[PotentialIndex::conformal_factor];
    get(*dt_lapse)[s] = r_s[PotentialIndex::lapse];
    get(*dt_trace_extrinsic_curvature)[s] =
        w_rate_s[VelocityIndex::trace_extrinsic_curvature];
    get(*dt_theta)[s] = w_rate_s[VelocityIndex::theta];
    for (size_t i = 0; i < 3; ++i) {
      dt_shift->get(i)[s] = gsl::at(r_s, PotentialIndex::shift + i);
      dt_gamma_hat->get(i)[s] = gsl::at(w_rate_s, VelocityIndex::gamma_hat + i);
      dt_b->get(i)[s] = gsl::at(w_rate_s, VelocityIndex::b + i);
    }
  }
}

void FinalizeTimeDerivative::apply(
    const gsl::not_null<tnsr::ii<DataVector, 3>*> dt_conformal_metric,
    const gsl::not_null<Scalar<DataVector>*> dt_conformal_factor,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> dt_a_tilde,
    const gsl::not_null<Scalar<DataVector>*> dt_trace_extrinsic_curvature,
    const gsl::not_null<Scalar<DataVector>*> dt_theta,
    const gsl::not_null<tnsr::I<DataVector, 3>*> dt_gamma_hat,
    const gsl::not_null<Scalar<DataVector>*> dt_lapse,
    const gsl::not_null<tnsr::I<DataVector, 3>*> dt_shift,
    const gsl::not_null<tnsr::I<DataVector, 3>*> dt_b,
    const tnsr::ii<DataVector, 3>& conformal_metric,
    const Scalar<DataVector>& conformal_factor,
    const tnsr::ii<DataVector, 3>& a_tilde,
    const Scalar<DataVector>& trace_extrinsic_curvature,
    const Scalar<DataVector>& theta, const tnsr::I<DataVector, 3>& gamma_hat,
    const Scalar<DataVector>& lapse, const tnsr::I<DataVector, 3>& shift,
    const tnsr::I<DataVector, 3>& b, const Tags::PotentialGradients::type& q,
    const Tags::PotentialRateTarget::type& dt_u_target,
    const Tags::VelocityTarget::type& dt_w_target,
    const Tags::GradientTarget::type& dt_q_target, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const LocalOperators& local_operators, const Scalar<DataVector>& eta) {
  LocalChartFields chart_fields{mesh.number_of_grid_points()};
  std::vector<LogMetricChart> charts{};
  local_chart_fields(make_not_null(&chart_fields), make_not_null(&charts),
                     conformal_metric, conformal_factor, a_tilde, lapse);
  apply(dt_conformal_metric, dt_conformal_factor, dt_a_tilde,
        dt_trace_extrinsic_curvature, dt_theta, dt_gamma_hat, dt_lapse,
        dt_shift, dt_b, chart_fields, charts, conformal_factor,
        trace_extrinsic_curvature, theta, gamma_hat, lapse, shift, b, q,
        dt_u_target, dt_w_target, dt_q_target, mesh, inverse_jacobian,
        local_operators, eta);
}
}  // namespace Ccz4::GradientProjection
