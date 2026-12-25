// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/Filter.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/EnforceConstrainedEvolution.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection {
namespace {
// Change the vector and trace-free rank-two components of shell fields from
// inertial to grid axes, S_s(Q)^T, or back, S_s(Q), for the rotation
// Q^i_A (at index i + 3 A) of the grid axes: S_1(Q) b = Q b and
// S_2(Q) X = Q X Q^T in the orthonormal encoding of `stf_encode`.
void rotate_shell_components(
    const std::array<double, 9>& rotation, const bool to_grid,
    const std::array<std::array<DataVector*, 5>, 2>& trace_free_groups,
    const std::array<std::array<DataVector*, 3>, 3>& vector_groups) {
  Matrix3 m{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      m(i, j) =
          to_grid ? gsl::at(rotation, j + 3 * i) : gsl::at(rotation, i + 3 * j);
    }
  }
  for (const auto& group : vector_groups) {
    const std::array<DataVector, 3> x{{*group[0], *group[1], *group[2]}};
    for (size_t i = 0; i < 3; ++i) {
      *gsl::at(group, i) = m(i, 0) * x[0] + m(i, 1) * x[1] + m(i, 2) * x[2];
    }
  }
  // The 5x5 matrix of X -> m X m^T in the orthonormal STF components.
  std::array<std::array<double, 5>, 5> stf_rotation{};
  for (size_t b = 0; b < 5; ++b) {
    std::array<double, 5> unit{};
    gsl::at(unit, b) = 1.0;
    const Matrix3 basis_element = stf_decode(unit.data());
    const Matrix3 rotated = m * basis_element * blaze::trans(m);
    const std::array<double, 5> column = stf_encode(rotated);
    for (size_t a = 0; a < 5; ++a) {
      gsl::at(gsl::at(stf_rotation, a), b) = gsl::at(column, a);
    }
  }
  for (const auto& group : trace_free_groups) {
    const std::array<DataVector, 5> x{
        {*group[0], *group[1], *group[2], *group[3], *group[4]}};
    for (size_t a = 0; a < 5; ++a) {
      DataVector& result = *gsl::at(group, a);
      result = gsl::at(gsl::at(stf_rotation, a), 0) * x[0];
      for (size_t b = 1; b < 5; ++b) {
        result += gsl::at(gsl::at(stf_rotation, a), b) * gsl::at(x, b);
      }
    }
  }
}
}  // namespace

void EnforceAlgebraicConstraints::apply(
    const gsl::not_null<tnsr::ii<DataVector, 3>*> conformal_metric,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde) {
  ::Ccz4::fd::enforce_algebraic_constraints(conformal_metric, a_tilde);
}

void filter_velocities(
    const gsl::not_null<Tags::TransformedATilde::type*> a,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde,
    const gsl::not_null<Scalar<DataVector>*> trace_extrinsic_curvature,
    const gsl::not_null<Scalar<DataVector>*> theta,
    const gsl::not_null<tnsr::I<DataVector, 3>*> gamma_hat,
    const gsl::not_null<tnsr::I<DataVector, 3>*> b, const PotentialFields& u,
    const std::vector<LogMetricChart>& charts,
    const Tags::PotentialGradients::type& q, const Mesh<3>& mesh,
    const LocalOperators& local_operators, const double gain, const double f) {
  // On a shell the filter is never the identity: at unit gain it still
  // removes the angular content outside the retained space.
  if (gain == 1.0 and not local_operators.is_spherical_shell()) {
    return;
  }
  local_operators.check_mesh(mesh);
  const size_t number_of_points = mesh.number_of_grid_points();
  ASSERT(charts.size() == number_of_points,
         "Expected one chart per grid point, got " << charts.size() << " for "
                                                   << number_of_points);
  const VelocityFields w{*a, *trace_extrinsic_curvature, *theta, *gamma_hat,
                         *b};
  // 1. The potential rates R(u,w,q) and GammaHat - b (filtered below), and
  // the gradient part R(u,0,q) (kept for the recovery).
  Tags::PotentialRateTarget::type rates{number_of_points};
  Tags::PotentialRateTarget::type gradient_rates{number_of_points};
  tnsr::I<DataVector, 3> z{number_of_points};
  for (size_t s = 0; s < number_of_points; ++s) {
    const PotentialVector u_s = potentials_at(u, s);
    const VelocityVector w_s = velocities_at(w, s);
    const GradientVector q_s = gradients_at(q, s);
    const ShiftGradientTerms shift_terms{charts[s], q_s};
    set_potentials_at(make_not_null(&rates), s,
                      potential_rhs(charts[s], shift_terms, u_s, w_s, q_s, f));
    set_potentials_at(
        make_not_null(&gradient_rates), s,
        potential_rhs(charts[s], shift_terms, u_s, VelocityVector{}, q_s, f));
    for (size_t i = 0; i < 3; ++i) {
      z.get(i)[s] = gsl::at(w_s, VelocityIndex::gamma_hat + i) -
                    gsl::at(w_s, VelocityIndex::b + i);
    }
  }
  if (local_operators.is_spherical_shell()) {
    local_operators.apply_shell_filter(
        {{&rates.get(0), &rates.get(1), &rates.get(2), &rates.get(3),
          &rates.get(4), &rates.get(5), &rates.get(6), &rates.get(7),
          &rates.get(8), &rates.get(9), &z.get(0), &z.get(1), &z.get(2)}},
        gain);
  } else {
    std::vector<gsl::not_null<DataVector*>> fields{};
    fields.reserve(number_of_potentials + 3);
    for (auto& component : rates) {
      fields.emplace_back(&component);
    }
    for (auto& component : z) {
      fields.emplace_back(&component);
    }
    local_operators.apply_filter(fields, gain);
  }
  // 2. The recovery of w+ and the physical ATilde at fixed H.
  for (size_t s = 0; s < number_of_points; ++s) {
    PotentialVector filtered_rate_minus_gradient_rate{};
    for (size_t c = 0; c < number_of_potentials; ++c) {
      gsl::at(filtered_rate_minus_gradient_rate, c) =
          rates.get(c)[s] - gradient_rates.get(c)[s];
    }
    VelocityVector w_s =
        apply_rhs_inverse(get(u.lapse)[s], get(u.conformal_factor)[s],
                          filtered_rate_minus_gradient_rate, f);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(w_s, VelocityIndex::gamma_hat + i) += z.get(i)[s];
    }
    for (size_t c = 0; c < 5; ++c) {
      a->get(c)[s] = gsl::at(w_s, VelocityIndex::a + c);
    }
    get(*trace_extrinsic_curvature)[s] =
        w_s[VelocityIndex::trace_extrinsic_curvature];
    get(*theta)[s] = w_s[VelocityIndex::theta];
    for (size_t i = 0; i < 3; ++i) {
      gamma_hat->get(i)[s] = gsl::at(w_s, VelocityIndex::gamma_hat + i);
      b->get(i)[s] = gsl::at(w_s, VelocityIndex::b + i);
    }
    const Matrix3 physical_a_tilde =
        0.5 * charts[s].tangent(stf_decode(&w_s[VelocityIndex::a]));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = i; j < 3; ++j) {
        a_tilde->get(i, j)[s] = physical_a_tilde(i, j);
      }
    }
  }
}

void filter_state(
    const gsl::not_null<Tags::StepChartFields::type*> chart_fields,
    const gsl::not_null<std::vector<LogMetricChart>*> charts,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> conformal_metric,
    const gsl::not_null<Scalar<DataVector>*> conformal_factor,
    const gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde,
    const gsl::not_null<Scalar<DataVector>*> trace_extrinsic_curvature,
    const gsl::not_null<Scalar<DataVector>*> theta,
    const gsl::not_null<tnsr::I<DataVector, 3>*> gamma_hat,
    const gsl::not_null<Scalar<DataVector>*> lapse,
    const gsl::not_null<tnsr::I<DataVector, 3>*> shift,
    const gsl::not_null<tnsr::I<DataVector, 3>*> b,
    const gsl::not_null<Tags::PotentialGradients::type*> q, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const LocalOperators& local_operators, const double gain, const double f,
    const std::optional<std::array<double, 9>>& shell_rotation) {
  auto& log_metric = get<Tags::LogConformalMetric>(*chart_fields);
  auto& a = get<Tags::TransformedATilde>(*chart_fields);
  if (not local_operators.is_spherical_shell()) {
    filter_velocities(
        make_not_null(&a), a_tilde, trace_extrinsic_curvature, theta, gamma_hat,
        b, PotentialFields{log_metric, *conformal_factor, *lapse, *shift},
        *charts, *q, mesh, local_operators, gain, f);
    return;
  }
  local_operators.check_mesh(mesh);
  const size_t number_of_points = mesh.number_of_grid_points();
  ASSERT(charts->size() == number_of_points,
         "Expected one chart per grid point, got " << charts->size() << " for "
                                                   << number_of_points);
  // 1. The incoming potential rates V = R(u,w,q) and z = GammaHat - b, and
  // the velocity filter.
  Tags::PotentialRateTarget::type rates{number_of_points};
  tnsr::I<DataVector, 3> z{number_of_points};
  {
    const PotentialFields u{log_metric, *conformal_factor, *lapse, *shift};
    const VelocityFields w{a, *trace_extrinsic_curvature, *theta, *gamma_hat,
                           *b};
    for (size_t s = 0; s < number_of_points; ++s) {
      const VelocityVector w_s = velocities_at(w, s);
      const GradientVector q_s = gradients_at(*q, s);
      set_potentials_at(
          make_not_null(&rates), s,
          potential_rhs((*charts)[s], ShiftGradientTerms{(*charts)[s], q_s},
                        potentials_at(u, s), w_s, q_s, f));
      for (size_t i = 0; i < 3; ++i) {
        z.get(i)[s] = gsl::at(w_s, VelocityIndex::gamma_hat + i) -
                      gsl::at(w_s, VelocityIndex::b + i);
      }
    }
  }
  // The ranked groups in the axes of the harmonic bases (the grid axes) on a
  // rotating grid. The scalars need no change of basis.
  const std::array<std::array<DataVector*, 5>, 2> trace_free_groups{
      {{&rates.get(0), &rates.get(1), &rates.get(2), &rates.get(3),
        &rates.get(4)},
       {&log_metric.get(0), &log_metric.get(1), &log_metric.get(2),
        &log_metric.get(3), &log_metric.get(4)}}};
  const std::array<std::array<DataVector*, 3>, 3> vector_groups{
      {{&rates.get(7), &rates.get(8), &rates.get(9)},
       {&z.get(0), &z.get(1), &z.get(2)},
       {&shift->get(0), &shift->get(1), &shift->get(2)}}};
  if (shell_rotation.has_value()) {
    rotate_shell_components(*shell_rotation, true, trace_free_groups,
                            vector_groups);
  }
  local_operators.apply_shell_filter(
      {{&rates.get(0), &rates.get(1), &rates.get(2), &rates.get(3),
        &rates.get(4), &rates.get(5), &rates.get(6), &rates.get(7),
        &rates.get(8), &rates.get(9), &z.get(0), &z.get(1), &z.get(2)}},
      gain);

  // 2. The angular projection of the potentials.
  local_operators.apply_shell_angular_projection(
      {{&log_metric.get(0), &log_metric.get(1), &log_metric.get(2),
        &log_metric.get(3), &log_metric.get(4), &get(*conformal_factor),
        &get(*lapse), &shift->get(0), &shift->get(1), &shift->get(2)}});
  if (shell_rotation.has_value()) {
    rotate_shell_components(*shell_rotation, false, trace_free_groups,
                            vector_groups);
  }
  if (min(get(*conformal_factor)) <= 0.0 or min(get(*lapse)) <= 0.0) {
    ERROR(
        "The angular projection of the potentials on a spherical-harmonic "
        "shell left a non-positive conformal factor or lapse: minima "
        << min(get(*conformal_factor)) << " and " << min(get(*lapse)));
  }

  // 3. The gradients of the projected potentials.
  Tags::PotentialRateTarget::type potentials{number_of_points};
  for (size_t c = 0; c < 5; ++c) {
    potentials.get(PotentialIndex::log_metric + c) = log_metric.get(c);
  }
  potentials.get(PotentialIndex::conformal_factor) = get(*conformal_factor);
  potentials.get(PotentialIndex::lapse) = get(*lapse);
  for (size_t i = 0; i < 3; ++i) {
    potentials.get(PotentialIndex::shift + i) = shift->get(i);
  }
  potential_gradients(q, potentials, mesh, inverse_jacobian);

  // 4. and 5. The recovery of w' at u' and q', and the physical fields.
  for (size_t s = 0; s < number_of_points; ++s) {
    const PotentialVector u_s = potentials_at(potentials, s);
    const GradientVector q_s = gradients_at(*q, s);
    LogMetricChart& chart = (*charts)[s];
    chart = LogMetricChart{stf_decode(&u_s[PotentialIndex::log_metric])};
    const PotentialVector gradient_rate = potential_rhs(
        chart, ShiftGradientTerms{chart, q_s}, u_s, VelocityVector{}, q_s, f);
    PotentialVector filtered_rate_minus_gradient_rate{};
    for (size_t c = 0; c < number_of_potentials; ++c) {
      gsl::at(filtered_rate_minus_gradient_rate, c) =
          rates.get(c)[s] - gsl::at(gradient_rate, c);
    }
    VelocityVector w_s = apply_rhs_inverse(
        u_s[PotentialIndex::lapse], u_s[PotentialIndex::conformal_factor],
        filtered_rate_minus_gradient_rate, f);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(w_s, VelocityIndex::gamma_hat + i) += z.get(i)[s];
    }
    for (size_t c = 0; c < 5; ++c) {
      a.get(c)[s] = gsl::at(w_s, VelocityIndex::a + c);
    }
    get(*trace_extrinsic_curvature)[s] =
        w_s[VelocityIndex::trace_extrinsic_curvature];
    get(*theta)[s] = w_s[VelocityIndex::theta];
    for (size_t i = 0; i < 3; ++i) {
      gamma_hat->get(i)[s] = gsl::at(w_s, VelocityIndex::gamma_hat + i);
      b->get(i)[s] = gsl::at(w_s, VelocityIndex::b + i);
    }
    const Matrix3 metric = chart.metric();
    const Matrix3 physical_a_tilde =
        0.5 * chart.tangent(stf_decode(&w_s[VelocityIndex::a]));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = i; j < 3; ++j) {
        conformal_metric->get(i, j)[s] = metric(i, j);
        a_tilde->get(i, j)[s] = physical_a_tilde(i, j);
      }
    }
  }
}
}  // namespace Ccz4::GradientProjection
