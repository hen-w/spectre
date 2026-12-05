// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadouts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NormalOperator.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection {
namespace {
using Vector3 = std::array<double, 3>;

double dot(const Vector3& a, const Vector3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vector3 matrix_times(const Matrix3& m, const Vector3& v) {
  Vector3 result{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result, i) = m(i, 0) * v[0] + m(i, 1) * v[1] + m(i, 2) * v[2];
  }
  return result;
}

double bilinear(const Vector3& a, const Matrix3& m, const Vector3& b) {
  return dot(a, matrix_times(m, b));
}

// a b^T + b a^T
Matrix3 symmetric_outer(const Vector3& a, const Vector3& b) {
  Matrix3 result{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result(i, j) =
          gsl::at(a, i) * gsl::at(b, j) + gsl::at(b, i) * gsl::at(a, j);
    }
  }
  return result;
}

Vector3 shift_of(const PotentialVector& u) {
  return {{u[PotentialIndex::shift], u[PotentialIndex::shift + 1],
           u[PotentialIndex::shift + 2]}};
}

// gamma = tilde_gamma / phi^2
Matrix3 spatial_metric(const LogMetricChart& chart, const PotentialVector& u) {
  return chart.metric() / square(u[PotentialIndex::conformal_factor]);
}

Matrix3 inverse_spatial_metric(const LogMetricChart& chart,
                               const PotentialVector& u) {
  return square(u[PotentialIndex::conformal_factor]) * chart.inverse_metric();
}

SpacetimeMatrix spacetime_metric(const LogMetricChart& chart,
                                 const PotentialVector& u) {
  const double lapse = u[PotentialIndex::lapse];
  const Vector3 shift = shift_of(u);
  const Matrix3 spatial = spatial_metric(chart, u);
  const Vector3 lowered_shift = matrix_times(spatial, shift);
  SpacetimeMatrix result{};
  result[0][0] = -square(lapse) + dot(shift, lowered_shift);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result[0], i + 1) = gsl::at(lowered_shift, i);
    gsl::at(result, i + 1)[0] = gsl::at(lowered_shift, i);
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(result, i + 1), j + 1) = spatial(i, j);
    }
  }
  return result;
}

SpacetimeMatrix inverse_spacetime_metric(const LogMetricChart& chart,
                                         const PotentialVector& u) {
  const double lapse = u[PotentialIndex::lapse];
  const double inverse_lapse_squared = 1.0 / square(lapse);
  const Vector3 shift = shift_of(u);
  const Matrix3 inverse_spatial = inverse_spatial_metric(chart, u);
  SpacetimeMatrix result{};
  result[0][0] = -inverse_lapse_squared;
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result[0], i + 1) = gsl::at(shift, i) * inverse_lapse_squared;
    gsl::at(result, i + 1)[0] = gsl::at(shift, i) * inverse_lapse_squared;
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(result, i + 1), j + 1) =
          inverse_spatial(i, j) -
          gsl::at(shift, i) * gsl::at(shift, j) * inverse_lapse_squared;
    }
  }
  return result;
}

// The second variation D^2 g[a, b] of the spacetime metric of the
// potentials, symmetric in a and b.
SpacetimeMatrix metric_second_variation(const LogMetricChart& chart,
                                        const PotentialVector& u,
                                        const PotentialVector& a,
                                        const PotentialVector& b) {
  const double phi = u[PotentialIndex::conformal_factor];
  const Vector3 shift = shift_of(u);
  const Matrix3 tilde = chart.metric();
  const Matrix3 a_h = stf_decode(&a[PotentialIndex::log_metric]);
  const Matrix3 b_h = stf_decode(&b[PotentialIndex::log_metric]);
  const Matrix3 d_tilde_a = chart.tangent(a_h);
  const Matrix3 d_tilde_b = chart.tangent(b_h);
  const double a_phi = a[PotentialIndex::conformal_factor];
  const double b_phi = b[PotentialIndex::conformal_factor];
  // gamma = tilde * phi^-2
  const Matrix3 spatial = tilde / square(phi);
  const Matrix3 d_spatial_a =
      d_tilde_a / square(phi) - 2.0 * a_phi / phi * spatial;
  const Matrix3 d_spatial_b =
      d_tilde_b / square(phi) - 2.0 * b_phi / phi * spatial;
  const Matrix3 dd_spatial =
      chart.second_derivative(a_h, b_h) / square(phi) -
      2.0 * (a_phi * d_tilde_b + b_phi * d_tilde_a) / cube(phi) +
      6.0 * a_phi * b_phi / square(square(phi)) * tilde;
  const Vector3 a_shift = shift_of(a);
  const Vector3 b_shift = shift_of(b);
  SpacetimeMatrix result{};
  const Vector3 dd_spatial_shift = matrix_times(dd_spatial, shift);
  const Vector3 d_spatial_a_b_shift = matrix_times(d_spatial_a, b_shift);
  const Vector3 d_spatial_b_a_shift = matrix_times(d_spatial_b, a_shift);
  result[0][0] = -2.0 * a[PotentialIndex::lapse] * b[PotentialIndex::lapse] +
                 dot(shift, dd_spatial_shift) +
                 2.0 * dot(shift, d_spatial_a_b_shift) +
                 2.0 * dot(shift, d_spatial_b_a_shift) +
                 2.0 * bilinear(a_shift, spatial, b_shift);
  for (size_t i = 0; i < 3; ++i) {
    const double value = gsl::at(dd_spatial_shift, i) +
                         gsl::at(d_spatial_a_b_shift, i) +
                         gsl::at(d_spatial_b_a_shift, i);
    gsl::at(result[0], i + 1) = value;
    gsl::at(result, i + 1)[0] = value;
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(result, i + 1), j + 1) = dd_spatial(i, j);
    }
  }
  return result;
}

// Gamma_{abc} = (d_b g_ac + d_c g_ab - d_a g_bc) / 2
SpacetimeRank3 lowered_christoffel(const SpacetimeRank3& first) {
  SpacetimeRank3 result{};
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = 0; b < 4; ++b) {
      for (size_t c = 0; c < 4; ++c) {
        gsl::at(gsl::at(gsl::at(result, a), b), c) =
            0.5 * (gsl::at(gsl::at(gsl::at(first, b), a), c) +
                   gsl::at(gsl::at(gsl::at(first, c), a), b) -
                   gsl::at(gsl::at(gsl::at(first, a), b), c));
      }
    }
  }
  return result;
}

// Gamma^a_{bc} = g^{ad} Gamma_{dbc}
SpacetimeRank3 raised_christoffel(const SpacetimeMatrix& inverse_metric,
                                  const SpacetimeRank3& lowered) {
  SpacetimeRank3 result{};
  for (size_t a = 0; a < 4; ++a) {
    for (size_t d = 0; d < 4; ++d) {
      const double inverse = gsl::at(gsl::at(inverse_metric, a), d);
      for (size_t b = 0; b < 4; ++b) {
        for (size_t c = 0; c < 4; ++c) {
          gsl::at(gsl::at(gsl::at(result, a), b), c) +=
              inverse * gsl::at(gsl::at(gsl::at(lowered, d), b), c);
        }
      }
    }
  }
  return result;
}

// sum_{bc} t[m][b][c] x^b y^c, for each m
SpacetimeVector contract_last_two(const SpacetimeRank3& t,
                                  const SpacetimeVector& x,
                                  const SpacetimeVector& y) {
  SpacetimeVector result{};
  for (size_t m = 0; m < 4; ++m) {
    for (size_t b = 0; b < 4; ++b) {
      for (size_t c = 0; c < 4; ++c) {
        gsl::at(result, m) += gsl::at(gsl::at(gsl::at(t, m), b), c) *
                              gsl::at(x, b) * gsl::at(y, c);
      }
    }
  }
  return result;
}

// sum x^c y^d p^a q^b second[c][d][a][b]
double contract_second(const SpacetimeRank4& second, const SpacetimeVector& x,
                       const SpacetimeVector& y, const SpacetimeVector& p,
                       const SpacetimeVector& q) {
  double result = 0.0;
  for (size_t c = 0; c < 4; ++c) {
    for (size_t d = 0; d < 4; ++d) {
      const double weight = gsl::at(x, c) * gsl::at(y, d);
      if (weight == 0.0) {
        continue;
      }
      const SpacetimeMatrix& block = gsl::at(gsl::at(second, c), d);
      double inner = 0.0;
      for (size_t a = 0; a < 4; ++a) {
        for (size_t b = 0; b < 4; ++b) {
          inner +=
              gsl::at(p, a) * gsl::at(gsl::at(block, a), b) * gsl::at(q, b);
        }
      }
      result += weight * inner;
    }
  }
  return result;
}

double spacetime_dot(const SpacetimeVector& a, const SpacetimeVector& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

void add_scaled(const gsl::not_null<TargetPoint*> result, const double factor,
                const TargetPoint& x) {
  for (size_t a = 0; a < number_of_velocities; ++a) {
    gsl::at(result->w, a) += factor * gsl::at(x.w, a);
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < number_of_potentials; ++a) {
      gsl::at(gsl::at(result->q, i), a) += factor * gsl::at(gsl::at(x.q, i), a);
    }
  }
}

// The physical readouts and gauge readouts of y with a given frame.
BoundaryReadoutVector readouts_in_frame(const LogMetricChart& chart,
                                        const PotentialVector& u,
                                        const BoundaryFrame& frame,
                                        const BoundaryPointGeometry& geometry,
                                        const TargetPoint& y, const double f) {
  const PhysicalBoundaryRows physical =
      boundary_physical_readouts(chart, u, frame, geometry, y, f);
  const std::array<double, 4> gauge =
      boundary_gauge_readouts(chart, u, frame, y, f);
  BoundaryReadoutVector result{};
  for (size_t k = 0; k < 6; ++k) {
    gsl::at(result, k) = gsl::at(physical, k);
  }
  for (size_t mu = 0; mu < 4; ++mu) {
    gsl::at(result, 6 + mu) = gsl::at(gauge, mu);
  }
  return result;
}

// The frame projection: the spatial constraint rows contracted with
// (s, e_1, e_2) and the gauge rows with (n, s, e_1, e_2).
BoundaryReadoutVector frame_projection(const BoundaryFrame& frame,
                                       const BoundaryReadoutVector& rows) {
  BoundaryReadoutVector result{};
  result[0] = rows[0];
  result[4] = rows[4];
  result[5] = rows[5];
  const std::array<const SpacetimeVector*, 3> spatial_axes{
      {&frame.spatial_normal, &frame.screen[0], &frame.screen[1]}};
  for (size_t axis = 0; axis < 3; ++axis) {
    double value = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      value +=
          gsl::at(*gsl::at(spatial_axes, axis), i + 1) * gsl::at(rows, 1 + i);
    }
    gsl::at(result, 1 + axis) = value;
  }
  const std::array<const SpacetimeVector*, 4> spacetime_axes{
      {&frame.normal, &frame.spatial_normal, &frame.screen[0],
       &frame.screen[1]}};
  for (size_t axis = 0; axis < 4; ++axis) {
    double value = 0.0;
    for (size_t mu = 0; mu < 4; ++mu) {
      value +=
          gsl::at(*gsl::at(spacetime_axes, axis), mu) * gsl::at(rows, 6 + mu);
    }
    gsl::at(result, 6 + axis) = value;
  }
  return result;
}
}  // namespace

void check_boundary_characteristic_regime(const LogMetricChart& chart,
                                          const PotentialVector& u,
                                          const std::array<double, 3>& normal,
                                          const double f,
                                          const char* const context) {
  const double lapse = u[PotentialIndex::lapse];
  const double phi = u[PotentialIndex::conformal_factor];
  if (not(lapse > 0.0 and phi > 0.0 and f > 0.0)) {
    ERROR("The constraint-radiation-preserving boundary ("
          << context
          << ") requires a positive lapse, conformal factor and Gamma-driver "
             "parameter, but got lapse "
          << lapse << ", conformal factor " << phi << " and f " << f);
  }
  const double m =
      std::sqrt(dot(matrix_times(chart.inverse_metric(), normal), normal));
  const double v = dot(shift_of(u), normal) / m;
  const double light = lapse * phi;
  const double lapse_speed = phi * std::sqrt(2.0 * lapse);
  if (not(std::abs(v) < light and std::abs(v) < lapse_speed)) {
    ERROR("The constraint-radiation-preserving boundary ("
          << context
          << ") requires exactly ten incoming characteristic fields, i.e. "
             "|beta^i N_i| / m < lapse * phi and < phi * sqrt(2 lapse) with "
             "m = sqrt(tilde_gamma^{ij} N_i N_j), but got the normal "
             "advection speed "
          << v << ", lapse * phi = " << light
          << " and phi * sqrt(2 lapse) = " << lapse_speed);
  }
}

BoundaryFrame boundary_frame(const LogMetricChart& chart,
                             const PotentialVector& u,
                             const BoundaryPointGeometry& geometry) {
  const double lapse = u[PotentialIndex::lapse];
  const Vector3 shift = shift_of(u);
  const Matrix3 spatial = spatial_metric(chart, u);
  const Matrix3 inverse_spatial = inverse_spatial_metric(chart, u);
  const Vector3& normal = geometry.normal;
  const Vector3 raised_normal = matrix_times(inverse_spatial, normal);
  const double normal_norm = std::sqrt(dot(raised_normal, normal));

  BoundaryFrame frame{};
  frame.normal[0] = 1.0 / lapse;
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(frame.normal, i + 1) = -gsl::at(shift, i) / lapse;
    gsl::at(frame.spatial_normal, i + 1) =
        gsl::at(raised_normal, i) / normal_norm;
  }

  // The physical screen e_A = t_B (h^{-1/2})_{BA}, with the closed form of
  // the inverse square root of a symmetric positive-definite 2x2 matrix.
  const auto& tangents = geometry.tangents;
  const double h_00 = bilinear(tangents[0], spatial, tangents[0]);
  const double h_01 = bilinear(tangents[0], spatial, tangents[1]);
  const double h_11 = bilinear(tangents[1], spatial, tangents[1]);
  const double root_determinant = std::sqrt(h_00 * h_11 - square(h_01));
  const double root_trace = std::sqrt(h_00 + h_11 + 2.0 * root_determinant);
  const double denominator = root_determinant * root_trace;
  const std::array<std::array<double, 2>, 2> inverse_root{
      {{{(h_11 + root_determinant) / denominator, -h_01 / denominator}},
       {{-h_01 / denominator, (h_00 + root_determinant) / denominator}}}};
  for (size_t screen_index = 0; screen_index < 2; ++screen_index) {
    for (size_t i = 0; i < 3; ++i) {
      double value = 0.0;
      for (size_t tangent_index = 0; tangent_index < 2; ++tangent_index) {
        value += gsl::at(gsl::at(tangents, tangent_index), i) *
                 gsl::at(gsl::at(inverse_root, tangent_index), screen_index);
      }
      gsl::at(gsl::at(frame.screen, screen_index), i + 1) = value;
    }
  }

  for (size_t a = 0; a < 4; ++a) {
    gsl::at(frame.null_vector, a) =
        gsl::at(frame.normal, a) + gsl::at(frame.spatial_normal, a);
  }
  const SpacetimeMatrix metric = spacetime_metric(chart, u);
  for (size_t a = 0; a < 4; ++a) {
    gsl::at(frame.lowered_normal, a) =
        spacetime_dot(gsl::at(metric, a), frame.normal);
  }
  frame.incoming_light_speed = dot(shift, normal) + lapse * normal_norm;
  return frame;
}

SpacetimeMatrix metric_variation(const LogMetricChart& chart,
                                 const PotentialVector& u,
                                 const PotentialVector& delta_u) {
  const double phi = u[PotentialIndex::conformal_factor];
  const double lapse = u[PotentialIndex::lapse];
  const Vector3 shift = shift_of(u);
  const Matrix3 spatial = spatial_metric(chart, u);
  const Matrix3 d_spatial =
      chart.tangent(stf_decode(&delta_u[PotentialIndex::log_metric])) /
          square(phi) -
      2.0 * delta_u[PotentialIndex::conformal_factor] / phi * spatial;
  const Vector3 d_shift = shift_of(delta_u);
  const Vector3 d_spatial_shift = matrix_times(d_spatial, shift);
  const Vector3 spatial_d_shift = matrix_times(spatial, d_shift);
  SpacetimeMatrix result{};
  result[0][0] = -2.0 * lapse * delta_u[PotentialIndex::lapse] +
                 dot(shift, d_spatial_shift) +
                 2.0 * dot(shift, spatial_d_shift);
  for (size_t i = 0; i < 3; ++i) {
    const double value =
        gsl::at(d_spatial_shift, i) + gsl::at(spatial_d_shift, i);
    gsl::at(result[0], i + 1) = value;
    gsl::at(result, i + 1)[0] = value;
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(result, i + 1), j + 1) = d_spatial(i, j);
    }
  }
  return result;
}

SpacetimeJet spacetime_jet(
    const LogMetricChart& chart, const PotentialVector& u, const TargetPoint& y,
    const TargetPoint& y_t,
    const std::array<TargetPoint, 3>& spatial_derivatives, const double f) {
  const ShiftGradientTerms shift_terms{chart, y.q};
  // First derivatives of the potentials: d_t u = R(u, w, q), d_i u = q_i.
  std::array<PotentialVector, 4> du{};
  du[0] = potential_rhs(chart, shift_terms, u, y.w, y.q, f);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(du, i + 1) = gsl::at(y.q, i);
  }
  const std::array<const TargetPoint*, 4> dy{{&y_t, &spatial_derivatives[0],
                                              &spatial_derivatives[1],
                                              &spatial_derivatives[2]}};
  // Second derivatives: d_a d_t u = d_t d_a u = R_u d_a u + R(u, d_a w, d_a q)
  // and d_i d_j u = d_i q_j, in this order.
  std::array<std::array<PotentialVector, 4>, 4> ddu{};
  for (size_t c = 0; c < 4; ++c) {
    const PotentialVector lower_order = potential_rhs_potential_derivative(
        chart, shift_terms, u, y.w, y.q, gsl::at(du, c));
    const PotentialVector principal =
        potential_rhs(chart, u, gsl::at(dy, c)->w, gsl::at(dy, c)->q, f);
    for (size_t a = 0; a < number_of_potentials; ++a) {
      const double value = gsl::at(lower_order, a) + gsl::at(principal, a);
      gsl::at(gsl::at(gsl::at(ddu, c), 0), a) = value;
      gsl::at(gsl::at(ddu[0], c), a) = value;
    }
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(ddu, i + 1), j + 1) =
          gsl::at(gsl::at(spatial_derivatives, i).q, j);
    }
  }

  SpacetimeJet jet{};
  jet.metric = spacetime_metric(chart, u);
  jet.inverse_metric = inverse_spacetime_metric(chart, u);
  for (size_t c = 0; c < 4; ++c) {
    gsl::at(jet.first, c) = metric_variation(chart, u, gsl::at(du, c));
    for (size_t d = 0; d < 4; ++d) {
      gsl::at(gsl::at(jet.second, c), d) =
          metric_variation(chart, u, gsl::at(gsl::at(ddu, c), d));
    }
  }
  for (size_t c = 0; c < 4; ++c) {
    for (size_t d = c; d < 4; ++d) {
      const SpacetimeMatrix quadratic =
          metric_second_variation(chart, u, gsl::at(du, c), gsl::at(du, d));
      for (size_t a = 0; a < 4; ++a) {
        for (size_t b = 0; b < 4; ++b) {
          const double value = gsl::at(gsl::at(quadratic, a), b);
          gsl::at(gsl::at(gsl::at(gsl::at(jet.second, c), d), a), b) += value;
          if (d != c) {
            gsl::at(gsl::at(gsl::at(gsl::at(jet.second, d), c), a), b) += value;
          }
        }
      }
    }
  }

  // The Z4 covector and its derivatives.
  const double lapse = u[PotentialIndex::lapse];
  const Vector3 shift = shift_of(u);
  const double theta = y.w[VelocityIndex::theta];
  const Matrix3 tilde = chart.metric();
  const Matrix3 inverse_tilde = chart.inverse_metric();
  std::array<Matrix3, 4> d_tilde{};
  for (size_t c = 0; c < 4; ++c) {
    gsl::at(d_tilde, c) =
        chart.tangent(stf_decode(&gsl::at(du, c)[PotentialIndex::log_metric]));
  }
  // d_c d_j tilde_gamma for spatial j, in this order.
  std::array<std::array<Matrix3, 3>, 4> dd_tilde{};
  for (size_t c = 0; c < 4; ++c) {
    for (size_t j = 0; j < 3; ++j) {
      gsl::at(gsl::at(dd_tilde, c), j) =
          chart.tangent(stf_decode(
              &gsl::at(gsl::at(ddu, c), j + 1)[PotentialIndex::log_metric])) +
          chart.second_derivative(
              stf_decode(&gsl::at(du, c)[PotentialIndex::log_metric]),
              stf_decode(&gsl::at(du, j + 1)[PotentialIndex::log_metric]));
    }
  }
  Vector3 z_spatial{};
  for (size_t i = 0; i < 3; ++i) {
    double value = 0.0;
    for (size_t j = 0; j < 3; ++j) {
      value += tilde(i, j) * gsl::at(y.w, VelocityIndex::gamma_hat + j);
      for (size_t k = 0; k < 3; ++k) {
        value -= inverse_tilde(j, k) * gsl::at(d_tilde, j + 1)(i, k);
      }
    }
    gsl::at(z_spatial, i) = 0.5 * value;
    gsl::at(jet.z, i + 1) = gsl::at(z_spatial, i);
  }
  jet.z[0] = dot(shift, z_spatial) - lapse * theta;
  for (size_t c = 0; c < 4; ++c) {
    const Matrix3 d_inverse_tilde =
        -inverse_tilde * gsl::at(d_tilde, c) * inverse_tilde;
    const TargetPoint& dy_c = *gsl::at(dy, c);
    for (size_t i = 0; i < 3; ++i) {
      double value = 0.0;
      for (size_t j = 0; j < 3; ++j) {
        value += gsl::at(d_tilde, c)(i, j) *
                     gsl::at(y.w, VelocityIndex::gamma_hat + j) +
                 tilde(i, j) * gsl::at(dy_c.w, VelocityIndex::gamma_hat + j);
        for (size_t k = 0; k < 3; ++k) {
          value -= d_inverse_tilde(j, k) * gsl::at(d_tilde, j + 1)(i, k) +
                   inverse_tilde(j, k) * gsl::at(gsl::at(dd_tilde, c), j)(i, k);
        }
      }
      gsl::at(gsl::at(jet.d_z, c), i + 1) = 0.5 * value;
    }
    double d_z_t = -gsl::at(du, c)[PotentialIndex::lapse] * theta -
                   lapse * dy_c.w[VelocityIndex::theta];
    for (size_t i = 0; i < 3; ++i) {
      d_z_t +=
          gsl::at(du, c)[PotentialIndex::shift + i] * gsl::at(z_spatial, i) +
          gsl::at(shift, i) * gsl::at(gsl::at(jet.d_z, c), i + 1);
    }
    gsl::at(jet.d_z, c)[0] = d_z_t;
  }
  return jet;
}

double boundary_expansion(const LogMetricChart& chart, const PotentialVector& u,
                          const SpacetimeJet& jet, const BoundaryFrame& frame,
                          const BoundaryPointGeometry& geometry) {
  const double lapse = u[PotentialIndex::lapse];
  const Matrix3 inverse_spatial = inverse_spatial_metric(chart, u);
  const Vector3& normal = geometry.normal;
  const Vector3 raised_normal = matrix_times(inverse_spatial, normal);
  const double normal_norm = std::sqrt(dot(raised_normal, normal));
  const SpacetimeRank3 lowered = lowered_christoffel(jet.first);
  double result = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      // N_k Gamma^k_ij = (gamma^{kl} N_k) Gamma_{lij}, spatial.
      double normal_christoffel = 0.0;
      for (size_t l = 0; l < 3; ++l) {
        normal_christoffel +=
            gsl::at(raised_normal, l) *
            gsl::at(gsl::at(gsl::at(lowered, l + 1), i + 1), j + 1);
      }
      const double hessian =
          ((i == j ? 1.0 : 0.0) - gsl::at(normal, i) * gsl::at(normal, j)) /
              geometry.radius -
          normal_christoffel;
      double time_christoffel = 0.0;
      for (size_t d = 0; d < 4; ++d) {
        time_christoffel += gsl::at(jet.inverse_metric[0], d) *
                            gsl::at(gsl::at(gsl::at(lowered, d), i + 1), j + 1);
      }
      const double extrinsic_curvature = -lapse * time_christoffel;
      const double screen_metric =
          inverse_spatial(i, j) - gsl::at(frame.spatial_normal, i + 1) *
                                      gsl::at(frame.spatial_normal, j + 1);
      result += screen_metric * (hessian / normal_norm - extrinsic_curvature);
    }
  }
  return 0.5 * result;
}

PhysicalBoundaryRows boundary_physical_residuals(const SpacetimeJet& jet,
                                                 const BoundaryFrame& frame,
                                                 const double chi,
                                                 const double kappa_1) {
  const SpacetimeRank3 lowered = lowered_christoffel(jet.first);
  const SpacetimeRank3 raised = raised_christoffel(jet.inverse_metric, lowered);
  const SpacetimeVector& k = frame.null_vector;

  // C_b = k^a nabla_a Z_b + chi Z_b + kappa_1/2 [Z_b + n_b (Theta - Z_s)]
  const double theta = -spacetime_dot(frame.normal, jet.z);
  const double z_s = spacetime_dot(frame.spatial_normal, jet.z);
  SpacetimeVector constraint{};
  for (size_t b = 0; b < 4; ++b) {
    double transport = 0.0;
    for (size_t a = 0; a < 4; ++a) {
      double covariant = gsl::at(gsl::at(jet.d_z, a), b);
      for (size_t m = 0; m < 4; ++m) {
        covariant -=
            gsl::at(gsl::at(gsl::at(raised, m), a), b) * gsl::at(jet.z, m);
      }
      transport += gsl::at(k, a) * covariant;
    }
    gsl::at(constraint, b) =
        transport + chi * gsl::at(jet.z, b) +
        0.5 * kappa_1 *
            (gsl::at(jet.z, b) +
             gsl::at(frame.lowered_normal, b) * (theta - z_s));
  }

  // T_AB = R_abcd k^a e_A^b k^c e_B^d.
  const SpacetimeVector lowered_kk = contract_last_two(lowered, k, k);
  std::array<std::array<double, 2>, 2> tidal{};
  for (size_t screen_a = 0; screen_a < 2; ++screen_a) {
    const SpacetimeVector& e = gsl::at(frame.screen, screen_a);
    const SpacetimeVector raised_ek = contract_last_two(raised, e, k);
    for (size_t screen_b = 0; screen_b < 2; ++screen_b) {
      const SpacetimeVector& e_prime = gsl::at(frame.screen, screen_b);
      double value = 0.5 * (contract_second(jet.second, e, k, k, e_prime) +
                            contract_second(jet.second, k, e_prime, e, k) -
                            contract_second(jet.second, e, e_prime, k, k) -
                            contract_second(jet.second, k, k, e, e_prime));
      const SpacetimeVector lowered_k_e_prime =
          contract_last_two(lowered, k, e_prime);
      const SpacetimeVector raised_e_e_prime =
          contract_last_two(raised, e, e_prime);
      value += spacetime_dot(lowered_k_e_prime, raised_ek) -
               spacetime_dot(lowered_kk, raised_e_e_prime);
      gsl::at(gsl::at(tidal, screen_a), screen_b) = value;
    }
  }

  PhysicalBoundaryRows rows{};
  rows[0] = -spacetime_dot(frame.normal, constraint);
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(rows, 1 + i) = gsl::at(constraint, i + 1);
  }
  // -2 R_+ and -2 R_x with R_+ = (T_11 - T_22) / sqrt(2) and
  // R_x = (T_12 + T_21) / sqrt(2).
  rows[4] = -std::sqrt(2.0) * (tidal[0][0] - tidal[1][1]);
  rows[5] = -std::sqrt(2.0) * (tidal[0][1] + tidal[1][0]);
  return rows;
}

namespace {
PhysicalBoundaryRows physical_readout_numerator(
    const LogMetricChart& chart, const PotentialVector& u,
    const BoundaryFrame& frame, const BoundaryPointGeometry& geometry,
    const TargetPoint& y, const double f) {
  // A_N maps any trace into velocities and normal gradients. These are
  // their six incoming light combinations in the conformal normal frame.
  const auto flux = normal_flux(chart, u, geometry.normal, y.w, y.q, f);
  const double phi = u[PotentialIndex::conformal_factor];
  const double lapse = u[PotentialIndex::lapse];
  const double light = lapse * phi;
  const double m = std::sqrt(
      bilinear(geometry.normal, chart.inverse_metric(), geometry.normal));
  const double scale = lapse * cube(phi) * m;

  const auto spatial = [phi](const SpacetimeVector& v) {
    return Vector3{{v[1] / phi, v[2] / phi, v[3] / phi}};
  };
  const Vector3 s = spatial(frame.spatial_normal);
  const Vector3 e1 = spatial(frame.screen[0]);
  const Vector3 e2 = spatial(frame.screen[1]);
  const Matrix3 metric = chart.metric();
  const Matrix3 a = 0.5 * chart.tangent(stf_decode(&flux[VelocityIndex::a]));
  const Matrix3 h =
      0.5 * m *
      chart.tangent(
          stf_decode(&flux[number_of_velocities + PotentialIndex::log_metric]));
  const Vector3 gamma = matrix_times(
      metric,
      {{flux[VelocityIndex::gamma_hat], flux[VelocityIndex::gamma_hat + 1],
        flux[VelocityIndex::gamma_hat + 2]}});
  const double log_phi_gradient =
      m * flux[number_of_velocities + PotentialIndex::conformal_factor] / phi;
  const double theta = flux[VelocityIndex::theta];
  const double trace_minus_two_theta =
      flux[VelocityIndex::trace_extrinsic_curvature] - 2.0 * theta;
  const double gamma_s = dot(s, gamma);
  const double theta_mode = theta / (lapse * square(phi)) +
                            (gamma_s + 4.0 * log_phi_gradient) / (2.0 * light);
  const double scalar_light_mode =
      -(1.5 * bilinear(s, a, s) - trace_minus_two_theta) / (2.0 * light * phi) +
      (1.5 * bilinear(s, h, s) - gamma_s - log_phi_gradient) / (2.0 * light);
  const double normal_readout =
      -scale * (theta_mode + 4.0 * scalar_light_mode) / 3.0;
  // h - a/phi carries the transverse vector and radiation combinations.
  const Matrix3 tensor = h - a / phi;
  const auto transverse = [&](const Vector3& e) {
    return -scale * (bilinear(e, tensor, s) - 0.5 * dot(e, gamma)) / light;
  };
  const double first = transverse(e1);
  const double second = transverse(e2);
  Vector3 physical{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(physical, i) = (normal_readout * gsl::at(s, i) +
                            first * gsl::at(e1, i) + second * gsl::at(e2, i)) /
                           phi;
  }
  const auto covector = matrix_times(metric, physical);
  const double radiation = 4.0 * scale / (light * std::sqrt(2.0));
  return {{scale * theta_mode, covector[0], covector[1], covector[2],
           radiation * (bilinear(e1, tensor, e1) - bilinear(e2, tensor, e2)),
           2.0 * radiation * bilinear(e1, tensor, e2)}};
}
}  // namespace

PhysicalBoundaryRows boundary_physical_readouts(
    const LogMetricChart& chart, const PotentialVector& u,
    const BoundaryFrame& frame, const BoundaryPointGeometry& geometry,
    const TargetPoint& y, const double f) {
  PhysicalBoundaryRows result =
      physical_readout_numerator(chart, u, frame, geometry, y, f);
  for (double& component : result) {
    component /= frame.incoming_light_speed;
  }
  return result;
}

std::array<double, 4> boundary_gauge_readouts(const LogMetricChart& chart,
                                              const PotentialVector& u,
                                              const BoundaryFrame& frame,
                                              const TargetPoint& y,
                                              const double f) {
  SpacetimeRank3 first{};
  first[0] = metric_variation(chart, u, potential_rhs(chart, u, y.w, y.q, f));
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(first, i + 1) = metric_variation(chart, u, gsl::at(y.q, i));
  }
  return contract_last_two(lowered_christoffel(first), frame.null_vector,
                           frame.null_vector);
}

BoundaryReadoutVector boundary_readouts(const LogMetricChart& chart,
                                        const PotentialVector& u,
                                        const BoundaryPointGeometry& geometry,
                                        const TargetPoint& y, const double f) {
  return readouts_in_frame(chart, u, boundary_frame(chart, u, geometry),
                           geometry, y, f);
}

TargetPoint boundary_exterior_trace(const LogMetricChart& chart,
                                    const PotentialVector& u,
                                    const BoundaryPointGeometry& geometry,
                                    const TargetPoint& y,
                                    const BoundaryReadoutVector& readouts,
                                    const double f) {
  check_boundary_characteristic_regime(chart, u, geometry.normal, f,
                                       "exterior trace");
  const BoundaryFrame frame = boundary_frame(chart, u, geometry);
  const auto interior = readouts_in_frame(chart, u, frame, geometry, y, f);
  BoundaryReadoutVector mismatch{};
  for (size_t k = 0; k < mismatch.size(); ++k) {
    gsl::at(mismatch, k) = gsl::at(readouts, k) - gsl::at(interior, k);
  }
  const auto frame_mismatch = frame_projection(frame, mismatch);
  const double phi = u[PotentialIndex::conformal_factor];
  const double lapse = u[PotentialIndex::lapse];
  const double normal_magnitude = std::sqrt(
      bilinear(geometry.normal, chart.inverse_metric(), geometry.normal));
  const double normal_advection =
      dot(shift_of(u), geometry.normal) / normal_magnitude;
  const double light = lapse * phi;
  const double slicing = phi * std::sqrt(2.0 * lapse);
  const double shift =
      0.5 * normal_advection +
      std::sqrt(0.25 * square(normal_advection) + 4.0 * f / 3.0);
  const double transverse =
      0.5 * normal_advection + std::sqrt(0.25 * square(normal_advection) + f);
  const double constraint_scale = light * square(phi) * normal_magnitude;
  BoundaryReadoutVector amplitude{};
  amplitude[0] = frame_mismatch[0] / constraint_scale;
  amplitude[1] =
      -(3.0 * frame_mismatch[1] / constraint_scale + amplitude[0]) / 4.0;
  amplitude[2] = -frame_mismatch[2] / (2.0 * constraint_scale);
  amplitude[3] = -frame_mismatch[3] / (2.0 * constraint_scale);
  amplitude[4] = frame_mismatch[4] / (8.0 * constraint_scale);
  amplitude[5] = frame_mismatch[5] / (8.0 * constraint_scale);

  // The time projection G_n fixes the lapse. Pure shifts have G_n=0.
  amplitude[6] = (light * phi * (amplitude[0] - 2.0 * amplitude[1]) / 3.0 -
                  frame_mismatch[6]) /
                 square(phi + slicing / lapse);
  const double theta = 0.5 * light * phi * amplitude[0];
  const double trace_minus_two_theta = -square(phi) * amplitude[6];
  const double gamma_theta = -(2.0 / 3.0) * lapse * theta / (light + shift);
  const double gamma_lapse =
      -(4.0 / 3.0) * lapse * trace_minus_two_theta / (slicing + shift);
  // The radial gauge of the adapted Theta and lapse columns includes the
  // longitudinal-shift contribution to their time derivative.
  const double theta_gradient = light * amplitude[0];
  const double lapse_gradient = slicing * amplitude[6];
  const double known_radial_gauge =
      2.0 * light * phi * amplitude[1] +
      1.5 * phi * (1.5 * gamma_theta - theta_gradient / 6.0) +
      (slicing / lapse + 0.5 * phi) * 1.5 * gamma_lapse +
      phi * lapse_gradient / lapse +
      (gamma_theta + gamma_lapse) / lapse * (f / light + 1.5 * shift);
  amplitude[7] =
      (frame_mismatch[7] - known_radial_gauge) /
      (0.75 * shift / phi * square(phi + (shift - normal_advection) / lapse));
  const double transverse_gauge =
      transverse / phi * square(phi + (transverse - normal_advection) / lapse);
  amplitude[8] =
      (frame_mismatch[8] - 4.0 * light * phi * amplitude[2]) / transverse_gauge;
  amplitude[9] =
      (frame_mismatch[9] - 4.0 * light * phi * amplitude[3]) / transverse_gauge;

  // Transform the combined incoming correction back to chart variables.
  const Matrix3 root = chart.sqrt_metric();
  const Matrix3 inverse_root = chart.inverse_sqrt_metric();
  Vector3 n = matrix_times(inverse_root, geometry.normal);
  for (auto& component : n) {
    component /= normal_magnitude;
  }
  const auto isotropic_screen = [&root, phi](const SpacetimeVector& e) {
    auto tangent = matrix_times(root, {{e[1], e[2], e[3]}});
    for (auto& component : tangent) {
      component /= phi;
    }
    return tangent;
  };
  const auto e1 = isotropic_screen(frame.screen[0]);
  const auto e2 = isotropic_screen(frame.screen[1]);
  Matrix3 normal_stf{};
  Vector3 vector_light{}, transverse_shift{}, isotropic_gamma{},
      isotropic_shift{};
  const double normal_gamma = gamma_theta + gamma_lapse + shift * amplitude[7];
  const double log_phi_gradient = (theta_gradient - normal_gamma) / 4.0;
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(vector_light, i) =
        amplitude[2] * gsl::at(e1, i) + amplitude[3] * gsl::at(e2, i);
    gsl::at(transverse_shift, i) =
        amplitude[8] * gsl::at(e1, i) + amplitude[9] * gsl::at(e2, i);
    gsl::at(isotropic_gamma, i) = normal_gamma * gsl::at(n, i) +
                                  transverse * gsl::at(transverse_shift, i);
    gsl::at(isotropic_shift, i) =
        f * (amplitude[7] * gsl::at(n, i) + gsl::at(transverse_shift, i));
    for (size_t j = 0; j < 3; ++j) {
      normal_stf(i, j) =
          gsl::at(n, i) * gsl::at(n, j) - (i == j ? 1.0 / 3.0 : 0.0);
    }
  }
  const Matrix3 light_shape =
      amplitude[1] * normal_stf + symmetric_outer(n, vector_light) +
      (0.5 * amplitude[4] *
           (symmetric_outer(e1, e1) - symmetric_outer(e2, e2)) +
       amplitude[5] * symmetric_outer(e1, e2)) /
          std::sqrt(2.0);
  const auto transform = [&](const Matrix3& iso) {
    return stf_encode(2.0 * chart.inverse_tangent(root * iso * root));
  };
  const auto curvature = transform(-light * phi * light_shape +
                                   trace_minus_two_theta * normal_stf);
  const auto gradient = transform(
      light * light_shape + (normal_gamma + log_phi_gradient) * normal_stf +
      0.5 * transverse * symmetric_outer(n, transverse_shift));
  const auto gamma_hat = matrix_times(inverse_root, isotropic_gamma);
  const auto delta_shift = matrix_times(inverse_root, isotropic_shift);
  TargetPoint result = y;
  PotentialVector normal_gradient{};
  for (size_t i = 0; i < 5; ++i) {
    gsl::at(result.w, VelocityIndex::a + i) += gsl::at(curvature, i);
    gsl::at(normal_gradient, PotentialIndex::log_metric + i) =
        gsl::at(gradient, i);
  }
  result.w[VelocityIndex::trace_extrinsic_curvature] +=
      trace_minus_two_theta + 2.0 * theta;
  result.w[VelocityIndex::theta] += theta;
  normal_gradient[PotentialIndex::conformal_factor] = phi * log_phi_gradient;
  normal_gradient[PotentialIndex::lapse] = lapse_gradient;
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result.w, VelocityIndex::gamma_hat + i) += gsl::at(gamma_hat, i);
    gsl::at(result.w, VelocityIndex::b + i) += gsl::at(gamma_hat, i);
    gsl::at(normal_gradient, PotentialIndex::shift + i) =
        gsl::at(delta_shift, i);
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t k = 0; k < normal_gradient.size(); ++k) {
      gsl::at(gsl::at(result.q, i), k) += gsl::at(geometry.normal, i) /
                                          normal_magnitude *
                                          gsl::at(normal_gradient, k);
    }
  }
  return result;
}

PhysicalBoundaryRows boundary_physical_readout_derivative(
    const LogMetricChart& chart, const BoundaryFrame& frame,
    const PotentialVector& u, const BoundaryPointGeometry& geometry,
    const TargetPoint& y, const PotentialVector& delta_u, const double f) {
  double relative_size = 0.0;
  for (size_t a = 0; a < number_of_potentials; ++a) {
    const double scale =
        (a == PotentialIndex::conformal_factor or a == PotentialIndex::lapse)
            ? gsl::at(u, a)
            : 1.0;
    relative_size =
        std::max(relative_size, std::abs(gsl::at(delta_u, a)) / scale);
  }
  if (relative_size == 0.0) {
    return {};
  }
  // Differentiate the smooth numerator; the six evaluations never divide by
  // a perturbed incoming speed, which could cross zero near a sonic point.
  constexpr double step = 1.e-3;
  const auto numerator_at = [&](const double offset) {
    PotentialVector shifted = u;
    for (size_t a = 0; a < number_of_potentials; ++a) {
      gsl::at(shifted, a) +=
          offset * step * (gsl::at(delta_u, a) / relative_size);
    }
    const LogMetricChart shifted_chart{
        stf_decode(&shifted[PotentialIndex::log_metric])};
    return physical_readout_numerator(
        shifted_chart, shifted,
        boundary_frame(shifted_chart, shifted, geometry), geometry, y, f);
  };
  const auto plus_1 = numerator_at(1.);
  const auto minus_1 = numerator_at(-1.);
  const auto plus_2 = numerator_at(2.);
  const auto minus_2 = numerator_at(-2.);
  const auto plus_3 = numerator_at(3.);
  const auto minus_3 = numerator_at(-3.);

  // d(lambda) for lambda = beta.N + alpha phi sqrt(N tilde_gamma^-1 N).
  const double alpha = u[PotentialIndex::lapse];
  const double phi = u[PotentialIndex::conformal_factor];
  const auto raised_normal =
      matrix_times(chart.inverse_metric(), geometry.normal);
  const double m = std::sqrt(dot(raised_normal, geometry.normal));
  const Matrix3 metric_rate =
      chart.tangent(stf_decode(&delta_u[PotentialIndex::log_metric]));
  const double speed_rate =
      dot(shift_of(delta_u), geometry.normal) +
      m * (phi * delta_u[PotentialIndex::lapse] +
           alpha * delta_u[PotentialIndex::conformal_factor]) -
      0.5 * alpha * phi * bilinear(raised_normal, metric_rate, raised_normal) /
          m;
  auto result = boundary_physical_readouts(chart, u, frame, geometry, y, f);
  for (size_t k = 0; k < result.size(); ++k) {
    const double numerator_rate =
        (45.0 * (gsl::at(plus_1, k) - gsl::at(minus_1, k)) -
         9.0 * (gsl::at(plus_2, k) - gsl::at(minus_2, k)) +
         (gsl::at(plus_3, k) - gsl::at(minus_3, k))) *
        (relative_size / (60.0 * step));
    gsl::at(result, k) = (numerator_rate - gsl::at(result, k) * speed_rate) /
                         frame.incoming_light_speed;
  }
  return result;
}

BoundaryReadoutVector boundary_readout_time_derivatives(
    const LogMetricChart& chart, const PotentialVector& u,
    const BoundaryPointGeometry& geometry, const TargetPoint& y,
    const std::array<TargetPoint, 3>& tangential_derivatives,
    const TargetPoint& provisional_target, const PotentialVector& fitted_rate,
    const double kappa_1, const double f) {
  const BoundaryFrame frame = boundary_frame(chart, u, geometry);
  const Vector3& normal = geometry.normal;

  // d_0: zero velocity and pure normal gradient derivatives, and the mixed
  // derivatives d_N q_j = d_j (N^k q_k) at fixed N.
  TargetPoint d_0{};
  for (size_t j = 0; j < 3; ++j) {
    for (size_t a = 0; a < number_of_potentials; ++a) {
      double value = 0.0;
      for (size_t k = 0; k < 3; ++k) {
        value += gsl::at(normal, k) *
                 gsl::at(gsl::at(gsl::at(tangential_derivatives, j).q, k), a);
      }
      gsl::at(gsl::at(d_0.q, j), a) = value;
    }
  }
  std::array<TargetPoint, 3> spatial_derivatives = tangential_derivatives;
  for (size_t i = 0; i < 3; ++i) {
    add_scaled(make_not_null(&gsl::at(spatial_derivatives, i)),
               gsl::at(normal, i), d_0);
  }
  TargetPoint y_t{};
  apply_normal_matrix(make_not_null(&y_t.w), make_not_null(&y_t.q), chart, u,
                      normal, d_0.w, d_0.q, f);
  add_scaled(make_not_null(&y_t), 1.0, provisional_target);

  const SpacetimeJet jet =
      spacetime_jet(chart, u, y, y_t, spatial_derivatives, f);
  const double chi = boundary_expansion(chart, u, jet, frame, geometry);
  const PhysicalBoundaryRows residuals =
      boundary_physical_residuals(jet, frame, chi, kappa_1);
  const PhysicalBoundaryRows transported =
      boundary_physical_readouts(chart, u, frame, geometry, y_t, f);
  const PhysicalBoundaryRows readout_change =
      boundary_physical_readout_derivative(chart, frame, u, geometry, y,
                                           fitted_rate, f);

  BoundaryReadoutVector result{};
  for (size_t k = 0; k < 6; ++k) {
    gsl::at(result, k) = gsl::at(transported, k) -
                         frame.incoming_light_speed * gsl::at(residuals, k) +
                         gsl::at(readout_change, k);
  }
  const SpacetimeMatrix metric_rate = metric_variation(chart, u, fitted_rate);
  for (size_t mu = 0; mu < 4; ++mu) {
    gsl::at(result, 6 + mu) =
        -chi * spacetime_dot(gsl::at(metric_rate, mu), frame.null_vector);
  }
  return result;
}
}  // namespace Ccz4::GradientProjection
