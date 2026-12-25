// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <utility>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadouts.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryCorrections/UpwindGradientProjection.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NormalOperator.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Framework/Pypp.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;
using gp::TargetPoint;
const std::string module = "BoundaryReadoutsReference";

gp::LogMetricChart chart_of(const gp::PotentialVector& u) {
  return gp::LogMetricChart{gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
}

DataVector to_data_vector(const TargetPoint& y) {
  DataVector result{gp::number_of_target_components};
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    result[a] = gsl::at(y.w, a);
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      result[gp::number_of_velocities + gp::number_of_potentials * i + a] =
          gsl::at(gsl::at(y.q, i), a);
    }
  }
  return result;
}

template <size_t Size>
DataVector to_data_vector(const std::array<TargetPoint, Size>& ys) {
  DataVector result{gp::number_of_target_components * Size};
  for (size_t k = 0; k < Size; ++k) {
    const DataVector single = to_data_vector(gsl::at(ys, k));
    for (size_t c = 0; c < gp::number_of_target_components; ++c) {
      result[gp::number_of_target_components * k + c] = single[c];
    }
  }
  return result;
}

TargetPoint target_from(const DataVector& values, const size_t offset = 0) {
  TargetPoint result{};
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    gsl::at(result.w, a) = values[offset + a];
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(gsl::at(result.q, i), a) =
          values[offset + gp::number_of_velocities +
                 gp::number_of_potentials * i + a];
    }
  }
  return result;
}

DataVector tangents_of(const gp::BoundaryPointGeometry& geometry) {
  DataVector result{6};
  for (size_t a = 0; a < 2; ++a) {
    for (size_t i = 0; i < 3; ++i) {
      result[3 * a + i] = gsl::at(gsl::at(geometry.tangents, a), i);
    }
  }
  return result;
}

template <size_t Size>
double max_abs(const std::array<double, Size>& values) {
  double result = 0.0;
  for (const double value : values) {
    result = std::max(result, std::abs(value));
  }
  return result;
}

double max_abs(const TargetPoint& y) { return max(abs(to_data_vector(y))); }

template <size_t Size>
double max_abs_difference(const std::array<double, Size>& a,
                          const DataVector& b) {
  double result = 0.0;
  for (size_t k = 0; k < Size; ++k) {
    result = std::max(result, std::abs(gsl::at(a, k) - b[k]));
  }
  return result;
}

double max_abs_difference(const TargetPoint& a, const TargetPoint& b) {
  return max(abs(to_data_vector(a) - to_data_vector(b)));
}

TargetPoint random_target(const gsl::not_null<std::mt19937*> gen,
                          const double scale) {
  std::normal_distribution<double> normal(0.0, scale);
  TargetPoint result{};
  for (auto& value : result.w) {
    value = normal(*gen);
  }
  for (auto& row : result.q) {
    for (auto& value : row) {
      value = normal(*gen);
    }
  }
  return result;
}

// Orthonormal tangents of a unit normal (any rotation about the normal).
gp::BoundaryPointGeometry random_geometry(
    const gsl::not_null<std::mt19937*> gen, const std::array<double, 3>& normal,
    const double radius) {
  const std::array<double, 3> e = helpers::random_unit_vector(gen);
  const double projection =
      e[0] * normal[0] + e[1] * normal[1] + e[2] * normal[2];
  std::array<double, 3> t_1{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(t_1, i) = gsl::at(e, i) - projection * gsl::at(normal, i);
  }
  const double norm =
      std::sqrt(t_1[0] * t_1[0] + t_1[1] * t_1[1] + t_1[2] * t_1[2]);
  for (auto& component : t_1) {
    component /= norm;
  }
  const std::array<double, 3> t_2{{normal[1] * t_1[2] - normal[2] * t_1[1],
                                   normal[2] * t_1[0] - normal[0] * t_1[2],
                                   normal[0] * t_1[1] - normal[1] * t_1[0]}};
  gp::BoundaryPointGeometry result{};
  result.normal = normal;
  result.tangents = {{t_1, t_2}};
  result.radius = radius;
  return result;
}

// The round-sphere geometry at polar and azimuthal angles.
gp::BoundaryPointGeometry round_geometry(const double theta, const double phi,
                                         const double radius) {
  gp::BoundaryPointGeometry result{};
  result.normal = {{std::sin(theta) * std::cos(phi),
                    std::sin(theta) * std::sin(phi), std::cos(theta)}};
  result.tangents = {{{{std::cos(theta) * std::cos(phi),
                        std::cos(theta) * std::sin(phi), -std::sin(theta)}},
                      {{-std::sin(phi), std::cos(phi), 0.0}}}};
  result.radius = radius;
  return result;
}

gp::PotentialVector flat_potentials() {
  gp::PotentialVector u{};
  u[gp::PotentialIndex::conformal_factor] = 1.0;
  u[gp::PotentialIndex::lapse] = 1.0;
  return u;
}

// A curved state in the supported regime with a normal shift of the given
// sign.
gp::PotentialVector curved_potentials(const gsl::not_null<std::mt19937*> gen,
                                      const std::array<double, 3>& normal,
                                      const double normal_shift) {
  gp::PotentialVector u =
      helpers::random_state(gen, 0.09, 0.08, 0.0, {{0.8, 1.1}}, {{0.8, 1.05}})
          .u;
  // Replace the normal component of the shift.
  double projection = 0.0;
  for (size_t i = 0; i < 3; ++i) {
    projection +=
        gsl::at(u, gp::PotentialIndex::shift + i) * gsl::at(normal, i);
  }
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(u, gp::PotentialIndex::shift + i) +=
        (normal_shift - projection) * gsl::at(normal, i);
  }
  return u;
}

TargetPoint embed(const std::array<double, 3>& normal,
                  const gp::NormalSubspaceVector& z) {
  TargetPoint result{};
  gp::embed_normal_subspace_vector(make_not_null(&result.w),
                                   make_not_null(&result.q), normal, z);
  return result;
}

TargetPoint apply_normal(const gp::PotentialVector& u,
                         const std::array<double, 3>& normal,
                         const TargetPoint& y, const double f) {
  TargetPoint result{};
  gp::apply_normal_matrix(make_not_null(&result.w), make_not_null(&result.q),
                          chart_of(u), u, normal, y.w, y.q, f);
  return result;
}

TargetPoint plus(const TargetPoint& a, const TargetPoint& b,
                 const double factor = 1.0) {
  TargetPoint result = a;
  for (size_t k = 0; k < gp::number_of_velocities; ++k) {
    gsl::at(result.w, k) += factor * gsl::at(b.w, k);
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t k = 0; k < gp::number_of_potentials; ++k) {
      gsl::at(gsl::at(result.q, i), k) += factor * gsl::at(gsl::at(b.q, i), k);
    }
  }
  return result;
}

TargetPoint scaled(const TargetPoint& a, const double factor) {
  return plus(TargetPoint{}, a, factor);
}

// A: flat-space geometry, physical rows, polarizations and gauge
// normalization on a Minkowski sphere.
void test_minkowski_sphere() {
  const gp::PotentialVector u = flat_potentials();
  const gp::LogMetricChart chart = chart_of(u);
  const double radius = 12.0;
  const gp::BoundaryPointGeometry geometry = round_geometry(0.7, 2.1, radius);
  const auto& normal = geometry.normal;
  const gp::BoundaryFrame frame = gp::boundary_frame(chart, u, geometry);
  Approx custom_approx = Approx::custom().epsilon(1.0e-14).scale(1.0);
  CHECK(frame.normal[0] == custom_approx(1.0));
  CHECK(frame.lowered_normal[0] == custom_approx(-1.0));
  CHECK(frame.incoming_light_speed == custom_approx(1.0));
  for (size_t i = 0; i < 3; ++i) {
    CHECK(gsl::at(frame.normal, i + 1) == custom_approx(0.0));
    CHECK(gsl::at(frame.spatial_normal, i + 1) ==
          custom_approx(gsl::at(normal, i)));
    for (size_t a = 0; a < 2; ++a) {
      CHECK(gsl::at(gsl::at(frame.screen, a), i + 1) ==
            custom_approx(gsl::at(gsl::at(geometry.tangents, a), i)));
    }
  }

  // The expansion of a static Minkowski sphere is 1/r.
  const std::array<TargetPoint, 3> no_derivatives{};
  const gp::SpacetimeJet static_jet = gp::spacetime_jet(
      chart, u, TargetPoint{}, TargetPoint{}, no_derivatives, 1.0);
  CHECK(gp::boundary_expansion(chart, u, static_jet, frame, geometry) ==
        custom_approx(1.0 / radius));
  // For a spatial metric a(t)^2 delta_ij at a=1, the areal radius is a*r.
  // Its fractional change along the outgoing null ray is (da/dt) + 1/r.
  const double expansion_rate = 0.17;
  auto expanding_jet = static_jet;
  for (size_t i = 1; i < 4; ++i) {
    gsl::at(gsl::at(expanding_jet.first[0], i), i) = 2.0 * expansion_rate;
  }
  CHECK(gp::boundary_expansion(chart, u, expanding_jet, frame, geometry) ==
        custom_approx(expansion_rate + 1.0 / radius));
  // Minkowski equilibrium: all readouts and their rates vanish.
  CHECK(max_abs(gp::boundary_readouts(chart, u, geometry, TargetPoint{},
                                      1.0)) == 0.0);
  CHECK(max_abs(gp::boundary_readout_time_derivatives(
            chart, u, geometry, TargetPoint{}, no_derivatives, TargetPoint{},
            gp::PotentialVector{}, 0.05, 1.0)) == 0.0);

  // Transport signs: d_t Theta = 1 gives -n^b C_b = d_t Theta and a normal
  // derivative of GammaHat gives C_i = (1/2) d_N GammaHat_i.
  {
    TargetPoint y_t{};
    y_t.w[gp::VelocityIndex::theta] = 1.0;
    const auto rows = gp::boundary_physical_residuals(
        gp::spacetime_jet(chart, u, TargetPoint{}, y_t, no_derivatives, 1.0),
        frame, 1.0 / radius, 0.0);
    CHECK(rows[0] == custom_approx(1.0));
    for (size_t k = 1; k < 6; ++k) {
      CHECK(gsl::at(rows, k) == custom_approx(0.0));
    }
  }
  {
    const std::array<double, 3> gamma_hat_gradient{{0.3, -0.7, 1.1}};
    std::array<TargetPoint, 3> derivatives{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        gsl::at(gsl::at(derivatives, i).w, gp::VelocityIndex::gamma_hat + j) =
            gsl::at(normal, i) * gsl::at(gamma_hat_gradient, j);
      }
    }
    const auto rows = gp::boundary_physical_residuals(
        gp::spacetime_jet(chart, u, TargetPoint{}, TargetPoint{}, derivatives,
                          1.0),
        frame, 1.0 / radius, 0.0);
    CHECK(rows[0] == custom_approx(0.0));
    for (size_t j = 0; j < 3; ++j) {
      CHECK(gsl::at(rows, 1 + j) ==
            custom_approx(0.5 * gsl::at(gamma_hat_gradient, j)));
    }
  }
  // Both radiation polarizations: d_N d_N H = X gives T_AB = -X_AB, so
  // -2 R_+ = 2 eps for X = eps (e1 e1 - e2 e2) / sqrt(2) and -2 R_x = 2 eps
  // for X = eps (e1 e2 + e2 e1) / sqrt(2).
  for (size_t polarization = 0; polarization < 2; ++polarization) {
    const double epsilon = 0.37;
    const auto& t_1 = geometry.tangents[0];
    const auto& t_2 = geometry.tangents[1];
    gp::Matrix3 x{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        x(i, j) = epsilon / std::sqrt(2.0) *
                  (polarization == 0 ? gsl::at(t_1, i) * gsl::at(t_1, j) -
                                           gsl::at(t_2, i) * gsl::at(t_2, j)
                                     : gsl::at(t_1, i) * gsl::at(t_2, j) +
                                           gsl::at(t_2, i) * gsl::at(t_1, j));
      }
    }
    const std::array<double, 5> encoded = gp::stf_encode(x);
    std::array<TargetPoint, 3> derivatives{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        for (size_t c = 0; c < 5; ++c) {
          gsl::at(gsl::at(gsl::at(derivatives, i).q, j), c) =
              gsl::at(normal, i) * gsl::at(normal, j) * gsl::at(encoded, c);
        }
      }
    }
    const auto rows = gp::boundary_physical_residuals(
        gp::spacetime_jet(chart, u, TargetPoint{}, TargetPoint{}, derivatives,
                          1.0),
        frame, 1.0 / radius, 0.0);
    CHECK(rows[4] == custom_approx(polarization == 0 ? 2.0 * epsilon : 0.0));
    CHECK(rows[5] == custom_approx(polarization == 1 ? 2.0 * epsilon : 0.0));
  }
  // Gauge normalization: d_N lapse = 1 gives G_t = -2 and G_i = N_i.
  {
    TargetPoint y{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(gsl::at(y.q, i), gp::PotentialIndex::lapse) = gsl::at(normal, i);
    }
    const auto gauge = gp::boundary_gauge_readouts(chart, u, frame, y, 1.0);
    CHECK(gauge[0] == custom_approx(-2.0));
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(gauge, i + 1) == custom_approx(gsl::at(normal, i)));
    }
  }
}

// A: the spin-two law under a rotation of the tangents, for the readouts,
// the physical rows and the readout rates (with a changing metric), and the
// symmetric cross row for non-commuting tangential derivatives.
void test_screen_rotation_and_symmetric_cross_row(
    const gsl::not_null<std::mt19937*> gen) {
  const double f = 1.0;
  const std::array<double, 3> normal = helpers::random_unit_vector(gen);
  const gp::PotentialVector u = curved_potentials(gen, normal, 0.07);
  const gp::LogMetricChart chart = chart_of(u);
  const gp::BoundaryPointGeometry geometry = random_geometry(gen, normal, 9.0);
  const double angle = 0.83;
  gp::BoundaryPointGeometry rotated = geometry;
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(rotated.tangents[0], i) =
        std::cos(angle) * gsl::at(geometry.tangents[0], i) +
        std::sin(angle) * gsl::at(geometry.tangents[1], i);
    gsl::at(rotated.tangents[1], i) =
        -std::sin(angle) * gsl::at(geometry.tangents[0], i) +
        std::cos(angle) * gsl::at(geometry.tangents[1], i);
  }
  const auto check_spin_two = [&angle](const auto& original,
                                       const auto& in_rotated) {
    Approx custom_approx =
        Approx::custom().epsilon(1.0e-11).scale(1.0 + max_abs(original));
    for (size_t k = 0; k < 4; ++k) {
      CHECK(gsl::at(in_rotated, k) == custom_approx(gsl::at(original, k)));
    }
    CHECK(in_rotated[4] == custom_approx(std::cos(2.0 * angle) * original[4] +
                                         std::sin(2.0 * angle) * original[5]));
    CHECK(in_rotated[5] == custom_approx(-std::sin(2.0 * angle) * original[4] +
                                         std::cos(2.0 * angle) * original[5]));
  };

  const TargetPoint y = random_target(gen, 0.2);
  check_spin_two(gp::boundary_readouts(chart, u, geometry, y, f),
                 gp::boundary_readouts(chart, u, rotated, y, f));

  const TargetPoint y_t = random_target(gen, 0.2);
  std::array<TargetPoint, 3> derivatives{};
  for (auto& derivative : derivatives) {
    derivative = random_target(gen, 0.2);
  }
  const gp::SpacetimeJet jet =
      gp::spacetime_jet(chart, u, y, y_t, derivatives, f);
  check_spin_two(gp::boundary_physical_residuals(
                     jet, gp::boundary_frame(chart, u, geometry), 0.1, 0.05),
                 gp::boundary_physical_residuals(
                     jet, gp::boundary_frame(chart, u, rotated), 0.1, 0.05));

  // The rates with a nonzero fitted rate (changing metric, so the screen
  // rotates in time) obey the same law: the rotation is constant.
  std::array<TargetPoint, 3> tangential{};
  for (size_t i = 0; i < 3; ++i) {
    const TargetPoint random = random_target(gen, 0.2);
    // Remove the normal component of the derivative direction.
    for (size_t k = 0; k < 3; ++k) {
      gsl::at(tangential, k) =
          plus(gsl::at(tangential, k), random,
               (k == i ? 1.0 : 0.0) - gsl::at(normal, k) * gsl::at(normal, i));
    }
  }
  gp::PotentialVector fitted_rate{};
  std::normal_distribution<double> rate(0.0, 0.05);
  for (auto& value : fitted_rate) {
    value = rate(*gen);
  }
  const TargetPoint provisional = random_target(gen, 0.1);
  const auto rates_with = [&](const gp::BoundaryPointGeometry& geom) {
    const auto all = gp::boundary_readout_time_derivatives(
        chart, u, geom, y, tangential, provisional, fitted_rate, 0.05, f);
    std::array<double, 6> physical{};
    for (size_t k = 0; k < 6; ++k) {
      gsl::at(physical, k) = gsl::at(all, k);
    }
    return physical;
  };
  check_spin_two(rates_with(geometry), rates_with(rotated));

  {
    // An ordered metric jet with independent d_y d_z g_tt and d_z d_y g_tt.
    // In this flat Cartesian frame T_yz=-3/2 and T_zy=+1/2.
    const auto flat = flat_potentials();
    gp::BoundaryPointGeometry axes{};
    axes.radius = 1.;
    axes.normal = {{1., 0., 0.}};
    axes.tangents = {{{{0., 1., 0.}}, {{0., 0., 1.}}}};
    const auto flat_chart = chart_of(flat);
    const auto flat_frame = gp::boundary_frame(flat_chart, flat, axes);
    auto ordered_jet = gp::spacetime_jet(flat_chart, flat, {}, {}, {}, f);
    ordered_jet.second[2][3][0][0] = 3.;
    ordered_jet.second[3][2][0][0] = -1.;
    const auto rows =
        gp::boundary_physical_residuals(ordered_jet, flat_frame, 0., 0.);
    CHECK(rows[4] == 0.);
    CHECK(rows[5] == approx(std::sqrt(2.)));
  }
}

// B: the exterior trace on manufactured incoming corrections, against the
// independent Schur projector and pivoted dense solve.
void test_exterior_trace(const gsl::not_null<std::mt19937*> gen) {
  for (const auto& [normal_shift, f] :
       {std::pair{0.09, 1.0}, std::pair{-0.09, 1.0}, std::pair{0.09, 0.75}}) {
    CAPTURE(normal_shift, f);
    const std::array<double, 3> normal = helpers::random_unit_vector(gen);
    const gp::PotentialVector u = curved_potentials(gen, normal, normal_shift);
    const gp::LogMetricChart chart = chart_of(u);
    const gp::BoundaryPointGeometry geometry =
        random_geometry(gen, normal, 11.0);
    const TargetPoint y = random_target(gen, 0.3);
    const DataVector u_dv = helpers::to_data_vector(u);
    const DataVector normal_dv = helpers::to_data_vector(normal);
    const DataVector tangents_dv = tangents_of(geometry);

    // The readout matrix against B6 P_in of the Schur projector.
    const auto readouts = gp::boundary_readouts(chart, u, geometry, y, f);
    const DataVector reference_readouts = pypp::call<DataVector>(
        module, "readouts", u_dv, normal_dv, tangents_dv, to_data_vector(y), f);
    CHECK(max_abs_difference(readouts, reference_readouts) <=
          1.0e-11 * (1.0 + max(abs(reference_readouts))));
    // The frame.
    const auto frame = gp::boundary_frame(chart, u, geometry);
    const DataVector reference_frame = pypp::call<DataVector>(
        module, "frame", u_dv, normal_dv, tangents_dv, f);
    for (size_t a = 0; a < 4; ++a) {
      CHECK(gsl::at(frame.normal, a) == approx(reference_frame[a]));
      CHECK(gsl::at(frame.spatial_normal, a) == approx(reference_frame[4 + a]));
      CHECK(gsl::at(frame.screen[0], a) == approx(reference_frame[8 + a]));
      CHECK(gsl::at(frame.screen[1], a) == approx(reference_frame[12 + a]));
    }

    // Zero mismatch: the trace is the interior trace.
    CHECK(max_abs_difference(
              gp::boundary_exterior_trace(chart, u, geometry, y, readouts, f),
              y) == 0.0);

    // A known incoming correction from the Schur projector.
    const DataVector projector = pypp::call<DataVector>(
        module, "incoming_projector", u_dv, normal_dv, tangents_dv, f);
    const DataVector random_direction = to_data_vector(random_target(gen, 0.2));
    DataVector jump{gp::number_of_target_components, 0.0};
    for (size_t r = 0; r < gp::number_of_target_components; ++r) {
      for (size_t c = 0; c < gp::number_of_target_components; ++c) {
        jump[r] += projector[gp::number_of_target_components * r + c] *
                   random_direction[c];
      }
    }
    const TargetPoint expected = plus(y, target_from(jump));
    const auto target_readouts =
        gp::boundary_readouts(chart, u, geometry, expected, f);
    const TargetPoint trace =
        gp::boundary_exterior_trace(chart, u, geometry, y, target_readouts, f);
    CHECK(max_abs_difference(trace, expected) <=
          1.0e-11 * (1.0 + max_abs(expected)));
    // All ten readouts are reproduced.
    CHECK(
        max_abs_difference(gp::boundary_readouts(chart, u, geometry, trace, f),
                           helpers::to_data_vector(target_readouts)) <=
        1.0e-11 * (1.0 + max_abs(target_readouts)));
    // Only incoming fields change: the tangential gradients are unchanged.
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      double normal_component_before = 0.0;
      double normal_component_after = 0.0;
      for (size_t i = 0; i < 3; ++i) {
        normal_component_before +=
            gsl::at(normal, i) * gsl::at(gsl::at(y.q, i), a);
        normal_component_after +=
            gsl::at(normal, i) * gsl::at(gsl::at(trace.q, i), a);
      }
      for (size_t i = 0; i < 3; ++i) {
        CHECK(gsl::at(gsl::at(trace.q, i), a) -
                  gsl::at(normal, i) * normal_component_after ==
              approx(gsl::at(gsl::at(y.q, i), a) -
                     gsl::at(normal, i) * normal_component_before));
      }
    }
    // Arbitrary readouts against the pivoted dense solve in the Schur basis.
    gp::BoundaryReadoutVector arbitrary{};
    std::normal_distribution<double> value(0.0, 0.4);
    for (auto& component : arbitrary) {
      component = value(*gen);
    }
    const DataVector reference_trace = pypp::call<DataVector>(
        module, "exterior_trace", u_dv, normal_dv, tangents_dv,
        to_data_vector(y), helpers::to_data_vector(arbitrary), f);
    const TargetPoint production =
        gp::boundary_exterior_trace(chart, u, geometry, y, arbitrary, f);
    CHECK(max(abs(to_data_vector(production) - reference_trace)) <=
          1.0e-10 * (1.0 + max(abs(reference_trace))));
  }
}

// B: near incoming speed coincidences (light/longitudinal shift and
// lapse/longitudinal shift), the trace, the production readout and the actual
// upwind correction of the trace.
void test_speed_coincidences(const gsl::not_null<std::mt19937*> gen) {
  const gp::BoundaryCorrections::UpwindGradientProjection correction{
      gp::BoundaryCorrections::ExternalCorrection::Upwind, 0.0, 0.0, 0.0};
  constexpr double f = 1.0;
  const gp::BoundaryPointGeometry geometry = round_geometry(1.1, 0.4, 12.0);
  const auto& normal = geometry.normal;
  for (const double gap : {1.0e-2, -1.0e-4, 1.0e-6, -1.0e-8, 0.0}) {
    // The native flux uses f = 1. Vary phi to bring the light or lapse
    // branch through the longitudinal shift speed without changing f.
    for (const double collision :
         {std::sqrt(4.0 / 3.0), std::sqrt(2.0 / 3.0)}) {
      CAPTURE(gap, collision);
      auto u = flat_potentials();
      u[gp::PotentialIndex::conformal_factor] = collision * (1.0 + gap);
      const gp::LogMetricChart chart = chart_of(u);
      const TargetPoint y = random_target(gen, 0.3);
      const DataVector u_dv = helpers::to_data_vector(u);
      const DataVector normal_dv = helpers::to_data_vector(normal);
      const DataVector tangents_dv = tangents_of(geometry);
      const auto readouts = gp::boundary_readouts(chart, u, geometry, y, f);
      const DataVector reference_readouts =
          pypp::call<DataVector>(module, "readouts", u_dv, normal_dv,
                                 tangents_dv, to_data_vector(y), f);
      CHECK(max_abs_difference(readouts, reference_readouts) <=
            1.0e-11 * (1.0 + max(abs(reference_readouts))));

      const DataVector projector = pypp::call<DataVector>(
          module, "incoming_projector", u_dv, normal_dv, tangents_dv, f);
      const DataVector direction = to_data_vector(random_target(gen, 0.2));
      DataVector jump{gp::number_of_target_components, 0.0};
      for (size_t r = 0; r < gp::number_of_target_components; ++r) {
        for (size_t c = 0; c < gp::number_of_target_components; ++c) {
          jump[r] +=
              projector[gp::number_of_target_components * r + c] * direction[c];
        }
      }
      const TargetPoint expected = plus(y, target_from(jump));
      const TargetPoint trace = gp::boundary_exterior_trace(
          chart, u, geometry, y,
          gp::boundary_readouts(chart, u, geometry, expected, f), f);
      CHECK(max_abs_difference(trace, expected) <=
            1.0e-11 * (1.0 + max_abs(expected)));

      // The upwind correction of a purely incoming jump is -A_N (Y* - Y).
      const auto to_tensors = [](const TargetPoint& point) {
        gp::Tags::PackagedVelocities::type w{size_t{1}};
        gp::Tags::PackagedGradients::type q{size_t{1}};
        for (size_t a = 0; a < gp::number_of_velocities; ++a) {
          w.get(a)[0] = gsl::at(point.w, a);
        }
        for (size_t i = 0; i < 3; ++i) {
          for (size_t a = 0; a < gp::number_of_potentials; ++a) {
            q.get(i, a)[0] = gsl::at(gsl::at(point.q, i), a);
          }
        }
        return std::pair{w, q};
      };
      gp::Tags::PackagedPotentials::type packaged_u{size_t{1}};
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        packaged_u.get(a)[0] = gsl::at(u, a);
      }
      tnsr::i<DataVector, 3> normal_covector{size_t{1}};
      for (size_t i = 0; i < 3; ++i) {
        normal_covector.get(i)[0] = gsl::at(normal, i);
      }
      const auto [w_int, q_int] = to_tensors(y);
      const auto [w_ext, q_ext] = to_tensors(trace);
      gp::Tags::VelocityTarget::type w_correction{size_t{1}};
      gp::Tags::GradientTarget::type q_correction{size_t{1}};
      gp::Tags::PotentialRateTarget::type u_correction{size_t{1}};
      // The boundary correction reads only its own normal.
      const Scalar<DataVector> static_normal_velocity{size_t{1}, 0.0};
      correction.dg_boundary_terms<true>(
          make_not_null(&w_correction), make_not_null(&q_correction),
          make_not_null(&u_correction), w_int, q_int, packaged_u,
          normal_covector, static_normal_velocity, w_ext, q_ext, packaged_u,
          normal_covector, static_normal_velocity,
          dg::Formulation::StrongInertial);
      const TargetPoint expected_correction =
          scaled(apply_normal(u, normal, plus(trace, y, -1.0), f), -1.0);
      TargetPoint actual_correction{};
      actual_correction.w = gp::velocities_at(w_correction, 0);
      actual_correction.q = gp::gradients_at(q_correction, 0);
      CHECK(max_abs_difference(actual_correction, expected_correction) <=
            5.0e-13 * (1.0 + max_abs(expected_correction)));
    }
  }
}

// C: the elimination identities: L6 A_N h = lambda_in B6 h for compatible
// normal variations h, and the physical rows are affine in the normal
// derivative with coefficient B6.
void test_elimination_identities(const gsl::not_null<std::mt19937*> gen) {
  const double f = 1.0;
  const std::array<double, 3> normal = helpers::random_unit_vector(gen);
  const gp::PotentialVector u = curved_potentials(gen, normal, -0.05);
  const gp::LogMetricChart chart = chart_of(u);
  const gp::BoundaryPointGeometry geometry = random_geometry(gen, normal, 8.0);
  const gp::BoundaryFrame frame = gp::boundary_frame(chart, u, geometry);
  std::normal_distribution<double> value(0.0, 0.3);
  gp::NormalSubspaceVector z{};
  for (auto& component : z) {
    component = value(*gen);
  }
  const TargetPoint h = embed(normal, z);
  const auto transported = gp::boundary_physical_readouts(
      chart, u, frame, geometry, apply_normal(u, normal, h, f), f);
  // Measure B6 with the full Hessian operator on a purely normal jet.
  std::array<TargetPoint, 3> normal_jet{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(normal_jet, i) = scaled(h, gsl::at(normal, i));
  }
  const auto principal = gp::boundary_physical_residuals(
      gp::spacetime_jet(chart, u, {}, apply_normal(u, normal, h, f), normal_jet,
                        f),
      frame, 0.0, 0.0);
  for (size_t k = 0; k < 6; ++k) {
    CHECK(gsl::at(transported, k) ==
          approx(frame.incoming_light_speed * gsl::at(principal, k))
              .epsilon(1.0e-11)
              .scale(1.0 + max_abs(transported)));
  }

  // F6(d + h) - F6(d) = B6 h at fixed u, Y, T.
  const TargetPoint y = random_target(gen, 0.2);
  const TargetPoint provisional = random_target(gen, 0.2);
  std::array<TargetPoint, 3> tangential{};
  for (auto& derivative : tangential) {
    derivative = random_target(gen, 0.2);
  }
  const auto rows_with_normal_derivative = [&](const TargetPoint& d) {
    std::array<TargetPoint, 3> derivatives = tangential;
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(derivatives, i) =
          plus(gsl::at(derivatives, i), d, gsl::at(normal, i));
    }
    const TargetPoint y_t = plus(provisional, apply_normal(u, normal, d, f));
    return gp::boundary_physical_residuals(
        gp::spacetime_jet(chart, u, y, y_t, derivatives, f), frame, 0.13, 0.05);
  };
  const TargetPoint d = embed(normal, z);
  const auto with = rows_with_normal_derivative(plus(d, h));
  const auto without = rows_with_normal_derivative(d);
  for (size_t k = 0; k < 6; ++k) {
    CHECK(gsl::at(with, k) - gsl::at(without, k) ==
          approx(gsl::at(principal, k))
              .epsilon(1.0e-10)
              .scale(1.0 + max_abs(with)));
  }
}

// A and C against the independent reference: the physical rows of random
// jets (nonzero Z, non-commuting tangential derivatives), the readout
// derivative along a varying metric, and the readout rates from the complete
// normal-derivative solve (nonzero Z, fitted rate, sources, tangential curl,
// mixed derivatives and both polarizations).
void test_against_reference(const gsl::not_null<std::mt19937*> gen) {
  for (size_t trial = 0; trial < 3; ++trial) {
    CAPTURE(trial);
    const double f = trial == 2 ? 1.0 : 0.9 + 0.2 * trial;
    const std::array<double, 3> normal = helpers::random_unit_vector(gen);
    const gp::PotentialVector u =
        trial == 0 ? flat_potentials()
                   : curved_potentials(gen, normal, trial == 1 ? 0.06 : -0.08);
    const gp::LogMetricChart chart = chart_of(u);
    const double radius = 10.0 + trial;
    const gp::BoundaryPointGeometry geometry =
        random_geometry(gen, normal, radius);
    const DataVector u_dv = helpers::to_data_vector(u);
    const DataVector normal_dv = helpers::to_data_vector(normal);
    const DataVector tangents_dv = tangents_of(geometry);
    const TargetPoint y = random_target(gen, 0.15);
    const double kappa_1 = 0.05;

    // Physical rows and expansion of a random jet.
    const TargetPoint y_t = random_target(gen, 0.2);
    std::array<TargetPoint, 3> derivatives{};
    for (auto& derivative : derivatives) {
      derivative = random_target(gen, 0.2);
    }
    const gp::BoundaryFrame frame = gp::boundary_frame(chart, u, geometry);
    const gp::SpacetimeJet jet =
        gp::spacetime_jet(chart, u, y, y_t, derivatives, f);
    const double chi = gp::boundary_expansion(chart, u, jet, frame, geometry);
    CHECK(chi == approx(pypp::call<double>(module, "expansion", u_dv, normal_dv,
                                           tangents_dv, radius,
                                           to_data_vector(y), f)));
    const auto rows = gp::boundary_physical_residuals(jet, frame, chi, kappa_1);
    const DataVector reference_rows = pypp::call<DataVector>(
        module, "residuals", u_dv, normal_dv, tangents_dv, radius,
        to_data_vector(y),
        to_data_vector(std::array<TargetPoint, 4>{
            {y_t, derivatives[0], derivatives[1], derivatives[2]}}),
        kappa_1, f);
    CHECK(max_abs_difference(rows, reference_rows) <=
          1.0e-11 * (1.0 + max(abs(reference_rows))));

    // The readout derivative along a fitted rate.
    gp::PotentialVector fitted_rate{};
    std::normal_distribution<double> rate(0.0, 0.04);
    for (auto& component : fitted_rate) {
      component = rate(*gen);
    }
    const auto readout_change = gp::boundary_physical_readout_derivative(
        chart, frame, u, geometry, y, fitted_rate, f);
    const DataVector reference_change = pypp::call<DataVector>(
        module, "readout_derivative", u_dv, normal_dv, tangents_dv,
        to_data_vector(y), helpers::to_data_vector(fitted_rate), f);
    CHECK(max_abs_difference(readout_change, reference_change) <=
          5.0e-11 * (1.0 + max(abs(reference_change))));

    // The readout rates. The tangential derivatives have no normal component
    // and a tangential curl; the random trace and derivatives excite every
    // component, including the mixed derivatives of q_N and both
    // polarizations.
    std::array<TargetPoint, 3> tangential{};
    for (size_t i = 0; i < 3; ++i) {
      const TargetPoint random = random_target(gen, 0.2);
      for (size_t k = 0; k < 3; ++k) {
        gsl::at(tangential, k) = plus(
            gsl::at(tangential, k), random,
            (k == i ? 1.0 : 0.0) - gsl::at(normal, k) * gsl::at(normal, i));
      }
    }
    const TargetPoint provisional = random_target(gen, 0.15);
    const auto rates = gp::boundary_readout_time_derivatives(
        chart, u, geometry, y, tangential, provisional, fitted_rate, kappa_1,
        f);
    const DataVector reference_rates = pypp::call<DataVector>(
        module, "readout_rates", u_dv, normal_dv, tangents_dv, radius,
        to_data_vector(y), to_data_vector(tangential),
        to_data_vector(provisional), helpers::to_data_vector(fitted_rate),
        kappa_1, f);
    CHECK(max_abs_difference(rates, reference_rates) <=
          5.0e-11 * (1.0 + max(abs(reference_rates))));

    // The gauge rows respond only to the fitted rate, and the physical rows
    // only through the readout derivative.
    gp::PotentialVector other_rate = fitted_rate;
    other_rate[gp::PotentialIndex::lapse] += 0.03;
    other_rate[gp::PotentialIndex::log_metric + 2] -= 0.02;
    const auto other_rates = gp::boundary_readout_time_derivatives(
        chart, u, geometry, y, tangential, provisional, other_rate, kappa_1, f);
    const gp::SpacetimeJet trace_jet = gp::spacetime_jet(
        chart, u, y, TargetPoint{}, std::array<TargetPoint, 3>{}, f);
    const double trace_chi =
        gp::boundary_expansion(chart, u, trace_jet, frame, geometry);
    gp::PotentialVector rate_difference{};
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(rate_difference, a) =
          gsl::at(other_rate, a) - gsl::at(fitted_rate, a);
    }
    const gp::SpacetimeMatrix metric_change =
        gp::metric_variation(chart, u, rate_difference);
    const auto readout_difference = gp::boundary_physical_readout_derivative(
        chart, frame, u, geometry, y, rate_difference, f);
    for (size_t k = 0; k < 6; ++k) {
      CHECK(gsl::at(other_rates, k) - gsl::at(rates, k) ==
            approx(gsl::at(readout_difference, k))
                .epsilon(1.0e-8)
                .scale(1.0 + max_abs(rates)));
    }
    for (size_t mu = 0; mu < 4; ++mu) {
      double expected = 0.0;
      for (size_t nu = 0; nu < 4; ++nu) {
        expected -= trace_chi * gsl::at(gsl::at(metric_change, mu), nu) *
                    gsl::at(frame.null_vector, nu);
      }
      CHECK(gsl::at(other_rates, 6 + mu) - gsl::at(rates, 6 + mu) ==
            approx(expected).epsilon(1.0e-12).scale(1.0 + max_abs(rates)));
    }
  }
}

void test_unsupported_regime() {
  gp::PotentialVector u = flat_potentials();
  const gp::BoundaryPointGeometry geometry = round_geometry(0.3, 0.2, 10.0);
  // An outgoing normal shift faster than light leaves fewer than ten
  // incoming fields.
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(u, gp::PotentialIndex::shift + i) =
        -1.2 * gsl::at(geometry.normal, i);
  }
  CHECK_THROWS_WITH(
      gp::boundary_exterior_trace(chart_of(u), u, geometry, TargetPoint{},
                                  gp::BoundaryReadoutVector{}, 1.0),
      Catch::Matchers::ContainsSubstring(
          "requires exactly ten incoming characteristic fields"));
}
}  // namespace

// [[TimeOut, 120]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.BoundaryReadouts",
    "[Unit][Evolution]") {
  pypp::SetupLocalPythonEnvironment local_python_env(
      "Evolution/Systems/Ccz4/GradientProjection/");
  MAKE_GENERATOR(gen);
  test_minkowski_sphere();
  test_screen_rotation_and_symmetric_cross_row(make_not_null(&gen));
  test_exterior_trace(make_not_null(&gen));
  test_speed_coincidences(make_not_null(&gen));
  test_elimination_identities(make_not_null(&gen));
  test_against_reference(make_not_null(&gen));
  test_unsupported_regime();
}
