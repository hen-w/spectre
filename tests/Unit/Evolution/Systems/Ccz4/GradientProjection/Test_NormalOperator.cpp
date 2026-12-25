// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <blaze/math/DynamicMatrix.h>
#include <blaze/math/DynamicVector.h>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/Characteristics.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/FamilyDissipationReference.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NormalOperator.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Framework/Pypp.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
#include "Framework/TestHelpers.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;
using helpers::to_data_vector;
constexpr const char* module = "GradientProjectionReference";
constexpr size_t n43 = gp::number_of_target_components;
using Square = std::vector<double>;  // row-major 43x43

gp::VelocityVector unit_w(const size_t index) {
  gp::VelocityVector w{};
  if (index < gp::number_of_velocities) {
    gsl::at(w, index) = 1.0;
  }
  return w;
}

gp::GradientVector unit_q(const size_t index) {
  gp::GradientVector q{};
  if (index >= gp::number_of_velocities) {
    const size_t k = index - gp::number_of_velocities;
    gsl::at(gsl::at(q, k / 10), k % 10) = 1.0;
  }
  return q;
}

std::array<double, n43> flatten_target(const gp::VelocityVector& w,
                                       const gp::GradientVector& q) {
  std::array<double, n43> result{};
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    gsl::at(result, a) = gsl::at(w, a);
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < 10; ++a) {
      gsl::at(result, 13 + 10 * i + a) = gsl::at(gsl::at(q, i), a);
    }
  }
  return result;
}

// Assemble a C++ operator column by column.
template <typename Operator>
Square assemble(const Operator& op) {
  Square result(n43 * n43, 0.0);
  for (size_t column = 0; column < n43; ++column) {
    gp::VelocityVector w{};
    gp::GradientVector q{};
    op(make_not_null(&w), make_not_null(&q), unit_w(column), unit_q(column));
    const auto image = flatten_target(w, q);
    for (size_t row = 0; row < n43; ++row) {
      result[row * n43 + column] = gsl::at(image, row);
    }
  }
  return result;
}

Square to_square(const DataVector& flat) {
  return Square(flat.begin(), flat.end());
}

double max_abs(const Square& a) {
  double result = 0.0;
  for (const double x : a) {
    result = std::max(result, std::abs(x));
  }
  return result;
}

double max_abs_difference(const Square& a, const Square& b) {
  double result = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}

std::array<double, n43> multiply(const Square& a,
                                 const std::array<double, n43>& y) {
  std::array<double, n43> result{};
  for (size_t row = 0; row < n43; ++row) {
    for (size_t column = 0; column < n43; ++column) {
      gsl::at(result, row) += a[row * n43 + column] * gsl::at(y, column);
    }
  }
  return result;
}

// The infinity-norm condition number of the analytic characteristic
// transform, which bounds the rounding error of everything computed through
// it. (The eigenvector matrix returned by a numerical eigensolver is not a
// usable measure: within the repeated speeds its basis is arbitrary and can be
// nearly singular.)
double transform_condition(const gp::NormalCharacteristics& characteristics) {
  constexpr size_t size = gp::number_of_normal_components;
  std::array<double, size> forward_rows{};
  std::array<double, size> inverse_rows{};
  for (size_t column = 0; column < size; ++column) {
    gp::NormalSubspaceVector unit{};
    gsl::at(unit, column) = 1.0;
    const auto forward = characteristics.characteristic_fields(unit);
    const auto inverse =
        characteristics.normal_fields_from_characteristic_fields(unit);
    for (size_t row = 0; row < size; ++row) {
      gsl::at(forward_rows, row) += std::abs(gsl::at(forward, row));
      gsl::at(inverse_rows, row) += std::abs(gsl::at(inverse, row));
    }
  }
  return *alg::max_element(forward_rows) * *alg::max_element(inverse_rows);
}

DataVector to_data_vector(const std::array<double, 3>& v) {
  return DataVector{v[0], v[1], v[2]};
}

struct Case {
  helpers::RandomState state;
  std::array<double, 3> normal;
};

// Admissible states covering Minkowski, non-unit lapse and conformal factor,
// shifts, anisotropic metrics, coordinate-axis, oblique and non-unit normals.
std::vector<Case> cases(const gsl::not_null<std::mt19937*> gen,
                        const double f) {
  std::vector<Case> result{};
  helpers::RandomState minkowski{};
  minkowski.u[gp::PotentialIndex::lapse] = 1.0;
  minkowski.u[gp::PotentialIndex::conformal_factor] = 1.0;
  for (size_t axis = 0; axis < 3; ++axis) {
    std::array<double, 3> normal{};
    gsl::at(normal, axis) = 1.0;
    result.push_back({minkowski, normal});
  }
  result.push_back({minkowski, helpers::random_unit_vector(gen)});
  for (size_t sample = 0; sample < 24; ++sample) {
    const double h_scale = std::array{0.0, 0.1, 0.4}[sample % 3];
    const double shift_scale = std::array{0.0, 0.15, 0.4}[(sample / 3) % 3];
    helpers::RandomState state{};
    std::array<double, 3> normal{};
    // Random states away from the gauge-speed collisions, near which every
    // eigendecomposition is ill-conditioned (see test_near_collisions).
    do {
      state = helpers::random_state(gen, h_scale, shift_scale, 0.2);
      normal = helpers::random_unit_vector(gen);
      if (sample % 4 == 3) {
        // A coordinate-axis normal on a curved state.
        normal = {{0.0, 0.0, -1.0}};
      }
    } while (transform_condition(gp::NormalCharacteristics{
                 gp::LogMetricChart{
                     gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])},
                 state.u, normal, f}) > 1.0e5);
    if (sample % 5 == 4) {
      // The map is linear in the covector; check a non-unit one.
      for (auto& component : normal) {
        component *= 2.5;
      }
    }
    result.push_back({state, normal});
  }
  return result;
}

// The C++ normal matrix against the independent column assembly of the
// archived model, for all 43 columns (all tangential gradient couplings).
void test_normal_matrix(const std::vector<Case>& all_cases, const double f) {
  for (const auto& [state, normal] : all_cases) {
    CAPTURE(normal);
    const gp::LogMetricChart chart{
        gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])};
    const Square actual = assemble([&](const auto result_w, const auto result_q,
                                       const auto& w, const auto& q) {
      gp::apply_normal_matrix(result_w, result_q, chart, state.u, normal, w, q,
                              f);
    });
    const Square expected = to_square(
        pypp::call<DataVector>(module, "normal_matrix", to_data_vector(state.u),
                               to_data_vector(normal), f));
    CHECK(max_abs_difference(actual, expected) < 1e-12 * max_abs(expected));
  }
}

// The analytic absolute value against two numerical oracles: an eigenvector
// decomposition and the ordered three-block real Schur route.
void test_absolute_matrix(const std::vector<Case>& all_cases, const double f) {
  size_t eig_comparisons = 0;
  for (const auto& [state, normal] : all_cases) {
    CAPTURE(normal);
    CAPTURE(state.u);
    const gp::LogMetricChart chart{
        gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])};
    const Square actual = assemble([&](const auto result_w, const auto result_q,
                                       const auto& w, const auto& q) {
      gp::apply_absolute_normal_matrix(result_w, result_q, chart, state.u,
                                       normal, w, q, f);
    });
    const gp::NormalCharacteristics characteristics{chart, state.u, normal, f};
    const double condition = transform_condition(characteristics);
    CAPTURE(condition);
    REQUIRE(condition < 1.0e6);
    // Near a sonic point the numerical oracles must separate the structural
    // zero speeds from a nearly vanishing one, and their accuracy degrades in
    // inverse proportion to that speed relative to the largest.
    double smallest_speed = std::numeric_limits<double>::infinity();
    double largest_speed = 0.0;
    for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
      const double speed = std::abs(gsl::at(characteristics.speeds(), k));
      largest_speed = std::max(largest_speed, speed);
      if (not gp::NormalCharacteristics::is_kernel_field(k)) {
        smallest_speed = std::min(smallest_speed, speed);
      }
    }
    const double oracle_condition =
        std::max(condition, 10.0 * largest_speed / smallest_speed);
    CAPTURE(oracle_condition);
    // The ordered Schur route needs no eigenvectors.
    const Square schur_reference = to_square(pypp::call<DataVector>(
        module, "absolute_normal_matrix_schur", to_data_vector(state.u),
        to_data_vector(normal), f));
    CHECK(max_abs_difference(actual, schur_reference) <
          1.0e-13 * oracle_condition * max_abs(actual));
    // The eigenvector route is only usable when the numerical eigenvector
    // basis is.
    const double eig_condition =
        pypp::call<double>(module, "eigenvector_condition",
                           to_data_vector(state.u), to_data_vector(normal), f);
    CAPTURE(eig_condition);
    if (eig_condition < 1.0e8) {
      ++eig_comparisons;
      const Square eig_reference = to_square(pypp::call<DataVector>(
          module, "absolute_normal_matrix_eig", to_data_vector(state.u),
          to_data_vector(normal), f));
      CHECK(max_abs_difference(actual, eig_reference) <
            1.0e-13 * std::max(oracle_condition, eig_condition) *
                max_abs(actual));
    }

    // |A_{-n}| = |A_n| and |A_{cn}| = c |A_n| for c > 0.
    const std::array<double, 3> reversed{{-normal[0], -normal[1], -normal[2]}};
    const Square reversed_absolute =
        assemble([&](const auto result_w, const auto result_q, const auto& w,
                     const auto& q) {
          gp::apply_absolute_normal_matrix(result_w, result_q, chart, state.u,
                                           reversed, w, q, f);
        });
    CHECK(max_abs_difference(reversed_absolute, actual) <
          1e-12 * max_abs(actual));
  }
  CHECK(2 * eig_comparisons >= all_cases.size());
}

// Eigenvalues, eigenvector residuals and the characteristic transforms.
void test_characteristics(const std::vector<Case>& all_cases, const double f,
                          const gsl::not_null<std::mt19937*> gen) {
  std::normal_distribution<double> dist(0.0, 1.0);
  for (const auto& [state, normal] : all_cases) {
    CAPTURE(normal);
    const gp::LogMetricChart chart{
        gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])};
    const gp::NormalCharacteristics characteristics{chart, state.u, normal, f};
    const auto& speeds = characteristics.speeds();
    double speed_scale = 0.0;
    for (const double speed : speeds) {
      speed_scale = std::max(speed_scale, std::abs(speed));
    }
    CHECK(gp::largest_characteristic_speed(chart, state.u, normal, f) ==
          approx(speed_scale).epsilon(1e-12));
    const double condition = transform_condition(characteristics);
    CAPTURE(condition);
    const double speed_tolerance = std::max(1e-11, 1e-13 * condition);

    // All 43 eigenvalues of A_n: the 23 of M plus the 20 structural zeros.
    std::vector<double> all_speeds(speeds.begin(), speeds.end());
    all_speeds.resize(n43, 0.0);
    std::sort(all_speeds.begin(), all_speeds.end());
    const DataVector numerical =
        pypp::call<DataVector>(module, "sorted_speeds", to_data_vector(state.u),
                               to_data_vector(normal), f);
    CHECK(pypp::call<double>(module, "max_imaginary_speed",
                             to_data_vector(state.u), to_data_vector(normal),
                             f) < speed_tolerance * speed_scale);
    for (size_t k = 0; k < n43; ++k) {
      CHECK(all_speeds[k] ==
            approx(numerical[k]).scale(speed_scale).epsilon(speed_tolerance));
    }

    // Right eigenvectors of A_n: J R e_k, residual against the independently
    // assembled matrix.
    const Square a = to_square(
        pypp::call<DataVector>(module, "normal_matrix", to_data_vector(state.u),
                               to_data_vector(normal), f));
    for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
      gp::NormalSubspaceVector unit{};
      gsl::at(unit, k) = 1.0;
      const gp::NormalSubspaceVector z =
          characteristics.normal_fields_from_characteristic_fields(unit);
      gp::VelocityVector w{};
      gp::GradientVector q{};
      gp::embed_normal_subspace_vector(make_not_null(&w), make_not_null(&q),
                                       normal, z);
      const auto y = flatten_target(w, q);
      const auto image = multiply(a, y);
      double residual = 0.0;
      double norm = 0.0;
      for (size_t row = 0; row < n43; ++row) {
        residual =
            std::max(residual, std::abs(gsl::at(image, row) -
                                        gsl::at(speeds, k) * gsl::at(y, row)));
        norm = std::max(norm, std::abs(gsl::at(y, row)));
      }
      CAPTURE(k);
      CHECK(norm > 0.0);
      CHECK(residual < 1e-12 * speed_scale * norm);
      if (gp::NormalCharacteristics::is_kernel_field(k)) {
        CHECK(gsl::at(speeds, k) == 0.0);
      } else {
        CHECK(gsl::at(speeds, k) != 0.0);
      }
    }

    // Characteristic transform and its inverse.
    gp::NormalSubspaceVector z{};
    for (auto& component : z) {
      component = dist(*gen);
    }
    const auto fields = characteristics.characteristic_fields(z);
    const auto round_trip =
        characteristics.normal_fields_from_characteristic_fields(fields);
    gp::NormalSubspaceVector c{};
    for (auto& component : c) {
      component = dist(*gen);
    }
    const auto c_round_trip = characteristics.characteristic_fields(
        characteristics.normal_fields_from_characteristic_fields(c));
    double z_scale = 0.0;
    double c_scale = 0.0;
    for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
      z_scale = std::max(z_scale, std::abs(gsl::at(z, k)));
      c_scale = std::max(c_scale, std::abs(gsl::at(c, k)));
    }
    for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
      CHECK(std::abs(gsl::at(round_trip, k) - gsl::at(z, k)) <
            1e-14 * condition * z_scale);
      CHECK(std::abs(gsl::at(c_round_trip, k) - gsl::at(c, k)) <
            1e-14 * condition * c_scale);
    }
  }
}

// The speeds of the existing physical-unit-normal formulas, converted to the
// Euclidean-unit covector: speed(n) = -s * speed_old(n / s) with
// s = phi sqrt(g^{ij} n_i n_j) (the old formulas use the propagation
// convention u_t + lambda u_n = 0, the target operator Y_t = A^i d_i Y).
void test_normalization_conversion(const std::vector<Case>& all_cases,
                                   const double f) {
  for (const auto& [state, normal] : all_cases) {
    const gp::LogMetricChart chart{
        gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])};
    const gp::NormalCharacteristics characteristics{chart, state.u, normal, f};
    const double phi = state.u[gp::PotentialIndex::conformal_factor];
    const gp::Matrix3 inverse_metric = chart.inverse_metric();
    double norm_squared = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        norm_squared +=
            inverse_metric(i, j) * gsl::at(normal, i) * gsl::at(normal, j);
      }
    }
    const double s = phi * std::sqrt(norm_squared);
    tnsr::i<DataVector, 3> physical_normal{1_st};
    tnsr::I<DataVector, 3> shift{1_st};
    for (size_t i = 0; i < 3; ++i) {
      physical_normal.get(i) = gsl::at(normal, i) / s;
      shift.get(i) = gsl::at(state.u, gp::PotentialIndex::shift + i);
    }
    const auto old_speeds = Ccz4::fd::characteristic_speeds(
        Scalar<DataVector>{DataVector{state.u[gp::PotentialIndex::lapse]}},
        shift, Scalar<DataVector>{DataVector{phi}}, f, physical_normal);
    std::vector<double> converted_old{};
    for (const auto& speed : old_speeds) {
      converted_old.push_back(-s * speed[0]);
    }
    for (const double speed : characteristics.speeds()) {
      const bool found =
          alg::any_of(converted_old, [&speed, &s](const double other) {
            return std::abs(other - speed) < 1e-12 * (1.0 + s);
          });
      CAPTURE(speed);
      CHECK(found);
    }
    for (const double speed : converted_old) {
      const bool found = alg::any_of(
          characteristics.speeds(), [&speed, &s](const double other) {
            return std::abs(other - speed) < 1e-12 * (1.0 + s);
          });
      CAPTURE(speed);
      CHECK(found);
    }

    // |A(n)| = s |A(n / s)| for the absolute matrix itself.
    const std::array<double, 3> scaled{
        {normal[0] / s, normal[1] / s, normal[2] / s}};
    for (size_t column = 0; column < n43; column += 7) {
      gp::VelocityVector w_unit{};
      gp::GradientVector q_unit{};
      gp::VelocityVector w_scaled{};
      gp::GradientVector q_scaled{};
      gp::apply_absolute_normal_matrix(
          make_not_null(&w_unit), make_not_null(&q_unit), chart, state.u,
          normal, unit_w(column), unit_q(column), f);
      gp::apply_absolute_normal_matrix(
          make_not_null(&w_scaled), make_not_null(&q_scaled), chart, state.u,
          scaled, unit_w(column), unit_q(column), f);
      const auto unit_image = flatten_target(w_unit, q_unit);
      const auto scaled_image = flatten_target(w_scaled, q_scaled);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(gsl::at(unit_image, row) ==
              approx(s * gsl::at(scaled_image, row)).epsilon(1e-12));
      }
    }
  }
}

// Compare the full |A_n| with ordered Schur, including when individual
// characteristic fields with the same sign cannot be separated.
void test_near_collisions(const double f) {
  const std::array<double, 3> oblique{{0.3, -0.5, 0.8}};
  for (const double v : {0.0, 0.18, -0.18}) {
    CAPTURE(v);
    const bool flat = v == 0.0;
    gp::PotentialVector u{};
    const double phi = flat ? 1.0 : 0.9;
    if (not flat) {
      const std::array<double, 5> h{{0.1, -0.2, 0.05, 0.15, -0.1}};
      for (size_t a = 0; a < 5; ++a) {
        gsl::at(u, gp::PotentialIndex::log_metric + a) = gsl::at(h, a);
      }
    }
    u[gp::PotentialIndex::conformal_factor] = phi;
    const std::array<double, 3> normal =
        flat ? std::array<double, 3>{{1.0, 0.0, 0.0}} : oblique;
    const gp::LogMetricChart chart{
        gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
    double norm_squared = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        norm_squared += gsl::at(normal, i) * chart.inverse_metric()(i, j) *
                        gsl::at(normal, j);
      }
    }
    u[gp::PotentialIndex::shift] = v * std::sqrt(norm_squared) / normal[0];
    // In units of |N|, the light and lapse branches have speeds v +/- c.
    // Match the positive shift branch at v>0 and the negative one at v<0.
    const double collision_speed =
        std::sqrt(0.25 * square(v) + 4.0 * f / 3.0) - 0.5 * std::abs(v);
    for (const double delta : {1.0e-4, -1.0e-6, 1.0e-8, 0.0}) {
      CAPTURE(delta);
      // c = alpha phi for light, and c = phi sqrt(2 alpha) for lapse.
      const double speed_over_phi = collision_speed * (1.0 + delta) / phi;
      for (const double lapse :
           {speed_over_phi, 0.5 * square(speed_over_phi)}) {
        CAPTURE(lapse);
        u[gp::PotentialIndex::lapse] = lapse;
        const Square actual =
            assemble([&](const auto result_w, const auto result_q,
                         const auto& w, const auto& q) {
              gp::apply_absolute_normal_matrix(result_w, result_q, chart, u,
                                               normal, w, q, f);
            });
        const Square schur_reference = to_square(pypp::call<DataVector>(
            module, "absolute_normal_matrix_schur", to_data_vector(u),
            to_data_vector(normal), f));
        CHECK(max_abs_difference(actual, schur_reference) <
              5.0e-13 * max_abs(actual));
      }
    }
  }
}

// Near degeneracies are evaluated without a proximity cutoff.
void test_degeneracies(const double f) {
  const auto state_with = [](const double lapse, const double phi,
                             const double shift_x) {
    gp::PotentialVector u{};
    u[gp::PotentialIndex::lapse] = lapse;
    u[gp::PotentialIndex::conformal_factor] = phi;
    u[gp::PotentialIndex::shift] = shift_x;
    return u;
  };
  const gp::LogMetricChart flat{gp::Matrix3{}};
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  // Away from exact degeneracy the decomposition is used.
  CHECK_NOTHROW((gp::NormalCharacteristics{
      flat, state_with(1.005 * 2.0 * f / 3.0, 1.0, 0.0), normal, f}));
  // Distinct speeds inside the former 1e-10 relative-gap cutoff must remain
  // usable. Do not require a well-conditioned inverse at these near collisions.
  for (const double relative_offset : {-1.0e-12, 1.0e-12}) {
    for (const double shift : {0.5, 1.0}) {
      CAPTURE(f, shift, relative_offset);
      const auto state = state_with(0.5, 1.0, shift * (1.0 + relative_offset));
      const gp::NormalCharacteristics near_sonic{flat, state, normal, f};
      gp::GradientVector jump_q{};
      jump_q[1][gp::PotentialIndex::lapse] = 1.0;
      gp::NormalSubspaceVector fields{};
      gp::GradientVector tangential{};
      near_sonic.full_characteristic_fields(make_not_null(&fields),
                                            make_not_null(&tangential), normal,
                                            gp::VelocityVector{}, jump_q);
      for (const double value : fields) {
        CHECK(std::isfinite(value));
      }
    }
    for (const double lapse : {std::sqrt(4.0 * f / 3.0), 2.0 * f / 3.0}) {
      CAPTURE(f, lapse, relative_offset);
      const gp::NormalCharacteristics near_collision{
          flat, state_with(lapse * (1.0 + relative_offset), 1.0, 0.0), normal,
          f};
      gp::NormalSubspaceVector z{};
      z[gp::VelocityIndex::theta] = 1.0;
      z[gp::VelocityIndex::trace_extrinsic_curvature] = 1.0;
      const auto fields = near_collision.characteristic_fields(z);
      for (const double value : fields) {
        CHECK(std::isfinite(value));
      }
    }
  }
}

// A non-positive Gamma-driver parameter is rejected.
void test_gamma_driver_parameter() {
  const gp::LogMetricChart flat{gp::Matrix3{}};
  gp::PotentialVector minkowski{};
  minkowski[gp::PotentialIndex::lapse] = 1.0;
  minkowski[gp::PotentialIndex::conformal_factor] = 1.0;
  const std::array<double, 3> normal{{0.0, 1.0, 0.0}};
  for (const double f : {0.0, -0.5}) {
    CAPTURE(f);
    CHECK_THROWS_WITH((gp::NormalCharacteristics{flat, minkowski, normal, f}),
                      Catch::Matchers::ContainsSubstring(
                          "The Gamma-driver parameter f must be positive"));
    CHECK_THROWS_WITH(
        gp::largest_characteristic_speed(flat, minkowski, normal, f),
        Catch::Matchers::ContainsSubstring(
            "The Gamma-driver parameter f must be positive"));
  }
}

// The physical-phi operator against the frozen log(phi) operator at the same
// state: A_n = S A_n^log S^-1 and |A_n| = S |A_n^log| S^-1 with S multiplying
// the three gradients of phi by phi, for random anisotropic metrics, shifts
// and conformal factors including small ones.
void test_phi_similarity(const gsl::not_null<std::mt19937*> gen,
                         const double f) {
  for (size_t sample = 0; sample < 12; ++sample) {
    const std::array<double, 2> phi_range =
        sample < 4 ? std::array<double, 2>{{0.05, 0.2}}
                   : std::array<double, 2>{{0.5, 2.0}};
    helpers::RandomState state{};
    std::array<double, 3> normal{};
    do {
      state =
          helpers::random_state(gen, 0.4, 0.2, 0.2, {{0.4, 1.5}}, phi_range);
      normal = helpers::random_unit_vector(gen);
    } while (transform_condition(gp::NormalCharacteristics{
                 gp::LogMetricChart{
                     gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])},
                 state.u, normal, f}) > 1.0e5);
    const double phi = state.u[gp::PotentialIndex::conformal_factor];
    CAPTURE(phi);
    gp::PotentialVector u_log = state.u;
    u_log[gp::PotentialIndex::conformal_factor] = std::log(phi);
    const gp::LogMetricChart chart{
        gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])};
    const auto similar = [phi](const Square& log_matrix) {
      Square result = log_matrix;
      for (size_t row = 0; row < n43; ++row) {
        for (size_t column = 0; column < n43; ++column) {
          const auto scale = [phi](const size_t index) {
            return index >= gp::number_of_velocities and
                           (index - gp::number_of_velocities) % 10 ==
                               gp::PotentialIndex::conformal_factor
                       ? phi
                       : 1.0;
          };
          result[row * n43 + column] *= scale(row) / scale(column);
        }
      }
      return result;
    };
    const Square actual = assemble([&](const auto result_w, const auto result_q,
                                       const auto& w, const auto& q) {
      gp::apply_normal_matrix(result_w, result_q, chart, state.u, normal, w, q,
                              f);
    });
    const Square expected = similar(to_square(pypp::call<DataVector>(
        module, "normal_matrix_log", to_data_vector(u_log),
        to_data_vector(normal), f)));
    CHECK(max_abs_difference(actual, expected) < 1e-12 * max_abs(expected));
    const Square actual_absolute =
        assemble([&](const auto result_w, const auto result_q, const auto& w,
                     const auto& q) {
          gp::apply_absolute_normal_matrix(result_w, result_q, chart, state.u,
                                           normal, w, q, f);
        });
    const gp::NormalCharacteristics characteristics{chart, state.u, normal, f};
    const Square expected_absolute = similar(to_square(pypp::call<DataVector>(
        module, "absolute_normal_matrix_log_schur", to_data_vector(u_log),
        to_data_vector(normal), f)));
    CHECK(max_abs_difference(actual_absolute, expected_absolute) <
          1.0e-12 * transform_condition(characteristics) *
              max_abs(expected_absolute));
  }
}

Square square_multiply(const Square& a, const Square& b) {
  Square result(n43 * n43, 0.0);
  for (size_t row = 0; row < n43; ++row) {
    for (size_t inner = 0; inner < n43; ++inner) {
      const double left = a[row * n43 + inner];
      if (left == 0.0) {
        continue;
      }
      for (size_t column = 0; column < n43; ++column) {
        result[row * n43 + column] += left * b[inner * n43 + column];
      }
    }
  }
  return result;
}

void unflatten_target(const gsl::not_null<gp::VelocityVector*> w,
                      const gsl::not_null<gp::GradientVector*> q,
                      const std::array<double, n43>& flat) {
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    gsl::at(*w, a) = gsl::at(flat, a);
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(gsl::at(*q, i), a) = gsl::at(flat, 13 + 10 * i + a);
    }
  }
}

gp::NormalSubspaceVector unit_normal_subspace(const size_t index) {
  gp::NormalSubspaceVector unit{};
  gsl::at(unit, index) = 1.0;
  return unit;
}

// The GammaHat-b projector P_g of the full operator: the kernel entries of
// the characteristic transform depend only on the velocity components, so the
// projection of a full jump needs only its velocity jump.
std::array<double, n43> kernel_projection(
    const gp::NormalCharacteristics& characteristics,
    const std::array<double, 3>& normal, const gp::VelocityVector& jump_w) {
  gp::NormalSubspaceVector z{};
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    gsl::at(z, a) = gsl::at(jump_w, a);
  }
  auto fields = characteristics.characteristic_fields(z);
  for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
    if (not gp::NormalCharacteristics::is_kernel_field(k)) {
      gsl::at(fields, k) = 0.0;
    }
  }
  gp::VelocityVector w{};
  gp::GradientVector q{};
  gp::embed_normal_subspace_vector(
      make_not_null(&w), make_not_null(&q), normal,
      characteristics.normal_fields_from_characteristic_fields(fields));
  return flatten_target(w, q);
}

// A random gradient jump tangential to the Euclidean normal.
gp::GradientVector random_tangential(const gsl::not_null<std::mt19937*> gen,
                                     const std::array<double, 3>& normal) {
  std::normal_distribution<double> dist(0.0, 1.0);
  const double normal_squared =
      normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
  gp::GradientVector tangential{};
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    const std::array<double, 3> vector{{dist(*gen), dist(*gen), dist(*gen)}};
    const double projection = (vector[0] * normal[0] + vector[1] * normal[1] +
                               vector[2] * normal[2]) /
                              normal_squared;
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(gsl::at(tangential, i), a) =
          gsl::at(vector, i) - gsl::at(normal, i) * projection;
    }
  }
  return tangential;
}

// Equivalences and eigenvector actions of apply_upwind_and_penalties: pure
// upwinding and uniform penalties reproduce the previous operator, the
// (1,1,0) candidate removes exactly the GammaHat-b projector, and the three
// penalty groups act on their full eigenvectors, including the stationary
// modes carrying tangential-gradient mismatch.
void test_upwind_and_penalties(const std::vector<Case>& all_cases,
                               const double f,
                               const gsl::not_null<std::mt19937*> gen) {
  std::normal_distribution<double> dist(0.0, 1.0);
  constexpr size_t n23 = gp::number_of_normal_components;
  for (const auto& [state, normal] : all_cases) {
    CAPTURE(normal);
    CAPTURE(state.u);
    const gp::LogMetricChart chart{
        gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])};
    const gp::NormalCharacteristics characteristics{chart, state.u, normal, f};
    const double condition = transform_condition(characteristics);
    CAPTURE(condition);
    double largest_speed = 0.0;
    double smallest_speed = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < n23; ++k) {
      const double speed = std::abs(gsl::at(characteristics.speeds(), k));
      largest_speed = std::max(largest_speed, speed);
      if (not gp::NormalCharacteristics::is_kernel_field(k)) {
        smallest_speed = std::min(smallest_speed, speed);
      }
    }
    // Dividing by the speeds (the unequal sigma_p, sigma_t branch and the
    // reference solve below) amplifies errors by their spread.
    const double oracle_condition =
        std::max(condition, 10.0 * largest_speed / smallest_speed);
    CAPTURE(oracle_condition);

    const auto apply_full = [&](const gp::VelocityVector& jw,
                                const gp::GradientVector& jq,
                                const double upwind, const double sigma_p,
                                const double sigma_t, const double sigma_g) {
      const auto flux = gp::normal_flux(chart, state.u, normal, jw, jq, f);
      gp::VelocityVector w{};
      gp::GradientVector q{};
      characteristics.apply_upwind_and_penalties(
          make_not_null(&w), make_not_null(&q), normal, jw, jq, flux, upwind,
          sigma_p, sigma_t, sigma_g);
      return flatten_target(w, q);
    };

    // A random full jump, including tangential gradient content.
    gp::VelocityVector jump_w{};
    gp::GradientVector jump_q{};
    for (auto& component : jump_w) {
      component = dist(*gen);
    }
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        gsl::at(gsl::at(jump_q, i), a) = dist(*gen);
      }
    }
    const auto jump_flat = flatten_target(jump_w, jump_q);
    const auto flux =
        gp::normal_flux(chart, state.u, normal, jump_w, jump_q, f);

    // The GammaHat and b rows of the flux are equal, so the structural-kernel
    // entries of the transformed flux vanish identically, not just to
    // rounding.
    const auto flux_fields = characteristics.characteristic_fields(flux);
    for (size_t k = 0; k < n23; ++k) {
      if (gp::NormalCharacteristics::is_kernel_field(k)) {
        CHECK(gsl::at(flux_fields, k) == 0.0);
      }
    }

    // The previous upwind path from the unchanged primitives.
    gp::VelocityVector old_w{};
    gp::GradientVector old_q{};
    gp::embed_normal_subspace_vector(make_not_null(&old_w),
                                     make_not_null(&old_q), normal,
                                     characteristics.apply_sign(flux));
    const auto old_flat = flatten_target(old_w, old_q);
    double scale = 1.0;
    for (size_t row = 0; row < n43; ++row) {
      scale = std::max(scale, std::abs(gsl::at(old_flat, row)));
      scale = std::max(scale, std::abs(gsl::at(jump_flat, row)));
    }
    const double tolerance = 1.0e-13 * condition * scale;

    // Pure upwinding reproduces the previous operator; a zero factor with
    // zero penalties gives exact zeros.
    for (const double factor : {0.0, 1.0, 2.0}) {
      const auto actual = apply_full(jump_w, jump_q, factor, 0.0, 0.0, 0.0);
      for (size_t row = 0; row < n43; ++row) {
        if (factor == 0.0) {
          CHECK(gsl::at(actual, row) == 0.0);
        } else {
          CHECK(std::abs(gsl::at(actual, row) -
                         factor * gsl::at(old_flat, row)) < factor * tolerance);
        }
      }
    }

    // Uniform penalties are the previous operator plus sigma times the jump.
    for (const double sigma : {0.5, 1.0}) {
      const auto actual = apply_full(jump_w, jump_q, 1.0, sigma, sigma, sigma);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(actual, row) - gsl::at(old_flat, row) -
                       sigma * gsl::at(jump_flat, row)) < tolerance);
      }
    }

    // A rescaled covector: the upwind part is linear in the normal while the
    // full-operator eigenvectors, and so the penalties, are unchanged.
    {
      const double rescale = 1.5 + std::abs(dist(*gen));
      const std::array<double, 3> scaled_normal{
          {rescale * normal[0], rescale * normal[1], rescale * normal[2]}};
      const gp::NormalCharacteristics scaled_characteristics{chart, state.u,
                                                             scaled_normal, f};
      const auto scaled_flux =
          gp::normal_flux(chart, state.u, scaled_normal, jump_w, jump_q, f);
      gp::VelocityVector w{};
      gp::GradientVector q{};
      scaled_characteristics.apply_upwind_and_penalties(
          make_not_null(&w), make_not_null(&q), scaled_normal, jump_w, jump_q,
          scaled_flux, 1.0, 0.8, 0.3, 0.1);
      const auto scaled_actual = flatten_target(w, q);
      const auto unscaled_upwind =
          apply_full(jump_w, jump_q, 1.0, 0.0, 0.0, 0.0);
      const auto penalties = apply_full(jump_w, jump_q, 0.0, 0.8, 0.3, 0.1);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(scaled_actual, row) -
                       rescale * gsl::at(unscaled_upwind, row) -
                       gsl::at(penalties, row)) <
              1.0e-12 * oracle_condition * (1.0 + rescale) * scale);
      }
    }

    // The (1,1,0) candidate removes exactly the GammaHat-b projector.
    const auto kernel_part = kernel_projection(characteristics, normal, jump_w);
    {
      const auto actual = apply_full(jump_w, jump_q, 1.0, 1.0, 1.0, 0.0);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(actual, row) - gsl::at(old_flat, row) -
                       gsl::at(jump_flat, row) + gsl::at(kernel_part, row)) <
              tolerance);
      }
    }

    // The projection depends only on the difference of the GammaHat and b
    // jumps, and a jump with equal GammaHat and b jumps has no kernel content:
    // the candidate then returns the uniform-penalty correction.
    {
      gp::VelocityVector jump_w_equal = jump_w;
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(jump_w_equal, gp::VelocityIndex::b + i) =
            gsl::at(jump_w, gp::VelocityIndex::gamma_hat + i);
      }
      const auto kernel_equal =
          kernel_projection(characteristics, normal, jump_w_equal);
      gp::VelocityVector jump_w_shifted = jump_w;
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(jump_w_shifted, gp::VelocityIndex::gamma_hat + i) += 0.3;
        gsl::at(jump_w_shifted, gp::VelocityIndex::b + i) += 0.3;
      }
      const auto kernel_shifted =
          kernel_projection(characteristics, normal, jump_w_shifted);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(kernel_equal, row)) < tolerance);
        CHECK(std::abs(gsl::at(kernel_shifted, row) -
                       gsl::at(kernel_part, row)) < tolerance);
      }
      const auto candidate =
          apply_full(jump_w_equal, jump_q, 1.0, 1.0, 1.0, 0.0);
      const auto uniform = apply_full(jump_w_equal, jump_q, 1.0, 1.0, 1.0, 1.0);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(candidate, row) - gsl::at(uniform, row)) <
              tolerance);
      }
    }

    // Linearity in the jump at fixed distinct coefficients.
    {
      gp::VelocityVector jump_w_2{};
      gp::GradientVector jump_q_2{};
      for (auto& component : jump_w_2) {
        component = dist(*gen);
      }
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          gsl::at(gsl::at(jump_q_2, i), a) = dist(*gen);
        }
      }
      gp::VelocityVector jump_w_sum{};
      gp::GradientVector jump_q_sum{};
      for (size_t a = 0; a < gp::number_of_velocities; ++a) {
        gsl::at(jump_w_sum, a) =
            gsl::at(jump_w, a) + 2.0 * gsl::at(jump_w_2, a);
      }
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          gsl::at(gsl::at(jump_q_sum, i), a) =
              gsl::at(gsl::at(jump_q, i), a) +
              2.0 * gsl::at(gsl::at(jump_q_2, i), a);
        }
      }
      const auto first = apply_full(jump_w, jump_q, 1.0, 0.8, 0.3, 0.1);
      const auto second = apply_full(jump_w_2, jump_q_2, 1.0, 0.8, 0.3, 0.1);
      const auto combined =
          apply_full(jump_w_sum, jump_q_sum, 1.0, 0.8, 0.3, 0.1);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(combined, row) - gsl::at(first, row) -
                       2.0 * gsl::at(second, row)) <
              3.0 * oracle_condition * 1.0e-13 * scale);
      }
    }

    // Dense identities of the GammaHat-b projector: a projector of rank
    // three annihilated by the full operator on both sides.
    const Square a_n = assemble([&](const auto result_w, const auto result_q,
                                    const auto& w, const auto& q) {
      gp::apply_normal_matrix(result_w, result_q, chart, state.u, normal, w, q,
                              f);
    });
    const Square p_g = assemble([&](const auto result_w, const auto result_q,
                                    const auto& w, const auto& q) {
      (void)q;
      unflatten_target(result_w, result_q,
                       kernel_projection(characteristics, normal, w));
    });
    const double p_scale = std::max(1.0, max_abs(p_g));
    const double a_scale = std::max(1.0, max_abs(a_n));
    CHECK(max_abs_difference(square_multiply(p_g, p_g), p_g) <
          1.0e-12 * condition * p_scale);
    CHECK(max_abs(square_multiply(a_n, p_g)) <
          1.0e-12 * condition * a_scale * p_scale);
    CHECK(max_abs(square_multiply(p_g, a_n)) <
          1.0e-12 * condition * a_scale * p_scale);
    double trace = 0.0;
    for (size_t d = 0; d < n43; ++d) {
      trace += p_g[d * n43 + d];
    }
    CHECK(trace == approx(3.0).epsilon(1.0e-10 * condition));

    // Dense forward and inverse transforms and the dense normal block M.
    blaze::DynamicMatrix<double> t_matrix(n23, n23);
    blaze::DynamicMatrix<double> t_inverse(n23, n23);
    blaze::DynamicMatrix<double> m(n23, n23);
    for (size_t column = 0; column < n23; ++column) {
      const auto unit = unit_normal_subspace(column);
      const auto forward = characteristics.characteristic_fields(unit);
      const auto backward =
          characteristics.normal_fields_from_characteristic_fields(unit);
      gp::VelocityVector w{};
      gp::GradientVector q{};
      gp::embed_normal_subspace_vector(make_not_null(&w), make_not_null(&q),
                                       normal, unit);
      const auto image = gp::normal_flux(chart, state.u, normal, w, q, f);
      for (size_t row = 0; row < n23; ++row) {
        t_matrix(row, column) = gsl::at(forward, row);
        t_inverse(row, column) = gsl::at(backward, row);
        m(row, column) = gsl::at(image, row);
      }
    }
    // M completed by the kernel projector R_k L_k is invertible; for a
    // right-hand side with no left-kernel content its inverse solves
    // M x = b with no kernel characteristic content. This is the reference
    // construction of the K map of the stationary eigenvectors.
    blaze::DynamicMatrix<double> m_completed = m;
    for (size_t k = 0; k < n23; ++k) {
      if (not gp::NormalCharacteristics::is_kernel_field(k)) {
        continue;
      }
      for (size_t row = 0; row < n23; ++row) {
        for (size_t column = 0; column < n23; ++column) {
          m_completed(row, column) += t_inverse(row, k) * t_matrix(k, column);
        }
      }
    }
    blaze::invert(m_completed);

    // A stationary eigenvector carrying a random tangential-gradient jump.
    const gp::GradientVector tangential = random_tangential(gen, normal);
    const auto rhs = gp::normal_flux(chart, state.u, normal,
                                     gp::VelocityVector{}, tangential, f);
    blaze::DynamicVector<double> rhs_vector(n23);
    for (size_t row = 0; row < n23; ++row) {
      rhs_vector[row] = gsl::at(rhs, row);
    }
    const blaze::DynamicVector<double> k_t = m_completed * rhs_vector;
    double rhs_scale = 1.0;
    double k_t_scale = 1.0;
    for (size_t row = 0; row < n23; ++row) {
      rhs_scale = std::max(rhs_scale, std::abs(rhs_vector[row]));
      k_t_scale = std::max(k_t_scale, std::abs(k_t[row]));
    }
    const blaze::DynamicVector<double> solve_residual = m * k_t - rhs_vector;
    gp::NormalSubspaceVector k_t_subspace{};
    for (size_t row = 0; row < n23; ++row) {
      CHECK(std::abs(solve_residual[row]) <
            1.0e-11 * oracle_condition * rhs_scale);
      gsl::at(k_t_subspace, row) = k_t[row];
    }
    const auto k_t_fields = characteristics.characteristic_fields(k_t_subspace);
    for (size_t k = 0; k < n23; ++k) {
      if (gp::NormalCharacteristics::is_kernel_field(k)) {
        CHECK(std::abs(gsl::at(k_t_fields, k)) <
              1.0e-11 * oracle_condition * k_t_scale);
      }
    }
    gp::VelocityVector stationary_w{};
    gp::GradientVector stationary_q{};
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      gsl::at(stationary_w, a) = -k_t[a];
    }
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        gsl::at(gsl::at(stationary_q, i), a) =
            -gsl::at(normal, i) * k_t[gp::number_of_velocities + a] +
            gsl::at(gsl::at(tangential, i), a);
      }
    }
    const auto stationary_flat = flatten_target(stationary_w, stationary_q);
    double stationary_scale = 1.0;
    for (size_t row = 0; row < n43; ++row) {
      stationary_scale =
          std::max(stationary_scale, std::abs(gsl::at(stationary_flat, row)));
    }
    // The full operator annihilates it (independent check through the dense
    // column assembly).
    {
      const auto image = multiply(a_n, stationary_flat);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(image, row)) <
              1.0e-10 * oracle_condition * largest_speed * stationary_scale);
      }
    }
    // The new operator weights it with sigma_t alone.
    {
      const auto actual =
          apply_full(stationary_w, stationary_q, 0.0, 0.0, 0.7, 0.0);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(actual, row) -
                       0.7 * gsl::at(stationary_flat, row)) <
              1.0e-10 * oracle_condition * stationary_scale);
      }
    }

    // The production stationary coupling solves the same defining equations:
    // the inverse transform of zero characteristic amplitudes with this
    // tangential part is the dense stationary eigenvector.
    {
      gp::VelocityVector production_w{};
      gp::GradientVector production_q{};
      characteristics.full_fields_from_characteristic_fields(
          make_not_null(&production_w), make_not_null(&production_q), normal,
          gp::NormalSubspaceVector{}, tangential);
      const auto production_flat = flatten_target(production_w, production_q);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(production_flat, row) -
                       gsl::at(stationary_flat, row)) <
              1.0e-10 * oracle_condition * stationary_scale);
      }
    }

    // Round trips of the full transform and the amplitude action of the full
    // operator: A_n maps the amplitudes (c, t) to (lambda c, 0).
    {
      gp::NormalSubspaceVector forward_fields{};
      gp::GradientVector forward_tangential{};
      characteristics.full_characteristic_fields(
          make_not_null(&forward_fields), make_not_null(&forward_tangential),
          normal, jump_w, jump_q);
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        CHECK(std::abs(normal[0] * gsl::at(forward_tangential[0], a) +
                       normal[1] * gsl::at(forward_tangential[1], a) +
                       normal[2] * gsl::at(forward_tangential[2], a)) <
              1.0e-13 * oracle_condition * scale);
      }
      gp::VelocityVector back_w{};
      gp::GradientVector back_q{};
      characteristics.full_fields_from_characteristic_fields(
          make_not_null(&back_w), make_not_null(&back_q), normal,
          forward_fields, forward_tangential);
      const auto back_flat = flatten_target(back_w, back_q);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(back_flat, row) - gsl::at(jump_flat, row)) <
              1.0e-12 * oracle_condition * scale);
      }
      // forward of inverse on random amplitudes.
      gp::NormalSubspaceVector amplitudes{};
      for (auto& amplitude : amplitudes) {
        amplitude = dist(*gen);
      }
      const gp::GradientVector amplitude_tangential =
          random_tangential(gen, normal);
      gp::VelocityVector mode_w{};
      gp::GradientVector mode_q{};
      characteristics.full_fields_from_characteristic_fields(
          make_not_null(&mode_w), make_not_null(&mode_q), normal, amplitudes,
          amplitude_tangential);
      gp::NormalSubspaceVector recovered_fields{};
      gp::GradientVector recovered_tangential{};
      characteristics.full_characteristic_fields(
          make_not_null(&recovered_fields),
          make_not_null(&recovered_tangential), normal, mode_w, mode_q);
      double amplitude_scale = 1.0;
      for (size_t k = 0; k < n23; ++k) {
        amplitude_scale =
            std::max(amplitude_scale, std::abs(gsl::at(amplitudes, k)));
      }
      for (size_t k = 0; k < n23; ++k) {
        CHECK(std::abs(gsl::at(recovered_fields, k) - gsl::at(amplitudes, k)) <
              1.0e-11 * oracle_condition * amplitude_scale);
      }
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          CHECK(std::abs(gsl::at(gsl::at(recovered_tangential, i), a) -
                         gsl::at(gsl::at(amplitude_tangential, i), a)) <
                1.0e-11 * oracle_condition * amplitude_scale);
        }
      }
      // The dense operator maps the mode to the speed-weighted amplitudes.
      const auto image = multiply(a_n, flatten_target(mode_w, mode_q));
      gp::VelocityVector image_w{};
      gp::GradientVector image_q{};
      unflatten_target(make_not_null(&image_w), make_not_null(&image_q), image);
      gp::NormalSubspaceVector image_fields{};
      gp::GradientVector image_tangential{};
      characteristics.full_characteristic_fields(
          make_not_null(&image_fields), make_not_null(&image_tangential),
          normal, image_w, image_q);
      for (size_t k = 0; k < n23; ++k) {
        CHECK(std::abs(gsl::at(image_fields, k) -
                       gsl::at(characteristics.speeds(), k) *
                           gsl::at(amplitudes, k)) <
              1.0e-9 * oracle_condition * largest_speed * amplitude_scale);
      }
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          CHECK(std::abs(gsl::at(gsl::at(image_tangential, i), a)) <
                1.0e-9 * oracle_condition * largest_speed * amplitude_scale);
        }
      }
    }

    // Path equivalences: the fused dissipation agrees with the general path
    // composed from the public transforms, at the uniform and candidate
    // settings it shortcuts.
    const auto general_path = [&](const gp::VelocityVector& jw,
                                  const gp::GradientVector& jq,
                                  const double upwind, const double sigma_p,
                                  const double sigma_t, const double sigma_g) {
      gp::NormalSubspaceVector fields{};
      gp::GradientVector forward_tangential{};
      characteristics.full_characteristic_fields(
          make_not_null(&fields), make_not_null(&forward_tangential), normal,
          jw, jq);
      for (size_t k = 0; k < n23; ++k) {
        if (gp::NormalCharacteristics::is_kernel_field(k)) {
          gsl::at(fields, k) *= sigma_g;
        } else {
          gsl::at(fields, k) *=
              upwind * std::abs(gsl::at(characteristics.speeds(), k)) + sigma_p;
        }
      }
      gp::GradientVector scaled_tangential{};
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          gsl::at(gsl::at(scaled_tangential, i), a) =
              sigma_t * gsl::at(gsl::at(forward_tangential, i), a);
        }
      }
      gp::VelocityVector w{};
      gp::GradientVector q{};
      characteristics.full_fields_from_characteristic_fields(
          make_not_null(&w), make_not_null(&q), normal, fields,
          scaled_tangential);
      return flatten_target(w, q);
    };
    for (const auto& [sigma_p, sigma_t, sigma_g] :
         std::array<std::array<double, 3>, 3>{
             {{{1.0, 1.0, 1.0}}, {{1.0, 1.0, 0.0}}, {{0.5, 0.5, 2.0}}}}) {
      const auto fused =
          apply_full(jump_w, jump_q, 1.0, sigma_p, sigma_t, sigma_g);
      const auto general =
          general_path(jump_w, jump_q, 1.0, sigma_p, sigma_t, sigma_g);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(fused, row) - gsl::at(general, row)) <
              1.0e-11 * oracle_condition * (largest_speed + 1.0) * scale);
      }
    }

    // Independent oracle for the general path: the flux-division evaluation,
    // valid away from degeneracies. The propagating amplitudes are the
    // transformed flux over the speeds; the kernel amplitudes come from the
    // normal-subspace part of the jump.
    {
      const double sigma_p = 0.8;
      const double sigma_t = 0.3;
      const double sigma_g = 0.1;
      gp::NormalSubspaceVector z{};
      gp::GradientVector oracle_tangential{};
      const double normal_squared =
          normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
      for (size_t a = 0; a < gp::number_of_velocities; ++a) {
        gsl::at(z, a) = gsl::at(jump_w, a);
      }
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        const double r = (normal[0] * gsl::at(jump_q[0], a) +
                          normal[1] * gsl::at(jump_q[1], a) +
                          normal[2] * gsl::at(jump_q[2], a)) /
                         normal_squared;
        gsl::at(z, gp::number_of_velocities + a) = r;
        for (size_t i = 0; i < 3; ++i) {
          gsl::at(gsl::at(oracle_tangential, i), a) =
              gsl::at(gsl::at(jump_q, i), a) - gsl::at(normal, i) * r;
        }
      }
      const auto transformed_flux = characteristics.characteristic_fields(flux);
      const auto zeta = characteristics.characteristic_fields(z);
      gp::NormalSubspaceVector weighted{};
      for (size_t k = 0; k < n23; ++k) {
        if (gp::NormalCharacteristics::is_kernel_field(k)) {
          gsl::at(weighted, k) = sigma_g * gsl::at(zeta, k);
        } else {
          const double speed = gsl::at(characteristics.speeds(), k);
          gsl::at(weighted, k) =
              (speed < 0.0 ? -1.0 : 1.0) * gsl::at(transformed_flux, k) +
              sigma_t * gsl::at(zeta, k) +
              (sigma_p - sigma_t) * gsl::at(transformed_flux, k) / speed;
        }
      }
      gp::VelocityVector oracle_w{};
      gp::GradientVector oracle_q{};
      gp::embed_normal_subspace_vector(
          make_not_null(&oracle_w), make_not_null(&oracle_q), normal,
          characteristics.normal_fields_from_characteristic_fields(weighted));
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          gsl::at(gsl::at(oracle_q, i), a) +=
              sigma_t * gsl::at(gsl::at(oracle_tangential, i), a);
        }
      }
      const auto oracle_flat = flatten_target(oracle_w, oracle_q);
      const auto actual =
          apply_full(jump_w, jump_q, 1.0, sigma_p, sigma_t, sigma_g);
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(actual, row) - gsl::at(oracle_flat, row)) <
              1.0e-10 * oracle_condition * (largest_speed + 1.0) * scale);
      }
    }

    // Kernel eigenvectors get sigma_g, propagating eigenvectors get
    // abs(speed) + sigma_p (through the general path).
    for (size_t k = 0; k < n23; ++k) {
      const auto unit = unit_normal_subspace(k);
      gp::VelocityVector mode_w{};
      gp::GradientVector mode_q{};
      gp::embed_normal_subspace_vector(
          make_not_null(&mode_w), make_not_null(&mode_q), normal,
          characteristics.normal_fields_from_characteristic_fields(unit));
      const auto mode_flat = flatten_target(mode_w, mode_q);
      double mode_scale = 1.0;
      for (size_t row = 0; row < n43; ++row) {
        mode_scale = std::max(mode_scale, std::abs(gsl::at(mode_flat, row)));
      }
      CAPTURE(k);
      if (gp::NormalCharacteristics::is_kernel_field(k)) {
        const auto actual = apply_full(mode_w, mode_q, 0.0, 0.0, 0.0, 0.9);
        for (size_t row = 0; row < n43; ++row) {
          CHECK(std::abs(gsl::at(actual, row) - 0.9 * gsl::at(mode_flat, row)) <
                1.0e-11 * oracle_condition * mode_scale);
        }
      } else {
        const auto actual = apply_full(mode_w, mode_q, 1.0, 0.4, 0.0, 0.0);
        const double expected_factor =
            std::abs(gsl::at(characteristics.speeds(), k)) + 0.4;
        for (size_t row = 0; row < n43; ++row) {
          CHECK(std::abs(gsl::at(actual, row) -
                         expected_factor * gsl::at(mode_flat, row)) <
                1.0e-11 * oracle_condition * (largest_speed + 1.0) *
                    mode_scale);
        }
      }
    }
  }
}

// The dissipation of apply_upwind_and_penalties at the normal mesh
// velocity v_n, assembled as a dense matrix.
Square assemble_dissipation(const gp::NormalCharacteristics& characteristics,
                            const gp::LogMetricChart& chart,
                            const gp::PotentialVector& u,
                            const std::array<double, 3>& normal, const double f,
                            const double upwind, const double sigma_p,
                            const double sigma_t, const double sigma_g,
                            const double v_n) {
  return assemble([&](const auto result_w, const auto result_q, const auto& w,
                      const auto& q) {
    characteristics.apply_upwind_and_penalties(
        result_w, result_q, normal, w, q,
        gp::normal_flux(chart, u, normal, w, q, f), upwind, sigma_p, sigma_t,
        sigma_g, v_n);
  });
}

// The grid-time weights (|lambda_k + v_n| upwind + sigma_p on the
// propagating, |v_n| upwind + sigma_g on the kernel and |v_n| upwind +
// sigma_t on the tangential amplitudes) applied through the public full
// transforms, which resolve every eigenvector (valid away from coalescing
// speeds and zero speeds).
std::array<double, n43> composed_relative_path(
    const gp::NormalCharacteristics& characteristics,
    const std::array<double, 3>& normal, const gp::VelocityVector& jump_w,
    const gp::GradientVector& jump_q, const double upwind, const double sigma_p,
    const double sigma_t, const double sigma_g, const double v_n) {
  gp::NormalSubspaceVector fields{};
  gp::GradientVector tangential{};
  characteristics.full_characteristic_fields(make_not_null(&fields),
                                             make_not_null(&tangential), normal,
                                             jump_w, jump_q);
  for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
    gsl::at(fields, k) *=
        gp::NormalCharacteristics::is_kernel_field(k)
            ? upwind * std::abs(v_n) + sigma_g
            : upwind * std::abs(gsl::at(characteristics.speeds(), k) + v_n) +
                  sigma_p;
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(gsl::at(tangential, i), a) *= upwind * std::abs(v_n) + sigma_t;
    }
  }
  gp::VelocityVector w{};
  gp::GradientVector q{};
  characteristics.full_fields_from_characteristic_fields(
      make_not_null(&w), make_not_null(&q), normal, fields, tangential);
  return flatten_target(w, q);
}

// The relative dissipation D |A_n + v_n I| + sigma_p P_p + sigma_t P_t +
// sigma_g P_g of a moving mesh on the admissible states:
// - against the eigenvector-resolved composition of the public full
//   transforms with the shifted weights (both signs of v_n, a propagating
//   speed exactly at zero relative speed, and just across it), for external
//   (zero), production internal (0, 1, 0) and general penalties;
// - the external (zero-penalty) dissipation against the independent ordered
//   Schur |A_n + v_n I| for the zero, upwind and doubled factors;
// - continuity of the moving evaluation into the static sign shortcut.
void test_moving_upwind_and_penalties(const std::vector<Case>& all_cases,
                                      const double f,
                                      const gsl::not_null<std::mt19937*> gen) {
  std::normal_distribution<double> dist(0.0, 1.0);
  constexpr size_t n23 = gp::number_of_normal_components;
  size_t case_index = 0;
  for (const auto& [state, normal] : all_cases) {
    CAPTURE(normal);
    CAPTURE(state.u);
    const gp::LogMetricChart chart{
        gp::stf_decode(&state.u[gp::PotentialIndex::log_metric])};
    const gp::NormalCharacteristics characteristics{chart, state.u, normal, f};
    const double condition = transform_condition(characteristics);
    double largest_speed = 0.0;
    double smallest_speed = std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < n23; ++k) {
      const double speed = std::abs(gsl::at(characteristics.speeds(), k));
      largest_speed = std::max(largest_speed, speed);
      if (not gp::NormalCharacteristics::is_kernel_field(k)) {
        smallest_speed = std::min(smallest_speed, speed);
      }
    }
    const double oracle_condition =
        std::max(condition, 10.0 * largest_speed / smallest_speed);
    CAPTURE(oracle_condition);
    gp::VelocityVector jump_w{};
    gp::GradientVector jump_q{};
    for (auto& component : jump_w) {
      component = dist(*gen);
    }
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        gsl::at(gsl::at(jump_q, i), a) = dist(*gen);
      }
    }
    const auto jump_flat = flatten_target(jump_w, jump_q);
    double scale = 1.0;
    for (const double value : jump_flat) {
      scale = std::max(scale, std::abs(value));
    }
    const auto flux =
        gp::normal_flux(chart, state.u, normal, jump_w, jump_q, f);
    const auto apply = [&](const double upwind, const double sigma_p,
                           const double sigma_t, const double sigma_g,
                           const double v_n) {
      gp::VelocityVector w{};
      gp::GradientVector q{};
      characteristics.apply_upwind_and_penalties(
          make_not_null(&w), make_not_null(&q), normal, jump_w, jump_q, flux,
          upwind, sigma_p, sigma_t, sigma_g, v_n);
      return flatten_target(w, q);
    };
    // The vector light speed exactly at zero relative speed, and across it.
    const double crossing = -gsl::at(characteristics.speeds(), 4);
    for (const double v_n :
         {0.31, -0.47, 1.7, crossing, crossing * (1.0 + 1.0e-9),
          crossing * (1.0 - 1.0e-9)}) {
      CAPTURE(v_n);
      for (const auto& [sigma_p, sigma_t, sigma_g] :
           std::array<std::array<double, 3>, 3>{
               {{{0.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}, {{0.8, 0.3, 0.1}}}}) {
        CAPTURE(sigma_p);
        CAPTURE(sigma_t);
        CAPTURE(sigma_g);
        const auto actual = apply(1.0, sigma_p, sigma_t, sigma_g, v_n);
        const auto expected =
            composed_relative_path(characteristics, normal, jump_w, jump_q, 1.0,
                                   sigma_p, sigma_t, sigma_g, v_n);
        for (size_t row = 0; row < n43; ++row) {
          CHECK(std::abs(gsl::at(actual, row) - gsl::at(expected, row)) <
                1.0e-10 * oracle_condition *
                    (largest_speed + std::abs(v_n) + 1.0) * scale);
        }
      }
    }
    // The moving evaluation is continuous into the static sign route.
    for (const auto& [sigma, sigma_g] :
         std::array<std::array<double, 2>, 2>{{{{0.0, 0.0}}, {{0.5, 2.0}}}}) {
      const auto shortcut = apply(1.0, sigma, sigma, sigma_g, 0.0);
      for (const double v_n : {1.0e-13, -1.0e-13}) {
        const auto moving = apply(1.0, sigma, sigma, sigma_g, v_n);
        for (size_t row = 0; row < n43; ++row) {
          CHECK(std::abs(gsl::at(moving, row) - gsl::at(shortcut, row)) <
                1.0e-11 * condition * (largest_speed + 1.0) * scale);
        }
      }
    }
    // The external dissipation against the ordered Schur reference (a
    // subset of the states, to bound the run time).
    if (case_index++ % 4 == 0) {
      for (const double v_n : {0.31, -0.47}) {
        CAPTURE(v_n);
        const Square reference = to_square(pypp::call<DataVector>(
            module, "absolute_shifted_normal_matrix_schur_certified",
            to_data_vector(state.u), to_data_vector(normal), f, v_n));
        for (const double upwind : {0.0, 1.0, 2.0}) {
          CAPTURE(upwind);
          const Square actual =
              assemble_dissipation(characteristics, chart, state.u, normal, f,
                                   upwind, 0.0, 0.0, 0.0, v_n);
          if (upwind == 0.0) {
            CHECK(max_abs(actual) == 0.0);
            continue;
          }
          CHECK(max_abs_difference(actual, Square(reference.size(), 0.0)) >
                0.0);
          Square scaled_reference = reference;
          for (double& value : scaled_reference) {
            value *= upwind;
          }
          CHECK(max_abs_difference(actual, scaled_reference) <
                1.0e-11 * condition * upwind * max_abs(reference));
        }
      }
    }
  }
}

// Coalescing characteristic speeds under mesh motion: a Theta (light) or
// 1+log speed equal to a longitudinal shift speed, with zero physical shift
// (both pairs collide) and with nonzero shift, at the Gamma-driver parameter
// f, exactly and nearby, for a unit and a rescaled normal. With nonzero
// normal mesh velocities (none at a double zero relative speed):
// - the external dissipation for the zero, upwind and doubled factors is
//   finite and equals the factor times the ordered Schur |A_n + v_n I|;
// - the production internal penalties (0, 1, 0) are finite and continuous
//   across the collision (the coalescing modes have equal weights).
// A static zero speed (shift advection equal to the light speed) at nonzero
// v_n is a coalescence of a propagating speed with the stationary relative
// speed v_n: the external dissipation is finite and equals the Schur
// reference. An exact coincidence of the coupled speeds at zero relative
// speed (where the symbol is not diagonalizable) is evaluated by the ordinary
// branches, without any diagnosis, to finite values.
void test_moving_collisions(const double f) {
  const std::array<double, 3> oblique{{0.3, -0.5, 0.8}};
  for (const double v : {0.0, 0.18, -0.18}) {
    CAPTURE(v);
    const bool flat = v == 0.0;
    gp::PotentialVector u{};
    const double phi = flat ? 1.0 : 0.9;
    if (not flat) {
      const std::array<double, 5> h{{0.1, -0.2, 0.05, 0.15, -0.1}};
      for (size_t a = 0; a < 5; ++a) {
        gsl::at(u, gp::PotentialIndex::log_metric + a) = gsl::at(h, a);
      }
    }
    u[gp::PotentialIndex::conformal_factor] = phi;
    const gp::LogMetricChart chart{
        gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
    const double collision_speed =
        std::sqrt(0.25 * square(v) + 4.0 * f / 3.0) - 0.5 * std::abs(v);
    for (const double normal_scale : {1.0, 2.5}) {
      CAPTURE(normal_scale);
      std::array<double, 3> normal =
          flat ? std::array<double, 3>{{1.0, 0.0, 0.0}} : oblique;
      double norm_squared = 0.0;
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
          norm_squared += gsl::at(normal, i) * chart.inverse_metric()(i, j) *
                          gsl::at(normal, j);
        }
      }
      u[gp::PotentialIndex::shift] = v * std::sqrt(norm_squared) / normal[0];
      for (double& component : normal) {
        component *= normal_scale;
      }
      for (const double delta : {1.0e-4, -1.0e-6, 1.0e-8, 0.0}) {
        CAPTURE(delta);
        const double speed_over_phi = collision_speed * (1.0 + delta) / phi;
        for (const double lapse :
             {speed_over_phi, 0.5 * square(speed_over_phi)}) {
          CAPTURE(lapse);
          u[gp::PotentialIndex::lapse] = lapse;
          const gp::NormalCharacteristics characteristics{chart, u, normal, f};
          double largest_speed = 0.0;
          for (const double speed : characteristics.speeds()) {
            largest_speed = std::max(largest_speed, std::abs(speed));
          }
          for (const double v_n : {0.3 * normal_scale, -0.25 * normal_scale}) {
            CAPTURE(v_n);
            const Square reference = to_square(pypp::call<DataVector>(
                module, "absolute_shifted_normal_matrix_schur_certified",
                to_data_vector(u), to_data_vector(normal), f, v_n));
            for (const double upwind : {0.0, 1.0, 2.0}) {
              CAPTURE(upwind);
              const Square actual =
                  assemble_dissipation(characteristics, chart, u, normal, f,
                                       upwind, 0.0, 0.0, 0.0, v_n);
              for (const double value : actual) {
                CHECK(std::isfinite(value));
              }
              Square scaled_reference = reference;
              for (double& value : scaled_reference) {
                value *= upwind;
              }
              CHECK(max_abs_difference(actual, scaled_reference) <=
                    5.0e-12 * upwind * max_abs(reference));
            }
            // Internal penalties: finite at the collision and continuous.
            if (delta == 0.0) {
              const Square at_collision =
                  assemble_dissipation(characteristics, chart, u, normal, f,
                                       1.0, 0.0, 1.0, 0.0, v_n);
              for (const double value : at_collision) {
                CHECK(std::isfinite(value));
              }
              for (const double offset : {1.0e-9, -1.0e-9}) {
                gp::PotentialVector nearby = u;
                nearby[gp::PotentialIndex::lapse] *= 1.0 + offset;
                const gp::NormalCharacteristics nearby_characteristics{
                    chart, nearby, normal, f};
                const Square near_collision =
                    assemble_dissipation(nearby_characteristics, chart, nearby,
                                         normal, f, 1.0, 0.0, 1.0, 0.0, v_n);
                CHECK(max_abs_difference(at_collision, near_collision) <
                      1.0e-6 * (largest_speed + 1.0) *
                          std::max(1.0, max_abs(at_collision)));
              }
            }
          }
        }
      }
    }
  }
  // A static zero light speed at nonzero normal mesh velocity.
  {
    const gp::LogMetricChart flat{gp::Matrix3{}};
    const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
    for (const double relative_offset : {0.0, 1.0e-12, -1.0e-12}) {
      CAPTURE(relative_offset);
      gp::PotentialVector u{};
      u[gp::PotentialIndex::lapse] = 0.5;
      u[gp::PotentialIndex::conformal_factor] = 1.0;
      u[gp::PotentialIndex::shift] = 0.5 * (1.0 + relative_offset);
      const gp::NormalCharacteristics characteristics{flat, u, normal, f};
      for (const double v_n : {0.3, -0.2}) {
        CAPTURE(v_n);
        const Square actual = assemble_dissipation(
            characteristics, flat, u, normal, f, 1.0, 0.0, 0.0, 0.0, v_n);
        const Square reference = to_square(pypp::call<DataVector>(
            module, "absolute_shifted_normal_matrix_schur_certified",
            to_data_vector(u), to_data_vector(normal), f, v_n));
        CHECK(max_abs_difference(actual, reference) <=
              5.0e-12 * max_abs(reference));
      }
    }
  }
  // A Theta speed coinciding with a longitudinal shift speed (a
  // non-diagonalizable symbol, see test_complete_repeated_eigenspaces) at
  // exactly zero relative speed: the ordinary branches are evaluated without
  // any diagnosis of the coincidence.
  {
    const gp::LogMetricChart flat{gp::Matrix3{}};
    const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
    gp::PotentialVector u{};
    u[gp::PotentialIndex::conformal_factor] = 1.0;
    u[gp::PotentialIndex::lapse] = std::sqrt(4.0 * f / 3.0);
    const gp::NormalCharacteristics characteristics{flat, u, normal, f};
    for (const auto& [sigma_p, sigma_t, sigma_g] :
         std::array<std::array<double, 3>, 2>{
             {{{0.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}}}) {
      const Square actual = assemble_dissipation(
          characteristics, flat, u, normal, f, 1.0, sigma_p, sigma_t, sigma_g,
          -std::sqrt(4.0 * f / 3.0));
      for (const double value : actual) {
        CHECK(std::isfinite(value));
      }
    }
  }
}

namespace dense = helpers::dense;

dense::Matrix to_dense(const Square& a) {
  dense::Matrix result(n43, n43);
  for (size_t row = 0; row < n43; ++row) {
    for (size_t column = 0; column < n43; ++column) {
      result(row, column) = a[row * n43 + column];
    }
  }
  return result;
}

// Symbols with repeated and zero speeds at f = 1 (Ccz4::fd::System::f), flat
// conformal metric: the distinct speeds (including zero), known
// analytically, their multiplicities in the 43x43 normal matrix, and normal
// mesh velocities of both signs, zero, and at relative-speed crossings.
struct RepeatedSpeedCase {
  std::string name;
  gp::PotentialVector u;
  std::array<double, 3> normal;
  std::vector<double> speeds;
  std::vector<double> multiplicities;
  std::vector<double> mesh_velocities;
  // Whether a propagating speed is exactly zero (it coincides with the
  // twenty stationary and three GammaHat-b modes).
  bool zero_propagating_speed;
};

std::vector<RepeatedSpeedCase> repeated_speed_cases() {
  const auto state = [](const double lapse, const double shift_x) {
    gp::PotentialVector u{};
    u[gp::PotentialIndex::conformal_factor] = 1.0;
    u[gp::PotentialIndex::lapse] = lapse;
    u[gp::PotentialIndex::shift] = shift_x;
    return u;
  };
  const double r2 = std::sqrt(2.0);
  const double r43 = std::sqrt(4.0 / 3.0);
  const double transverse = std::sqrt(1.25);
  const double longitudinal = std::sqrt(19.0 / 12.0);
  const std::array<double, 3> oblique{{0.36, -0.48, 0.8}};
  std::vector<RepeatedSpeedCase> result{};
  // Minkowski: light, Theta and transverse shift at +-1, eight each.
  for (const auto& normal : {std::array<double, 3>{{1.0, 0.0, 0.0}}, oblique}) {
    result.push_back({"Minkowski",
                      state(1.0, 0.0),
                      normal,
                      {0.0, 1.0, -1.0, r2, -r2, r43, -r43},
                      {23.0, 8.0, 8.0, 1.0, 1.0, 1.0, 1.0},
                      {0.3, -0.3, 0.0, -1.0, 1.0},
                      false});
  }
  // Lapse 1/2, shift (1, 0, 0): the 1+log speed v - phi sqrt(2 alpha) is
  // zero, so the zero speed has multiplicity 24; light and Theta speeds are
  // 1/2 and 3/2 (six each). Along -x the speeds are reversed.
  for (const double sign : {1.0, -1.0}) {
    std::vector<double> speeds{0.0,
                               0.5,
                               1.5,
                               2.0,
                               0.5 + transverse,
                               0.5 - transverse,
                               0.5 + longitudinal,
                               0.5 - longitudinal};
    for (double& speed : speeds) {
      speed *= sign;
    }
    result.push_back({"Zero lapse speed",
                      state(0.5, 1.0),
                      {{sign, 0.0, 0.0}},
                      speeds,
                      {24.0, 6.0, 6.0, 1.0, 2.0, 2.0, 1.0, 1.0},
                      {0.3, -0.3, 0.0, -0.5 * sign, -1.5 * sign},
                      true});
  }
  // Lapse 2: light, Theta and 1+log speeds at +-2 (seven each), with a
  // non-unit covector (all speeds scale by its norm 2.5).
  {
    const double scale = 2.5;
    std::vector<double> speeds{0.0, 2.0, -2.0, 1.0, -1.0, r43, -r43};
    for (double& speed : speeds) {
      speed *= scale;
    }
    result.push_back(
        {"Lapse 2",
         state(2.0, 0.0),
         {{scale * oblique[0], scale * oblique[1], scale * oblique[2]}},
         speeds,
         {23.0, 7.0, 7.0, 2.0, 2.0, 1.0, 1.0},
         {0.3 * scale, -0.3 * scale, 0.0, -2.0 * scale, 2.0 * scale},
         false});
  }
  return result;
}

// Complete repeated eigenspaces and propagating speeds of zero inertial or
// zero relative speed. For each symbol of repeated_speed_cases, against the
// independently assembled normal matrix of the Python reference:
// - the square-free product over the distinct speeds annihilates A_n and the
//   reduced symbol M (both are diagonalizable), and the Lagrange projectors
//   on the distinct speeds have the expected ranks, sum to the identity and
//   satisfy A P_j = mu_j P_j;
// - the analytic speeds of the characteristic decomposition are these
//   speeds, with an exactly zero propagating speed where expected;
// - for every normal mesh velocity, upwind factor 0, 1, 2 and penalties
//   (external zero, production internal (0, 1, 0), unequal with sigma_g =
//   sigma_p or not, and equal), the dense action of
//   apply_upwind_and_penalties on all 43 unit jumps equals the family
//   reference D |A_n + v_n I| + sigma_p P_p + sigma_t P_t + sigma_g P_g of
//   the Lagrange projectors;
// - on the natural modes: an eigenvector of nonzero speed mu receives
//   D |mu + v_n| + sigma_p, a stationary mode J(-M^# B t) + (0, t) (checked
//   to be a zero-speed eigenvector of A_n) receives D |v_n| + sigma_t, and a
//   propagating mode of zero speed (checked to be a zero-speed eigenvector
//   without GammaHat-b content, and to exist only where expected) keeps the
//   propagating weight D |v_n| + sigma_p.
// For contrast, where a Theta speed equals a longitudinal shift speed the
// symbol is not diagonalizable: the square-free product does not annihilate
// it.
void test_complete_repeated_eigenspaces(
    const gsl::not_null<std::mt19937*> gen) {
  const double f = 1.0;
  std::normal_distribution<double> dist(0.0, 1.0);
  const auto random_vector = [&dist, &gen](const size_t size) {
    blaze::DynamicVector<double> result(size);
    for (size_t i = 0; i < size; ++i) {
      result[i] = dist(*gen);
    }
    return result;
  };
  const auto max_abs_vector = [](const blaze::DynamicVector<double>& v) {
    double result = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
      result = std::max(result, std::abs(v[i]));
    }
    return result;
  };
  for (const auto& test_case : repeated_speed_cases()) {
    CAPTURE(test_case.name);
    CAPTURE(test_case.normal);
    const auto& u = test_case.u;
    const auto& normal = test_case.normal;
    const gp::LogMetricChart chart{
        gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
    const gp::NormalCharacteristics characteristics{chart, u, normal, f};
    const dense::Matrix a = dense::normal_matrix(u, normal, f);
    const double a_scale = std::max(1.0, dense::max_abs(a));

    // The GammaHat-b projector of the individual transform (defined at these
    // states, where no Theta or lapse speed equals a longitudinal shift
    // speed).
    dense::Matrix kernel_projector(n43, n43, 0.0);
    for (size_t column = 0; column < gp::number_of_velocities; ++column) {
      const auto image =
          kernel_projection(characteristics, normal, unit_w(column));
      for (size_t row = 0; row < n43; ++row) {
        kernel_projector(row, column) = gsl::at(image, row);
      }
    }
    const dense::FamilyReference reference{a, normal, test_case.speeds,
                                           kernel_projector};
    const auto& family = reference.family();
    CHECK(family.annihilation_residual < 1.0e-13);
    CHECK(reference.reduced_family().annihilation_residual < 1.0e-13);
    dense::Matrix sum(n43, n43, 0.0);
    for (size_t j = 0; j < family.values.size(); ++j) {
      const dense::Matrix& projector = family.projectors[j];
      CAPTURE(family.values[j]);
      CHECK(dense::trace(projector) ==
            approx(test_case.multiplicities[j]).epsilon(1.0e-9));
      CHECK(dense::max_abs(
                dense::Matrix{a * projector - family.values[j] * projector}) <
            1.0e-10 * a_scale * std::max(1.0, dense::max_abs(projector)));
      sum += projector;
    }
    CHECK(dense::max_abs(dense::Matrix{sum - dense::identity(n43)}) < 1.0e-10);
    // The analytic speeds.
    size_t zero_propagating_speeds = 0;
    for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
      const double speed = gsl::at(characteristics.speeds(), k);
      double distance = std::numeric_limits<double>::infinity();
      for (const double value : test_case.speeds) {
        distance = std::min(distance, std::abs(speed - value));
      }
      CHECK(distance < 1.0e-14 * a_scale);
      if (not gp::NormalCharacteristics::is_kernel_field(k) and speed == 0.0) {
        ++zero_propagating_speeds;
      }
    }
    CHECK(zero_propagating_speeds ==
          (test_case.zero_propagating_speed ? size_t{1} : size_t{0}));

    // Natural modes: stationary modes and zero-speed propagating modes
    // (the zero-speed eigenspace of M without GammaHat-b content).
    const dense::Matrix stationary = reference.stationary_modes();
    std::vector<blaze::DynamicVector<double>> stationary_modes{};
    for (size_t sample = 0; sample < 3; ++sample) {
      blaze::DynamicVector<double> mode{stationary * random_vector(n43)};
      CHECK(max_abs_vector(blaze::DynamicVector<double>{a * mode}) <
            1.0e-10 * a_scale * max_abs_vector(mode));
      stationary_modes.push_back(std::move(mode));
    }
    std::vector<blaze::DynamicVector<double>> zero_speed_modes{};
    {
      size_t zero_index = 0;
      while (test_case.speeds[zero_index] != 0.0) {
        ++zero_index;
      }
      for (size_t sample = 0; sample < 2; ++sample) {
        blaze::DynamicVector<double> x = random_vector(dense::n23);
        for (size_t i = 0; i < 3; ++i) {
          x[gp::VelocityIndex::b + i] = x[gp::VelocityIndex::gamma_hat + i];
        }
        const blaze::DynamicVector<double> mode{
            dense::embedding(normal) *
            reference.reduced_family().projectors[zero_index] * x};
        if (not test_case.zero_propagating_speed) {
          CHECK(max_abs_vector(mode) < 1.0e-10 * max_abs_vector(x));
          continue;
        }
        CHECK(max_abs_vector(mode) > 1.0e-3);
        CHECK(max_abs_vector(blaze::DynamicVector<double>{a * mode}) <
              1.0e-10 * a_scale * max_abs_vector(mode));
        for (size_t i = 0; i < 3; ++i) {
          CHECK(std::abs(mode[gp::VelocityIndex::gamma_hat + i] -
                         mode[gp::VelocityIndex::b + i]) <
                1.0e-10 * max_abs_vector(mode));
        }
        zero_speed_modes.push_back(mode);
      }
    }

    for (const double v_n : test_case.mesh_velocities) {
      CAPTURE(v_n);
      for (const double upwind : {0.0, 1.0, 2.0}) {
        CAPTURE(upwind);
        for (const auto& [sigma_p, sigma_t, sigma_g] :
             std::array<std::array<double, 3>, 5>{{{{0.0, 0.0, 0.0}},
                                                   {{0.0, 1.0, 0.0}},
                                                   {{0.8, 0.3, 0.8}},
                                                   {{0.8, 0.3, 0.1}},
                                                   {{0.5, 0.5, 2.0}}}}) {
          CAPTURE(sigma_p);
          CAPTURE(sigma_t);
          CAPTURE(sigma_g);
          const dense::Matrix actual = to_dense(
              assemble_dissipation(characteristics, chart, u, normal, f, upwind,
                                   sigma_p, sigma_t, sigma_g, v_n));
          const dense::Matrix expected =
              reference.dissipation(upwind, sigma_p, sigma_t, sigma_g, v_n);
          const double scale = std::max(1.0, dense::max_abs(expected));
          for (size_t row = 0; row < n43; ++row) {
            CAPTURE(row);
            CHECK(std::all_of(
                actual.begin(row), actual.end(row),
                [](const double value) { return std::isfinite(value); }));
          }
          CHECK(dense::max_abs(dense::Matrix{actual - expected}) <
                1.0e-10 * scale);
          // The natural modes.
          const auto check_mode = [&](const blaze::DynamicVector<double>& mode,
                                      const double weight) {
            const blaze::DynamicVector<double> image{actual * mode};
            CHECK(max_abs_vector(
                      blaze::DynamicVector<double>{image - weight * mode}) <
                  1.0e-10 * scale * max_abs_vector(mode));
          };
          for (size_t j = 0; j < family.values.size(); ++j) {
            if (family.values[j] == 0.0) {
              continue;
            }
            CAPTURE(family.values[j]);
            check_mode(blaze::DynamicVector<double>{family.projectors[j] *
                                                    random_vector(n43)},
                       upwind * std::abs(family.values[j] + v_n) + sigma_p);
          }
          for (const auto& mode : stationary_modes) {
            check_mode(mode, upwind * std::abs(v_n) + sigma_t);
          }
          for (const auto& mode : zero_speed_modes) {
            check_mode(mode, upwind * std::abs(v_n) + sigma_p);
          }
        }
      }
    }
  }

  // A pure normal jump has zero stationary-gradient penalty, including at
  // and on either side of a zero lapse speed. Applying 1/lambda to the full
  // flux instead of its tangential part loses precision here even though the
  // family projector on these jumps stays bounded.
  const std::array<double, 3> axis{{1.0, 0.0, 0.0}};
  const gp::LogMetricChart flat{gp::Matrix3{}};
  for (const double beta : {1.0 - 1.0e-13, 1.0, 1.0 + 1.0e-13}) {
    CAPTURE(beta);
    gp::PotentialVector u{};
    u[gp::PotentialIndex::lapse] = 0.5;
    u[gp::PotentialIndex::conformal_factor] = 1.0;
    u[gp::PotentialIndex::shift] = beta;
    const gp::NormalCharacteristics characteristics{flat, u, axis, f};
    gp::VelocityVector w{};
    w[gp::VelocityIndex::trace_extrinsic_curvature] = 0.37;
    w[gp::VelocityIndex::theta] = -0.29;
    gp::GradientVector q{};
    q[0][gp::PotentialIndex::lapse] = 0.83;
    q[0][gp::PotentialIndex::conformal_factor] = 0.19;
    gp::VelocityVector result_w{};
    gp::GradientVector result_q{};
    characteristics.apply_upwind_and_penalties(
        make_not_null(&result_w), make_not_null(&result_q), axis, w, q,
        gp::normal_flux(flat, u, axis, w, q, f), 0.0, 0.0, 1.0, 0.0, 0.3);
    for (const double value : flatten_target(result_w, result_q)) {
      CHECK(std::abs(value) < 1.0e-13);
    }
  }

  // A Theta (light) speed equal to a longitudinal shift speed: the
  // square-free product over the distinct speeds does not annihilate the
  // symbol (a nontrivial Jordan block), while squaring the factors of the
  // coincident speeds does.
  {
    const double light = std::sqrt(4.0 / 3.0);
    gp::PotentialVector u{};
    u[gp::PotentialIndex::conformal_factor] = 1.0;
    u[gp::PotentialIndex::lapse] = light;
    const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
    const dense::Matrix a = dense::normal_matrix(u, normal, f);
    const double gauge = std::sqrt(2.0 * light);
    const std::vector<double> distinct{0.0,    1.0,   -1.0,  light,
                                       -light, gauge, -gauge};
    CHECK(dense::spectral_family(a, distinct).annihilation_residual > 1.0e-8);
    std::vector<double> with_repeated = distinct;
    with_repeated.push_back(light);
    with_repeated.push_back(-light);
    const dense::Matrix unit = dense::identity(n43);
    dense::Matrix product = unit;
    for (const double value : with_repeated) {
      product = product * (a - value * unit);
    }
    CHECK(dense::max_abs(product) <
          1.0e-13 * std::pow(std::max(1.0, dense::max_abs(a)),
                             static_cast<double>(with_repeated.size())));
  }
}

// The conformal factor is no longer positive by construction: the normal
// operator, its characteristic decomposition and speeds reject it.
void test_conformal_factor_positivity(const double f) {
  const gp::LogMetricChart flat{gp::Matrix3{}};
  const std::array<double, 3> normal{{0.0, 1.0, 0.0}};
  for (const double phi : {0.0, -0.3}) {
    CAPTURE(phi);
    gp::PotentialVector u{};
    u[gp::PotentialIndex::lapse] = 1.0;
    u[gp::PotentialIndex::conformal_factor] = phi;
    CHECK_THROWS_WITH(
        (gp::NormalCharacteristics{flat, u, normal, f}),
        Catch::Matchers::ContainsSubstring("The conformal factor must be "
                                           "positive"));
    CHECK_THROWS_WITH(
        gp::largest_characteristic_speed(flat, u, normal, f),
        Catch::Matchers::ContainsSubstring("The conformal factor must be "
                                           "positive"));
    CHECK_THROWS_WITH(gp::normal_flux(flat, u, normal, gp::VelocityVector{},
                                      gp::GradientVector{}, f),
                      Catch::Matchers::ContainsSubstring(
                          "The conformal factor must be positive"));
  }
}
}  // namespace

// [[TimeOut, 60]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.NormalOperator",
    "[Unit][Evolution]") {
  pypp::SetupLocalPythonEnvironment local_python_env(
      "Evolution/Systems/Ccz4/GradientProjection/");
  MAKE_GENERATOR(gen);
  for (const double f : {1.0, 0.5, 1.25}) {
    CAPTURE(f);
    const auto all_cases = cases(make_not_null(&gen), f);
    test_normal_matrix(all_cases, f);
    test_absolute_matrix(all_cases, f);
    test_characteristics(all_cases, f, make_not_null(&gen));
    test_normalization_conversion(all_cases, f);
    test_upwind_and_penalties(all_cases, f, make_not_null(&gen));
    test_moving_upwind_and_penalties(all_cases, f, make_not_null(&gen));
    test_near_collisions(f);
    test_moving_collisions(f);
    if (f == 1.0) {
      test_complete_repeated_eigenspaces(make_not_null(&gen));
    }
    test_degeneracies(f);
    test_phi_similarity(make_not_null(&gen), f);
    test_conformal_factor_positivity(f);
  }
  test_gamma_driver_parameter();
}
