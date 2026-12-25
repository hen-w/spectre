// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/SimpleSparseMatrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryCorrections/UpwindGradientProjection.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/FamilyDissipationReference.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NormalOperator.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/ShellTestHelpers.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Framework/Pypp.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackIterator.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/TensorYlmFilter.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;
using Correction = gp::BoundaryCorrections::UpwindGradientProjection;
using gp::BoundaryCorrections::ExternalCorrection;
using helpers::to_data_vector;
constexpr const char* module = "GradientProjectionReference";
constexpr size_t n43 = gp::number_of_target_components;

struct Metavariables {
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<evolution::BoundaryCorrection, tmpl::list<Correction>>>;
  };
};

// Packaged data of one side of a face.
struct Side {
  gp::Tags::PackagedVelocities::type w;
  gp::Tags::PackagedGradients::type q;
  gp::Tags::PackagedPotentials::type u;
  tnsr::i<DataVector, 3> normal;
  // Empty means a static mesh (zero).
  Scalar<DataVector> normal_dot_mesh_velocity{};
};

// The face values of one side: physical fields and stored gradients.
struct RawSide {
  helpers::ChartData chart;
  gp::Tags::PotentialGradients::type q;
  tnsr::i<DataVector, 3> normal;
  std::optional<Scalar<DataVector>> normal_dot_mesh_velocity{};
};

struct Output {
  gp::Tags::VelocityTarget::type w;
  gp::Tags::GradientTarget::type q;
  gp::Tags::PotentialRateTarget::type u;
};

Side package(const Correction& correction, const RawSide& raw,
             const gsl::not_null<double*> largest_speed) {
  const size_t n = get(raw.chart.lapse).size();
  Side packaged{gp::Tags::PackagedVelocities::type{n},
                gp::Tags::PackagedGradients::type{n},
                gp::Tags::PackagedPotentials::type{n},
                tnsr::i<DataVector, 3>{n}, Scalar<DataVector>{n}};
  const auto& chart = raw.chart;
  *largest_speed = correction.dg_package_data(
      make_not_null(&packaged.w), make_not_null(&packaged.q),
      make_not_null(&packaged.u), make_not_null(&packaged.normal),
      make_not_null(&packaged.normal_dot_mesh_velocity), chart.conformal_metric,
      chart.conformal_factor, chart.a_tilde, chart.trace_extrinsic_curvature,
      chart.theta, chart.gamma_hat, chart.lapse, chart.shift, chart.b, raw.q,
      raw.normal, std::nullopt, raw.normal_dot_mesh_velocity,
      Direction<3>::upper_xi());
  return packaged;
}

Scalar<DataVector> normal_dot_mesh_velocity_or_zero(const Side& side,
                                                    const size_t n) {
  return get(side.normal_dot_mesh_velocity).size() == 0
             ? Scalar<DataVector>{n, 0.0}
             : side.normal_dot_mesh_velocity;
}

template <bool External>
Output boundary_terms(
    const Correction& correction, const Side& interior, const Side& exterior,
    const dg::Formulation formulation = dg::Formulation::StrongInertial) {
  const size_t n = get<0>(interior.u).size();
  Output result{gp::Tags::VelocityTarget::type{n},
                gp::Tags::GradientTarget::type{n},
                gp::Tags::PotentialRateTarget::type{n}};
  correction.dg_boundary_terms<External>(
      make_not_null(&result.w), make_not_null(&result.q),
      make_not_null(&result.u), interior.w, interior.q, interior.u,
      interior.normal, normal_dot_mesh_velocity_or_zero(interior, n),
      exterior.w, exterior.q, exterior.u, exterior.normal,
      normal_dot_mesh_velocity_or_zero(exterior, n), formulation);
  return result;
}

// Random admissible face states with the given normals (times `sign`), and
// their chart fields.
RawSide random_raw_side(
    const gsl::not_null<std::mt19937*> gen, const size_t n,
    const std::vector<std::array<double, 3>>& normals, const double sign,
    const gsl::not_null<std::vector<gp::PotentialVector>*> chart_potentials,
    const gsl::not_null<std::vector<gp::VelocityVector>*> chart_velocities) {
  RawSide side{helpers::ChartData{n}, gp::Tags::PotentialGradients::type{n},
               tnsr::i<DataVector, 3>{n}};
  chart_potentials->clear();
  chart_velocities->clear();
  for (size_t s = 0; s < n; ++s) {
    const auto state = helpers::random_state(gen, 0.3, 0.25, 0.3);
    side.chart.set(s, state.u, state.w);
    gp::set_gradients_at(make_not_null(&side.q), s, state.q);
    chart_potentials->push_back(state.u);
    chart_velocities->push_back(state.w);
    for (size_t i = 0; i < 3; ++i) {
      side.normal.get(i)[s] = sign * gsl::at(normals[s], i);
    }
  }
  return side;
}

Side random_side(const gsl::not_null<std::mt19937*> gen, const size_t n,
                 const std::vector<std::array<double, 3>>& normals,
                 const double sign) {
  Side side{gp::Tags::PackagedVelocities::type{n},
            gp::Tags::PackagedGradients::type{n},
            gp::Tags::PackagedPotentials::type{n}, tnsr::i<DataVector, 3>{n}};
  for (size_t s = 0; s < n; ++s) {
    const auto state = helpers::random_state(gen, 0.3, 0.25, 0.3);
    gp::set_potentials_at(make_not_null(&side.u), s, state.u);
    gp::set_velocities_at(make_not_null(&side.w), s, state.w);
    gp::set_gradients_at(make_not_null(&side.q), s, state.q);
    for (size_t i = 0; i < 3; ++i) {
      side.normal.get(i)[s] = sign * gsl::at(normals[s], i);
    }
  }
  return side;
}

std::array<double, n43> flatten_target(const gp::VelocityVector& w,
                                       const gp::GradientVector& q) {
  std::array<double, n43> result{};
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    gsl::at(result, a) = gsl::at(w, a);
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(result, 13 + 10 * i + a) = gsl::at(gsl::at(q, i), a);
    }
  }
  return result;
}

template <typename WType, typename QType>
std::array<double, n43> target_at(const WType& w, const QType& q,
                                  const size_t s) {
  std::array<double, n43> result{};
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    gsl::at(result, a) = w.get(a)[s];
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(result, 13 + 10 * i + a) = q.get(i, a)[s];
    }
  }
  return result;
}

// Expected -1/2 (A_n + factor (|A_n| + sigma I)) [Y] from the independently
// assembled normal matrix and its eigenvector absolute value at the coefficient
// state u_average (by default the arithmetic mean u_* = (u^- + u^+)/2), for
// the configured Gamma-driver parameter Ccz4::fd::System::f, with sigma =
// scalar_penalty.
//
// With a nonzero `normal_mesh_velocity` v_n the symbol is that of the
// grid-time rates, A_n + v_n I, with the absolute value |A_n + v_n I| from the
// same certified route.
std::array<double, n43> expected_correction(
    const Side& interior, const Side& exterior, const size_t s,
    const double factor, const double scalar_penalty,
    const std::optional<DataVector>& coefficient_state = std::nullopt,
    const double normal_mesh_velocity = 0.0) {
  DataVector u_average{gp::number_of_potentials};
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    u_average[a] = 0.5 * (interior.u.get(a)[s] + exterior.u.get(a)[s]);
  }
  if (coefficient_state.has_value()) {
    u_average = *coefficient_state;
  }
  const DataVector normal{get<0>(interior.normal)[s],
                          get<1>(interior.normal)[s],
                          get<2>(interior.normal)[s]};
  DataVector a = pypp::call<DataVector>(module, "normal_matrix", u_average,
                                        normal, ::Ccz4::fd::System::f);
  for (size_t row = 0; row < n43; ++row) {
    a[row * n43 + row] += normal_mesh_velocity;
  }
  const DataVector abs_a =
      normal_mesh_velocity == 0.0
          ? pypp::call<DataVector>(module,
                                   "absolute_normal_matrix_schur_certified",
                                   u_average, normal, ::Ccz4::fd::System::f)
          : pypp::call<DataVector>(
                module, "absolute_shifted_normal_matrix_schur_certified",
                u_average, normal, ::Ccz4::fd::System::f, normal_mesh_velocity);
  const auto y_int = target_at(interior.w, interior.q, s);
  const auto y_ext = target_at(exterior.w, exterior.q, s);
  std::array<double, n43> result{};
  for (size_t row = 0; row < n43; ++row) {
    double value = factor * scalar_penalty *
                   (gsl::at(y_ext, row) - gsl::at(y_int, row));
    for (size_t column = 0; column < n43; ++column) {
      const double jump = gsl::at(y_ext, column) - gsl::at(y_int, column);
      value +=
          (a[row * n43 + column] + factor * abs_a[row * n43 + column]) * jump;
    }
    gsl::at(result, row) = -0.5 * value;
  }
  return result;
}

void test_against_reference(const gsl::not_null<std::mt19937*> gen) {
  const size_t n = 5;
  std::vector<std::array<double, 3>> normals{};
  for (size_t s = 0; s < n; ++s) {
    normals.push_back(s == 0 ? std::array<double, 3>{{0.0, 1.0, 0.0}}
                             : helpers::random_unit_vector(gen));
  }
  std::vector<gp::PotentialVector> interior_u{};
  std::vector<gp::VelocityVector> interior_w{};
  std::vector<gp::PotentialVector> exterior_u{};
  std::vector<gp::VelocityVector> exterior_w{};
  const RawSide interior_raw =
      random_raw_side(gen, n, normals, 1.0, make_not_null(&interior_u),
                      make_not_null(&interior_w));
  const RawSide exterior_raw =
      random_raw_side(gen, n, normals, -1.0, make_not_null(&exterior_u),
                      make_not_null(&exterior_w));
  for (const auto external_correction :
       {ExternalCorrection::Central, ExternalCorrection::Upwind,
        ExternalCorrection::DoubledDissipation}) {
    const double factor =
        gp::BoundaryCorrections::external_upwind_factor(external_correction);
    for (const double sigma : {0.0, 1.0, 2.5}) {
      CAPTURE(factor);
      CAPTURE(sigma);
      // Equal penalties on all three characteristic groups reproduce the
      // previous componentwise scalar penalty.
      const Correction correction{external_correction, sigma, sigma, sigma};
      double largest_speed = 0.0;
      const Side interior =
          package(correction, interior_raw, make_not_null(&largest_speed));
      // The packaged chart fields of the physical face values; H and a are
      // recomputed and agree with the chart state to rounding.
      for (size_t s = 0; s < n; ++s) {
        const auto packaged_u = gp::potentials_at(interior.u, s);
        const auto packaged_w = gp::velocities_at(interior.w, s);
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          CHECK(gsl::at(packaged_u, a) ==
                approx(gsl::at(interior_u[s], a)).epsilon(1e-12).scale(1.0));
        }
        for (size_t a = 0; a < gp::number_of_velocities; ++a) {
          CHECK(gsl::at(packaged_w, a) ==
                approx(gsl::at(interior_w[s], a)).epsilon(1e-12).scale(1.0));
        }
        // The conformal factor and the other physical potentials are copied.
        CHECK(packaged_u[gp::PotentialIndex::conformal_factor] ==
              get(interior_raw.chart.conformal_factor)[s]);
        CHECK(packaged_u[gp::PotentialIndex::lapse] ==
              get(interior_raw.chart.lapse)[s]);
      }
      CHECK(interior.q == interior_raw.q);
      CHECK(interior.normal == interior_raw.normal);
      double expected_largest = 0.0;
      for (size_t s = 0; s < n; ++s) {
        const auto u = gp::potentials_at(interior.u, s);
        const gp::LogMetricChart chart{
            gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
        const gp::NormalCharacteristics characteristics{chart, u, normals[s],
                                                        ::Ccz4::fd::System::f};
        for (const double speed : characteristics.speeds()) {
          expected_largest = std::max(expected_largest, std::abs(speed));
        }
      }
      CHECK(largest_speed == approx(expected_largest));
      const Side exterior =
          package(correction, exterior_raw, make_not_null(&largest_speed));

      // Internal faces always use unit dissipation plus the scalar jump
      // penalty sigma, and carry the value jump.
      const Output internal =
          boundary_terms<false>(correction, interior, exterior);
      // External faces scale the dissipative part and carry neither the
      // scalar jump penalty nor the value jump.
      const Output external =
          boundary_terms<true>(correction, interior, exterior);
      for (size_t s = 0; s < n; ++s) {
        const auto internal_expected =
            expected_correction(interior, exterior, s, 1.0, sigma);
        const auto external_expected =
            expected_correction(interior, exterior, s, factor, 0.0);
        const auto internal_actual = target_at(internal.w, internal.q, s);
        const auto external_actual = target_at(external.w, external.q, s);
        double scale = 1.0;
        for (const double x : internal_expected) {
          scale = std::max(scale, std::abs(x));
        }
        // The reference computes |A_n| by the certified ordered-Schur
        // route (self-check |A|^2 = A^2 to 1e-11 inside the Python module),
        // which measured residuals <= 5e-15 on every sampled state --
        // Minkowski, trumpet and random ensembles -- including rare draws
        // where an eigendecomposition reference loses digits or fails
        // outright. Both routes being accurate, the strict flat tolerance
        // applies at every sample.
        const double epsilon = 1.0e-11;
        CAPTURE(epsilon);
        for (size_t row = 0; row < n43; ++row) {
          CHECK(gsl::at(internal_actual, row) ==
                approx(gsl::at(internal_expected, row))
                    .scale(scale)
                    .epsilon(epsilon));
          CHECK(gsl::at(external_actual, row) ==
                approx(gsl::at(external_expected, row))
                    .scale(scale)
                    .epsilon(epsilon));
        }
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          CHECK(internal.u.get(a)[s] ==
                approx(-0.5 * (exterior.u.get(a)[s] - interior.u.get(a)[s])));
          CHECK(external.u.get(a)[s] == 0.0);
        }
      }

      // The neighbor evaluates the same u_* with the reversed normal and
      // jump: the sum of the two sides' corrections is -A_n [Y] and the
      // difference is -(|A_n| + sigma I) [Y]; the value-jump inputs are
      // opposite.
      const Output neighbor =
          boundary_terms<false>(correction, exterior, interior);
      for (size_t s = 0; s < n; ++s) {
        const auto mine = target_at(internal.w, internal.q, s);
        const auto theirs = target_at(neighbor.w, neighbor.q, s);
        const auto central =
            expected_correction(interior, exterior, s, 0.0, 0.0);
        for (size_t row = 0; row < n43; ++row) {
          CHECK(gsl::at(mine, row) + gsl::at(theirs, row) ==
                approx(2.0 * gsl::at(central, row)).scale(10.0));
        }
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          CHECK(internal.u.get(a)[s] == approx(-neighbor.u.get(a)[s]));
        }
      }

      // The neighbor normal is ignored: the correction uses only the interior
      // normal and is unchanged by an arbitrary exterior normal.
      {
        Side other_normal = exterior;
        for (size_t i = 0; i < 3; ++i) {
          other_normal.normal.get(i) =
              2.0 + static_cast<double>(i) - 0.3 * exterior.normal.get(i);
        }
        const Output ignored =
            boundary_terms<false>(correction, interior, other_normal);
        CHECK(ignored.w == internal.w);
        CHECK(ignored.q == internal.q);
        CHECK(ignored.u == internal.u);
      }

      // Equal traces give no correction.
      const Output equal = boundary_terms<false>(correction, interior, [&]() {
        Side same = interior;
        for (auto& component : same.normal) {
          component *= -1.0;
        }
        return same;
      }());
      for (const auto& component : equal.w) {
        CHECK(max(abs(component)) == 0.0);
      }
      for (const auto& component : equal.q) {
        CHECK(max(abs(component)) == 0.0);
      }
      for (const auto& component : equal.u) {
        CHECK(max(abs(component)) == 0.0);
      }
    }
  }
}

// Upwind sign: a jump along a single characteristic mode with speed lambda
// (A_n r = lambda r for Y_t = A^i d_i Y) gets
// -1/2 (lambda + |lambda| + sigma) r, which after the strong-form lift (which
// subtracts L_f times the returned value) adds L_f (lambda + sigma / 2) r for
// an incoming (lambda > 0) mode and only the scalar penalty sigma L_f r / 2
// for an outgoing one (nothing for sigma = 0).
// At external faces the scalar penalty is absent, so outgoing modes receive
// no correction while incoming modes receive the ordinary upwind correction.
void test_upwind_sign(const double sigma) {
  CAPTURE(sigma);
  gp::PotentialVector u{};
  u[gp::PotentialIndex::lapse] = 0.8;
  u[gp::PotentialIndex::conformal_factor] = 0.9;
  u[gp::PotentialIndex::shift] = 0.1;
  const std::array<double, 3> normal{{0.6, 0.0, 0.8}};
  const gp::LogMetricChart chart{gp::Matrix3{}};
  const gp::NormalCharacteristics characteristics{chart, u, normal,
                                                  ::Ccz4::fd::System::f};
  const Correction correction{ExternalCorrection::Upwind, sigma, sigma, sigma};
  for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
    if (gp::NormalCharacteristics::is_kernel_field(k)) {
      continue;
    }
    const double speed = gsl::at(characteristics.speeds(), k);
    gp::NormalSubspaceVector unit{};
    gsl::at(unit, k) = 1.0;
    gp::VelocityVector mode_w{};
    gp::GradientVector mode_q{};
    gp::embed_normal_subspace_vector(
        make_not_null(&mode_w), make_not_null(&mode_q), normal,
        characteristics.normal_fields_from_characteristic_fields(unit));
    Side interior{gp::Tags::PackagedVelocities::type{1_st, 0.0},
                  gp::Tags::PackagedGradients::type{1_st, 0.0},
                  gp::Tags::PackagedPotentials::type{1_st, 0.0},
                  tnsr::i<DataVector, 3>{1_st}};
    gp::set_potentials_at(make_not_null(&interior.u), 0, u);
    for (size_t i = 0; i < 3; ++i) {
      interior.normal.get(i) = gsl::at(normal, i);
    }
    Side exterior = interior;
    gp::set_velocities_at(make_not_null(&exterior.w), 0, mode_w);
    gp::set_gradients_at(make_not_null(&exterior.q), 0, mode_q);
    for (auto& component : exterior.normal) {
      component *= -1.0;
    }
    const Output output = boundary_terms<false>(correction, interior, exterior);
    const Output external =
        boundary_terms<true>(correction, interior, exterior);
    const auto actual = target_at(output.w, output.q, 0);
    const auto external_actual = target_at(external.w, external.q, 0);
    const auto mode = target_at(exterior.w, exterior.q, 0);
    const double expected_factor = -0.5 * (speed + std::abs(speed) + sigma);
    const double external_factor = -0.5 * (speed + std::abs(speed));
    double scale = 1.0;
    for (const double x : mode) {
      scale = std::max(scale, std::abs(x));
    }
    CAPTURE(k);
    CAPTURE(speed);
    for (size_t row = 0; row < n43; ++row) {
      CHECK(gsl::at(actual, row) == approx(expected_factor * gsl::at(mode, row))
                                        .scale(scale)
                                        .epsilon(1e-12));
      CHECK(gsl::at(external_actual, row) ==
            approx(external_factor * gsl::at(mode, row))
                .scale(scale)
                .epsilon(1e-12));
    }
  }
}

// The correction is pointwise in global components: a permutation of the
// face points (as from an orientation map) permutes the result.
void test_permutation(const gsl::not_null<std::mt19937*> gen) {
  const size_t n = 4;
  std::vector<std::array<double, 3>> normals(n, {{0.0, 0.0, 1.0}});
  const Side interior = random_side(gen, n, normals, 1.0);
  const Side exterior = random_side(gen, n, normals, -1.0);
  // The accepted candidate penalties, exercising the grouped-penalty path.
  const Correction correction{ExternalCorrection::Upwind, 1.0, 1.0, 0.0};
  const Output output = boundary_terms<false>(correction, interior, exterior);
  const std::array<size_t, 4> permutation{{2, 0, 3, 1}};
  const auto permute = [&permutation](auto tensor) {
    auto result = tensor;
    for (size_t c = 0; c < tensor.size(); ++c) {
      for (size_t s = 0; s < 4; ++s) {
        result[c][s] = tensor[c][gsl::at(permutation, s)];
      }
    }
    return result;
  };
  const Side permuted_interior{permute(interior.w), permute(interior.q),
                               permute(interior.u), permute(interior.normal)};
  const Side permuted_exterior{permute(exterior.w), permute(exterior.q),
                               permute(exterior.u), permute(exterior.normal)};
  const Output permuted =
      boundary_terms<false>(correction, permuted_interior, permuted_exterior);
  CHECK_ITERABLE_APPROX(permuted.w, permute(output.w));
  CHECK_ITERABLE_APPROX(permuted.q, permute(output.q));
  CHECK_ITERABLE_APPROX(permuted.u, permute(output.u));
}

// The coefficient state of the correction is the arithmetic mean of the
// potentials, so for unequal conformal factors on the two sides it uses the
// arithmetic mean of phi (not the geometric mean of the previous log(phi)
// potential). The geometric-mean control distinguishes the two.
void test_unequal_conformal_factors(const gsl::not_null<std::mt19937*> gen) {
  const std::vector<std::array<double, 3>> normals(
      2, std::array<double, 3>{{0.6, 0.0, 0.8}});
  Side interior = random_side(gen, 2, normals, 1.0);
  Side exterior = random_side(gen, 2, normals, -1.0);
  // Equal potentials apart from phi, chosen away from the characteristic
  // speed collisions (where the eigenvector oracle is unusable).
  const std::array<double, 5> h{{0.1, -0.05, 0.08, 0.0, -0.03}};
  for (size_t a = 0; a < 5; ++a) {
    interior.u.get(gp::PotentialIndex::log_metric + a) = gsl::at(h, a);
  }
  get<gp::PotentialIndex::lapse>(interior.u) = 0.9;
  for (size_t i = 0; i < 3; ++i) {
    interior.u.get(gp::PotentialIndex::shift + i) =
        0.04 * static_cast<double>(i + 1);
  }
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    exterior.u.get(a) = interior.u.get(a);
  }
  get<gp::PotentialIndex::conformal_factor>(interior.u) = DataVector{0.5, 0.3};
  get<gp::PotentialIndex::conformal_factor>(exterior.u) = DataVector{1.5, 1.2};
  const Correction correction{ExternalCorrection::Upwind, 1.0, 1.0, 1.0};
  const Output output = boundary_terms<false>(correction, interior, exterior);
  for (size_t s = 0; s < 2; ++s) {
    const auto expected = expected_correction(interior, exterior, s, 1.0, 1.0);
    DataVector geometric{gp::number_of_potentials};
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      geometric[a] = interior.u.get(a)[s];
    }
    geometric[gp::PotentialIndex::conformal_factor] =
        std::sqrt(get<gp::PotentialIndex::conformal_factor>(interior.u)[s] *
                  get<gp::PotentialIndex::conformal_factor>(exterior.u)[s]);
    const auto control =
        expected_correction(interior, exterior, s, 1.0, 1.0, geometric);
    const auto actual = target_at(output.w, output.q, s);
    double scale = 1.0;
    double control_difference = 0.0;
    for (size_t row = 0; row < n43; ++row) {
      scale = std::max(scale, std::abs(gsl::at(expected, row)));
      control_difference =
          std::max(control_difference,
                   std::abs(gsl::at(control, row) - gsl::at(expected, row)));
    }
    for (size_t row = 0; row < n43; ++row) {
      CHECK(gsl::at(actual, row) ==
            approx(gsl::at(expected, row)).scale(scale).epsilon(1e-11));
    }
    CHECK(control_difference > 1.0e-3 * scale);
    // The value-jump input is the jump of phi itself.
    CHECK(output.u.get(gp::PotentialIndex::conformal_factor)[s] ==
          approx(-0.5 *
                 (exterior.u.get(gp::PotentialIndex::conformal_factor)[s] -
                  interior.u.get(gp::PotentialIndex::conformal_factor)[s])));
  }
}

// Packaging rejects face states off the algebraic-constraint surface and
// non-positive conformal factors instead of silently projecting or clipping.
void test_package_errors(const gsl::not_null<std::mt19937*> gen) {
  const std::vector<std::array<double, 3>> normals(
      3, std::array<double, 3>{{1.0, 0.0, 0.0}});
  std::vector<gp::PotentialVector> u{};
  std::vector<gp::VelocityVector> w{};
  const RawSide raw = random_raw_side(gen, 3, normals, 1.0, make_not_null(&u),
                                      make_not_null(&w));
  const Correction correction{ExternalCorrection::Upwind, 1.0, 1.0, 1.0};
  double largest_speed = 0.0;
  RawSide off_constraint = raw;
  for (auto& component : off_constraint.chart.conformal_metric) {
    component *= 1.0 + 1.0e-6;
  }
  CHECK_THROWS_WITH(
      package(correction, off_constraint, make_not_null(&largest_speed)),
      Catch::Matchers::ContainsSubstring(
          "off the algebraic-constraint surface"));
  RawSide traceful = raw;
  for (size_t i = 0; i < 3; ++i) {
    traceful.chart.a_tilde.get(i, i) +=
        1.0e-6 * raw.chart.conformal_metric.get(i, i);
  }
  CHECK_THROWS_WITH(
      package(correction, traceful, make_not_null(&largest_speed)),
      Catch::Matchers::ContainsSubstring(
          "off the algebraic-constraint surface"));
  RawSide negative = raw;
  get(negative.chart.conformal_factor)[1] = -0.2;
  CHECK_THROWS_WITH(
      package(correction, negative, make_not_null(&largest_speed)),
      Catch::Matchers::ContainsSubstring(
          "The conformal factor must be positive"));
}

// The grouped penalties at the accepted candidate (1,1,0): the correction is
// the uniform-penalty one plus half the GammaHat-b characteristic projection
// of the jump (the dissipation loses that projection and enters with -1/2),
// and jumps with equal GammaHat and b jumps receive the uniform correction.
void test_group_penalties(const gsl::not_null<std::mt19937*> gen) {
  const size_t n = 4;
  std::vector<std::array<double, 3>> normals{};
  for (size_t s = 0; s < n; ++s) {
    normals.push_back(s == 0 ? std::array<double, 3>{{0.0, 0.0, 1.0}}
                             : helpers::random_unit_vector(gen));
  }
  const Side interior = random_side(gen, n, normals, 1.0);
  Side exterior = random_side(gen, n, normals, -1.0);
  const Correction candidate{ExternalCorrection::Upwind, 1.0, 1.0, 0.0};
  const Correction uniform{ExternalCorrection::Upwind, 1.0, 1.0, 1.0};
  CHECK(candidate.propagating_scalar_penalty() == 1.0);
  CHECK(candidate.stationary_gradient_scalar_penalty() == 1.0);
  CHECK(candidate.gamma_hat_minus_b_scalar_penalty() == 0.0);
  const Output candidate_output =
      boundary_terms<false>(candidate, interior, exterior);
  const Output uniform_output =
      boundary_terms<false>(uniform, interior, exterior);
  for (size_t s = 0; s < n; ++s) {
    gp::PotentialVector u_average{};
    gp::VelocityVector jump_w{};
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(u_average, a) =
          0.5 * (interior.u.get(a)[s] + exterior.u.get(a)[s]);
    }
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      gsl::at(jump_w, a) = exterior.w.get(a)[s] - interior.w.get(a)[s];
    }
    const gp::LogMetricChart chart{
        gp::stf_decode(&u_average[gp::PotentialIndex::log_metric])};
    const gp::NormalCharacteristics characteristics{
        chart, u_average, normals[s], ::Ccz4::fd::System::f};
    // P_g [Y] through the unchanged primitives: transform the velocity jump,
    // keep the kernel entries, invert and embed.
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
    gp::VelocityVector projected_w{};
    gp::GradientVector projected_q{};
    gp::embed_normal_subspace_vector(
        make_not_null(&projected_w), make_not_null(&projected_q), normals[s],
        characteristics.normal_fields_from_characteristic_fields(fields));
    const auto projected = flatten_target(projected_w, projected_q);
    const auto candidate_actual =
        target_at(candidate_output.w, candidate_output.q, s);
    const auto uniform_actual =
        target_at(uniform_output.w, uniform_output.q, s);
    double scale = 1.0;
    for (size_t row = 0; row < n43; ++row) {
      scale = std::max(scale, std::abs(gsl::at(uniform_actual, row)));
    }
    for (size_t row = 0; row < n43; ++row) {
      CHECK(gsl::at(candidate_actual, row) ==
            approx(gsl::at(uniform_actual, row) + 0.5 * gsl::at(projected, row))
                .scale(scale)
                .epsilon(1e-11));
    }
    // The value-jump input does not depend on the penalties.
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      CHECK(candidate_output.u.get(a)[s] == uniform_output.u.get(a)[s]);
    }
  }
  // Equal GammaHat and b jumps: the candidate and uniform corrections agree.
  for (size_t s = 0; s < n; ++s) {
    for (size_t i = 0; i < 3; ++i) {
      exterior.w.get(gp::VelocityIndex::b + i)[s] =
          interior.w.get(gp::VelocityIndex::b + i)[s] +
          exterior.w.get(gp::VelocityIndex::gamma_hat + i)[s] -
          interior.w.get(gp::VelocityIndex::gamma_hat + i)[s];
    }
  }
  const Output candidate_equal =
      boundary_terms<false>(candidate, interior, exterior);
  const Output uniform_equal =
      boundary_terms<false>(uniform, interior, exterior);
  for (size_t s = 0; s < n; ++s) {
    const auto candidate_actual =
        target_at(candidate_equal.w, candidate_equal.q, s);
    const auto uniform_actual = target_at(uniform_equal.w, uniform_equal.q, s);
    double scale = 1.0;
    for (size_t row = 0; row < n43; ++row) {
      scale = std::max(scale, std::abs(gsl::at(uniform_actual, row)));
    }
    for (size_t row = 0; row < n43; ++row) {
      CHECK(gsl::at(candidate_actual, row) ==
            approx(gsl::at(uniform_actual, row)).scale(scale).epsilon(1e-11));
    }
  }
}

using Targets = gp::Tags::RhsTargets::type;

// The tensor kinds of the filtered blocks: scalar, vector, symmetric rank two
// in the trace-free coordinates, general rank two and rank three symmetric in
// the last pair in its trace-free coordinates.
enum class Kind : size_t { Scalar, Vector, Symmetric, General, RankThree };

// The filtered blocks of the targets: the kind and the components in the
// packed order of the reference (the chart index fastest).
std::vector<std::pair<Kind, std::vector<DataVector*>>> filtered_blocks(
    const gsl::not_null<Targets*> targets) {
  auto& w = get<gp::Tags::VelocityTarget>(*targets);
  auto& q = get<gp::Tags::GradientTarget>(*targets);
  std::vector<std::pair<Kind, std::vector<DataVector*>>> blocks{};
  const auto velocities = [&w](const size_t first, const size_t size) {
    std::vector<DataVector*> result{};
    for (size_t a = first; a < first + size; ++a) {
      result.push_back(&w.get(a));
    }
    return result;
  };
  const auto gradients = [&q](const size_t first, const size_t size) {
    std::vector<DataVector*> result{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = first; a < first + size; ++a) {
        result.push_back(&q.get(i, a));
      }
    }
    return result;
  };
  blocks.emplace_back(Kind::Symmetric, velocities(gp::VelocityIndex::a, 5));
  blocks.emplace_back(
      Kind::Scalar,
      velocities(gp::VelocityIndex::trace_extrinsic_curvature, 1));
  blocks.emplace_back(Kind::Scalar, velocities(gp::VelocityIndex::theta, 1));
  blocks.emplace_back(Kind::Vector,
                      velocities(gp::VelocityIndex::gamma_hat, 3));
  blocks.emplace_back(Kind::Vector, velocities(gp::VelocityIndex::b, 3));
  blocks.emplace_back(Kind::RankThree,
                      gradients(gp::PotentialIndex::log_metric, 5));
  blocks.emplace_back(Kind::Vector,
                      gradients(gp::PotentialIndex::conformal_factor, 1));
  blocks.emplace_back(Kind::Vector, gradients(gp::PotentialIndex::lapse, 1));
  blocks.emplace_back(Kind::General, gradients(gp::PotentialIndex::shift, 3));
  return blocks;
}

DataVector packed(const std::vector<DataVector*>& components) {
  const size_t n = components.front()->size();
  DataVector result(components.size() * n);
  for (size_t c = 0; c < components.size(); ++c) {
    for (size_t j = 0; j < n; ++j) {
      result[j + n * c] = (*components[c])[j];
    }
  }
  return result;
}

// The dense native nodal filter I + Delta of `Structure` on its storage
// components (row and column j + n_Omega c), built from fill_filter and the
// Spherepack transforms of every unit nodal vector.
template <typename Structure>
Matrix storage_filter(const size_t l_max, const size_t modes_to_kill) {
  const auto& ylm = ylm::get_spherepack_cache(l_max);
  const size_t angular_size = ylm.physical_size();
  const size_t spectral_size = ylm.spectral_size();
  const size_t components = Structure::size();
  SimpleSparseMatrix delta{};
  ylm::TensorYlm::fill_filter<Structure>(
      make_not_null(&delta), l_max, modes_to_kill, std::nullopt,
      ylm::TensorYlm::CoefficientNormalization::Spherepack);
  const size_t size = components * angular_size;
  Matrix result(size, size);
  std::vector<double> spectral(components * spectral_size, 0.0);
  for (size_t column = 0; column < size; ++column) {
    const size_t source = column / angular_size;
    DataVector values{angular_size, 0.0};
    values[column % angular_size] = 1.0;
    const DataVector coefficients = ylm.phys_to_spec(values);
    std::fill(spectral.begin(), spectral.end(), 0.0);
    for (size_t k = 0; k < spectral_size; ++k) {
      spectral[k + spectral_size * source] = coefficients[k];
    }
    std::vector<double> filtered = spectral;
    delta.increment_multiply_on_right(make_not_null(&filtered), 0, 1, spectral,
                                      0, 1);
    for (size_t c = 0; c < components; ++c) {
      DataVector filtered_coefficients{spectral_size};
      for (size_t k = 0; k < spectral_size; ++k) {
        filtered_coefficients[k] = filtered[k + spectral_size * c];
      }
      const DataVector filtered_values =
          ylm.spec_to_phys(filtered_coefficients);
      for (size_t j = 0; j < angular_size; ++j) {
        result(j + angular_size * c, column) = filtered_values[j];
      }
    }
  }
  return result;
}

// The decoding from the packed components to the tensor storage and the
// encoding back, from stf_decode and stf_encode on unit tensors.
template <typename Structure>
std::pair<Matrix, Matrix> packing(const Kind kind) {
  constexpr auto indices = Structure::storage_to_tensor_index();
  const size_t storage = Structure::size();
  const size_t packed_size =
      kind == Kind::Symmetric ? 5 : (kind == Kind::RankThree ? 15 : storage);
  Matrix decode(storage, packed_size, 0.0);
  Matrix encode(packed_size, storage, 0.0);
  for (size_t c = 0; c < storage; ++c) {
    if (kind == Kind::Scalar or kind == Kind::Vector) {
      decode(c, c) = 1.0;
      encode(c, c) = 1.0;
    } else if (kind == Kind::General) {
      decode(c, 3 * indices[c][0] + indices[c][1]) = 1.0;
      encode(3 * indices[c][0] + indices[c][1], c) = 1.0;
    } else {
      // The symmetric pair is the last two indices.
      const size_t first = kind == Kind::RankThree ? indices[c][0] : 0;
      const size_t j = indices[c][kind == Kind::RankThree ? 1 : 0];
      const size_t k = indices[c][kind == Kind::RankThree ? 2 : 1];
      gp::Matrix3 unit_tensor(0.0);
      unit_tensor(j, k) = 1.0;
      unit_tensor(k, j) = 1.0;
      const auto encoded = gp::stf_encode(unit_tensor);
      for (size_t a = 0; a < 5; ++a) {
        std::array<double, 5> unit{};
        gsl::at(unit, a) = 1.0;
        decode(c, 5 * first + a) = gp::stf_decode(unit.data())(j, k);
        encode(5 * first + a, c) = gsl::at(encoded, a);
      }
    }
  }
  return {decode, encode};
}

// E S D in the nodal components, (E S D)_{j + n a, j' + n b}.
Matrix packed_filter(const Matrix& storage, const Matrix& decode,
                     const Matrix& encode, const size_t angular_size) {
  const size_t size = decode.columns() * angular_size;
  Matrix decoded(storage.rows(), size, 0.0);
  for (size_t b = 0; b < decode.columns(); ++b) {
    for (size_t s = 0; s < decode.rows(); ++s) {
      if (decode(s, b) != 0.0) {
        blaze::submatrix(decoded, 0, b * angular_size, storage.rows(),
                         angular_size) +=
            decode(s, b) * blaze::submatrix(storage, 0, s * angular_size,
                                            storage.rows(), angular_size);
      }
    }
  }
  Matrix result(size, size, 0.0);
  for (size_t a = 0; a < encode.rows(); ++a) {
    for (size_t s = 0; s < encode.columns(); ++s) {
      if (encode(a, s) != 0.0) {
        blaze::submatrix(result, a * angular_size, 0, angular_size, size) +=
            encode(a, s) *
            blaze::submatrix(decoded, s * angular_size, 0, angular_size, size);
      }
    }
  }
  return result;
}

// The reference operators of the five kinds: the packed nodal filter, and the
// storage filter with its packing for the trace-free checks.
struct ReferenceFilters {
  std::array<Matrix, 5> packed{};
  std::array<Matrix, 5> storage{};
  std::array<std::pair<Matrix, Matrix>, 5> packings{};
};

ReferenceFilters reference_filters(const size_t l_max,
                                   const size_t modes_to_kill) {
  const size_t n = ylm::get_spherepack_cache(l_max).physical_size();
  ReferenceFilters result{};
  const auto set = [&]<typename Structure>(const Kind kind) {
    const auto k = static_cast<size_t>(kind);
    gsl::at(result.storage, k) =
        storage_filter<Structure>(l_max, modes_to_kill);
    gsl::at(result.packings, k) = packing<Structure>(kind);
    gsl::at(result.packed, k) = packed_filter(
        gsl::at(result.storage, k), gsl::at(result.packings, k).first,
        gsl::at(result.packings, k).second, n);
  };
  set.operator()<Scalar<DataVector>::structure>(Kind::Scalar);
  set.operator()<tnsr::i<DataVector, 3>::structure>(Kind::Vector);
  set.operator()<tnsr::ii<DataVector, 3>::structure>(Kind::Symmetric);
  set.operator()<tnsr::ij<DataVector, 3>::structure>(Kind::General);
  set.operator()<tnsr::ijj<DataVector, 3>::structure>(Kind::RankThree);
  return result;
}

// Targets whose components are all band limited (degree at most L).
Targets band_limited_targets(const gsl::not_null<std::mt19937*> gen,
                             const size_t l_max) {
  const auto& ylm = ylm::get_spherepack_cache(l_max);
  std::normal_distribution<double> normal(0.0, 1.0);
  Targets result{ylm.physical_size()};
  for (size_t c = 0; c < Targets::number_of_independent_components; ++c) {
    DataVector coefficients{ylm.spectral_size(), 0.0};
    for (ylm::SpherepackIterator iterator(l_max, l_max); iterator; ++iterator) {
      coefficients[iterator()] = normal(*gen);
    }
    const DataVector values = ylm.spec_to_phys(coefficients);
    std::copy(values.begin(), values.end(),
              std::next(result.data(),
                        static_cast<std::ptrdiff_t>(c * values.size())));
  }
  return result;
}

DataVector matrix_times(const Matrix& matrix, const DataVector& vector) {
  DataVector result{matrix.rows(), 0.0};
  for (size_t column = 0; column < matrix.columns(); ++column) {
    for (size_t row = 0; row < matrix.rows(); ++row) {
      result[row] += matrix(row, column) * vector[column];
    }
  }
  return result;
}

// Moving faces: the correction of the grid-time symbol A_n + v_n I with the
// signed local normal mesh velocity v_n (both signs, zero, and speeds that
// move characteristic speeds across zero), on internal and external faces,
// against the independently assembled matrix and its certified absolute
// value. With grouped penalties the penalty part is that of a static face, so
// the difference to the static correction is -1/2 (v_n + D (|A_n + v_n I| -
// |A_n|)) [Y]. The potential receives -(max(v_n, 0) + 1/2) [u] on internal
// and -(v_n + c |v_n|) [u] / 2 on external faces. Equal states give no
// correction.
void test_relative_upwinding(const gsl::not_null<std::mt19937*> gen) {
  const size_t n = 6;
  std::vector<std::array<double, 3>> normals{};
  for (size_t s = 0; s < n; ++s) {
    normals.push_back(s == 0 ? std::array<double, 3>{{0.0, 1.0, 0.0}}
                             : helpers::random_unit_vector(gen));
  }
  std::vector<gp::PotentialVector> unused_u{};
  std::vector<gp::VelocityVector> unused_w{};
  RawSide interior_raw = random_raw_side(
      gen, n, normals, 1.0, make_not_null(&unused_u), make_not_null(&unused_w));
  RawSide exterior_raw =
      random_raw_side(gen, n, normals, -1.0, make_not_null(&unused_u),
                      make_not_null(&unused_w));
  const RawSide static_interior_raw = interior_raw;
  const RawSide static_exterior_raw = exterior_raw;
  // The neighbor packages the same velocity with its reversed normal.
  const DataVector v_n{{0.0, 0.35, -0.6, 1.9, -2.3, 0.05}};
  interior_raw.normal_dot_mesh_velocity = Scalar<DataVector>{v_n};
  exterior_raw.normal_dot_mesh_velocity = Scalar<DataVector>{-v_n};
  const auto check_rows = [](const std::array<double, n43>& actual,
                             const std::array<double, n43>& expected) {
    double scale = 1.0;
    for (const double x : expected) {
      scale = std::max(scale, std::abs(x));
    }
    for (size_t row = 0; row < n43; ++row) {
      CHECK(gsl::at(actual, row) ==
            approx(gsl::at(expected, row)).scale(scale).epsilon(1.0e-11));
    }
  };
  for (const auto external_correction :
       {ExternalCorrection::Central, ExternalCorrection::Upwind,
        ExternalCorrection::DoubledDissipation}) {
    const double factor =
        gp::BoundaryCorrections::external_upwind_factor(external_correction);
    CAPTURE(factor);
    // Uniform penalties against the full reference.
    for (const double sigma : {0.0, 1.0, 2.5}) {
      CAPTURE(sigma);
      const Correction correction{external_correction, sigma, sigma, sigma};
      double largest_speed = 0.0;
      const Side interior =
          package(correction, interior_raw, make_not_null(&largest_speed));
      const Side exterior =
          package(correction, exterior_raw, make_not_null(&largest_speed));
      CHECK(get(interior.normal_dot_mesh_velocity) == v_n);
      CHECK(get(exterior.normal_dot_mesh_velocity) == -v_n);
      const Output internal =
          boundary_terms<false>(correction, interior, exterior);
      const Output external =
          boundary_terms<true>(correction, interior, exterior);
      for (size_t s = 0; s < n; ++s) {
        CAPTURE(v_n[s]);
        check_rows(target_at(internal.w, internal.q, s),
                   expected_correction(interior, exterior, s, 1.0, sigma,
                                       std::nullopt, v_n[s]));
        check_rows(target_at(external.w, external.q, s),
                   expected_correction(interior, exterior, s, factor, 0.0,
                                       std::nullopt, v_n[s]));
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          const double jump = exterior.u.get(a)[s] - interior.u.get(a)[s];
          CHECK(internal.u.get(a)[s] ==
                approx(-(std::max(v_n[s], 0.0) + 0.5) * jump));
          CHECK(external.u.get(a)[s] ==
                approx(-0.5 * (v_n[s] + factor * std::abs(v_n[s])) * jump));
        }
      }
      // Only the local velocity is used.
      Side other_velocity = exterior;
      get(other_velocity.normal_dot_mesh_velocity) = 3.0;
      const Output ignored =
          boundary_terms<false>(correction, interior, other_velocity);
      CHECK(ignored.w == internal.w);
      CHECK(ignored.q == internal.q);
      CHECK(ignored.u == internal.u);
      // Equal traces give no correction for any velocity.
      Side same = interior;
      for (auto& component : same.normal) {
        component *= -1.0;
      }
      const Output equal = boundary_terms<false>(correction, interior, same);
      for (const auto& component : equal.w) {
        CHECK(max(abs(component)) == 0.0);
      }
      for (const auto& component : equal.q) {
        CHECK(max(abs(component)) == 0.0);
      }
      for (const auto& component : equal.u) {
        CHECK(max(abs(component)) == 0.0);
      }
    }
    // Grouped penalties, including the production (0, 1, 0).
    for (const auto& [sigma_p, sigma_t, sigma_g] :
         std::array<std::array<double, 3>, 2>{
             {{{0.0, 1.0, 0.0}}, {{1.5, 0.3, 2.0}}}}) {
      CAPTURE(sigma_p);
      CAPTURE(sigma_t);
      CAPTURE(sigma_g);
      const Correction correction{external_correction, sigma_p, sigma_t,
                                  sigma_g};
      double largest_speed = 0.0;
      const Side interior =
          package(correction, interior_raw, make_not_null(&largest_speed));
      const Side exterior =
          package(correction, exterior_raw, make_not_null(&largest_speed));
      const Side static_interior = package(correction, static_interior_raw,
                                           make_not_null(&largest_speed));
      const Side static_exterior = package(correction, static_exterior_raw,
                                           make_not_null(&largest_speed));
      for (const bool external : {false, true}) {
        CAPTURE(external);
        const Output moving =
            external ? boundary_terms<true>(correction, interior, exterior)
                     : boundary_terms<false>(correction, interior, exterior);
        const Output fixed =
            external ? boundary_terms<true>(correction, static_interior,
                                            static_exterior)
                     : boundary_terms<false>(correction, static_interior,
                                             static_exterior);
        const double upwind = external ? factor : 1.0;
        for (size_t s = 0; s < n; ++s) {
          CAPTURE(v_n[s]);
          const auto moving_actual = target_at(moving.w, moving.q, s);
          const auto fixed_actual = target_at(fixed.w, fixed.q, s);
          // -1/2 (A + v + D |A + v|) - (-1/2 (A + D |A|)) from the reference
          // with zero penalty.
          const auto moving_reference = expected_correction(
              interior, exterior, s, upwind, 0.0, std::nullopt, v_n[s]);
          const auto fixed_reference =
              expected_correction(interior, exterior, s, upwind, 0.0);
          std::array<double, n43> difference{};
          std::array<double, n43> expected_difference{};
          for (size_t row = 0; row < n43; ++row) {
            gsl::at(difference, row) =
                gsl::at(moving_actual, row) - gsl::at(fixed_actual, row);
            gsl::at(expected_difference, row) =
                gsl::at(moving_reference, row) - gsl::at(fixed_reference, row);
          }
          check_rows(difference, expected_difference);
        }
      }
    }
  }
  // A zero velocity reproduces the static correction bitwise.
  {
    RawSide zero_interior_raw = static_interior_raw;
    RawSide zero_exterior_raw = static_exterior_raw;
    zero_interior_raw.normal_dot_mesh_velocity = Scalar<DataVector>{n, 0.0};
    zero_exterior_raw.normal_dot_mesh_velocity = Scalar<DataVector>{n, 0.0};
    const Correction correction{ExternalCorrection::Upwind, 0.0, 1.0, 0.0};
    double largest_speed = 0.0;
    const Output zero = boundary_terms<false>(
        correction,
        package(correction, zero_interior_raw, make_not_null(&largest_speed)),
        package(correction, zero_exterior_raw, make_not_null(&largest_speed)));
    const Output fixed = boundary_terms<false>(
        correction,
        package(correction, static_interior_raw, make_not_null(&largest_speed)),
        package(correction, static_exterior_raw,
                make_not_null(&largest_speed)));
    CHECK(zero.w == fixed.w);
    CHECK(zero.q == fixed.q);
    CHECK(zero.u == fixed.u);
  }
}

// External and internal faces with nonzero mesh speed at states where a
// Theta (light) or 1+log speed coincides with a longitudinal shift speed at
// the configured Gamma-driver parameter f = Ccz4::fd::System::f, with zero
// physical shift and a non-unit conformal factor, exactly and nearby, both
// sides at the same potentials (so the coefficient state is the collision
// state). The external Central, Upwind and DoubledDissipation corrections
// and the uniform-penalty internal correction equal the reference built
// from the ordered Schur |A_n + v_n I| (collision-safe within each relative
// sign), also at v_n = 0. The production internal penalties are finite at
// the exact collision and continuous into the nearby state.
void test_moving_collisions(const gsl::not_null<std::mt19937*> gen) {
  const double f = ::Ccz4::fd::System::f;
  const double phi = 0.8;
  const double collision_speed = std::sqrt(4.0 * f / 3.0);
  const std::array<double, 2> collision_lapses{
      {collision_speed / phi, 0.5 * square(collision_speed / phi)}};
  struct Point {
    double lapse;
    double v_n;
  };
  std::vector<Point> points{};
  for (const double lapse : collision_lapses) {
    for (const double relative_offset : {0.0, 1.0e-8, -1.0e-6}) {
      for (const double v_n : {0.3, -0.25, 0.0}) {
        points.push_back({lapse * (1.0 + relative_offset), v_n});
      }
    }
  }
  const size_t n = points.size();
  std::vector<std::array<double, 3>> normals{};
  for (size_t s = 0; s < n; ++s) {
    normals.push_back(s % 2 == 0 ? std::array<double, 3>{{1.0, 0.0, 0.0}}
                                 : helpers::random_unit_vector(gen));
  }
  const auto make_raw_side = [&](const double sign) {
    RawSide side{helpers::ChartData{n}, gp::Tags::PotentialGradients::type{n},
                 tnsr::i<DataVector, 3>{n}};
    DataVector v_n{n};
    for (size_t s = 0; s < n; ++s) {
      auto state = helpers::random_state(gen, 0.0, 0.0, 0.3);
      state.u = gp::PotentialVector{};
      state.u[gp::PotentialIndex::conformal_factor] = phi;
      state.u[gp::PotentialIndex::lapse] = points[s].lapse;
      side.chart.set(s, state.u, state.w);
      gp::set_gradients_at(make_not_null(&side.q), s, state.q);
      for (size_t i = 0; i < 3; ++i) {
        side.normal.get(i)[s] = sign * gsl::at(normals[s], i);
      }
      v_n[s] = sign * points[s].v_n;
    }
    side.normal_dot_mesh_velocity = Scalar<DataVector>{v_n};
    return side;
  };
  const RawSide interior_raw = make_raw_side(1.0);
  const RawSide exterior_raw = make_raw_side(-1.0);
  const auto check_rows = [](const std::array<double, n43>& actual,
                             const std::array<double, n43>& expected) {
    double scale = 1.0;
    for (const double x : expected) {
      scale = std::max(scale, std::abs(x));
    }
    for (size_t row = 0; row < n43; ++row) {
      CHECK(std::isfinite(gsl::at(actual, row)));
      CHECK(gsl::at(actual, row) ==
            approx(gsl::at(expected, row)).scale(scale).epsilon(1.0e-11));
    }
  };
  for (const auto external_correction :
       {ExternalCorrection::Central, ExternalCorrection::Upwind,
        ExternalCorrection::DoubledDissipation}) {
    const double factor =
        gp::BoundaryCorrections::external_upwind_factor(external_correction);
    CAPTURE(factor);
    const Correction correction{external_correction, 0.7, 0.7, 0.7};
    double largest_speed = 0.0;
    const Side interior =
        package(correction, interior_raw, make_not_null(&largest_speed));
    const Side exterior =
        package(correction, exterior_raw, make_not_null(&largest_speed));
    const Output external =
        boundary_terms<true>(correction, interior, exterior);
    const Output internal =
        boundary_terms<false>(correction, interior, exterior);
    for (size_t s = 0; s < n; ++s) {
      CAPTURE(points[s].lapse);
      CAPTURE(points[s].v_n);
      check_rows(target_at(external.w, external.q, s),
                 expected_correction(interior, exterior, s, factor, 0.0,
                                     std::nullopt, points[s].v_n));
      check_rows(target_at(internal.w, internal.q, s),
                 expected_correction(interior, exterior, s, 1.0, 0.7,
                                     std::nullopt, points[s].v_n));
    }
  }
  // The production internal penalties at the exact collisions and nearby.
  {
    const Correction correction{ExternalCorrection::Upwind, 0.0, 1.0, 0.0};
    double largest_speed = 0.0;
    const Output exact = boundary_terms<false>(
        correction,
        package(correction, interior_raw, make_not_null(&largest_speed)),
        package(correction, exterior_raw, make_not_null(&largest_speed)));
    RawSide nearby_interior_raw = interior_raw;
    RawSide nearby_exterior_raw = exterior_raw;
    for (auto* raw : {&nearby_interior_raw, &nearby_exterior_raw}) {
      get(raw->chart.lapse) *= 1.0 + 1.0e-9;
    }
    const Output nearby = boundary_terms<false>(
        correction,
        package(correction, nearby_interior_raw, make_not_null(&largest_speed)),
        package(correction, nearby_exterior_raw,
                make_not_null(&largest_speed)));
    for (size_t s = 0; s < n; ++s) {
      CAPTURE(points[s].lapse);
      CAPTURE(points[s].v_n);
      const auto exact_row = target_at(exact.w, exact.q, s);
      const auto nearby_row = target_at(nearby.w, nearby.q, s);
      double scale = 1.0;
      for (const double x : exact_row) {
        CHECK(std::isfinite(x));
        scale = std::max(scale, std::abs(x));
      }
      for (size_t row = 0; row < n43; ++row) {
        CHECK(std::abs(gsl::at(exact_row, row) - gsl::at(nearby_row, row)) <
              1.0e-6 * scale);
      }
    }
  }
}

// Repeated and zero speeds through dg_boundary_terms, at f =
// Ccz4::fd::System::f = 1 with a flat conformal metric and the normal x:
// Minkowski (light, Theta and transverse shift speeds +-1, eight each),
// lapse 1/2 with shift (1, 0, 0) (a zero 1+log speed coinciding with the
// stationary modes, all eigenspaces complete) and lapse 2 (light, Theta and
// 1+log speeds +-2, seven each), with normal mesh velocities of both signs,
// zero and at relative-speed crossings. Both sides have the same potentials
// and random velocity and gradient jumps. The external Central, Upwind and
// DoubledDissipation corrections, the production internal penalties
// (0, 1, 0) and uniform internal penalties are all finite and equal
// -1/2 ((A_n + v_n I) [Y] + R [Y]) with R the family dissipation of the
// Lagrange projectors of the independently assembled normal matrix on the
// analytic distinct speeds; the potentials receive no correction.
void test_complete_repeated_eigenspaces(
    const gsl::not_null<std::mt19937*> gen) {
  namespace dense = helpers::dense;
  const double f = ::Ccz4::fd::System::f;
  REQUIRE(f == 1.0);
  struct State {
    gp::PotentialVector u;
    std::vector<double> speeds;
    std::vector<double> mesh_velocities;
  };
  const auto potentials = [](const double lapse, const double shift_x) {
    gp::PotentialVector u{};
    u[gp::PotentialIndex::conformal_factor] = 1.0;
    u[gp::PotentialIndex::lapse] = lapse;
    u[gp::PotentialIndex::shift] = shift_x;
    return u;
  };
  const double r43 = std::sqrt(4.0 / 3.0);
  const std::vector<State> states{
      {potentials(1.0, 0.0),
       {0.0, 1.0, -1.0, std::sqrt(2.0), -std::sqrt(2.0), r43, -r43},
       {0.3, -0.3, 0.0, -1.0, 1.0}},
      {potentials(0.5, 1.0),
       {0.0, 0.5, 1.5, 2.0, 0.5 + std::sqrt(1.25), 0.5 - std::sqrt(1.25),
        0.5 + std::sqrt(19.0 / 12.0), 0.5 - std::sqrt(19.0 / 12.0)},
       {0.3, -0.3, 0.0, -0.5, -1.5}},
      {potentials(2.0, 0.0),
       {0.0, 2.0, -2.0, 1.0, -1.0, r43, -r43},
       {0.3, -0.3, 0.0, -2.0, 2.0}}};
  const std::array<double, 3> normal{{1.0, 0.0, 0.0}};
  struct Point {
    size_t state;
    double v_n;
  };
  std::vector<Point> points{};
  for (size_t state = 0; state < states.size(); ++state) {
    for (const double v_n : states[state].mesh_velocities) {
      points.push_back({state, v_n});
    }
  }
  const size_t n = points.size();
  const auto make_raw_side = [&](const double sign) {
    RawSide side{helpers::ChartData{n}, gp::Tags::PotentialGradients::type{n},
                 tnsr::i<DataVector, 3>{n}};
    DataVector v_n{n};
    for (size_t s = 0; s < n; ++s) {
      const auto random_fields = helpers::random_state(gen, 0.0, 0.0, 0.3);
      side.chart.set(s, states[points[s].state].u, random_fields.w);
      gp::set_gradients_at(make_not_null(&side.q), s, random_fields.q);
      for (size_t i = 0; i < 3; ++i) {
        side.normal.get(i)[s] = sign * gsl::at(normal, i);
      }
      v_n[s] = sign * points[s].v_n;
    }
    side.normal_dot_mesh_velocity = Scalar<DataVector>{v_n};
    return side;
  };
  const RawSide interior_raw = make_raw_side(1.0);
  const RawSide exterior_raw = make_raw_side(-1.0);
  std::vector<dense::Matrix> normal_matrices{};
  std::vector<dense::FamilyReference> references{};
  for (const auto& state : states) {
    normal_matrices.push_back(dense::normal_matrix(state.u, normal, f));
    references.emplace_back(normal_matrices.back(), normal, state.speeds);
    CHECK(references.back().family().annihilation_residual < 1.0e-13);
  }
  const auto expected = [&](const Side& interior, const Side& exterior,
                            const size_t s, const double upwind,
                            const double sigma_p, const double sigma_t,
                            const double sigma_g) {
    const auto y_int = target_at(interior.w, interior.q, s);
    const auto y_ext = target_at(exterior.w, exterior.q, s);
    const double v_n = points[s].v_n;
    const dense::Matrix& a = normal_matrices[points[s].state];
    const dense::Matrix dissipation = references[points[s].state].dissipation(
        upwind, sigma_p, sigma_t, sigma_g, v_n);
    std::array<double, n43> result{};
    for (size_t row = 0; row < n43; ++row) {
      double value = 0.0;
      for (size_t column = 0; column < n43; ++column) {
        const double jump = gsl::at(y_ext, column) - gsl::at(y_int, column);
        value += (a(row, column) + (row == column ? v_n : 0.0) +
                  dissipation(row, column)) *
                 jump;
      }
      gsl::at(result, row) = -0.5 * value;
    }
    return result;
  };
  const auto check_rows = [](const std::array<double, n43>& actual,
                             const std::array<double, n43>& expected_row) {
    double scale = 1.0;
    for (const double x : expected_row) {
      scale = std::max(scale, std::abs(x));
    }
    for (size_t row = 0; row < n43; ++row) {
      CHECK(std::isfinite(gsl::at(actual, row)));
      CHECK(gsl::at(actual, row) ==
            approx(gsl::at(expected_row, row)).scale(scale).epsilon(1.0e-10));
    }
  };
  const auto check_no_potential_correction = [n](const Output& output) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      CHECK(output.u.get(a) == DataVector(n, 0.0));
    }
  };
  for (const auto external_correction :
       {ExternalCorrection::Central, ExternalCorrection::Upwind,
        ExternalCorrection::DoubledDissipation}) {
    const double factor =
        gp::BoundaryCorrections::external_upwind_factor(external_correction);
    CAPTURE(factor);
    const Correction correction{external_correction, 0.0, 1.0, 0.0};
    double largest_speed = 0.0;
    const Side interior =
        package(correction, interior_raw, make_not_null(&largest_speed));
    const Side exterior =
        package(correction, exterior_raw, make_not_null(&largest_speed));
    const Output external =
        boundary_terms<true>(correction, interior, exterior);
    const Output internal =
        boundary_terms<false>(correction, interior, exterior);
    check_no_potential_correction(external);
    check_no_potential_correction(internal);
    for (size_t s = 0; s < n; ++s) {
      CAPTURE(points[s].state);
      CAPTURE(points[s].v_n);
      check_rows(target_at(external.w, external.q, s),
                 expected(interior, exterior, s, factor, 0.0, 0.0, 0.0));
      check_rows(target_at(internal.w, internal.q, s),
                 expected(interior, exterior, s, 1.0, 0.0, 1.0, 0.0));
    }
  }
  {
    const Correction correction{ExternalCorrection::Upwind, 0.7, 0.7, 0.7};
    double largest_speed = 0.0;
    const Side interior =
        package(correction, interior_raw, make_not_null(&largest_speed));
    const Side exterior =
        package(correction, exterior_raw, make_not_null(&largest_speed));
    const Output internal =
        boundary_terms<false>(correction, interior, exterior);
    for (size_t s = 0; s < n; ++s) {
      CAPTURE(points[s].state);
      CAPTURE(points[s].v_n);
      check_rows(target_at(internal.w, internal.q, s),
                 expected(interior, exterior, s, 1.0, 0.7, 0.7, 0.7));
    }
  }
}

// The sign of the moving correction on single characteristic modes: a jump
// along a mode of inertial RHS speed mu (A_n r = mu r) is weighted by
// -1/2 (mu + v_n + |mu + v_n| + sigma), so after the lift it receives
// max(mu + v_n, 0) + sigma / 2, the stationary (tangential and GammaHat-b)
// modes max(v_n, 0) + sigma / 2, for velocities on both sides of every speed
// (crossings). External faces omit sigma.
void test_moving_upwind_sign(const double sigma) {
  CAPTURE(sigma);
  gp::PotentialVector u{};
  u[gp::PotentialIndex::lapse] = 0.8;
  u[gp::PotentialIndex::conformal_factor] = 0.9;
  u[gp::PotentialIndex::shift] = 0.1;
  const std::array<double, 3> normal{{0.6, 0.0, 0.8}};
  const gp::LogMetricChart chart{gp::Matrix3{}};
  const gp::NormalCharacteristics characteristics{chart, u, normal,
                                                  ::Ccz4::fd::System::f};
  const Correction correction{ExternalCorrection::Upwind, sigma, sigma, sigma};
  const auto check_mode = [&](const gp::VelocityVector& mode_w,
                              const gp::GradientVector& mode_q,
                              const double speed, const double v) {
    Side interior{gp::Tags::PackagedVelocities::type{1_st, 0.0},
                  gp::Tags::PackagedGradients::type{1_st, 0.0},
                  gp::Tags::PackagedPotentials::type{1_st, 0.0},
                  tnsr::i<DataVector, 3>{1_st}, Scalar<DataVector>{1_st, v}};
    gp::set_potentials_at(make_not_null(&interior.u), 0, u);
    for (size_t i = 0; i < 3; ++i) {
      interior.normal.get(i) = gsl::at(normal, i);
    }
    Side exterior = interior;
    gp::set_velocities_at(make_not_null(&exterior.w), 0, mode_w);
    gp::set_gradients_at(make_not_null(&exterior.q), 0, mode_q);
    for (auto& component : exterior.normal) {
      component *= -1.0;
    }
    get(exterior.normal_dot_mesh_velocity) = -v;
    const Output internal =
        boundary_terms<false>(correction, interior, exterior);
    const auto actual = target_at(internal.w, internal.q, 0);
    const Output external =
        boundary_terms<true>(correction, interior, exterior);
    const auto external_actual = target_at(external.w, external.q, 0);
    const auto mode = target_at(exterior.w, exterior.q, 0);
    const double shifted = speed + v;
    const double internal_factor = -0.5 * (shifted + std::abs(shifted) + sigma);
    const double external_factor = -0.5 * (shifted + std::abs(shifted));
    double scale = 1.0;
    for (const double x : mode) {
      scale = std::max(scale, std::abs(x));
    }
    CAPTURE(speed);
    CAPTURE(v);
    for (size_t row = 0; row < n43; ++row) {
      CHECK(gsl::at(actual, row) == approx(internal_factor * gsl::at(mode, row))
                                        .scale(scale)
                                        .epsilon(1e-12));
      CHECK(gsl::at(external_actual, row) ==
            approx(external_factor * gsl::at(mode, row))
                .scale(scale)
                .epsilon(1e-12));
    }
  };
  for (size_t k = 0; k < gp::number_of_normal_components; ++k) {
    CAPTURE(k);
    const double speed = gp::NormalCharacteristics::is_kernel_field(k)
                             ? 0.0
                             : gsl::at(characteristics.speeds(), k);
    gp::NormalSubspaceVector unit{};
    gsl::at(unit, k) = 1.0;
    gp::VelocityVector mode_w{};
    gp::GradientVector mode_q{};
    gp::embed_normal_subspace_vector(
        make_not_null(&mode_w), make_not_null(&mode_q), normal,
        characteristics.normal_fields_from_characteristic_fields(unit));
    for (const double v :
         {-std::abs(speed) - 0.3, -0.2, 0.0, 0.2, std::abs(speed) + 0.3}) {
      check_mode(mode_w, mode_q, speed, v);
    }
  }
  // A stationary tangential-gradient mode J(-Kt) + (0, t).
  {
    gp::GradientVector tangential{};
    const std::array<double, 3> tangent{{0.8, 0.0, -0.6}};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(gsl::at(tangential, i), gp::PotentialIndex::lapse) =
          gsl::at(tangent, i);
      gsl::at(gsl::at(tangential, i), gp::PotentialIndex::shift + 1) =
          -0.5 * gsl::at(tangent, i);
    }
    gp::VelocityVector mode_w{};
    gp::GradientVector mode_q{};
    characteristics.full_fields_from_characteristic_fields(
        make_not_null(&mode_w), make_not_null(&mode_q), normal,
        gp::NormalSubspaceVector{}, tangential);
    for (const double v : {-0.7, 0.0, 0.4}) {
      check_mode(mode_w, mode_q, 0.0, v);
    }
  }
  // The potential: incoming for v_n > 0 (the face moves outward).
  for (const double v : {-0.6, 0.0, 0.45}) {
    Side interior{gp::Tags::PackagedVelocities::type{1_st, 0.0},
                  gp::Tags::PackagedGradients::type{1_st, 0.0},
                  gp::Tags::PackagedPotentials::type{1_st, 0.0},
                  tnsr::i<DataVector, 3>{1_st}, Scalar<DataVector>{1_st, v}};
    gp::set_potentials_at(make_not_null(&interior.u), 0, u);
    for (size_t i = 0; i < 3; ++i) {
      interior.normal.get(i) = gsl::at(normal, i);
    }
    Side exterior = interior;
    exterior.u.get(gp::PotentialIndex::lapse) += 0.25;
    const Output internal =
        boundary_terms<false>(correction, interior, exterior);
    const Output external =
        boundary_terms<true>(correction, interior, exterior);
    CHECK(internal.u.get(gp::PotentialIndex::lapse)[0] ==
          approx(-(std::max(v, 0.0) + 0.5) * 0.25));
    CHECK(external.u.get(gp::PotentialIndex::lapse)[0] ==
          approx(-std::max(v, 0.0) * 0.25));
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      if (a != gp::PotentialIndex::lapse) {
        CHECK(internal.u.get(a)[0] == 0.0);
      }
    }
  }
}

// The old shell-side filter of the assembled face correction, independently
// applied with the reference native filters to the gradient corrections.
void apply_reference_face_filter(const gsl::not_null<Targets*> targets,
                                 const ReferenceFilters& reference) {
  for (auto& [kind, components] : filtered_blocks(targets)) {
    const size_t k = static_cast<size_t>(kind);
    const Matrix& filter = gsl::at(reference.packed, k);
    const size_t n = components.front()->size();
    const size_t block_size = filter.columns() / n;
    const size_t groups = components.size() / block_size;
    for (size_t g = 0; g < groups; ++g) {
      std::vector<DataVector*> group(
          components.begin() + static_cast<std::ptrdiff_t>(g * block_size),
          components.begin() +
              static_cast<std::ptrdiff_t>((g + 1) * block_size));
      const DataVector result = matrix_times(filter, packed(group));
      for (size_t c = 0; c < block_size; ++c) {
        for (size_t j = 0; j < n; ++j) {
          (*group[c])[j] = result[j + n * c];
        }
      }
    }
  }
}

// The shell-side filter of the face correction is superseded: the correction
// no longer has the hook (so the generic optional hook does nothing), and on
// a round shell the angularly projected fit of a face-lifted gradient
// correction is the same with and without the former cutoff, because the
// retained gradient tests annihilate the discarded part. The raw fits differ.
template <typename T>
concept HasBoundaryFilterHook =
    requires(const T& correction, Targets targets, const Mesh<2>& face_mesh) {
      correction.dg_filter_boundary_correction(make_not_null(&targets),
                                               face_mesh, true);
    };

void test_superseded_shell_face_filter(const gsl::not_null<std::mt19937*> gen) {
  static_assert(not HasBoundaryFilterHook<Correction>);

  const size_t l_max = 7;
  const size_t modes_to_kill = 4;
  const size_t radial_size = 4;
  const auto shell = helpers::make_shell_geometry(
      radial_size, l_max, domain::CoordinateMaps::Distribution::Linear);
  const gp::LocalOperators operators{
      shell.geometry.mesh, shell.geometry.inverse_jacobian,
      shell.geometry.det_inverse_jacobian, modes_to_kill};
  const ReferenceFilters reference = reference_filters(l_max, modes_to_kill);
  const size_t angular_size = ylm::get_spherepack_cache(l_max).physical_size();
  const size_t number_of_points = shell.geometry.mesh.number_of_grid_points();
  // A band-limited face correction and its formerly filtered version.
  const Targets face_correction = band_limited_targets(gen, l_max);
  Targets filtered_face_correction = face_correction;
  apply_reference_face_filter(make_not_null(&filtered_face_correction),
                              reference);
  // The lift onto the inner radial face: a constant (angle-independent)
  // factor at the face nodes, as for the strong lift on a round shell.
  const auto fitted = [&](const Targets& correction) {
    gp::Tags::GradientTarget::type volume_targets{number_of_points, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        for (size_t j = 0; j < angular_size; ++j) {
          volume_targets.get(i, a)[radial_size * j] =
              3.0 * get<gp::Tags::GradientTarget>(correction).get(i, a)[j];
        }
      }
    }
    std::array<std::array<const DataVector*, gp::number_of_potentials>, 3>
        targets{};
    std::array<const DataVector*, gp::number_of_potentials> provisional{};
    const DataVector zero{number_of_points, 0.0};
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      gsl::at(provisional, a) = &zero;
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(gsl::at(targets, i), a) = &volume_targets.get(i, a);
      }
    }
    std::array<DataVector, gp::number_of_potentials> rates{};
    operators.fit_from_provisional(make_not_null(&rates), targets, provisional);
    return rates;
  };
  auto rates = fitted(face_correction);
  auto filtered_rates = fitted(filtered_face_correction);
  double raw_difference = 0.0;
  double scale = 0.0;
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    raw_difference =
        std::max(raw_difference,
                 max(abs(gsl::at(rates, a) - gsl::at(filtered_rates, a))));
    scale = std::max(scale, max(abs(gsl::at(rates, a))));
  }
  CHECK(raw_difference > 1.0e-6 * scale);
  const auto project =
      [&operators](
          const gsl::not_null<std::array<DataVector, gp::number_of_potentials>*>
              fields) {
        operators.apply_shell_angular_projection(
            {{&(*fields)[0], &(*fields)[1], &(*fields)[2], &(*fields)[3],
              &(*fields)[4], &(*fields)[5], &(*fields)[6], &(*fields)[7],
              &(*fields)[8], &(*fields)[9]}});
      };
  project(make_not_null(&rates));
  project(make_not_null(&filtered_rates));
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    CAPTURE(a);
    CHECK_ITERABLE_CUSTOM_APPROX(
        gsl::at(rates, a), gsl::at(filtered_rates, a),
        Approx::custom().epsilon(1.0e-10).scale(scale));
  }
}

void test_options_and_errors(const gsl::not_null<std::mt19937*> gen) {
  register_factory_classes_with_charm<Metavariables>();
  const auto created =
      TestHelpers::test_creation<std::unique_ptr<evolution::BoundaryCorrection>,
                                 Metavariables>(
          "UpwindGradientProjection:\n"
          "  ExternalCorrection: DoubledDissipation\n"
          "  PropagatingScalarPenalty: 0.5\n"
          "  StationaryGradientScalarPenalty: 0.25\n"
          "  GammaHatMinusBScalarPenalty: 0.75\n");
  const auto* const typed = dynamic_cast<const Correction*>(created.get());
  REQUIRE(typed != nullptr);
  CHECK(typed->external_correction() == ExternalCorrection::DoubledDissipation);
  CHECK(typed->propagating_scalar_penalty() == 0.5);
  CHECK(typed->stationary_gradient_scalar_penalty() == 0.25);
  CHECK(typed->gamma_hat_minus_b_scalar_penalty() == 0.75);
  const auto serialized = serialize_and_deserialize(*typed);
  CHECK(serialized.external_correction() ==
        ExternalCorrection::DoubledDissipation);
  CHECK(serialized.propagating_scalar_penalty() == 0.5);
  CHECK(serialized.stationary_gradient_scalar_penalty() == 0.25);
  CHECK(serialized.gamma_hat_minus_b_scalar_penalty() == 0.75);
  const auto clone = typed->get_clone();
  const auto& typed_clone = dynamic_cast<const Correction&>(*clone);
  CHECK(typed_clone.external_correction() ==
        ExternalCorrection::DoubledDissipation);
  CHECK(typed_clone.propagating_scalar_penalty() == 0.5);
  CHECK(typed_clone.stationary_gradient_scalar_penalty() == 0.25);
  CHECK(typed_clone.gamma_hat_minus_b_scalar_penalty() == 0.75);

  // The remaining enum values parse and every penalty has a zero lower bound.
  {
    const auto central = TestHelpers::test_creation<
        std::unique_ptr<evolution::BoundaryCorrection>, Metavariables>(
        "UpwindGradientProjection:\n"
        "  ExternalCorrection: Central\n"
        "  PropagatingScalarPenalty: 0.5\n"
        "  StationaryGradientScalarPenalty: 0.5\n"
        "  GammaHatMinusBScalarPenalty: 0.0\n");
    const auto& central_typed = dynamic_cast<const Correction&>(*central);
    CHECK(central_typed.external_correction() == ExternalCorrection::Central);
    CHECK(central_typed.stationary_gradient_scalar_penalty() == 0.5);
  }
  CHECK(dynamic_cast<const Correction&>(
            *TestHelpers::test_creation<
                std::unique_ptr<evolution::BoundaryCorrection>, Metavariables>(
                "UpwindGradientProjection:\n"
                "  ExternalCorrection: Upwind\n"
                "  PropagatingScalarPenalty: 1.0\n"
                "  StationaryGradientScalarPenalty: 1.0\n"
                "  GammaHatMinusBScalarPenalty: 0.0\n"))
            .external_correction() == ExternalCorrection::Upwind);

  CHECK_THROWS_WITH(
      (TestHelpers::test_creation<
          std::unique_ptr<evolution::BoundaryCorrection>, Metavariables>(
          "UpwindGradientProjection:\n"
          "  ExternalCorrection: Upwind\n"
          "  PropagatingScalarPenalty: -0.5\n"
          "  StationaryGradientScalarPenalty: 1.0\n"
          "  GammaHatMinusBScalarPenalty: 0.0\n")),
      Catch::Matchers::ContainsSubstring(
          "Value -0.5 is below the lower bound of 0"));
  CHECK_THROWS_WITH(
      (TestHelpers::test_creation<
          std::unique_ptr<evolution::BoundaryCorrection>, Metavariables>(
          "UpwindGradientProjection:\n"
          "  ExternalCorrection: Upwind\n"
          "  PropagatingScalarPenalty: 1.0\n"
          "  StationaryGradientScalarPenalty: -0.75\n"
          "  GammaHatMinusBScalarPenalty: 0.0\n")),
      Catch::Matchers::ContainsSubstring(
          "Value -0.75 is below the lower bound of 0"));
  CHECK_THROWS_WITH(
      (TestHelpers::test_creation<
          std::unique_ptr<evolution::BoundaryCorrection>, Metavariables>(
          "UpwindGradientProjection:\n"
          "  ExternalCorrection: Upwind\n"
          "  PropagatingScalarPenalty: 1.0\n"
          "  StationaryGradientScalarPenalty: 1.0\n"
          "  GammaHatMinusBScalarPenalty: -0.25\n")),
      Catch::Matchers::ContainsSubstring(
          "Value -0.25 is below the lower bound of 0"));
  CHECK_THROWS_WITH(
      (TestHelpers::test_creation<
          std::unique_ptr<evolution::BoundaryCorrection>, Metavariables>(
          "UpwindGradientProjection:\n"
          "  ExternalCorrection: OneSided\n"
          "  PropagatingScalarPenalty: 1.0\n"
          "  StationaryGradientScalarPenalty: 1.0\n"
          "  GammaHatMinusBScalarPenalty: 0.0\n")),
      Catch::Matchers::ContainsSubstring(
          "Failed to convert \"OneSided\" to ExternalCorrection"));
  CHECK_THROWS_WITH(
      (Correction{ExternalCorrection::Upwind, 1.0, -0.5, 0.0}),
      Catch::Matchers::ContainsSubstring(
          "The scalar jump penalties must be finite and nonnegative"));

  std::vector<std::array<double, 3>> normals(1, {{1.0, 0.0, 0.0}});
  const Side interior = random_side(gen, 1, normals, 1.0);
  const Side exterior = random_side(gen, 1, normals, -1.0);
  CHECK_THROWS_WITH(boundary_terms<false>(*typed, interior, exterior,
                                          dg::Formulation::WeakInertial),
                    Catch::Matchers::ContainsSubstring(
                        "supports only the strong formulation"));
}
}  // namespace

// [[TimeOut, 60]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.UpwindGradientProjection",
    "[Unit][Evolution]") {
  pypp::SetupLocalPythonEnvironment local_python_env(
      "Evolution/Systems/Ccz4/GradientProjection/");
  MAKE_GENERATOR(gen);
  test_against_reference(make_not_null(&gen));
  for (const double sigma : {0.0, 1.0, 2.5}) {
    test_upwind_sign(sigma);
  }
  test_permutation(make_not_null(&gen));
  test_group_penalties(make_not_null(&gen));
  test_unequal_conformal_factors(make_not_null(&gen));
  test_package_errors(make_not_null(&gen));
  test_relative_upwinding(make_not_null(&gen));
  test_moving_collisions(make_not_null(&gen));
  test_complete_repeated_eigenspaces(make_not_null(&gen));
  for (const double sigma : {0.0, 1.0}) {
    test_moving_upwind_sign(sigma);
  }
  test_superseded_shell_face_filter(make_not_null(&gen));
  test_options_and_errors(make_not_null(&gen));
}
