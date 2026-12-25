// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/EagerMath/DeterminantAndInverse.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/Interval.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/SphericalToCartesianPfaffian.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotationMatrixHelpers.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Filter.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/MovingMeshTestHelpers.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/StageGeometry.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/LinearOperators/DefiniteIntegral.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;

struct PhysicalState {
  tnsr::ii<DataVector, 3> conformal_metric;
  tnsr::ii<DataVector, 3> a_tilde;
  Scalar<DataVector> trace_extrinsic_curvature;
  Scalar<DataVector> theta;
  tnsr::I<DataVector, 3> gamma_hat;
  tnsr::I<DataVector, 3> b;
};

// An on-constraint physical state with a spatially varying metric (or the
// unit metric).
PhysicalState random_state(const gsl::not_null<std::mt19937*> gen,
                           const size_t n, const bool unit_metric) {
  PhysicalState state{tnsr::ii<DataVector, 3>{n}, tnsr::ii<DataVector, 3>{n},
                      Scalar<DataVector>{n},      Scalar<DataVector>{n},
                      tnsr::I<DataVector, 3>{n},  tnsr::I<DataVector, 3>{n}};
  std::normal_distribution<double> normal(0.0, 1.0);
  for (size_t s = 0; s < n; ++s) {
    const auto chart_state =
        helpers::random_state(gen, unit_metric ? 0.0 : 0.4, 0.0, 0.5);
    const gp::LogMetricChart chart{
        gp::stf_decode(&chart_state.u[gp::PotentialIndex::log_metric])};
    const gp::Matrix3 metric = chart.metric();
    const gp::Matrix3 a_tilde =
        0.5 *
        chart.tangent(gp::stf_decode(&chart_state.w[gp::VelocityIndex::a]));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = i; j < 3; ++j) {
        state.conformal_metric.get(i, j)[s] = metric(i, j);
        state.a_tilde.get(i, j)[s] = a_tilde(i, j);
      }
      state.gamma_hat.get(i)[s] = normal(*gen);
      state.b.get(i)[s] = normal(*gen);
    }
    get(state.trace_extrinsic_curvature)[s] = normal(*gen);
    get(state.theta)[s] = normal(*gen);
  }
  return state;
}

DataVector trace_with_metric(const tnsr::ii<DataVector, 3>& metric,
                             const tnsr::ii<DataVector, 3>& a_tilde) {
  const auto inverse = determinant_and_inverse(metric).second;
  DataVector result(get<0, 0>(metric).size(), 0.0);
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result += inverse.get(i, j) * a_tilde.get(i, j);
    }
  }
  return result;
}

// The potential rates R(u,w,q) and GammaHat - b of the chart data.
std::pair<gp::Tags::PotentialRateTarget::type, tnsr::I<DataVector, 3>>
rates_and_z(const helpers::ChartData& data,
            const std::vector<gp::LogMetricChart>& charts,
            const gp::Tags::PotentialGradients::type& q, const double f) {
  const size_t n = charts.size();
  gp::Tags::PotentialRateTarget::type rates{n};
  tnsr::I<DataVector, 3> z{n};
  for (size_t s = 0; s < n; ++s) {
    const gp::VelocityVector w_s = gp::velocities_at(data.velocities(), s);
    gp::set_potentials_at(
        make_not_null(&rates), s,
        gp::potential_rhs(charts[s], gp::potentials_at(data.potentials(), s),
                          w_s, gp::gradients_at(q, s), f));
    for (size_t i = 0; i < 3; ++i) {
      z.get(i)[s] = gsl::at(w_s, gp::VelocityIndex::gamma_hat + i) -
                    gsl::at(w_s, gp::VelocityIndex::b + i);
    }
  }
  return {rates, z};
}

// The physical ATilde is the chart's a at the unchanged H, and so remains
// trace-free: decoding it with the production chart conversion returns a.
void check_recovered_a_tilde(const helpers::ChartData& chart) {
  const auto custom = Approx::custom().epsilon(1.0e-12).scale(1.0);
  const size_t n = get(chart.lapse).size();
  for (size_t s = 0; s < n; ++s) {
    gp::PhysicalPointState state{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        state.conformal_metric(i, j) = chart.conformal_metric.get(i, j)[s];
        state.a_tilde(i, j) = chart.a_tilde.get(i, j)[s];
      }
    }
    state.conformal_factor = get(chart.conformal_factor)[s];
    state.lapse = get(chart.lapse)[s];
    gp::PotentialVector u_s{};
    gp::VelocityVector w_s{};
    gp::LogMetricChart decoded_chart{};
    const auto traces =
        gp::chart_from_physical(make_not_null(&u_s), make_not_null(&w_s),
                                make_not_null(&decoded_chart), state);
    CHECK(std::abs(traces[1]) < 1.0e-12);
    for (size_t c = 0; c < 5; ++c) {
      CHECK(gsl::at(w_s, gp::VelocityIndex::a + c) ==
            custom(chart.a.get(c)[s]));
    }
  }
  CHECK(max(abs(trace_with_metric(chart.conformal_metric, chart.a_tilde))) <
        1.0e-12);
}

// The velocity filter on a curved element (non-separable mass) and a random
// on-constraint state with random stored gradients: it realizes the defining
// relations R(u,w+,q) = F R(u,w,q) and GammaHat+ - b+ = F (GammaHat - b)
// (checked with the output and the unchanged inputs only, never through the
// inverse), keeps ATilde consistent with the local a and trace-free, is the
// identity at gain 1, reduces to the componentwise filter on a constant unit
// background with vanishing gradients, and differs from it otherwise.
void test_filter_velocities(const gsl::not_null<std::mt19937*> gen,
                            const double gain, const bool unit_background) {
  CAPTURE(gain);
  CAPTURE(unit_background);
  const auto geometry = helpers::make_geometry({{4, 5, 4}}, true);
  const gp::LocalOperators operators{geometry.mesh, geometry.inverse_jacobian,
                                     geometry.det_inverse_jacobian, 4};
  const size_t n = geometry.mesh.number_of_grid_points();
  const double f = Ccz4::fd::System::f;
  helpers::ChartData chart{n};
  gp::Tags::PotentialGradients::type q{n, 0.0};
  gp::PotentialVector constant_u{};
  constant_u[gp::PotentialIndex::conformal_factor] = 1.0;
  constant_u[gp::PotentialIndex::lapse] = 1.0;
  for (size_t s = 0; s < n; ++s) {
    const auto state = helpers::random_state(gen, 0.4, 0.3, 0.5);
    chart.set(s, unit_background ? constant_u : state.u, state.w);
    if (not unit_background) {
      for (size_t i = 0; i < 3; ++i) {
        for (size_t c = 0; c < gp::number_of_potentials; ++c) {
          q.get(i, c)[s] = gsl::at(gsl::at(state.q, i), c);
        }
      }
    }
  }
  const std::vector<gp::LogMetricChart> charts =
      gp::log_metric_charts(chart.potentials());
  const helpers::ChartData original = chart;
  const auto [original_rates, original_z] = rates_and_z(original, charts, q, f);
  gp::filter_velocities(make_not_null(&chart.a), make_not_null(&chart.a_tilde),
                        make_not_null(&chart.trace_extrinsic_curvature),
                        make_not_null(&chart.theta),
                        make_not_null(&chart.gamma_hat),
                        make_not_null(&chart.b), chart.potentials(), charts, q,
                        geometry.mesh, operators, gain, f);
  // The potentials are untouched (they are not even writable above).
  CHECK(chart.log_conformal_metric == original.log_conformal_metric);
  CHECK(chart.conformal_metric == original.conformal_metric);
  const auto filtered = [&operators, &gain](DataVector field) {
    operators.apply_filter(make_not_null(&field), gain);
    return field;
  };
  const auto custom = Approx::custom().epsilon(1.0e-12).scale(1.0);
  if (gain == 1.0) {
    CHECK(chart.a == original.a);
    CHECK(chart.a_tilde == original.a_tilde);
    CHECK(chart.trace_extrinsic_curvature ==
          original.trace_extrinsic_curvature);
    CHECK(chart.theta == original.theta);
    CHECK(chart.gamma_hat == original.gamma_hat);
    CHECK(chart.b == original.b);
    return;
  }
  // The defining relations, from the output and the inputs.
  const auto [new_rates, new_z] = rates_and_z(chart, charts, q, f);
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    CHECK_ITERABLE_CUSTOM_APPROX(new_rates.get(c),
                                 filtered(original_rates.get(c)), custom);
  }
  for (size_t i = 0; i < 3; ++i) {
    CHECK_ITERABLE_CUSTOM_APPROX(new_z.get(i), filtered(original_z.get(i)),
                                 custom);
  }
  check_recovered_a_tilde(chart);
  // On the constant unit background with q = 0 the rates are a constant
  // linear map of w, so the filter is the componentwise filter of each
  // velocity; on the varying background it is not.
  double largest_difference = 0.0;
  for (size_t c = 0; c < 5; ++c) {
    largest_difference =
        std::max(largest_difference,
                 max(abs(chart.a.get(c) - filtered(original.a.get(c)))));
  }
  largest_difference =
      std::max(largest_difference,
               max(abs(get(chart.trace_extrinsic_curvature) -
                       filtered(get(original.trace_extrinsic_curvature)))));
  largest_difference =
      std::max(largest_difference,
               max(abs(get(chart.theta) - filtered(get(original.theta)))));
  for (size_t i = 0; i < 3; ++i) {
    largest_difference = std::max(
        largest_difference,
        max(abs(chart.gamma_hat.get(i) - filtered(original.gamma_hat.get(i)))));
    largest_difference =
        std::max(largest_difference,
                 max(abs(chart.b.get(i) - filtered(original.b.get(i)))));
  }
  CAPTURE(largest_difference);
  if (unit_background) {
    CHECK(largest_difference < 1.0e-12);
  } else {
    CHECK(largest_difference > 1.0e-3);
  }
}

// An element of a spherical shell 1.2 <= r <= 3.1 with a logarithmic radial
// map, built as by the NonconformingSphericalShells domain creator.
helpers::Geometry make_shell_geometry(const size_t radial_size,
                                      const size_t l_max) {
  using Interval = domain::CoordinateMaps::Interval;
  using Identity2D = domain::CoordinateMaps::Identity<2>;
  helpers::Geometry result{};
  result.mesh =
      Mesh<3>{{{radial_size, l_max + 1, 2 * l_max + 1}},
              {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
                Spectral::Basis::SphericalHarmonic}},
              {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
                Spectral::Quadrature::Equiangular}}};
  result.logical = logical_coordinates(result.mesh);
  const auto map =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Inertial>(
          domain::CoordinateMaps::ProductOf2Maps<Interval, Identity2D>{
              Interval{-1.0, 1.0, 1.2, 3.1,
                       domain::CoordinateMaps::Distribution::Logarithmic, 0.0},
              Identity2D{}},
          domain::CoordinateMaps::SphericalToCartesianPfaffian{});
  result.inverse_jacobian = map.inv_jacobian(result.logical);
  result.det_inverse_jacobian = determinant(result.inverse_jacobian);
  result.exact_volume = 4.0 * M_PI / 3.0 * (cube(3.1) - cube(1.2));
  return result;
}

// The velocity filter on a spherical-harmonic shell at a spatially varying
// on-constraint state with nonzero shift, a nontrivial metric and random
// stored gradients: it leaves the potentials unchanged, realizes
// R(u,w+,q) = F R(u,w,q) and GammaHat+ - b+ = F (GammaHat - b) with the
// grouped shell filter F, contracts the summed mass norm of (R, GammaHat -
// b), keeps ATilde consistent and trace-free, and changes the state also at
// unit gain (the angular cutoff).
void test_shell_filter_velocities(const gsl::not_null<std::mt19937*> gen,
                                  const double gain) {
  CAPTURE(gain);
  const auto geometry = make_shell_geometry(4, 4);
  const gp::LocalOperators operators{geometry.mesh, geometry.inverse_jacobian,
                                     geometry.det_inverse_jacobian, 2};
  const size_t n = geometry.mesh.number_of_grid_points();
  const double f = Ccz4::fd::System::f;
  helpers::ChartData chart{n};
  gp::Tags::PotentialGradients::type q{n};
  for (size_t s = 0; s < n; ++s) {
    const auto state = helpers::random_state(gen, 0.4, 0.3, 0.5);
    chart.set(s, state.u, state.w);
    for (size_t i = 0; i < 3; ++i) {
      for (size_t c = 0; c < gp::number_of_potentials; ++c) {
        q.get(i, c)[s] = gsl::at(gsl::at(state.q, i), c);
      }
    }
  }
  const std::vector<gp::LogMetricChart> charts =
      gp::log_metric_charts(chart.potentials());
  const helpers::ChartData original = chart;
  auto [expected_rates, expected_z] = rates_and_z(original, charts, q, f);
  const auto original_rates = expected_rates;
  const auto original_z = expected_z;
  operators.apply_shell_filter(
      {{&expected_rates.get(0), &expected_rates.get(1), &expected_rates.get(2),
        &expected_rates.get(3), &expected_rates.get(4), &expected_rates.get(5),
        &expected_rates.get(6), &expected_rates.get(7), &expected_rates.get(8),
        &expected_rates.get(9), &expected_z.get(0), &expected_z.get(1),
        &expected_z.get(2)}},
      gain);
  gp::filter_velocities(make_not_null(&chart.a), make_not_null(&chart.a_tilde),
                        make_not_null(&chart.trace_extrinsic_curvature),
                        make_not_null(&chart.theta),
                        make_not_null(&chart.gamma_hat),
                        make_not_null(&chart.b), chart.potentials(), charts, q,
                        geometry.mesh, operators, gain, f);
  CHECK(chart.log_conformal_metric == original.log_conformal_metric);
  CHECK(chart.conformal_metric == original.conformal_metric);
  CHECK(chart.conformal_factor == original.conformal_factor);
  CHECK(chart.lapse == original.lapse);
  CHECK(chart.shift == original.shift);
  const auto [new_rates, new_z] = rates_and_z(chart, charts, q, f);
  double scale = 0.0;
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    scale = std::max(scale, max(abs(original_rates.get(c))));
  }
  for (size_t i = 0; i < 3; ++i) {
    scale = std::max(scale, max(abs(original_z.get(i))));
  }
  const auto custom = Approx::custom().epsilon(1.0e-12).scale(scale);
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    CHECK_ITERABLE_CUSTOM_APPROX(new_rates.get(c), expected_rates.get(c),
                                 custom);
  }
  for (size_t i = 0; i < 3; ++i) {
    CHECK_ITERABLE_CUSTOM_APPROX(new_z.get(i), expected_z.get(i), custom);
  }
  // The mass norm summed over the 13 fields does not grow.
  const DataVector& mass = operators.mass();
  double original_norm = 0.0;
  double new_norm = 0.0;
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    original_norm += sum(mass * square(original_rates.get(c)));
    new_norm += sum(mass * square(new_rates.get(c)));
  }
  for (size_t i = 0; i < 3; ++i) {
    original_norm += sum(mass * square(original_z.get(i)));
    new_norm += sum(mass * square(new_z.get(i)));
  }
  CAPTURE(original_norm);
  CAPTURE(new_norm);
  CHECK(new_norm < original_norm);
  check_recovered_a_tilde(chart);
  double largest_change = 0.0;
  for (size_t c = 0; c < 5; ++c) {
    largest_change =
        std::max(largest_change, max(abs(chart.a.get(c) - original.a.get(c))));
  }
  CAPTURE(largest_change);
  CHECK(largest_change > 1.0e-3);
}

// The filter of the stage state on a spherical-harmonic shell (L = 7, four
// removed bands: total angular degree j <= 3 retained), with potentials made
// of a constant background (retained), pure retained angular sectors (scalar
// l = 1 times the top radial mode, vector l = 2, trace-free tensor l = 1) and
// pure rejected sectors (scalar l = 7, vector l = 6, tensor l = 7), all built
// from Cartesian harmonic polynomials independently of the filter:
// - the potentials become exactly the background plus the retained sectors
//   (unit radial gain, the rejected sectors removed);
// - the conformal metric is exp(2H') and the stored gradients are D u';
// - the velocities realize R(u',w',q') = F R(u,w,q) and GammaHat' - b' =
//   F (GammaHat - b) at the new chart, with F the grouped velocity filter
//   applied to the incoming rates (computed with the incoming q);
// - ATilde is consistent with a' and trace-free;
// - the projection is orthogonal in the gradient (stiffness) inner product,
//   (D P u)^T M D (I - P) u = 0, so the gradient energy contracts.
void test_shell_filter_state(const gsl::not_null<std::mt19937*> gen,
                             const double gain) {
  CAPTURE(gain);
  const size_t l_max = 7;
  const size_t radial_size = 4;
  const auto geometry = make_shell_geometry(radial_size, l_max);
  const gp::LocalOperators operators{geometry.mesh, geometry.inverse_jacobian,
                                     geometry.det_inverse_jacobian, 4};
  const size_t n = geometry.mesh.number_of_grid_points();
  const double f = Ccz4::fd::System::f;
  const DataVector& xi = get<0>(geometry.logical);
  const DataVector& theta = get<1>(geometry.logical);
  const DataVector& phi = get<2>(geometry.logical);
  const std::array<DataVector, 3> unit{
      {sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)}};
  // The top radial Legendre mode.
  DataVector top{n};
  for (size_t s = 0; s < n; ++s) {
    top[s] = std::legendre(radial_size - 1, xi[s]);
  }
  // Re (x + i y)^l on the unit sphere: a pure degree-l harmonic.
  const auto sectoral = [&unit](const size_t l) {
    return DataVector{pow(sin(acos(unit[2])), static_cast<double>(l)) *
                      cos(static_cast<double>(l) * atan2(unit[1], unit[0]))};
  };
  const DataVector retained_scalar = 0.3 * unit[0] * top;
  const DataVector rejected_scalar = sectoral(7);
  const DataVector retained_vector_profile = unit[0] * unit[1];
  const DataVector rejected_vector_profile = sectoral(6);
  const DataVector retained_tensor_profile = unit[2];
  const DataVector rejected_tensor_profile = sectoral(7);
  const double epsilon = 1.0e-2;
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::array<double, 5> retained_stf{};
  std::array<double, 5> rejected_stf{};
  std::array<double, 5> background_stf{};
  for (size_t c = 0; c < 5; ++c) {
    gsl::at(retained_stf, c) = dist(*gen);
    gsl::at(rejected_stf, c) = dist(*gen);
    gsl::at(background_stf, c) = 0.2 * dist(*gen);
  }
  const std::array<double, 3> background_shift{{0.1, -0.2, 0.05}};
  const std::array<double, 3> retained_direction{{0.4, 0.7, -0.2}};
  const std::array<double, 3> rejected_direction{{-0.3, 0.2, 0.9}};

  gp::Tags::PotentialRateTarget::type u{n};
  gp::Tags::PotentialRateTarget::type expected_u{n};
  for (size_t c = 0; c < 5; ++c) {
    expected_u.get(gp::PotentialIndex::log_metric + c) =
        gsl::at(background_stf, c) +
        epsilon * gsl::at(retained_stf, c) * retained_tensor_profile;
    u.get(gp::PotentialIndex::log_metric + c) =
        expected_u.get(gp::PotentialIndex::log_metric + c) +
        epsilon * gsl::at(rejected_stf, c) * rejected_tensor_profile;
  }
  expected_u.get(gp::PotentialIndex::conformal_factor) =
      0.9 + epsilon * retained_scalar;
  expected_u.get(gp::PotentialIndex::lapse) = 1.1 - epsilon * retained_scalar;
  u.get(gp::PotentialIndex::conformal_factor) =
      expected_u.get(gp::PotentialIndex::conformal_factor) +
      epsilon * rejected_scalar;
  u.get(gp::PotentialIndex::lapse) = expected_u.get(gp::PotentialIndex::lapse) -
                                     2.0 * epsilon * rejected_scalar;
  for (size_t i = 0; i < 3; ++i) {
    expected_u.get(gp::PotentialIndex::shift + i) =
        gsl::at(background_shift, i) +
        epsilon * gsl::at(retained_direction, i) * retained_vector_profile;
    u.get(gp::PotentialIndex::shift + i) =
        expected_u.get(gp::PotentialIndex::shift + i) +
        epsilon * gsl::at(rejected_direction, i) * rejected_vector_profile;
  }

  helpers::ChartData chart{n};
  for (size_t s = 0; s < n; ++s) {
    const auto state = helpers::random_state(gen, 0.3, 0.2, 0.5);
    chart.set(s, gp::potentials_at(u, s), state.w);
  }
  gp::Tags::PotentialGradients::type q{n};
  gp::potential_gradients(make_not_null(&q), u, geometry.mesh,
                          geometry.inverse_jacobian);
  std::vector<gp::LogMetricChart> charts =
      gp::log_metric_charts(chart.potentials());
  const helpers::ChartData original = chart;
  // The incoming rates with the incoming gradients, filtered independently of
  // filter_state.
  auto [expected_rates, expected_z] = rates_and_z(original, charts, q, f);
  operators.apply_shell_filter(
      {{&expected_rates.get(0), &expected_rates.get(1), &expected_rates.get(2),
        &expected_rates.get(3), &expected_rates.get(4), &expected_rates.get(5),
        &expected_rates.get(6), &expected_rates.get(7), &expected_rates.get(8),
        &expected_rates.get(9), &expected_z.get(0), &expected_z.get(1),
        &expected_z.get(2)}},
      gain);

  gp::Tags::StepChartFields::type chart_fields{n};
  get<gp::Tags::LogConformalMetric>(chart_fields) = chart.log_conformal_metric;
  get<gp::Tags::TransformedATilde>(chart_fields) = chart.a;
  gp::filter_state(make_not_null(&chart_fields), make_not_null(&charts),
                   make_not_null(&chart.conformal_metric),
                   make_not_null(&chart.conformal_factor),
                   make_not_null(&chart.a_tilde),
                   make_not_null(&chart.trace_extrinsic_curvature),
                   make_not_null(&chart.theta), make_not_null(&chart.gamma_hat),
                   make_not_null(&chart.lapse), make_not_null(&chart.shift),
                   make_not_null(&chart.b), make_not_null(&q), geometry.mesh,
                   geometry.inverse_jacobian, operators, gain, f);
  chart.log_conformal_metric = get<gp::Tags::LogConformalMetric>(chart_fields);
  chart.a = get<gp::Tags::TransformedATilde>(chart_fields);

  // The projected potentials.
  const auto custom = Approx::custom().epsilon(1.0e-11).scale(1.0);
  const auto new_u = [&chart, n]() {
    gp::Tags::PotentialRateTarget::type result{n};
    for (size_t s = 0; s < n; ++s) {
      gp::set_potentials_at(make_not_null(&result), s,
                            gp::potentials_at(chart.potentials(), s));
    }
    return result;
  }();
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    CAPTURE(c);
    CHECK_ITERABLE_CUSTOM_APPROX(new_u.get(c), expected_u.get(c), custom);
  }
  // The charts, metric and gradients of the projected potentials.
  for (size_t s = 0; s < n; ++s) {
    const gp::LogMetricChart expected_chart{gp::stf_decode(&gp::potentials_at(
        chart.potentials(), s)[gp::PotentialIndex::log_metric])};
    CHECK(helpers::chart_difference(charts[s], expected_chart, gen) < 1.0e-12);
    const gp::Matrix3 metric = expected_chart.metric();
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK(chart.conformal_metric.get(i, j)[s] ==
              approx(metric(i, j)).epsilon(1.0e-13));
      }
    }
  }
  gp::Tags::PotentialGradients::type expected_q{n};
  gp::potential_gradients(make_not_null(&expected_q), new_u, geometry.mesh,
                          geometry.inverse_jacobian);
  CHECK_ITERABLE_APPROX(q, expected_q);
  // The recovered velocities at the new chart.
  const auto [new_rates, new_z] = rates_and_z(chart, charts, q, f);
  double scale = 1.0;
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    scale = std::max(scale, max(abs(expected_rates.get(c))));
  }
  const auto rate_approx = Approx::custom().epsilon(1.0e-11).scale(scale);
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    CHECK_ITERABLE_CUSTOM_APPROX(new_rates.get(c), expected_rates.get(c),
                                 rate_approx);
  }
  for (size_t i = 0; i < 3; ++i) {
    CHECK_ITERABLE_CUSTOM_APPROX(new_z.get(i), expected_z.get(i), rate_approx);
  }
  check_recovered_a_tilde(chart);
  // The projection is orthogonal in the gradient inner product of each
  // potential, so the gradient energy contracts.
  gp::Tags::PotentialRateTarget::type removed{n};
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    removed.get(c) = u.get(c) - new_u.get(c);
  }
  gp::Tags::PotentialGradients::type d_removed{n};
  gp::potential_gradients(make_not_null(&d_removed), removed, geometry.mesh,
                          geometry.inverse_jacobian);
  gp::Tags::PotentialGradients::type d_u{n};
  gp::potential_gradients(make_not_null(&d_u), u, geometry.mesh,
                          geometry.inverse_jacobian);
  const DataVector& mass = operators.mass();
  for (size_t c = 0; c < gp::number_of_potentials; ++c) {
    CAPTURE(c);
    double cross = 0.0;
    double kept_energy = 0.0;
    double removed_energy = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      cross += sum(mass * q.get(i, c) * d_removed.get(i, c));
      kept_energy += sum(mass * square(q.get(i, c)));
      removed_energy += sum(mass * square(d_removed.get(i, c)));
    }
    CHECK(std::abs(cross) <=
          1.0e-11 * std::max(1.0, kept_energy + removed_energy));
    double original_energy = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      original_energy += sum(mass * square(d_u.get(i, c)));
    }
    CHECK(kept_energy <= original_energy * (1.0 + 1.0e-12));
    CHECK(removed_energy > 0.0);
  }
}

using Vector3 = std::array<double, 3>;

gp::Matrix3 axis_angle_rotation(const Vector3& axis, const double angle) {
  const double norm =
      std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  const Vector3 k{{axis[0] / norm, axis[1] / norm, axis[2] / norm}};
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  gp::Matrix3 result{};
  const gp::Matrix3 cross_matrix{
      {0.0, -k[2], k[1]}, {k[2], 0.0, -k[0]}, {-k[1], k[0], 0.0}};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result(i, j) = (i == j ? c : 0.0) + s * cross_matrix(i, j) +
                     (1.0 - c) * gsl::at(k, i) * gsl::at(k, j);
    }
  }
  return result;
}

// The harmonic polynomial p(X) = Re(Y_0 + i Y_1)^l of Y = R X (l >= 2), with
// its gradient and Hessian, at a point.
struct HarmonicPolynomial {
  double value;
  Vector3 gradient;
  gp::Matrix3 hessian;
};

HarmonicPolynomial harmonic_polynomial(const size_t l,
                                       const gp::Matrix3& rotation,
                                       const Vector3& x) {
  Vector3 y{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < 3; ++a) {
      gsl::at(y, i) += rotation(i, a) * gsl::at(x, a);
    }
  }
  const std::complex<double> w{y[0], y[1]};
  std::complex<double> power_l_minus_2{1.0, 0.0};
  for (size_t k = 2; k < l; ++k) {
    power_l_minus_2 *= w;
  }
  const double degree = static_cast<double>(l);
  const std::complex<double> first = degree * power_l_minus_2 * w;
  const std::complex<double> second = degree * (degree - 1.0) * power_l_minus_2;
  HarmonicPolynomial result{std::real(power_l_minus_2 * w * w), {}, {}};
  const Vector3 gradient_y{{std::real(first), -std::imag(first), 0.0}};
  gp::Matrix3 hessian_y{};
  hessian_y(0, 0) = std::real(second);
  hessian_y(0, 1) = -std::imag(second);
  hessian_y(1, 0) = -std::imag(second);
  hessian_y(1, 1) = -std::real(second);
  for (size_t a = 0; a < 3; ++a) {
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(result.gradient, a) += rotation(i, a) * gsl::at(gradient_y, i);
    }
  }
  result.hessian = blaze::trans(rotation) * hessian_y * rotation;
  return result;
}

gp::Matrix3 trace_free_symmetric(const gp::Matrix3& x) {
  gp::Matrix3 result{0.5 * (x + blaze::trans(x))};
  const double third_trace = (x(0, 0) + x(1, 1) + x(2, 2)) / 3.0;
  for (size_t i = 0; i < 3; ++i) {
    result(i, i) -= third_trace;
  }
  return result;
}

gp::Matrix3 outer(const Vector3& x, const Vector3& y) {
  gp::Matrix3 result{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result(i, j) = gsl::at(x, i) * gsl::at(y, j);
    }
  }
  return result;
}

// Vector and trace-free rank-two fields on the unit sphere, in the axes of
// the direction n, of a single total angular momentum j: each is built
// rotation-covariantly from a harmonic polynomial of degree j (n p, n x grad
// p, grad p, grad grad p, STF(n grad p), STF(n n) p), so it lies in the j
// representation of simultaneous rotations of the point and the components.
// With four removed bands at L = 7 the retained total j is at most 3:
// - retained vector: n p_3 + n x grad p_3 / 2 (j = 3);
// - rejected vector: grad p_5 + n p_4 (j = 5 and 4);
// - retained tensor: grad grad p_3 + STF(n grad p_3) (j = 3);
// - rejected tensor: STF(n n) p_4 + grad grad p_5 (j = 4 and 5).
Vector3 retained_vector(const gp::Matrix3& rotation, const Vector3& n) {
  const auto p3 = harmonic_polynomial(3, rotation, n);
  return Vector3{
      {n[0] * p3.value + 0.5 * (n[1] * p3.gradient[2] - n[2] * p3.gradient[1]),
       n[1] * p3.value + 0.5 * (n[2] * p3.gradient[0] - n[0] * p3.gradient[2]),
       n[2] * p3.value +
           0.5 * (n[0] * p3.gradient[1] - n[1] * p3.gradient[0])}};
}

Vector3 rejected_vector(const gp::Matrix3& rotation, const Vector3& n) {
  const auto p4 = harmonic_polynomial(4, rotation, n);
  const auto p5 = harmonic_polynomial(5, rotation, n);
  return Vector3{{p5.gradient[0] + n[0] * p4.value,
                  p5.gradient[1] + n[1] * p4.value,
                  p5.gradient[2] + n[2] * p4.value}};
}

gp::Matrix3 retained_tensor(const gp::Matrix3& rotation, const Vector3& n) {
  const auto p3 = harmonic_polynomial(3, rotation, n);
  return gp::Matrix3{p3.hessian + trace_free_symmetric(outer(n, p3.gradient))};
}

gp::Matrix3 rejected_tensor(const gp::Matrix3& rotation, const Vector3& n) {
  const auto p4 = harmonic_polynomial(4, rotation, n);
  const auto p5 = harmonic_polynomial(5, rotation, n);
  return gp::Matrix3{p4.value * trace_free_symmetric(outer(n, n)) + p5.hessian};
}

Vector3 rotate(const gp::Matrix3& rotation, const Vector3& x) {
  Vector3 result{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < 3; ++a) {
      gsl::at(result, i) += rotation(i, a) * gsl::at(x, a);
    }
  }
  return result;
}

std::array<double, 5> rotate_stf(const gp::Matrix3& rotation,
                                 const gp::Matrix3& x) {
  return gp::stf_encode(gp::Matrix3{rotation * x * blaze::trans(rotation)});
}

// Change the vector and trace-free parts of potential-ordered rates and z to
// grid axes (Q^T) or back (Q), at every point, with 3x3 matrix algebra.
void rotate_rates(
    const gsl::not_null<gp::Tags::PotentialRateTarget::type*> rates,
    const gsl::not_null<tnsr::I<DataVector, 3>*> z,
    const gp::Matrix3& rotation) {
  const size_t n = z->get(0).size();
  for (size_t s = 0; s < n; ++s) {
    std::array<double, 5> stf{};
    for (size_t c = 0; c < 5; ++c) {
      gsl::at(stf, c) = rates->get(gp::PotentialIndex::log_metric + c)[s];
    }
    const auto rotated_stf = rotate_stf(rotation, gp::stf_decode(stf.data()));
    Vector3 shift_rate{};
    Vector3 z_s{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(shift_rate, i) = rates->get(gp::PotentialIndex::shift + i)[s];
      gsl::at(z_s, i) = z->get(i)[s];
    }
    const Vector3 rotated_shift_rate = rotate(rotation, shift_rate);
    const Vector3 rotated_z = rotate(rotation, z_s);
    for (size_t c = 0; c < 5; ++c) {
      rates->get(gp::PotentialIndex::log_metric + c)[s] =
          gsl::at(rotated_stf, c);
    }
    for (size_t i = 0; i < 3; ++i) {
      rates->get(gp::PotentialIndex::shift + i)[s] =
          gsl::at(rotated_shift_rate, i);
      z->get(i)[s] = gsl::at(rotated_z, i);
    }
  }
}

void call_filter_state(
    const gsl::not_null<helpers::ChartData*> chart,
    const gsl::not_null<std::vector<gp::LogMetricChart>*> charts,
    const gsl::not_null<gp::Tags::PotentialGradients::type*> q,
    const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const gp::LocalOperators& operators, const double gain,
    const std::optional<std::array<double, 9>>& shell_rotation) {
  gp::Tags::StepChartFields::type chart_fields{mesh.number_of_grid_points()};
  get<gp::Tags::LogConformalMetric>(chart_fields) = chart->log_conformal_metric;
  get<gp::Tags::TransformedATilde>(chart_fields) = chart->a;
  gp::filter_state(
      make_not_null(&chart_fields), charts,
      make_not_null(&chart->conformal_metric),
      make_not_null(&chart->conformal_factor), make_not_null(&chart->a_tilde),
      make_not_null(&chart->trace_extrinsic_curvature),
      make_not_null(&chart->theta), make_not_null(&chart->gamma_hat),
      make_not_null(&chart->lapse), make_not_null(&chart->shift),
      make_not_null(&chart->b), q, mesh, inverse_jacobian, operators, gain,
      Ccz4::fd::System::f, shell_rotation);
  chart->log_conformal_metric = get<gp::Tags::LogConformalMetric>(chart_fields);
  chart->a = get<gp::Tags::TransformedATilde>(chart_fields);
}

// The stage filter on a spherical-harmonic shell (L = 7, four removed bands)
// whose grid rotates by the RotScaleTrans rotation Q at a finite angle, as a
// rigid similarity (Inner region) and in the Transition region with two
// unequal scales, where the Jacobian is not a similarity. The vector and
// tensor fields are pure retained and rejected total-j sectors in the grid
// axes (built independently of the filter), sampled as inertial components
// S_s(Q) T_grid(X) at the grid nodes. The extracted shell rotation equals
// the rotation matrix of the map. With the rotation of the stage geometry
// the filter keeps exactly the rotated retained sectors and removes the
// rotated rejected sectors of the potentials H and beta (case A) and of the
// velocities a, b and GammaHat - b (case B), and the recovered rates are
// S(Q) F_grid S(Q)^T of the incoming ones. Without the rotation (a
// projector that rotates only the spin indices) the result is wrong.
void test_rotating_shell_filter_state(
    const gsl::not_null<std::mt19937*> gen,
    const helpers::RotScaleTrans::BlockRegion region, const double time,
    const double gain) {
  CAPTURE(static_cast<int>(region));
  CAPTURE(time);
  CAPTURE(gain);
  const auto functions_of_time = helpers::moving_functions_of_time();
  const auto map = helpers::moving_map(region, false);
  const helpers::ReferenceGeometry reference = helpers::shell_element(7);
  gp::LocalOperators reference_operators{};
  gp::InitializeLocalOperators::apply(make_not_null(&reference_operators),
                                      reference.mesh,
                                      reference.inverse_jacobian, 4);
  const helpers::StageQuantities quantities =
      helpers::stage_quantities(reference, *map, time, functions_of_time);
  gp::StageGeometry stage{};
  helpers::update(make_not_null(&stage), reference_operators, reference, *map,
                  time, functions_of_time);
  CHECK(stage.kind() ==
        (region == helpers::RotScaleTrans::BlockRegion::Transition
             ? gp::StageGeometry::Kind::ConcentricShell
             : gp::StageGeometry::Kind::Similarity));
  CHECK(stage.uses_current_operators() ==
        (region == helpers::RotScaleTrans::BlockRegion::Transition));
  const gp::LocalOperators& operators =
      stage.filter_operators(reference_operators);

  // The rotation of the map, independently of the stage geometry.
  const Matrix rotation_matrix_of_map =
      rotation_matrix<3>(time, *functions_of_time.at("Rotation"));
  gp::Matrix3 rotation{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      rotation(i, j) = rotation_matrix_of_map(i, j);
    }
  }
  REQUIRE(stage.shell_rotation().has_value());
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < 3; ++a) {
      CHECK(gsl::at(*stage.shell_rotation(), i + 3 * a) ==
            approx(rotation(i, a)).epsilon(1.0e-12));
    }
  }
  // A finite angle.
  CHECK(std::abs(rotation(0, 0) + rotation(1, 1) + rotation(2, 2) - 3.0) > 0.1);

  const size_t n = reference.mesh.number_of_grid_points();
  const double f = Ccz4::fd::System::f;
  std::vector<Vector3> directions(n);
  for (size_t s = 0; s < n; ++s) {
    Vector3& direction = directions[s];
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(direction, i) = reference.grid_coordinates.get(i)[s];
    }
    const double radius =
        std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] +
                  direction[2] * direction[2]);
    for (double& component : direction) {
      component /= radius;
    }
  }
  std::array<gp::Matrix3, 10> seeds{};
  for (auto& seed : seeds) {
    seed = axis_angle_rotation(
        helpers::random_unit_vector(gen),
        std::uniform_real_distribution<double>(0.3, 2.8)(*gen));
  }
  const auto custom = Approx::custom().epsilon(1.0e-11).scale(1.0);

  // Case A: the potentials. Constant backgrounds plus retained and rejected
  // sectors of H and beta, random velocities.
  {
    const double epsilon = 1.0e-2;
    const gp::Matrix3 background_h{
        {0.1, 0.05, -0.02}, {0.05, -0.15, 0.03}, {-0.02, 0.03, 0.05}};
    const Vector3 background_shift{{0.1, -0.2, 0.05}};
    helpers::ChartData chart{n};
    gp::Tags::PotentialRateTarget::type expected_u{n};
    gp::Tags::PotentialRateTarget::type u{n};
    for (size_t s = 0; s < n; ++s) {
      const Vector3& direction = directions[s];
      const gp::Matrix3 kept_h{background_h +
                               epsilon * retained_tensor(seeds[0], direction)};
      const gp::Matrix3 full_h{kept_h +
                               epsilon * rejected_tensor(seeds[1], direction)};
      Vector3 kept_shift = retained_vector(seeds[2], direction);
      Vector3 full_shift = rejected_vector(seeds[3], direction);
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(kept_shift, i) =
            gsl::at(background_shift, i) + epsilon * gsl::at(kept_shift, i);
        gsl::at(full_shift, i) =
            gsl::at(kept_shift, i) + epsilon * gsl::at(full_shift, i);
      }
      const auto kept_h_inertial = rotate_stf(rotation, kept_h);
      const auto full_h_inertial = rotate_stf(rotation, full_h);
      const Vector3 kept_shift_inertial = rotate(rotation, kept_shift);
      const Vector3 full_shift_inertial = rotate(rotation, full_shift);
      gp::PotentialVector u_s{};
      for (size_t c = 0; c < 5; ++c) {
        expected_u.get(gp::PotentialIndex::log_metric + c)[s] =
            gsl::at(kept_h_inertial, c);
        gsl::at(u_s, gp::PotentialIndex::log_metric + c) =
            gsl::at(full_h_inertial, c);
      }
      expected_u.get(gp::PotentialIndex::conformal_factor)[s] = 0.9;
      expected_u.get(gp::PotentialIndex::lapse)[s] = 1.1;
      u_s[gp::PotentialIndex::conformal_factor] = 0.9;
      u_s[gp::PotentialIndex::lapse] = 1.1;
      for (size_t i = 0; i < 3; ++i) {
        expected_u.get(gp::PotentialIndex::shift + i)[s] =
            gsl::at(kept_shift_inertial, i);
        gsl::at(u_s, gp::PotentialIndex::shift + i) =
            gsl::at(full_shift_inertial, i);
      }
      gp::set_potentials_at(make_not_null(&u), s, u_s);
      chart.set(s, u_s, helpers::random_state(gen, 0.0, 0.0, 0.5).w);
    }
    gp::Tags::PotentialGradients::type q{n};
    gp::potential_gradients(make_not_null(&q), u, reference.mesh,
                            quantities.inverse_jacobian);
    std::vector<gp::LogMetricChart> charts =
        gp::log_metric_charts(chart.potentials());
    const helpers::ChartData original = chart;
    const auto original_q = q;
    const std::vector<gp::LogMetricChart> original_charts = charts;
    // The rates: S(Q) F_grid S(Q)^T of the incoming rates.
    auto [expected_rates, expected_z] = rates_and_z(original, charts, q, f);
    rotate_rates(make_not_null(&expected_rates), make_not_null(&expected_z),
                 gp::Matrix3{blaze::trans(rotation)});
    operators.apply_shell_filter(
        {{&expected_rates.get(0), &expected_rates.get(1),
          &expected_rates.get(2), &expected_rates.get(3),
          &expected_rates.get(4), &expected_rates.get(5),
          &expected_rates.get(6), &expected_rates.get(7),
          &expected_rates.get(8), &expected_rates.get(9), &expected_z.get(0),
          &expected_z.get(1), &expected_z.get(2)}},
        gain);
    rotate_rates(make_not_null(&expected_rates), make_not_null(&expected_z),
                 rotation);

    call_filter_state(make_not_null(&chart), make_not_null(&charts),
                      make_not_null(&q), reference.mesh,
                      quantities.inverse_jacobian, operators, gain,
                      stage.shell_rotation());
    gp::Tags::PotentialRateTarget::type new_u{n};
    for (size_t s = 0; s < n; ++s) {
      gp::set_potentials_at(make_not_null(&new_u), s,
                            gp::potentials_at(chart.potentials(), s));
    }
    for (size_t c = 0; c < gp::number_of_potentials; ++c) {
      CAPTURE(c);
      CHECK_ITERABLE_CUSTOM_APPROX(new_u.get(c), expected_u.get(c), custom);
    }
    gp::Tags::PotentialGradients::type expected_q{n};
    gp::potential_gradients(make_not_null(&expected_q), expected_u,
                            reference.mesh, quantities.inverse_jacobian);
    CHECK_ITERABLE_CUSTOM_APPROX(q, expected_q, custom);
    // Orthogonality in the physical stiffness inner product: a vector or
    // STF field is one representation, so sum over all its components. These
    // kept and discarded total-j sectors overlap in orbital degree.
    const auto check_energy = [&](const size_t first, const size_t count) {
      DataVector cross{n, 0.0};
      DataVector kept{n, 0.0};
      DataVector removed{n, 0.0};
      for (size_t c = first; c < first + count; ++c) {
        for (size_t i = 0; i < 3; ++i) {
          const auto& d_kept = q.get(i, c);
          const DataVector d_removed = original_q.get(i, c) - d_kept;
          cross += d_kept * d_removed;
          kept += square(d_kept);
          removed += square(d_removed);
        }
      }
      const auto integral = [&](const DataVector& field) {
        return definite_integral(
            DataVector{field / get(quantities.det_inverse_jacobian)},
            reference.mesh);
      };
      const double kept_energy = integral(kept);
      const double removed_energy = integral(removed);
      CHECK(kept_energy > 0.0);
      CHECK(removed_energy > 0.0);
      CHECK(std::abs(integral(cross)) <
            1e-10 * std::sqrt(kept_energy * removed_energy));
    };
    check_energy(gp::PotentialIndex::log_metric, 5);
    check_energy(gp::PotentialIndex::shift, 3);
    const auto [new_rates, new_z] = rates_and_z(chart, charts, q, f);
    double scale = 1.0;
    for (size_t c = 0; c < gp::number_of_potentials; ++c) {
      scale = std::max(scale, max(abs(expected_rates.get(c))));
    }
    const auto rate_approx = Approx::custom().epsilon(1.0e-11).scale(scale);
    for (size_t c = 0; c < gp::number_of_potentials; ++c) {
      CAPTURE(c);
      CHECK_ITERABLE_CUSTOM_APPROX(new_rates.get(c), expected_rates.get(c),
                                   rate_approx);
    }
    for (size_t i = 0; i < 3; ++i) {
      CHECK_ITERABLE_CUSTOM_APPROX(new_z.get(i), expected_z.get(i),
                                   rate_approx);
    }
    check_recovered_a_tilde(chart);

    // The projector that rotates only the spin indices is wrong.
    helpers::ChartData unrotated = original;
    std::vector<gp::LogMetricChart> unrotated_charts = original_charts;
    auto unrotated_q = original_q;
    call_filter_state(
        make_not_null(&unrotated), make_not_null(&unrotated_charts),
        make_not_null(&unrotated_q), reference.mesh,
        quantities.inverse_jacobian, operators, gain, std::nullopt);
    double largest_difference = 0.0;
    for (size_t c = 0; c < 5; ++c) {
      largest_difference = std::max(
          largest_difference,
          max(abs(unrotated.log_conformal_metric.get(c) -
                  expected_u.get(gp::PotentialIndex::log_metric + c))));
    }
    for (size_t i = 0; i < 3; ++i) {
      largest_difference =
          std::max(largest_difference,
                   max(abs(unrotated.shift.get(i) -
                           expected_u.get(gp::PotentialIndex::shift + i))));
    }
    CAPTURE(largest_difference);
    CHECK(largest_difference > 1.0e-4);
  }

  // Case B: the velocities. Constant potentials (so q = 0, R_H = -alpha a and
  // R_beta = f b) and retained plus rejected sectors of a, b and GammaHat - b
  // that are constant in radius, so the gain does not act on them.
  {
    helpers::ChartData chart{n};
    std::vector<std::array<double, 5>> expected_a(n);
    std::vector<Vector3> expected_b(n);
    std::vector<Vector3> expected_z(n);
    gp::PotentialVector u_s{};
    u_s[gp::PotentialIndex::log_metric] = 0.1;
    u_s[gp::PotentialIndex::log_metric + 3] = -0.05;
    u_s[gp::PotentialIndex::conformal_factor] = 0.9;
    u_s[gp::PotentialIndex::lapse] = 1.1;
    u_s[gp::PotentialIndex::shift] = 0.2;
    for (size_t s = 0; s < n; ++s) {
      const Vector3& direction = directions[s];
      gp::VelocityVector w_s{};
      expected_a[s] =
          rotate_stf(rotation, retained_tensor(seeds[4], direction));
      const auto full_a = rotate_stf(
          rotation, gp::Matrix3{retained_tensor(seeds[4], direction) +
                                rejected_tensor(seeds[5], direction)});
      expected_b[s] = rotate(rotation, retained_vector(seeds[6], direction));
      expected_z[s] = rotate(rotation, retained_vector(seeds[8], direction));
      const Vector3 rejected_b =
          rotate(rotation, rejected_vector(seeds[7], direction));
      const Vector3 rejected_z =
          rotate(rotation, rejected_vector(seeds[9], direction));
      for (size_t c = 0; c < 5; ++c) {
        gsl::at(w_s, gp::VelocityIndex::a + c) = gsl::at(full_a, c);
      }
      w_s[gp::VelocityIndex::trace_extrinsic_curvature] = 0.3;
      w_s[gp::VelocityIndex::theta] = -0.2;
      for (size_t i = 0; i < 3; ++i) {
        const double b_i = gsl::at(expected_b[s], i) + gsl::at(rejected_b, i);
        gsl::at(w_s, gp::VelocityIndex::b + i) = b_i;
        gsl::at(w_s, gp::VelocityIndex::gamma_hat + i) =
            b_i + gsl::at(expected_z[s], i) + gsl::at(rejected_z, i);
      }
      chart.set(s, u_s, w_s);
    }
    gp::Tags::PotentialGradients::type q{n, 0.0};
    std::vector<gp::LogMetricChart> charts =
        gp::log_metric_charts(chart.potentials());
    const helpers::ChartData original = chart;
    call_filter_state(make_not_null(&chart), make_not_null(&charts),
                      make_not_null(&q), reference.mesh,
                      quantities.inverse_jacobian, operators, gain,
                      stage.shell_rotation());
    CHECK_ITERABLE_CUSTOM_APPROX(chart.log_conformal_metric,
                                 original.log_conformal_metric, custom);
    CHECK_ITERABLE_CUSTOM_APPROX(chart.shift, original.shift, custom);
    CHECK_ITERABLE_CUSTOM_APPROX(chart.trace_extrinsic_curvature,
                                 original.trace_extrinsic_curvature, custom);
    CHECK_ITERABLE_CUSTOM_APPROX(chart.theta, original.theta, custom);
    for (size_t s = 0; s < n; ++s) {
      for (size_t c = 0; c < 5; ++c) {
        CHECK(chart.a.get(c)[s] == custom(gsl::at(expected_a[s], c)));
      }
      for (size_t i = 0; i < 3; ++i) {
        CHECK(chart.b.get(i)[s] == custom(gsl::at(expected_b[s], i)));
        CHECK(chart.gamma_hat.get(i)[s] - chart.b.get(i)[s] ==
              custom(gsl::at(expected_z[s], i)));
      }
    }
    check_recovered_a_tilde(chart);

    helpers::ChartData unrotated = original;
    std::vector<gp::LogMetricChart> unrotated_charts =
        gp::log_metric_charts(original.potentials());
    gp::Tags::PotentialGradients::type unrotated_q{n, 0.0};
    call_filter_state(
        make_not_null(&unrotated), make_not_null(&unrotated_charts),
        make_not_null(&unrotated_q), reference.mesh,
        quantities.inverse_jacobian, operators, gain, std::nullopt);
    double a_difference = 0.0;
    double b_difference = 0.0;
    for (size_t s = 0; s < n; ++s) {
      for (size_t c = 0; c < 5; ++c) {
        a_difference = std::max(
            a_difference,
            std::abs(unrotated.a.get(c)[s] - gsl::at(expected_a[s], c)));
      }
      for (size_t i = 0; i < 3; ++i) {
        b_difference = std::max(
            b_difference,
            std::abs(unrotated.b.get(i)[s] - gsl::at(expected_b[s], i)));
      }
    }
    CAPTURE(a_difference);
    CAPTURE(b_difference);
    CHECK(a_difference > 1.0e-2);
    CHECK(b_difference > 1.0e-2);
  }
}

// The gain option: values in [0, 1] are accepted and passed through
// unchanged; values outside are rejected. The number of removed angular bands
// is passed through unchanged.
void test_gain_option() {
  using modes_tag = gp::OptionTags::ShellAngularModesToKill;
  CHECK(TestHelpers::test_option_tag<modes_tag>("4") == 4);
  CHECK(TestHelpers::test_option_tag<modes_tag>("0") == 0);
  CHECK(gp::Tags::ShellAngularModesToKill::create_from_options(4) == 4);
  using option_tag = gp::OptionTags::TopShellFilterGain;
  CHECK(TestHelpers::test_option_tag<option_tag>("0.0") == 0.0);
  CHECK(TestHelpers::test_option_tag<option_tag>("0.25") == 0.25);
  CHECK(TestHelpers::test_option_tag<option_tag>("1.0") == 1.0);
  CHECK(gp::Tags::TopShellFilterGain::create_from_options(0.25) == 0.25);
  CHECK_THROWS_WITH(TestHelpers::test_option_tag<option_tag>("-0.1"),
                    Catch::Matchers::ContainsSubstring(
                        "Value -0.1 is below the lower bound of 0"));
  CHECK_THROWS_WITH(TestHelpers::test_option_tag<option_tag>("1.5"),
                    Catch::Matchers::ContainsSubstring(
                        "Value 1.5 is above the upper bound of 1"));
}

void test_enforce_algebraic_constraints(
    const gsl::not_null<std::mt19937*> gen) {
  const size_t n = 7;
  PhysicalState state = random_state(gen, n, false);
  for (auto& component : state.conformal_metric) {
    component *= 1.3;
  }
  for (size_t i = 0; i < 3; ++i) {
    state.a_tilde.get(i, i) += 0.2;
  }
  gp::EnforceAlgebraicConstraints::apply(make_not_null(&state.conformal_metric),
                                         make_not_null(&state.a_tilde));
  CHECK_ITERABLE_APPROX(get(determinant(state.conformal_metric)),
                        DataVector(n, 1.0));
  CHECK(max(abs(trace_with_metric(state.conformal_metric, state.a_tilde))) <
        1e-12);
  const PhysicalState projected = state;
  gp::EnforceAlgebraicConstraints::apply(make_not_null(&state.conformal_metric),
                                         make_not_null(&state.a_tilde));
  CHECK_ITERABLE_APPROX(state.a_tilde, projected.a_tilde);
  CHECK_ITERABLE_APPROX(state.conformal_metric, projected.conformal_metric);

  tnsr::ii<DataVector, 3> degenerate{1_st, 0.0};
  tnsr::ii<DataVector, 3> a_tilde{1_st, 0.0};
  CHECK_THROWS_WITH(gp::EnforceAlgebraicConstraints::apply(
                        make_not_null(&degenerate), make_not_null(&a_tilde)),
                    Catch::Matchers::ContainsSubstring(
                        "determinant of the conformal spatial metric is "
                        "non-positive"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Systems.Ccz4.GradientProjection.Filter",
                  "[Unit][Evolution]") {
  MAKE_GENERATOR(gen);
  for (const double gain : {0.0, 0.1, 0.37, 1.0}) {
    test_filter_velocities(make_not_null(&gen), gain, false);
    test_filter_velocities(make_not_null(&gen), gain, true);
  }
  for (const double gain : {0.0, 0.1, 1.0}) {
    test_shell_filter_velocities(make_not_null(&gen), gain);
    test_shell_filter_state(make_not_null(&gen), gain);
  }
  for (const auto region : {helpers::RotScaleTrans::BlockRegion::Inner,
                            helpers::RotScaleTrans::BlockRegion::Transition}) {
    test_rotating_shell_filter_state(make_not_null(&gen), region, 0.7, 0.1);
    test_rotating_shell_filter_state(make_not_null(&gen), region, 1.6, 1.0);
  }
  test_gain_option();
  test_enforce_algebraic_constraints(make_not_null(&gen));
}
