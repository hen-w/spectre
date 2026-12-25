// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/Interval.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/SphericalToCartesianPfaffian.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/FinalizeTimeDerivative.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/MovingMeshTestHelpers.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Framework/Pypp.hpp"
#include "Framework/SetupLocalPythonEnvironment.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/ModalToNodalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackIterator.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;
constexpr const char* module = "GradientProjectionReference";

struct ElementData {
  helpers::Geometry geometry;
  gp::LocalOperators operators;
  helpers::ChartData chart{0};
  gp::Tags::PotentialGradients::type q;
  gp::Tags::PotentialRateTarget::type dt_u;
  gp::Tags::VelocityTarget::type dt_w;
  gp::Tags::GradientTarget::type dt_q;
};

// Random admissible chart fields with q = D u, and random targets, with
// physical conformal factors in `phi_range`.
ElementData make_element(const gsl::not_null<std::mt19937*> gen,
                         helpers::Geometry geometry,
                         const std::array<double, 2>& phi_range = {
                             {0.6, 1.3}}) {
  ElementData result{};
  result.geometry = std::move(geometry);
  result.operators =
      gp::LocalOperators{result.geometry.mesh, result.geometry.inverse_jacobian,
                         result.geometry.det_inverse_jacobian, 2};
  const size_t n = result.geometry.mesh.number_of_grid_points();
  result.chart = helpers::ChartData{n};
  result.q = gp::Tags::PotentialGradients::type{n};
  result.dt_u = gp::Tags::PotentialRateTarget::type{n};
  result.dt_w = gp::Tags::VelocityTarget::type{n};
  result.dt_q = gp::Tags::GradientTarget::type{n};
  gp::Tags::PotentialRateTarget::type u{n};
  for (size_t s = 0; s < n; ++s) {
    const auto state =
        helpers::random_state(gen, 0.3, 0.3, 0.3, {{0.4, 1.5}}, phi_range);
    result.chart.set(s, state.u, state.w);
    gp::set_potentials_at(make_not_null(&u), s, state.u);
    const auto targets = helpers::random_state(gen, 1.0, 1.0, 1.0);
    gp::set_potentials_at(make_not_null(&result.dt_u), s, targets.u);
    gp::set_velocities_at(make_not_null(&result.dt_w), s, targets.w);
    gp::set_gradients_at(make_not_null(&result.dt_q), s, targets.q);
  }
  gp::potential_gradients(make_not_null(&result.q), u, result.geometry.mesh,
                          result.geometry.inverse_jacobian);
  return result;
}

ElementData make_element(const gsl::not_null<std::mt19937*> gen,
                         const bool curved,
                         const std::array<double, 2>& phi_range = {
                             {0.6, 1.3}}) {
  return make_element(gen, helpers::make_geometry({{4, 4, 4}}, curved),
                      phi_range);
}

// An element of a spherical shell with a logarithmic radial map, built as by
// the NonconformingSphericalShells domain creator.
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

// A random element of the shell trial space.
DataVector random_trial_function(const gsl::not_null<std::mt19937*> gen,
                                 const Mesh<3>& mesh) {
  std::normal_distribution<double> dist(0.0, 1.0);
  const size_t radial_size = mesh.extents(0);
  const size_t l_max = mesh.extents(1) - 1;
  const auto& ylm = ylm::get_spherepack_cache(l_max);
  const Matrix& radial_vandermonde =
      Spectral::modal_to_nodal_matrix(mesh.slice_through(0));
  DataVector result{mesh.number_of_grid_points(), 0.0};
  for (size_t k = 0; k < radial_size; ++k) {
    DataVector coefficients{ylm.spectral_size(), 0.0};
    for (ylm::SpherepackIterator iterator(l_max, l_max); iterator; ++iterator) {
      coefficients[iterator()] = dist(*gen);
    }
    const DataVector angular = ylm.spec_to_phys(coefficients);
    for (size_t j = 0; j < angular.size(); ++j) {
      for (size_t i = 0; i < radial_size; ++i) {
        result[i + radial_size * j] += radial_vandermonde(i, k) * angular[j];
      }
    }
  }
  return result;
}

gp::PotentialVector add(const gp::PotentialVector& a,
                        const gp::PotentialVector& b, const double factor) {
  gp::PotentialVector result{};
  for (size_t i = 0; i < result.size(); ++i) {
    gsl::at(result, i) = gsl::at(a, i) + factor * gsl::at(b, i);
  }
  return result;
}

// A smooth, spatially varying damping parameter eta on the element.
Scalar<DataVector> varying_eta(const helpers::Geometry& geometry) {
  return Scalar<DataVector>{
      0.6 + 0.3 * get<0>(geometry.logical) * get<1>(geometry.logical) -
      0.2 * get<2>(geometry.logical)};
}

struct ChartRates {
  gp::Tags::PotentialRateTarget::type u_rate;
  gp::Tags::VelocityTarget::type w_rate;
  gp::Tags::GradientTarget::type fitted_gradient;
};

ChartRates chart_rates(const ElementData& data,
                       const gp::Tags::VelocityTarget::type& dt_w_target,
                       const Scalar<DataVector>& eta, const double f) {
  const size_t n = data.geometry.mesh.number_of_grid_points();
  ChartRates result{gp::Tags::PotentialRateTarget::type{n},
                    gp::Tags::VelocityTarget::type{n},
                    gp::Tags::GradientTarget::type{n}};
  gp::finalized_chart_rates(
      make_not_null(&result.u_rate), make_not_null(&result.w_rate),
      make_not_null(&result.fitted_gradient), data.chart.potentials(),
      data.chart.velocities(), data.q, data.dt_u, dt_w_target, data.dt_q,
      data.geometry.mesh, data.geometry.inverse_jacobian, data.operators, eta,
      f);
  return result;
}

// The velocity target with the volume source -eta b of the b rate.
gp::Tags::VelocityTarget::type with_volume_damping(
    const ElementData& data, const Scalar<DataVector>& eta) {
  gp::Tags::VelocityTarget::type result = data.dt_w;
  for (size_t i = 0; i < 3; ++i) {
    result.get(gp::VelocityIndex::b + i) -= get(eta) * data.chart.b.get(i);
  }
  return result;
}

template <typename VectorExpression>
double max_abs(const VectorExpression& x) {
  return max(abs(DataVector{x}));
}

// dR/dt along the numerical rates, R_u r + L w_t + sum_i E_i D_i r, must
// equal the target rate R_u R + L w_t^* + sum_i E_i q_{i,t}^*: this needs both
// compatibility terms. Also checks Z P = 0 and the mean of the fit. R, L, E_i
// and P are those of the Gamma-driver parameter f.
void test_compatibility(const gsl::not_null<std::mt19937*> gen,
                        const bool curved, const double f,
                        const std::array<double, 2>& phi_range) {
  const ElementData data = make_element(gen, curved, phi_range);
  const size_t n = data.geometry.mesh.number_of_grid_points();
  // The identity holds without the fitted shift damping (eta = 0).
  const auto [u_rate, w_rate, fitted_gradient] =
      chart_rates(data, data.dt_w, Scalar<DataVector>{n, 0.0}, f);
  // The fit fixes the mass-weighted mean of the potential rate.
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    CHECK(data.operators.mean(u_rate.get(a)) ==
          approx(data.operators.mean(data.dt_u.get(a))));
  }
  // The returned gradient of the fit is the ordinary element derivative.
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    const auto derivative =
        partial_derivative(Scalar<DataVector>{u_rate.get(a)},
                           data.geometry.mesh, data.geometry.inverse_jacobian);
    for (size_t i = 0; i < 3; ++i) {
      CHECK_ITERABLE_APPROX(fitted_gradient.get(i, a), derivative.get(i));
    }
  }

  double largest_control_defect = 0.0;
  for (size_t s = 0; s < n; ++s) {
    const auto u = gp::potentials_at(data.chart.potentials(), s);
    const auto w = gp::velocities_at(data.chart.velocities(), s);
    const auto q = gp::gradients_at(data.q, s);
    const auto r = gp::potentials_at(u_rate, s);
    const auto w_t = gp::velocities_at(w_rate, s);
    const auto d_r = gp::gradients_at(fitted_gradient, s);
    const auto w_target = gp::velocities_at(data.dt_w, s);
    const auto q_target = gp::gradients_at(data.dt_q, s);
    const gp::LogMetricChart chart{
        gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
    const auto rhs = gp::potential_rhs(chart, u, w, q, f);
    const auto numerical_rate =
        add(add(gp::potential_rhs_potential_derivative(chart, u, w, q, r),
                gp::potential_rhs(chart, u, w_t, gp::GradientVector{}, f), 1.0),
            gp::potential_rhs(chart, u, gp::VelocityVector{}, d_r, f), 1.0);
    const auto target_rate = add(
        add(gp::potential_rhs_potential_derivative(chart, u, w, q, rhs),
            gp::potential_rhs(chart, u, w_target, gp::GradientVector{}, f),
            1.0),
        gp::potential_rhs(chart, u, gp::VelocityVector{}, q_target, f), 1.0);
    double scale = 1.0;
    for (const double x : target_rate) {
      scale = std::max(scale, std::abs(x));
    }
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      CHECK(gsl::at(numerical_rate, a) ==
            approx(gsl::at(target_rate, a)).scale(scale).epsilon(1e-11));
    }
    // Z P = 0: the target rate of GammaHat - b is preserved.
    for (size_t i = 0; i < 3; ++i) {
      CHECK(gsl::at(w_t, gp::VelocityIndex::gamma_hat + i) -
                gsl::at(w_t, gp::VelocityIndex::b + i) ==
            approx(gsl::at(w_target, gp::VelocityIndex::gamma_hat + i) -
                   gsl::at(w_target, gp::VelocityIndex::b + i)));
    }
    // Control: without R_u (R - r) the identity fails.
    const auto missing = gp::apply_rhs_inverse(
        u[gp::PotentialIndex::lapse], u[gp::PotentialIndex::conformal_factor],
        gp::potential_rhs_potential_derivative(chart, u, w, q,
                                               add(rhs, r, -1.0)),
        f);
    gp::VelocityVector w_t_control = w_t;
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      gsl::at(w_t_control, a) -= gsl::at(missing, a);
    }
    const auto control_rate = add(
        add(gp::potential_rhs_potential_derivative(chart, u, w, q, r),
            gp::potential_rhs(chart, u, w_t_control, gp::GradientVector{}, f),
            1.0),
        gp::potential_rhs(chart, u, gp::VelocityVector{}, d_r, f), 1.0);
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      largest_control_defect = std::max(
          largest_control_defect,
          std::abs(gsl::at(control_rate, a) - gsl::at(target_rate, a)) / scale);
    }
  }
  CHECK(largest_control_defect > 1e-4);
}

// When the gradient targets are the element gradients of a field with the
// prescribed mean, the fit reproduces that field and the defect vanishes.
void test_representable_targets(const gsl::not_null<std::mt19937*> gen,
                                const double f) {
  ElementData data = make_element(gen, true);
  const size_t n = data.geometry.mesh.number_of_grid_points();
  gp::Tags::PotentialRateTarget::type exact{n};
  for (size_t s = 0; s < n; ++s) {
    gp::set_potentials_at(make_not_null(&exact), s,
                          helpers::random_state(gen, 1.0, 1.0, 1.0).u);
  }
  gp::potential_gradients(make_not_null(&data.dt_q), exact, data.geometry.mesh,
                          data.geometry.inverse_jacobian);
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    data.dt_u.get(a) = exact.get(a);
  }
  const auto [u_rate, w_rate, fitted_gradient] =
      chart_rates(data, data.dt_w, Scalar<DataVector>{n, 0.0}, f);
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    CHECK_ITERABLE_CUSTOM_APPROX(u_rate.get(a), exact.get(a),
                                 Approx::custom().epsilon(1e-10).scale(1.0));
  }
  for (size_t s = 0; s < n; ++s) {
    const auto u = gp::potentials_at(data.chart.potentials(), s);
    const auto w = gp::velocities_at(data.chart.velocities(), s);
    const auto q = gp::gradients_at(data.q, s);
    const gp::LogMetricChart chart{
        gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
    const auto expected = gp::apply_rhs_inverse(
        u[gp::PotentialIndex::lapse], u[gp::PotentialIndex::conformal_factor],
        gp::potential_rhs_potential_derivative(
            chart, u, w, q,
            add(gp::potential_rhs(chart, u, w, q, f),
                gp::potentials_at(exact, s), -1.0)),
        f);
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      CHECK(w_rate.get(a)[s] ==
            approx(data.dt_w.get(a)[s] + gsl::at(expected, a))
                .epsilon(1e-9)
                .scale(1.0));
    }
  }
}

// The physical rates of the production mutator, with the configured
// Gamma-driver parameter Ccz4::fd::System::f and its eta argument: g_t =
// T_H r_H (SciPy Frechet derivative), the algebraic-constraint tangency, A_t
// from an independent complex step, and the direct copies.
void test_physical_rates(const gsl::not_null<std::mt19937*> gen,
                         const bool damped) {
  const ElementData data = make_element(gen, true);
  const size_t n = data.geometry.mesh.number_of_grid_points();
  const Scalar<DataVector> eta =
      damped ? varying_eta(data.geometry) : Scalar<DataVector>{n, 0.0};
  tnsr::ii<DataVector, 3> dt_g{n};
  Scalar<DataVector> dt_phi{n};
  tnsr::ii<DataVector, 3> dt_a_tilde{n};
  Scalar<DataVector> dt_k{n};
  Scalar<DataVector> dt_theta{n};
  tnsr::I<DataVector, 3> dt_gamma_hat{n};
  Scalar<DataVector> dt_lapse{n};
  tnsr::I<DataVector, 3> dt_shift{n};
  tnsr::I<DataVector, 3> dt_b{n};
  const auto& chart_data = data.chart;
  gp::FinalizeTimeDerivative::apply(
      make_not_null(&dt_g), make_not_null(&dt_phi), make_not_null(&dt_a_tilde),
      make_not_null(&dt_k), make_not_null(&dt_theta),
      make_not_null(&dt_gamma_hat), make_not_null(&dt_lapse),
      make_not_null(&dt_shift), make_not_null(&dt_b),
      chart_data.conformal_metric, chart_data.conformal_factor,
      chart_data.a_tilde, chart_data.trace_extrinsic_curvature,
      chart_data.theta, chart_data.gamma_hat, chart_data.lapse,
      chart_data.shift, chart_data.b, data.q, data.dt_u, data.dt_w, data.dt_q,
      data.geometry.mesh, data.geometry.inverse_jacobian, data.operators, eta);
  // The chart rates of the exact chart fields; the mutator recomputes H and
  // a from the physical fields, which agree to rounding.
  const auto [u_rate, w_rate, fitted_gradient] =
      chart_rates(data, data.dt_w, eta, ::Ccz4::fd::System::f);
  const auto custom = Approx::custom().epsilon(1e-11).scale(1.0);
  // The b rates of the mutator carry the fitted shift damping of eta: they
  // match the chart rates of eta at every point and, when damped, differ from
  // those of eta = 0.
  for (size_t i = 0; i < 3; ++i) {
    CHECK_ITERABLE_CUSTOM_APPROX(dt_b.get(i),
                                 w_rate.get(gp::VelocityIndex::b + i), custom);
    CHECK_ITERABLE_CUSTOM_APPROX(dt_gamma_hat.get(i),
                                 w_rate.get(gp::VelocityIndex::gamma_hat + i),
                                 custom);
  }
  if (damped) {
    const ChartRates without_correction = chart_rates(
        data, data.dt_w, Scalar<DataVector>{n, 0.0}, ::Ccz4::fd::System::f);
    CHECK(max_abs(dt_b.get(0) -
                  without_correction.w_rate.get(gp::VelocityIndex::b)) >
          0.1);
  }
  for (size_t s = 0; s < n; s += 5) {
    const auto u = gp::potentials_at(chart_data.potentials(), s);
    const auto w = gp::velocities_at(chart_data.velocities(), s);
    const auto r = gp::potentials_at(u_rate, s);
    const auto w_t = gp::velocities_at(w_rate, s);
    const gp::Matrix3 h = gp::stf_decode(&u[gp::PotentialIndex::log_metric]);
    const gp::Matrix3 r_h = gp::stf_decode(&r[gp::PotentialIndex::log_metric]);
    const DataVector expected_dt_g = pypp::call<DataVector>(
        module, "tangent", helpers::flatten(h), helpers::flatten(r_h));
    DataVector h5{5};
    DataVector rh5{5};
    DataVector a5{5};
    DataVector at5{5};
    for (size_t c = 0; c < 5; ++c) {
      h5[c] = u[c];
      rh5[c] = r[c];
      a5[c] = w[c];
      at5[c] = w_t[c];
    }
    const DataVector expected_dt_a_tilde = pypp::call<DataVector>(
        module, "a_tilde_time_derivative", h5, rh5, a5, at5);
    gp::Matrix3 metric_rate{};
    gp::Matrix3 a_tilde_rate{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        metric_rate(i, j) = dt_g.get(i, j)[s];
        a_tilde_rate(i, j) = dt_a_tilde.get(i, j)[s];
        CHECK(dt_g.get(i, j)[s] ==
              approx(expected_dt_g[3 * i + j]).epsilon(1e-11).scale(1.0));
        CHECK(dt_a_tilde.get(i, j)[s] ==
              approx(expected_dt_a_tilde[3 * i + j]).epsilon(1e-11).scale(1.0));
      }
    }
    const gp::LogMetricChart chart{h};
    const gp::Matrix3 inverse_metric = chart.inverse_metric();
    const gp::Matrix3 a_tilde =
        0.5 * chart.tangent(gp::stf_decode(&w[gp::VelocityIndex::a]));
    // tr(g^{-1} g_t) = 0 and tr(g^{-1} A_t) = tr(g^{-1} g_t g^{-1} A).
    const gp::Matrix3 g_inv_g_t = inverse_metric * metric_rate;
    CHECK(std::abs(g_inv_g_t(0, 0) + g_inv_g_t(1, 1) + g_inv_g_t(2, 2)) <
          1e-11 * (1.0 + helpers::max_abs(g_inv_g_t)));
    const gp::Matrix3 lhs = inverse_metric * a_tilde_rate;
    const gp::Matrix3 rhs = g_inv_g_t * inverse_metric * a_tilde;
    CHECK(lhs(0, 0) + lhs(1, 1) + lhs(2, 2) ==
          approx(rhs(0, 0) + rhs(1, 1) + rhs(2, 2))
              .epsilon(1e-11)
              .scale(1.0 + helpers::max_abs(lhs)));
    // The fitted conformal-factor rate is the physical rate itself.
    CHECK(get(dt_phi)[s] ==
          approx(r[gp::PotentialIndex::conformal_factor]).epsilon(1e-11));
    CHECK(get(dt_lapse)[s] ==
          approx(r[gp::PotentialIndex::lapse]).epsilon(1e-11));
    CHECK(get(dt_k)[s] ==
          approx(w_t[gp::VelocityIndex::trace_extrinsic_curvature])
              .epsilon(1e-11)
              .scale(1.0));
    CHECK(get(dt_theta)[s] ==
          approx(w_t[gp::VelocityIndex::theta]).epsilon(1e-11).scale(1.0));
    for (size_t i = 0; i < 3; ++i) {
      CHECK(dt_shift.get(i)[s] ==
            approx(gsl::at(r, gp::PotentialIndex::shift + i)).epsilon(1e-11));
    }
  }
}

// The fitted shift damping. With the volume source -eta b in the b rows of
// the velocity target, the finalized chart rates differ from the undamped
// rates (eta = 0, no volume source) only in the b rows, by -eta r_beta / f
// with r_beta the complete fitted shift rate including its prescribed mean;
// the potential rates, fitted gradients and all other velocity rates are
// unchanged. The data distinguish r_beta from f b, from its mean-free part and
// from the pointwise shift target, and b from GammaHat.
void test_fitted_shift_damping(const gsl::not_null<std::mt19937*> gen,
                               const bool curved, const double f) {
  ElementData data = make_element(gen, curved);
  const size_t n = data.geometry.mesh.number_of_grid_points();
  // A prescribed mean of the shift rate.
  for (size_t i = 0; i < 3; ++i) {
    data.dt_u.get(gp::PotentialIndex::shift + i) +=
        1.5 + 0.3 * static_cast<double>(i);
  }
  const ChartRates undamped =
      chart_rates(data, data.dt_w, Scalar<DataVector>{n, 0.0}, f);
  for (size_t i = 0; i < 3; ++i) {
    const DataVector& r_beta =
        undamped.u_rate.get(gp::PotentialIndex::shift + i);
    const DataVector& b = data.chart.b.get(i);
    CHECK(max_abs(b - data.chart.gamma_hat.get(i)) > 0.1);
    CHECK(max_abs(r_beta - f * b) > 0.1);
    CHECK(std::abs(data.operators.mean(r_beta)) > 0.5);
  }

  for (const size_t eta_case : {0_st, 1_st, 2_st}) {
    CAPTURE(eta_case);
    const Scalar<DataVector> eta =
        eta_case == 0 ? Scalar<DataVector>{n, 0.0}
                      : (eta_case == 1 ? Scalar<DataVector>{n, 0.7}
                                       : varying_eta(data.geometry));
    const ChartRates damped =
        chart_rates(data, with_volume_damping(data, eta), eta, f);
    CHECK(damped.u_rate == undamped.u_rate);
    CHECK(damped.fitted_gradient == undamped.fitted_gradient);
    for (size_t a = 0; a < gp::VelocityIndex::b; ++a) {
      CHECK(damped.w_rate.get(a) == undamped.w_rate.get(a));
    }
    for (size_t i = 0; i < 3; ++i) {
      const DataVector& r_beta =
          undamped.u_rate.get(gp::PotentialIndex::shift + i);
      const DataVector difference =
          damped.w_rate.get(gp::VelocityIndex::b + i) -
          undamped.w_rate.get(gp::VelocityIndex::b + i);
      const DataVector expected = -get(eta) * r_beta / f;
      CHECK_ITERABLE_CUSTOM_APPROX(difference, expected,
                                   Approx::custom().epsilon(1e-13).scale(1.0));
      if (eta_case != 0) {
        // Controls: the mean-free part of the fit, the pointwise shift target
        // and the unreplaced volume source -eta b all give different rates.
        const DataVector mean_free = r_beta - data.operators.mean(r_beta);
        CHECK(max_abs(difference + get(eta) * mean_free / f) > 0.1);
        CHECK(max_abs(difference +
                      get(eta) * data.dt_u.get(gp::PotentialIndex::shift + i) /
                          f) > 0.1);
        CHECK(max_abs(difference + get(eta) * data.chart.b.get(i)) > 0.1);
      }
    }
  }
}

// Two limits of the fitted shift damping with nonzero b and a spatially
// varying eta: a stationary fitted shift rate (r_beta = 0) cancels the volume
// source -eta b exactly, and the continuum-compatible fitted rate
// r_beta = f b leaves the volume source unchanged.
void test_shift_damping_limits(const gsl::not_null<std::mt19937*> gen,
                               const bool curved, const double f) {
  ElementData data = make_element(gen, curved);
  const size_t n = data.geometry.mesh.number_of_grid_points();
  const Scalar<DataVector> eta = varying_eta(data.geometry);
  const Scalar<DataVector> zero_eta{n, 0.0};

  // Stationary: zero shift-rate targets and mean.
  for (size_t i = 0; i < 3; ++i) {
    data.dt_u.get(gp::PotentialIndex::shift + i) = 0.0;
    for (size_t j = 0; j < 3; ++j) {
      data.dt_q.get(j, gp::PotentialIndex::shift + i) = 0.0;
    }
  }
  {
    const ChartRates undamped = chart_rates(data, data.dt_w, zero_eta, f);
    const ChartRates damped =
        chart_rates(data, with_volume_damping(data, eta), eta, f);
    for (size_t i = 0; i < 3; ++i) {
      CHECK(max_abs(damped.u_rate.get(gp::PotentialIndex::shift + i)) == 0.0);
      CHECK(max_abs(data.chart.b.get(i)) > 0.1);
      CHECK_ITERABLE_CUSTOM_APPROX(
          damped.w_rate.get(gp::VelocityIndex::b + i),
          undamped.w_rate.get(gp::VelocityIndex::b + i),
          Approx::custom().epsilon(1e-13).scale(1.0));
    }
  }

  // Continuum compatible: the shift-rate targets are the element gradients
  // and mean of f b, which the fit reproduces.
  gp::Tags::PotentialRateTarget::type compatible{n, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    compatible.get(gp::PotentialIndex::shift + i) = f * data.chart.b.get(i);
  }
  gp::Tags::GradientTarget::type compatible_gradient{n};
  gp::potential_gradients(make_not_null(&compatible_gradient), compatible,
                          data.geometry.mesh, data.geometry.inverse_jacobian);
  for (size_t i = 0; i < 3; ++i) {
    data.dt_u.get(gp::PotentialIndex::shift + i) =
        compatible.get(gp::PotentialIndex::shift + i);
    for (size_t j = 0; j < 3; ++j) {
      data.dt_q.get(j, gp::PotentialIndex::shift + i) =
          compatible_gradient.get(j, gp::PotentialIndex::shift + i);
    }
  }
  {
    const ChartRates undamped = chart_rates(data, data.dt_w, zero_eta, f);
    const ChartRates damped =
        chart_rates(data, with_volume_damping(data, eta), eta, f);
    for (size_t i = 0; i < 3; ++i) {
      CHECK_ITERABLE_CUSTOM_APPROX(
          damped.u_rate.get(gp::PotentialIndex::shift + i),
          compatible.get(gp::PotentialIndex::shift + i),
          Approx::custom().epsilon(1e-10).scale(1.0));
      const DataVector unchanged_source =
          undamped.w_rate.get(gp::VelocityIndex::b + i) -
          get(eta) * data.chart.b.get(i);
      CHECK_ITERABLE_CUSTOM_APPROX(damped.w_rate.get(gp::VelocityIndex::b + i),
                                   unchanged_source,
                                   Approx::custom().epsilon(1e-9).scale(1.0));
    }
  }
}

// The finalized chart rates on a spherical-harmonic shell with a nonlinear
// radial map and a random admissible nonlinear state: the mean rule for
// inconsistent targets, exact recovery of consistent targets, and the
// compatibility correction of a derivative-kernel change of the provisional
// rate, which is copied into the fitted rate without changing its gradient.
void test_shell(const gsl::not_null<std::mt19937*> gen, const double f) {
  ElementData data = make_element(gen, make_shell_geometry(4, 3));
  const Mesh<3>& mesh = data.geometry.mesh;
  const size_t n = mesh.number_of_grid_points();
  const Scalar<DataVector> zero_eta{n, 0.0};
  REQUIRE(data.operators.is_spherical_shell());

  const ChartRates rates = chart_rates(data, data.dt_w, zero_eta, f);
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    CHECK(data.operators.mean(rates.u_rate.get(a)) ==
          approx(data.operators.mean(data.dt_u.get(a)))
              .scale(max_abs(data.dt_u.get(a))));
    const auto derivative =
        partial_derivative(Scalar<DataVector>{rates.u_rate.get(a)}, mesh,
                           data.geometry.inverse_jacobian);
    for (size_t i = 0; i < 3; ++i) {
      CHECK_ITERABLE_APPROX(rates.fitted_gradient.get(i, a), derivative.get(i));
    }
  }

  // A derivative-kernel change of every provisional rate.
  const Matrix kernel = data.operators.derivative_kernel();
  std::normal_distribution<double> dist(0.0, 1.0);
  ElementData perturbed = data;
  gp::Tags::PotentialRateTarget::type change{n, 0.0};
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    for (size_t k = 0; k < kernel.columns(); ++k) {
      const double coefficient = dist(*gen);
      for (size_t s = 0; s < n; ++s) {
        change.get(a)[s] += coefficient * kernel(s, k);
      }
    }
    perturbed.dt_u.get(a) += change.get(a);
  }
  const ChartRates perturbed_rates =
      chart_rates(perturbed, perturbed.dt_w, zero_eta, f);
  double largest_w_change = 0.0;
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    const double scale = max_abs(rates.u_rate.get(a)) + max_abs(change.get(a));
    CHECK_ITERABLE_CUSTOM_APPROX(
        DataVector{perturbed_rates.u_rate.get(a) - rates.u_rate.get(a)},
        change.get(a), Approx::custom().epsilon(1e-12).scale(scale));
    for (size_t i = 0; i < 3; ++i) {
      CHECK(max_abs(perturbed_rates.fitted_gradient.get(i, a) -
                    rates.fitted_gradient.get(i, a)) <
            1e-10 * (1.0 + max_abs(rates.fitted_gradient.get(i, a))));
    }
  }
  for (size_t s = 0; s < n; ++s) {
    const auto u = gp::potentials_at(data.chart.potentials(), s);
    const auto w = gp::velocities_at(data.chart.velocities(), s);
    const auto q = gp::gradients_at(data.q, s);
    const gp::LogMetricChart chart{
        gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
    const auto rate_change = add(gp::potentials_at(perturbed_rates.u_rate, s),
                                 gp::potentials_at(rates.u_rate, s), -1.0);
    gp::GradientVector gradient_change{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        gsl::at(gsl::at(gradient_change, i), a) =
            rates.fitted_gradient.get(i, a)[s] -
            perturbed_rates.fitted_gradient.get(i, a)[s];
      }
    }
    const auto expected = gp::apply_rhs_inverse(
        u[gp::PotentialIndex::lapse], u[gp::PotentialIndex::conformal_factor],
        add(gp::potential_rhs(chart, u, gp::VelocityVector{}, gradient_change,
                              f),
            gp::potential_rhs_potential_derivative(chart, u, w, q, rate_change),
            -1.0),
        f);
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      const double w_change =
          perturbed_rates.w_rate.get(a)[s] - rates.w_rate.get(a)[s];
      largest_w_change = std::max(largest_w_change, std::abs(w_change));
      CHECK(w_change == approx(gsl::at(expected, a))
                            .epsilon(1e-10)
                            .scale(1.0 + std::abs(rates.w_rate.get(a)[s])));
    }
  }
  CHECK(largest_w_change > 0.1);

  // Consistent targets are recovered.
  gp::Tags::PotentialRateTarget::type exact{n};
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    exact.get(a) = random_trial_function(gen, mesh);
  }
  gp::potential_gradients(make_not_null(&data.dt_q), exact, mesh,
                          data.geometry.inverse_jacobian);
  data.dt_u = exact;
  const ChartRates consistent = chart_rates(data, data.dt_w, zero_eta, f);
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    CHECK_ITERABLE_CUSTOM_APPROX(
        consistent.u_rate.get(a), exact.get(a),
        Approx::custom().epsilon(1e-11).scale(max_abs(exact.get(a))));
  }
}

// The finalized chart rates on a moving mesh, for a rigid (similarity) and a
// non-uniform (transition, with translation taper) stage of a curved
// tensor-product element and a round shell, with the stage geometry built
// from the reference (grid) operators:
// - the fitted rate is the fit, with operators built for the physical stage
//   geometry, of Q* - g with g = (dt D_i) u, completed from U* in the
//   derivative kernel (the mean on tensor elements);
// - the gradient rate is q_t = D r + g with the physical derivative;
// - the fit is orthogonal: sum_i <D_i s, q_t,i - Q*_i>_M = 0 for random trial
//   functions s and for the filtered stage potentials (u, projected on shells),
//   the energy pairing of the first-order block;
// - the grid-time rate of R along the fitted rates equals
//   R_u U_0 + L W* + sum_i E_i Q*_i with U_0 = R + v^i q_i (before the
//   damping), and Z P = 0;
// - the fitted shift damping with a spatially varying eta changes only the
//   b rows, by -eta (r_beta - v^k q_beta,k) / f (with the volume source
//   -eta b in the target), which differs from the static -eta r_beta / f.
void test_moving(const gsl::not_null<std::mt19937*> gen, const double f) {
  CAPTURE(f);
  const auto functions = helpers::moving_functions_of_time();
  for (const bool shell : {false, true}) {
    CAPTURE(shell);
    const helpers::ReferenceGeometry reference =
        shell ? helpers::shell_element() : helpers::curved_element();
    const gp::LocalOperators reference_operators =
        helpers::reference_operators(reference);
    // The rigid map, the transition with a tapered translation (not
    // separable) and the concentric transition (separable on the shell).
    for (const auto& [region, translation] :
         {std::pair{helpers::RotScaleTrans::BlockRegion::Inner, false},
          std::pair{helpers::RotScaleTrans::BlockRegion::Transition, true},
          std::pair{helpers::RotScaleTrans::BlockRegion::Transition, false}}) {
      CAPTURE(static_cast<int>(region));
      CAPTURE(translation);
      const auto map = helpers::moving_map(region, translation);
      const double time = 1.3;
      const auto quantities =
          helpers::stage_quantities(reference, *map, time, functions);
      gp::StageGeometry stage{};
      helpers::update(make_not_null(&stage), reference_operators, reference,
                      *map, time, functions);
      // The concentric shell uses the separable fit; the independent
      // reference below is the dense fit in the physical geometry.
      using Kind = gp::StageGeometry::Kind;
      CHECK(stage.kind() ==
            (region == helpers::RotScaleTrans::BlockRegion::Inner
                 ? Kind::Similarity
                 : (shell and not translation ? Kind::ConcentricShell
                                              : Kind::General)));
      CHECK(stage.similarity_jacobian().has_value() ==
            (stage.kind() == Kind::Similarity));
      if (stage.uses_current_operators()) {
        CHECK(
            stage.filter_operators(reference_operators).separable_shell_fit() ==
            (stage.kind() == Kind::ConcentricShell));
      }
      // The element data in the physical stage geometry (with the physical
      // operators, used only as the independent reference).
      helpers::Geometry physical{};
      physical.mesh = reference.mesh;
      physical.logical = logical_coordinates(reference.mesh);
      physical.inverse_jacobian = quantities.inverse_jacobian;
      physical.det_inverse_jacobian = quantities.det_inverse_jacobian;
      const ElementData data = make_element(gen, physical);
      const size_t n = reference.mesh.number_of_grid_points();
      const auto& velocity = *quantities.mesh_velocity;

      const auto rates = [&](const gp::Tags::VelocityTarget::type& w_target,
                             const Scalar<DataVector>& eta) {
        ChartRates result{gp::Tags::PotentialRateTarget::type{n},
                          gp::Tags::VelocityTarget::type{n},
                          gp::Tags::GradientTarget::type{n}};
        gp::finalized_chart_rates(
            make_not_null(&result.u_rate), make_not_null(&result.w_rate),
            make_not_null(&result.fitted_gradient), data.chart.potentials(),
            gp::log_metric_charts(data.chart.potentials()),
            data.chart.velocities(), data.q, data.dt_u, w_target, data.dt_q,
            reference.mesh, quantities.inverse_jacobian, reference_operators,
            eta, f, stage);
        return result;
      };
      const auto [u_rate, w_rate, gradient_rate] =
          rates(data.dt_w, Scalar<DataVector>{n, 0.0});

      // The geometric rate and the independent physical fit.
      gp::Tags::GradientTarget::type geometric{};
      stage.geometric_gradient_rate(make_not_null(&geometric), data.q);
      double geometric_size = 0.0;
      gp::Tags::GradientTarget::type fit_targets{n};
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          fit_targets.get(i, a) = data.dt_q.get(i, a) - geometric.get(i, a);
          geometric_size =
              std::max(geometric_size, max(abs(geometric.get(i, a))));
        }
      }
      CHECK(geometric_size > 1.0e-3);
      std::array<std::array<const DataVector*, gp::number_of_potentials>, 3>
          targets{};
      std::array<const DataVector*, gp::number_of_potentials> provisional{};
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        gsl::at(provisional, a) = &data.dt_u.get(a);
        for (size_t i = 0; i < 3; ++i) {
          gsl::at(gsl::at(targets, i), a) = &fit_targets.get(i, a);
        }
      }
      std::array<DataVector, gp::number_of_potentials> expected_rate{};
      data.operators.fit_from_provisional(make_not_null(&expected_rate),
                                          targets, provisional);
      double rate_scale = 1.0;
      for (const auto& component : expected_rate) {
        rate_scale = std::max(rate_scale, max(abs(component)));
      }
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        CHECK_ITERABLE_CUSTOM_APPROX(
            u_rate.get(a), gsl::at(expected_rate, a),
            Approx::custom().epsilon(1.0e-10).scale(rate_scale));
      }
      // q_t = D r + g.
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        const auto derivative =
            partial_derivative(Scalar<DataVector>{u_rate.get(a)},
                               reference.mesh, quantities.inverse_jacobian);
        for (size_t i = 0; i < 3; ++i) {
          CHECK_ITERABLE_APPROX(
              gradient_rate.get(i, a),
              DataVector{derivative.get(i) + geometric.get(i, a)});
        }
      }
      // Orthogonality of the fit residual to the trial gradients, with a
      // random trial function and with the potentials (energy pairing).
      const DataVector& mass = data.operators.mass();
      const auto pairing = [&](const DataVector& trial, const size_t a) {
        const auto d_trial =
            partial_derivative(Scalar<DataVector>{trial}, reference.mesh,
                               quantities.inverse_jacobian);
        double result = 0.0;
        double size = 0.0;
        for (size_t i = 0; i < 3; ++i) {
          result += sum(mass * d_trial.get(i) *
                        (gradient_rate.get(i, a) - data.dt_q.get(i, a)));
          size += sum(mass * abs(d_trial.get(i) * data.dt_q.get(i, a)));
        }
        return std::pair{result, size};
      };
      std::uniform_real_distribution<double> dist(-1.0, 1.0);
      // The stage potentials as trial functions: on a shell the filtered
      // (angularly projected) potentials, which lie in the trial space.
      std::array<DataVector, gp::number_of_potentials> potentials{};
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        gsl::at(potentials, a) = DataVector{n};
        for (size_t s = 0; s < n; ++s) {
          gsl::at(potentials, a)[s] =
              gp::potentials_at(data.chart.potentials(), s)[a];
        }
      }
      if (shell) {
        data.operators.apply_shell_angular_projection(
            {{&potentials[0], &potentials[1], &potentials[2], &potentials[3],
              &potentials[4], &potentials[5], &potentials[6], &potentials[7],
              &potentials[8], &potentials[9]}});
      }
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        CAPTURE(a);
        DataVector trial{n};
        if (shell) {
          trial = random_trial_function(gen, reference.mesh);
        } else {
          for (double& value : trial) {
            value = dist(*gen);
          }
        }
        const auto [random_pairing, random_size] = pairing(trial, a);
        CHECK(std::abs(random_pairing) < 1.0e-10 * (1.0 + random_size));
        const auto [energy_pairing, energy_size] =
            pairing(gsl::at(potentials, a), a);
        CHECK(std::abs(energy_pairing) < 1.0e-10 * (1.0 + energy_size));
      }
      // The kernel completion from the provisional rate.
      if (shell) {
        const Matrix kernel = data.operators.derivative_kernel();
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          for (size_t k = 0; k < kernel.columns(); ++k) {
            double projection = 0.0;
            double size = 0.0;
            for (size_t s = 0; s < n; ++s) {
              projection += mass[s] * kernel(s, k) *
                            (u_rate.get(a)[s] - data.dt_u.get(a)[s]);
              size += mass[s] * std::abs(kernel(s, k) * data.dt_u.get(a)[s]);
            }
            CHECK(std::abs(projection) < 1.0e-10 * (1.0 + size));
          }
        }
      } else {
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          CHECK(data.operators.mean(u_rate.get(a)) ==
                approx(data.operators.mean(data.dt_u.get(a))));
        }
      }
      // The grid-time compatibility before the damping.
      for (size_t s = 0; s < n; ++s) {
        const auto u = gp::potentials_at(data.chart.potentials(), s);
        const auto w = gp::velocities_at(data.chart.velocities(), s);
        const auto q = gp::gradients_at(data.q, s);
        const auto r = gp::potentials_at(u_rate, s);
        const auto w_t = gp::velocities_at(w_rate, s);
        const auto q_t = gp::gradients_at(gradient_rate, s);
        const auto w_target = gp::velocities_at(data.dt_w, s);
        const auto q_target = gp::gradients_at(data.dt_q, s);
        const gp::LogMetricChart chart{
            gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
        gp::PotentialVector provisional_rate =
            gp::potential_rhs(chart, u, w, q, f);
        for (size_t i = 0; i < 3; ++i) {
          provisional_rate =
              add(provisional_rate, gsl::at(q, i), velocity.get(i)[s]);
        }
        const auto numerical_rate = add(
            add(gp::potential_rhs_potential_derivative(chart, u, w, q, r),
                gp::potential_rhs(chart, u, w_t, gp::GradientVector{}, f), 1.0),
            gp::potential_rhs(chart, u, gp::VelocityVector{}, q_t, f), 1.0);
        const auto target_rate = add(
            add(gp::potential_rhs_potential_derivative(chart, u, w, q,
                                                       provisional_rate),
                gp::potential_rhs(chart, u, w_target, gp::GradientVector{}, f),
                1.0),
            gp::potential_rhs(chart, u, gp::VelocityVector{}, q_target, f),
            1.0);
        double scale = 1.0;
        for (const double x : target_rate) {
          scale = std::max(scale, std::abs(x));
        }
        for (size_t a = 0; a < gp::number_of_potentials; ++a) {
          CHECK(gsl::at(numerical_rate, a) ==
                approx(gsl::at(target_rate, a)).scale(scale).epsilon(1e-11));
        }
        for (size_t i = 0; i < 3; ++i) {
          CHECK(gsl::at(w_t, gp::VelocityIndex::gamma_hat + i) -
                    gsl::at(w_t, gp::VelocityIndex::b + i) ==
                approx(gsl::at(w_target, gp::VelocityIndex::gamma_hat + i) -
                       gsl::at(w_target, gp::VelocityIndex::b + i)));
        }
      }
      // The fitted shift damping with the inertial part of the shift rate.
      const Scalar<DataVector> eta = varying_eta(physical);
      const auto damped = rates(with_volume_damping(data, eta), eta);
      CHECK(damped.u_rate == u_rate);
      CHECK(damped.fitted_gradient == gradient_rate);
      double moving_term = 0.0;
      for (size_t c = 0; c < gp::number_of_velocities; ++c) {
        if (c >= gp::VelocityIndex::b) {
          const size_t i = c - gp::VelocityIndex::b;
          DataVector inertial_shift_rate =
              u_rate.get(gp::PotentialIndex::shift + i);
          for (size_t k = 0; k < 3; ++k) {
            inertial_shift_rate -=
                velocity.get(k) * data.q.get(k, gp::PotentialIndex::shift + i);
          }
          moving_term = std::max(
              moving_term, max(abs(get(eta) *
                                   (inertial_shift_rate -
                                    u_rate.get(gp::PotentialIndex::shift + i)) /
                                   f)));
          CHECK_ITERABLE_APPROX(
              damped.w_rate.get(c),
              DataVector{w_rate.get(c) - get(eta) * inertial_shift_rate / f});
        } else {
          CHECK_ITERABLE_APPROX(damped.w_rate.get(c), w_rate.get(c));
        }
      }
      CHECK(moving_term > 1.0e-3);
    }
  }
}

// The overload taking the charts of u computed ahead (as ComputeVolumeTargets
// keeps them for FinalizeTimeDerivative) gives identical rates.
void test_precomputed_charts(const gsl::not_null<std::mt19937*> gen) {
  const ElementData data = make_element(gen, true);
  const size_t n = data.geometry.mesh.number_of_grid_points();
  const Scalar<DataVector> eta = varying_eta(data.geometry);
  const double f = 0.5;
  const ChartRates expected = chart_rates(data, data.dt_w, eta, f);
  const gp::PotentialFields u = data.chart.potentials();
  ChartRates rates{gp::Tags::PotentialRateTarget::type{n},
                   gp::Tags::VelocityTarget::type{n},
                   gp::Tags::GradientTarget::type{n}};
  gp::finalized_chart_rates(
      make_not_null(&rates.u_rate), make_not_null(&rates.w_rate),
      make_not_null(&rates.fitted_gradient), u, gp::log_metric_charts(u),
      data.chart.velocities(), data.q, data.dt_u, data.dt_w, data.dt_q,
      data.geometry.mesh, data.geometry.inverse_jacobian, data.operators, eta,
      f);
  CHECK(rates.u_rate == expected.u_rate);
  CHECK(rates.w_rate == expected.w_rate);
  CHECK(rates.fitted_gradient == expected.fitted_gradient);
}
}  // namespace

// [[TimeOut, 20]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.FinalizeTimeDerivative",
    "[Unit][Evolution]") {
  pypp::SetupLocalPythonEnvironment local_python_env(
      "Evolution/Systems/Ccz4/GradientProjection/");
  MAKE_GENERATOR(gen);
  for (const double f : {1.0, 0.5, 1.25}) {
    CAPTURE(f);
    test_compatibility(make_not_null(&gen), false, f, {{0.6, 1.3}});
    test_compatibility(make_not_null(&gen), true, f, {{0.6, 1.3}});
    // Small conformal factors exercise the 1 / phi of P.
    test_compatibility(make_not_null(&gen), true, f, {{0.03, 0.1}});
    test_representable_targets(make_not_null(&gen), f);
    for (const bool curved : {false, true}) {
      CAPTURE(curved);
      test_fitted_shift_damping(make_not_null(&gen), curved, f);
      test_shift_damping_limits(make_not_null(&gen), curved, f);
    }
  }
  for (const double f : {1.0, 0.5}) {
    CAPTURE(f);
    test_shell(make_not_null(&gen), f);
  }
  test_physical_rates(make_not_null(&gen), false);
  test_physical_rates(make_not_null(&gen), true);
  test_precomputed_charts(make_not_null(&gen));
  for (const double f : {1.0, 0.5}) {
    test_moving(make_not_null(&gen), f);
  }
}
