// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/EagerMath/Trace.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/ATilde.hpp"
#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"
#include "Evolution/Systems/Ccz4/Christoffel.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/Solutions/Factory.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/GaugePlaneWave.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/GaugeWave.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/HighSpinKerrPuncture.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Minkowski.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/TrumpetSchwarzschild.hpp"
#include "PointwiseFunctions/GeneralRelativity/ExtrinsicCurvature.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/MathFunctions/PowX.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/Serialization/Serialize.hpp"
#include "Utilities/TMPL.hpp"

namespace {
struct Metavariables {
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<MathFunction<1, Frame::Inertial>,
                   tmpl::list<MathFunctions::PowX<1, Frame::Inertial>>>>;
  };
};

template <typename SolutionType>
void test_copy_and_move(const SolutionType& solution) {
  test_copy_semantics(solution);
  auto solution_copy2 = solution;
  // clang-tidy: std::move of trivially copyable type
  test_move_semantics(std::move(solution_copy2), solution);  // NOLINT
}

template <typename SolutionType>
void test_ccz4_solution(
    const SolutionType& solution,
    const Ccz4::Solutions::Ccz4WrappedGr<SolutionType>& wrapped_solution,
    const tnsr::I<DataVector, SolutionType::volume_dim, Frame::Inertial>& x) {
  // Don't set time to signaling NaN, since not all solutions tested here
  // are static
  const double t = 44.44;

  const auto vars = solution.variables(
      x, t, typename SolutionType::template tags<DataVector>{});
  const auto wrapped_vars = wrapped_solution.variables(
      x, t, typename SolutionType::template tags<DataVector>{});

  // A lapse sign change also changes dt(gamma) through the ADM evolution.
  using LapseTag = gr::Tags::Lapse<DataVector>;
  using DerivLapseTag =
      ::Tags::deriv<gr::Tags::Lapse<DataVector>,
                    tmpl::size_t<SolutionType::volume_dim>, Frame::Inertial>;
  using DtLapseTag = ::Tags::dt<gr::Tags::Lapse<DataVector>>;
  const DataVector sgn_of_lapse = sign(get(get<LapseTag>(vars)));
  tmpl::for_each<
      typename SolutionType::template tags<DataVector>>([&vars, &wrapped_vars,
                                                         &sgn_of_lapse](
                                                            auto tag_v) {
    using tag = typename decltype(tag_v)::type;
    if constexpr (std::is_same_v<tag, LapseTag>) {
      auto expected = get<tag>(vars);
      get(expected) = abs(get(expected));
      CHECK(get<tag>(wrapped_vars) == expected);
    } else if constexpr (std::is_same_v<tag, DtLapseTag>) {
      // Only trivially exercised: no wrapped solution in the factory
      // has both a negative lapse and a nonzero time derivative of
      // the lapse
      auto expected = get<tag>(vars);
      get(expected) *= sgn_of_lapse;
      CHECK(get<tag>(wrapped_vars) == expected);
    } else if constexpr (std::is_same_v<tag, DerivLapseTag>) {
      auto expected = get<tag>(vars);
      for (size_t i = 0; i < SolutionType::volume_dim; ++i) {
        expected.get(i) *= sgn_of_lapse;
      }
      CHECK(get<tag>(wrapped_vars) == expected);
    } else if constexpr (std::is_same_v<SolutionType,
                                        gr::Solutions::HighSpinKerrPuncture> and
                         std::is_same_v<tag, ::Tags::dt<gr::Tags::SpatialMetric<
                                                 DataVector, 3>>>) {
      const auto reconstructed = gr::extrinsic_curvature(
          get<LapseTag>(wrapped_vars),
          get<gr::Tags::Shift<DataVector, 3>>(wrapped_vars),
          get<typename SolutionType::template DerivShift<DataVector>>(
              wrapped_vars),
          get<gr::Tags::SpatialMetric<DataVector, 3>>(wrapped_vars),
          get<tag>(wrapped_vars),
          get<typename SolutionType::template DerivSpatialMetric<DataVector>>(
              wrapped_vars));
      CHECK_ITERABLE_CUSTOM_APPROX(
          (get<gr::Tags::ExtrinsicCurvature<DataVector, 3>>(vars)),
          reconstructed, Approx::custom().epsilon(1.e-11).scale(1.));
    } else {
      CHECK(get<tag>(vars) == get<tag>(wrapped_vars));
    }
  });

  // The first-order and boundary fields of the lapse and shift are derived
  // from the nonnegative lapse and the shift. FieldA = d_i ln(alpha) does not
  // depend on the sign of the lapse.
  using ShiftTag = gr::Tags::Shift<DataVector, SolutionType::volume_dim>;
  using DerivShiftTag =
      ::Tags::deriv<ShiftTag, tmpl::size_t<SolutionType::volume_dim>,
                    Frame::Inertial>;
  using FieldATag = Ccz4::Tags::FieldA<DataVector, SolutionType::volume_dim>;
  using FieldBTag = Ccz4::Tags::FieldB<DataVector, SolutionType::volume_dim>;
  using BoundaryLapseTag = Ccz4::Tags::BoundaryLapse<DataVector>;
  using BoundaryShiftTag =
      Ccz4::Tags::BoundaryShift<DataVector, SolutionType::volume_dim>;
  const auto wrapped_gauge_fields = wrapped_solution.variables(
      x, t,
      tmpl::list<FieldATag, FieldBTag, BoundaryLapseTag, BoundaryShiftTag>{});
  tnsr::i<DataVector, SolutionType::volume_dim> expected_field_a{
      get<0>(x).size()};
  for (size_t i = 0; i < SolutionType::volume_dim; ++i) {
    expected_field_a.get(i) =
        get<DerivLapseTag>(vars).get(i) / get(get<LapseTag>(vars));
  }
  CHECK_ITERABLE_APPROX(get<FieldATag>(wrapped_gauge_fields), expected_field_a);
  CHECK(get<FieldBTag>(wrapped_gauge_fields) == get<DerivShiftTag>(vars));
  Scalar<DataVector> expected_boundary_lapse = get<LapseTag>(vars);
  get(expected_boundary_lapse) = abs(get(expected_boundary_lapse));
  CHECK(get<BoundaryLapseTag>(wrapped_gauge_fields) == expected_boundary_lapse);
  CHECK(get<BoundaryShiftTag>(wrapped_gauge_fields) == get<ShiftTag>(vars));

  // Check that the wrapped solution returns the correct extra Ccz4 tags
  const auto wrapped_Ccz4_vars = wrapped_solution.variables(
      x, t,
      tmpl::list<
          Ccz4::Tags::ConformalMetric<DataVector, SolutionType::volume_dim>,
          Ccz4::Tags::ConformalFactor<DataVector>,
          Ccz4::Tags::ATilde<DataVector, SolutionType::volume_dim>,
          gr::Tags::TraceExtrinsicCurvature<DataVector>,
          Ccz4::Tags::Theta<DataVector>,
          Ccz4::Tags::GammaHat<DataVector, SolutionType::volume_dim>,
          Ccz4::Tags::AuxiliaryShiftB<DataVector, SolutionType::volume_dim>,
          ::Tags::deriv<
              Ccz4::Tags::ConformalMetric<DataVector, SolutionType::volume_dim>,
              tmpl::size_t<SolutionType::volume_dim>, Frame::Inertial>,
          ::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                        tmpl::size_t<SolutionType::volume_dim>,
                        Frame::Inertial>>{});

  const auto& spatial_metric =
      get<gr::Tags::SpatialMetric<DataVector, SolutionType::volume_dim>>(vars);
  const auto& sqrt_det_spatial_metric =
      get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(vars);
  Scalar<DataVector> conformal_factor;
  get(conformal_factor) = pow(get(sqrt_det_spatial_metric), -1. / 3.);
  CHECK(conformal_factor ==
        get<Ccz4::Tags::ConformalFactor<DataVector>>(wrapped_Ccz4_vars));

  tnsr::ii<DataVector, SolutionType::volume_dim> conformal_spatial_metric;
  ::tenex::evaluate<ti::i, ti::j>(
      make_not_null(&conformal_spatial_metric),
      conformal_factor() * conformal_factor() * spatial_metric(ti::i, ti::j));
  CHECK(conformal_spatial_metric ==
        get<Ccz4::Tags::ConformalMetric<DataVector, SolutionType::volume_dim>>(
            wrapped_Ccz4_vars));

  const auto& extrinsic_curvature =
      get<gr::Tags::ExtrinsicCurvature<DataVector, SolutionType::volume_dim>>(
          vars);
  const auto& inverse_spatial_metric =
      get<gr::Tags::InverseSpatialMetric<DataVector, SolutionType::volume_dim>>(
          vars);
  const auto trace_extrinsic_curvature =
      trace(extrinsic_curvature, inverse_spatial_metric);
  CHECK(trace_extrinsic_curvature ==
        get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(wrapped_Ccz4_vars));

  Scalar<DataVector> conformal_factor_squared;
  get(conformal_factor_squared) = pow(get(sqrt_det_spatial_metric), -2. / 3.);
  const auto a_tilde =
      ::Ccz4::a_tilde(conformal_factor_squared, spatial_metric,
                      extrinsic_curvature, trace_extrinsic_curvature);
  CHECK(a_tilde ==
        get<Ccz4::Tags::ATilde<DataVector, SolutionType::volume_dim>>(
            wrapped_Ccz4_vars));

  const auto theta =
      make_with_value<Scalar<DataVector>>(conformal_factor_squared, 0.0);
  CHECK(theta == get<Ccz4::Tags::Theta<DataVector>>(wrapped_Ccz4_vars));

  tnsr::II<DataVector, SolutionType::volume_dim>
      inverse_conformal_spatial_metric;
  ::tenex::evaluate<ti::I, ti::J>(
      make_not_null(&inverse_conformal_spatial_metric),
      inverse_spatial_metric(ti::I, ti::J) / conformal_factor_squared());
  const auto& d_spatial_metric = get<
      Tags::deriv<gr::Tags::SpatialMetric<DataVector, SolutionType::volume_dim>,
                  tmpl::size_t<SolutionType::volume_dim>, Frame::Inertial>>(
      vars);
  tnsr::i<DataVector, SolutionType::volume_dim> d_det_spatial_metric;
  ::tenex::evaluate<ti::i>(make_not_null(&d_det_spatial_metric),
                           sqrt_det_spatial_metric() *
                               sqrt_det_spatial_metric() *
                               inverse_spatial_metric(ti::J, ti::K) *
                               d_spatial_metric(ti::i, ti::j, ti::k));
  Scalar<DataVector> det_spatial_metric_to_minus_four_thirds;
  get(det_spatial_metric_to_minus_four_thirds) =
      pow(get(sqrt_det_spatial_metric), -8. / 3.);
  tnsr::ijj<DataVector, SolutionType::volume_dim> field_d;
  ::tenex::evaluate<ti::i, ti::j, ti::k>(
      make_not_null(&field_d),
      0.5 * conformal_factor_squared() * d_spatial_metric(ti::i, ti::j, ti::k) -
          0.5 * spatial_metric(ti::j, ti::k) * d_det_spatial_metric(ti::i) *
              det_spatial_metric_to_minus_four_thirds() / 3.);
  const auto conformal_christoffel_second_kind =
      ::Ccz4::conformal_christoffel_second_kind(
          inverse_conformal_spatial_metric, field_d);
  const auto contracted_conformal_christoffel_second_kind =
      ::Ccz4::contracted_conformal_christoffel_second_kind(
          inverse_conformal_spatial_metric, conformal_christoffel_second_kind);
  // we don't use CHECK here for we switch to tenex to evaluate field_d
  // from the for loops in Ccz4WrappedGr.cpp
  CHECK_ITERABLE_APPROX(
      contracted_conformal_christoffel_second_kind,
      (get<Ccz4::Tags::GammaHat<DataVector, SolutionType::volume_dim>>(
          wrapped_Ccz4_vars)));

  const double one_over_f = 1. / ::Ccz4::fd::System::f;
  const bool shifting_shift = ::Ccz4::fd::System::shifting_shift;
  tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      auxiliary_shift_b;
  const auto& shift =
      get<gr::Tags::Shift<DataVector, SolutionType::volume_dim>>(vars);
  using DerivShift =
      ::Tags::deriv<gr::Tags::Shift<DataVector, SolutionType::volume_dim>,
                    tmpl::size_t<SolutionType::volume_dim>, Frame::Inertial>;
  const auto& d_shift = get<DerivShift>(vars);
  const auto& dt_shift =
      get<::Tags::dt<gr::Tags::Shift<DataVector, SolutionType::volume_dim>>>(
          vars);
  if (shifting_shift) {
    ::tenex::evaluate<ti::I>(
        make_not_null(&auxiliary_shift_b),
        one_over_f * dt_shift(ti::I) -
            one_over_f * shift(ti::K) * d_shift(ti::k, ti::I));
  } else {
    ::tenex::evaluate<ti::I>(make_not_null(&auxiliary_shift_b),
                             one_over_f * dt_shift(ti::I));
  }
  CHECK(auxiliary_shift_b ==
        get<Ccz4::Tags::AuxiliaryShiftB<DataVector, SolutionType::volume_dim>>(
            wrapped_Ccz4_vars));

  tnsr::i<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      d_conformal_factor;
  ::tenex::evaluate<ti::i>(make_not_null(&d_conformal_factor),
                           -1. / 6. * conformal_factor() *
                               inverse_spatial_metric(ti::M, ti::L) *
                               d_spatial_metric(ti::i, ti::m, ti::l));
  CHECK_ITERABLE_APPROX(
      d_conformal_factor,
      (get<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                         tmpl::size_t<SolutionType::volume_dim>,
                         Frame::Inertial>>(wrapped_Ccz4_vars)));

  tnsr::ijj<DataVector,
            Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      d_conformal_spatial_metric;
  ::tenex::evaluate<ti::i, ti::j, ti::k>(
      make_not_null(&d_conformal_spatial_metric),
      conformal_factor_squared() * d_spatial_metric(ti::i, ti::j, ti::k) +
          2. * conformal_factor() * d_conformal_factor(ti::i) *
              spatial_metric(ti::j, ti::k));
  CHECK_ITERABLE_APPROX(
      d_conformal_spatial_metric,
      (get<::Tags::deriv<
           Ccz4::Tags::ConformalMetric<DataVector, SolutionType::volume_dim>,
           tmpl::size_t<SolutionType::volume_dim>, Frame::Inertial>>(
          wrapped_Ccz4_vars)));

  // Weak test of operators == and !=
  CHECK(wrapped_solution == wrapped_solution);
  CHECK_FALSE(wrapped_solution != wrapped_solution);

  if constexpr (std::is_same_v<SolutionType,
                               gr::Solutions::GaugePlaneWave<3>>) {
    register_factory_classes_with_charm<Metavariables>();
  }

  test_serialization(wrapped_solution);
  test_copy_and_move(wrapped_solution);
}

template <typename SolutionType>
void test_construct_from_options(
    const Ccz4::Solutions::Ccz4WrappedGr<SolutionType>& wrapped_solution,
    const std::string& option_string) {
  const auto created =
      TestHelpers::test_creation<Ccz4::Solutions::Ccz4WrappedGr<SolutionType>>(
          option_string);

  CHECK(created == wrapped_solution);
}

void test_gauge_wave(const tnsr::I<DataVector, 3, Frame::Inertial>& x) {
  const double amplitude = 0.24;
  const double wavelength = 4.4;
  const gr::Solutions::GaugeWave<3> gauge_wave_solution{amplitude, wavelength};
  const Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::GaugeWave<3>>
      wrapped_gauge_wave_solution{amplitude, wavelength};
  test_ccz4_solution<gr::Solutions::GaugeWave<3>>(
      gauge_wave_solution, wrapped_gauge_wave_solution, x);
}

void test_gauge_plane_wave(const tnsr::I<DataVector, 3, Frame::Inertial>& x) {
  const auto wave_vector = std::array<double, 3>{{0.1, 0.2, 0.3}};
  const gr::Solutions::GaugePlaneWave<3> gauge_plane_wave_solution{
      wave_vector,
      std::make_unique<MathFunctions::PowX<1, Frame::Inertial>>(2)};
  const Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::GaugePlaneWave<3>>
      wrapped_gauge_plane_wave_solution{
          wave_vector,
          std::make_unique<MathFunctions::PowX<1, Frame::Inertial>>(2)};
  test_ccz4_solution<gr::Solutions::GaugePlaneWave<3>>(
      gauge_plane_wave_solution, wrapped_gauge_plane_wave_solution, x);
}

void test_minkowski(const tnsr::I<DataVector, 3, Frame::Inertial>& x) {
  const gr::Solutions::Minkowski<3> minkowski_solution{};
  const Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::Minkowski<3>>
      wrapped_minkowski_solution{};
  test_ccz4_solution<gr::Solutions::Minkowski<3>>(
      minkowski_solution, wrapped_minkowski_solution, x);
}

void test_trumpet_schwarzschild(
    const tnsr::I<DataVector, 3, Frame::Inertial>& x) {
  const double mass = 0.5;
  const double n = 2.5;
  const gr::Solutions::TrumpetSchwarzschild trumpet_schwarzschild_solution{mass,
                                                                           n};
  const Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::TrumpetSchwarzschild>
      wrapped_trumpet_schwarzschild_solution{mass, n};
  test_ccz4_solution<gr::Solutions::TrumpetSchwarzschild>(
      trumpet_schwarzschild_solution, wrapped_trumpet_schwarzschild_solution,
      x);

  test_construct_from_options(wrapped_trumpet_schwarzschild_solution,
                              "Mass: 0.5\n"
                              "N: 2.5");
}

using HighSpinKerr = gr::Solutions::HighSpinKerrPuncture;
using WrappedHighSpinKerr = Ccz4::Solutions::Ccz4WrappedGr<HighSpinKerr>;
using InitialGauge = Ccz4::Solutions::InitialGauge;

struct FactoryMetavariables {
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes =
        tmpl::map<tmpl::pair<evolution::initial_data::InitialData,
                             Ccz4::Solutions::all_solutions>>;
  };
};

// Fourth-order centered finite-difference gradient of the scalar returned by
// `scalar_function`, independent of any analytic derivative
template <typename ScalarFunction>
tnsr::i<DataVector, 3> finite_difference_gradient(
    const ScalarFunction& scalar_function, const tnsr::I<DataVector, 3>& x) {
  const double h = 1.e-4;
  tnsr::i<DataVector, 3> gradient{get<0>(x).size()};
  for (size_t k = 0; k < 3; ++k) {
    const auto value_at_offset = [&scalar_function, &x,
                                  &k](const double offset) -> DataVector {
      auto shifted_x = x;
      shifted_x.get(k) += offset;
      return get(scalar_function(shifted_x));
    };
    gradient.get(k) = (value_at_offset(-2. * h) - 8. * value_at_offset(-h) +
                       8. * value_at_offset(h) - value_at_offset(2. * h)) /
                      (12. * h);
  }
  return gradient;
}

// The pre-collapsed lapse (det gamma)^(-1/6), computed from the determinant
// of the solution's spatial metric rather than from its SqrtDetSpatialMetric
Scalar<DataVector> determinant_lapse(const HighSpinKerr& solution,
                                     const tnsr::I<DataVector, 3>& x,
                                     const double t) {
  const auto solution_vars = solution.variables(
      x, t, tmpl::list<gr::Tags::SpatialMetric<DataVector, 3>>{});
  Scalar<DataVector> lapse =
      determinant(get<gr::Tags::SpatialMetric<DataVector, 3>>(solution_vars));
  get(lapse) = pow(get(lapse), -1. / 6.);
  return lapse;
}

void test_kerr_gauges(const HighSpinKerr& solution,
                      const WrappedHighSpinKerr& analytic,
                      const WrappedHighSpinKerr& collapsed,
                      const tnsr::I<DataVector, 3>& x) {
  using Lapse = gr::Tags::Lapse<DataVector>;
  using Shift = gr::Tags::Shift<DataVector, 3>;
  using Phi = Ccz4::Tags::ConformalFactor<DataVector>;
  using FieldA = Ccz4::Tags::FieldA<DataVector, 3>;
  using FieldB = Ccz4::Tags::FieldB<DataVector, 3>;
  using B = Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>;
  using BoundaryLapse = Ccz4::Tags::BoundaryLapse<DataVector>;
  using BoundaryShift = Ccz4::Tags::BoundaryShift<DataVector, 3>;
  using Wrapped = WrappedHighSpinKerr;
  using Metric = gr::Tags::SpatialMetric<DataVector, 3>;
  using K = gr::Tags::ExtrinsicCurvature<DataVector, 3>;
  const auto a = analytic.variables(x, 0., Wrapped::tags<DataVector>{});
  const auto c = collapsed.variables(x, 0., Wrapped::tags<DataVector>{});
  const auto& lapse = get<Lapse>(c);
  CHECK_ITERABLE_APPROX(lapse, determinant_lapse(solution, x, 0.));
  CHECK(lapse == get<Phi>(c));
  CHECK(get<BoundaryLapse>(c) == lapse);
  CHECK(get<Lapse>(collapsed.variables(x, 0., tmpl::list<Lapse>{})) == lapse);
  CHECK_ITERABLE_APPROX(get<FieldA>(c),
                        (get<Ccz4::Tags::FieldP<DataVector, 3>>(c)));
  const auto fd_approx = Approx::custom().epsilon(1.e-8).scale(1.);
  CHECK_ITERABLE_CUSTOM_APPROX(get<Wrapped::DerivLapse>(c),
                               finite_difference_gradient(
                                   [&solution](const auto& coords) {
                                     return determinant_lapse(solution, coords,
                                                              0.);
                                   },
                                   x),
                               fd_approx);
  CHECK_ITERABLE_CUSTOM_APPROX(get<Wrapped::DerivLapse>(a),
                               finite_difference_gradient(
                                   [&solution](const auto& coords) {
                                     auto alpha = get<Lapse>(solution.variables(
                                         coords, 0., tmpl::list<Lapse>{}));
                                     get(alpha) = abs(get(alpha));
                                     return alpha;
                                   },
                                   x),
                               fd_approx);

  using ZeroTags =
      tmpl::list<Shift, Wrapped::DerivShift, Wrapped::TimeDerivShift,
                 Wrapped::TimeDerivLapse, FieldB, B, BoundaryShift>;
  tmpl::for_each<ZeroTags>([&c, &lapse]<typename Tag>(tmpl::type_<Tag>) {
    CHECK(get<Tag>(c) == make_with_value<typename Tag::type>(lapse, 0.));
  });
  CHECK(max(abs(get<0>(get<Shift>(a)))) > 0.);
  using GaugeTags =
      tmpl::append<ZeroTags,
                   tmpl::list<Lapse, Wrapped::DerivLapse, FieldA, BoundaryLapse,
                              Wrapped::TimeDerivSpatialMetric>>;
  tmpl::for_each<tmpl::list_difference<Wrapped::tags<DataVector>, GaugeTags>>(
      [&a, &c]<typename Tag>(tmpl::type_<Tag>) {
        CHECK(get<Tag>(a) == get<Tag>(c));
      });
  CHECK_ITERABLE_APPROX(
      get<K>(c), gr::extrinsic_curvature(
                     lapse, get<Shift>(c), get<Wrapped::DerivShift>(c),
                     get<Metric>(c), get<Wrapped::TimeDerivSpatialMetric>(c),
                     get<Wrapped::DerivSpatialMetric>(c)));
}

void test_initial_gauge_options() {
  const WrappedHighSpinKerr analytic{1., 0.99};
  const WrappedHighSpinKerr collapsed{1., 0.99, InitialGauge::PreCollapsed};
  CHECK(analytic != collapsed);
  const std::string options = "Mass: 1.0\nDimensionlessSpin: 0.99\n";
  CHECK_THROWS_WITH(
      TestHelpers::test_creation<WrappedHighSpinKerr>(options),
      Catch::Matchers::ContainsSubstring("You did not specify the option "
                                         "(InitialGauge)"));
  test_construct_from_options(analytic, options + "InitialGauge: AbsAnalytic");
  test_construct_from_options(collapsed,
                              options + "InitialGauge: PreCollapsed");
  CHECK_THROWS_WITH(
      TestHelpers::test_creation<WrappedHighSpinKerr>(
          options + "InitialGauge: Collapsed"),
      Catch::Matchers::ContainsSubstring("AbsAnalytic' or 'PreCollapsed"));
  const auto created = TestHelpers::test_creation<
      std::unique_ptr<evolution::initial_data::InitialData>,
      FactoryMetavariables>(
      "Ccz4(HighSpinKerrPuncture):\n  Mass: 1.0\n  DimensionlessSpin: 0.99\n  "
      "InitialGauge: PreCollapsed");
  const auto clone = created->get_clone();
  const auto* cloned = dynamic_cast<const WrappedHighSpinKerr*>(clone.get());
  REQUIRE(cloned != nullptr);
  CHECK(*cloned == collapsed);
  test_serialization(collapsed);
  test_copy_and_move(collapsed);
}

void test_high_spin_kerr_puncture(
    const tnsr::I<DataVector, 3, Frame::Inertial>& x_outer) {
  const double mass = 1.0;
  const double dimensionless_spin = 0.99;
  const gr::Solutions::HighSpinKerrPuncture solution{mass, dimensionless_spin};
  const Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::HighSpinKerrPuncture>
      wrapped_solution{mass, dimensionless_spin};

  // The throat sits at r_+/4 = M (1 + sqrt(1 - chi^2))/4 ~ 0.2853 for
  // chi = 0.99, M = 1. The generic points at r ~ 5.2 and 6.9 lie far
  // outside it on the outer sheet, where the lapse is positive, so this
  // run checks the wrapper is an exact no-op
  test_ccz4_solution(solution, wrapped_solution, x_outer);

  // Points on both sheets in a single DataVector to exercise the pointwise
  // sign handling: the first three points lie inside the throat, the last
  // two outside
  const tnsr::I<DataVector, 3, Frame::Inertial> x{
      {{DataVector{0.05, -0.1, 0.12, 2.0, -3.0},
        DataVector{0.06, 0.15, -0.1, 1.5, 2.5},
        DataVector{-0.04, 0.08, 0.13, -1.0, 4.0}}}};

  // Guard the premise that these points actually sample a negative
  // solution lapse inside the throat and a positive one outside
  const auto solution_lapse = get<gr::Tags::Lapse<DataVector>>(
      solution.variables(x, 0.0, tmpl::list<gr::Tags::Lapse<DataVector>>{}));
  for (size_t i = 0; i < 3; ++i) {
    CHECK(get(solution_lapse)[i] < 0.0);
  }
  for (size_t i = 3; i < 5; ++i) {
    CHECK(get(solution_lapse)[i] > 0.0);
  }

  test_ccz4_solution(solution, wrapped_solution, x);

  // The single-tag overload of variables() has its own body; check it
  // also applies the lapse correction
  const DataVector expected_abs_lapse = abs(get(solution_lapse));
  CHECK(get(get<gr::Tags::Lapse<DataVector>>(wrapped_solution.variables(
            x, 0.0, tmpl::list<gr::Tags::Lapse<DataVector>>{}))) ==
        expected_abs_lapse);

  const WrappedHighSpinKerr pre_collapsed{mass, dimensionless_spin,
                                          InitialGauge::PreCollapsed};
  test_kerr_gauges(solution, wrapped_solution, pre_collapsed, x);

  // PreCollapsed and its first-order field stay regular on the throat.
  const double throat =
      0.25 * mass *
      (1. + std::sqrt((1. - dimensionless_spin) * (1. + dimensionless_spin)));
  const tnsr::I<DataVector, 3> x_throat{
      {{DataVector{throat}, DataVector{0.}, DataVector{0.}}}};
  const auto on_throat = pre_collapsed.variables(
      x_throat, 0., WrappedHighSpinKerr::tags<DataVector>{});
  CHECK(get(get<gr::Tags::Lapse<DataVector>>(on_throat))[0] > 0.);
  CHECK_ITERABLE_APPROX((get<Ccz4::Tags::FieldA<DataVector, 3>>(on_throat)),
                        (get<Ccz4::Tags::FieldP<DataVector, 3>>(on_throat)));
  test_initial_gauge_options();
}
}  // namespace

// [[TimeOut, 40]]
SPECTRE_TEST_CASE("Unit.Evolution.Systems.Ccz4.Ccz4WrappedGr",
                  "[Evolution][Unit]") {
  // Generic evaluation points (3,3,3) and (4,4,4) shared by all tests
  // Individual tests may define more specific points to exercise particular
  // features of the solution
  const tnsr::I<DataVector, 3, Frame::Inertial> x{DataVector{3.0, 4.0}};

  test_gauge_wave(x);
  test_gauge_plane_wave(x);
  test_minkowski(x);
  test_trumpet_schwarzschild(x);
  test_high_spin_kerr_puncture(x);
}
