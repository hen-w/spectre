// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/Interval.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/SphericalToCartesianPfaffian.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotationMatrixHelpers.hpp"
#include "Domain/Creators/TimeDependentOptions/BinaryCompactObject.hpp"
#include "Domain/Creators/TimeDependentOptions/ExpansionMap.hpp"
#include "Domain/Creators/TimeDependentOptions/RotationMap.hpp"
#include "Domain/Creators/TimeDependentOptions/TranslationMap.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/ObjectLabel.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Initialize.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/MovingMeshTestHelpers.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/ShellTestHelpers.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/StageGeometry.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/Spectral/QuadratureWeights.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackIterator.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/Serialization/Serialize.hpp"
#include "Utilities/StdArrayHelpers.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;
using helpers::curved_element;
using helpers::FunctionsOfTimeMap;
using helpers::moving_map;
using helpers::reference_operators;
using helpers::ReferenceGeometry;
using helpers::RotScaleTrans;
using helpers::shell_element;
using helpers::stage_quantities;
using helpers::StageQuantities;
using helpers::update;
using Kind = gp::StageGeometry::Kind;
using PotentialFieldArray = std::array<DataVector, gp::number_of_potentials>;
using TargetPointers =
    std::array<std::array<const DataVector*, gp::number_of_potentials>, 3>;
using ProvisionalPointers =
    std::array<const DataVector*, gp::number_of_potentials>;

struct FitInputs {
  std::array<std::array<DataVector, gp::number_of_potentials>, 3> targets;
  PotentialFieldArray provisional;
};

FitInputs random_fit_inputs(const gsl::not_null<std::mt19937*> gen,
                            const size_t n) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  FitInputs result{};
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    gsl::at(result.provisional, a) = DataVector{n};
    for (double& value : gsl::at(result.provisional, a)) {
      value = dist(*gen);
    }
    for (size_t i = 0; i < 3; ++i) {
      DataVector& target = gsl::at(gsl::at(result.targets, i), a);
      target = DataVector{n};
      for (double& value : target) {
        value = dist(*gen);
      }
    }
  }
  return result;
}

std::pair<TargetPointers, ProvisionalPointers> pointers(
    const FitInputs& inputs) {
  TargetPointers targets{};
  ProvisionalPointers provisional{};
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    gsl::at(provisional, a) = &gsl::at(inputs.provisional, a);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(gsl::at(targets, i), a) = &gsl::at(gsl::at(inputs.targets, i), a);
    }
  }
  return {targets, provisional};
}

double max_difference(const PotentialFieldArray& lhs,
                      const PotentialFieldArray& rhs) {
  double result = 0.0;
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    result = std::max(result, max(abs(gsl::at(lhs, a) - gsl::at(rhs, a))));
  }
  return result;
}

double max_magnitude(const PotentialFieldArray& fields) {
  double result = 0.0;
  for (const auto& field : fields) {
    result = std::max(result, max(abs(field)));
  }
  return result;
}

// The fit of the stage against the fit of `fresh`, operators built for the
// physical (inertial) geometry of the stage.
void check_fit_against(const gp::StageGeometry& stage,
                       const gp::LocalOperators& reference_operators,
                       const gp::LocalOperators& fresh,
                       const FitInputs& inputs) {
  const auto [targets, provisional] = pointers(inputs);
  PotentialFieldArray expected{};
  fresh.fit_from_provisional(make_not_null(&expected), targets, provisional);
  PotentialFieldArray actual{};
  stage.fit_from_provisional(reference_operators, make_not_null(&actual),
                             targets, provisional);
  CHECK(max_difference(actual, expected) <=
        1.0e-10 * (1.0 + max_magnitude(expected)));
}

void check_fit_against_fresh(const gp::StageGeometry& stage,
                             const gp::LocalOperators& reference_operators,
                             const ReferenceGeometry& reference,
                             const StageQuantities& quantities,
                             const FitInputs& inputs) {
  check_fit_against(
      stage, reference_operators,
      gp::LocalOperators{reference.mesh, quantities.inverse_jacobian,
                         quantities.det_inverse_jacobian, 2},
      inputs);
}

// The moving functions of time and variants: ExpansionCopy is ExpansionA under
// another name, ExpansionNearA differs from ExpansionA by 1e-13, and
// TinyTranslation is a translation of size 1e-14.
FunctionsOfTimeMap stage_functions_of_time() {
  FunctionsOfTimeMap result = helpers::moving_functions_of_time();
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<2>;
  result["ExpansionCopy"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{1.0}, {0.2}, {-0.1}}}, 10.0);
  result["ExpansionNearA"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{1.0 + 1.0e-13}, {0.2}, {-0.1}}}, 10.0);
  result["TinyTranslation"] = std::make_unique<Polynomial>(
      0.0,
      std::array<DataVector, 3>{
          {{0.0, 0.0, 0.0}, {1.0e-14, -2.0e-14, 1.0e-14}, {0.0, 0.0, 0.0}}},
      10.0);
  return result;
}

using ScaleNames = std::optional<std::pair<std::string, std::string>>;
ScaleNames scale_names(const std::string& inner, const std::string& outer) {
  return std::pair{inner, outer};
}

// The dense operators of the physical stage geometry, built independently of
// the stage.
gp::LocalOperators fresh_operators(const ReferenceGeometry& reference,
                                   const StageQuantities& quantities,
                                   const size_t shell_angular_modes_to_kill) {
  return {reference.mesh, quantities.inverse_jacobian,
          quantities.det_inverse_jacobian, shell_angular_modes_to_kill};
}

// The mass w_r w_Omega / det(J^{-1}) of a shell element, independently of
// the operators.
DataVector shell_mass(const Mesh<3>& mesh,
                      const Scalar<DataVector>& det_inverse_jacobian) {
  const size_t radial_size = mesh.extents(0);
  const DataVector& radial_weights =
      Spectral::quadrature_weights(mesh.slice_through(0));
  const std::vector<double>& angular_weights =
      ylm::get_spherepack_cache(mesh.extents(1) - 1).integration_weights();
  DataVector result{mesh.number_of_grid_points()};
  for (size_t j = 0; j < angular_weights.size(); ++j) {
    for (size_t i = 0; i < radial_size; ++i) {
      const size_t point = i + radial_size * j;
      result[point] = radial_weights[i] * angular_weights[j] /
                      get(det_inverse_jacobian)[point];
    }
  }
  return result;
}

// The retained angular bases of the weighted oracle, built once for each L
// and number of removed bands.
const std::array<Matrix, 3>& oracle_angular_bases(const size_t l_max,
                                                  const size_t modes_to_kill) {
  static std::map<std::pair<size_t, size_t>, std::array<Matrix, 3>> cache{};
  const std::pair<size_t, size_t> key{l_max, modes_to_kill};
  auto entry = cache.find(key);
  if (entry == cache.end()) {
    entry = cache
                .emplace(key,
                         helpers::reference_angular_bases(l_max, modes_to_kill))
                .first;
  }
  return entry->second;
}

template <size_t NumberOfFields>
std::array<DataVector, NumberOfFields> random_fields(
    const gsl::not_null<std::mt19937*> gen, const size_t n) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::array<DataVector, NumberOfFields> result{};
  for (auto& field : result) {
    field = DataVector{n};
    for (double& value : field) {
      value = dist(*gen);
    }
  }
  return result;
}

template <size_t NumberOfFields>
std::array<gsl::not_null<DataVector*>, NumberOfFields> field_pointers(
    const gsl::not_null<std::array<DataVector, NumberOfFields>*> fields) {
  return std::apply(
      [](auto&... field) {
        return std::array<gsl::not_null<DataVector*>, NumberOfFields>{
            make_not_null(&field)...};
      },
      *fields);
}

// The shell filters of the stage operators `current` on random fields:
// - their evaluation is bitwise that of the expected shell filter policy;
// - the velocity filter (gain 0.1) and the angular projection of the
//   potentials agree with the independent weighted oracle for the mass
//   w_r w_Omega / det(J^{-1}) of the physical geometry.
void check_shell_filters(const gp::LocalOperators& current, const bool general,
                         const Scalar<DataVector>& det_inverse_jacobian,
                         const gsl::not_null<std::mt19937*> gen) {
  const Mesh<3>& mesh = current.mesh();
  const size_t n = mesh.number_of_grid_points();
  const size_t modes_to_kill = current.shell_angular_modes_to_kill();
  const auto filter_fields =
      random_fields<gp::number_of_shell_filter_fields>(gen, n);
  const auto potentials = random_fields<gp::number_of_potentials>(gen, n);
  auto filtered = filter_fields;
  current.apply_shell_filter(field_pointers(make_not_null(&filtered)), 0.1);
  auto projected = potentials;
  current.apply_shell_angular_projection(
      field_pointers(make_not_null(&projected)));
  auto explicit_filtered = filter_fields;
  auto explicit_projected = potentials;
  const gp::ShellFilter reference_filter{
      mesh, current.mass(), modes_to_kill,
      general ? gp::ShellFilter::Policy::General
              : gp::ShellFilter::Policy::Separable};
  reference_filter.apply(field_pointers(make_not_null(&explicit_filtered)),
                         0.1);
  reference_filter.project_angular(
      field_pointers(make_not_null(&explicit_projected)));
  CHECK(filtered == explicit_filtered);
  CHECK(projected == explicit_projected);
  const auto projectors = helpers::reference_projectors(
      mesh, shell_mass(mesh, det_inverse_jacobian),
      oracle_angular_bases(mesh.extents(1) - 1, modes_to_kill));
  const auto expected_filtered = helpers::reference_filter(
      projectors, helpers::shell_filter_groups, filter_fields, 0.1);
  const auto expected_projected = helpers::reference_filter(
      projectors, helpers::shell_potential_groups, potentials, 1.0);
  for (size_t k = 0; k < filtered.size(); ++k) {
    CHECK_ITERABLE_CUSTOM_APPROX(gsl::at(filtered, k),
                                 gsl::at(expected_filtered, k),
                                 Approx::custom().epsilon(1.0e-11).scale(1.0));
  }
  for (size_t k = 0; k < projected.size(); ++k) {
    CHECK_ITERABLE_CUSTOM_APPROX(gsl::at(projected, k),
                                 gsl::at(expected_projected, k),
                                 Approx::custom().epsilon(1.0e-11).scale(1.0));
  }
}

// The rotation of the grid axes of a round shell about the grid origin
// against the map: Q^T J t = s t, with one s, for both tangent vectors t at
// every node, J the Jacobian of the map.
void check_tangential_rotation(
    const gp::StageGeometry& stage, const ReferenceGeometry& reference,
    const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>& map,
    const double time, const FunctionsOfTimeMap& functions_of_time) {
  REQUIRE(stage.shell_rotation().has_value());
  const std::array<double, 9>& rotation = *stage.shell_rotation();
  const auto jacobian =
      map.jacobian(reference.grid_coordinates, time, functions_of_time);
  using Vector3 = std::array<double, 3>;
  for (size_t p = 0; p < get<0>(reference.grid_coordinates).size(); ++p) {
    Vector3 normal{};
    for (size_t a = 0; a < 3; ++a) {
      gsl::at(normal, a) = reference.grid_coordinates.get(a)[p];
    }
    normal = normal / magnitude(normal);
    const size_t axis = std::abs(normal[0]) < 0.5 ? 0 : 1;
    Vector3 first{};
    gsl::at(first, axis) = 1.0;
    first = first - gsl::at(normal, axis) * normal;
    first = first / magnitude(first);
    const Vector3 second{{normal[1] * first[2] - normal[2] * first[1],
                          normal[2] * first[0] - normal[0] * first[2],
                          normal[0] * first[1] - normal[1] * first[0]}};
    std::optional<double> scale{};
    for (const Vector3& tangent : {first, second}) {
      Vector3 image{};
      for (size_t i = 0; i < 3; ++i) {
        for (size_t a = 0; a < 3; ++a) {
          gsl::at(image, i) += jacobian.get(i, a)[p] * gsl::at(tangent, a);
        }
      }
      Vector3 back{};
      for (size_t a = 0; a < 3; ++a) {
        for (size_t i = 0; i < 3; ++i) {
          gsl::at(back, a) += gsl::at(rotation, i + 3 * a) * gsl::at(image, i);
        }
      }
      if (not scale.has_value()) {
        scale = magnitude(image);
      }
      for (size_t a = 0; a < 3; ++a) {
        CHECK(gsl::at(back, a) ==
              approx(*scale * gsl::at(tangent, a)).scale(*scale));
      }
    }
  }
}

// The Jacobian of a similarity against the Jacobian of the map at every node.
void check_similarity_jacobian(const gp::StageGeometry& stage,
                               const StageQuantities& quantities) {
  REQUIRE(stage.similarity_jacobian().has_value());
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < 3; ++a) {
      const DataVector expected{quantities.jacobian.get(i, a).size(),
                                (*stage.similarity_jacobian())[i + 3 * a]};
      CHECK_ITERABLE_CUSTOM_APPROX(
          quantities.jacobian.get(i, a), expected,
          Approx::custom().epsilon(1.0e-14).scale(1.0));
    }
  }
}

// The rotation of the grid axes of a shell against the rotation function of
// time of the map.
void check_shell_rotation(const gp::StageGeometry& stage,
                          const FunctionsOfTimeMap& functions_of_time,
                          const std::optional<std::string>& rotation_name,
                          const double time) {
  REQUIRE(stage.shell_rotation().has_value());
  Matrix expected(3, 3, 0.0);
  if (rotation_name.has_value()) {
    expected = rotation_matrix<3>(time, *functions_of_time.at(*rotation_name));
  } else {
    for (size_t i = 0; i < 3; ++i) {
      expected(i, i) = 1.0;
    }
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < 3; ++a) {
      CHECK((*stage.shell_rotation())[i + 3 * a] == expected(i, a));
    }
  }
}

// Static mesh: no velocity, the reference operators and fit.
void test_static(const gsl::not_null<std::mt19937*> gen) {
  const ReferenceGeometry reference = curved_element();
  const auto operators = reference_operators(reference);
  const auto identity =
      domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
          domain::CoordinateMaps::Identity<3>{});
  const FunctionsOfTimeMap no_functions_of_time{};
  gp::StageGeometry stage{};
  update(make_not_null(&stage), operators, reference, *identity, 0.0,
         no_functions_of_time);
  CHECK(stage.kind() == Kind::Static);
  CHECK_FALSE(stage.is_moving());
  CHECK_FALSE(stage.uses_current_operators());
  CHECK_FALSE(stage.similarity_jacobian().has_value());
  CHECK(&stage.filter_operators(operators) == &operators);
  CHECK_THROWS_WITH(stage.velocity_gradient(),
                    Catch::Matchers::ContainsSubstring("only defined on a "
                                                       "moving mesh"));
  const size_t n = reference.mesh.number_of_grid_points();
  gp::Tags::PotentialGradients::type q{n, 0.7};
  gp::Tags::PotentialGradients::type rate{};
  stage.geometric_gradient_rate(make_not_null(&rate), q);
  CHECK(rate == gp::Tags::PotentialGradients::type{n, 0.0});
  const FitInputs inputs = random_fit_inputs(gen, n);
  check_fit_against_fresh(
      stage, operators, reference,
      stage_quantities(reference, *identity, 0.0, no_functions_of_time),
      inputs);
}

// The RotScaleTrans maps with a uniform scale and a rigid or no translation,
// on curved tensor-product elements and round shells, at a repeated and a
// decreasing time: the inner region (also with its rigid
// translation), the outer region (whose translation vanishes), and the
// transition region without translation with no expansion or with the same
// scale function of time for both scales. The stage is a similarity with
// J_0 = s Q equal to the Jacobian of the map at every node, no operator is
// built, the filters are the reference ones, the rotation of a shell is that
// of the map, and the fit with the transformed targets equals a fresh fit in
// the physical geometry, including the kernel completion (random provisional
// rates). Serialization keeps the similarity.
void test_similarity(const gsl::not_null<std::mt19937*> gen) {
  const auto functions = stage_functions_of_time();
  using Region = RotScaleTrans::BlockRegion;
  const std::string rotation = "Rotation";
  const std::string translation = "Translation";
  const std::vector<std::tuple<ScaleNames, std::optional<std::string>,
                               std::optional<std::string>, Region>>
      maps{{std::nullopt, std::nullopt, translation, Region::Inner},
           {scale_names("ExpansionA", "ExpansionA"), std::nullopt, std::nullopt,
            Region::Transition},
           {scale_names("ExpansionA", "ExpansionB"), rotation, std::nullopt,
            Region::Inner},
           {scale_names("ExpansionA", "ExpansionB"), rotation, translation,
            Region::Inner},
           {scale_names("ExpansionA", "ExpansionB"), rotation, translation,
            Region::Outer},
           {std::nullopt, rotation, std::nullopt, Region::Transition},
           {scale_names("ExpansionB", "ExpansionB"), rotation, std::nullopt,
            Region::Transition}};
  for (const auto& reference : {curved_element(), shell_element()}) {
    const bool shell =
        reference.mesh.basis(1) == Spectral::Basis::SphericalHarmonic;
    CAPTURE(shell);
    const auto operators = reference_operators(reference);
    for (size_t map_index = 0; map_index < maps.size(); ++map_index) {
      CAPTURE(map_index);
      const auto& [scales, rotation_name, translation_name, region] =
          maps[map_index];
      const auto map = helpers::rot_scale_trans_map(scales, rotation_name,
                                                    translation_name, region);
      gp::StageGeometry stage{};
      for (const double time : {2.3, 2.3, 0.7}) {
        CAPTURE(time);
        update(make_not_null(&stage), operators, reference, *map, time,
               functions);
        CHECK(stage.kind() == Kind::Similarity);
        CHECK(stage.is_moving());
        CHECK_FALSE(stage.uses_current_operators());
        CHECK(&stage.filter_operators(operators) == &operators);
        const auto quantities =
            stage_quantities(reference, *map, time, functions);
        check_similarity_jacobian(stage, quantities);
        CHECK(stage.shell_rotation().has_value() == shell);
        if (shell) {
          check_shell_rotation(stage, functions, rotation_name, time);
        }
        const FitInputs inputs =
            random_fit_inputs(gen, reference.mesh.number_of_grid_points());
        const gp::LocalOperators fresh =
            fresh_operators(reference, quantities, 2);
        check_fit_against(stage, operators, fresh, inputs);
        const gp::StageGeometry deserialized = serialize_and_deserialize(stage);
        CHECK(deserialized.kind() == Kind::Similarity);
        CHECK(deserialized.similarity_jacobian() ==
              stage.similarity_jacobian());
        CHECK(deserialized.shell_rotation() == stage.shell_rotation());
        check_fit_against(deserialized, operators, fresh, inputs);
      }
    }
  }
}

// The composition of the expansion and the rotation as two RotScaleTrans
// maps: a similarity with a nontrivial rotation, but not one RotScaleTrans
// map, so it is not recognized.
std::unique_ptr<domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>>
composed_map() {
  using Region = RotScaleTrans::BlockRegion;
  return domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
      RotScaleTrans{scale_names("ExpansionA", "ExpansionA"), std::nullopt,
                    std::nullopt, 1.0, 9.0, Region::Inner},
      RotScaleTrans{std::nullopt, "Rotation", std::nullopt, 1.0, 9.0,
                    Region::Inner});
}

// The general construction: the transition region with a tapered translation
// (also of size 1e-14, and at t = 0 where it vanishes), on curved elements and
// round shells, the two-scale transition on a curved element, and the
// composed map. At every update, also at a repeated and an earlier time, the
// fit equals a fresh fit of the physical geometry, the tensor-product
// operators are those of the constructor, and the shell filters are the
// general ones, against the weighted oracle; the reference operators with
// transformed targets would give a different (wrong) fit. Serialization keeps
// the operators.
void test_general(const gsl::not_null<std::mt19937*> gen) {
  const auto functions = stage_functions_of_time();
  using Region = RotScaleTrans::BlockRegion;
  const auto tapered = moving_map(Region::Transition, true);
  const auto tiny_tapered = helpers::rot_scale_trans_map(
      scale_names("ExpansionA", "ExpansionB"), "Rotation", "TinyTranslation",
      Region::Transition);
  const auto two_scales = moving_map(Region::Transition, false);
  const auto composition = composed_map();
  for (const auto& reference : {curved_element(), shell_element(4)}) {
    const bool shell =
        reference.mesh.basis(1) == Spectral::Basis::SphericalHarmonic;
    CAPTURE(shell);
    const auto operators = reference_operators(reference);
    const size_t n = reference.mesh.number_of_grid_points();
    const FitInputs inputs = random_fit_inputs(gen, n);
    std::vector<
        const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>*>
        maps{tapered.get(), tiny_tapered.get(), composition.get()};
    if (not shell) {
      maps.push_back(two_scales.get());
    }
    for (size_t map_index = 0; map_index < maps.size(); ++map_index) {
      CAPTURE(map_index);
      const auto* const map = maps[map_index];
      gp::StageGeometry stage{};
      for (const double time : {0.8, 0.8, 0.3, 0.0}) {
        CAPTURE(time);
        update(make_not_null(&stage), operators, reference, *map, time,
               functions);
        CHECK(stage.kind() == Kind::General);
        CHECK(stage.is_moving());
        CHECK(stage.uses_current_operators());
        CHECK_FALSE(stage.similarity_jacobian().has_value());
        CHECK(stage.shell_rotation().has_value() == shell);
        const auto quantities =
            stage_quantities(reference, *map, time, functions);
        const gp::LocalOperators fresh =
            fresh_operators(reference, quantities, 2);
        const gp::LocalOperators& current = stage.filter_operators(operators);
        CHECK_FALSE(current.separable_shell_fit());
        check_fit_against(stage, operators, fresh, inputs);
        if (shell) {
          check_shell_filters(current, true, quantities.det_inverse_jacobian,
                              gen);
        } else {
          CHECK(current == fresh);
        }
      }
      const gp::StageGeometry deserialized = serialize_and_deserialize(stage);
      CHECK(deserialized.kind() == Kind::General);
      CHECK(deserialized.filter_operators(operators) ==
            stage.filter_operators(operators));
      CHECK(deserialized.shell_rotation() == stage.shell_rotation());
      check_fit_against_fresh(deserialized, operators, reference,
                              stage_quantities(reference, *map, 0.0, functions),
                              inputs);
    }
    // The reference fit with the targets transformed by the Jacobian at the
    // first node does not give the physical fit of the tapered translation.
    {
      const auto earlier =
          stage_quantities(reference, *tapered, 0.3, functions);
      const auto fresh = fresh_operators(reference, earlier, 2);
      const auto [targets, provisional] = pointers(inputs);
      PotentialFieldArray expected{};
      fresh.fit_from_provisional(make_not_null(&expected), targets,
                                 provisional);
      std::array<std::array<DataVector, gp::number_of_potentials>, 3>
          grid_targets{};
      TargetPointers grid_pointers{};
      for (size_t a = 0; a < 3; ++a) {
        for (size_t field = 0; field < gp::number_of_potentials; ++field) {
          DataVector& target = gsl::at(gsl::at(grid_targets, a), field);
          target = DataVector{n, 0.0};
          for (size_t i = 0; i < 3; ++i) {
            target += earlier.jacobian.get(i, a)[0] *
                      *gsl::at(gsl::at(targets, i), field);
          }
          gsl::at(gsl::at(grid_pointers, a), field) = &target;
        }
      }
      PotentialFieldArray naive{};
      operators.fit_from_provisional(make_not_null(&naive), grid_pointers,
                                     provisional);
      CHECK(max_difference(naive, expected) >
            1.0e-6 * (1.0 + max_magnitude(expected)));
    }
  }
}

// The certificate of a complete round grid shell about the origin is
// structural: the block map of the domain creators and no angular
// refinement, with any radial refinement; another block map (translated,
// anisotropically stretched, or the creators' maps followed by an identity)
// is not certified. Under the two-scale transition of one RotScaleTrans map,
// with the same spherical-harmonic mesh, the certified shells (the whole
// block and a radially refined element) build the separable operators, and
// the translated and stretched grid shells build the general operators of
// their actual geometry, with the general weighted filters; every fit agrees
// with a fresh fit of the physical geometry and every filter with the
// weighted oracle, and the rotation of the grid axes is that of the map.
void test_certificate(const gsl::not_null<std::mt19937*> gen) {
  using Affine = domain::CoordinateMaps::Affine;
  using Affine3D =
      domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;
  using Interval = domain::CoordinateMaps::Interval;
  using Identity2D = domain::CoordinateMaps::Identity<2>;
  const ElementId<3> whole{0};
  const ElementId<3> radially_refined{
      0, {{SegmentId{1, 1}, SegmentId{0, 0}, SegmentId{0, 0}}}};
  const ElementId<3> angularly_refined{
      0, {{SegmentId{0, 0}, SegmentId{1, 0}, SegmentId{0, 0}}}};
  const auto shell_map_followed_by = [](auto map) {
    return domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
        domain::CoordinateMaps::ProductOf2Maps<Interval, Identity2D>{
            Interval{-1.0, 1.0, 1.2, 3.1,
                     domain::CoordinateMaps::Distribution::Linear, 0.0},
            Identity2D{}},
        domain::CoordinateMaps::SphericalToCartesianPfaffian{}, std::move(map));
  };
  const Affine3D translation{Affine{-1.0, 1.0, -0.7, 1.3},
                             Affine{-1.0, 1.0, -1.2, 0.8},
                             Affine{-1.0, 1.0, -1.0, 1.0}};
  const Affine3D stretch{Affine{-1.0, 1.0, -1.25, 1.25},
                         Affine{-1.0, 1.0, -1.0, 1.0},
                         Affine{-1.0, 1.0, -0.9, 0.9}};
  const auto certified = [](const ElementId<3>& element_id, auto block_map) {
    return gp::is_centered_grid_shell(
        element_id,
        ElementMap<3, Frame::Grid>{element_id, std::move(block_map)});
  };
  CHECK(certified(whole, helpers::grid_shell_block_map()));
  CHECK(certified(radially_refined, helpers::grid_shell_block_map()));
  CHECK_FALSE(certified(angularly_refined, helpers::grid_shell_block_map()));
  CHECK_FALSE(certified(whole, shell_map_followed_by(translation)));
  CHECK_FALSE(certified(whole, shell_map_followed_by(stretch)));
  CHECK_FALSE(certified(
      whole, shell_map_followed_by(domain::CoordinateMaps::Identity<3>{})));
  {
    const ReferenceGeometry element = curved_element();
    CHECK_FALSE(
        gp::is_centered_grid_shell(element.element_id, *element.element_map));
  }

  const auto functions = stage_functions_of_time();
  const auto transition =
      moving_map(RotScaleTrans::BlockRegion::Transition, false);
  const double time = 0.8;
  for (const auto& [reference, expected_kind] :
       {std::pair{shell_element(4), Kind::ConcentricShell},
        std::pair{shell_element(4, radially_refined), Kind::ConcentricShell},
        std::pair{
            helpers::reference_geometry(helpers::shell_mesh(4, 4), whole,
                                        shell_map_followed_by(translation)),
            Kind::General},
        std::pair{helpers::reference_geometry(helpers::shell_mesh(4, 4), whole,
                                              shell_map_followed_by(stretch)),
                  Kind::General}}) {
    CAPTURE(static_cast<int>(expected_kind));
    const auto operators = reference_operators(reference);
    gp::StageGeometry stage{};
    update(make_not_null(&stage), operators, reference, *transition, time,
           functions);
    CHECK(stage.kind() == expected_kind);
    const auto quantities =
        stage_quantities(reference, *transition, time, functions);
    check_fit_against_fresh(
        stage, operators, reference, quantities,
        random_fit_inputs(gen, reference.mesh.number_of_grid_points()));
    check_shell_filters(stage.filter_operators(operators),
                        expected_kind == Kind::General,
                        quantities.det_inverse_jacobian, gen);
    check_shell_rotation(stage, functions, "Rotation", time);
    if (expected_kind == Kind::ConcentricShell) {
      check_tangential_rotation(stage, reference, *transition, time, functions);
    }
  }
}

// Cold and warm transitions between all kinds within one stage geometry of a
// shell: each update replaces the operators, the similarity Jacobian and the
// rotation of the previous one, and the fit is the physical one.
void test_transitions(const gsl::not_null<std::mt19937*> gen) {
  const auto functions = stage_functions_of_time();
  using Region = RotScaleTrans::BlockRegion;
  const ReferenceGeometry shell = shell_element(4);
  const auto operators = reference_operators(shell);
  const FitInputs inputs =
      random_fit_inputs(gen, shell.mesh.number_of_grid_points());
  const auto identity =
      domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
          domain::CoordinateMaps::Identity<3>{});
  const auto tapered = moving_map(Region::Transition, true);
  const auto rigid = moving_map(Region::Inner, true);
  const auto transition = moving_map(Region::Transition, false);
  const auto composition = composed_map();
  gp::StageGeometry stage{};
  CHECK(stage.kind() == Kind::Static);
  CHECK_FALSE(stage.uses_current_operators());
  using Step = std::tuple<
      const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>*, double,
      Kind>;
  for (const auto& [map, time, expected_kind] :
       {Step{tapered.get(), 0.8, Kind::General},
        Step{rigid.get(), 0.9, Kind::Similarity},
        Step{transition.get(), 1.0, Kind::ConcentricShell},
        Step{identity.get(), 1.0, Kind::Static},
        Step{transition.get(), 1.1, Kind::ConcentricShell},
        Step{composition.get(), 1.2, Kind::General},
        Step{rigid.get(), 1.3, Kind::Similarity},
        Step{identity.get(), 1.3, Kind::Static},
        Step{tapered.get(), 0.4, Kind::General}}) {
    CAPTURE(static_cast<int>(expected_kind));
    CAPTURE(time);
    const FunctionsOfTimeMap no_functions_of_time{};
    const FunctionsOfTimeMap& stage_functions =
        expected_kind == Kind::Static ? no_functions_of_time : functions;
    update(make_not_null(&stage), operators, shell, *map, time,
           stage_functions);
    CHECK(stage.kind() == expected_kind);
    CHECK(stage.is_moving() == (expected_kind != Kind::Static));
    CHECK(stage.uses_current_operators() ==
          (expected_kind == Kind::ConcentricShell or
           expected_kind == Kind::General));
    CHECK(stage.similarity_jacobian().has_value() ==
          (expected_kind == Kind::Similarity));
    CHECK(stage.shell_rotation().has_value() ==
          (expected_kind != Kind::Static));
    CHECK((&stage.filter_operators(operators) == &operators) ==
          not stage.uses_current_operators());
    if (expected_kind == Kind::Static) {
      CHECK_THROWS_WITH(
          stage.velocity_gradient(),
          Catch::Matchers::ContainsSubstring("only defined on a moving mesh"));
    }
    check_fit_against_fresh(
        stage, operators, shell,
        stage_quantities(shell, *map, time, stage_functions), inputs);
    const gp::StageGeometry deserialized = serialize_and_deserialize(stage);
    CHECK(deserialized.kind() == expected_kind);
  }
}

// The velocity gradient B^i_j = d_t J^i_A K^A_j is the inertial gradient of
// the mesh velocity, and the geometric gradient rate g_i = -B^j_i q_j is the
// time derivative at fixed nodes of the inertial derivative D_i u of a fixed
// nodal u: both against finite differences of the map quantities, at a
// similarity (rigid) and at a non-uniform (transition) stage.
void test_geometric_rates(const gsl::not_null<std::mt19937*> gen) {
  const auto functions = helpers::moving_functions_of_time();
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (const auto region : {RotScaleTrans::BlockRegion::Inner,
                            RotScaleTrans::BlockRegion::Transition}) {
    CAPTURE(static_cast<int>(region));
    const auto map = moving_map(region, true);
    for (const auto& reference : {curved_element(), shell_element()}) {
      const auto operators = reference_operators(reference);
      const size_t n = reference.mesh.number_of_grid_points();
      const double time = 1.1;
      gp::StageGeometry stage{};
      update(make_not_null(&stage), operators, reference, *map, time,
             functions);
      // A smooth potential field: polynomial in the grid coordinates.
      gp::Tags::PotentialRateTarget::type u{n};
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        u.get(a) =
            dist(*gen) * reference.grid_coordinates.get(a % 3) +
            dist(*gen) * square(reference.grid_coordinates.get((a + 1) % 3)) +
            dist(*gen);
      }
      const auto gradient_at = [&](const double t) {
        const auto quantities = stage_quantities(reference, *map, t, functions);
        gp::Tags::PotentialGradients::type q{n};
        gp::potential_gradients(make_not_null(&q), u, reference.mesh,
                                quantities.inverse_jacobian);
        return q;
      };
      const auto q = gradient_at(time);
      gp::Tags::PotentialGradients::type rate{};
      stage.geometric_gradient_rate(make_not_null(&rate), q);
      const double dt = 1.0e-4;
      const auto q_plus = gradient_at(time + dt);
      const auto q_minus = gradient_at(time - dt);
      const auto q_plus2 = gradient_at(time + 2.0 * dt);
      const auto q_minus2 = gradient_at(time - 2.0 * dt);
      double scale = 0.0;
      for (const auto& component : rate) {
        scale = std::max(scale, max(abs(component)));
      }
      CHECK(scale > 1.0e-2);
      for (size_t c = 0; c < rate.size(); ++c) {
        const DataVector numerical =
            (8.0 * (q_plus[c] - q_minus[c]) - (q_plus2[c] - q_minus2[c])) /
            (12.0 * dt);
        CHECK_ITERABLE_CUSTOM_APPROX(
            rate[c], numerical, Approx::custom().epsilon(1.0e-7).scale(scale));
      }
      // B^i_j against the inertial derivative of the mesh velocity, which
      // the element differentiates exactly in the rigid region (the
      // velocity is affine in the grid coordinates there).
      if (region == RotScaleTrans::BlockRegion::Inner) {
        const auto quantities =
            stage_quantities(reference, *map, time, functions);
        const auto d_velocity =
            partial_derivative(*quantities.mesh_velocity, reference.mesh,
                               quantities.inverse_jacobian);
        for (size_t i = 0; i < 3; ++i) {
          for (size_t j = 0; j < 3; ++j) {
            CHECK_ITERABLE_CUSTOM_APPROX(
                stage.velocity_gradient().get(i, j), d_velocity.get(j, i),
                Approx::custom().epsilon(1.0e-10).scale(1.0));
          }
        }
      }
    }
  }
}

// The physical stage fit of a shell is variational: for random fields s of
// the trial space (any radial nodal values times scalar harmonics up to L,
// synthesized from Spherepack coefficients), sum_i <D_i s, D_i r - q*_i>_M =
// 0 with D_i the spectral derivative of the physical geometry
// (partial_derivative) and M the mass w_r w_Omega / det(J^{-1}); and the
// M-projections of r onto the derivative kernel (the constant and the kernel
// functions of the operators, whose derivatives are checked to vanish) are
// those of the provisional rates.
void check_fit_variational(const gp::StageGeometry& stage,
                           const gp::LocalOperators& reference_operators,
                           const ReferenceGeometry& reference,
                           const StageQuantities& quantities,
                           const FitInputs& inputs,
                           const gsl::not_null<std::mt19937*> gen) {
  const Mesh<3>& mesh = reference.mesh;
  const size_t n = mesh.number_of_grid_points();
  const size_t radial_size = mesh.extents(0);
  const size_t l_max = mesh.extents(1) - 1;
  const DataVector mass = shell_mass(mesh, quantities.det_inverse_jacobian);
  const auto derivative = [&mesh, &quantities](const DataVector& field) {
    return partial_derivative(Scalar<DataVector>{field}, mesh,
                              quantities.inverse_jacobian);
  };
  const auto [targets, provisional] = pointers(inputs);
  PotentialFieldArray fitted{};
  stage.fit_from_provisional(reference_operators, make_not_null(&fitted),
                             targets, provisional);

  const ylm::Spherepack& ylm = ylm::get_spherepack_cache(l_max);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<tnsr::i<DataVector, 3>> test_gradients{};
  for (size_t l = 0; l < 4; ++l) {
    DataVector field{n};
    for (size_t i = 0; i < radial_size; ++i) {
      DataVector coefficients{ylm.spectral_size(), 0.0};
      for (ylm::SpherepackIterator iterator(l_max, l_max); iterator;
           ++iterator) {
        coefficients[iterator()] = dist(*gen);
      }
      const DataVector values = ylm.spec_to_phys(coefficients);
      for (size_t j = 0; j < values.size(); ++j) {
        field[i + radial_size * j] = values[j];
      }
    }
    test_gradients.push_back(derivative(field));
  }

  std::vector<DataVector> kernel_functions{DataVector{n, 1.0}};
  const Matrix kernel =
      stage.filter_operators(reference_operators).derivative_kernel();
  for (size_t k = 0; k < kernel.columns(); ++k) {
    DataVector function{n};
    for (size_t point = 0; point < n; ++point) {
      function[point] = kernel(point, k);
    }
    const auto gradient = derivative(function);
    for (size_t i = 0; i < 3; ++i) {
      CHECK(max(abs(gradient.get(i))) <= 1.0e-9 * max(abs(function)));
    }
    kernel_functions.push_back(std::move(function));
  }

  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    CAPTURE(a);
    const auto fitted_gradient = derivative(gsl::at(fitted, a));
    for (const auto& test_gradient : test_gradients) {
      double pairing = 0.0;
      double scale = 0.0;
      for (size_t i = 0; i < 3; ++i) {
        const DataVector residual =
            fitted_gradient.get(i) - *gsl::at(gsl::at(targets, i), a);
        pairing += sum(mass * test_gradient.get(i) * residual);
        scale += sum(mass * abs(test_gradient.get(i) * residual));
      }
      CHECK(std::abs(pairing) <= 1.0e-12 * scale);
    }
    for (const DataVector& function : kernel_functions) {
      const double projection = sum(
          mass * function * (gsl::at(fitted, a) - *gsl::at(provisional, a)));
      const double scale =
          sum(mass * abs(function) *
              (abs(gsl::at(fitted, a)) + abs(*gsl::at(provisional, a))));
      CHECK(std::abs(projection) <= 1.0e-12 * scale);
    }
  }
}

// Concentric spherical-harmonic shells (odd and even L) in the transition
// region with rotation and two scale functions of time, at increasing,
// repeated and decreasing times and at t = 0 where both scales are one, also
// with scales that differ by 1e-13 and with two names for the same scale
// function: at every update the stage builds the separable operators of
// LocalOperators::concentric_shell (no dense fit, no general filter, a much
// smaller serialized state), whose fit agrees with a fresh dense fit of the
// physical geometry and is variational with the independent mass and
// derivative, whose separable filters agree with the weighted oracle, and
// whose rotation of the grid axes agrees with the tangential Jacobian of the
// map. A rigid stage in between builds nothing, the number of removed angular
// bands of the reference operators is that of the stage operators, and
// serialization keeps the operators.
void test_concentric_stages(const gsl::not_null<std::mt19937*> gen) {
  const auto functions = stage_functions_of_time();
  using Region = RotScaleTrans::BlockRegion;
  const auto transition = moving_map(Region::Transition, false);
  const auto near_scales = helpers::rot_scale_trans_map(
      scale_names("ExpansionA", "ExpansionNearA"), "Rotation", std::nullopt,
      Region::Transition);
  const auto equal_scales = helpers::rot_scale_trans_map(
      scale_names("ExpansionA", "ExpansionCopy"), "Rotation", std::nullopt,
      Region::Transition);
  const auto rigid = moving_map(Region::Inner, false);
  for (const size_t l_max : {4_st, 5_st}) {
    CAPTURE(l_max);
    const ReferenceGeometry reference = shell_element(l_max);
    const auto operators = reference_operators(reference);
    const size_t n = reference.mesh.number_of_grid_points();
    const FitInputs inputs = random_fit_inputs(gen, n);
    gp::StageGeometry stage{};
    // All checks if `full`, otherwise the fit and the mass.
    const auto check_stage = [&](const domain::CoordinateMapBase<
                                     Frame::Grid, Frame::Inertial, 3>& map,
                                 const double time, const bool full) {
      CAPTURE(time);
      CAPTURE(full);
      update(make_not_null(&stage), operators, reference, map, time, functions);
      CHECK(stage.kind() == Kind::ConcentricShell);
      CHECK(stage.uses_current_operators());
      CHECK_FALSE(stage.similarity_jacobian().has_value());
      check_shell_rotation(stage, functions, "Rotation", time);
      const gp::LocalOperators& current = stage.filter_operators(operators);
      CHECK(current.separable_shell_fit());
      CHECK(current.shell_angular_modes_to_kill() == 2);
      const auto quantities = stage_quantities(reference, map, time, functions);
      const gp::LocalOperators dense =
          fresh_operators(reference, quantities, 2);
      CHECK_ITERABLE_APPROX(
          current.mass(),
          shell_mass(reference.mesh, quantities.det_inverse_jacobian));
      check_fit_against(stage, operators, dense, inputs);
      if (full) {
        CHECK(serialize(current).size() * 4 < serialize(dense).size());
        check_fit_variational(stage, operators, reference, quantities, inputs,
                              gen);
        check_shell_filters(current, false, quantities.det_inverse_jacobian,
                            gen);
        check_tangential_rotation(stage, reference, map, time, functions);
      }
    };
    for (const auto& [time, full] :
         {std::pair{0.8, true}, std::pair{1.6, false}, std::pair{1.6, false},
          std::pair{0.3, false}, std::pair{0.0, true}}) {
      check_stage(*transition, time, full);
    }
    for (const double time : {1.6, 0.0}) {
      check_stage(*near_scales, time, time == 0.0);
      check_stage(*equal_scales, time, time == 1.6);
    }
    // A rigid stage builds nothing; the next transition stage builds again.
    update(make_not_null(&stage), operators, reference, *rigid, 1.1, functions);
    CHECK(stage.kind() == Kind::Similarity);
    CHECK_FALSE(stage.uses_current_operators());
    check_stage(*transition, 1.6, false);
    // Serialization keeps the separable operators.
    const gp::StageGeometry deserialized = serialize_and_deserialize(stage);
    CHECK(deserialized.kind() == Kind::ConcentricShell);
    CHECK(deserialized.filter_operators(operators) ==
          stage.filter_operators(operators));
    CHECK(deserialized.shell_rotation() == stage.shell_rotation());
    check_fit_against_fresh(
        deserialized, operators, reference,
        stage_quantities(reference, *transition, 1.6, functions), inputs);
    // The number of removed angular bands of the reference operators.
    gp::LocalOperators other_cutoff{};
    gp::InitializeLocalOperators::apply(make_not_null(&other_cutoff),
                                        reference.mesh,
                                        reference.inverse_jacobian, 3);
    update(make_not_null(&stage), other_cutoff, reference, *transition, 1.6,
           functions);
    CHECK(stage.kind() == Kind::ConcentricShell);
    CHECK(stage.filter_operators(other_cutoff).shell_angular_modes_to_kill() ==
          3);
    check_shell_filters(stage.filter_operators(other_cutoff), false,
                        stage_quantities(reference, *transition, 1.6, functions)
                            .det_inverse_jacobian,
                        gen);
  }
}

// The rotation of the grid axes of a moving shell: disengaged on a static
// mesh and on tensor-product elements. Under a RotScaleTrans map it is the
// rotation matrix of the rotation function of time of the map in every
// region, also with a translation (and the identity without rotation), and it
// agrees with the tangential Jacobian of the map. Under the composed map it
// is taken from the tangential Jacobian; a composition with an anisotropic
// stretch of the grid, whose tangential Jacobian is not a scaled rotation,
// is an error. It survives serialization.
void test_shell_rotation() {
  const auto functions = helpers::moving_functions_of_time();
  const ReferenceGeometry shell = shell_element(4);
  const auto shell_operators = reference_operators(shell);
  const auto identity =
      domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
          domain::CoordinateMaps::Identity<3>{});
  gp::StageGeometry stage{};
  update(make_not_null(&stage), shell_operators, shell, *identity, 0.7,
         FunctionsOfTimeMap{});
  CHECK_FALSE(stage.shell_rotation().has_value());
  {
    const ReferenceGeometry element = curved_element();
    gp::StageGeometry element_stage{};
    update(make_not_null(&element_stage), reference_operators(element), element,
           *moving_map(RotScaleTrans::BlockRegion::Inner, false), 0.7,
           functions);
    CHECK(element_stage.is_moving());
    CHECK_FALSE(element_stage.shell_rotation().has_value());
  }
  using Region = RotScaleTrans::BlockRegion;
  for (const auto& [region, with_translation, expected_kind] :
       {std::tuple{Region::Inner, false, Kind::Similarity},
        std::tuple{Region::Inner, true, Kind::Similarity},
        std::tuple{Region::Outer, true, Kind::Similarity},
        std::tuple{Region::Transition, false, Kind::ConcentricShell},
        std::tuple{Region::Transition, true, Kind::General}}) {
    CAPTURE(static_cast<int>(region));
    CAPTURE(with_translation);
    const auto map = moving_map(region, with_translation);
    for (const double time : {0.0, 0.7, 2.3}) {
      CAPTURE(time);
      update(make_not_null(&stage), shell_operators, shell, *map, time,
             functions);
      CHECK(stage.kind() == expected_kind);
      check_shell_rotation(stage, functions, "Rotation", time);
      check_tangential_rotation(stage, shell, *map, time, functions);
      const gp::StageGeometry deserialized = serialize_and_deserialize(stage);
      CHECK(deserialized.shell_rotation() == stage.shell_rotation());
    }
  }
  const auto without_rotation = helpers::rot_scale_trans_map(
      scale_names("ExpansionA", "ExpansionB"), std::nullopt, std::nullopt,
      Region::Transition);
  update(make_not_null(&stage), shell_operators, shell, *without_rotation, 0.7,
         functions);
  CHECK(stage.kind() == Kind::ConcentricShell);
  check_shell_rotation(stage, functions, std::nullopt, 0.7);

  const auto composition = composed_map();
  for (const double time : {0.7, 2.3}) {
    CAPTURE(time);
    update(make_not_null(&stage), shell_operators, shell, *composition, time,
           functions);
    CHECK(stage.kind() == Kind::General);
    REQUIRE(stage.shell_rotation().has_value());
    const Matrix expected = rotation_matrix<3>(time, *functions.at("Rotation"));
    CHECK(std::abs(expected(0, 0) + expected(1, 1) + expected(2, 2) - 3.0) >
          0.1);
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < 3; ++a) {
        CHECK((*stage.shell_rotation())[i + 3 * a] ==
              approx(expected(i, a)).epsilon(1.0e-12));
      }
    }
    check_tangential_rotation(stage, shell, *composition, time, functions);
  }
  using Affine = domain::CoordinateMaps::Affine;
  using Affine3D =
      domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;
  const auto stretched =
      domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
          Affine3D{Affine{-1.0, 1.0, -1.3, 1.3}, Affine{-1.0, 1.0, -1.0, 1.0},
                   Affine{-1.0, 1.0, -1.0, 1.0}},
          RotScaleTrans{std::nullopt, "Rotation", std::nullopt, 1.0, 9.0,
                        Region::Inner});
  CHECK_THROWS_WITH(update(make_not_null(&stage), shell_operators, shell,
                           *stretched, 0.7, functions),
                    Catch::Matchers::ContainsSubstring(
                        "is not a scaled rotation on the tangent plane"));
}

// The maps of the BCO domain, from its time-dependent map options with
// rotation and unequal inner and outer expansions, without and with a
// translation, at decreasing times. The rigid map of all blocks inside the
// envelope is a similarity, also with the translation; the transition map of
// the wave zone builds the separable operators on a (certified) shell without
// translation and the general operators with it (and on a tensor-product
// element). The fits equal fresh fits of the physical geometry, the shell
// filters agree with the weighted oracle, the tensor-product operators are
// those of the constructor, and the rotation of a shell is that of the map.
void test_bco_maps(const gsl::not_null<std::mt19937*> gen) {
  using MapOptions = domain::creators::bco::TimeDependentMapOptions<false>;
  namespace time_dependent_options = domain::creators::time_dependent_options;
  for (const bool with_translation : {false, true}) {
    CAPTURE(with_translation);
    MapOptions::TranslationMapOptionType translation{};
    if (with_translation) {
      translation = time_dependent_options::TranslationMapOptions<3>{
          std::array<std::array<double, 3>, 3>{
              {{{0.0, 0.0, 0.0}}, {{0.01, 0.02, -0.01}}, {{0.0, 0.0, 0.0}}}}};
    }
    MapOptions options{
        0.0,
        time_dependent_options::ExpansionMapOptions<false>{
            {{1.0, -0.02, 0.003}}, 50.0, -1.0e-3},
        time_dependent_options::RotationMapOptions<false>{{{0.1, -0.2, 0.3}}},
        translation,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt};
    options.build_maps({{{{3.0, 0.0, 0.0}}, {{-3.0, 0.0, 0.0}}}}, std::nullopt,
                       std::nullopt, {{0.0, 0.0, 0.0}}, std::nullopt,
                       std::nullopt, false, false, 1.0, 9.0);
    const auto functions = options.create_functions_of_time({});
    const auto rigid = options.grid_to_inertial_map<domain::ObjectLabel::None>(
        std::nullopt, true);
    const auto transition =
        options.grid_to_inertial_map<domain::ObjectLabel::None>(std::nullopt,
                                                                false);
    for (const auto& reference : {curved_element(), shell_element(4)}) {
      const bool shell =
          reference.mesh.basis(1) == Spectral::Basis::SphericalHarmonic;
      CAPTURE(shell);
      const auto operators = reference_operators(reference);
      const FitInputs inputs =
          random_fit_inputs(gen, reference.mesh.number_of_grid_points());
      for (const bool use_rigid_map : {true, false}) {
        CAPTURE(use_rigid_map);
        const auto& map = use_rigid_map ? *rigid : *transition;
        const Kind expected_kind =
            use_rigid_map
                ? Kind::Similarity
                : (shell and not with_translation ? Kind::ConcentricShell
                                                  : Kind::General);
        gp::StageGeometry stage{};
        for (const double time : {1.3, 0.4}) {
          CAPTURE(time);
          update(make_not_null(&stage), operators, reference, map, time,
                 functions);
          CHECK(stage.kind() == expected_kind);
          const auto quantities =
              stage_quantities(reference, map, time, functions);
          const gp::LocalOperators fresh =
              fresh_operators(reference, quantities, 2);
          if (expected_kind == Kind::Similarity) {
            check_similarity_jacobian(stage, quantities);
          } else if (shell) {
            check_shell_filters(stage.filter_operators(operators),
                                expected_kind == Kind::General,
                                quantities.det_inverse_jacobian, gen);
          } else {
            CHECK(stage.filter_operators(operators) == fresh);
          }
          CHECK(stage.shell_rotation().has_value() == shell);
          if (shell) {
            check_shell_rotation(stage, functions, MapOptions::rotation_name,
                                 time);
          }
          check_fit_against(stage, operators, fresh, inputs);
        }
      }
    }
  }
}

// [[TimeOut, 10]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.StageGeometry",
    "[Unit][Evolution]") {
  MAKE_GENERATOR(gen);
  test_static(make_not_null(&gen));
  test_similarity(make_not_null(&gen));
  test_general(make_not_null(&gen));
  test_certificate(make_not_null(&gen));
  test_transitions(make_not_null(&gen));
  test_geometric_rates(make_not_null(&gen));
  test_shell_rotation();
  test_concentric_stages(make_not_null(&gen));
  test_bco_maps(make_not_null(&gen));
}
}  // namespace
