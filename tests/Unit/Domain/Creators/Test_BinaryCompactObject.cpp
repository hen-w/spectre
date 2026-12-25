// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <pup.h>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/EagerMath/Magnitude.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/Block.hpp"
#include "Domain/BlockLogicalCoordinates.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CreateInitialElement.hpp"
#include "Domain/Creators/BinaryCompactObject.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Creators/TimeDependentOptions/ShapeMap.hpp"
#include "Domain/Domain.hpp"
#include "Domain/FunctionsOfTime/FixedSpeedCubic.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Domain/InterfaceLogicalCoordinates.hpp"
#include "Domain/Structure/CreateInitialMesh.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/ObjectLabel.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Structure/Topology.hpp"
#include "Framework/TestCreation.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "Helpers/Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Helpers/Domain/Creators/TestHelpers.hpp"
#include "Helpers/Domain/DomainTestHelpers.hpp"
#include "Informer/InfoFromBuild.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "PointwiseFunctions/GeneralRelativity/KerrHorizon.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/CartesianProduct.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

namespace domain::FunctionsOfTime {
class FunctionOfTime;
}  // namespace domain::FunctionsOfTime

namespace {
using ExpirationTimeMap = std::unordered_map<std::string, double>;
using Object = domain::creators::BinaryCompactObject<false>::Object;
using CartesianCubeAtXCoord =
    domain::creators::BinaryCompactObject<false>::CartesianCubeAtXCoord;
using Excision = domain::creators::BinaryCompactObject<false>::Excision;
using Distribution = domain::CoordinateMaps::Distribution;

template <size_t Dim, bool WithBoundaryConditions>
struct Metavariables {
  using system = tmpl::conditional_t<WithBoundaryConditions,
                                     TestHelpers::domain::BoundaryConditions::
                                         SystemWithBoundaryConditions<Dim>,
                                     TestHelpers::domain::BoundaryConditions::
                                         SystemWithoutBoundaryConditions<Dim>>;
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<DomainCreator<3>,
                   tmpl::list<::domain::creators::BinaryCompactObject<false>>>>;
  };
};

std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
create_inner_boundary_condition() {
  return std::make_unique<
      TestHelpers::domain::BoundaryConditions::TestBoundaryCondition<3>>(
      Direction<3>::lower_zeta(), 50);
}

std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
create_outer_boundary_condition() {
  return std::make_unique<
      TestHelpers::domain::BoundaryConditions::TestBoundaryCondition<3>>(
      Direction<3>::upper_zeta(), 50);
}

void test_connectivity() {
  MAKE_GENERATOR(gen);

  // ObjectA:
  constexpr double inner_radius_objectA = 0.3;
  constexpr double outer_radius_objectA = 1.0;
  constexpr double xcoord_objectA = 3.0;

  // ObjectB:
  constexpr double inner_radius_objectB = 0.5;
  constexpr double outer_radius_objectB = 1.0;
  constexpr double xcoord_objectB = -3.0;

  // Center of mass offset:
  constexpr std::array<double, 2> center_of_mass_offset{{0.1, 0.2}};

  // Envelope:
  constexpr double envelope_radius = 25.5;

  // Outer shell:
  constexpr double outer_radius = 32.4;

  // Cube length array with and without offsets:
  const std::array<double, 2> cube_scales = {{1.0, 1.5}};

  // Misc.:
  constexpr size_t grid_points = 3;
  constexpr bool use_equiangular_map = true;

  for (const auto& cube_scale : cube_scales) {
    for (const auto& [with_boundary_conditions, excise_interiorA,
                      excise_interiorB, opening_angle,
                      radial_distribution_envelope,
                      radial_distribution_outer_shell] :
         random_sample<5>(
             cartesian_product(
                 make_array(true, false), make_array(true, false),
                 make_array(true, false), make_array(60.0, 90.0, 120.0),
                 make_array(Distribution::Linear, Distribution::Projective,
                            Distribution::Logarithmic),
                 make_array(Distribution::Linear, Distribution::Logarithmic,
                            Distribution::Inverse)),
             make_not_null(&gen))) {
      CAPTURE(with_boundary_conditions);
      CAPTURE(excise_interiorA);
      CAPTURE(excise_interiorB);
      CAPTURE(opening_angle);
      CAPTURE(cube_scale);
      CAPTURE(inner_radius_objectA);
      CAPTURE(outer_radius_objectA);
      CAPTURE(inner_radius_objectB);
      CAPTURE(outer_radius_objectB);
      std::variant<Distribution, std::vector<Distribution>>
          variant_radial_distribution_outer_shells =
              radial_distribution_outer_shell;
      if (radial_distribution_outer_shell == Distribution::Linear) {
        variant_radial_distribution_outer_shells = std::vector{
            radial_distribution_outer_shell, radial_distribution_outer_shell};
      }
      const bool multiple_outer_shells =
          std::holds_alternative<std::vector<Distribution>>(
              variant_radial_distribution_outer_shells);
      const std::vector<double> radial_partitioning_outer_shells =
          multiple_outer_shells
              ? std::vector<double>{0.5 * (envelope_radius + outer_radius)}
              : std::vector<double>{};
      std::unordered_map<std::string, std::array<size_t, 3>> refinement{
          {"ObjectAShell", {{1, 1, 1}}},
          {"ObjectACube", {{1, 1, 1}}},
          {"ObjectBShell", {{1, 1, 1}}},
          {"ObjectBCube", {{1, 1, 1}}},
          {"Envelope", {{1, 1, 1}}},
          // Add some radial refinement in outer shell
          {"OuterShell0", {{1, 1, 4}}}};
      if (multiple_outer_shells) {
        refinement["OuterShell1"] = std::array{1_st, 1_st, 2_st};
      }
      if (not excise_interiorA) {
        refinement["ObjectAInterior"] = std::array<size_t, 3>{{1, 1, 1}};
      }
      if (not excise_interiorB) {
        refinement["ObjectBInterior"] = std::array<size_t, 3>{{1, 1, 1}};
      }
      CAPTURE(radial_partitioning_outer_shells);
      CAPTURE(variant_radial_distribution_outer_shells);
      CAPTURE(radial_distribution_envelope);
      const domain::creators::BinaryCompactObject binary_compact_object{
          Object{inner_radius_objectA, outer_radius_objectA, xcoord_objectA,
                 excise_interiorA ? std::make_optional(Excision{
                                        with_boundary_conditions
                                            ? create_inner_boundary_condition()
                                            : nullptr})
                                  : std::nullopt,
                 false},
          Object{inner_radius_objectB, outer_radius_objectB, xcoord_objectB,
                 excise_interiorB ? std::make_optional(Excision{
                                        with_boundary_conditions
                                            ? create_inner_boundary_condition()
                                            : nullptr})
                                  : std::nullopt,
                 false},
          center_of_mass_offset,
          envelope_radius,
          outer_radius,
          (excise_interiorA and excise_interiorB and opening_angle == 90)
              ? cube_scale
              : cube_scales[0],
          refinement,
          grid_points,
          use_equiangular_map,
          radial_distribution_envelope,
          radial_partitioning_outer_shells,
          variant_radial_distribution_outer_shells,
          opening_angle,
          false,
          std::nullopt,
          with_boundary_conditions ? create_outer_boundary_condition()
                                   : nullptr};

      const auto domain = TestHelpers::domain::creators::test_domain_creator(
          binary_compact_object, with_boundary_conditions);

      std::vector<std::string> expected_block_names{
          "ObjectAShellUpperZ",    "ObjectAShellLowerZ",
          "ObjectAShellUpperY",    "ObjectAShellLowerY",
          "ObjectAShellUpperX",    "ObjectAShellLowerX",
          "ObjectACubeUpperZ",     "ObjectACubeLowerZ",
          "ObjectACubeUpperY",     "ObjectACubeLowerY",
          "ObjectACubeUpperX",     "ObjectACubeLowerX",
          "ObjectBShellUpperZ",    "ObjectBShellLowerZ",
          "ObjectBShellUpperY",    "ObjectBShellLowerY",
          "ObjectBShellUpperX",    "ObjectBShellLowerX",
          "ObjectBCubeUpperZ",     "ObjectBCubeLowerZ",
          "ObjectBCubeUpperY",     "ObjectBCubeLowerY",
          "ObjectBCubeUpperX",     "ObjectBCubeLowerX",
          "EnvelopeUpperZLeft",    "EnvelopeUpperZRight",
          "EnvelopeLowerZLeft",    "EnvelopeLowerZRight",
          "EnvelopeUpperYLeft",    "EnvelopeUpperYRight",
          "EnvelopeLowerYLeft",    "EnvelopeLowerYRight",
          "EnvelopeUpperX",        "EnvelopeLowerX",
          "OuterShell0UpperZLeft", "OuterShell0UpperZRight",
          "OuterShell0LowerZLeft", "OuterShell0LowerZRight",
          "OuterShell0UpperYLeft", "OuterShell0UpperYRight",
          "OuterShell0LowerYLeft", "OuterShell0LowerYRight",
          "OuterShell0UpperX",     "OuterShell0LowerX"};
      std::unordered_map<std::string, std::unordered_set<std::string>>
          expected_block_groups{
              {"ObjectAShell",
               {"ObjectAShellLowerZ", "ObjectAShellUpperX",
                "ObjectAShellLowerX", "ObjectAShellUpperY",
                "ObjectAShellUpperZ", "ObjectAShellLowerY"}},
              {"ObjectBShell",
               {"ObjectBShellLowerZ", "ObjectBShellUpperX",
                "ObjectBShellLowerX", "ObjectBShellUpperY",
                "ObjectBShellUpperZ", "ObjectBShellLowerY"}},
              {"ObjectACube",
               {"ObjectACubeLowerY", "ObjectACubeLowerZ", "ObjectACubeUpperY",
                "ObjectACubeUpperX", "ObjectACubeUpperZ", "ObjectACubeLowerX"}},
              {"ObjectBCube",
               {"ObjectBCubeLowerY", "ObjectBCubeLowerZ", "ObjectBCubeUpperY",
                "ObjectBCubeUpperX", "ObjectBCubeUpperZ", "ObjectBCubeLowerX"}},
              {"Envelope",
               {"EnvelopeUpperZRight", "EnvelopeUpperX", "EnvelopeLowerZLeft",
                "EnvelopeLowerZRight", "EnvelopeUpperYRight",
                "EnvelopeLowerYRight", "EnvelopeUpperYLeft",
                "EnvelopeUpperZLeft", "EnvelopeLowerYLeft", "EnvelopeLowerX"}},
              {"OuterShell0",
               {"OuterShell0UpperZLeft", "OuterShell0UpperZRight",
                "OuterShell0LowerZLeft", "OuterShell0LowerZRight",
                "OuterShell0UpperYLeft", "OuterShell0UpperYRight",
                "OuterShell0LowerYLeft", "OuterShell0LowerYRight",
                "OuterShell0UpperX", "OuterShell0LowerX"}}};
      if (multiple_outer_shells) {
        const std::vector<std::string> shell_1_names = {
            "OuterShell1UpperZLeft", "OuterShell1UpperZRight",
            "OuterShell1LowerZLeft", "OuterShell1LowerZRight",
            "OuterShell1UpperYLeft", "OuterShell1UpperYRight",
            "OuterShell1LowerYLeft", "OuterShell1LowerYRight",
            "OuterShell1UpperX",     "OuterShell1LowerX"};
        expected_block_groups["OuterShell1"] = std::unordered_set<std::string>{
            shell_1_names.begin(), shell_1_names.end()};
        expected_block_names.insert(expected_block_names.end(),
                                    shell_1_names.begin(), shell_1_names.end());
      }
      if (not excise_interiorA) {
        expected_block_names.emplace_back("ObjectAInterior");
      }
      if (not excise_interiorB) {
        expected_block_names.emplace_back("ObjectBInterior");
      }
      CHECK(binary_compact_object.block_names() == expected_block_names);
      CHECK(binary_compact_object.block_groups() == expected_block_groups);
      std::unordered_map<std::string, ExcisionSphere<3>>
          expected_excision_spheres{};
      if (excise_interiorA) {
        expected_excision_spheres.emplace(
            "ExcisionSphereA",
            ExcisionSphere<3>{inner_radius_objectA,
                              tnsr::I<double, 3, Frame::Grid>{
                                  {xcoord_objectA, center_of_mass_offset[0],
                                   center_of_mass_offset[1]}},
                              {{0, Direction<3>::lower_zeta()},
                               {1, Direction<3>::lower_zeta()},
                               {2, Direction<3>::lower_zeta()},
                               {3, Direction<3>::lower_zeta()},
                               {4, Direction<3>::lower_zeta()},
                               {5, Direction<3>::lower_zeta()}}});
      }
      if (excise_interiorB) {
        expected_excision_spheres.emplace(
            "ExcisionSphereB",
            ExcisionSphere<3>{inner_radius_objectB,
                              tnsr::I<double, 3, Frame::Grid>{
                                  {xcoord_objectB, center_of_mass_offset[0],
                                   center_of_mass_offset[1]}},
                              {{12, Direction<3>::lower_zeta()},
                               {13, Direction<3>::lower_zeta()},
                               {14, Direction<3>::lower_zeta()},
                               {15, Direction<3>::lower_zeta()},
                               {16, Direction<3>::lower_zeta()},
                               {17, Direction<3>::lower_zeta()}}});
      }
      CHECK(domain.excision_spheres() == expected_excision_spheres);

      if (with_boundary_conditions) {
        using PeriodicBc = TestHelpers::domain::BoundaryConditions::
            TestPeriodicBoundaryCondition<3>;
        CHECK_THROWS_WITH(
            domain::creators::BinaryCompactObject(
                Object{
                    inner_radius_objectA, outer_radius_objectA, xcoord_objectA,
                    excise_interiorA ? std::make_optional(Excision{
                                           create_inner_boundary_condition()})
                                     : std::nullopt,
                    false},
                domain::creators::BinaryCompactObject<false>::Object{
                    inner_radius_objectB, outer_radius_objectB, xcoord_objectB,
                    excise_interiorB ? std::make_optional(Excision{
                                           create_inner_boundary_condition()})
                                     : std::nullopt,
                    false},
                center_of_mass_offset, envelope_radius, outer_radius,
                (excise_interiorA and excise_interiorB) ? cube_scale
                                                        : cube_scales[0],
                refinement, grid_points, use_equiangular_map,
                radial_distribution_envelope, radial_partitioning_outer_shells,
                variant_radial_distribution_outer_shells, opening_angle, false,
                std::nullopt, std::make_unique<PeriodicBc>(),
                Options::Context{false, {}, 1, 1}),
            Catch::Matchers::ContainsSubstring(
                "Cannot have periodic boundary "
                "conditions with a binary domain"));
        if (excise_interiorA or excise_interiorB) {
          CHECK_THROWS_WITH(
              domain::creators::BinaryCompactObject(
                  Object{inner_radius_objectA, outer_radius_objectA,
                         xcoord_objectA,
                         excise_interiorA ? std::make_optional(Excision{
                                                std::make_unique<PeriodicBc>()})
                                          : std::nullopt,
                         false},
                  Object{inner_radius_objectB, outer_radius_objectB,
                         xcoord_objectB,
                         excise_interiorB ? std::make_optional(Excision{
                                                std::make_unique<PeriodicBc>()})
                                          : std::nullopt,
                         false},
                  center_of_mass_offset, envelope_radius, outer_radius,
                  (excise_interiorA and excise_interiorB) ? cube_scale
                                                          : cube_scales[0],
                  refinement, grid_points, use_equiangular_map,
                  radial_distribution_envelope,
                  radial_partitioning_outer_shells,
                  variant_radial_distribution_outer_shells, opening_angle,
                  false, std::nullopt, create_outer_boundary_condition(),
                  Options::Context{false, {}, 1, 1}),
              Catch::Matchers::ContainsSubstring(
                  "Cannot have periodic boundary "
                  "conditions with a binary domain"));
          CHECK_THROWS_WITH(
              domain::creators::BinaryCompactObject(
                  Object{inner_radius_objectA, outer_radius_objectA,
                         xcoord_objectA,
                         excise_interiorA
                             ? std::make_optional(
                                   Excision{create_inner_boundary_condition()})
                             : std::nullopt,
                         false},
                  Object{inner_radius_objectB, outer_radius_objectB,
                         xcoord_objectB,
                         excise_interiorB
                             ? std::make_optional(
                                   Excision{create_inner_boundary_condition()})
                             : std::nullopt,
                         false},
                  center_of_mass_offset, envelope_radius, outer_radius,
                  (excise_interiorA and excise_interiorB) ? cube_scale
                                                          : cube_scales[0],
                  refinement, grid_points, use_equiangular_map,
                  radial_distribution_envelope,
                  radial_partitioning_outer_shells,
                  variant_radial_distribution_outer_shells, opening_angle,
                  false, std::nullopt, nullptr,
                  Options::Context{false, {}, 1, 1}),
              Catch::Matchers::ContainsSubstring(
                  "Must specify either both inner and outer boundary "
                  "conditions or neither."));
          CHECK_THROWS_WITH(
              domain::creators::BinaryCompactObject(
                  Object{inner_radius_objectA, outer_radius_objectA,
                         xcoord_objectA,
                         excise_interiorA
                             ? std::make_optional(Excision{nullptr})
                             : std::nullopt,
                         false},
                  Object{inner_radius_objectB, outer_radius_objectB,
                         xcoord_objectB,
                         excise_interiorB
                             ? std::make_optional(Excision{nullptr})
                             : std::nullopt,
                         false},
                  center_of_mass_offset, envelope_radius, outer_radius,
                  (excise_interiorA and excise_interiorB) ? cube_scale
                                                          : cube_scales[0],
                  refinement, grid_points, use_equiangular_map,
                  radial_distribution_envelope,
                  radial_partitioning_outer_shells,
                  variant_radial_distribution_outer_shells, opening_angle,
                  false, std::nullopt, create_outer_boundary_condition(),
                  Options::Context{false, {}, 1, 1}),
              Catch::Matchers::ContainsSubstring(
                  "Must specify either both inner and outer boundary "
                  "conditions or neither."));
        }
      }
    }
  }
}

std::string stringize(const bool t) { return t ? "true" : "false"; }

std::string create_option_string(
    const bool excise_A, const bool excise_B, const bool add_time_dependence,
    const bool use_logarithmic_map_AB, const bool use_equiangular_map,
    const size_t additional_refinement_outer,
    const size_t additional_refinement_A, const size_t additional_refinement_B,
    const double opening_angle, const bool add_boundary_condition) {
  const std::string cube_scale =
      (excise_A and excise_B and opening_angle == 90) ? "1.5" : "1.0";
  const std::string time_dependence{
      add_time_dependence
          ? ("  TimeDependentMaps:\n"
             "    GridCenters:\n"
             "      ScaleInspiralRateBy: 0.8\n"
             "      SpecEvolutionParametersPerlFile: "s +
             unit_test_src_path() +
             "/../InputFiles/GrMhd/GhValenciaDivClean/"
             "EvolutionParameters.perl\n"
             "    InitialTime: 1.0\n"
             "    ExpansionMap: \n"
             "      InitialValues: [1.0, -0.1, 0.0]\n"
             "      AsymptoticVelocityOuterBoundary: -0.1\n"
             "      DecayTimescaleOuterBoundary: 5.0\n"
             "    RotationMap:\n"
             "      InitialAngularVelocity: [0.0, 0.0, -0.2]\n"
             "    TranslationMap:\n"
             "      InitialValues: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], "
             "      [0.0, 0.0, 0.0]]\n"s
             "    SkewMap:\n"
             "      InitialValuesY: [0.0, -0.01, 0.0]\n"
             "      InitialValuesZ: [0.0, -0.01, 0.0]\n" +
             (excise_A ? "    ShapeMapA:\n"
                         "      LMax: 8\n"
                         "      CoefficientTruncationLimit: 0.\n"
                         "      InitialValues: Spherical\n"
                         "      SizeInitialValues: [0.0, -0.1, 0.01]\n"
                         "      TransitionEndsAtCube: false\n"s
                       : "    ShapeMapA: None\n"s) +
             (excise_B ? "    ShapeMapB:\n"
                         "      LMax: 8\n"
                         "      CoefficientTruncationLimit: 0.\n"
                         "      InitialValues: Spherical\n"
                         "      SizeInitialValues: [0.0, -0.2, 0.02]\n"
                         "      TransitionEndsAtCube: true"s
                       : "    ShapeMapB: None"s))
          : "  TimeDependentMaps: None"};
  const std::string interior_A{
      add_boundary_condition
          ? std::string{"    Interior:\n" +
                        std::string{excise_A
                                        ? "      ExciseWithBoundaryCondition:\n"
                                          "        TestBoundaryCondition:\n"
                                          "          Direction: lower-zeta\n"
                                          "          BlockId: 50\n"
                                        : "      Auto\n"}}
          : "    ExciseInterior: " + stringize(excise_A) + "\n"};
  const std::string interior_B{
      add_boundary_condition
          ? std::string{"    Interior:\n" +
                        std::string{excise_B
                                        ? "      ExciseWithBoundaryCondition:\n"
                                          "        TestBoundaryCondition:\n"
                                          "          Direction: lower-zeta\n"
                                          "          BlockId: 50\n"
                                        : "      Auto\n"}}
          : "    ExciseInterior: " + stringize(excise_B) + "\n"};
  const std::string outer_boundary_condition{
      add_boundary_condition ? std::string{"    BoundaryCondition:\n"
                                           "      TestBoundaryCondition:\n"
                                           "        Direction: upper-zeta\n"
                                           "        BlockId: 50\n"}
                             : ""};
  return "BinaryCompactObject:\n"
         "  ObjectA:\n"
         "    InnerRadius: 1.0\n"
         "    OuterRadius: 2.0\n"
         "    XCoord: 3.0\n" +
         interior_A +
         "    UseLogarithmicMap: " + stringize(use_logarithmic_map_AB) +
         "\n"
         "  ObjectB:\n"
         "    InnerRadius: 0.2\n"
         "    OuterRadius: 1.0\n"
         "    XCoord: -2.0\n" +
         interior_B +
         "    UseLogarithmicMap: " + stringize(use_logarithmic_map_AB) +
         "\n"
         "  CenterOfMassOffset: [0.1, 0.2]\n"
         "  Envelope:\n"
         "    Radius: 22.0\n"
         "    RadialDistribution: Projective\n"
         "  OuterShell:\n"
         "    Radius: 25.0\n"
         "    RadialPartitioning: [" +
         (excise_B ? "23.5" : "") +
         "]\n"
         "    RadialDistribution: " +
         (excise_B ? "[Logarithmic, Linear]" : "Linear") + "\n" +
         "    OpeningAngle: " + std::to_string(opening_angle) + "\n" +
         "    UseSphericalHarmonics: false\n" + outer_boundary_condition +
         "  InitialRefinement:\n" +
         (excise_A ? "" : "    ObjectAInterior: [1, 1, 1]\n") +
         (excise_B ? "" : "    ObjectBInterior: [1, 1, 1]\n") +
         "    ObjectAShell: [1, 1, " +
         std::to_string(1 + additional_refinement_A) +
         "]\n"
         "    ObjectBShell: [1, 1, " +
         std::to_string(1 + additional_refinement_B) +
         "]\n"
         "    ObjectACube: [1, 1, 1]\n"
         "    ObjectBCube: [1, 1, 1]\n"
         "    Envelope: [1, 1, 1]\n"
         "    OuterShell0: [1, 1, " +
         std::to_string(1 + additional_refinement_outer) + "]\n" +
         (excise_B ? "    OuterShell1: [1, 1, 0]\n" : "") +
         "  InitialGridPoints: 3\n" + "  CubeScale: " + cube_scale +
         "\n"
         "  UseEquiangularMap: " +
         stringize(use_equiangular_map) + "\n" + time_dependence;
}

void test_bns_domain_with_cubes() {
  INFO("BNS domain with cubes");

  MAKE_GENERATOR(gen);

  // ObjectA:
  constexpr double xcoord_objectA = 3.0;

  // ObjectB:
  constexpr double xcoord_objectB = -3.0;

  // CoM offset:
  constexpr std::array<double, 2> center_of_mass_offset{{0.1, 0.2}};

  // Envelope:
  constexpr double envelope_radius = 25.5;
  constexpr auto radial_distribution_envelope = Distribution::Projective;

  // Outer shell:
  constexpr double outer_radius = 32.4;
  constexpr double opening_angle = 90.0;

  // Cube length array with and without offsets:
  const std::array<double, 2> cube_scales = {{1.0, 1.5}};

  // Misc.:
  constexpr size_t grid_points = 3;
  constexpr bool use_equiangular_map = false;
  const auto radial_distribution_outer_shell = Distribution::Inverse;
  constexpr bool with_boundary_conditions = true;

  std::unordered_map<std::string, std::array<size_t, 3>> refinement{
      {"ObjectA", {{1, 1, 1}}},
      {"ObjectB", {{1, 1, 1}}},
      {"Envelope", {{1, 1, 1}}},
      {"OuterShell0", {{1, 1, 4}}},
      {"OuterShell1", {{1, 1, 2}}}};

  for (const auto cube_scale : cube_scales) {
    const domain::creators::BinaryCompactObject binary_compact_object{
        CartesianCubeAtXCoord{xcoord_objectA},
        CartesianCubeAtXCoord{xcoord_objectB},
        center_of_mass_offset,
        envelope_radius,
        outer_radius,
        cube_scale,
        refinement,
        grid_points,
        use_equiangular_map,
        radial_distribution_envelope,
        std::vector<double>{0.49 * (envelope_radius + outer_radius)},
        radial_distribution_outer_shell,
        opening_angle,
        false,
        std::nullopt,
        create_outer_boundary_condition()};

    const auto domain = TestHelpers::domain::creators::test_domain_creator(
        binary_compact_object, with_boundary_conditions);

    std::vector<std::string> expected_block_names{"ObjectA",
                                                  "ObjectB",
                                                  "EnvelopeUpperZLeft",
                                                  "EnvelopeUpperZRight",
                                                  "EnvelopeLowerZLeft",
                                                  "EnvelopeLowerZRight",
                                                  "EnvelopeUpperYLeft",
                                                  "EnvelopeUpperYRight",
                                                  "EnvelopeLowerYLeft",
                                                  "EnvelopeLowerYRight",
                                                  "EnvelopeUpperX",
                                                  "EnvelopeLowerX",
                                                  "OuterShell0UpperZLeft",
                                                  "OuterShell0UpperZRight",
                                                  "OuterShell0LowerZLeft",
                                                  "OuterShell0LowerZRight",
                                                  "OuterShell0UpperYLeft",
                                                  "OuterShell0UpperYRight",
                                                  "OuterShell0LowerYLeft",
                                                  "OuterShell0LowerYRight",
                                                  "OuterShell0UpperX",
                                                  "OuterShell0LowerX",
                                                  "OuterShell1UpperZLeft",
                                                  "OuterShell1UpperZRight",
                                                  "OuterShell1LowerZLeft",
                                                  "OuterShell1LowerZRight",
                                                  "OuterShell1UpperYLeft",
                                                  "OuterShell1UpperYRight",
                                                  "OuterShell1LowerYLeft",
                                                  "OuterShell1LowerYRight",
                                                  "OuterShell1UpperX",
                                                  "OuterShell1LowerX"};
    std::unordered_map<std::string, std::unordered_set<std::string>>
        expected_block_groups{
            {"Envelope",
             {"EnvelopeUpperZRight", "EnvelopeUpperX", "EnvelopeLowerZLeft",
              "EnvelopeLowerZRight", "EnvelopeUpperYRight",
              "EnvelopeLowerYRight", "EnvelopeUpperYLeft", "EnvelopeUpperZLeft",
              "EnvelopeLowerYLeft", "EnvelopeLowerX"}},
            {"OuterShell0",
             {"OuterShell0UpperZLeft", "OuterShell0UpperZRight",
              "OuterShell0LowerZLeft", "OuterShell0LowerZRight",
              "OuterShell0UpperYLeft", "OuterShell0UpperYRight",
              "OuterShell0LowerYLeft", "OuterShell0LowerYRight",
              "OuterShell0UpperX", "OuterShell0LowerX"}},
            {"OuterShell1",
             {"OuterShell1UpperZLeft", "OuterShell1UpperZRight",
              "OuterShell1LowerZLeft", "OuterShell1LowerZRight",
              "OuterShell1UpperYLeft", "OuterShell1UpperYRight",
              "OuterShell1LowerYLeft", "OuterShell1LowerYRight",
              "OuterShell1UpperX", "OuterShell1LowerX"}}};
    CHECK(binary_compact_object.block_names() == expected_block_names);
    CHECK(binary_compact_object.block_groups() == expected_block_groups);
  }
}

void test_bbh_time_dependent_factory(const bool with_boundary_conditions,
                                     const bool with_time_dependence,
                                     const bool excise_B) {
  INFO("BBH time dependent factory");
  CAPTURE(with_boundary_conditions);
  CAPTURE(with_time_dependence);
  CAPTURE(excise_B);
  const auto binary_compact_object = [&with_boundary_conditions,
                                      &with_time_dependence, &excise_B]() {
    if (with_boundary_conditions) {
      return TestHelpers::test_option_tag<domain::OptionTags::DomainCreator<3>,
                                          Metavariables<3, true>>(
          create_option_string(true, excise_B, with_time_dependence, false,
                               true, 0, 0, 0, 120.0, with_boundary_conditions));
    } else {
      return TestHelpers::test_option_tag<domain::OptionTags::DomainCreator<3>,
                                          Metavariables<3, false>>(
          create_option_string(true, excise_B, with_time_dependence, false,
                               true, 0, 0, 0, 120.0, with_boundary_conditions));
    }
  }();

  const std::vector<double> times_to_check{{1., 2.3}};
  const auto domain = TestHelpers::domain::creators::test_domain_creator(
      *binary_compact_object, with_boundary_conditions, false, times_to_check);

  const auto& excision_spheres = domain.excision_spheres();

  std::unordered_map<std::string, ExcisionSphere<3>>
      expected_excision_spheres{};
  expected_excision_spheres.emplace(
      "ExcisionSphereA",
      ExcisionSphere<3>{1.0,
                        tnsr::I<double, 3, Frame::Grid>{{3.0, 0.1, 0.2}},
                        {{0, Direction<3>::lower_zeta()},
                         {1, Direction<3>::lower_zeta()},
                         {2, Direction<3>::lower_zeta()},
                         {3, Direction<3>::lower_zeta()},
                         {4, Direction<3>::lower_zeta()},
                         {5, Direction<3>::lower_zeta()}}});
  if (with_time_dependence) {
    // Unfortunately, it'd be very hard to create the grid to inertial map
    // necessary for the excision outside of the TimeDependentOptions class so
    // we just clone the actual one here.
    expected_excision_spheres.at("ExcisionSphereA")
        .inject_time_dependent_maps(excision_spheres.at("ExcisionSphereA")
                                        .moving_mesh_grid_to_inertial_map()
                                        .get_clone());
  }
  if (excise_B) {
    expected_excision_spheres.emplace(
        "ExcisionSphereB",
        ExcisionSphere<3>{0.2,
                          tnsr::I<double, 3, Frame::Grid>{{-2.0, 0.1, 0.2}},
                          {{12, Direction<3>::lower_zeta()},
                           {13, Direction<3>::lower_zeta()},
                           {14, Direction<3>::lower_zeta()},
                           {15, Direction<3>::lower_zeta()},
                           {16, Direction<3>::lower_zeta()},
                           {17, Direction<3>::lower_zeta()}}});
    if (with_time_dependence) {
      // Unfortunately, it'd be very hard to create the grid to inertial map
      // necessary for the excision outside of the TimeDependentOptions class so
      // we just clone the actual one here.
      expected_excision_spheres.at("ExcisionSphereB")
          .inject_time_dependent_maps(excision_spheres.at("ExcisionSphereB")
                                          .moving_mesh_grid_to_inertial_map()
                                          .get_clone());
    }
  }

  CHECK(excision_spheres == expected_excision_spheres);

  const auto check_excision_sphere_map =
      [&binary_compact_object](const ExcisionSphere<3>& excision_sphere) {
        const double time = 1.0;
        // Taken from option string above
        const auto functions_of_time =
            binary_compact_object->functions_of_time();
        const auto& center = excision_sphere.center();
        const auto& map = excision_sphere.moving_mesh_grid_to_inertial_map();

        const auto mapped_point = map(center, time, functions_of_time);

        // Should be same point
        for (size_t i = 0; i < 3; i++) {
          CHECK(center.get(i) == approx(mapped_point.get(i)));
        }
      };

  if (with_time_dependence) {
    check_excision_sphere_map(excision_spheres.at("ExcisionSphereA"));
    if (excise_B) {
      check_excision_sphere_map(excision_spheres.at("ExcisionSphereB"));
    }
    const auto functions_of_time = binary_compact_object->functions_of_time();
    CHECK(functions_of_time.find("GridCenters") != functions_of_time.end());
  }
}

void test_binary_factory() {
  MAKE_GENERATOR(gen);
  const auto check_impl = [](const std::string& opt_string,
                             const bool with_boundary_conditions) {
    const auto binary_compact_object = [&opt_string,
                                        &with_boundary_conditions]() {
      if (with_boundary_conditions) {
        return TestHelpers::test_option_tag<
            domain::OptionTags::DomainCreator<3>, Metavariables<3, true>>(
            opt_string);
      } else {
        return TestHelpers::test_option_tag<
            domain::OptionTags::DomainCreator<3>, Metavariables<3, false>>(
            opt_string);
      }
    }();
    TestHelpers::domain::creators::test_domain_creator(
        *binary_compact_object, with_boundary_conditions);
  };
  for (const auto& [excise_A, excise_B, use_log_maps, use_equiangular_map,
                    additional_refinement_outer, additional_refinement_A,
                    additional_refinement_B, opening_angle,
                    with_boundary_conds] :
       random_sample<5>(
           cartesian_product(make_array(true, false), make_array(true, false),
                             make_array(true, false), make_array(true, false),
                             make_array(0_st, 1_st), make_array(0_st, 2_st),
                             make_array(0_st, 3_st),
                             make_array(60.0, 90.0, 120.0),
                             make_array(true, false)),
           make_not_null(&gen))) {
    if (use_log_maps and not(excise_A and excise_B)) {
      // Log maps in the object interiors only work with excisions
      continue;
    }
    check_impl(create_option_string(
                   excise_A, excise_B, false, use_log_maps, use_equiangular_map,
                   additional_refinement_outer, additional_refinement_A,
                   additional_refinement_B, opening_angle, with_boundary_conds),
               with_boundary_conds);
  }
}

void test_parse_errors() {
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{20.0},
          Distribution::Linear, 120.0, false, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "First radial partition must be larger than the envelope radius"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{40.0},
          Distribution::Linear, 120.0, false, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "Last radial partition must be smaller than the outer radius"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{28.0, 28.0},
          Distribution::Linear, 120.0, false, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "Radial partitioning contains duplicate element"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{28.0, 29.0},
          std::vector{Distribution::Linear}, 120.0, false, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "Specify a 'RadialDistribution' for every spherical shell."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "The x-coordinate of ObjectA's center is expected to be positive."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "The x-coordinate of ObjectB's center is expected to be negative."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 8.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -7.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "The radius for the enveloping cube is too "
          "small! The Frustums will be malformed."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 8.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -7.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 0.5, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "The cube length should be greater than or equal to the initial "
          "separation between the two objects."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{1.5, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "ObjectB's inner radius must be less than its outer radius."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{3.3, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "ObjectA's inner radius must be less than its outer radius."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "ObjectA's outer radius is too large for the given separation,  try "
          "using 0.8"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "ObjectB's outer radius is too large for the given separation,  try "
          "using 0.8"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 0.8, -1.0, std::nullopt, true},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, true, 6_st,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "Using a logarithmically spaced radial grid in the "
          "part of Layer 1 enveloping Object B requires excising the interior "
          "of Object B"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 0.8, 1.0, std::nullopt, true},
          Object{0.5, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "Using a logarithmically spaced radial grid in the "
          "part of Layer 1 enveloping Object A requires excising the interior "
          "of Object A"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 0.8, 1.0, false, false},
          Object{0.5, 0.8, -1.0, false, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.2, 2_st, 6_st),
      Catch::Matchers::ContainsSubstring(
          "A filled object cannot be offset within its cube."));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0,
          std::vector<std::array<size_t, 3>>{}, 6_st, true,
          Distribution::Projective, std::vector<double>{}, Distribution::Linear,
          120.0, false, std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring("Invalid 'InitialRefinement'"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st,
          std::vector<std::array<size_t, 3>>{}, true, Distribution::Projective,
          std::vector<double>{}, Distribution::Linear, 120.0, false,
          std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring("Invalid 'InitialGridPoints'"));
  // Misuse of SH types when SH is disabled
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0, 2_st,
          std::unordered_map<std::string, std::variant<std::array<size_t, 3>,
                                                       std::array<size_t, 2>>>{
              {"OuterShell", std::array<size_t, 2>{5, 4}}},
          true, Distribution::Projective, std::vector<double>{},
          Distribution::Linear, 120.0, false, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "only valid when OuterShell.UseSphericalHarmonics is enabled"));
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
          Object{0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.1, 0.2}}, 25.5, 32.4, 1.0,
          std::unordered_map<std::string,
                             std::variant<std::array<size_t, 3>, size_t>>{
              {"OuterShell", size_t{2}}},
          6_st, true, Distribution::Projective, std::vector<double>{},
          Distribution::Linear, 120.0, false, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "only valid when OuterShell.UseSphericalHarmonics is enabled"));
  // Envelope layers
  using BinaryCompactObject = domain::creators::BinaryCompactObject<false>;
  const auto create_layered =
      [](const BinaryCompactObject::EnvelopeRadius::type& radii,
         const BinaryCompactObject::RadialDistributionEnvelope::type&
             distribution = Distribution::Linear,
         const double opening_angle = 120.0,
         const BinaryCompactObject::InitialRefinement::type& refinement =
             2_st) {
        return BinaryCompactObject(
            Object{0.5, 0.8, 1.0, {{create_inner_boundary_condition()}}, false},
            Object{
                0.3, 0.8, -1.0, {{create_inner_boundary_condition()}}, false},
            {{0.1, 0.2}}, radii, 32.4, 1.0, refinement, 6_st, false,
            distribution, {}, Distribution::Linear, opening_angle, false,
            std::nullopt, create_outer_boundary_condition(),
            Options::Context{false, {}, 1, 1});
      };
  using Catch::Matchers::ContainsSubstring;
  CHECK_THROWS_WITH(create_layered(std::vector<double>{}),
                    ContainsSubstring("at least one envelope radius"));
  CHECK_THROWS_WITH(create_layered(std::vector{
                        15.0, std::numeric_limits<double>::infinity()}),
                    ContainsSubstring("layer 1 must be finite"));
  for (const double radius : {14.0, 15.0}) {
    CHECK_THROWS_WITH(
        create_layered(std::vector{15.0, radius, 25.0}),
        ContainsSubstring("at layer 1 must exceed the preceding radius 15"));
  }
  CHECK_THROWS_WITH(
      create_layered(std::vector{15.0, 25.5, 20.0}),
      ContainsSubstring("at layer 2 must exceed the preceding radius 25.5"));
  CHECK_THROWS_WITH(create_layered(std::vector{3.0, 25.5}),
                    ContainsSubstring("outer radius of envelope layer 0 is 3"));
  CHECK_THROWS_WITH(
      create_layered(std::vector{5.0, 25.5}, Distribution::Linear, 20.0),
      ContainsSubstring("too small for OpeningAngle 20"));
  CHECK_THROWS_WITH(
      create_layered(std::vector{15.0, 25.5}, Distribution::Linear, 180.0),
      ContainsSubstring("OpeningAngle must be strictly between"));
  CHECK_THROWS_WITH(
      create_layered(std::vector{15.0, 32.4}),
      ContainsSubstring(
          "outer radius must be larger than the envelope radius"));
  CHECK_THROWS_WITH(create_layered(std::vector{15.0, 25.5},
                                   std::vector{Distribution::Linear}),
                    ContainsSubstring("1 entries for 2 envelope layers"));
  CHECK_THROWS_WITH(
      create_layered(std::vector{15.0, 25.5}, Distribution::Projective),
      ContainsSubstring("Projective of envelope layer 1"));
  CHECK_THROWS_WITH(create_layered(25.5, Distribution::Inverse),
                    ContainsSubstring("Inverse of envelope layer 0"));
  std::unordered_map<std::string, std::array<size_t, 3>> refinement{
      {"ObjectAShell", {1, 1, 1}},  {"ObjectACube", {1, 1, 1}},
      {"ObjectBShell", {1, 1, 1}},  {"ObjectBCube", {1, 1, 1}},
      {"EnvelopBlock0", {1, 1, 1}}, {"OuterShell0", {1, 1, 1}}};
  CHECK_THROWS_WITH(create_layered(std::vector{15.0, 25.5},
                                   Distribution::Linear, 120.0, refinement),
                    ContainsSubstring("You supplied 44 values"));
  refinement.emplace("Envelope", make_array<3>(1_st));
  CHECK_THROWS_WITH(create_layered(std::vector{15.0, 25.5},
                                   Distribution::Linear, 120.0, refinement),
                    ContainsSubstring("Duplicate block name"));
  // Note: the boundary condition-related parse errors are checked in the
  // test_connectivity function.
}

void test_spherical_harmonics_wavezone() {
  INFO("Test BinaryCompactObject with OuterShell.UseSphericalHarmonics=true");
  // Both objects excised, no radial partitioning -> 1 SH outer shell block.
  // Block count: 24 (object shells+cubes) + 10 (envelope) + 1 (SH shell) = 35.
  using GridPointsMap = std::unordered_map<
      std::string, std::variant<std::array<size_t, 3>, std::array<size_t, 2>>>;
  using RefinementMap =
      std::unordered_map<std::string,
                         std::variant<std::array<size_t, 3>, size_t>>;
  const domain::creators::BinaryCompactObject bco_sh{
      Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
      Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
      std::array<double, 2>{{0.0, 0.0}},
      25.5,
      32.4,
      1.0,
      RefinementMap{{"ObjectAShell", std::array<size_t, 3>{1, 1, 1}},
                    {"ObjectACube", std::array<size_t, 3>{1, 1, 1}},
                    {"ObjectBShell", std::array<size_t, 3>{1, 1, 1}},
                    {"ObjectBCube", std::array<size_t, 3>{1, 1, 1}},
                    {"Envelope", std::array<size_t, 3>{1, 1, 1}},
                    {"OuterShell0", size_t{2}}},
      GridPointsMap{{"ObjectAShell", std::array<size_t, 3>{3, 3, 3}},
                    {"ObjectACube", std::array<size_t, 3>{3, 3, 3}},
                    {"ObjectBShell", std::array<size_t, 3>{3, 3, 3}},
                    {"ObjectBCube", std::array<size_t, 3>{3, 3, 3}},
                    {"Envelope", std::array<size_t, 3>{3, 3, 3}},
                    {"OuterShell0", std::array<size_t, 2>{4, 7}}},
      true,
      Distribution::Projective,
      std::vector<double>{},
      Distribution::Linear,
      120.0,
      true,
      std::nullopt,
      create_outer_boundary_condition()};

  // Check block count: 35 total (24 object + 10 envelope + 1 SH shell).
  CHECK(bco_sh.block_names().size() == 35);

  // SH outer shell is a single block named "OuterShell0" (not in any group).
  CHECK(bco_sh.block_names()[34] == "OuterShell0");
  CHECK(not bco_sh.block_groups().contains("OuterShell0"));

  // initial_extents: OuterShell0 stores ell internally ({4, 7, 7}) and
  // converts to collocation points on read: {4, 7+1, 2*7+1} = {4, 8, 15}.
  const auto extents = bco_sh.initial_extents();
  REQUIRE(extents.size() == 35);
  CHECK(extents[34] == std::array<size_t, 3>{4, 8, 15});

  // initial_refinement: OuterShell0 should be {2, 0, 0}.
  const auto refinement = bco_sh.initial_refinement_levels();
  REQUIRE(refinement.size() == 35);
  CHECK(refinement[34] == std::array<size_t, 3>{2, 0, 0});

  // external_boundary_conditions: outer BC on upper_xi of block 34.
  const auto bcs = bco_sh.external_boundary_conditions();
  REQUIRE(bcs.size() == 35);
  CHECK(bcs[34].count(Direction<3>::upper_xi()) == 1);
  // No boundary condition on upper_zeta for the SH shell block.
  CHECK(bcs[34].count(Direction<3>::upper_zeta()) == 0);

  // Verify the domain can be constructed and inspect neighbor topology.
  const auto domain_sh = bco_sh.create_domain();
  const auto& blocks = domain_sh.blocks();
  REQUIRE(blocks.size() == 35);

  // OuterShell0 (block 34): lower_xi has 10 envelope neighbors (non-conforming)
  // and no upper_xi neighbor (only 1 shell).
  const auto& sh_block = blocks[34];
  CHECK(sh_block.neighbors().count(Direction<3>::lower_xi()) == 1);
  CHECK(sh_block.neighbors().at(Direction<3>::lower_xi()).ids().size() == 10);
  CHECK(sh_block.neighbors().count(Direction<3>::upper_xi()) == 0);

  // Each envelope block (24-33): upper_zeta should point to block 34.
  for (size_t j = 24; j < 34; ++j) {
    CAPTURE(j);
    CHECK(blocks[j].neighbors().count(Direction<3>::upper_zeta()) == 1);
    CHECK(*blocks[j].neighbors().at(Direction<3>::upper_zeta()).ids().begin() ==
          34);
  }

  // Check orientations at the envelope<->shell boundary.
  // Shell's xi = frustum's zeta (radial); angular axes use self().
  const OrientationMap<3> expected_shell_to_frustum{
      {{Direction<3>::upper_zeta(), Direction<3>::self(),
        Direction<3>::self()}}};
  const auto expected_frustum_to_shell =
      expected_shell_to_frustum.inverse_map();
  const auto& lower_xi_neighbors =
      sh_block.neighbors().at(Direction<3>::lower_xi());
  for (size_t j = 24; j < 34; ++j) {
    CAPTURE(j);
    CHECK(lower_xi_neighbors.orientation(j) == expected_shell_to_frustum);
  }
  for (size_t j = 24; j < 34; ++j) {
    CAPTURE(j);
    const auto& uz_neighbors =
        blocks[j].neighbors().at(Direction<3>::upper_zeta());
    CHECK(uz_neighbors.orientation(34) == expected_frustum_to_shell);
  }

  // 2-shell test: add a radial partition and verify the shell-to-shell
  // neighbor.
  const domain::creators::BinaryCompactObject bco_sh2{
      Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
      Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
      std::array<double, 2>{{0.0, 0.0}},
      25.5,
      32.4,
      1.0,
      RefinementMap{{"ObjectAShell", std::array<size_t, 3>{1, 1, 1}},
                    {"ObjectACube", std::array<size_t, 3>{1, 1, 1}},
                    {"ObjectBShell", std::array<size_t, 3>{1, 1, 1}},
                    {"ObjectBCube", std::array<size_t, 3>{1, 1, 1}},
                    {"Envelope", std::array<size_t, 3>{1, 1, 1}},
                    {"OuterShell0", size_t{2}},
                    {"OuterShell1", size_t{2}}},
      GridPointsMap{{"ObjectAShell", std::array<size_t, 3>{3, 3, 3}},
                    {"ObjectACube", std::array<size_t, 3>{3, 3, 3}},
                    {"ObjectBShell", std::array<size_t, 3>{3, 3, 3}},
                    {"ObjectBCube", std::array<size_t, 3>{3, 3, 3}},
                    {"Envelope", std::array<size_t, 3>{3, 3, 3}},
                    {"OuterShell0", std::array<size_t, 2>{4, 7}},
                    {"OuterShell1", std::array<size_t, 2>{4, 7}}},
      true,
      Distribution::Projective,
      std::vector<double>{28.0},
      Distribution::Linear,
      120.0,
      true,
      std::nullopt,
      create_outer_boundary_condition()};

  const auto domain_sh2 = bco_sh2.create_domain();
  const auto& blocks2 = domain_sh2.blocks();
  REQUIRE(blocks2.size() == 36);

  // OuterShell0 (block 34): lower_xi -> 10 envelope blocks, upper_xi -> {35}.
  CHECK(blocks2[34].neighbors().count(Direction<3>::lower_xi()) == 1);
  CHECK(blocks2[34].neighbors().at(Direction<3>::lower_xi()).ids().size() ==
        10);
  CHECK(blocks2[34].neighbors().count(Direction<3>::upper_xi()) == 1);
  CHECK(*blocks2[34].neighbors().at(Direction<3>::upper_xi()).ids().begin() ==
        35);

  // OuterShell1 (block 35): lower_xi -> {34}, no upper_xi.
  CHECK(blocks2[35].neighbors().count(Direction<3>::lower_xi()) == 1);
  CHECK(*blocks2[35].neighbors().at(Direction<3>::lower_xi()).ids().begin() ==
        34);
  CHECK(blocks2[35].neighbors().count(Direction<3>::upper_xi()) == 0);

  // external_boundary_conditions for 2-shell case: outer BC on upper_xi of
  // block 35 (outermost shell); block 34 has no upper_xi BC.
  const auto bcs2 = bco_sh2.external_boundary_conditions();
  REQUIRE(bcs2.size() == 36);
  CHECK(bcs2[35].count(Direction<3>::upper_xi()) == 1);
  CHECK(bcs2[34].count(Direction<3>::upper_xi()) == 0);

  // Error cases: strict validation rejects invalid SH block input.
  // Convenience maps used in several tests below.
  const RefinementMap valid_refinement{
      {"ObjectAShell", std::array<size_t, 3>{1, 1, 1}},
      {"ObjectACube", std::array<size_t, 3>{1, 1, 1}},
      {"ObjectBShell", std::array<size_t, 3>{1, 1, 1}},
      {"ObjectBCube", std::array<size_t, 3>{1, 1, 1}},
      {"Envelope", std::array<size_t, 3>{1, 1, 1}},
      {"OuterShell0", size_t{2}}};
  const GridPointsMap valid_grid_points{
      {"ObjectAShell", std::array<size_t, 3>{3, 3, 3}},
      {"ObjectACube", std::array<size_t, 3>{3, 3, 3}},
      {"ObjectBShell", std::array<size_t, 3>{3, 3, 3}},
      {"ObjectBCube", std::array<size_t, 3>{3, 3, 3}},
      {"Envelope", std::array<size_t, 3>{3, 3, 3}},
      {"OuterShell0", std::array<size_t, 2>{4, 7}}};
  // Global scalar refinement (non-zero) -> post-expansion angular error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0, 1_st,
          valid_grid_points, true, Distribution::Projective,
          std::vector<double>{}, Distribution::Linear, 120.0, true,
          std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "angular h-refinement is not supported"));
  // Global scalar grid points (ell too small) -> post-expansion ell>=6 error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0, valid_refinement,
          4_st, true, Distribution::Projective, std::vector<double>{},
          Distribution::Linear, 120.0, true, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring("at least ell=6"));
  // Per-block [radial_points, L_max] with L_max < 6 -> post-expansion
  // ell>=6 error. This is the canonical user-facing path to this error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0, valid_refinement,
          GridPointsMap{{"ObjectAShell", std::array<size_t, 3>{3, 3, 3}},
                        {"ObjectACube", std::array<size_t, 3>{3, 3, 3}},
                        {"ObjectBShell", std::array<size_t, 3>{3, 3, 3}},
                        {"ObjectBCube", std::array<size_t, 3>{3, 3, 3}},
                        {"Envelope", std::array<size_t, 3>{3, 3, 3}},
                        {"OuterShell0", std::array<size_t, 2>{4, 5}}},
          true, Distribution::Projective, std::vector<double>{},
          Distribution::Linear, 120.0, true, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring("at least ell=6"));
  // Global array<3> with l_max != m_max -> post-expansion single-ell error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0, valid_refinement,
          std::array<size_t, 3>{4, 8, 10}, true, Distribution::Projective,
          std::vector<double>{}, Distribution::Linear, 120.0, true,
          std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring("specified by a single ell"));
  // Map refinement with array<3> for OuterShell0 -> pre-expansion error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0,
          RefinementMap{{"ObjectAShell", std::array<size_t, 3>{1, 1, 1}},
                        {"ObjectACube", std::array<size_t, 3>{1, 1, 1}},
                        {"ObjectBShell", std::array<size_t, 3>{1, 1, 1}},
                        {"ObjectBCube", std::array<size_t, 3>{1, 1, 1}},
                        {"Envelope", std::array<size_t, 3>{1, 1, 1}},
                        {"OuterShell0", std::array<size_t, 3>{2, 0, 0}}},
          valid_grid_points, true, Distribution::Projective,
          std::vector<double>{}, Distribution::Linear, 120.0, true,
          std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "Specify its refinement as a single number"));
  // Map grid points with array<3> for OuterShell0 -> pre-expansion error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0, valid_refinement,
          GridPointsMap{{"ObjectAShell", std::array<size_t, 3>{3, 3, 3}},
                        {"ObjectACube", std::array<size_t, 3>{3, 3, 3}},
                        {"ObjectBShell", std::array<size_t, 3>{3, 3, 3}},
                        {"ObjectBCube", std::array<size_t, 3>{3, 3, 3}},
                        {"Envelope", std::array<size_t, 3>{3, 3, 3}},
                        {"OuterShell0", std::array<size_t, 3>{4, 8, 15}}},
          true, Distribution::Projective, std::vector<double>{},
          Distribution::Linear, 120.0, true, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "Specify its grid points as [radial_points, L_max]"));
  // Map refinement with size_t on a non-SH block -> pre-expansion error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0,
          RefinementMap{{"Envelope", size_t{1}}, {"OuterShell0", size_t{2}}},
          valid_grid_points, true, Distribution::Projective,
          std::vector<double>{}, Distribution::Linear, 120.0, true,
          std::nullopt, create_outer_boundary_condition(),
          Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "only valid for spherical-harmonic outer-shell blocks"));
  // Map grid points with array<2> on a non-SH block -> pre-expansion error.
  CHECK_THROWS_WITH(
      domain::creators::BinaryCompactObject(
          Object{0.3, 1.0, 3.0, {{create_inner_boundary_condition()}}, false},
          Object{0.5, 1.0, -3.0, {{create_inner_boundary_condition()}}, false},
          std::array<double, 2>{{0.0, 0.0}}, 25.5, 32.4, 1.0, valid_refinement,
          GridPointsMap{{"Envelope", std::array<size_t, 2>{3, 4}},
                        {"OuterShell0", std::array<size_t, 2>{4, 7}}},
          true, Distribution::Projective, std::vector<double>{},
          Distribution::Linear, 120.0, true, std::nullopt,
          create_outer_boundary_condition(), Options::Context{false, {}, 1, 1}),
      Catch::Matchers::ContainsSubstring(
          "only valid for spherical-harmonic outer-shell blocks"));
}

// The spherical-harmonic wavezone with filled object interiors and a
// time-dependent rotation and expansion without translation: block layout,
// spherical-harmonic mesh of the wavezone, connectivity of the reindexed
// interior cubes, and the rigid and transition RotScaleTrans maps of every
// block, compared to independently constructed maps. The domain is built with
// a single envelope layer (in scalar and list syntax) and with an additional
// envelope layer of spherical wedges, which moves rigidly with the rest of the
// envelope.
void test_spherical_harmonics_wavezone_time_dependent(const bool add_layer) {
  INFO(
      "OuterShell.UseSphericalHarmonics with filled interiors and moving maps");
  using GridPointsMap = std::unordered_map<
      std::string, std::variant<std::array<size_t, 3>, std::array<size_t, 2>>>;
  using RefinementMap =
      std::unordered_map<std::string,
                         std::variant<std::array<size_t, 3>, size_t>>;
  using RotScaleTrans = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
  using BinaryCompactObject = domain::creators::BinaryCompactObject<false>;
  const double initial_time = 0.5;
  const double envelope_radius = 25.5;
  const double outer_radius = 32.4;
  BinaryCompactObject::EnvelopeRadius::type envelope_radii = envelope_radius;
  BinaryCompactObject::RadialDistributionEnvelope::type distributions =
      Distribution::Projective;
  if (add_layer) {
    envelope_radii = std::vector{15.0, envelope_radius};
    distributions = std::vector{Distribution::Projective, Distribution::Linear};
  }
  CAPTURE(add_layer);
  const size_t shell_id = add_layer ? 44 : 34;
  const domain::creators::BinaryCompactObject bco{
      Object{0.3, 1.0, 3.0, std::optional<Excision>{}, false},
      Object{0.5, 1.0, -3.0, std::optional<Excision>{}, false},
      std::array<double, 2>{{0.0, 0.0}},
      envelope_radii,
      outer_radius,
      1.0,
      RefinementMap{{"ObjectAShell", std::array<size_t, 3>{0, 0, 0}},
                    {"ObjectACube", std::array<size_t, 3>{0, 0, 0}},
                    {"ObjectBShell", std::array<size_t, 3>{0, 0, 0}},
                    {"ObjectBCube", std::array<size_t, 3>{0, 0, 0}},
                    {"ObjectAInterior", std::array<size_t, 3>{0, 0, 0}},
                    {"ObjectBInterior", std::array<size_t, 3>{0, 0, 0}},
                    {"Envelope", std::array<size_t, 3>{0, 0, 0}},
                    {"OuterShell0", size_t{1}}},
      GridPointsMap{{"ObjectAShell", std::array<size_t, 3>{4, 4, 4}},
                    {"ObjectACube", std::array<size_t, 3>{4, 4, 4}},
                    {"ObjectBShell", std::array<size_t, 3>{4, 4, 4}},
                    {"ObjectBCube", std::array<size_t, 3>{4, 4, 4}},
                    {"ObjectAInterior", std::array<size_t, 3>{4, 4, 4}},
                    {"ObjectBInterior", std::array<size_t, 3>{4, 4, 4}},
                    {"Envelope", std::array<size_t, 3>{4, 4, 4}},
                    {"OuterShell0", std::array<size_t, 2>{5, 8}}},
      true,
      distributions,
      std::vector<double>{},
      Distribution::Linear,
      120.0,
      true,
      domain::creators::bco::TimeDependentMapOptions<false>{
          initial_time,
          domain::creators::time_dependent_options::ExpansionMapOptions<false>{
              {{1.0, -0.02, 0.003}}, 50.0, -1.0e-3},
          domain::creators::time_dependent_options::RotationMapOptions<false>{
              {{0.01, -0.02, 0.3}}},
          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt},
      create_outer_boundary_condition()};

  // Blocks: 12 per object, 10 per envelope layer, 1 wavezone shell, then the
  // two interior cubes after the wavezone.
  const auto& names = bco.block_names();
  REQUIRE(names.size() == shell_id + 3);
  CHECK(names[33] == "EnvelopeLowerX");
  CHECK(names[shell_id - 1] ==
        (add_layer ? "EnvelopBlock1LowerX" : "EnvelopeLowerX"));
  CHECK(names[shell_id] == "OuterShell0");
  CHECK(names[shell_id + 1] == "ObjectAInterior");
  CHECK(names[shell_id + 2] == "ObjectBInterior");
  CHECK(bco.initial_extents()[shell_id] == std::array<size_t, 3>{5, 9, 17});
  CHECK(bco.initial_refinement_levels()[shell_id] ==
        std::array<size_t, 3>{1, 0, 0});

  const auto domain = bco.create_domain();
  const auto& blocks = domain.blocks();
  REQUIRE(blocks.size() == shell_id + 3);
  CHECK(blocks[shell_id].topologies() == domain::topologies::spherical_shell);
  const auto initial_extents = bco.initial_extents();
  const Mesh<3> shell_mesh = domain::create_initial_mesh(
      initial_extents, blocks[shell_id], ElementId<3>{shell_id},
      Spectral::Basis::Legendre, Spectral::Quadrature::GaussLobatto);
  CHECK(
      shell_mesh ==
      Mesh<3>{{{5, 9, 17}},
              {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
                Spectral::Basis::SphericalHarmonic}},
              {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
                Spectral::Quadrature::Equiangular}}});
  // The wavezone has only the outermost envelope layer below it and the
  // outer boundary above.
  CHECK(blocks[shell_id].neighbors().at(Direction<3>::lower_xi()).ids() ==
        std::unordered_set<size_t>{shell_id - 10, shell_id - 9, shell_id - 8,
                                   shell_id - 7, shell_id - 6, shell_id - 5,
                                   shell_id - 4, shell_id - 3, shell_id - 2,
                                   shell_id - 1});
  CHECK(not blocks[shell_id].neighbors().contains(Direction<3>::upper_xi()));
  const auto bcs = bco.external_boundary_conditions();
  CHECK(bcs[shell_id].contains(Direction<3>::upper_xi()));
  // The interior cubes are reindexed past the wavezone: their neighbors are
  // the six innermost (shell) blocks of their object, with ids unchanged
  // below the wavezone.
  for (const auto& [cube, first_object_block] :
       std::array{std::pair{shell_id + 1, size_t{0}},
                  std::pair{shell_id + 2, size_t{12}}}) {
    CAPTURE(cube);
    CHECK(blocks[cube].neighbors().size() == 6);
    for (const auto& [direction, neighbors] : blocks[cube].neighbors()) {
      CAPTURE(direction);
      REQUIRE(neighbors.ids().size() == 1);
      const size_t neighbor = *neighbors.ids().begin();
      CHECK(neighbor >= first_object_block);
      CHECK(neighbor < first_object_block + 6);
      // The neighbor sees the cube with its new id.
      bool found = false;
      for (const auto& [neighbor_direction, neighbor_neighbors] :
           blocks[neighbor].neighbors()) {
        if (neighbor_neighbors.ids().contains(cube)) {
          found = true;
          CHECK(neighbor_neighbors.orientation(cube) ==
                neighbors.orientation(neighbor).inverse_map());
        }
      }
      CHECK(found);
    }
  }

  // Every block moves: the wavezone with the transition RotScaleTrans, all
  // others (objects, all envelope layers and interior cubes) with the rigid
  // one. The transition starts at the outermost envelope radius.
  const auto functions_of_time = bco.functions_of_time();
  CHECK(functions_of_time.contains("Expansion"));
  CHECK(functions_of_time.contains("ExpansionOuterBoundary"));
  CHECK(functions_of_time.contains("Rotation"));
  CHECK(not functions_of_time.contains("Translation"));
  const auto expected_map = [&](const RotScaleTrans::BlockRegion region) {
    return domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
        RotScaleTrans{std::pair<std::string, std::string>{
                          "Expansion", "ExpansionOuterBoundary"},
                      "Rotation", std::nullopt, envelope_radius, outer_radius,
                      region});
  };
  const auto rigid = expected_map(RotScaleTrans::BlockRegion::Inner);
  const auto transition = expected_map(RotScaleTrans::BlockRegion::Transition);
  const double time = initial_time + 1.3;
  for (size_t block_id = 0; block_id < blocks.size(); ++block_id) {
    CAPTURE(block_id);
    CAPTURE(names[block_id]);
    const auto& block = blocks[block_id];
    REQUIRE(block.is_time_dependent());
    const auto& expected = block_id == shell_id ? *transition : *rigid;
    // Logical points of the block (radius, colatitude and longitude on the
    // wavezone).
    tnsr::I<DataVector, 3, Frame::BlockLogical> logical{3_st};
    get<0>(logical) = DataVector{{-1.0, 0.3, 1.0}};
    if (block_id == shell_id) {
      get<1>(logical) = DataVector{{0.4, 1.6, 2.9}};
      get<2>(logical) = DataVector{{0.2, 3.5, 6.0}};
    } else {
      get<1>(logical) = DataVector{{-0.7, 0.1, 0.9}};
      get<2>(logical) = DataVector{{0.5, -0.2, -1.0}};
    }
    const auto grid = block.moving_mesh_logical_to_grid_map()(logical);
    const auto& actual = block.moving_mesh_grid_to_inertial_map();
    CHECK_ITERABLE_APPROX(actual(grid, time, functions_of_time),
                          expected(grid, time, functions_of_time));
    const auto actual_derivatives =
        actual.coords_frame_velocity_jacobians(grid, time, functions_of_time);
    const auto expected_derivatives =
        expected.coords_frame_velocity_jacobians(grid, time, functions_of_time);
    CHECK_ITERABLE_APPROX(std::get<2>(actual_derivatives),
                          std::get<2>(expected_derivatives));
    CHECK_ITERABLE_APPROX(std::get<3>(actual_derivatives),
                          std::get<3>(expected_derivatives));
    CHECK_ITERABLE_APPROX(
        actual.hessian_time_space(grid, time, functions_of_time),
        expected.hessian_time_space(grid, time, functions_of_time));
  }
  // Points on the outer face of the outermost envelope layer have the same
  // inertial coordinates and frame velocities in the envelope and in the
  // wavezone.
  for (size_t block_id = shell_id - 10; block_id < shell_id; ++block_id) {
    CAPTURE(block_id);
    tnsr::I<DataVector, 3, Frame::BlockLogical> logical{3_st};
    get<0>(logical) = DataVector{{-1.0, 0.2, 1.0}};
    get<1>(logical) = DataVector{{0.6, -1.0, 1.0}};
    get<2>(logical) = DataVector{3_st, 1.0};
    const auto grid =
        blocks[block_id].moving_mesh_logical_to_grid_map()(logical);
    const auto envelope_motion =
        blocks[block_id]
            .moving_mesh_grid_to_inertial_map()
            .coords_frame_velocity_jacobians(grid, time, functions_of_time);
    const auto wavezone_motion =
        blocks[shell_id]
            .moving_mesh_grid_to_inertial_map()
            .coords_frame_velocity_jacobians(grid, time, functions_of_time);
    CHECK_ITERABLE_APPROX(std::get<0>(envelope_motion),
                          std::get<0>(wavezone_motion));
    CHECK_ITERABLE_APPROX(std::get<3>(envelope_motion),
                          std::get<3>(wavezone_motion));
  }
}

// A domain with equidistant coordinates and Ylm shells or ordinary wedges
// beyond the envelope. The objects are either two Cartesian cubes as in the R38
// domain or an excised object A and a filled object B, whose interior block
// follows the outer shell. `envelope` holds the `Envelope` options and
// `envelope_refinement` the `InitialRefinement` entries of the envelope.
std::string envelope_layers_option_string(
    const std::string& envelope, const std::string& envelope_refinement,
    const double opening_angle, const bool spherical_harmonics,
    const bool cartesian_objects,
    const std::string& envelope_extents = "    Envelope: [3, 3, 3]\n") {
  const std::string objects = cartesian_objects
                                  ? "  ObjectA:\n"
                                    "    CartesianCubeAtXCoord: 2.0\n"
                                    "  ObjectB:\n"
                                    "    CartesianCubeAtXCoord: -2.0\n"
                                  : "  ObjectA:\n"
                                    "    InnerRadius: 0.5\n"
                                    "    OuterRadius: 1.0\n"
                                    "    XCoord: 3.0\n"
                                    "    Interior:\n"
                                    "      ExciseWithBoundaryCondition:\n"
                                    "        TestBoundaryCondition:\n"
                                    "          Direction: lower-zeta\n"
                                    "          BlockId: 50\n"
                                    "    UseLogarithmicMap: false\n"
                                    "  ObjectB:\n"
                                    "    InnerRadius: 0.5\n"
                                    "    OuterRadius: 1.0\n"
                                    "    XCoord: -3.0\n"
                                    "    Interior:\n"
                                    "      Auto\n"
                                    "    UseLogarithmicMap: false\n";
  const std::string object_resolution =
      cartesian_objects ? "    ObjectA: [1, 1, 1]\n"
                          "    ObjectB: [1, 1, 1]\n"
                        : "    ObjectAShell: [0, 0, 0]\n"
                          "    ObjectACube: [0, 0, 0]\n"
                          "    ObjectBShell: [0, 0, 0]\n"
                          "    ObjectBCube: [0, 0, 0]\n"
                          "    ObjectBInterior: [0, 0, 0]\n";
  return "BinaryCompactObject:\n" + objects +
         "  CenterOfMassOffset: [0.0, 0.0]\n"
         "  Envelope:\n" +
         envelope +
         "  OuterShell:\n"
         "    Radius: 60.0\n"
         "    RadialPartitioning: [46.60494923091198]\n"
         "    RadialDistribution: [Linear, Logarithmic]\n"
         "    OpeningAngle: " +
         std::to_string(opening_angle) +
         "\n"
         "    UseSphericalHarmonics: " +
         stringize(spherical_harmonics) +
         "\n"
         "    BoundaryCondition:\n"
         "      TestBoundaryCondition:\n"
         "        Direction: upper-zeta\n"
         "        BlockId: 50\n"
         "  UseEquiangularMap: false\n"
         "  CubeScale: " +
         (cartesian_objects ? "1.3333333333333333" : "1.0") +
         "\n"
         "  InitialRefinement:\n" +
         object_resolution + envelope_refinement +
         (spherical_harmonics ? "    OuterShell0: 0\n"
                                "    OuterShell1: 1\n"
                              : "    OuterShell0: [0, 0, 0]\n"
                                "    OuterShell1: [0, 0, 0]\n") +
         "  InitialGridPoints:\n" +
         (cartesian_objects ? "    ObjectA: [3, 3, 3]\n"
                              "    ObjectB: [3, 3, 3]\n"
                            : "    ObjectAShell: [3, 3, 3]\n"
                              "    ObjectACube: [3, 3, 3]\n"
                              "    ObjectBShell: [3, 3, 3]\n"
                              "    ObjectBCube: [3, 3, 3]\n"
                              "    ObjectBInterior: [3, 3, 3]\n") +
         envelope_extents +
         (spherical_harmonics ? "    OuterShell0: [3, 6]\n"
                                "    OuterShell1: [3, 6]\n"
                              : "    OuterShell0: [3, 3, 3]\n"
                                "    OuterShell1: [3, 3, 3]\n") +
         "  TimeDependentMaps: None\n";
}

// Logical coordinates of the points of a Gauss-Lobatto face mesh, including
// the edges and corners of the face.
tnsr::I<DataVector, 3, Frame::BlockLogical> face_points(
    const Direction<3>& direction) {
  const auto element_logical =
      interface_logical_coordinates(Mesh<2>{5_st, Spectral::Basis::Legendre,
                                            Spectral::Quadrature::GaussLobatto},
                                    direction);
  tnsr::I<DataVector, 3, Frame::BlockLogical> result{};
  for (size_t d = 0; d < 3; ++d) {
    result.get(d) = element_logical.get(d);
  }
  return result;
}

// The legacy scalar `Envelope.Radius` and the list with one radius build the
// same R38-like domain. Only the group table differs by the `EnvelopBlock0`
// alias of the `Envelope` group.
void test_single_envelope_layer() {
  INFO("Single envelope layer in scalar and list syntax");
  const auto create = [](const std::string& radius) {
    return TestHelpers::test_option_tag<domain::OptionTags::DomainCreator<3>,
                                        Metavariables<3, true>>(
        envelope_layers_option_string(
            "    Radius: " + radius + "\n    RadialDistribution: Logarithmic\n",
            "    Envelope: [1, 1, 1]\n", 120.0, true, true));
  };
  const auto legacy = create("38.73689088435182");
  const auto layered = create("[38.73689088435182]");
  const auto legacy_domain =
      TestHelpers::domain::creators::test_domain_creator(*legacy, true);
  const auto layered_domain =
      TestHelpers::domain::creators::test_domain_creator(*layered, true);

  // Block ids, names, maps, neighbors and external boundaries
  CHECK(layered->block_names() == legacy->block_names());
  CHECK(layered_domain.blocks() == legacy_domain.blocks());
  CHECK(layered->initial_extents() == legacy->initial_extents());
  CHECK(layered->initial_refinement_levels() ==
        legacy->initial_refinement_levels());
  const auto legacy_bcs = legacy->external_boundary_conditions();
  const auto layered_bcs = layered->external_boundary_conditions();
  REQUIRE(layered_bcs.size() == legacy_bcs.size());
  for (size_t block_id = 0; block_id < legacy_bcs.size(); ++block_id) {
    CAPTURE(block_id);
    for (const auto& direction : Direction<3>::all_directions()) {
      CAPTURE(direction);
      CHECK(layered_bcs[block_id].contains(direction) ==
            legacy_bcs[block_id].contains(direction));
    }
  }
  CHECK(legacy_bcs[13].contains(Direction<3>::upper_xi()));
  auto expected_groups = legacy->block_groups();
  CHECK(not expected_groups.contains("EnvelopBlock0"));
  expected_groups["EnvelopBlock0"] = expected_groups.at("Envelope");
  CHECK(layered->block_groups() == expected_groups);

  // Sample DG nodes, including the interior of each logarithmic frustum.
  const tnsr::I<DataVector, 3, Frame::BlockLogical> nodes{
      std::array<DataVector, 3>{DataVector{-1.0, 0.5, 0.0, 1.0},
                                DataVector{1.0, -0.5, 0.5, -1.0},
                                DataVector{-1.0, 0.0, 0.5, 1.0}}};
  for (size_t i = 2; i < 12; ++i) {
    const auto& scalar_map = legacy_domain.blocks()[i].stationary_map();
    const auto& list_map = layered_domain.blocks()[i].stationary_map();
    CHECK(list_map(nodes) == scalar_map(nodes));
    CHECK(list_map.jacobian(nodes) == scalar_map.jacobian(nodes));
  }
  // Independent reference from the domain serialized by the scalar R38 run.
  // One point in a side frustum and one in an endcap, both away from
  // boundaries.
  const tnsr::I<double, 3, Frame::BlockLogical> interior{{0.5, -0.5, 0.0}};
  const tnsr::I<double, 3, Frame::Inertial> side{
      {-4.8998326489322466, -5.5096951726369356, 11.019390345273873}};
  const tnsr::I<double, 3, Frame::Inertial> endcap{
      {13.936261435054510, 3.8749079204594969, -3.8749079204594969}};
  CHECK_ITERABLE_APPROX(legacy_domain.blocks()[2].stationary_map()(interior),
                        side);
  CHECK_ITERABLE_APPROX(legacy_domain.blocks()[10].stationary_map()(interior),
                        endcap);
}

// Two or three envelope layers with per-layer radial distributions and
// refinement, both outer-shell layouts, and equidistant
// coordinates with the given opening angle.
void test_envelope_layers(const size_t number_of_layers,
                          const double opening_angle_in_degrees,
                          const bool spherical_harmonics,
                          const bool cartesian_objects) {
  INFO("Envelope layers");
  CAPTURE(number_of_layers);
  CAPTURE(opening_angle_in_degrees);
  CAPTURE(spherical_harmonics);
  CAPTURE(cartesian_objects);
  const std::vector<double> radii =
      number_of_layers == 3 ? std::vector{15.0, 23.0, 38.73689088435182}
                            : std::vector{15.0, 38.73689088435182};
  // Refinement levels of the envelope layers: the first layer is refined once
  // more in the angular directions than the second one.
  const std::vector<std::array<size_t, 3>> envelope_refinement =
      number_of_layers == 3
          ? std::vector<std::array<size_t, 3>>{{1, 1, 0}, {0, 0, 0}, {0, 0, 1}}
          : std::vector<std::array<size_t, 3>>{{1, 1, 0}, {0, 0, 1}};
  std::string envelope_refinement_options{};
  for (size_t layer = 0; layer < number_of_layers; ++layer) {
    envelope_refinement_options +=
        "    EnvelopBlock" + std::to_string(layer) + ": [" +
        std::to_string(envelope_refinement[layer][0]) + ", " +
        std::to_string(envelope_refinement[layer][1]) + ", " +
        std::to_string(envelope_refinement[layer][2]) + "]\n";
  }
  const auto creator =
      TestHelpers::test_option_tag<domain::OptionTags::DomainCreator<3>,
                                   Metavariables<3, true>>(
          envelope_layers_option_string(
              number_of_layers == 3
                  ? "    Radius: [15.0, 23.0, 38.73689088435182]\n"
                    "    RadialDistribution: [Linear, Logarithmic, Linear]\n"
                  : "    Radius: [15.0, 38.73689088435182]\n"
                    "    RadialDistribution: [Projective, Inverse]\n",
              envelope_refinement_options, opening_angle_in_degrees,
              spherical_harmonics, cartesian_objects,
              number_of_layers == 3 ? "    EnvelopBlock0: [3, 3, 3]\n"
                                      "    EnvelopBlock1: [4, 5, 6]\n"
                                      "    EnvelopBlock2: [3, 3, 3]\n"
                                    : "    Envelope: [3, 3, 3]\n"));
  // Consistency of names, groups, neighbors and boundary conditions, physical
  // separation and matching Gauss points of all neighboring hypercube blocks,
  // positive Jacobians at the block corners, and serialization
  const auto domain =
      TestHelpers::domain::creators::test_domain_creator(*creator, true);
  const auto& blocks = domain.blocks();
  const auto names = creator->block_names();
  const auto groups = creator->block_groups();
  const auto extents = creator->initial_extents();
  const auto refinement = creator->initial_refinement_levels();
  const auto bcs = creator->external_boundary_conditions();

  // Layout: objects, ten blocks per envelope layer, outer shells, interior
  const size_t first_envelope_block = cartesian_objects ? 2 : 24;
  const size_t first_outer_shell_block =
      first_envelope_block + 10 * number_of_layers;
  const size_t number_of_legacy_blocks = first_envelope_block + 10 +
                                         (spherical_harmonics ? 2 : 20) +
                                         (cartesian_objects ? 0 : 1);
  REQUIRE(names.size() ==
          number_of_legacy_blocks + 10 * (number_of_layers - 1));
  CHECK(names[0] == (cartesian_objects ? "ObjectA" : "ObjectAShellUpperZ"));
  CHECK(names[first_envelope_block - 1] ==
        (cartesian_objects ? "ObjectB" : "ObjectBCubeLowerX"));
  CHECK(names[first_outer_shell_block] ==
        (spherical_harmonics ? "OuterShell0" : "OuterShell0UpperZLeft"));
  CHECK(names.back() ==
        (cartesian_objects
             ? (spherical_harmonics ? "OuterShell1" : "OuterShell1LowerX")
             : "ObjectBInterior"));
  const std::array<std::string, 10> sectors{
      {"UpperZLeft", "UpperZRight", "LowerZLeft", "LowerZRight", "UpperYLeft",
       "UpperYRight", "LowerYLeft", "LowerYRight", "UpperX", "LowerX"}};
  std::unordered_set<std::string> all_envelope_blocks{};
  for (size_t layer = 0; layer < number_of_layers; ++layer) {
    CAPTURE(layer);
    const std::string group = "EnvelopBlock" + std::to_string(layer);
    REQUIRE(groups.contains(group));
    CHECK(groups.at(group).size() == 10);
    for (size_t sector = 0; sector < 10; ++sector) {
      const size_t block_id = first_envelope_block + 10 * layer + sector;
      const std::string name =
          (layer == 0 ? "Envelope"s : group) + gsl::at(sectors, sector);
      CHECK(names[block_id] == name);
      CHECK(groups.at(group).contains(name));
      all_envelope_blocks.insert(name);
      const auto expected_extents = number_of_layers == 3 and layer == 1
                                        ? std::array<size_t, 3>{4, 5, 6}
                                        : make_array<3>(3_st);
      CHECK(extents[block_id] == expected_extents);
      CHECK(refinement[block_id] == envelope_refinement[layer]);
    }
  }
  CHECK(groups.at("Envelope") == all_envelope_blocks);

  // Geometry of the envelope blocks
  const double opening_angle = M_PI * opening_angle_in_degrees / 180.0;
  const auto upper_face = face_points(Direction<3>::upper_zeta());
  const auto lower_face = face_points(Direction<3>::lower_zeta());
  for (size_t block_id = first_envelope_block;
       block_id < first_outer_shell_block; ++block_id) {
    CAPTURE(names[block_id]);
    const size_t layer = (block_id - first_envelope_block) / 10;
    const auto& block = blocks[block_id];
    const auto& map = block.stationary_map();
    // Spherical interfaces between the layers
    CHECK_ITERABLE_APPROX(get(magnitude(map(upper_face))),
                          DataVector(25_st, radii[layer]));
    if (layer > 0) {
      CHECK_ITERABLE_APPROX(get(magnitude(map(lower_face))),
                            DataVector(25_st, radii[layer - 1]));
    }
    const tnsr::I<double, 3, Frame::BlockLogical> midpoint{{0.2, -0.4, 0.0}};
    const auto x_mid = map(midpoint);
    const auto inverse = map.inverse(x_mid);
    REQUIRE(inverse.has_value());
    CHECK_ITERABLE_APPROX(*inverse, midpoint);
    CHECK(get(determinant(map.jacobian(midpoint))) > 0.0);
    if (layer > 0) {
      const double inner = radii[layer - 1];
      const double outer = radii[layer];
      // Inverse, logarithmic and linear spacing put the midpoint at the
      // harmonic, geometric and arithmetic means, respectively.
      const double expected_midpoint =
          number_of_layers == 2
              ? 2.0 / (1.0 / inner + 1.0 / outer)
              : (layer == 1 ? sqrt(inner * outer) : 0.5 * (inner + outer));
      CHECK(get(magnitude(x_mid)) == approx(expected_midpoint));
      // Sample edges in addition to the oriented Gauss points checked by
      // test_domain_creator on every shared hypercube face.
      CHECK_ITERABLE_APPROX(map(lower_face),
                            blocks[block_id - 10].stationary_map()(upper_face));
    }
    // On the outer sphere, each side half wedge spans half the opening angle
    // from the y-z plane and each endcap spans pi minus the opening angle
    // around the x-axis.
    const size_t sector = (block_id - first_envelope_block) % 10;
    std::vector<double> angles{};
    for (const auto& [xi, eta] : {std::pair{-1.0, 0.0}, std::pair{1.0, 0.0},
                                  std::pair{0.0, -1.0}, std::pair{0.0, 1.0}}) {
      const auto x = map(
          tnsr::I<double, 3, Frame::BlockLogical>{std::array{xi, eta, 1.0}});
      const double transverse = sqrt(square(get<1>(x)) + square(get<2>(x)));
      angles.push_back(sector < 8 ? atan2(std::abs(get<0>(x)), transverse)
                                  : atan2(transverse, std::abs(get<0>(x))));
    }
    if (sector < 8) {
      CHECK(*alg::min_element(angles) == approx(0.0));
      CHECK(*alg::max_element(angles) == approx(0.5 * opening_angle));
    } else {
      for (const double angle : angles) {
        CHECK(angle == approx(0.5 * (M_PI - opening_angle)));
      }
    }
  }

  // Only the outermost envelope layer couples to the wavezone, and the outer
  // boundary conditions are on the outermost shell.
  for (size_t block_id = first_envelope_block;
       block_id < first_outer_shell_block - 10; ++block_id) {
    CAPTURE(block_id);
    CHECK(blocks[block_id].neighbors().at(Direction<3>::upper_zeta()).ids() ==
          std::unordered_set<size_t>{block_id + 10});
  }
  if (spherical_harmonics) {
    const auto& shell_neighbors = blocks[first_outer_shell_block].neighbors();
    std::unordered_set<size_t> expected_ids{};
    for (size_t block_id = first_outer_shell_block - 10;
         block_id < first_outer_shell_block; ++block_id) {
      expected_ids.insert(block_id);
      CHECK(blocks[block_id].neighbors().at(Direction<3>::upper_zeta()).ids() ==
            std::unordered_set<size_t>{first_outer_shell_block});
    }
    CHECK(shell_neighbors.at(Direction<3>::lower_xi()).ids() == expected_ids);
    CHECK(shell_neighbors.at(Direction<3>::upper_xi()).ids() ==
          std::unordered_set<size_t>{first_outer_shell_block + 1});
    CHECK(bcs[first_outer_shell_block + 1].contains(Direction<3>::upper_xi()));
  } else {
    for (size_t block_id = first_outer_shell_block + 10;
         block_id < first_outer_shell_block + 20; ++block_id) {
      CAPTURE(block_id);
      CHECK(bcs[block_id].contains(Direction<3>::upper_zeta()));
    }
    if (not cartesian_objects) {
      CHECK(bcs.back().empty());
    }
  }

  // Elements across the 2-to-1 angular transition between the first and the
  // second envelope layer
  for (size_t sector = 0; sector < 10; ++sector) {
    const size_t block_id = first_envelope_block + 10 + sector;
    CAPTURE(block_id);
    const auto element = domain::create_initial_element(
        ElementId<3>{block_id,
                     {{SegmentId{0, 0}, SegmentId{0, 0},
                       SegmentId{envelope_refinement[1][2], 0}}}},
        blocks, refinement);
    const auto& lower_neighbors =
        element.neighbors().at(Direction<3>::lower_zeta());
    CHECK(lower_neighbors.size() == 4);
    for (const auto& neighbor : lower_neighbors.ids()) {
      CHECK(neighbor.block_id() == block_id - 10);
    }
    const auto frustum_element = domain::create_initial_element(
        ElementId<3>{block_id - 10,
                     {{SegmentId{1, 1}, SegmentId{1, 0}, SegmentId{0, 0}}}},
        blocks, refinement);
    const auto& upper_neighbors =
        frustum_element.neighbors().at(Direction<3>::upper_zeta());
    REQUIRE(upper_neighbors.size() == 1);
    CHECK(upper_neighbors.ids().begin()->block_id() == block_id);
  }
}

template <domain::ObjectLabel Object>
using HardcodedShape =
    domain::creators::time_dependent_options::ShapeMapOptions<true, Object>;

void test_kerr_horizon_conforming() {
  INFO(
      "Check that inner radius is deformed to constant Boyer-Lindquist radius");
  const double mass_A = 0.8;
  const double mass_B = 1.2;
  const std::array<double, 3> spin_A{{0.0, 0.0, 0.9}};
  const std::array<double, 3> spin_B{{0.0, 0.2, 0.4}};
  const double r_plus_A = mass_A * (1. + sqrt(1. - dot(spin_A, spin_A)));
  const double r_plus_B = mass_B * (1. + sqrt(1. - dot(spin_B, spin_B)));
  const double inner_radius_A = r_plus_A;
  const double inner_radius_B = 0.89 * r_plus_B;
  const double x_pos_A = 8;
  const double x_pos_B = -8;
  const double y_offset = 0.1;
  const double z_offset = 0.2;
  const domain::creators::BinaryCompactObject domain_creator{
      Object{inner_radius_A, 4., x_pos_A, true, true},
      Object{inner_radius_B, 4., x_pos_B, true, true},
      std::array<double, 2>{{0.1, 0.2}},
      40.,
      200.,
      1.0,
      0_st,
      6_st,
      true,
      Distribution::Projective,
      std::vector<double>{},
      Distribution::Inverse,
      120.,
      false,
      domain::creators::bco::TimeDependentMapOptions<false>{
          0., std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          HardcodedShape<domain::ObjectLabel::A>{
              32_st, domain::creators::time_dependent_options::
                         KerrSchildFromBoyerLindquist{mass_A, spin_A}},
          HardcodedShape<domain::ObjectLabel::B>{
              32_st, domain::creators::time_dependent_options::
                         KerrSchildFromBoyerLindquist{mass_B, spin_B}},
          std::nullopt}};
  const auto domain = domain_creator.create_domain();
  const auto functions_of_time = domain_creator.functions_of_time();
  // Set up coordinates on an ellipsoid of constant Boyer-Lindquist radius
  const size_t num_points = 10;
  MAKE_GENERATOR(gen);
  std::uniform_real_distribution<double> dist_phi{0., 2. * M_PI};
  std::uniform_real_distribution<double> dist_theta{0., M_PI};
  const std::array<DataVector, 2> theta_phi{
      {make_with_random_values<DataVector>(
           make_not_null(&gen), make_not_null(&dist_theta), num_points),
       make_with_random_values<DataVector>(
           make_not_null(&gen), make_not_null(&dist_phi), num_points)}};
  const auto radius_A =
      get(gr::Solutions::kerr_schild_radius_from_boyer_lindquist(
          inner_radius_A, theta_phi, mass_A, spin_A));
  const auto radius_B =
      get(gr::Solutions::kerr_schild_radius_from_boyer_lindquist(
          inner_radius_B, theta_phi, mass_B, spin_B));
  tnsr::I<DataVector, 3> x_A{};
  tnsr::I<DataVector, 3> x_B{};
  get<0>(x_A) =
      x_pos_A + radius_A * sin(get<0>(theta_phi)) * cos(get<1>(theta_phi));
  get<1>(x_A) =
      y_offset + radius_A * sin(get<0>(theta_phi)) * sin(get<1>(theta_phi));
  get<2>(x_A) = z_offset + radius_A * cos(get<0>(theta_phi));
  get<0>(x_B) =
      x_pos_B + radius_B * sin(get<0>(theta_phi)) * cos(get<1>(theta_phi));
  get<1>(x_B) =
      y_offset + radius_B * sin(get<0>(theta_phi)) * sin(get<1>(theta_phi));
  get<2>(x_B) = z_offset + radius_B * cos(get<0>(theta_phi));
  // Map the coordinates through the domain. They should lie at the lower zeta
  // boundary of their block.
  const auto x_logical_A =
      block_logical_coordinates(domain, x_A, 0., functions_of_time);
  const auto x_logical_B =
      block_logical_coordinates(domain, x_B, 0., functions_of_time);
  for (size_t i = 0; i < num_points; ++i) {
    {
      CAPTURE(x_logical_A[i]);
      REQUIRE(x_logical_A[i].has_value());
      CHECK(get<2>(x_logical_A[i]->data) == approx(-1.));
    }
    {
      CAPTURE(x_logical_B[i]);
      REQUIRE(x_logical_B[i].has_value());
      CHECK(get<2>(x_logical_B[i]->data) == approx(-1.));
    }
  }
}

}  // namespace

// [[TimeOut, 45]]
SPECTRE_TEST_CASE("Unit.Domain.Creators.BinaryCompactObject",
                  "[Domain][Unit]") {
  test_connectivity();
  test_bns_domain_with_cubes();
  for (const auto& [with_bc, add_time_dep, excise_B] :
       cartesian_product(make_array(true, false), make_array(true, false),
                         make_array(true, false))) {
    test_bbh_time_dependent_factory(with_bc, add_time_dep, excise_B);
  }
  test_binary_factory();
  test_parse_errors();
  test_spherical_harmonics_wavezone();
  test_spherical_harmonics_wavezone_time_dependent(false);
  test_spherical_harmonics_wavezone_time_dependent(true);
  test_single_envelope_layer();
  test_envelope_layers(3, 120.0, true, true);
  test_envelope_layers(2, 120.0, false, false);
  test_envelope_layers(2, 105.0, false, false);
  test_envelope_layers(2, 105.0, true, true);
  test_kerr_horizon_conforming();
}
