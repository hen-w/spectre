// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/Tags.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/Tags/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/Coordinates.hpp"
#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Initialize.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NumericInitialData.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/TypeTraits.hpp"
#include "Framework/ActionTesting.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/DataStructures/MakeWithRandomValues.hpp"
#include "IO/Importers/Actions/ReadVolumeData.hpp"
#include "IO/Importers/ElementDataReader.hpp"
#include "IO/Importers/Tags.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
using Solution = Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::KerrSchild>;
using Affine = domain::CoordinateMaps::Affine;
using Affine3D = domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;
using FunctionsOfTimeMap = std::unordered_map<
    std::string, std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>;
using Vars = Variables<gp::System::variables_tag_list>;
using SelectedFields = tuples::tagged_tuple_from_typelist<db::wrap_tags_in<
    importers::Tags::Selected, gp::NumericInitialData::all_vars>>;
using NumericData =
    tuples::tagged_tuple_from_typelist<gp::NumericInitialData::all_vars>;
using VolumeDataInbox =
    importers::Tags::VolumeData<gp::NumericInitialData::all_vars>;

// The imported fields are exactly the evolved physical fields.
static_assert(std::is_same_v<gp::NumericInitialData::all_vars,
                             gp::System::physical_tags>);
static_assert(evolution::is_numeric_initial_data_v<gp::NumericInitialData>);

using element_simple_tags = tmpl::list<
    ::Tags::Time, evolution::dg::subcell::Tags::ActiveGrid,
    evolution::dg::subcell::Tags::Coordinates<3, Frame::ElementLogical>,
    domain::Tags::Coordinates<3, Frame::ElementLogical>,
    domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                Frame::Inertial>,
    domain::Tags::ElementMap<3, Frame::Grid>, domain::Tags::FunctionsOfTime,
    gp::System::variables_tag>;

template <typename Metavariables>
struct MockElementArray {
  using component_being_mocked = void;
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockArrayChare;
  using array_index = ElementId<3>;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<
          Parallel::Phase::Initialization,
          tmpl::list<ActionTesting::InitializeDataBox<element_simple_tags>>>,
      Parallel::PhaseActions<
          Parallel::Phase::Testing,
          tmpl::list<gp::Actions::SetInitialData,
                     gp::Actions::ReceiveNumericInitialData>>>;
};

// The arguments of every invocation of the mocked
// `importers::Actions::ReadAllVolumeDataAndDistribute`.
struct ReadVolumeDataCall {
  importers::ImporterOptions options;
  size_t volume_data_id;
  SelectedFields selected_fields;
};
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::vector<ReadVolumeDataCall> read_volume_data_calls{};

struct MockReadVolumeData {
  template <typename ParallelComponent, typename DataBox,
            typename Metavariables, typename ArrayIndex>
  static void apply(DataBox& /*box*/,
                    Parallel::GlobalCache<Metavariables>& /*cache*/,
                    const ArrayIndex& /*array_index*/,
                    const importers::ImporterOptions& options,
                    const size_t volume_data_id,
                    SelectedFields selected_fields) {
    read_volume_data_calls.push_back(
        {options, volume_data_id, std::move(selected_fields)});
  }
};

template <typename Metavariables>
struct MockVolumeDataReader {
  using component_being_mocked = importers::ElementDataReader<Metavariables>;
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockNodeGroupChare;
  using array_index = size_t;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Initialization, tmpl::list<>>>;
  using replace_these_simple_actions =
      tmpl::list<importers::Actions::ReadAllVolumeDataAndDistribute<
          3, gp::NumericInitialData::all_vars,
          MockElementArray<Metavariables>>>;
  using with_these_simple_actions = tmpl::list<MockReadVolumeData>;
};

struct Metavariables {
  using component_list = tmpl::list<MockElementArray<Metavariables>,
                                    MockVolumeDataReader<Metavariables>>;
  using const_global_cache_tags =
      tmpl::list<evolution::initial_data::Tags::InitialData>;
  struct SubcellOptions {
    static constexpr bool subcell_enabled = true;
  };
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes =
        tmpl::map<tmpl::pair<evolution::initial_data::InitialData,
                             tmpl::list<gp::NumericInitialData, Solution>>>;
  };
};

using element_array = MockElementArray<Metavariables>;
using reader_component = MockVolumeDataReader<Metavariables>;
using MockRuntimeSystem = ActionTesting::MockRuntimeSystem<Metavariables>;

const ElementId<3> element_id{0};

gp::NumericInitialData numeric_initial_data() {
  return {"InitialData*.h5",
          "VolumeData",
          1.5,
          {1.0e-9},
          true,
          {"CustomConformalMetric", "CustomConformalFactor", "CustomATilde",
           "CustomTraceExtrinsicCurvature", "CustomTheta", "CustomGammaHat",
           "CustomLapse", "CustomShift", "CustomAuxiliaryShiftB"}};
}

Solution solution() {
  return Solution{
      gr::Solutions::KerrSchild{1.0, {{0.1, 0.2, 0.3}}, {{0.0, 0.0, 0.0}}}};
}

// Factory creation with custom dataset names, cloning, serialization, and the
// volume data id, which depends on the file glob and the subgroup only.
void test_numeric_initial_data_class() {
  const gp::NumericInitialData expected = numeric_initial_data();
  const auto created = TestHelpers::test_creation<
      std::unique_ptr<evolution::initial_data::InitialData>, Metavariables>(
      "NumericInitialData:\n"
      "  FileGlob: InitialData*.h5\n"
      "  Subgroup: VolumeData\n"
      "  ObservationValue: 1.5\n"
      "  ObservationValueEpsilon: 1e-9\n"
      "  ElementsAreIdentical: True\n"
      "  Variables:\n"
      "    Conformal(SpatialMetric): CustomConformalMetric\n"
      "    ConformalFactor: CustomConformalFactor\n"
      "    ATilde: CustomATilde\n"
      "    TraceExtrinsicCurvature: CustomTraceExtrinsicCurvature\n"
      "    Theta: CustomTheta\n"
      "    GammaHat: CustomGammaHat\n"
      "    Lapse: CustomLapse\n"
      "    Shift: CustomShift\n"
      "    AuxiliaryShiftB: CustomAuxiliaryShiftB");
  REQUIRE(dynamic_cast<const gp::NumericInitialData*>(created.get()) !=
          nullptr);
  CHECK(dynamic_cast<const gp::NumericInitialData&>(*created) == expected);

  const auto clone = expected.get_clone();
  CHECK(dynamic_cast<const gp::NumericInitialData&>(*clone) == expected);

  const auto deserialized = serialize_and_deserialize(expected);
  CHECK(deserialized == expected);
  CHECK(deserialized.volume_data_id() == expected.volume_data_id());
  const std::unique_ptr<evolution::initial_data::InitialData> base_ptr =
      expected.get_clone();
  const auto deserialized_base = serialize_and_deserialize(base_ptr);
  CHECK(dynamic_cast<const gp::NumericInitialData&>(*deserialized_base) ==
        expected);

  const auto dataset_names = expected.selected_variables();
  const gp::NumericInitialData other_glob{
      "OtherInitialData*.h5", "VolumeData", 1.5, {1.0e-9}, true, dataset_names};
  const gp::NumericInitialData other_subgroup{
      "InitialData*.h5", "OtherVolumeData", 1.5, {1.0e-9}, true, dataset_names};
  const gp::NumericInitialData other_observation{
      "InitialData*.h5", "VolumeData", 2.5, {1.0e-9}, true, dataset_names};
  CHECK(other_glob != expected);
  CHECK(other_subgroup != expected);
  CHECK(other_observation != expected);
  CHECK(numeric_initial_data().volume_data_id() == expected.volume_data_id());
  CHECK(other_glob.volume_data_id() != expected.volume_data_id());
  CHECK(other_subgroup.volume_data_id() != expected.volume_data_id());
  CHECK(other_observation.volume_data_id() == expected.volume_data_id());
}

// Emplaces the element with the evolved `Variables` sized to the active grid,
// as `evolution::dg::subcell::Actions::SetSubcellGrid` leaves them, and
// returns the number of points of the active grid.
size_t emplace_element(const gsl::not_null<MockRuntimeSystem*> runner,
                       const evolution::dg::subcell::ActiveGrid active_grid) {
  const Mesh<3> dg_mesh{4, Spectral::Basis::Legendre,
                        Spectral::Quadrature::GaussLobatto};
  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(dg_mesh);
  const size_t number_of_points =
      active_grid == evolution::dg::subcell::ActiveGrid::Subcell
          ? subcell_mesh.number_of_grid_points()
          : dg_mesh.number_of_grid_points();
  ActionTesting::emplace_component_and_initialize<element_array>(
      runner, element_id,
      {0.7, active_grid, logical_coordinates(subcell_mesh),
       logical_coordinates(dg_mesh),
       domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
           domain::CoordinateMaps::Identity<3>{}),
       ElementMap<3, Frame::Grid>{
           element_id,
           domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
               Affine3D{Affine{-1.0, 1.0, 3.0, 4.5},
                        Affine{-1.0, 1.0, 1.0, 2.0},
                        Affine{-1.0, 1.0, -1.0, 0.5}})},
       FunctionsOfTimeMap{}, Vars{number_of_points}});
  return number_of_points;
}

NumericData random_numeric_data(const size_t number_of_points) {
  MAKE_GENERATOR(generator);
  std::uniform_real_distribution<> distribution(-1.0, 1.0);
  NumericData result{};
  tmpl::for_each<gp::NumericInitialData::all_vars>(
      [&result, &generator, &distribution,
       &number_of_points]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        get<Tag>(result) = make_with_random_values<typename Tag::type>(
            make_not_null(&generator), make_not_null(&distribution),
            DataVector{number_of_points});
      });
  return result;
}

// SetInitialData requests the data from the reader with the options of the
// initial data; ReceiveNumericInitialData waits for the data with the volume
// data id of the initial data, then copies them to the active grid and zeroes
// the stored gradients.
void test_numeric(const evolution::dg::subcell::ActiveGrid active_grid) {
  CAPTURE(active_grid);
  read_volume_data_calls.clear();
  const gp::NumericInitialData initial_data = numeric_initial_data();
  MockRuntimeSystem runner{{initial_data.get_clone()}};
  ActionTesting::emplace_nodegroup_component<reader_component>(
      make_not_null(&runner));
  const size_t number_of_points =
      emplace_element(make_not_null(&runner), active_grid);
  ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Testing);

  ActionTesting::next_action<element_array>(make_not_null(&runner), element_id);
  CHECK(ActionTesting::number_of_queued_simple_actions<reader_component>(
            runner, 0) == 1);
  REQUIRE_FALSE(ActionTesting::next_action_if_ready<element_array>(
      make_not_null(&runner), element_id));
  ActionTesting::invoke_queued_simple_action<reader_component>(
      make_not_null(&runner), 0);
  CHECK(
      ActionTesting::is_simple_action_queue_empty<reader_component>(runner, 0));
  REQUIRE(read_volume_data_calls.size() == 1);
  const auto& call = read_volume_data_calls.front();
  CHECK(call.options == initial_data.importer_options());
  CHECK(call.volume_data_id == initial_data.volume_data_id());
  const SelectedFields expected_selected_fields{
      "CustomConformalMetric", "CustomConformalFactor",
      "CustomATilde",          "CustomTraceExtrinsicCurvature",
      "CustomTheta",           "CustomGammaHat",
      "CustomLapse",           "CustomShift",
      "CustomAuxiliaryShiftB"};
  CHECK(call.selected_fields == expected_selected_fields);

  // Data with a different volume data id are not for this action.
  const size_t other_id = initial_data.volume_data_id() + 1;
  auto& inbox = ActionTesting::get_inbox_tag<element_array, VolumeDataInbox,
                                             Metavariables>(
      make_not_null(&runner), element_id);
  inbox[other_id] = random_numeric_data(number_of_points);
  REQUIRE_FALSE(ActionTesting::next_action_if_ready<element_array>(
      make_not_null(&runner), element_id));

  const NumericData numeric_data = random_numeric_data(number_of_points);
  inbox[initial_data.volume_data_id()] = numeric_data;
  REQUIRE(ActionTesting::next_action_if_ready<element_array>(
      make_not_null(&runner), element_id));
  CHECK_FALSE(ActionTesting::get_terminate<element_array>(runner, element_id));
  CHECK(inbox.size() == 1);
  CHECK(inbox.count(other_id) == 1);

  const auto& vars =
      ActionTesting::get_databox_tag<element_array, gp::System::variables_tag>(
          runner, element_id);
  REQUIRE(vars.number_of_grid_points() == number_of_points);
  tmpl::for_each<gp::NumericInitialData::all_vars>(
      [&vars, &numeric_data]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
        CAPTURE(db::tag_name<Tag>());
        CHECK(get<Tag>(vars) == get<Tag>(numeric_data));
      });
  for (const auto& component : get<gp::Tags::PotentialGradients>(vars)) {
    CHECK(component == DataVector(number_of_points, 0.0));
  }
  CHECK(read_volume_data_calls.size() == 1);
  CHECK(
      ActionTesting::is_simple_action_queue_empty<reader_component>(runner, 0));
}

// ReceiveNumericInitialData rejects data whose number of points differs from
// that of the active grid.
void test_numeric_wrong_size(
    const evolution::dg::subcell::ActiveGrid active_grid) {
  CAPTURE(active_grid);
  read_volume_data_calls.clear();
  const gp::NumericInitialData initial_data = numeric_initial_data();
  MockRuntimeSystem runner{{initial_data.get_clone()}};
  ActionTesting::emplace_nodegroup_component<reader_component>(
      make_not_null(&runner));
  const size_t number_of_points =
      emplace_element(make_not_null(&runner), active_grid);
  ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Testing);
  ActionTesting::next_action<element_array>(make_not_null(&runner), element_id);
  ActionTesting::invoke_queued_simple_action<reader_component>(
      make_not_null(&runner), 0);

  NumericData numeric_data = random_numeric_data(number_of_points);
  get<gr::Tags::Lapse<DataVector>>(numeric_data) =
      Scalar<DataVector>{number_of_points + 1, 1.0};
  ActionTesting::get_inbox_tag<element_array, VolumeDataInbox, Metavariables>(
      make_not_null(&runner), element_id)[initial_data.volume_data_id()] =
      std::move(numeric_data);
  CHECK_THROWS_WITH(ActionTesting::next_action<element_array>(
                        make_not_null(&runner), element_id),
                    Catch::Matchers::ContainsSubstring(
                        "The numeric initial data for Lapse on element") and
                        Catch::Matchers::ContainsSubstring(
                            "have " + std::to_string(number_of_points + 1) +
                            " points, but the active grid has " +
                            std::to_string(number_of_points) + " points."));
}

// With analytic initial data, SetInitialData sets the fields itself (checked
// in detail in Test_Initialize.cpp) and requests nothing from the reader;
// ReceiveNumericInitialData then continues immediately without touching the
// inbox or the evolved variables.
void test_analytic(const evolution::dg::subcell::ActiveGrid active_grid) {
  CAPTURE(active_grid);
  read_volume_data_calls.clear();
  MockRuntimeSystem runner{{std::make_unique<Solution>(solution())}};
  ActionTesting::emplace_nodegroup_component<reader_component>(
      make_not_null(&runner));
  const size_t number_of_points =
      emplace_element(make_not_null(&runner), active_grid);
  ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Testing);

  ActionTesting::next_action<element_array>(make_not_null(&runner), element_id);
  CHECK(
      ActionTesting::is_simple_action_queue_empty<reader_component>(runner, 0));
  const Vars vars_after_set =
      ActionTesting::get_databox_tag<element_array, gp::System::variables_tag>(
          runner, element_id);
  REQUIRE(vars_after_set.number_of_grid_points() == number_of_points);

  REQUIRE(ActionTesting::next_action_if_ready<element_array>(
      make_not_null(&runner), element_id));
  CHECK_FALSE(ActionTesting::get_terminate<element_array>(runner, element_id));
  CHECK(
      ActionTesting::get_databox_tag<element_array, gp::System::variables_tag>(
          runner, element_id) == vars_after_set);
  CHECK(ActionTesting::get_inbox_tag<element_array, VolumeDataInbox,
                                     Metavariables>(make_not_null(&runner),
                                                    element_id)
            .empty());
  CHECK(
      ActionTesting::is_simple_action_queue_empty<reader_component>(runner, 0));
  CHECK(read_volume_data_calls.empty());
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.NumericInitialData",
    "[Unit][Evolution]") {
  register_factory_classes_with_charm<Metavariables>();
  // The element maps of the mock element are serialized by ActionTesting.
  register_classes_with_charm<
      domain::CoordinateMap<Frame::Grid, Frame::Inertial,
                            domain::CoordinateMaps::Identity<3>>,
      domain::CoordinateMap<Frame::BlockLogical, Frame::Grid, Affine3D>>();
  test_numeric_initial_data_class();
  for (const auto active_grid : {evolution::dg::subcell::ActiveGrid::Dg,
                                 evolution::dg::subcell::ActiveGrid::Subcell}) {
    test_numeric(active_grid);
    test_numeric_wrong_size(active_grid);
    test_analytic(active_grid);
  }
}
