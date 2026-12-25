// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Index.hpp"
#include "DataStructures/IndexIterator.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/SliceVariables.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Slice.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/BoundaryConditions/Periodic.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotationMatrixHelpers.hpp"
#include "Domain/Creators/AlignedLattice.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Creators/RegisterDerivedWithCharm.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Creators/Tags/ExternalBoundaryConditions.hpp"
#include "Domain/Creators/Tags/FunctionsOfTime.hpp"
#include "Domain/Creators/Tags/InitialExtents.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Domain.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/RegisterDerivedWithCharm.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionalId.hpp"
#include "Domain/Structure/DirectionalIdMap.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Domain/Structure/Side.hpp"
#include "Domain/Tags.hpp"
#include "Domain/Tags/NeighborMesh.hpp"
#include "Domain/TagsTimeDependent.hpp"
#include "Evolution/Actions/RunEventsAndDenseTriggers.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/BoundaryCorrectionTags.hpp"
#include "Evolution/DgSubcell/Actions/Initialize.hpp"
#include "Evolution/DgSubcell/Actions/Labels.hpp"
#include "Evolution/DgSubcell/Actions/ReconstructionCommunication.hpp"
#include "Evolution/DgSubcell/Actions/SelectNumericalMethod.hpp"
#include "Evolution/DgSubcell/Actions/TakeTimeStep.hpp"
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/GetTciDecision.hpp"
#include "Evolution/DgSubcell/GhostData.hpp"
#include "Evolution/DgSubcell/Mesh.hpp"
#include "Evolution/DgSubcell/NeighborReconstructedFaceSolution.hpp"
#include "Evolution/DgSubcell/PrepareNeighborData.hpp"
#include "Evolution/DgSubcell/Projection.hpp"
#include "Evolution/DgSubcell/Reconstruction.hpp"
#include "Evolution/DgSubcell/ReconstructionMethod.hpp"
#include "Evolution/DgSubcell/SetInterpolators.hpp"
#include "Evolution/DgSubcell/SubcellOptions.hpp"
#include "Evolution/DgSubcell/Tags/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/Coordinates.hpp"
#include "Evolution/DgSubcell/Tags/GhostDataForReconstruction.hpp"
#include "Evolution/DgSubcell/Tags/Jacobians.hpp"
#include "Evolution/DgSubcell/Tags/Mesh.hpp"
#include "Evolution/DgSubcell/Tags/MeshForGhostData.hpp"
#include "Evolution/DgSubcell/Tags/SubcellOptions.hpp"
#include "Evolution/DgSubcell/Tags/TciStatus.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/ApplyBoundaryCorrections.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/AuxiliaryGhostData.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/ComputeTimeDerivative.hpp"
#include "Evolution/DiscontinuousGalerkin/InboxTags.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/Mortars.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarDataHolder.hpp"
#include "Evolution/DiscontinuousGalerkin/MortarTags.hpp"
#include "Evolution/Initialization/DgDomain.hpp"
#include "Evolution/Systems/Ccz4/BoundaryConditions/BoundaryCondition.hpp"
#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/ApplyFilter.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/BoundaryConditionGhostData.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/Derivatives.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/Reconstructor.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/RegisterDerivedWithCharm.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/ResizeTimeDerivatives.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/SetInitialEta.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/SetK0.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/Tags.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/UnlimitedDeg4Prim.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/DirichletAnalytic.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryCorrections/UpwindGradientProjection.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryReadoutActions.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Filter.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/FiniteDifferenceGradients.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Initialize.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NeighborPackagedData.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/SubcellStepActions.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TimeDerivative.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "Framework/ActionTesting.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Tags/Formulation.hpp"
#include "NumericalAlgorithms/FiniteDifference/DerivativeOrder.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/None.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Tag.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "ParallelAlgorithms/Actions/AddSimpleTags.hpp"
#include "ParallelAlgorithms/Actions/InitializeItems.hpp"
#include "ParallelAlgorithms/Actions/MutateApply.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/DenseTrigger.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/EventsAndDenseTriggers.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/EventsAndTriggers.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/WhenToCheck.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Minkowski.hpp"
#include "PointwiseFunctions/ConstraintDamping/Constant.hpp"
#include "PointwiseFunctions/ConstraintDamping/DampingFunction.hpp"
#include "PointwiseFunctions/ConstraintDamping/RegisterDerivedWithCharm.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Time/Actions/SelfStartActions.hpp"
#include "Time/AdvanceTime.hpp"
#include "Time/History.hpp"
#include "Time/Slab.hpp"
#include "Time/Tags/AdaptiveSteppingDiagnostics.hpp"
#include "Time/Tags/HistoryEvolvedVariables.hpp"
#include "Time/Tags/StepNumberWithinSlab.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/AdamsBashforth.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;
using system = gp::System;
using variables_tag = system::variables_tag;
using variables_tags = variables_tag::tags_list;
using dt_variables_tag = db::add_tag_prefix<::Tags::dt, variables_tag>;
using history_tag = ::Tags::HistoryEvolvedVariables<variables_tag>;
using Vars = variables_tag::type;
using DtVars = dt_variables_tag::type;
using physical_tags = system::physical_tags;
using filter_tag = Filters::runtime::Tags::SpectralFilter<3, variables_tags>;
using AuxInbox =
    evolution::dg::Tags::BoundaryCorrectionAndGhostCellsInbox<3, false, true>;
using PhysicalInbox =
    evolution::dg::Tags::BoundaryCorrectionAndGhostCellsInbox<3, false, false>;
using Minkowski = Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::Minkowski<3>>;
using KerrSchild = Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::KerrSchild>;
using ActiveGrid = evolution::dg::subcell::ActiveGrid;
using GhostDataMap = DirectionalIdMap<3, evolution::dg::subcell::GhostData>;

// The periodic brick: four elements along x, of which the first two use DG
// and the last two finite differences, so that the x-interfaces are DG-DG,
// DG-FD, FD-FD and (periodically) FD-DG. Each element is its own neighbor
// along y and z.
constexpr size_t number_of_elements = 4;
constexpr size_t dg_points = 4;
const std::array<double, 3> element_lengths{{1.0, 1.2, 0.9}};

bool uses_dg(const ElementId<3>& id) { return id.segment_id(0).index() < 2; }

ElementId<3> element_id(const size_t index_x) {
  return {0, {{SegmentId{2, index_x}, SegmentId{0, 0}, SegmentId{0, 0}}}};
}

domain::creators::Brick brick() {
  return {{{0.0, 0.0, 0.0}},
          {{number_of_elements * element_lengths[0], element_lengths[1],
            element_lengths[2]}},
          {{2, 0, 0}},
          {{dg_points, dg_points, dg_points}},
          {{true, true, true}}};
}

std::vector<ElementId<3>> all_ids() {
  std::vector<ElementId<3>> ids{};
  for (size_t i = 0; i < number_of_elements; ++i) {
    ids.push_back(element_id(i));
  }
  return ids;
}

// The lattice with analytic (Kerr-Schild) external boundaries: four blocks
// of one element each along x, of which the last is DG-only. With finite
// differences allowed at external boundaries (as in EvolveCcz4),
// `SetSubcellGrid` selects finite differences for the first two blocks and DG
// for the last two (DG-only, or bordering a DG-only block), so that the
// x-interfaces are FD-FD, FD-DG and DG-DG. Every element is at the external y
// and z boundaries, the first also at the lower x boundary and the last at
// the upper x boundary.
constexpr size_t number_of_lattice_blocks = 4;
const std::array<double, 3> lattice_lower_corner{{3.0, -0.6, -0.45}};

std::vector<ElementId<3>> lattice_ids() {
  std::vector<ElementId<3>> ids{};
  for (size_t block = 0; block < number_of_lattice_blocks; ++block) {
    ids.emplace_back(block);
  }
  return ids;
}

bool uses_dg_in_lattice(const ElementId<3>& id) { return id.block_id() >= 2; }

KerrSchild kerr_schild() {
  return KerrSchild{gr::Solutions::KerrSchild{
      1.0, {{0.5, -0.2, 0.0}}, {{-0.2, 0.0, 0.3}}, {{0.0, 0.0, 0.0}}}};
}

domain::creators::AlignedLattice<3> lattice() {
  std::array<std::vector<double>, 3> block_bounds{};
  for (size_t block = 0; block <= number_of_lattice_blocks; ++block) {
    block_bounds[0].push_back(lattice_lower_corner[0] +
                              static_cast<double>(block) * element_lengths[0]);
  }
  for (size_t d = 1; d < 3; ++d) {
    gsl::at(block_bounds, d) = {
        gsl::at(lattice_lower_corner, d),
        gsl::at(lattice_lower_corner, d) + gsl::at(element_lengths, d)};
  }
  std::array<
      std::array<std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>,
                 2>,
      3>
      boundary_conditions{};
  for (auto& lower_and_upper : boundary_conditions) {
    for (auto& boundary_condition : lower_and_upper) {
      boundary_condition =
          std::make_unique<gp::BoundaryConditions::DirichletAnalytic>(
              std::make_unique<KerrSchild>(kerr_schild()));
    }
  }
  return domain::creators::AlignedLattice<3>(
      block_bounds, {{0, 0, 0}}, {{dg_points, dg_points, dg_points}}, {}, {},
      {}, std::move(boundary_conditions));
}

// Fixes the numerical method of each element (in a periodic domain
// `SetSubcellGrid` selects finite differences everywhere) and sizes its
// evolved variables for it, before the initial data are set.
struct SetActiveGridForTest {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ElementId<3>& id, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const size_t number_of_points =
        uses_dg(id)
            ? db::get<domain::Tags::Mesh<3>>(box).number_of_grid_points()
            : db::get<evolution::dg::subcell::Tags::Mesh<3>>(box)
                  .number_of_grid_points();
    db::mutate<evolution::dg::subcell::Tags::ActiveGrid, variables_tag>(
        [&id, &number_of_points](const auto active_grid, const auto vars) {
          *active_grid = uses_dg(id) ? ActiveGrid::Dg : ActiveGrid::Subcell;
          vars->initialize(number_of_points);
        },
        make_not_null(&box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

// As in EvolveCcz4 (with the active grid of the periodic brick fixed after
// SetSubcellGrid, the neighbor active grids set only with fixed active grids,
// and the time-stepping, filter and dense-trigger items given directly).
template <typename Metavariables>
using initialization_actions = tmpl::flatten<tmpl::list<
    Initialization::Actions::InitializeItems<
        evolution::dg::Initialization::Domain<Metavariables>>,
    evolution::dg::subcell::Actions::SetSubcellGrid<3, system, true>,
    typename Metavariables::after_set_subcell_grid,
    gp::Actions::CheckFiniteDifferenceOptions,
    ::Actions::MutateApply<evolution::dg::subcell::SetInterpolators<
        3, Ccz4::fd::Tags::Reconstructor>>,
    ::Actions::MutateApply<Ccz4::fd::ResizeTimeDerivatives>,
    gp::Actions::SetInitialData,
    ::Actions::MutateApply<gp::EnforceAlgebraicConstraints>,
    evolution::dg::Initialization::Mortars<3>,
    Initialization::Actions::AddSimpleTags<Ccz4::fd::SetInitialEta,
                                           Ccz4::fd::SetK0>,
    Initialization::Actions::InitializeItems<gp::InitializeLocalOperators>,
    gp::Actions::InitializeBoundaryReadouts>>;

// The production DG-subcell step and the time advance.
using evolve_actions = tmpl::push_back<gp::subcell_step_actions,
                                       ::Actions::MutateApply<AdvanceTime<>>>;

template <typename Metavariables>
struct Component {
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockArrayChare;
  using array_index = ElementId<3>;
  using simple_tags = tmpl::list<
      domain::Tags::InitialExtents<3>, domain::Tags::InitialRefinementLevels<3>,
      evolution::dg::Tags::Quadrature, ::Tags::TimeStepId,
      ::Tags::Next<::Tags::TimeStepId>, ::Tags::TimeStep, ::Tags::Time,
      ::Tags::StepNumberWithinSlab, ::Tags::AdaptiveSteppingDiagnostics,
      variables_tag, dt_variables_tag, history_tag, filter_tag,
      ::Tags::EventsAndDenseTriggers, ::Tags::PreviousTriggerTime>;
  using compute_tags =
      tmpl::push_back<time_stepper_ref_tags<TimeStepper>,
                      Ccz4::Tags::Kappa1Compute, Ccz4::Tags::Kappa2Compute>;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<
          Parallel::Phase::Initialization,
          tmpl::push_front<
              initialization_actions<Metavariables>,
              ActionTesting::InitializeDataBox<simple_tags, compute_tags>>>,
      Parallel::PhaseActions<
          Parallel::Phase::InitializeTimeStepperHistory,
          tmpl::push_front<
              SelfStart::self_start_procedure<gp::subcell_step_actions,
                                              gp::SystemWithBoundaryReadouts>,
              gp::Actions::SetInitialBoundaryReadouts>>,
      Parallel::PhaseActions<Parallel::Phase::Evolve, evolve_actions>>;
};

// The periodic brick, or (`OnLattice`) the lattice with external boundaries.
// With `FixedActiveGrids`, the active grids are those that SetSubcellGrid
// selects (on the brick, finite differences everywhere, instead of those set
// by the test), and ghost data are sent only to the neighbors that use them.
// With `ReuseAuxiliaryGhostData` (as in EvolveCcz4), in addition the
// finite-difference elements send each other only the physical fields, and
// only in the first exchange.
template <bool OnLattice, bool FixedActiveGrids = false,
          bool ReuseAuxiliaryGhostData = false>
struct MetavariablesImpl {
  static_assert(FixedActiveGrids or not ReuseAuxiliaryGhostData,
                "Reusing the auxiliary ghost data requires fixed active "
                "grids.");
  static constexpr size_t volume_dim = 3;
  static constexpr bool local_time_stepping = false;
  using system = gp::System;
  using component_list = tmpl::list<Component<MetavariablesImpl>>;
  using after_set_subcell_grid = tmpl::conditional_t<
      FixedActiveGrids,
      evolution::dg::subcell::Actions::SetNeighborActiveGrids<3>,
      tmpl::conditional_t<OnLattice, tmpl::list<>, SetActiveGridForTest>>;
  static std::vector<ElementId<3>> element_ids() {
    return OnLattice ? lattice_ids() : all_ids();
  }
  using const_global_cache_tags = tmpl::list<
      ::Tags::ConcreteTimeStepper<TimeStepper>, Ccz4::Tags::Kappa3,
      evolution::initial_data::Tags::InitialData, Ccz4::fd::Tags::Reconstructor,
      Ccz4::fd::Tags::KreissOligerEpsilon, Ccz4::fd::Tags::EvolveLapseAndShift,
      Ccz4::fd::Tags::ConstrainedEvolution, Ccz4::fd::Tags::EtaConstant,
      Ccz4::Tags::DampingFunctionKappa1, Ccz4::Tags::DampingFunctionKappa2,
      ::Tags::EventsAndTriggers<Triggers::WhenToCheck::AtSlabs>>;
  struct SubcellOptions {
    static constexpr bool subcell_enabled = true;
    static constexpr bool subcell_enabled_at_external_boundary = OnLattice;
    static constexpr bool active_grids_fixed_at_initialization =
        FixedActiveGrids;
    static constexpr bool reuse_auxiliary_finite_difference_ghost_data =
        ReuseAuxiliaryGhostData;
    using finite_difference_neighbor_ghost_tags =
        Ccz4::fd::System::original_evolved_variables_tags;
    template <typename DbTagsList>
    static constexpr size_t ghost_zone_size(
        const db::DataBox<DbTagsList>& box) {
      return db::get<Ccz4::fd::Tags::Reconstructor>(box).ghost_zone_size();
    }
    using GhostVariables = Ccz4::fd::GhostVariables;
    using DgComputeSubcellNeighborPackagedData = gp::NeighborPackagedData;
  };
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<
            evolution::BoundaryCorrection,
            tmpl::list<gp::BoundaryCorrections::UpwindGradientProjection>>,
        tmpl::pair<
            Ccz4::BoundaryConditions::BoundaryCondition,
            tmpl::list<gp::BoundaryConditions::DirichletAnalytic,
                       domain::BoundaryConditions::Periodic<
                           Ccz4::BoundaryConditions::BoundaryCondition>>>,
        tmpl::pair<evolution::initial_data::InitialData,
                   tmpl::list<Minkowski, KerrSchild>>,
        tmpl::pair<DenseTrigger, tmpl::list<>>,
        tmpl::pair<Event, tmpl::list<>>>;
  };
};

using Metavariables = MetavariablesImpl<false>;
using LatticeMetavariables = MetavariablesImpl<true>;
using component = Component<Metavariables>;
using lattice_component = Component<LatticeMetavariables>;
using MockRuntimeSystem = ActionTesting::MockRuntimeSystem<Metavariables>;
using LatticeRuntimeSystem =
    ActionTesting::MockRuntimeSystem<LatticeMetavariables>;
using FixedLatticeMetavariables = MetavariablesImpl<true, true>;
using ReusedLatticeMetavariables = MetavariablesImpl<true, true, true>;
// The brick with finite differences everywhere
using FdBrickMetavariables = MetavariablesImpl<false, true>;
using ReusedFdBrickMetavariables = MetavariablesImpl<false, true, true>;

template <typename Tag, typename Metavars>
const auto& get_tag(const ActionTesting::MockRuntimeSystem<Metavars>& runner,
                    const ElementId<3>& id) {
  return ActionTesting::get_databox_tag<Component<Metavars>, Tag>(runner, id);
}

constexpr size_t time_stepper_order = 2;
constexpr double kappa_1 = 0.001;
constexpr double eta = 1.0;
const Slab slab{0.0, 0.002};

template <typename Metavars>
tuples::tagged_tuple_from_typelist<
    Parallel::get_const_global_cache_tags<Metavars>>
make_cache(const DomainCreator<3>& creator,
           std::unique_ptr<evolution::initial_data::InitialData> initial_data,
           std::optional<std::vector<std::string>> only_dg_block_names) {
  tuples::tagged_tuple_from_typelist<
      Parallel::get_const_global_cache_tags<Metavars>>
      cache{};
  get<domain::Tags::Domain<3>>(cache) = creator.create_domain();
  get<::Tags::ConcreteTimeStepper<TimeStepper>>(cache) =
      std::make_unique<TimeSteppers::AdamsBashforth>(time_stepper_order);
  get<Ccz4::Tags::Kappa3>(cache) = 0.5;
  get<evolution::Tags::BoundaryCorrection>(cache) =
      std::make_unique<gp::BoundaryCorrections::UpwindGradientProjection>(
          gp::BoundaryCorrections::ExternalCorrection::Upwind, 1.0, 1.0, 1.0);
  get<gp::Tags::TopShellFilterGain>(cache) = 0.1;
  get<gp::Tags::ShellAngularModesToKill>(cache) = 4;
  get<::dg::Tags::Formulation>(cache) = ::dg::Formulation::StrongInertial;
  get<domain::Tags::ExternalBoundaryConditions<3>>(cache) =
      creator.external_boundary_conditions();
  get<evolution::initial_data::Tags::InitialData>(cache) =
      std::move(initial_data);
  const evolution::dg::subcell::SubcellOptions subcell_options_with_names{
      4.0,
      1_st,
      1.0e-3,
      1.0e-4,
      false,
      false,
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim,
      false,
      std::move(only_dg_block_names),
      ::fd::DerivativeOrder::Two,
      1,
      1,
      1};
  get<evolution::dg::subcell::Tags::SubcellOptions<3>>(cache) =
      evolution::dg::subcell::SubcellOptions{subcell_options_with_names,
                                             creator};
  get<Ccz4::fd::Tags::Reconstructor>(cache) =
      std::make_unique<Ccz4::fd::UnlimitedDeg4Prim>();
  get<Ccz4::fd::Tags::KreissOligerEpsilon>(cache) = 0.1;
  get<Ccz4::fd::Tags::EvolveLapseAndShift>(cache) = true;
  get<Ccz4::fd::Tags::ConstrainedEvolution>(cache) = true;
  get<Ccz4::fd::Tags::EtaConstant>(cache) = eta;
  get<Ccz4::Tags::DampingFunctionKappa1>(cache) =
      std::make_unique<ConstraintDamping::Constant<3, Frame::Grid>>(kappa_1);
  get<Ccz4::Tags::DampingFunctionKappa2>(cache) =
      std::make_unique<ConstraintDamping::Constant<3, Frame::Grid>>(0.0);
  return cache;
}

// Emplaces and initializes the elements, and checks their numerical
// methods.
template <typename Metavars>
void initialize_elements(
    const gsl::not_null<ActionTesting::MockRuntimeSystem<Metavars>*> runner,
    const DomainCreator<3>& creator,
    const std::function<bool(const ElementId<3>&)>& expect_dg) {
  const TimeDelta step = slab.duration();
  for (const auto& id : Metavars::element_ids()) {
    ActionTesting::emplace_array_component_and_initialize<Component<Metavars>>(
        runner, ActionTesting::NodeId{0}, ActionTesting::LocalCoreId{0}, id,
        {creator.initial_extents(), creator.initial_refinement_levels(),
         Spectral::Quadrature::GaussLobatto, TimeStepId{},
         TimeStepId{true, 1 - static_cast<int64_t>(time_stepper_order),
                    slab.start()},
         step, slab.start().value(), uint64_t{0},
         ::Tags::AdaptiveSteppingDiagnostics::type{}, Vars{1, 777.0},
         DtVars{1, 0.0}, history_tag::type{1},
         std::unique_ptr<Filters::runtime::Filter<3, variables_tags>>{
             std::make_unique<Filters::runtime::None<3, variables_tags>>(
                 std::nullopt)},
         EventsAndDenseTriggers(EventsAndDenseTriggers::ConstructionType{}),
         std::optional<double>{}});
    for (size_t a = 0; a < tmpl::size<initialization_actions<Metavars>>::value;
         ++a) {
      ActionTesting::next_action<Component<Metavars>>(runner, id);
    }
    CAPTURE(id);
    CHECK(get_tag<evolution::dg::subcell::Tags::ActiveGrid>(*runner, id) ==
          (expect_dg(id) ? ActiveGrid::Dg : ActiveGrid::Subcell));
  }
}

template <typename Metavars>
size_t next_action(const ActionTesting::MockRuntimeSystem<Metavars>& runner,
                   const ElementId<3>& id) {
  return ActionTesting::get_next_action_index<Component<Metavars>>(runner, id);
}

template <typename Action>
constexpr size_t index_of = tmpl::index_of<evolve_actions, Action>::value;

// Runs the elements, in the order of `schedule` (0: forward, 1: reverse,
// each element until it blocks; 2: forward, one action per element and
// sweep), until `stop(id)` holds for all of them. Fails on a deadlock.
template <typename Metavars>
void run_until(
    const gsl::not_null<ActionTesting::MockRuntimeSystem<Metavars>*> runner,
    const size_t schedule,
    const std::function<bool(const ElementId<3>&)>& stop) {
  std::vector<ElementId<3>> order = Metavars::element_ids();
  if (schedule == 1) {
    std::reverse(order.begin(), order.end());
  }
  for (size_t sweep = 0; sweep < 100000; ++sweep) {
    bool progress = false;
    bool done = true;
    for (const auto& id : order) {
      while (not stop(id) and
             ActionTesting::next_action_if_ready<Component<Metavars>>(runner,
                                                                      id)) {
        progress = true;
        if (schedule == 2) {
          break;
        }
      }
      done = done and stop(id);
    }
    if (done) {
      return;
    }
    REQUIRE(progress);  // otherwise the protocol deadlocked
  }
  REQUIRE(false);
}

// Whether the element has completed `steps` steps (and not started another).
// Each step is a slab.
template <typename Metavars>
std::function<bool(const ElementId<3>&)> completed(
    const ActionTesting::MockRuntimeSystem<Metavars>& runner,
    const size_t steps) {
  const double target = static_cast<double>(steps) * slab.duration().value();
  return [&runner, target](const ElementId<3>& id) {
    return std::abs(get_tag<::Tags::Time>(runner, id) - target) < 1.0e-14 and
           next_action(runner, id) == 0;
  };
}

template <typename Metavars>
void check_inboxes_empty(
    const ActionTesting::MockRuntimeSystem<Metavars>& runner) {
  for (const auto& id : Metavars::element_ids()) {
    CAPTURE(id);
    CHECK(
        ActionTesting::get_inbox_tag<Component<Metavars>, AuxInbox>(runner, id)
            .messages.empty());
    CHECK(ActionTesting::get_inbox_tag<Component<Metavars>, PhysicalInbox>(
              runner, id)
              .messages.empty());
  }
}

template <typename Metavars>
const tnsr::I<DataVector, 3>& active_coordinates(
    const ActionTesting::MockRuntimeSystem<Metavars>& runner,
    const ElementId<3>& id) {
  return get_tag<evolution::dg::subcell::Tags::ActiveGrid>(runner, id) ==
                 ActiveGrid::Dg
             ? get_tag<domain::Tags::Coordinates<3, Frame::Inertial>>(runner,
                                                                      id)
             : get_tag<evolution::dg::subcell::Tags::Coordinates<
                   3, Frame::Inertial>>(runner, id);
}

// Runs the production self-start procedure (the step actions on all elements)
// and enters the evolution phase at the start of the slab.
template <typename Metavars>
void self_start(
    const gsl::not_null<ActionTesting::MockRuntimeSystem<Metavars>*> runner,
    const size_t schedule) {
  ActionTesting::set_phase(runner,
                           Parallel::Phase::InitializeTimeStepperHistory);
  run_until(runner, schedule, [&runner](const ElementId<3>& id) {
    return ActionTesting::get_terminate<Component<Metavars>>(*runner, id);
  });
  for (const auto& id : Metavars::element_ids()) {
    CHECK(get_tag<::Tags::TimeStepId>(*runner, id) ==
          TimeStepId(true, 0, slab.start()));
    CHECK(get_tag<history_tag>(*runner, id).integration_order() ==
          time_stepper_order);
  }
  check_inboxes_empty(*runner);
  ActionTesting::set_phase(runner, Parallel::Phase::Evolve);
}

constexpr double gradient_poison = 3.0e3;

void poison_gradients(const gsl::not_null<MockRuntimeSystem*> runner) {
  for (const auto& id : all_ids()) {
    auto& box = ActionTesting::get_databox<component>(runner, id);
    db::mutate<variables_tag>(
        [](const auto vars) {
          for (auto& component : get<gp::Tags::PotentialGradients>(*vars)) {
            component = gradient_poison;
          }
        },
        make_not_null(&box));
  }
}

// Minkowski data stay Minkowski, to roundoff, through two steps of the hybrid
// scheme (Gamma-driver damping eta = 1, kappa_1 = 0.001), and every exchange
// is consumed.
void test_minkowski(const size_t schedule) {
  CAPTURE(schedule);
  MockRuntimeSystem runner{
      make_cache<Metavariables>(brick(), std::make_unique<Minkowski>(),
                                std::nullopt),
      tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>{}};
  initialize_elements(make_not_null(&runner), brick(), uses_dg);
  self_start(make_not_null(&runner), schedule);
  poison_gradients(make_not_null(&runner));
  for (size_t steps = 1; steps <= 2; ++steps) {
    run_until(make_not_null(&runner), schedule, completed(runner, steps));
    check_inboxes_empty(runner);
  }
  for (const auto& id : all_ids()) {
    CAPTURE(id);
    const auto& vars = get_tag<variables_tag>(runner, id);
    const auto exact = Minkowski{}.variables(active_coordinates(runner, id),
                                             0.0, physical_tags{});
    tmpl::for_each<physical_tags>(
        [&vars, &exact]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          CAPTURE(db::tag_name<Tag>());
          for (size_t c = 0; c < get<Tag>(vars).size(); ++c) {
            CHECK(max(abs(get<Tag>(vars)[c] - get<Tag>(exact)[c])) < 1.0e-12);
          }
        });
  }
}

// A smooth admissible state, periodic on the brick: anisotropic H, non-unit
// conformal factor and lapse, nonzero shift and velocities.
Vars smooth_state(const tnsr::I<DataVector, 3>& x) {
  const size_t number_of_points = get<0>(x).size();
  const std::array<double, 3> wave_numbers{
      {2.0 * M_PI / (number_of_elements * element_lengths[0]),
       2.0 * M_PI / element_lengths[1], 2.0 * M_PI / element_lengths[2]}};
  helpers::ChartData chart(number_of_points);
  for (size_t s = 0; s < number_of_points; ++s) {
    std::array<double, 3> phase{};
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(phase, i) = gsl::at(wave_numbers, i) * x.get(i)[s];
    }
    const auto mode = [&phase](const size_t c) {
      const double k = static_cast<double>(c);
      return std::sin(phase[0] + 0.7 * k) + 0.5 * std::cos(phase[1] + 1.3 * k) +
             0.3 * std::sin(phase[2] - 0.4 * k);
    };
    gp::PotentialVector u{};
    gp::VelocityVector w{};
    for (size_t c = 0; c < 5; ++c) {
      gsl::at(u, gp::PotentialIndex::log_metric + c) = 0.05 * mode(c);
    }
    u[gp::PotentialIndex::conformal_factor] = 1.0 + 0.05 * mode(5);
    u[gp::PotentialIndex::lapse] = 1.0 + 0.05 * mode(6);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(u, gp::PotentialIndex::shift + i) = 0.02 * mode(7 + i);
    }
    for (size_t c = 0; c < gp::number_of_velocities; ++c) {
      gsl::at(w, c) = 0.02 * mode(10 + c);
    }
    chart.set(s, u, w);
  }
  Vars vars{number_of_points, gradient_poison};
  get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(vars) =
      chart.conformal_metric;
  get<Ccz4::Tags::ConformalFactor<DataVector>>(vars) = chart.conformal_factor;
  get<Ccz4::Tags::ATilde<DataVector, 3>>(vars) = chart.a_tilde;
  get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(vars) =
      chart.trace_extrinsic_curvature;
  get<Ccz4::Tags::Theta<DataVector>>(vars) = chart.theta;
  get<Ccz4::Tags::GammaHat<DataVector, 3>>(vars) = chart.gamma_hat;
  get<gr::Tags::Lapse<DataVector>>(vars) = chart.lapse;
  get<gr::Tags::Shift<DataVector, 3>>(vars) = chart.shift;
  get<Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(vars) = chart.b;
  return vars;
}

// Sets the smooth state on all elements.
template <typename Metavars>
void set_smooth_state(
    const gsl::not_null<ActionTesting::MockRuntimeSystem<Metavars>*> runner) {
  for (const auto& id : Metavars::element_ids()) {
    const Vars state = smooth_state(active_coordinates(*runner, id));
    db::mutate<variables_tag>(
        [&state](const auto vars) { *vars = state; },
        make_not_null(
            &ActionTesting::get_databox<Component<Metavars>>(runner, id)));
  }
}

// On a DG element stopped after ApplyBoundaryCorrectionsToTimeDerivative
// (before DrainAuxiliaryGhostData and FinalizeTimeDerivative) whose
// neighbor in `direction` uses finite differences and is stopped before its
// TakeTimeStep:
// - the physical (and gradient) time derivatives are still zero;
// - the DG element's stored gradients are those of the current state (not the
//   poisoned old ones);
// - the neighbor's package stored on the mortar is the package of the
//   neighbor-side face values predicted, with independent degree-4 Lagrange
//   weights, from the subcell projection of the DG element's volume and the
//   neighbor's actual cells (its current physical fields and the gradients
//   it computed this step, not its poisoned old ones), reconstructed onto
//   the DG face.
void check_dg_element(const MockRuntimeSystem& runner, const ElementId<3>& id,
                      const Direction<3>& direction,
                      const ElementId<3>& neighbor_id) {
  CAPTURE(id);
  CAPTURE(direction);
  REQUIRE(next_action(runner, id) ==
          index_of<evolution::dg::Actions::DrainAuxiliaryGhostData<3, false>>);
  REQUIRE(next_action(runner, neighbor_id) ==
          index_of<evolution::dg::subcell::fd::Actions::TakeTimeStep<
              Ccz4::fd::SoTimeDerivative>>);
  const auto& dt_vars = get_tag<dt_variables_tag>(runner, id);
  for (size_t i = 0; i < dt_vars.size(); ++i) {
    CHECK(dt_vars.data()[i] == 0.0);
  }

  const Vars& vars = get_tag<variables_tag>(runner, id);
  {
    Vars recomputed = vars;
    for (auto& component : get<gp::Tags::PotentialGradients>(recomputed)) {
      component = gradient_poison;
    }
    DtVars dt_recomputed{vars.number_of_grid_points()};
    gp::Tags::RhsTargets::type targets{};
    gp::ComputeVolumeTargets::apply(
        make_not_null(&recomputed), make_not_null(&dt_recomputed),
        make_not_null(&targets), get_tag<domain::Tags::Mesh<3>>(runner, id),
        get_tag<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                              Frame::Inertial>>(runner, id),
        get_tag<Ccz4::Tags::Kappa1>(runner, id),
        get_tag<Ccz4::Tags::Kappa2>(runner, id),
        get_tag<Ccz4::Tags::Kappa3>(runner, id),
        get_tag<Ccz4::Tags::Eta<DataVector>>(runner, id),
        get_tag<Ccz4::Tags::K0<DataVector>>(runner, id),
        get_tag<gp::Tags::LocalOperators>(runner, id),
        get_tag<gp::Tags::TopShellFilterGain>(runner, id));
    CHECK(get<gp::Tags::PotentialGradients>(vars) ==
          get<gp::Tags::PotentialGradients>(recomputed));
  }

  const Mesh<3>& dg_mesh = get_tag<domain::Tags::Mesh<3>>(runner, id);
  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(dg_mesh);
  REQUIRE(get_tag<evolution::dg::subcell::Tags::Mesh<3>>(runner, neighbor_id) ==
          subcell_mesh);
  const Vars& neighbor_vars = get_tag<variables_tag>(runner, neighbor_id);
  REQUIRE(neighbor_vars.number_of_grid_points() ==
          subcell_mesh.number_of_grid_points());
  CHECK(max(abs(get<0, 0>(get<gp::Tags::PotentialGradients>(neighbor_vars)))) <
        1.0);

  const size_t dim = direction.dimension();
  const size_t n = subcell_mesh.extents(dim);
  const double delta = 2.0 / static_cast<double>(n);
  const Vars projected = evolution::dg::subcell::fd::project(
      vars, dg_mesh, subcell_mesh.extents());
  // Host cells k = 0, 1 and neighbor cells k = -1, -2, -3 counted from the
  // face; the cells are aligned (same block).
  const auto layer = [&](const int k) {
    if (k >= 0) {
      const size_t index = direction.side() == Side::Upper
                               ? n - 1 - static_cast<size_t>(k)
                               : static_cast<size_t>(k);
      return data_on_slice(projected, subcell_mesh.extents(), dim, index);
    }
    const auto j = static_cast<size_t>(-k - 1);
    const size_t index = direction.side() == Side::Upper ? j : n - 1 - j;
    return data_on_slice(neighbor_vars, subcell_mesh.extents(), dim, index);
  };
  const std::array<int, 5> cells{{1, 0, -1, -2, -3}};
  std::array<double, 5> nodes{};
  for (size_t m = 0; m < 5; ++m) {
    gsl::at(nodes, m) =
        1.0 - (static_cast<double>(gsl::at(cells, m)) + 0.5) * delta;
  }
  const auto weights = helpers::lagrange_weights(nodes, 1.0);
  Vars face_values{subcell_mesh.extents().slice_away(dim).product(), 0.0};
  for (size_t m = 0; m < 5; ++m) {
    face_values += gsl::at(weights, m) * layer(gsl::at(cells, m));
  }
  tnsr::i<DataVector, 3> reversed_normal{face_values.number_of_grid_points(),
                                         0.0};
  reversed_normal.get(dim) = -static_cast<double>(direction.sign());
  const auto fd_package = gp::package_finite_difference_face(
      std::move(face_values), reversed_normal,
      gp::BoundaryCorrections::UpwindGradientProjection{
          gp::BoundaryCorrections::ExternalCorrection::Upwind, 1.0, 1.0, 1.0},
      direction);
  const auto expected = evolution::dg::subcell::fd::reconstruct(
      fd_package, dg_mesh.slice_away(dim),
      subcell_mesh.extents().slice_away(dim),
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim);

  const auto& neighbor_data =
      get_tag<evolution::dg::Tags::MortarData<3>>(runner, id)
          .at(DirectionalId<3>{direction, neighbor_id})
          .neighbor();
  REQUIRE(neighbor_data.mortar_data.has_value());
  CHECK(neighbor_data.mortar_mesh == std::optional{dg_mesh.slice_away(dim)});
  const DataVector& stored = *neighbor_data.mortar_data;
  REQUIRE(stored.size() == expected.size());
  double largest_difference = 0.0;
  for (size_t i = 0; i < stored.size(); ++i) {
    largest_difference =
        std::max(largest_difference, std::abs(stored[i] - expected.data()[i]));
  }
  CAPTURE(largest_difference);
  CHECK(largest_difference < 1.0e-11);
}

// A smooth nonconstant state with poisoned stored gradients, over two steps
// with different schedules: at each step the DG elements next to the
// finite-difference elements are checked between their boundary
// corrections and their finalization.
void test_smooth_state() {
  MockRuntimeSystem runner{
      make_cache<Metavariables>(brick(), std::make_unique<Minkowski>(),
                                std::nullopt),
      tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>{}};
  initialize_elements(make_not_null(&runner), brick(), uses_dg);
  set_smooth_state(make_not_null(&runner));
  self_start(make_not_null(&runner), 2);
  const auto& ids = all_ids();
  const auto stop_for_check = [&runner](const ElementId<3>& id) {
    return next_action(runner, id) ==
           (uses_dg(id)
                ? index_of<
                      evolution::dg::Actions::DrainAuxiliaryGhostData<3, false>>
                : index_of<evolution::dg::subcell::fd::Actions::TakeTimeStep<
                      Ccz4::fd::SoTimeDerivative>>);
  };
  for (size_t steps = 1; steps <= 2; ++steps) {
    CAPTURE(steps);
    poison_gradients(make_not_null(&runner));
    // Forward greedy for the first step, round robin for the second.
    run_until(make_not_null(&runner), steps == 1 ? 0 : 2, stop_for_check);
    check_dg_element(runner, ids[1], Direction<3>::upper_xi(), ids[2]);
    check_dg_element(runner, ids[0], Direction<3>::lower_xi(), ids[3]);
    run_until(make_not_null(&runner), steps == 1 ? 1 : 0,
              completed(runner, steps));
    check_inboxes_empty(runner);
    for (const auto& id : ids) {
      CHECK(get_tag<::Tags::Time>(runner, id) ==
            approx(static_cast<double>(steps) * slab.duration().value()));
    }
  }
}

// The logical coordinates of the ghost cells of the face in `direction`,
// without the ghost-zone coordinate helper: `ghost_zone_size` cells continuing
// the uniform cell-centered grid outside the face, ordered like the volume
// cells, at the tangential coordinates of the cells.
tnsr::I<DataVector, 3, Frame::ElementLogical> ghost_logical_coordinates(
    const Mesh<3>& mesh, const size_t ghost_zone_size,
    const Direction<3>& direction) {
  const size_t dim = direction.dimension();
  Index<3> extents = mesh.extents();
  extents[dim] = ghost_zone_size;
  tnsr::I<DataVector, 3, Frame::ElementLogical> coords{extents.product()};
  for (IndexIterator<3> index(extents); index; ++index) {
    for (size_t d = 0; d < 3; ++d) {
      const double spacing = 2.0 / static_cast<double>(mesh.extents(d));
      const auto i = static_cast<double>(index()[d]);
      if (d == dim) {
        const double depth =
            direction.side() == Side::Upper
                ? i + 0.5
                : static_cast<double>(ghost_zone_size) - i - 0.5;
        coords.get(d)[index.collapsed_index()] =
            direction.sign() * (1.0 + depth * spacing);
      } else {
        coords.get(d)[index.collapsed_index()] = -1.0 + (i + 0.5) * spacing;
      }
    }
  }
  return coords;
}

// Checks the ghost data of a finite-difference element of the lattice and
// returns the entries of its neighbors. With `external_entries`, there is an
// entry in each external direction with the full ghost-data layout: the
// Kerr-Schild fields at the ghost points (the elements are affine) at the
// current time, and default-initialized gradients (signaling NaN with
// SPECTRE_NAN_INIT, compared bitwise; otherwise uninitialized and not read).
// Without, there are no external entries.
GhostDataMap check_lattice_ghost_data(const LatticeRuntimeSystem& runner,
                                      const ElementId<3>& id,
                                      const bool external_entries) {
  CAPTURE(id);
  CAPTURE(external_entries);
  const auto& element = get_tag<domain::Tags::Element<3>>(runner, id);
  const auto& ghost_data =
      get_tag<evolution::dg::subcell::Tags::GhostDataForReconstruction<3>>(
          runner, id);
  GhostDataMap neighbor_entries{};
  for (const auto& [direction, neighbors] : element.neighbors()) {
    for (const auto& neighbor_id : neighbors.ids()) {
      const DirectionalId<3> key{direction, neighbor_id};
      REQUIRE(ghost_data.contains(key));
      neighbor_entries.insert(std::pair{key, ghost_data.at(key)});
    }
  }
  CHECK(ghost_data.size() ==
        neighbor_entries.size() +
            (external_entries ? element.external_boundaries().size() : 0));
  const Mesh<3>& subcell_mesh =
      get_tag<evolution::dg::subcell::Tags::Mesh<3>>(runner, id);
  const double time = get_tag<::Tags::Time>(runner, id);
  const size_t ghost_zone_size =
      Ccz4::fd::UnlimitedDeg4Prim{}.ghost_zone_size();
  for (const auto& direction : element.external_boundaries()) {
    CAPTURE(direction);
    const DirectionalId<3> key{direction, ElementId<3>::external_boundary_id()};
    if (not external_entries) {
      CHECK(not ghost_data.contains(key));
      continue;
    }
    REQUIRE(ghost_data.contains(key));
    const DataVector& data =
        ghost_data.at(key).neighbor_ghost_data_for_reconstruction();
    const size_t number_of_points =
        ghost_zone_size *
        subcell_mesh.extents().slice_away(direction.dimension()).product();
    REQUIRE(data.size() ==
            Vars::number_of_independent_components * number_of_points);
    const auto logical_coords =
        ghost_logical_coordinates(subcell_mesh, ghost_zone_size, direction);
    tnsr::I<DataVector, 3> coords{number_of_points};
    for (size_t d = 0; d < 3; ++d) {
      const double lower_bound =
          gsl::at(lattice_lower_corner, d) +
          (d == 0 ? static_cast<double>(id.block_id()) * element_lengths[0]
                  : 0.0);
      coords.get(d) = lower_bound + 0.5 * (logical_coords.get(d) + 1.0) *
                                        gsl::at(element_lengths, d);
    }
    const auto expected =
        kerr_schild().variables(coords, time, physical_tags{});
    const Vars ghost_vars{
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        const_cast<double*>(data.data()), data.size()};
    tmpl::for_each<physical_tags>(
        [&ghost_vars, &expected]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          CAPTURE(db::tag_name<Tag>());
          CHECK_ITERABLE_APPROX(get<Tag>(ghost_vars), get<Tag>(expected));
        });
#ifdef SPECTRE_NAN_INIT
    const size_t physical_size =
        Variables<physical_tags>::number_of_independent_components *
        number_of_points;
    std::vector<std::uint64_t> gradient_bits(data.size() - physical_size);
    std::memcpy(gradient_bits.data(), data.data() + physical_size,
                gradient_bits.size() * sizeof(double));
    constexpr auto signaling_nan_bits = std::bit_cast<std::uint64_t>(
        std::numeric_limits<double>::signaling_NaN());
    CHECK(std::all_of(
        gradient_bits.begin(), gradient_bits.end(),
        [](const std::uint64_t bits) { return bits == signaling_nan_bits; }));
#endif  // SPECTRE_NAN_INIT
  }
  return neighbor_entries;
}

void check_same_entries(const GhostDataMap& expected,
                        const GhostDataMap& entries) {
  REQUIRE(entries.size() == expected.size());
  for (const auto& [key, entry] : expected) {
    CAPTURE(key);
    CHECK(entries.at(key) == entry);
  }
}

// The stored gradients of a finite-difference element are those of its
// physical fields and its current ghost data.
void check_finite_difference_gradients(const LatticeRuntimeSystem& runner,
                                       const ElementId<3>& id) {
  CAPTURE(id);
  const auto& vars = get_tag<variables_tag>(runner, id);
  const Mesh<3>& mesh =
      get_tag<evolution::dg::subcell::Tags::Mesh<3>>(runner, id);
  using deriv_tags =
      db::wrap_tags_in<::Tags::deriv, Ccz4::fd::System::gradients_tags,
                       tmpl::size_t<3>, Frame::Inertial>;
  Variables<deriv_tags> derivatives{mesh.number_of_grid_points()};
  Ccz4::fd::spacetime_derivatives(
      make_not_null(&derivatives), vars,
      get_tag<evolution::dg::subcell::Tags::GhostDataForReconstruction<3>>(
          runner, id),
      4, mesh,
      get_tag<evolution::dg::subcell::fd::Tags::
                  InverseJacobianLogicalToInertial<3>>(runner, id));
  gp::Tags::PotentialGradients::type expected{mesh.number_of_grid_points()};
  gp::finite_difference_potential_gradients(
      make_not_null(&expected),
      get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(vars),
      get<::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector, 3>,
                        tmpl::size_t<3>, Frame::Inertial>>(derivatives),
      get<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                        tmpl::size_t<3>, Frame::Inertial>>(derivatives),
      get<::Tags::deriv<gr::Tags::Lapse<DataVector>, tmpl::size_t<3>,
                        Frame::Inertial>>(derivatives),
      get<::Tags::deriv<gr::Tags::Shift<DataVector, 3>, tmpl::size_t<3>,
                        Frame::Inertial>>(derivatives));
  CHECK(get<gp::Tags::PotentialGradients>(vars) == expected);
}

// On the lattice, through one step: the numerical methods selected at
// initialization, and the ghost data of the finite-difference elements at
// the external boundaries. Each exchange replaces all ghost data with the
// neighbors' entries; the external entries are then added from the boundary
// conditions, before the gradients for the DG neighbors are computed and
// before the finite-difference right-hand side and dissipation.
void test_external_boundaries() {
  using SetGhostData = Ccz4::fd::Actions::SetBoundaryConditionGhostData;
  constexpr size_t first_receive = index_of<
      evolution::dg::subcell::Actions::ReceiveDataForReconstruction<3, true>>;
  constexpr size_t second_receive = index_of<
      evolution::dg::subcell::Actions::ReceiveDataForReconstruction<3>>;
  CHECK(std::is_same_v<tmpl::at_c<evolve_actions, first_receive + 1>,
                       SetGhostData>);
  CHECK(std::is_same_v<tmpl::at_c<evolve_actions, first_receive + 2>,
                       gp::Actions::ComputeFiniteDifferenceGradients>);
  CHECK(std::is_same_v<tmpl::at_c<evolve_actions, second_receive + 1>,
                       SetGhostData>);
  constexpr size_t dg_boundary_corrections =
      index_of<evolution::dg::Actions::ApplyBoundaryCorrectionsToTimeDerivative<
          3, false>>;
  constexpr size_t dg_drain =
      index_of<evolution::dg::Actions::DrainAuxiliaryGhostData<3, false>>;
  constexpr size_t fd_dissipation =
      index_of<::Actions::MutateApply<Ccz4::fd::AddKreissOligerDissipation>>;

  LatticeRuntimeSystem runner{
      make_cache<LatticeMetavariables>(
          lattice(), std::make_unique<KerrSchild>(kerr_schild()),
          std::vector<std::string>{lattice().block_names()[3]}),
      tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>{}};
  initialize_elements(make_not_null(&runner), lattice(), uses_dg_in_lattice);
  std::vector<ElementId<3>> fd_ids{};
  for (const auto& id : lattice_ids()) {
    CHECK(get_tag<domain::Tags::Element<3>>(runner, id)
              .external_boundaries()
              .size() == (id.block_id() == 0 or id.block_id() == 3 ? 5 : 4));
    if (not uses_dg_in_lattice(id)) {
      fd_ids.push_back(id);
    }
  }
  self_start(make_not_null(&runner), 0);

  const auto stop_at = [&runner](const size_t fd_index, const size_t dg_index) {
    return [&runner, fd_index, dg_index](const ElementId<3>& id) {
      return next_action(runner, id) ==
             (uses_dg_in_lattice(id) ? dg_index : fd_index);
    };
  };
  // The first exchange, the external ghost data and the gradients for the DG
  // neighbors.
  run_until(make_not_null(&runner), 0,
            stop_at(first_receive + 1, dg_boundary_corrections));
  for (const auto& id : fd_ids) {
    const GhostDataMap received = check_lattice_ghost_data(runner, id, false);
    ActionTesting::next_action<lattice_component>(make_not_null(&runner), id);
    check_same_entries(received, check_lattice_ghost_data(runner, id, true));
    ActionTesting::next_action<lattice_component>(make_not_null(&runner), id);
    check_finite_difference_gradients(runner, id);
  }
  // The second exchange and the external ghost data.
  run_until(make_not_null(&runner), 1, stop_at(second_receive + 1, dg_drain));
  for (const auto& id : fd_ids) {
    const GhostDataMap received = check_lattice_ghost_data(runner, id, false);
    ActionTesting::next_action<lattice_component>(make_not_null(&runner), id);
    check_same_entries(received, check_lattice_ghost_data(runner, id, true));
  }
  // The right-hand side leaves the ghost data for the dissipation.
  run_until(make_not_null(&runner), 2, stop_at(fd_dissipation, dg_drain));
  for (const auto& id : fd_ids) {
    check_lattice_ghost_data(runner, id, true);
  }
  run_until(make_not_null(&runner), 0, completed(runner, 1));
  check_inboxes_empty(runner);
  for (const auto& id : lattice_ids()) {
    CHECK(get_tag<::Tags::Time>(runner, id) == approx(slab.duration().value()));
  }
}

template <typename T>
bool bitwise_equal(const T& lhs, const T& rhs) {
  for (size_t i = 0; i < lhs.size(); ++i) {
    REQUIRE(std::isfinite(lhs.data()[i]));
  }
  return lhs.size() == rhs.size() and
         (lhs.size() == 0 or std::memcmp(lhs.data(), rhs.data(),
                                         lhs.size() * sizeof(double)) == 0);
}

// Through the self-start and two steps, the evolution with the active grids
// fixed at initialization (`Metavars`) has bitwise identical physical fields
// and time derivatives to that with `DefaultMetavars`
// (the default sends of all ghost data or, to test reused auxiliary ghost
// data, the active grids fixed without them). Unused scratch gradients remain
// unchanged on FD elements with no DG neighbors; all other stored fields are
// bitwise identical. Every exchange is consumed:
// - the neighbor active grids of every element hold the active grids that
//   SetSubcellGrid selected for its neighbors;
// - the elements using DG store the ghost data of their finite-difference
//   neighbors only;
// - the finite-difference elements store the same ghost data (and physical
//   fields of the external boundaries), neighbor meshes, ghost-data meshes,
//   mortar time step ids, neighbor TCI decisions and mortar data, except that
//   with reused auxiliary ghost data the gradients of their finite-difference
//   neighbors are zero, as in the first exchange;
// - the finite-difference elements use the ghost data that their DG neighbors
//   send in the second exchange, after filtering, which differ from those of
//   the first exchange;
// - the ghost data of the finite-difference elements after the first exchange
//   are the same (so with reused auxiliary ghost data, the physical fields of
//   the finite-difference neighbors on all ghost points and zero gradients).
template <typename DefaultMetavars, typename Metavars>
void test_against_default(
    const DomainCreator<3>& creator,
    const evolution::initial_data::InitialData& initial_data,
    const std::optional<std::vector<std::string>>& only_dg_block_names,
    const std::function<bool(const ElementId<3>&)>& expect_dg,
    const bool smooth) {
  constexpr bool reuses_auxiliary_ghost_data =
      Metavars::SubcellOptions::reuse_auxiliary_finite_difference_ghost_data;
  ActionTesting::MockRuntimeSystem<DefaultMetavars> default_runner{
      make_cache<DefaultMetavars>(creator, initial_data.get_clone(),
                                  only_dg_block_names),
      tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>{}};
  ActionTesting::MockRuntimeSystem<Metavars> runner{
      make_cache<Metavars>(creator, initial_data.get_clone(),
                           only_dg_block_names),
      tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>{}};
  initialize_elements(make_not_null(&default_runner), creator, expect_dg);
  initialize_elements(make_not_null(&runner), creator, expect_dg);
  if (smooth) {
    set_smooth_state(make_not_null(&default_runner));
    set_smooth_state(make_not_null(&runner));
  }

  const auto ids = Metavars::element_ids();
  using GradientVars = Variables<tmpl::list<gp::Tags::PotentialGradients>>;
  std::unordered_map<ElementId<3>, GradientVars> initial_unused_gradients{};
  for (const auto& id : ids) {
    CAPTURE(id);
    const auto& element = get_tag<domain::Tags::Element<3>>(runner, id);
    const auto& neighbor_active_grids =
        get_tag<evolution::dg::subcell::Tags::NeighborActiveGrids<3>>(runner,
                                                                      id);
    CHECK(neighbor_active_grids.size() == element.number_of_neighbors());
    bool has_dg_neighbor = false;
    for (const auto& [direction, neighbors] : element.neighbors()) {
      for (const auto& neighbor : neighbors) {
        has_dg_neighbor = has_dg_neighbor or expect_dg(neighbor);
        CHECK(neighbor_active_grids.at(DirectionalId<3>{direction, neighbor}) ==
              get_tag<evolution::dg::subcell::Tags::ActiveGrid>(runner,
                                                                neighbor));
      }
    }
    if (reuses_auxiliary_ghost_data and not expect_dg(id) and
        not has_dg_neighbor) {
      GradientVars gradients{
          get_tag<variables_tag>(runner, id).number_of_grid_points()};
      get<gp::Tags::PotentialGradients>(gradients) =
          get<gp::Tags::PotentialGradients>(get_tag<variables_tag>(runner, id));
      initial_unused_gradients.emplace(id, std::move(gradients));
    }
  }

  constexpr size_t schedule = 2;
  // Runs the step until the finite-difference elements have received the
  // first exchange, and returns their ghost data.
  const auto run_first_exchange = [&ids, &expect_dg]<typename M>(
                                      const gsl::not_null<
                                          ActionTesting::MockRuntimeSystem<M>*>
                                          step_runner) {
    run_until(
        step_runner, schedule,
        [&step_runner, &expect_dg](const ElementId<3>& id) {
          return next_action(*step_runner, id) ==
                 (expect_dg(id)
                      ? index_of<evolution::dg::Actions::
                                     ApplyBoundaryCorrectionsToTimeDerivative<
                                         3, false>>
                      : index_of<evolution::dg::subcell::Actions::
                                     ReceiveDataForReconstruction<3, true>> +
                            1);
        });
    std::unordered_map<ElementId<3>, GhostDataMap> result{};
    for (const auto& id : ids) {
      if (not expect_dg(id)) {
        result[id] = get_tag<
            evolution::dg::subcell::Tags::GhostDataForReconstruction<3>>(
            *step_runner, id);
      }
    }
    return result;
  };
  self_start(make_not_null(&default_runner), schedule);
  self_start(make_not_null(&runner), schedule);
  for (size_t steps = 1; steps <= 2; ++steps) {
    CAPTURE(steps);
    const auto default_first_ghost_data =
        run_first_exchange(make_not_null(&default_runner));
    run_until(make_not_null(&default_runner), schedule,
              completed(default_runner, steps));
    // The first exchange is unchanged.
    const auto first_ghost_data = run_first_exchange(make_not_null(&runner));
    for (const auto& [id, ghost_data] : first_ghost_data) {
      CAPTURE(id);
      REQUIRE(ghost_data.size() == default_first_ghost_data.at(id).size());
      for (const auto& [key, entry] : ghost_data) {
        CAPTURE(key);
        REQUIRE(default_first_ghost_data.at(id).contains(key));
        CHECK(bitwise_equal(entry.neighbor_ghost_data_for_reconstruction(),
                            default_first_ghost_data.at(id)
                                .at(key)
                                .neighbor_ghost_data_for_reconstruction()));
      }
    }
    run_until(make_not_null(&runner), schedule, completed(runner, steps));
    check_inboxes_empty(runner);
    for (const auto& id : ids) {
      CAPTURE(id);
      const auto& vars = get_tag<variables_tag>(runner, id);
      const auto& default_vars = get_tag<variables_tag>(default_runner, id);
      if (initial_unused_gradients.contains(id)) {
        CHECK(bitwise_equal(
            vars.template reference_subset<physical_tags>(),
            default_vars.template reference_subset<physical_tags>()));
        CHECK(bitwise_equal(vars.template reference_subset<
                                tmpl::list<gp::Tags::PotentialGradients>>(),
                            initial_unused_gradients.at(id)));
      } else {
        CHECK(bitwise_equal(vars, default_vars));
      }
      CHECK(bitwise_equal(get_tag<dt_variables_tag>(runner, id),
                          get_tag<dt_variables_tag>(default_runner, id)));
      const auto& ghost_data =
          get_tag<evolution::dg::subcell::Tags::GhostDataForReconstruction<3>>(
              runner, id);
      const auto& default_ghost_data =
          get_tag<evolution::dg::subcell::Tags::GhostDataForReconstruction<3>>(
              default_runner, id);
      const auto& element = get_tag<domain::Tags::Element<3>>(runner, id);
      size_t number_of_entries =
          expect_dg(id) ? 0 : element.external_boundaries().size();
      for (const auto& [direction, neighbors] : element.neighbors()) {
        for (const auto& neighbor : neighbors) {
          CAPTURE(neighbor);
          const DirectionalId<3> key{direction, neighbor};
          REQUIRE(default_ghost_data.contains(key));
          if (expect_dg(id) and expect_dg(neighbor)) {
            CHECK_FALSE(ghost_data.contains(key));
            continue;
          }
          ++number_of_entries;
          REQUIRE(ghost_data.contains(key));
          const DataVector& data =
              ghost_data.at(key).neighbor_ghost_data_for_reconstruction();
          const DataVector& default_data =
              default_ghost_data.at(key)
                  .neighbor_ghost_data_for_reconstruction();
          if (expect_dg(id) or expect_dg(neighbor) or
              not reuses_auxiliary_ghost_data) {
            CHECK(bitwise_equal(data, default_data));
            if (not expect_dg(id) and expect_dg(neighbor)) {
              CHECK_FALSE(bitwise_equal(
                  data, first_ghost_data.at(id)
                            .at(key)
                            .neighbor_ghost_data_for_reconstruction()));
            }
            continue;
          }
          // The physical fields (of the first exchange, the same as those of
          // the second) and zero gradients
          REQUIRE(data.size() == default_data.size());
          const size_t physical_size =
              data.size() / Vars::number_of_independent_components *
              Variables<physical_tags>::number_of_independent_components;
          CHECK(std::memcmp(data.data(), default_data.data(),
                            physical_size * sizeof(double)) == 0);
          bool gradients_differ = false;
          for (size_t i = physical_size; i < data.size(); ++i) {
            CHECK((data[i] == 0.0 and not std::signbit(data[i])));
            gradients_differ = gradients_differ or default_data[i] != 0.0;
          }
          CHECK(gradients_differ);
        }
      }
      CHECK(ghost_data.size() == number_of_entries);
      if (expect_dg(id)) {
        continue;
      }
      // The external entries hold uninitialized gradients.
      for (const auto& direction : element.external_boundaries()) {
        CAPTURE(direction);
        const DirectionalId<3> key{direction,
                                   ElementId<3>::external_boundary_id()};
        REQUIRE(ghost_data.contains(key));
        REQUIRE(default_ghost_data.contains(key));
        const DataVector& data =
            ghost_data.at(key).neighbor_ghost_data_for_reconstruction();
        const DataVector& default_data =
            default_ghost_data.at(key).neighbor_ghost_data_for_reconstruction();
        REQUIRE(data.size() == default_data.size());
        CHECK(
            std::memcmp(
                data.data(), default_data.data(),
                data.size() / Vars::number_of_independent_components *
                    Variables<physical_tags>::number_of_independent_components *
                    sizeof(double)) == 0);
      }
      CHECK(get_tag<domain::Tags::NeighborMesh<3>>(runner, id) ==
            get_tag<domain::Tags::NeighborMesh<3>>(default_runner, id));
      CHECK(get_tag<evolution::dg::subcell::Tags::MeshForGhostData<3>>(runner,
                                                                       id) ==
            get_tag<evolution::dg::subcell::Tags::MeshForGhostData<3>>(
                default_runner, id));
      CHECK(get_tag<evolution::dg::Tags::MortarNextTemporalId<3>>(runner, id) ==
            get_tag<evolution::dg::Tags::MortarNextTemporalId<3>>(
                default_runner, id));
      CHECK(get_tag<evolution::dg::subcell::Tags::NeighborTciDecisions<3>>(
                runner, id) ==
            get_tag<evolution::dg::subcell::Tags::NeighborTciDecisions<3>>(
                default_runner, id));
      CHECK(get_tag<evolution::dg::Tags::MortarData<3>>(runner, id) ==
            get_tag<evolution::dg::Tags::MortarData<3>>(default_runner, id));
    }
  }
}

// The lattice has FD-FD (across blocks, with interpolated ghost data), FD-DG
// and DG-DG interfaces, and the elements next to the DG-only block use DG.
void test_fixed_active_grids() {
  test_against_default<LatticeMetavariables, FixedLatticeMetavariables>(
      lattice(), kerr_schild(),
      std::vector<std::string>{lattice().block_names()[3]}, uses_dg_in_lattice,
      false);
}

// On the lattice, and on the brick with finite differences everywhere (FD-FD
// interfaces in the block, with sliced ghost data, and periodic elements that
// are their own neighbors) with the smooth state.
void test_reuse_auxiliary_ghost_data() {
  test_against_default<LatticeMetavariables, ReusedLatticeMetavariables>(
      lattice(), kerr_schild(),
      std::vector<std::string>{lattice().block_names()[3]}, uses_dg_in_lattice,
      false);
  test_against_default<FdBrickMetavariables, ReusedFdBrickMetavariables>(
      brick(), Minkowski{}, std::nullopt,
      [](const ElementId<3>& /*id*/) { return false; }, true);
}

// The rigid motion x = Q(t) X + T(t) of the whole periodic brick: a rotation
// with angular acceleration and an accelerating translation, both started at
// t = -1 so that the frame is already rotated and translated at the step.
std::unordered_map<std::string,
                   std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
moving_functions_of_time() {
  std::unordered_map<std::string,
                     std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>
      result{};
  result["Rotation"] =
      std::make_unique<domain::FunctionsOfTime::QuaternionFunctionOfTime<2>>(
          -1.0, std::array<DataVector, 1>{DataVector{{1.0, 0.0, 0.0, 0.0}}},
          std::array<DataVector, 3>{
              {{0.0, 0.0, 0.0}, {0.5, -0.4, 0.9}, {0.1, 0.2, -0.1}}},
          10.0);
  result["Translation"] =
      std::make_unique<domain::FunctionsOfTime::PiecewisePolynomial<2>>(
          -1.0,
          std::array<DataVector, 3>{
              {{0.1, -0.2, 0.05}, {0.3, -0.2, 0.1}, {0.1, 0.05, -0.2}}},
          10.0);
  return result;
}

std::unique_ptr<domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>>
rigid_motion_map() {
  using RotScaleTrans = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
  return domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
      RotScaleTrans{std::nullopt, "Rotation", "Translation", 100.0, 200.0,
                    RotScaleTrans::BlockRegion::Inner});
}

const tnsr::I<DataVector, 3, Frame::Grid>& active_grid_coordinates(
    const MockRuntimeSystem& runner, const ElementId<3>& id) {
  return get_tag<evolution::dg::subcell::Tags::ActiveGrid>(runner, id) ==
                 ActiveGrid::Dg
             ? get_tag<domain::Tags::Coordinates<3, Frame::Grid>>(runner, id)
             : get_tag<
                   evolution::dg::subcell::Tags::Coordinates<3, Frame::Grid>>(
                   runner, id);
}

// The mesh velocity Qdot X + Tdot of the rigid motion at grid points,
// from the functions of time.
tnsr::I<DataVector, 3> rigid_motion_velocity(
    const tnsr::I<DataVector, 3, Frame::Grid>& grid_coordinates,
    const double time,
    const std::unordered_map<
        std::string, std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>&
        functions_of_time) {
  const Matrix rotation_rate =
      rotation_matrix_deriv<3>(time, *functions_of_time.at("Rotation"));
  const DataVector translation_rate =
      functions_of_time.at("Translation")->func_and_deriv(time)[1];
  tnsr::I<DataVector, 3> result{get<0>(grid_coordinates).size()};
  for (size_t i = 0; i < 3; ++i) {
    result.get(i) = translation_rate[i];
    for (size_t a = 0; a < 3; ++a) {
      result.get(i) += rotation_rate(i, a) * grid_coordinates.get(a);
    }
  }
  return result;
}

DataVector packaged_normal_dot_mesh_velocity(const DataVector& mortar_data,
                                             const size_t face_points) {
  gp::PackagedFaceData packaged{face_points};
  REQUIRE(mortar_data.size() == packaged.size());
  std::copy(mortar_data.begin(), mortar_data.end(), packaged.data());
  return get(get<gp::Tags::PackagedNormalDotMeshVelocity>(packaged));
}

// On a moving DG element stopped after its boundary corrections whose
// neighbor in `direction` uses finite differences (as in check_dg_element):
// - the mesh velocity of the DG element is the velocity of the rigid motion
//   from the functions of time;
// - the signed normal mesh velocity of the DG element's own package is
//   v . n with its outward unit normal n = sign Q e_dim (from the rotation
//   matrix of the functions of time), and that of the finite-difference
//   neighbor's package reconstructed on the DG face is -v . n (the reversed
//   normal), nonzero;
// - the whole neighbor package is the package of the face values predicted
//   with independent Lagrange weights from the DG projection and the
//   neighbor's cells, with the reversed rotated normal and the velocity of
//   the rigid motion at the subcell face points, reconstructed onto the DG
//   face.
void check_moving_dg_element(
    const MockRuntimeSystem& runner, const ElementId<3>& id,
    const Direction<3>& direction, const ElementId<3>& neighbor_id,
    const std::unordered_map<
        std::string, std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>&
        functions_of_time) {
  CAPTURE(id);
  CAPTURE(direction);
  REQUIRE(next_action(runner, id) ==
          index_of<evolution::dg::Actions::DrainAuxiliaryGhostData<3, false>>);
  REQUIRE(next_action(runner, neighbor_id) ==
          index_of<evolution::dg::subcell::fd::Actions::TakeTimeStep<
              Ccz4::fd::SoTimeDerivative>>);
  const double time = get_tag<::Tags::Time>(runner, id);
  const Mesh<3>& dg_mesh = get_tag<domain::Tags::Mesh<3>>(runner, id);
  const auto& grid_coordinates =
      get_tag<domain::Tags::Coordinates<3, Frame::Grid>>(runner, id);
  const auto& mesh_velocity =
      get_tag<domain::Tags::MeshVelocity<3>>(runner, id);
  REQUIRE(mesh_velocity.has_value());
  const auto velocity =
      rigid_motion_velocity(grid_coordinates, time, functions_of_time);
  for (size_t i = 0; i < 3; ++i) {
    CHECK_ITERABLE_APPROX(mesh_velocity->get(i), velocity.get(i));
  }

  const size_t dim = direction.dimension();
  const Matrix rotation =
      rotation_matrix<3>(time, *functions_of_time.at("Rotation"));
  CHECK(std::abs(rotation(0, 0) + rotation(1, 1) + rotation(2, 2) - 3.0) >
        1.0e-2);
  const size_t face_index =
      direction.side() == Side::Upper ? dg_mesh.extents(dim) - 1 : 0;
  const auto face_velocity =
      data_on_slice(velocity, dg_mesh.extents(), dim, face_index);
  const size_t face_points = dg_mesh.slice_away(dim).number_of_grid_points();
  DataVector expected_normal_velocity{face_points, 0.0};
  for (size_t i = 0; i < 3; ++i) {
    expected_normal_velocity +=
        direction.sign() * rotation(i, dim) * face_velocity.get(i);
  }
  CHECK(max(abs(expected_normal_velocity)) > 0.05);
  const auto& mortar = get_tag<evolution::dg::Tags::MortarData<3>>(runner, id)
                           .at(DirectionalId<3>{direction, neighbor_id});
  const auto custom = Approx::custom().epsilon(1.0e-11).scale(1.0);
  CHECK_ITERABLE_CUSTOM_APPROX(
      packaged_normal_dot_mesh_velocity(mortar.local().mortar_data.value(),
                                        face_points),
      expected_normal_velocity, custom);
  CHECK_ITERABLE_CUSTOM_APPROX(
      packaged_normal_dot_mesh_velocity(mortar.neighbor().mortar_data.value(),
                                        face_points),
      DataVector{-expected_normal_velocity}, custom);

  // The whole neighbor package.
  const Mesh<3> subcell_mesh = evolution::dg::subcell::fd::mesh(dg_mesh);
  const Vars& vars = get_tag<variables_tag>(runner, id);
  const Vars& neighbor_vars = get_tag<variables_tag>(runner, neighbor_id);
  const size_t n = subcell_mesh.extents(dim);
  const double delta = 2.0 / static_cast<double>(n);
  const Vars projected = evolution::dg::subcell::fd::project(
      vars, dg_mesh, subcell_mesh.extents());
  const auto layer = [&](const int k) {
    if (k >= 0) {
      const size_t index = direction.side() == Side::Upper
                               ? n - 1 - static_cast<size_t>(k)
                               : static_cast<size_t>(k);
      return data_on_slice(projected, subcell_mesh.extents(), dim, index);
    }
    const auto j = static_cast<size_t>(-k - 1);
    const size_t index = direction.side() == Side::Upper ? j : n - 1 - j;
    return data_on_slice(neighbor_vars, subcell_mesh.extents(), dim, index);
  };
  const std::array<int, 5> cells{{1, 0, -1, -2, -3}};
  std::array<double, 5> nodes{};
  for (size_t m = 0; m < 5; ++m) {
    gsl::at(nodes, m) =
        1.0 - (static_cast<double>(gsl::at(cells, m)) + 0.5) * delta;
  }
  const auto weights = helpers::lagrange_weights(nodes, 1.0);
  const size_t subcell_face_points =
      subcell_mesh.extents().slice_away(dim).product();
  Vars face_values{subcell_face_points, 0.0};
  for (size_t m = 0; m < 5; ++m) {
    face_values += gsl::at(weights, m) * layer(gsl::at(cells, m));
  }
  // The subcell face points: the tangential cell centers on the face of the
  // affine element.
  std::array<double, 3> lower{};
  std::array<double, 3> upper{};
  for (size_t d = 0; d < 3; ++d) {
    gsl::at(lower, d) = min(grid_coordinates.get(d));
    gsl::at(upper, d) = max(grid_coordinates.get(d));
  }
  tnsr::I<DataVector, 3, Frame::Grid> subcell_face_coordinates{
      subcell_face_points};
  {
    const Index<2> face_extents = subcell_mesh.extents().slice_away(dim);
    for (IndexIterator<2> index(face_extents); index; ++index) {
      size_t tangential = 0;
      for (size_t d = 0; d < 3; ++d) {
        double logical = static_cast<double>(direction.sign());
        if (d != dim) {
          logical = -1.0 + (static_cast<double>(index()[tangential]) + 0.5) *
                               2.0 /
                               static_cast<double>(face_extents[tangential]);
          ++tangential;
        }
        subcell_face_coordinates.get(d)[index.collapsed_index()] =
            gsl::at(lower, d) +
            0.5 * (logical + 1.0) * (gsl::at(upper, d) - gsl::at(lower, d));
      }
    }
  }
  tnsr::i<DataVector, 3> reversed_normal{subcell_face_points};
  for (size_t i = 0; i < 3; ++i) {
    reversed_normal.get(i) = -direction.sign() * rotation(i, dim);
  }
  const auto fd_package = gp::package_finite_difference_face(
      std::move(face_values), reversed_normal,
      gp::BoundaryCorrections::UpwindGradientProjection{
          gp::BoundaryCorrections::ExternalCorrection::Upwind, 1.0, 1.0, 1.0},
      direction,
      rigid_motion_velocity(subcell_face_coordinates, time, functions_of_time));
  const auto expected = evolution::dg::subcell::fd::reconstruct(
      fd_package, dg_mesh.slice_away(dim),
      subcell_mesh.extents().slice_away(dim),
      evolution::dg::subcell::fd::ReconstructionMethod::DimByDim);
  const DataVector& stored = mortar.neighbor().mortar_data.value();
  REQUIRE(stored.size() == expected.size());
  double largest_difference = 0.0;
  for (size_t i = 0; i < stored.size(); ++i) {
    largest_difference =
        std::max(largest_difference, std::abs(stored[i] - expected.data()[i]));
  }
  CAPTURE(largest_difference);
  CHECK(largest_difference < 1.0e-11);
}

// After the production subcell RHS action and before KO dissipation, the
// non-shifting driver's beta rate is f b + (Q^T v)^A d_A beta. Evaluate the
// fourth-order stencil directly in the grid axes at the interior cells.
void check_moving_fd_shift(
    const MockRuntimeSystem& runner, const ElementId<3>& id,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  static_assert(not Ccz4::fd::System::shifting_shift);
  const auto& state = get_tag<variables_tag>(runner, id);
  const auto& shift = get<gr::Tags::Shift<DataVector, 3>>(state);
  const auto& b = get<Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(state);
  const auto& dt_shift = get<::Tags::dt<gr::Tags::Shift<DataVector, 3>>>(
      get_tag<dt_variables_tag>(runner, id));
  const auto& mesh = get_tag<evolution::dg::subcell::Tags::Mesh<3>>(runner, id);
  const double time = get_tag<::Tags::Time>(runner, id);
  const Matrix rotation =
      rotation_matrix<3>(time, *functions_of_time.at("Rotation"));
  const auto velocity = rigid_motion_velocity(
      active_grid_coordinates(runner, id), time, functions_of_time);
  const std::array<size_t, 3> strides{
      {1, mesh.extents(0), mesh.extents(0) * mesh.extents(1)}};
  double largest_transport = 0.0;
  for (IndexIterator<3> index(mesh.extents()); index; ++index) {
    if (index()[0] < 2 or index()[0] + 2 >= mesh.extents(0) or index()[1] < 2 or
        index()[1] + 2 >= mesh.extents(1) or index()[2] < 2 or
        index()[2] + 2 >= mesh.extents(2)) {
      continue;
    }
    const size_t p = index.collapsed_index();
    for (size_t i = 0; i < 3; ++i) {
      double transport = 0.0;
      for (size_t a = 0; a < 3; ++a) {
        const size_t h = gsl::at(strides, a);
        const auto& beta = shift.get(i);
        const double dx =
            gsl::at(element_lengths, a) / static_cast<double>(mesh.extents(a));
        const double gradient = (8.0 * (beta[p + h] - beta[p - h]) -
                                 (beta[p + 2 * h] - beta[p - 2 * h])) /
                                (12.0 * dx);
        for (size_t j = 0; j < 3; ++j) {
          transport += rotation(j, a) * velocity.get(j)[p] * gradient;
        }
      }
      largest_transport = std::max(largest_transport, std::abs(transport));
      CHECK(dt_shift.get(i)[p] ==
            approx(Ccz4::fd::System::f * b.get(i)[p] + transport)
                .scale(1.0)
                .epsilon(1e-11));
    }
  }
  CHECK(largest_transport > 1e-4);
}

// The DG-FD scheme on the rigidly moving periodic brick (rotation and
// translation of the whole block): the smooth state (sampled at the grid
// coordinates, so that it is periodic) through the self-start and two steps
// of the real hybrid actions. At each step the two DG elements next to the
// finite-difference elements are checked between their boundary corrections
// and their finalization (check_moving_dg_element), every exchange is
// consumed and the time advances.
void test_moving_exchange() {
  auto cache = make_cache<Metavariables>(brick(), std::make_unique<Minkowski>(),
                                         std::nullopt);
  Domain<3> domain = brick().create_domain();
  domain.inject_time_dependent_map_for_block(0, rigid_motion_map());
  get<domain::Tags::Domain<3>>(cache) = std::move(domain);
  MockRuntimeSystem runner{
      std::move(cache),
      tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>{
          moving_functions_of_time()}};
  const auto functions_of_time = moving_functions_of_time();
  initialize_elements(make_not_null(&runner), brick(), uses_dg);
  for (const auto& id : all_ids()) {
    const auto& grid_coordinates = active_grid_coordinates(runner, id);
    tnsr::I<DataVector, 3> coordinates{get<0>(grid_coordinates).size()};
    for (size_t i = 0; i < 3; ++i) {
      coordinates.get(i) = grid_coordinates.get(i);
    }
    const Vars state = smooth_state(coordinates);
    db::mutate<variables_tag>(
        [&state](const auto vars) { *vars = state; },
        make_not_null(&ActionTesting::get_databox<component>(
            make_not_null(&runner), id)));
  }
  self_start(make_not_null(&runner), 2);
  const auto& ids = all_ids();
  const auto stop_for_check = [&runner](const ElementId<3>& id) {
    return next_action(runner, id) ==
           (uses_dg(id)
                ? index_of<
                      evolution::dg::Actions::DrainAuxiliaryGhostData<3, false>>
                : index_of<evolution::dg::subcell::fd::Actions::TakeTimeStep<
                      Ccz4::fd::SoTimeDerivative>>);
  };
  for (size_t steps = 1; steps <= 2; ++steps) {
    CAPTURE(steps);
    run_until(make_not_null(&runner), steps == 1 ? 0 : 2, stop_for_check);
    for (const auto& id : ids) {
      CHECK(get_tag<evolution::dg::subcell::Tags::ActiveGrid>(runner, id) ==
            (uses_dg(id) ? ActiveGrid::Dg : ActiveGrid::Subcell));
    }
    check_moving_dg_element(runner, ids[1], Direction<3>::upper_xi(), ids[2],
                            functions_of_time);
    check_moving_dg_element(runner, ids[0], Direction<3>::lower_xi(), ids[3],
                            functions_of_time);
    for (const auto& id : ids) {
      if (not uses_dg(id)) {
        REQUIRE(ActionTesting::next_action_if_ready<component>(
            make_not_null(&runner), id));
        check_moving_fd_shift(runner, id, functions_of_time);
      }
    }
    run_until(make_not_null(&runner), steps == 1 ? 1 : 0,
              completed(runner, steps));
    check_inboxes_empty(runner);
  }
}

void register_classes() {
  domain::creators::register_derived_with_charm();
  register_factory_classes_with_charm<Metavariables>();
  register_classes_with_charm<TimeSteppers::AdamsBashforth>();
  register_classes_with_charm<Filters::runtime::None<3, variables_tags>>();
  Ccz4::fd::register_derived_with_charm();
  ConstraintDamping::register_derived_with_charm();
  domain::FunctionsOfTime::register_derived_with_charm();
}

// [[TimeOut, 10]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.HybridStepActions",
    "[Unit][Evolution]") {
  register_classes();
  test_minkowski(1);
  test_smooth_state();
  test_external_boundaries();
}

// [[TimeOut, 20]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.HybridStepActions."
    "MovingExchange",
    "[Unit][Evolution]") {
  register_classes();
  test_moving_exchange();
}

// [[TimeOut, 10]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.HybridStepActions."
    "FixedActiveGrids",
    "[Unit][Evolution]") {
  register_classes();
  test_fixed_active_grids();
}

// [[TimeOut, 10]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.HybridStepActions."
    "ReuseAuxiliaryGhostData",
    "[Unit][Evolution]") {
  register_classes();
  test_reuse_auxiliary_ghost_data();
}
}  // namespace
