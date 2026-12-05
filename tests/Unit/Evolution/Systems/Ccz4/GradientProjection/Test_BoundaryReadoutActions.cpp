// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/SliceVariables.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/BoundaryConditions/Periodic.hpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/RegisterDerivedWithCharm.hpp"
#include "Domain/Creators/SphericalShells.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Creators/Tags/ExternalBoundaryConditions.hpp"
#include "Domain/Creators/Tags/FunctionsOfTime.hpp"
#include "Domain/Creators/Tags/InitialExtents.hpp"
#include "Domain/Creators/Tags/InitialRefinementLevels.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Actions/RunEventsAndDenseTriggers.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/BoundaryCorrectionTags.hpp"
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/ActiveGrid.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/ApplyBoundaryCorrections.hpp"
#include "Evolution/DiscontinuousGalerkin/Actions/ComputeTimeDerivative.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/Mortars.hpp"
#include "Evolution/DiscontinuousGalerkin/Initialization/QuadratureTag.hpp"
#include "Evolution/Initialization/DgDomain.hpp"
#include "Evolution/Systems/Ccz4/BoundaryConditions/BoundaryCondition.hpp"
#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadouts.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/ConstraintRadiationPreserving.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/DirichletAnalytic.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryCorrections/UpwindGradientProjection.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryReadoutActions.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Initialize.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/StepActions.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "Framework/ActionTesting.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Tags/Formulation.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/None.hpp"
#include "NumericalAlgorithms/LinearOperators/Filters/Tag.hpp"
#include "NumericalAlgorithms/LinearOperators/PartialDerivatives.tpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Parallel/Phase.hpp"
#include "Parallel/PhaseDependentActionList.hpp"
#include "ParallelAlgorithms/Actions/InitializeItems.hpp"
#include "ParallelAlgorithms/Actions/MutateApply.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/DenseTriggers/Times.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/EventsAndDenseTriggers.hpp"
#include "ParallelAlgorithms/EventsAndDenseTriggers/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/EventsAndTriggers.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/LogicalTriggers.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Trigger.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/WhenToCheck.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Minkowski.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/TrumpetSchwarzschild.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Time/Actions/SelfStartActions.hpp"
#include "Time/AdvanceTime.hpp"
#include "Time/ChangeSlabSize/Event.hpp"
#include "Time/History.hpp"
#include "Time/Slab.hpp"
#include "Time/StepChoosers/ErrorControl.hpp"
#include "Time/StepChoosers/StepChooser.hpp"
#include "Time/Tags/AdaptiveSteppingDiagnostics.hpp"
#include "Time/Tags/HistoryEvolvedVariables.hpp"
#include "Time/Tags/StepNumberWithinSlab.hpp"
#include "Time/Tags/StepperErrors.hpp"
#include "Time/Tags/Time.hpp"
#include "Time/Tags/TimeStep.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/Tags/TimeStepper.hpp"
#include "Time/Time.hpp"
#include "Time/TimeSequence.hpp"
#include "Time/TimeStepId.hpp"
#include "Time/TimeSteppers/AdamsBashforth.hpp"
#include "Time/TimeSteppers/DormandPrince5.hpp"
#include "Time/TimeSteppers/TimeStepper.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeVector.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"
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
using readouts_tag = gp::Tags::BoundaryReadouts;
using dt_readouts_tag = db::add_tag_prefix<::Tags::dt, readouts_tag>;
using readout_history_tag = ::Tags::HistoryEvolvedVariables<readouts_tag>;
using Vars = variables_tag::type;
using DtVars = dt_variables_tag::type;
using Readouts = gp::BoundaryReadoutValues;
using DtReadouts = gp::BoundaryReadoutTimeDerivatives;
using filter_tag = Filters::runtime::Tags::SpectralFilter<3, variables_tags>;
using Minkowski = Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::Minkowski<3>>;
using ErrorControl =
    StepChoosers::ErrorControl<StepChooserUse::Slab, variables_tag>;
using Condition = gp::BoundaryConditions::ConstraintRadiationPreserving;

// An event recording the volume variables and the boundary readouts.
struct RecordReadouts : public Event {
  RecordReadouts() = default;
  explicit RecordReadouts(CkMigrateMessage* const /*msg*/) {}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
  WRAPPED_PUPable_decl_template(RecordReadouts);  // NOLINT
#pragma GCC diagnostic pop

  struct Call {
    double time;
    Vars vars;
    Readouts readouts;
  };

  using compute_tags_for_observation_box = tmpl::list<>;
  using return_tags = tmpl::list<>;
  using argument_tags = tmpl::list<::Tags::Time, variables_tag, readouts_tag>;

  template <typename Metavariables, typename ArrayIndex, typename Component>
  void operator()(const double time, const Vars& vars, const Readouts& readouts,
                  Parallel::GlobalCache<Metavariables>& /*cache*/,
                  const ArrayIndex& /*array_index*/,
                  const Component* const /*meta*/,
                  const ObservationValue& /*observation_value*/) const {
    calls.push_back({time, vars, readouts});
  }

  using is_ready_argument_tags = tmpl::list<>;
  template <typename Metavariables, typename ArrayIndex, typename Component>
  bool is_ready(Parallel::GlobalCache<Metavariables>& /*cache*/,
                const ArrayIndex& /*array_index*/,
                const Component* const /*meta*/) const {
    return true;
  }

  bool needs_evolved_variables() const override { return true; }

  static std::vector<Call> calls;
};

std::vector<RecordReadouts::Call> RecordReadouts::calls{};
PUP::able::PUP_ID RecordReadouts::my_PUP_ID = 0;  // NOLINT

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
      Ccz4::Tags::Kappa1, Ccz4::Tags::Kappa2, Ccz4::Tags::Eta<DataVector>,
      Ccz4::Tags::K0<DataVector>, ::Tags::EventsAndDenseTriggers,
      ::Tags::PreviousTriggerTime>;
  using compute_tags = time_stepper_ref_tags<TimeStepper>;

  using initialization_actions = tmpl::list<
      ActionTesting::InitializeDataBox<simple_tags, compute_tags>,
      Initialization::Actions::InitializeItems<
          evolution::dg::Initialization::Domain<Metavariables>>,
      evolution::dg::Initialization::Mortars<3>,
      Initialization::Actions::InitializeItems<gp::InitializeLocalOperators>,
      gp::Actions::SetInitialData, gp::Actions::InitializeBoundaryReadouts>;
  using evolve_actions =
      tmpl::push_back<gp::step_actions, ::Actions::MutateApply<AdvanceTime<>>>;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Initialization,
                             initialization_actions>,
      Parallel::PhaseActions<
          Parallel::Phase::InitializeTimeStepperHistory,
          tmpl::push_front<
              SelfStart::self_start_procedure<gp::step_actions,
                                              gp::SystemWithBoundaryReadouts>,
              gp::Actions::SetInitialBoundaryReadouts>>,
      Parallel::PhaseActions<Parallel::Phase::Evolve, evolve_actions>>;
};

struct Metavariables {
  static constexpr size_t volume_dim = 3;
  static constexpr bool local_time_stepping = false;
  using system = gp::System;
  using component_list = tmpl::list<Component<Metavariables>>;
  using const_global_cache_tags =
      tmpl::list<::Tags::ConcreteTimeStepper<TimeStepper>, Ccz4::Tags::Kappa3,
                 evolution::initial_data::Tags::InitialData,
                 ::Tags::EventsAndTriggers<Triggers::WhenToCheck::AtSlabs>>;
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<
            evolution::BoundaryCorrection,
            tmpl::list<gp::BoundaryCorrections::UpwindGradientProjection>>,
        tmpl::pair<
            Ccz4::BoundaryConditions::BoundaryCondition,
            tmpl::list<Condition, gp::BoundaryConditions::DirichletAnalytic,
                       domain::BoundaryConditions::Periodic<
                           Ccz4::BoundaryConditions::BoundaryCondition>>>,
        tmpl::pair<evolution::initial_data::InitialData, tmpl::list<Minkowski>>,
        tmpl::pair<DenseTrigger, tmpl::list<DenseTriggers::Times>>,
        tmpl::pair<Event, tmpl::list<RecordReadouts>>,
        tmpl::pair<StepChooser<StepChooserUse::Slab>, tmpl::list<ErrorControl>>,
        tmpl::pair<Trigger, tmpl::list<Triggers::Always>>>;
  };
};

using component = Component<Metavariables>;
using MockRuntimeSystem = ActionTesting::MockRuntimeSystem<Metavariables>;

template <typename Tag>
const auto& get_tag(const MockRuntimeSystem& runner, const ElementId<3>& id) {
  return ActionTesting::get_databox_tag<component, Tag>(runner, id);
}

template <typename Action>
constexpr size_t evolve_index =
    tmpl::index_of<typename component::evolve_actions, Action>::value;

using CacheTuple = tuples::TaggedTuple<
    domain::Tags::Domain<3>, ::Tags::ConcreteTimeStepper<TimeStepper>,
    Ccz4::Tags::Kappa3,
    ::Tags::EventsAndTriggers<Triggers::WhenToCheck::AtSlabs>,
    evolution::Tags::BoundaryCorrection, ::dg::Tags::Formulation,
    domain::Tags::ExternalBoundaryConditions<3>,
    evolution::initial_data::Tags::InitialData, gp::Tags::TopShellFilterGain,
    gp::Tags::ShellAngularModesToKill>;
using MutableCacheTuple =
    tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>;

constexpr double kappa_3 = 0.5;
constexpr size_t angular_modes_to_kill = 4;
constexpr size_t radial_points = 3;
constexpr size_t l_max = 6;
constexpr size_t face_points = (l_max + 1) * (2 * l_max + 1);
constexpr size_t number_of_points = radial_points * face_points;

std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
analytic_minkowski() {
  return std::make_unique<gp::BoundaryConditions::DirichletAnalytic>(
      std::make_unique<Minkowski>());
}

std::unique_ptr<domain::BoundaryConditions::BoundaryCondition> readout_face() {
  return std::make_unique<Condition>();
}

// One shell, or two shells partitioned at 5, between radii 4 and 6.
domain::creators::SphericalShells shells(
    const bool partitioned,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition> inner,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition> outer) {
  return {4.0,
          6.0,
          size_t{0},
          radial_points,
          l_max,
          partitioned ? std::vector<double>{5.0} : std::vector<double>{},
          domain::CoordinateMaps::Distribution::Linear,
          std::nullopt,
          std::move(inner),
          std::move(outer)};
}

EventsAndTriggers error_control_events() {
  EventsAndTriggers::Storage events{};
  auto choosers =
      make_vector<std::unique_ptr<StepChooser<StepChooserUse::Slab>>>(
          std::make_unique<ErrorControl>(1.e-6, 1.e-6, 10., .01, .9));
  events.emplace_back(std::make_unique<Triggers::Always>(),
                      make_vector<std::unique_ptr<Event>>(
                          std::make_unique<Events::ChangeSlabSize>(
                              std::move(choosers), 0, Options::Context{})));
  return EventsAndTriggers{std::move(events)};
}

CacheTuple cache(std::unique_ptr<TimeStepper> stepper,
                 const DomainCreator<3>& creator,
                 const gp::BoundaryCorrections::ExternalCorrection external,
                 EventsAndTriggers events_and_triggers = {}) {
  return {creator.create_domain(),
          std::move(stepper),
          kappa_3,
          std::move(events_and_triggers),
          std::make_unique<gp::BoundaryCorrections::UpwindGradientProjection>(
              external, 0.0, 1.0, 0.0, std::nullopt),
          ::dg::Formulation::StrongInertial,
          creator.external_boundary_conditions(),
          std::make_unique<Minkowski>(),
          0.9,
          angular_modes_to_kill};
}

// Emplaces an element and runs its initialization actions up to (and
// without) InitializeBoundaryReadouts.
void emplace_element(
    const gsl::not_null<MockRuntimeSystem*> runner,
    const DomainCreator<3>& creator, const ElementId<3>& id,
    const TimeStepId& next_time_step_id, const TimeDelta& step,
    const size_t history_order,
    EventsAndDenseTriggers::ConstructionType events_and_dense_triggers = {}) {
  const size_t n = number_of_points;
  ActionTesting::emplace_array_component_and_initialize<component>(
      runner, ActionTesting::NodeId{0}, ActionTesting::LocalCoreId{0}, id,
      {creator.initial_extents(), creator.initial_refinement_levels(),
       Spectral::Quadrature::GaussLobatto, TimeStepId{}, next_time_step_id,
       step, 0.0, uint64_t{0}, ::Tags::AdaptiveSteppingDiagnostics::type{},
       Vars{n, 777.0}, DtVars{n, 0.0}, history_tag::type{history_order},
       std::unique_ptr<Filters::runtime::Filter<3, variables_tags>>{
           std::make_unique<Filters::runtime::None<3, variables_tags>>(
               std::nullopt)},
       Scalar<DataVector>{n, 0.05}, Scalar<DataVector>{n, 0.0},
       Scalar<DataVector>{n, 0.0}, Scalar<DataVector>{n, 0.0},
       EventsAndDenseTriggers(std::move(events_and_dense_triggers)),
       std::optional<double>{}});
  // Domain, Mortars, InitializeLocalOperators, SetInitialData
  for (size_t i = 0; i < 4; ++i) {
    ActionTesting::next_action<component>(runner, id);
  }
}

// Minkowski space with a smooth perturbation of all fields, on the
// algebraic-constraint surface.
void perturb_state(const gsl::not_null<MockRuntimeSystem*> runner,
                   const ElementId<3>& id) {
  auto& box = ActionTesting::get_databox<component>(runner, id);
  const auto& x = db::get<domain::Tags::Coordinates<3, Frame::Inertial>>(box);
  const size_t n = get<0>(x).size();
  helpers::ChartData chart{n};
  for (size_t s = 0; s < n; ++s) {
    const double r = std::sqrt(square(get<0>(x)[s]) + square(get<1>(x)[s]) +
                               square(get<2>(x)[s]));
    const auto mode = [&x, &r, s](const size_t c) {
      const double k = static_cast<double>(c);
      return std::sin(0.9 * r + 0.3 * k) *
             (1.0 + 0.4 * get<0>(x)[s] / r - 0.2 * k * get<2>(x)[s] / r +
              0.3 * get<0>(x)[s] * get<1>(x)[s] / square(r));
    };
    gp::PotentialVector u{};
    gp::VelocityVector w{};
    for (size_t c = 0; c < 5; ++c) {
      gsl::at(u, gp::PotentialIndex::log_metric + c) = 1.0e-3 * mode(c);
    }
    u[gp::PotentialIndex::conformal_factor] = 1.0 + 1.0e-3 * mode(5);
    u[gp::PotentialIndex::lapse] = 1.0 + 1.0e-3 * mode(6);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(u, gp::PotentialIndex::shift + i) = 1.0e-3 * mode(7 + i);
    }
    for (size_t c = 0; c < gp::number_of_velocities; ++c) {
      gsl::at(w, c) = 1.0e-3 * mode(10 + c);
    }
    chart.set(s, u, w);
  }
  db::mutate<variables_tag>(
      [&chart](const gsl::not_null<Vars*> vars) {
        get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(*vars) =
            chart.conformal_metric;
        get<Ccz4::Tags::ATilde<DataVector, 3>>(*vars) = chart.a_tilde;
        get<Ccz4::Tags::ConformalFactor<DataVector>>(*vars) =
            chart.conformal_factor;
        get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(*vars) =
            chart.trace_extrinsic_curvature;
        get<Ccz4::Tags::Theta<DataVector>>(*vars) = chart.theta;
        get<Ccz4::Tags::GammaHat<DataVector, 3>>(*vars) = chart.gamma_hat;
        get<gr::Tags::Lapse<DataVector>>(*vars) = chart.lapse;
        get<gr::Tags::Shift<DataVector, 3>>(*vars) = chart.shift;
        get<Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(*vars) = chart.b;
      },
      make_not_null(&box));
}

template <typename TagsList>
DataVector flat(const Variables<TagsList>& vars) {
  DataVector result{vars.size()};
  for (size_t k = 0; k < vars.size(); ++k) {
    result[k] = vars.data()[k];
  }
  return result;
}

void check_close(const DataVector& actual, const DataVector& expected,
                 const double tolerance = 1.0e-11) {
  REQUIRE(actual.size() == expected.size());
  CHECK(max(abs(actual - expected)) <= tolerance * (1.0 + max(abs(expected))));
}

// E: the face selection, allocation and initial readouts.
void test_initialization() {
  const auto creator = shells(true, analytic_minkowski(), readout_face());
  MockRuntimeSystem runner{
      cache(std::make_unique<TimeSteppers::AdamsBashforth>(2), creator,
            gp::BoundaryCorrections::ExternalCorrection::Upwind),
      MutableCacheTuple{}};
  const auto ids = initial_element_ids(creator.initial_refinement_levels());
  REQUIRE(ids.size() == 2);
  const Slab slab{0.0, 0.01};
  for (const auto& id : ids) {
    emplace_element(make_not_null(&runner), creator, id,
                    TimeStepId{true, -1, slab.start()}, slab.duration(), 1);
    perturb_state(make_not_null(&runner), id);
    ActionTesting::next_action<component>(make_not_null(&runner), id);
  }
  for (const auto& id : ids) {
    CAPTURE(id);
    const bool outer = id.block_id() == 1;
    const auto& face = get_tag<gp::Tags::BoundaryReadoutFace>(runner, id);
    CHECK(face.has_value() == outer);
    const size_t expected_points = outer ? face_points : 0;
    CHECK(get_tag<readouts_tag>(runner, id).number_of_grid_points() ==
          expected_points);
    CHECK(get_tag<dt_readouts_tag>(runner, id).number_of_grid_points() ==
          expected_points);
    CHECK(get_tag<gp::Tags::BoundaryExteriorState>(runner, id)
              .number_of_grid_points() == expected_points);
    CHECK_FALSE(get_tag<gp::Tags::BoundaryExteriorStateTimeStepId>(runner, id)
                    .has_value());
    CHECK(get_tag<readout_history_tag>(runner, id).integration_order() ==
          get_tag<history_tag>(runner, id).integration_order());
    CHECK(get_tag<readout_history_tag>(runner, id).empty());
    if (outer) {
      CHECK(face->direction == Direction<3>::upper_xi());
      CHECK(face->radius == approx(6.0));
    }
  }

  // The initial readouts are those of the numerical face state, with the
  // gradients of the volume potentials.
  ActionTesting::set_phase(make_not_null(&runner),
                           Parallel::Phase::InitializeTimeStepperHistory);
  for (const auto& id : ids) {
    const Readouts before = get_tag<readouts_tag>(runner, id);
    ActionTesting::next_action<component>(make_not_null(&runner), id);
    if (id.block_id() == 0) {
      CHECK(get_tag<readouts_tag>(runner, id) == before);
      continue;
    }
    const auto& face = *get_tag<gp::Tags::BoundaryReadoutFace>(runner, id);
    const auto& vars = get_tag<variables_tag>(runner, id);
    const auto& mesh = get_tag<domain::Tags::Mesh<3>>(runner, id);
    const auto& inverse_jacobian =
        get_tag<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                              Frame::Inertial>>(runner, id);
    // The gradients of the potentials by the volume derivatives.
    gp::LocalChartFields chart_fields{number_of_points};
    std::vector<gp::LogMetricChart> charts{};
    gp::local_chart_fields(
        make_not_null(&chart_fields), make_not_null(&charts),
        get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(vars),
        get<Ccz4::Tags::ConformalFactor<DataVector>>(vars),
        get<Ccz4::Tags::ATilde<DataVector, 3>>(vars),
        get<gr::Tags::Lapse<DataVector>>(vars));
    using potential_tags =
        tmpl::list<Ccz4::Tags::ConformalFactor<DataVector>,
                   gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>>;
    const auto d_h =
        partial_derivatives<tmpl::list<gp::Tags::LogConformalMetric>>(
            chart_fields.template reference_subset<
                tmpl::list<gp::Tags::LogConformalMetric>>(),
            mesh, inverse_jacobian);
    const auto d_potentials = partial_derivatives<potential_tags>(
        vars.template extract_subset<potential_tags>(), mesh, inverse_jacobian);
    const auto& readouts = get_tag<readouts_tag>(runner, id);
    double largest_readout = 0.0;
    for (size_t j = 0; j < face_points; ++j) {
      const size_t s = radial_points - 1 + radial_points * j;
      const auto state = gp::physical_state_at(vars, s);
      gp::PotentialVector u{};
      gp::TargetPoint y{};
      gp::LogMetricChart physical_chart{};
      gp::chart_from_physical(make_not_null(&u), make_not_null(&y.w),
                              make_not_null(&physical_chart), state);
      for (size_t i = 0; i < 3; ++i) {
        for (size_t c = 0; c < 5; ++c) {
          gsl::at(gsl::at(y.q, i), gp::PotentialIndex::log_metric + c) =
              get<::Tags::deriv<gp::Tags::LogConformalMetric, tmpl::size_t<3>,
                                Frame::Inertial>>(d_h)
                  .get(i, c)[s];
        }
        gsl::at(gsl::at(y.q, i), gp::PotentialIndex::conformal_factor) =
            get<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                              tmpl::size_t<3>, Frame::Inertial>>(d_potentials)
                .get(i)[s];
        gsl::at(gsl::at(y.q, i), gp::PotentialIndex::lapse) =
            get<::Tags::deriv<gr::Tags::Lapse<DataVector>, tmpl::size_t<3>,
                              Frame::Inertial>>(d_potentials)
                .get(i)[s];
        for (size_t k = 0; k < 3; ++k) {
          gsl::at(gsl::at(y.q, i), gp::PotentialIndex::shift + k) =
              get<::Tags::deriv<gr::Tags::Shift<DataVector, 3>, tmpl::size_t<3>,
                                Frame::Inertial>>(d_potentials)
                  .get(i, k)[s];
        }
      }
      const gp::LogMetricChart chart{
          gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
      const auto expected = gp::boundary_readouts(
          chart, u, face.point_geometry(j), y, Ccz4::fd::System::f);
      const auto actual = gp::boundary_readouts_at(readouts, j);
      for (size_t k = 0; k < gp::number_of_boundary_readouts; ++k) {
        CHECK(gsl::at(actual, k) ==
              approx(gsl::at(expected, k)).epsilon(1.0e-10).scale(1.0e-3));
        largest_readout =
            std::max(largest_readout, std::abs(gsl::at(actual, k)));
      }
    }
    CHECK(largest_readout > 1.0e-6);
  }
}

// E: unsupported configurations on an element with a readout face.
void test_configuration_errors() {
  const Slab slab{0.0, 0.01};
  {
    INFO("Central external correction");
    const auto creator = shells(false, analytic_minkowski(), readout_face());
    MockRuntimeSystem runner{
        cache(std::make_unique<TimeSteppers::DormandPrince5>(), creator,
              gp::BoundaryCorrections::ExternalCorrection::Central),
        MutableCacheTuple{}};
    const ElementId<3> id =
        initial_element_ids(creator.initial_refinement_levels())[0];
    emplace_element(make_not_null(&runner), creator, id,
                    TimeStepId{true, 0, slab.start()}, slab.duration(), 5);
    CHECK_THROWS_WITH(
        ActionTesting::next_action<component>(make_not_null(&runner), id),
        Catch::Matchers::ContainsSubstring("requires ExternalCorrection: "
                                           "Upwind"));
  }
  {
    INFO("The condition on the inner face");
    const auto creator = shells(false, readout_face(), analytic_minkowski());
    MockRuntimeSystem runner{
        cache(std::make_unique<TimeSteppers::DormandPrince5>(), creator,
              gp::BoundaryCorrections::ExternalCorrection::Upwind),
        MutableCacheTuple{}};
    const ElementId<3> id =
        initial_element_ids(creator.initial_refinement_levels())[0];
    emplace_element(make_not_null(&runner), creator, id,
                    TimeStepId{true, 0, slab.start()}, slab.duration(), 5);
    CHECK_THROWS_WITH(
        ActionTesting::next_action<component>(make_not_null(&runner), id),
        Catch::Matchers::ContainsSubstring("only on the upper radial face"));
  }
}

// Runs the remaining actions of the self-start phase.
void self_start(const gsl::not_null<MockRuntimeSystem*> runner,
                const ElementId<3>& id) {
  size_t actions = 0;
  while (not ActionTesting::get_terminate<component>(*runner, id)) {
    REQUIRE(ActionTesting::next_action_if_ready<component>(runner, id));
    REQUIRE(++actions < 1000);
  }
}

// The readout time derivatives of the current right-hand side from the
// exterior state and the finalized volume rates in the DataBox.
DtReadouts expected_readout_rates(const MockRuntimeSystem& runner,
                                  const ElementId<3>& id) {
  const auto& mesh = get_tag<domain::Tags::Mesh<3>>(runner, id);
  const auto dt_face = data_on_slice(get_tag<dt_variables_tag>(runner, id),
                                     mesh.extents(), 0, radial_points - 1);
  const Scalar<DataVector> kappa_1{DataVector{face_points, 0.05}};
  const Scalar<DataVector> zero{DataVector{face_points, 0.0}};
  DtReadouts result{};
  gp::boundary_readout_time_derivatives(
      make_not_null(&result),
      get_tag<gp::Tags::BoundaryExteriorState>(runner, id),
      get<::Tags::dt<Ccz4::Tags::ConformalMetric<DataVector, 3>>>(dt_face),
      get<::Tags::dt<Ccz4::Tags::ConformalFactor<DataVector>>>(dt_face),
      get<::Tags::dt<gr::Tags::Lapse<DataVector>>>(dt_face),
      get<::Tags::dt<gr::Tags::Shift<DataVector, 3>>>(dt_face), kappa_1, zero,
      kappa_3, zero, zero, *get_tag<gp::Tags::BoundaryReadoutFace>(runner, id),
      Ccz4::fd::System::f);
  return result;
}

// Change only the inner analytic boundary. Its lift propagates through the
// compatible volume fit to the outer face, whose own prepared trace is fixed.
void test_other_face_lift() {
  using Trumpet =
      Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::TrumpetSchwarzschild>;
  register_classes_with_charm<Trumpet>();
  const auto run_rhs =
      [](std::unique_ptr<domain::BoundaryConditions::BoundaryCondition> inner) {
        const auto creator = shells(false, std::move(inner), readout_face());
        MockRuntimeSystem runner{
            cache(std::make_unique<TimeSteppers::DormandPrince5>(), creator,
                  gp::BoundaryCorrections::ExternalCorrection::Upwind),
            MutableCacheTuple{}};
        const auto id =
            initial_element_ids(creator.initial_refinement_levels())[0];
        const Slab slab{0., 0.02};
        emplace_element(make_not_null(&runner), creator, id,
                        TimeStepId{true, 0, slab.start()}, slab.duration(), 5);
        perturb_state(make_not_null(&runner), id);
        ActionTesting::next_action<component>(make_not_null(&runner), id);
        ActionTesting::set_phase(make_not_null(&runner),
                                 Parallel::Phase::InitializeTimeStepperHistory);
        self_start(make_not_null(&runner), id);
        ActionTesting::set_phase(make_not_null(&runner),
                                 Parallel::Phase::Evolve);
        constexpr size_t record = evolve_index<::Actions::MutateApply<
            RecordTimeStepperData<gp::SystemWithBoundaryReadouts>>>;
        for (size_t action = 0; action < record; ++action) {
          REQUIRE(ActionTesting::next_action_if_ready<component>(
              make_not_null(&runner), id));
        }
        const auto& rates = get_tag<dt_readouts_tag>(runner, id);
        check_close(flat(rates), flat(expected_readout_rates(runner, id)));
        return std::pair{get_tag<gp::Tags::BoundaryExteriorState>(runner, id),
                         rates};
      };
  const auto [outer_flat, rates_flat] = run_rhs(analytic_minkowski());
  const auto [outer_trumpet, rates_trumpet] =
      run_rhs(std::make_unique<gp::BoundaryConditions::DirichletAnalytic>(
          std::make_unique<Trumpet>(1., 2.)));
  CHECK(outer_flat == outer_trumpet);
  const DataVector difference = abs(flat(rates_flat) - flat(rates_trumpet));
  // Flat arrays store the six physical components followed by the four gauge
  // components.
  const auto first_gauge = difference.begin() + 6 * face_points;
  CHECK(*std::max_element(difference.begin(), first_gauge) > 1.e-10);
  CHECK(*std::max_element(first_gauge, difference.end()) > 1.e-10);
}

// E: one Dormand-Prince step with error control on the volume, through every
// substep including the embedded error substep, on a single shell with an
// analytic inner face (whose lift enters the fit) and the readout face.
void test_dormand_prince_step() {
  const auto creator = shells(false, analytic_minkowski(), readout_face());
  MockRuntimeSystem runner{
      cache(std::make_unique<TimeSteppers::DormandPrince5>(), creator,
            gp::BoundaryCorrections::ExternalCorrection::Upwind,
            error_control_events()),
      MutableCacheTuple{}};
  const ElementId<3> id =
      initial_element_ids(creator.initial_refinement_levels())[0];
  const Slab slab{0.0, 0.02};
  const double h = slab.duration().value();
  emplace_element(make_not_null(&runner), creator, id,
                  TimeStepId{true, 0, slab.start()}, slab.duration(), 5);
  perturb_state(make_not_null(&runner), id);
  // InitializeBoundaryReadouts
  ActionTesting::next_action<component>(make_not_null(&runner), id);
  ActionTesting::set_phase(make_not_null(&runner),
                           Parallel::Phase::InitializeTimeStepperHistory);
  self_start(make_not_null(&runner), id);
  CHECK_FALSE(
      get_tag<::Tags::StepperErrors<readouts_tag>>(runner, id)[1].has_value());
  ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Evolve);
  // Offset the readouts from those of the interior trace, so that the face
  // lifts a genuine incoming correction.
  {
    auto& box =
        ActionTesting::get_databox<component>(make_not_null(&runner), id);
    db::mutate<readouts_tag>(
        [](const gsl::not_null<Readouts*> readouts) {
          for (size_t k = 0; k < readouts->size(); ++k) {
            readouts->data()[k] +=
                1.0e-4 * std::cos(0.37 * static_cast<double>(k));
          }
        },
        make_not_null(&box));
  }

  const TimeStepper& stepper =
      get_tag<::Tags::TimeStepper<TimeStepper>>(runner, id);
  const size_t substeps = stepper.number_of_substeps_for_error();
  REQUIRE(substeps == 7);
  // The Dormand-Prince tableau; the error substep (the first same-as-last
  // stage) does not change the final value.
  const std::array<std::vector<double>, 6> rows{
      {{1.0 / 5.0},
       {3.0 / 40.0, 9.0 / 40.0},
       {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0},
       {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0},
       {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0,
        -5103.0 / 18656.0},
       {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0,
        11.0 / 84.0}}};
  const auto next = [&runner, &id]() {
    REQUIRE(ActionTesting::next_action_if_ready<component>(
        make_not_null(&runner), id));
  };
  DataVector start_readouts{};
  std::vector<DataVector> stage_rates{};
  for (size_t substep = 0; substep < substeps; ++substep) {
    CAPTURE(substep);
    REQUIRE(ActionTesting::get_next_action_index<component>(runner, id) == 0);
    // ComputeVolumeTargets
    next();
    // PrepareBoundaryReadouts projects the readouts (the RK stage value, or
    // the step start) and forms the exterior state from them.
    const Readouts raw = get_tag<readouts_tag>(runner, id);
    next();
    const auto& face = *get_tag<gp::Tags::BoundaryReadoutFace>(runner, id);
    Readouts projected = raw;
    gp::filter_boundary_readouts(make_not_null(&projected), face);
    CHECK(get_tag<readouts_tag>(runner, id) == projected);
    CHECK(get_tag<gp::Tags::BoundaryExteriorStateTimeStepId>(runner, id) ==
          std::optional{get_tag<::Tags::TimeStepId>(runner, id)});
    gp::BoundaryFaceState expected_exterior{};
    gp::boundary_exterior_state(
        make_not_null(&expected_exterior),
        data_on_slice(get_tag<variables_tag>(runner, id),
                      get_tag<domain::Tags::Mesh<3>>(runner, id).extents(), 0,
                      radial_points - 1),
        projected, face, Ccz4::fd::System::f);
    CHECK(get_tag<gp::Tags::BoundaryExteriorState>(runner, id) ==
          expected_exterior);
    if (substep == 0) {
      start_readouts = flat(projected);
      CHECK(max(abs(start_readouts - flat(raw))) > 0.0);
    }
    // ComputeTimeDerivative, ApplyBoundaryCorrections, FinalizeTimeDerivative
    for (size_t i = 0; i < 3; ++i) {
      next();
    }
    const DtVars finalized = get_tag<dt_variables_tag>(runner, id);
    // ComputeBoundaryReadoutTimeDerivative writes only the readout rates,
    // from the finalized (fitted) rates.
    next();
    CHECK(get_tag<dt_variables_tag>(runner, id) == finalized);
    const DtReadouts rates = get_tag<dt_readouts_tag>(runner, id);
    check_close(flat(rates), flat(expected_readout_rates(runner, id)), 0.0);
    stage_rates.push_back(flat(rates));
    // The gauge rows at one point: -chi (Dg[u_t]) k with the fitted rate.
    {
      const size_t j = 17;
      const size_t s = radial_points - 1 + radial_points * j;
      const auto& exterior =
          get_tag<gp::Tags::BoundaryExteriorState>(runner, id);
      gp::PotentialVector u{};
      gp::TargetPoint y{};
      gp::LogMetricChart physical_chart{};
      gp::checked_chart_from_physical(make_not_null(&u), make_not_null(&y.w),
                                      make_not_null(&physical_chart),
                                      gp::physical_state_at(exterior, j),
                                      "test");
      y.q = gp::gradients_at(get<gp::Tags::PotentialGradients>(exterior), j);
      const gp::LogMetricChart chart{
          gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
      gp::Matrix3 metric_rate{};
      for (size_t i = 0; i < 3; ++i) {
        for (size_t k = 0; k < 3; ++k) {
          metric_rate(i, k) =
              get<::Tags::dt<Ccz4::Tags::ConformalMetric<DataVector, 3>>>(
                  finalized)
                  .get(i, k)[s];
        }
      }
      gp::PotentialVector fitted{};
      const auto h_rate = gp::stf_encode(chart.inverse_tangent(metric_rate));
      for (size_t c = 0; c < 5; ++c) {
        gsl::at(fitted, c) = gsl::at(h_rate, c);
      }
      fitted[gp::PotentialIndex::conformal_factor] =
          get(get<::Tags::dt<Ccz4::Tags::ConformalFactor<DataVector>>>(
              finalized))[s];
      fitted[gp::PotentialIndex::lapse] =
          get(get<::Tags::dt<gr::Tags::Lapse<DataVector>>>(finalized))[s];
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(fitted, gp::PotentialIndex::shift + i) =
            get<::Tags::dt<gr::Tags::Shift<DataVector, 3>>>(finalized).get(
                i)[s];
      }
      const gp::BoundaryPointGeometry geometry = face.point_geometry(j);
      const gp::BoundaryFrame frame = gp::boundary_frame(chart, u, geometry);
      const double chi = gp::boundary_expansion(
          chart, u,
          gp::spacetime_jet(chart, u, y, gp::TargetPoint{},
                            std::array<gp::TargetPoint, 3>{},
                            Ccz4::fd::System::f),
          frame, geometry);
      const gp::SpacetimeMatrix metric_change =
          gp::metric_variation(chart, u, fitted);
      std::array<double, 4> gauge_rates{};
      gauge_rates[0] =
          get(get<::Tags::dt<gp::Tags::TimeGaugeReadout>>(rates))[j];
      for (size_t i = 0; i < 3; ++i) {
        gsl::at(gauge_rates, i + 1) =
            get<::Tags::dt<gp::Tags::SpatialGaugeReadout>>(rates).get(i)[j];
      }
      for (size_t mu = 0; mu < 4; ++mu) {
        double expected = 0.0;
        for (size_t nu = 0; nu < 4; ++nu) {
          expected -= chi * gsl::at(gsl::at(metric_change, mu), nu) *
                      gsl::at(frame.null_vector, nu);
        }
        CHECK(gsl::at(gauge_rates, mu) ==
              approx(expected).epsilon(1.0e-12).scale(1.0e-3));
      }
    }
    // RecordTimeStepperData records both groups at the same TimeStepId.
    next();
    const auto& readout_history = get_tag<readout_history_tag>(runner, id);
    const auto& volume_history = get_tag<history_tag>(runner, id);
    REQUIRE(readout_history.size() == volume_history.size());
    const TimeStepId& stage_id = get_tag<::Tags::TimeStepId>(runner, id);
    CHECK(readout_history[stage_id].time_step_id ==
          volume_history[stage_id].time_step_id);
    CHECK(readout_history[stage_id].derivative == rates);
    // RunEventsAndDenseTriggers
    next();
    // UpdateU advances the readouts to the next stage (or the step end).
    next();
    const std::vector<double>& weights =
        gsl::at(rows, std::min(substep, size_t{5}));
    DataVector expected = start_readouts;
    for (size_t k = 0; k < weights.size(); ++k) {
      expected += h * weights[k] * stage_rates[k];
    }
    check_close(flat(get_tag<readouts_tag>(runner, id)), expected);
    // CleanHistory, EnforceAlgebraicConstraints (volume only), AdvanceTime
    const Readouts advanced = get_tag<readouts_tag>(runner, id);
    for (size_t i = 0; i < 3; ++i) {
      next();
    }
    CHECK(get_tag<readouts_tag>(runner, id) == advanced);
  }
  // Only the volume has error estimates.
  CHECK(
      get_tag<::Tags::StepperErrors<variables_tag>>(runner, id)[1].has_value());
  CHECK_FALSE(
      get_tag<::Tags::StepperErrors<readouts_tag>>(runner, id)[1].has_value());
  CHECK(get_tag<::Tags::Time>(runner, id) == approx(h));
}

// E: the multistep self-start, a dense observation that interpolates and
// restores both groups, and the restart of a step from serialized state.
void test_self_start_dense_output_and_restart() {
  const auto creator = shells(false, analytic_minkowski(), readout_face());
  MockRuntimeSystem runner{
      cache(std::make_unique<TimeSteppers::AdamsBashforth>(2), creator,
            gp::BoundaryCorrections::ExternalCorrection::Upwind),
      MutableCacheTuple{}};
  const ElementId<3> id =
      initial_element_ids(creator.initial_refinement_levels())[0];
  const Slab slab{0.0, 0.02};
  const double dt = slab.duration().value();
  const double trigger_time = 0.4 * dt;
  EventsAndDenseTriggers::ConstructionType events_and_dense_triggers{};
  events_and_dense_triggers.emplace_back(
      std::make_unique<DenseTriggers::Times>(
          std::make_unique<TimeSequences::Specified<double>>(
              std::vector<double>{trigger_time})),
      make_vector<std::unique_ptr<Event>>(std::make_unique<RecordReadouts>()));
  RecordReadouts::calls.clear();
  emplace_element(make_not_null(&runner), creator, id,
                  TimeStepId{true, -1, slab.start()}, slab.duration(), 1,
                  std::move(events_and_dense_triggers));
  perturb_state(make_not_null(&runner), id);
  ActionTesting::next_action<component>(make_not_null(&runner), id);
  ActionTesting::set_phase(make_not_null(&runner),
                           Parallel::Phase::InitializeTimeStepperHistory);
  // SetInitialBoundaryReadouts
  ActionTesting::next_action<component>(make_not_null(&runner), id);
  const Readouts initial_readouts = get_tag<readouts_tag>(runner, id);
  const Vars initial_vars = get_tag<variables_tag>(runner, id);
  self_start(make_not_null(&runner), id);
  // The self-start restores both groups and leaves histories of equal order
  // and length with the same time step ids.
  CHECK(get_tag<readouts_tag>(runner, id) == initial_readouts);
  CHECK(get_tag<variables_tag>(runner, id) == initial_vars);
  const auto& readout_history = get_tag<readout_history_tag>(runner, id);
  const auto& volume_history = get_tag<history_tag>(runner, id);
  CHECK(readout_history.integration_order() == 2);
  CHECK(volume_history.integration_order() == 2);
  REQUIRE(readout_history.size() == volume_history.size());
  REQUIRE(readout_history.size() == 1);
  CHECK(readout_history[0].time_step_id == volume_history[0].time_step_id);
  CHECK(RecordReadouts::calls.empty());

  ActionTesting::set_phase(make_not_null(&runner), Parallel::Phase::Evolve);
  // Serialized state at the step start, for the restart below.
  auto& box = ActionTesting::get_databox<component>(make_not_null(&runner), id);
  const auto saved_vars =
      serialize_and_deserialize(db::get<variables_tag>(box));
  const auto saved_history =
      serialize_and_deserialize(db::get<history_tag>(box));
  const auto saved_readouts =
      serialize_and_deserialize(db::get<readouts_tag>(box));
  const auto saved_readout_history =
      serialize_and_deserialize(db::get<readout_history_tag>(box));
  const auto saved_face =
      serialize_and_deserialize(db::get<gp::Tags::BoundaryReadoutFace>(box));
  const TimeStepId saved_time_step_id = db::get<::Tags::TimeStepId>(box);
  const TimeStepId saved_next_time_step_id =
      db::get<::Tags::Next<::Tags::TimeStepId>>(box);
  const TimeDelta saved_time_step = db::get<::Tags::TimeStep>(box);
  const auto saved_diagnostics =
      db::get<::Tags::AdaptiveSteppingDiagnostics>(box);
  const double saved_time = db::get<::Tags::Time>(box);
  const uint64_t saved_step_number = db::get<::Tags::StepNumberWithinSlab>(box);
  CHECK(saved_readouts == db::get<readouts_tag>(box));
  CHECK(saved_face == db::get<gp::Tags::BoundaryReadoutFace>(box));
  REQUIRE(saved_readout_history.size() == readout_history.size());
  CHECK(saved_readout_history[0].derivative == readout_history[0].derivative);

  // A step: the dense observation leaves both groups as they were, and is
  // compared with the dense output of each group's own history.
  struct StepResult {
    Readouts readouts;
    Vars vars;
    Readouts dense_readouts;
    Vars dense_vars;
  };
  const auto run_step = [&runner, &id, &trigger_time]() {
    while (ActionTesting::get_next_action_index<component>(runner, id) !=
           evolve_index<evolution::Actions::RunEventsAndDenseTriggers<
               tmpl::list<>, tmpl::list<readouts_tag>>>) {
      REQUIRE(ActionTesting::next_action_if_ready<component>(
          make_not_null(&runner), id));
    }
    const TimeStepper& stepper =
        get_tag<::Tags::TimeStepper<TimeStepper>>(runner, id);
    const auto& step_readout_history = get_tag<readout_history_tag>(runner, id);
    const auto& step_volume_history = get_tag<history_tag>(runner, id);
    Readouts dense_readouts =
        *step_readout_history.step_start(trigger_time).value;
    Vars dense_vars = *step_volume_history.step_start(trigger_time).value;
    REQUIRE(stepper.dense_update_u(make_not_null(&dense_readouts),
                                   step_readout_history, trigger_time));
    REQUIRE(stepper.dense_update_u(make_not_null(&dense_vars),
                                   step_volume_history, trigger_time));
    const Readouts before = get_tag<readouts_tag>(runner, id);
    const Vars vars_before = get_tag<variables_tag>(runner, id);
    REQUIRE(ActionTesting::next_action_if_ready<component>(
        make_not_null(&runner), id));
    CHECK(get_tag<readouts_tag>(runner, id) == before);
    CHECK(get_tag<variables_tag>(runner, id) == vars_before);
    while (ActionTesting::get_next_action_index<component>(runner, id) != 0) {
      REQUIRE(ActionTesting::next_action_if_ready<component>(
          make_not_null(&runner), id));
    }
    return StepResult{get_tag<readouts_tag>(runner, id),
                      get_tag<variables_tag>(runner, id),
                      std::move(dense_readouts), std::move(dense_vars)};
  };

  const StepResult first = run_step();
  // The dense observation saw both groups interpolated by the stepper.
  REQUIRE(RecordReadouts::calls.size() == 1);
  CHECK(RecordReadouts::calls[0].time == trigger_time);
  check_close(flat(RecordReadouts::calls[0].readouts),
              flat(first.dense_readouts), 1.0e-14);
  check_close(flat(RecordReadouts::calls[0].vars), flat(first.dense_vars),
              1.0e-14);
  CHECK(RecordReadouts::calls[0].readouts != first.readouts);

  // Restart the step from the serialized state: the accepted step is
  // reproduced exactly.
  db::mutate<variables_tag, history_tag, readouts_tag, readout_history_tag,
             gp::Tags::BoundaryReadoutFace, ::Tags::TimeStepId,
             ::Tags::Next<::Tags::TimeStepId>, ::Tags::TimeStep,
             ::Tags::AdaptiveSteppingDiagnostics, ::Tags::Time,
             ::Tags::StepNumberWithinSlab>(
      [&](const gsl::not_null<Vars*> vars,
          const gsl::not_null<history_tag::type*> history,
          const gsl::not_null<Readouts*> readouts,
          const gsl::not_null<readout_history_tag::type*> restored_history,
          const gsl::not_null<std::optional<gp::BoundaryReadoutFace>*> face,
          const gsl::not_null<TimeStepId*> time_step_id,
          const gsl::not_null<TimeStepId*> next_time_step_id,
          const gsl::not_null<TimeDelta*> time_step,
          const gsl::not_null<AdaptiveSteppingDiagnostics*> diagnostics,
          const gsl::not_null<double*> time,
          const gsl::not_null<uint64_t*> step_number) {
        *vars = saved_vars;
        *history = saved_history;
        *readouts = saved_readouts;
        *restored_history = saved_readout_history;
        *face = saved_face;
        *time_step_id = saved_time_step_id;
        *next_time_step_id = saved_next_time_step_id;
        *time_step = saved_time_step;
        *diagnostics = saved_diagnostics;
        *time = saved_time;
        *step_number = saved_step_number;
      },
      make_not_null(&box));
  // The trigger has fired, so the repeated step has no dense observation:
  // the observation of the first step did not change the step.
  RecordReadouts::calls.clear();
  const StepResult second = run_step();
  CHECK(RecordReadouts::calls.empty());
  CHECK(second.readouts == first.readouts);
  CHECK(second.vars == first.vars);
}

// E: an element using finite differences cannot have the readout face.
struct SubcellMetavariables;

template <typename Metavariables>
struct SubcellComponent {
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockArrayChare;
  using array_index = ElementId<3>;
  using simple_tags =
      tmpl::list<domain::Tags::InitialExtents<3>,
                 domain::Tags::InitialRefinementLevels<3>,
                 evolution::dg::Tags::Quadrature, ::Tags::Time, variables_tag,
                 history_tag, evolution::dg::subcell::Tags::ActiveGrid>;
  using phase_dependent_action_list = tmpl::list<Parallel::PhaseActions<
      Parallel::Phase::Initialization,
      tmpl::list<ActionTesting::InitializeDataBox<simple_tags>,
                 Initialization::Actions::InitializeItems<
                     evolution::dg::Initialization::Domain<Metavariables>>,
                 gp::Actions::InitializeBoundaryReadouts>>>;
};

struct SubcellMetavariables {
  static constexpr size_t volume_dim = 3;
  using system = gp::System;
  using component_list = tmpl::list<SubcellComponent<SubcellMetavariables>>;
  using const_global_cache_tags = tmpl::list<::dg::Tags::Formulation>;
  struct SubcellOptions {
    static constexpr bool subcell_enabled = true;
  };
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<
            evolution::BoundaryCorrection,
            tmpl::list<gp::BoundaryCorrections::UpwindGradientProjection>>,
        tmpl::pair<
            Ccz4::BoundaryConditions::BoundaryCondition,
            tmpl::list<Condition, gp::BoundaryConditions::DirichletAnalytic>>,
        tmpl::pair<evolution::initial_data::InitialData,
                   tmpl::list<Minkowski>>>;
  };
};

void test_finite_difference_element() {
  using subcell_component = SubcellComponent<SubcellMetavariables>;
  const auto creator = shells(false, analytic_minkowski(), readout_face());
  ActionTesting::MockRuntimeSystem<SubcellMetavariables> runner{
      tuples::TaggedTuple<domain::Tags::Domain<3>, ::dg::Tags::Formulation,
                          domain::Tags::ExternalBoundaryConditions<3>,
                          evolution::Tags::BoundaryCorrection>{
          creator.create_domain(), ::dg::Formulation::StrongInertial,
          creator.external_boundary_conditions(),
          std::make_unique<gp::BoundaryCorrections::UpwindGradientProjection>(
              gp::BoundaryCorrections::ExternalCorrection::Upwind, 0.0, 1.0,
              0.0, std::nullopt)},
      tuples::TaggedTuple<domain::Tags::FunctionsOfTimeInitialize>{}};
  const ElementId<3> id =
      initial_element_ids(creator.initial_refinement_levels())[0];
  ActionTesting::emplace_array_component_and_initialize<subcell_component>(
      make_not_null(&runner), ActionTesting::NodeId{0},
      ActionTesting::LocalCoreId{0}, id,
      {creator.initial_extents(), creator.initial_refinement_levels(),
       Spectral::Quadrature::GaussLobatto, 0.0, Vars{number_of_points, 0.0},
       history_tag::type{5}, evolution::dg::subcell::ActiveGrid::Subcell});
  ActionTesting::next_action<subcell_component>(make_not_null(&runner), id);
  CHECK_THROWS_WITH(
      ActionTesting::next_action<subcell_component>(make_not_null(&runner), id),
      Catch::Matchers::ContainsSubstring("uses finite differences"));
}
}  // namespace

// [[TimeOut, 240]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.BoundaryReadoutActions",
    "[Unit][Evolution][Actions]") {
  domain::creators::register_derived_with_charm();
  register_factory_classes_with_charm<Metavariables>();
  register_classes_with_charm<TimeSequences::Specified<double>,
                              Events::ChangeSlabSize>();
  register_classes_with_charm<TimeSteppers::AdamsBashforth,
                              TimeSteppers::DormandPrince5>();
  register_classes_with_charm<Filters::runtime::None<3, variables_tags>>();
  test_initialization();
  test_configuration_errors();
  test_finite_difference_element();
  test_other_face_lift();
  test_dormand_prince_step();
  test_self_start_dense_output_and_restart();
}
