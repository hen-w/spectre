// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/Tags.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Tags.hpp"
#include "Domain/TagsTimeDependent.hpp"
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/Coordinates.hpp"
#include "Evolution/DiscontinuousGalerkin/UsingSubcell.hpp"
#include "Evolution/Initialization/InitialData.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NumericInitialData.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/TypeTraits.hpp"
#include "IO/Importers/Actions/ReadVolumeData.hpp"
#include "IO/Importers/ElementDataReader.hpp"
#include "IO/Importers/Tags.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "PointwiseFunctions/AnalyticData/AnalyticData.hpp"
#include "PointwiseFunctions/AnalyticSolutions/AnalyticSolution.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace Ccz4::GradientProjection {
/*!
 * \brief Initialization mutator that builds the static per-element
 * `LocalOperators` and adds the (empty) buffers that every right-hand side
 * evaluation fills: the right-hand-side targets `Tags::RhsTargets` and the
 * chart data `Tags::StepChartFields` and `Tags::StepCharts`.
 *
 * It is an `ERROR` if the grid-to-inertial map is time dependent, since the
 * cached operators are valid only for a static mesh, and on a
 * spherical-harmonic shell if `Tags::ShellAngularModesToKill` exceeds
 * \f$L\f$.
 */
struct InitializeLocalOperators {
  using const_global_cache_tags = tmpl::list<Tags::ShellAngularModesToKill>;
  using mutable_global_cache_tags = tmpl::list<>;
  using simple_tags_from_options = tmpl::list<>;
  using simple_tags = tmpl::list<Tags::LocalOperators, Tags::RhsTargets,
                                 Tags::StepChartFields, Tags::StepCharts>;
  using compute_tags = tmpl::list<>;
  using return_tags = tmpl::list<Tags::LocalOperators>;
  using argument_tags = tmpl::list<
      domain::Tags::Mesh<3>,
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>,
      domain::Tags::DetInvJacobian<Frame::ElementLogical, Frame::Inertial>,
      domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                  Frame::Inertial>,
      Tags::ShellAngularModesToKill>;

  static void apply(
      gsl::not_null<LocalOperators*> local_operators, const Mesh<3>& mesh,
      const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                            Frame::Inertial>& inverse_jacobian,
      const Scalar<DataVector>& det_inverse_jacobian,
      const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>&
          grid_to_inertial_map,
      size_t shell_angular_modes_to_kill);
};

namespace Actions {
/*!
 * \brief Set the physical fields from analytic initial data, or dispatch the
 * loading of numeric initial data, on the active grid (the DG grid, or with
 * DG-subcell the subcell grid of elements using finite differences).
 *
 * \details For analytic initial data, the physical fields are set from the
 * initial data and the stored gradients are zeroed. This replaces
 * `evolution::Initialization::Actions::SetVariables`, which would request the
 * gradients from the initial data (with DG-subcell, `SetSubcellGrid` must
 * therefore not set the variables). The gradients are zeroed (rather than left
 * uninitialized) because generic actions such as `RandomizeVariables` operate
 * on the whole evolved `Variables`; they are overwritten before every use.
 *
 * For `Ccz4::GradientProjection::NumericInitialData`, this action invokes
 * `importers::Actions::ReadAllVolumeDataAndDistribute` on the
 * `importers::ElementDataReader`, which sends the physical fields on the
 * active grid registered by `importers::Actions::RegisterWithElementDataReader`
 * to the element. `Actions::ReceiveNumericInitialData`, placed directly after
 * this action, sets the fields. The registration must have completed on all
 * elements, so this action must run in a phase after the registration phase.
 */
struct SetInitialData {
  using simple_tags_from_options = tmpl::list<::Tags::Time>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      Parallel::GlobalCache<Metavariables>& cache,
      const ArrayIndex& /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    using derived_classes =
        tmpl::at<typename Metavariables::factory_creation::factory_classes,
                 evolution::initial_data::InitialData>;
    const double initial_time = db::get<::Tags::Time>(box);
    const auto& logical_coords =
        [&box]() -> const tnsr::I<DataVector, 3, Frame::ElementLogical>& {
      if constexpr (evolution::dg::using_subcell_v<Metavariables>) {
        if (db::get<evolution::dg::subcell::Tags::ActiveGrid>(box) ==
            evolution::dg::subcell::ActiveGrid::Subcell) {
          return db::get<evolution::dg::subcell::Tags::Coordinates<
              3, Frame::ElementLogical>>(box);
        }
      }
      return db::get<domain::Tags::Coordinates<3, Frame::ElementLogical>>(box);
    }();
    const auto inertial_coords =
        db::get<::domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                              Frame::Inertial>>(
            box)(db::get<::domain::Tags::ElementMap<3, Frame::Grid>>(box)(
                     logical_coords),
                 initial_time, db::get<::domain::Tags::FunctionsOfTime>(box));
    using variables_tag = typename System::variables_tag;
    call_with_dynamic_type<void, derived_classes>(
        &db::get<evolution::initial_data::Tags::InitialData>(box),
        [&box, &cache, &initial_time,
         &inertial_coords](const auto* const data) {
          using initial_data_subclass = std::decay_t<decltype(*data)>;
          if constexpr (is_analytic_data_v<initial_data_subclass> or
                        is_analytic_solution_v<initial_data_subclass>) {
            db::mutate<variables_tag>(
                [&data, &initial_time, &inertial_coords](
                    const gsl::not_null<typename variables_tag::type*> vars) {
                  vars->initialize(get<0>(inertial_coords).size(), 0.0);
                  vars->assign_subset(evolution::Initialization::initial_data(
                      *data, inertial_coords, initial_time,
                      typename System::physical_tags{}));
                },
                make_not_null(&box));
          } else if constexpr (evolution::is_numeric_initial_data_v<
                                   initial_data_subclass>) {
            static_assert(
                std::is_same_v<initial_data_subclass, NumericInitialData>,
                "The CCZ4 gradient-projection scheme supports only "
                "Ccz4::GradientProjection::NumericInitialData as numeric "
                "initial data.");
            read_numeric_initial_data<ParallelComponent>(make_not_null(&cache),
                                                         *data);
          } else {
            ERROR(
                "The CCZ4 gradient-projection scheme requires analytic "
                "initial data or "
                "Ccz4::GradientProjection::NumericInitialData.");
          }
        });
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }

 private:
  // Invoked only for numeric initial data, so that the volume data reader
  // needs to be a parallel component only in that case.
  template <typename ParallelComponent, typename Metavariables>
  static void read_numeric_initial_data(
      const gsl::not_null<Parallel::GlobalCache<Metavariables>*> cache,
      const NumericInitialData& initial_data) {
    tuples::tagged_tuple_from_typelist<db::wrap_tags_in<
        importers::Tags::Selected, NumericInitialData::all_vars>>
        selected_fields{};
    initial_data.select_for_import(make_not_null(&selected_fields));
    // Not using `ckLocalBranch` here to make sure the simple action
    // invocation is asynchronous.
    auto& reader_component = Parallel::get_parallel_component<
        importers::ElementDataReader<Metavariables>>(*cache);
    Parallel::simple_action<importers::Actions::ReadAllVolumeDataAndDistribute<
        3, NumericInitialData::all_vars, ParallelComponent>>(
        reader_component, initial_data.importer_options(),
        initial_data.volume_data_id(), std::move(selected_fields));
  }
};

/*!
 * \brief Receive the numeric initial data requested by
 * `Actions::SetInitialData` and set the physical fields.
 *
 * \details For `Ccz4::GradientProjection::NumericInitialData`, this action
 * waits until the volume data arrive in the inbox, then sets the physical
 * fields to the received data and zeroes the stored gradients, as
 * `Actions::SetInitialData` does for analytic initial data. It is an `ERROR`
 * if the number of received points differs from the number of points of the
 * evolved `Variables` (the active grid). For any other initial data this
 * action does nothing.
 */
struct ReceiveNumericInitialData {
  using inbox_tags =
      tmpl::list<importers::Tags::VolumeData<NumericInitialData::all_vars>>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box, tuples::TaggedTuple<InboxTags...>& inboxes,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& array_index, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const auto* const initial_data = dynamic_cast<const NumericInitialData*>(
        &db::get<evolution::initial_data::Tags::InitialData>(box));
    if (initial_data == nullptr) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    auto& inbox =
        tuples::get<importers::Tags::VolumeData<NumericInitialData::all_vars>>(
            inboxes);
    const size_t volume_data_id = initial_data->volume_data_id();
    if (inbox.find(volume_data_id) == inbox.end()) {
      return {Parallel::AlgorithmExecution::Retry, std::nullopt};
    }
    auto numeric_data = std::move(inbox.extract(volume_data_id).mapped());

    using variables_tag = typename System::variables_tag;
    const size_t number_of_points =
        db::get<variables_tag>(box).number_of_grid_points();
    tmpl::for_each<NumericInitialData::all_vars>(
        [&numeric_data, &number_of_points,
         &array_index]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          for (const auto& component : get<Tag>(numeric_data)) {
            if (component.size() != number_of_points) {
              ERROR("The numeric initial data for "
                    << db::tag_name<Tag>() << " on element " << array_index
                    << " have " << component.size()
                    << " points, but the active grid has " << number_of_points
                    << " points.");
            }
          }
        });
    db::mutate<variables_tag>(
        [&numeric_data, &number_of_points](
            const gsl::not_null<typename variables_tag::type*> vars) {
          vars->initialize(number_of_points, 0.0);
          tmpl::for_each<NumericInitialData::all_vars>(
              [&numeric_data, &vars]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
                get<Tag>(*vars) = std::move(get<Tag>(numeric_data));
              });
        },
        make_not_null(&box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief On elements using finite differences, check that the options the
 * DG-FD coupling requires are set.
 *
 * \details The gradients that finite-difference elements send to their DG
 * neighbors (`ComputeFiniteDifferenceGradients`) require the volume to be on
 * the algebraic-constraint surface, which
 * `Ccz4::fd::Tags::ConstrainedEvolution` enforces at the start of each
 * finite-difference right-hand side, and the DG elements always evolve the
 * lapse and shift
 * (`Ccz4::fd::Tags::EvolveLapseAndShift`). It is an `ERROR` if either option
 * is `false` on an element whose active grid is the subcell grid. Elements
 * using DG do not depend on these options. The active grid is fixed at
 * initialization (there is no troubled-cell indicator), so the check is done
 * once, after `evolution::dg::subcell::Actions::SetSubcellGrid`.
 */
struct CheckFiniteDifferenceOptions {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    static_assert(evolution::dg::using_subcell_v<Metavariables>,
                  "CheckFiniteDifferenceOptions is only used with DG-subcell.");
    if (db::get<evolution::dg::subcell::Tags::ActiveGrid>(box) ==
        evolution::dg::subcell::ActiveGrid::Subcell) {
      const auto& element_id = db::get<domain::Tags::Element<3>>(box).id();
      if (not db::get<::Ccz4::fd::Tags::ConstrainedEvolution>(box)) {
        ERROR("Element " << element_id
                         << " uses finite differences, which in the CCZ4 "
                            "gradient-projection DG-FD scheme require "
                            "ConstrainedEvolution: true.");
      }
      if (not db::get<::Ccz4::fd::Tags::EvolveLapseAndShift>(box)) {
        ERROR("Element " << element_id
                         << " uses finite differences, which in the CCZ4 "
                            "gradient-projection DG-FD scheme require "
                            "EvolveLapseAndShift: true (the DG elements always "
                            "evolve the lapse and shift).");
      }
    }
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};
}  // namespace Actions
}  // namespace Ccz4::GradientProjection
