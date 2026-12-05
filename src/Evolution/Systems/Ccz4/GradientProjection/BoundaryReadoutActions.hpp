// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>
#include <utility>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Protocols/Mutator.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/Tags.hpp"
#include "Domain/Creators/Tags/ExternalBoundaryConditions.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/BoundaryCorrection.hpp"
#include "Evolution/BoundaryCorrectionTags.hpp"
#include "Evolution/DgSubcell/ActiveGrid.hpp"
#include "Evolution/DgSubcell/Tags/ActiveGrid.hpp"
#include "Evolution/DiscontinuousGalerkin/UsingSubcell.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadouts.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/ConstraintRadiationPreserving.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Formulation.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Tags/Formulation.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "ParallelAlgorithms/Initialization/MutateAssign.hpp"
#include "Time/History.hpp"
#include "Time/Tags/HistoryEvolvedVariables.hpp"
#include "Time/Tags/TimeStepId.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
template <size_t Dim>
class ElementId;
namespace Parallel {
template <typename Metavariables>
class GlobalCache;
}  // namespace Parallel
namespace tuples {
template <typename... Tags>
class TaggedTuple;
}  // namespace tuples
/// \endcond

namespace Ccz4::GradientProjection {
/*!
 * \brief The time-stepped groups of the CCZ4 gradient-projection scheme: the
 * evolved volume `Variables` and the boundary readouts
 * `Tags::BoundaryReadouts`.
 *
 * \details Used as the system of the time-stepper actions
 * (`RecordTimeStepperData`, `UpdateU`, `CleanHistory` and the self-start
 * procedure) so that both groups are recorded, advanced, cleaned and
 * self-started with the same `TimeStepId` and substeps. The boundary readouts
 * have no points on elements without a boundary-readout face. The volume
 * `Variables` remain `System::variables_tag` for the spatial discretization
 * and its communication.
 */
struct SystemWithBoundaryReadouts {
  using variables_tag =
      tmpl::list<::Ccz4::fd::System::variables_tag, Tags::BoundaryReadouts>;
  static constexpr bool has_primitive_and_conservative_vars = false;
};

/*!
 * \brief Error unless the element's discretization supports the
 * constraint-radiation-preserving boundary condition: the boundary
 * correction must be `BoundaryCorrections::UpwindGradientProjection` with the
 * `Upwind` external correction, the formulation strong and the
 * grid-to-inertial map the identity.
 */
void check_boundary_readout_discretization(
    const evolution::BoundaryCorrection& boundary_correction,
    ::dg::Formulation formulation,
    const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>&
        grid_to_inertial_map,
    const ElementId<3>& element_id);

/*!
 * \brief The face state of the volume variables on the boundary-readout face
 * with the gradients recomputed from the volume potentials,
 * \f$q_i=D_iu\f$ (see `potential_gradients`).
 */
BoundaryFaceState initial_boundary_face_state(
    const BoundaryFaceState& volume_variables, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const BoundaryReadoutFace& face);

namespace Actions {
/*!
 * \brief Identify the boundary-readout face of the element and allocate the
 * boundary readouts, their time derivatives and history, and the exterior
 * state.
 *
 * \details The boundary-readout face is the external face whose boundary
 * condition is `BoundaryConditions::ConstraintRadiationPreserving`; it is an
 * `ERROR` if there are several. On an element with such a face it is an
 * `ERROR` if the element uses finite differences, if the discretization is
 * unsupported (`check_boundary_readout_discretization`), or if the face is
 * not a supported round spherical-harmonic face
 * (`make_boundary_readout_face`). The readouts, their time derivatives and
 * the exterior state have the face's points there and none on all other
 * elements. The readout history has the integration order of the history of
 * the volume variables, so the two groups start (and self-start) together.
 * The readout values are set by `Actions::SetInitialBoundaryReadouts`.
 */
struct InitializeBoundaryReadouts {
  using const_global_cache_tags =
      tmpl::list<domain::Tags::ExternalBoundaryConditions<3>,
                 evolution::Tags::BoundaryCorrection>;
  using simple_tags =
      tmpl::list<Tags::BoundaryReadoutFace, Tags::BoundaryReadouts,
                 db::add_tag_prefix<::Tags::dt, Tags::BoundaryReadouts>,
                 ::Tags::HistoryEvolvedVariables<Tags::BoundaryReadouts>,
                 Tags::BoundaryExteriorState,
                 Tags::BoundaryExteriorStateTimeStepId>;
  using compute_tags = tmpl::list<>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const Element<3>& element = db::get<domain::Tags::Element<3>>(box);
    std::optional<Direction<3>> face_direction{};
    if (not element.external_boundaries().empty()) {
      const auto& boundary_conditions =
          db::get<domain::Tags::ExternalBoundaryConditions<3>>(box).at(
              element.id().block_id());
      for (const Direction<3>& direction : element.external_boundaries()) {
        const auto* const condition = dynamic_cast<
            const BoundaryConditions::ConstraintRadiationPreserving*>(
            boundary_conditions.at(direction).get());
        if (condition == nullptr) {
          continue;
        }
        if (face_direction.has_value()) {
          ERROR("Element "
                << element.id()
                << " has the constraint-radiation-preserving boundary "
                   "condition on more than one face ("
                << *face_direction << " and " << direction
                << "); it is supported only on the upper radial face of a "
                   "spherical-harmonic shell.");
        }
        face_direction = direction;
      }
    }
    std::optional<BoundaryReadoutFace> face{};
    if (face_direction.has_value()) {
      if constexpr (evolution::dg::using_subcell_v<Metavariables>) {
        if (db::get<evolution::dg::subcell::Tags::ActiveGrid>(box) ==
            evolution::dg::subcell::ActiveGrid::Subcell) {
          ERROR("Element "
                << element.id()
                << " uses finite differences, which do not support the "
                   "constraint-radiation-preserving boundary condition in "
                   "direction "
                << *face_direction
                << ". The element must use DG (list its block in "
                   "OnlyDgBlocksAndGroups).");
        }
      }
      check_boundary_readout_discretization(
          db::get<evolution::Tags::BoundaryCorrection>(box),
          db::get<::dg::Tags::Formulation>(box),
          db::get<domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                              Frame::Inertial>>(
              box),
          element.id());
      face = make_boundary_readout_face(
          *face_direction, db::get<domain::Tags::Mesh<3>>(box),
          db::get<domain::Tags::Coordinates<3, Frame::Inertial>>(box),
          db::get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                                Frame::Inertial>>(box),
          element.id());
    }
    const size_t number_of_points =
        face.has_value() ? face->number_of_points() : 0;
    const size_t integration_order =
        db::get<
            ::Tags::HistoryEvolvedVariables<::Ccz4::fd::System::variables_tag>>(
            box)
            .integration_order();
    ::Initialization::mutate_assign<simple_tags>(
        make_not_null(&box), std::move(face),
        BoundaryReadoutValues{number_of_points},
        BoundaryReadoutTimeDerivatives{number_of_points},
        TimeSteppers::History<BoundaryReadoutValues>{integration_order},
        BoundaryFaceState{number_of_points}, std::optional<TimeStepId>{});
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};

/*!
 * \brief Set the boundary readouts \f$z=WY\f$ from the numerical face state
 * (see `initialize_boundary_readouts`), with the gradients recomputed from
 * the volume potentials (`initial_boundary_face_state`).
 *
 * \details Placed after the initial data, perturbations and constraint
 * enforcement and before the time-stepper self-start. Does nothing on
 * elements without a boundary-readout face.
 */
struct SetInitialBoundaryReadouts {
  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ArrayIndex, typename ActionList,
            typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ArrayIndex& /*array_index*/, ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    const auto& face = db::get<Tags::BoundaryReadoutFace>(box);
    if (not face.has_value()) {
      return {Parallel::AlgorithmExecution::Continue, std::nullopt};
    }
    db::mutate<Tags::BoundaryReadouts>(
        [&face](const gsl::not_null<BoundaryReadoutValues*> readouts,
                const BoundaryFaceState& volume_variables, const Mesh<3>& mesh,
                const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                                      Frame::Inertial>& inverse_jacobian) {
          initialize_boundary_readouts(
              readouts,
              initial_boundary_face_state(volume_variables, mesh,
                                          inverse_jacobian, *face),
              *face, ::Ccz4::fd::System::f);
        },
        make_not_null(&box), db::get<::Ccz4::fd::System::variables_tag>(box),
        db::get<domain::Tags::Mesh<3>>(box),
        db::get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                              Frame::Inertial>>(box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }
};
}  // namespace Actions

/*!
 * \brief Prepare the boundary-readout face for a right-hand side: project
 * the readouts in place (`filter_boundary_readouts`) and form the exterior
 * state (`boundary_exterior_state`) from the interior face values of the
 * evolved variables.
 *
 * \details Runs after `ComputeVolumeTargets`, which recomputes the gradients
 * and filters the velocities, so the interior trace is the one the boundary
 * correction packages. The projected readouts are the state recorded in the
 * time-stepper history; the next right-hand side projects its input again.
 * Records the `TimeStepId` of the exterior state. Does nothing on elements
 * without a boundary-readout face.
 */
struct PrepareBoundaryReadouts : tt::ConformsTo<db::protocols::Mutator> {
  using return_tags =
      tmpl::list<Tags::BoundaryReadouts, Tags::BoundaryExteriorState,
                 Tags::BoundaryExteriorStateTimeStepId>;
  using argument_tags =
      tmpl::list<Tags::BoundaryReadoutFace, ::Ccz4::fd::System::variables_tag,
                 domain::Tags::Mesh<3>, ::Tags::TimeStepId>;

  static void apply(
      gsl::not_null<BoundaryReadoutValues*> readouts,
      gsl::not_null<BoundaryFaceState*> exterior_state,
      gsl::not_null<std::optional<TimeStepId>*> exterior_state_time_step_id,
      const std::optional<BoundaryReadoutFace>& face,
      const BoundaryFaceState& evolved_variables, const Mesh<3>& mesh,
      const TimeStepId& time_step_id);
};

/*!
 * \brief Compute the time derivatives of the boundary readouts from the
 * finalized (fitted) potential rates, see
 * `boundary_readout_time_derivatives`.
 *
 * \details Runs after `FinalizeTimeDerivative`, when every lift has
 * contributed to the fit. Only the readout time derivatives are written. It
 * is an `ERROR` if the exterior state was not prepared for the current
 * `TimeStepId`. On elements without a boundary-readout face the time
 * derivatives have no points.
 */
struct ComputeBoundaryReadoutTimeDerivative
    : tt::ConformsTo<db::protocols::Mutator> {
  using dt_variables_tag =
      db::add_tag_prefix<::Tags::dt, ::Ccz4::fd::System::variables_tag>;
  using return_tags =
      tmpl::list<db::add_tag_prefix<::Tags::dt, Tags::BoundaryReadouts>>;
  using argument_tags =
      tmpl::list<Tags::BoundaryReadoutFace, Tags::BoundaryExteriorState,
                 Tags::BoundaryExteriorStateTimeStepId, ::Tags::TimeStepId,
                 dt_variables_tag, domain::Tags::Mesh<3>, ::Ccz4::Tags::Kappa1,
                 ::Ccz4::Tags::Kappa2, ::Ccz4::Tags::Kappa3,
                 ::Ccz4::Tags::Eta<DataVector>, ::Ccz4::Tags::K0<DataVector>>;

  static void apply(
      gsl::not_null<BoundaryReadoutTimeDerivatives*> dt_readouts,
      const std::optional<BoundaryReadoutFace>& face,
      const BoundaryFaceState& exterior_state,
      const std::optional<TimeStepId>& exterior_state_time_step_id,
      const TimeStepId& time_step_id,
      const typename dt_variables_tag::type& dt_evolved_variables,
      const Mesh<3>& mesh, const Scalar<DataVector>& kappa_1,
      const Scalar<DataVector>& kappa_2, double kappa_3,
      const Scalar<DataVector>& eta, const Scalar<DataVector>& k_0);
};
}  // namespace Ccz4::GradientProjection
