// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/IndexType.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Evolution/ComputeTags.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/StageGeometry.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Tags/OptionsGroup.hpp"
#include "Options/Auto.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Utilities/TMPL.hpp"

/// Option tags of the CCZ4 gradient-projection scheme.
namespace Ccz4::GradientProjection::OptionTags {
/// \brief The gain of the top-shell filter of the velocities, see
/// `Ccz4::GradientProjection::Tags::TopShellFilterGain`.
struct TopShellFilterGain {
  using type = double;
  static constexpr Options::String help = {
      "The factor multiplying the highest tensor modal shell of the potential "
      "rates and of GammaHat - b on DG elements before every right-hand side "
      "(at fixed potentials and gradients): 1 leaves the state unfiltered, 0 "
      "removes the shell. On spherical-harmonic shells it multiplies the "
      "highest radial degree within the retained angular space instead, and "
      "1 still removes the angular content outside that space (see "
      "ShellAngularModesToKill); there the potentials are also projected "
      "onto the retained angular space at every gain."};
  static type lower_bound() { return 0.0; }
  static type upper_bound() { return 1.0; }
  using group = ::dg::OptionTags::DiscontinuousGalerkinGroup;
};

/// \brief The number of angular bands removed by the velocity filter on
/// spherical-harmonic shells, see
/// `Ccz4::GradientProjection::Tags::ShellAngularModesToKill`.
struct ShellAngularModesToKill {
  using type = size_t;
  static constexpr Options::String help = {
      "The number of top angular bands removed by the velocity filter and the "
      "angular projection of the potentials on spherical-harmonic shells: the "
      "retained angular space is the range of "
      "the native tensor spherical-harmonic filter with this many removed "
      "bands (0 still removes the tensor content of total degree above L). "
      "It must not exceed L on any shell element and is ignored on other "
      "elements."};
  using group = ::dg::OptionTags::DiscontinuousGalerkinGroup;
};

/// \brief The analytic solution the errors of the evolved fields are
/// measured against, see
/// `Ccz4::GradientProjection::Tags::AnalyticReference`.
struct AnalyticReference {
  struct FromInitialData {};
  using type =
      Options::Auto<std::unique_ptr<evolution::initial_data::InitialData>,
                    FromInitialData>;
  static constexpr Options::String help = {
      "The analytic solution the observed errors of the evolved fields are "
      "measured against. FromInitialData measures them against the initial "
      "data; the errors are then unavailable when the initial data are "
      "numeric."};
  using group = ::Ccz4::OptionTags::Ccz4Group;
};
}  // namespace Ccz4::GradientProjection::OptionTags

namespace Ccz4::GradientProjection::Tags {
/// A vector of `Size` chart components at each grid point.
template <size_t Size>
using ChartVector =
    Tensor<DataVector, Symmetry<1>,
           index_list<SpatialIndex<Size, UpLo::Up, Frame::NoFrame>>>;

/*!
 * \brief The logarithmic conformal metric \f$H=\frac12\log\tilde\gamma\f$ in
 * the basis of `stf_encode`.
 *
 * \details Constructed from the physical conformal metric, where it is
 * differentiated or packaged. It is not evolved: within a step it is kept only
 * from `ComputeVolumeTargets` to `FinalizeTimeDerivative`, see
 * `StepChartFields`.
 */
struct LogConformalMetric : db::SimpleTag {
  using type = ChartVector<5>;
};

/*!
 * \brief The transformed trace-free extrinsic curvature
 * \f$a=2\mathcal T_H^{-1}\tilde A\f$ in the basis of `stf_encode`.
 *
 * \details Constructed and kept like `LogConformalMetric`.
 */
struct TransformedATilde : db::SimpleTag {
  using type = ChartVector<5>;
};

/// The element-local gradients \f$q_i=D_iu\f$ stored after the physical
/// fields, see `Ccz4::fd::Tags::PotentialGradients`.
using PotentialGradients = ::Ccz4::fd::Tags::PotentialGradients;
static_assert(PotentialGradients::type::index_dim(1) == number_of_potentials,
              "The stored gradients must have one component per potential.");

/// \brief The target rate of the chart velocities \f$w\f$, ordered as in
/// `Ccz4::GradientProjection::VelocityIndex`.
struct VelocityTarget : db::SimpleTag {
  using type = ChartVector<number_of_velocities>;
};

/// \brief The target rates of the gradients \f$q_i\f$, `get(i, A)`.
struct GradientTarget : db::SimpleTag {
  using type = PotentialGradients::type;
};

/*!
 * \brief The potential-rate input, ordered as in
 * `Ccz4::GradientProjection::PotentialIndex`: the original potential
 * right-hand side \f$R\f$ plus the lifted internal value jumps, whose
 * mass-weighted mean prescribes the mean of the fitted potential rate.
 */
struct PotentialRateTarget : db::SimpleTag {
  using type = ChartVector<number_of_potentials>;
};

/*!
 * \brief The right-hand-side targets: the corrected velocity rates
 * \f$w_t^*\f$, gradient rates \f$q_{i,t}^*\f$ and the potential-rate input.
 *
 * \details This non-evolved buffer receives the volume targets and all lifted
 * boundary corrections (it is the system's `boundary_correction_target_tag`),
 * and lives from the volume evaluation to `FinalizeTimeDerivative`. It is not
 * part of the evolved state or the time-stepper history.
 */
using RhsTargets = ::Tags::Variables<
    tmpl::list<VelocityTarget, GradientTarget, PotentialRateTarget>>;

/*!
 * \brief The local chart fields \f$(H,a)\f$ of the current state.
 *
 * \details `ComputeVolumeTargets` computes them from the physical fields and
 * `FinalizeTimeDerivative` reuses them; the evolved variables do not change in
 * between. Like `RhsTargets`, this buffer is not part of the evolved state or
 * the time-stepper history.
 */
using StepChartFields =
    ::Tags::Variables<tmpl::list<LogConformalMetric, TransformedATilde>>;

/// \brief The `LogMetricChart` of \f$H\f$ at each grid point of the current
/// state, kept like `StepChartFields`.
struct StepCharts : db::SimpleTag {
  using type = std::vector<LogMetricChart>;
};

/// \brief The chart velocities \f$w\f$ packaged on a face.
struct PackagedVelocities : db::SimpleTag {
  using type = ChartVector<number_of_velocities>;
};

/// \brief The gradients \f$q_i\f$ packaged on a face.
struct PackagedGradients : db::SimpleTag {
  using type = PotentialGradients::type;
};

/// \brief The chart potentials \f$u\f$ packaged on a face.
struct PackagedPotentials : db::SimpleTag {
  using type = ChartVector<number_of_potentials>;
};

/// \brief The signed normal mesh velocity \f$v_n=v^in_i\f$ with the packaging
/// side's outward unit normal packaged on a face (zero on a static mesh).
struct PackagedNormalDotMeshVelocity : db::SimpleTag {
  using type = Scalar<DataVector>;
};

/// \brief The per-element fit and filter operators of the reference (grid)
/// geometry, see `Ccz4::GradientProjection::LocalOperators` and
/// `Ccz4::GradientProjection::StageGeometry`. On a static mesh the grid and
/// inertial geometries coincide.
struct LocalOperators : db::SimpleTag {
  using type = ::Ccz4::GradientProjection::LocalOperators;
};

/*!
 * \brief The geometry of the current right-hand side, see
 * `Ccz4::GradientProjection::StageGeometry`.
 *
 * \details `ComputeVolumeTargets` updates it from the domain quantities at the
 * stage time and `FinalizeTimeDerivative` reuses it, so the current-geometry
 * operators are built at most once per right-hand side. It keeps only the
 * operators of the last update; it is not part of the evolved state or the
 * time-stepper history.
 */
struct StageGeometry : db::SimpleTag {
  using type = ::Ccz4::GradientProjection::StageGeometry;
};

/// \brief The gain \f$g\f$ of the filter \f$F=\Pi+g(I-\Pi)\f$ on the
/// highest tensor modal shell, see
/// `Ccz4::GradientProjection::LocalOperators::apply_filter` and
/// `Ccz4::GradientProjection::filter_velocities`; on spherical-harmonic
/// shells the radial gain of the shell velocity filter, see
/// `Ccz4::GradientProjection::LocalOperators::apply_shell_filter`.
struct TopShellFilterGain : db::SimpleTag {
  using type = double;
  using option_tags = tmpl::list<OptionTags::TopShellFilterGain>;
  static constexpr bool pass_metavariables = false;
  static type create_from_options(const type gain) { return gain; }
};

/// \brief The number of angular bands removed by the velocity filter on
/// spherical-harmonic shells, see
/// `Ccz4::GradientProjection::ShellFilterAngularSpaces`.
struct ShellAngularModesToKill : db::SimpleTag {
  using type = size_t;
  using option_tags = tmpl::list<OptionTags::ShellAngularModesToKill>;
  static constexpr bool pass_metavariables = false;
  static type create_from_options(const type modes) { return modes; }
};

/// \brief The analytic solution the errors of the evolved fields are
/// measured against: `OptionTags::AnalyticReference` if set, else the initial
/// data.
struct AnalyticReference : db::SimpleTag {
  using type = std::unique_ptr<evolution::initial_data::InitialData>;
  using option_tags =
      tmpl::list<OptionTags::AnalyticReference,
                 evolution::initial_data::OptionTags::InitialData>;
  static constexpr bool pass_metavariables = false;
  static type create_from_options(const std::optional<type>& reference,
                                  const type& initial_data) {
    return (reference.has_value() ? *reference : initial_data)->get_clone();
  }
};

/*!
 * \brief Computes the analytic solution of the `AnalyticFieldsTagList` at the
 * observer coordinates from `Tags::AnalyticReference`.
 *
 * \details This is `evolution::Tags::AnalyticSolutionsCompute` evaluated on
 * `Tags::AnalyticReference` instead of the initial data; as there, a solution
 * that is not an analytic solution (numeric initial data) yields
 * `std::nullopt`.
 */
template <typename AnalyticFieldsTagList, bool UsingDgSubcell,
          typename InitialDataList>
struct AnalyticReferenceCompute
    : evolution::Tags::AnalyticSolutionsCompute<
          3, AnalyticFieldsTagList, UsingDgSubcell, InitialDataList> {
  using Base = evolution::Tags::AnalyticSolutionsCompute<
      3, AnalyticFieldsTagList, UsingDgSubcell, InitialDataList>;
  using base = typename Base::base;
  using return_type = typename Base::return_type;
  // The initial data are the first argument of `Base`.
  static_assert(std::is_same_v<tmpl::front<typename Base::argument_tags>,
                               evolution::initial_data::Tags::InitialData>);
  using argument_tags =
      tmpl::push_front<tmpl::pop_front<typename Base::argument_tags>,
                       AnalyticReference>;
};
}  // namespace Ccz4::GradientProjection::Tags
