// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Protocols/Mutator.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Domain/CoordinateMaps/Tags.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/Tags.hpp"
#include "Domain/Tags.hpp"
#include "Domain/TagsTimeDependent.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/StageGeometry.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
template <size_t Dim>
class Element;
template <size_t Dim, typename TargetFrame>
class ElementMap;
template <size_t Dim>
class Mesh;
namespace domain {
template <typename SourceFrame, typename TargetFrame, size_t Dim>
class CoordinateMapBase;
}  // namespace domain
/// \endcond

namespace Ccz4::GradientProjection {
/*!
 * \brief The derived inputs of the production second-order CCZ4 kernel
 * `Ccz4::fd::detail::apply`; the physical fields and the derivatives
 * \f$D_kK\f$, \f$D_k\Theta\f$, \f$D_k\hat\Gamma\f$, \f$D_kb\f$ are passed to
 * the kernel directly.
 *
 * \details From \f$H\f$, the physical \f$\phi,\alpha\f$, the element-local
 * gradients \f$q_i=D_iu\f$, the ordinary derivatives \f$D_ia\f$ of the nodal
 * \f$a\f$ and \f$D_iq_j\f$:
 * \f{align*}{
 * \mathrm{FieldA}_i&=q_{\alpha,i}/\alpha,&
 * \mathrm{FieldB}_i{}^j&=q_{\beta,i}{}^j,&
 * \mathrm{FieldD}_{ijk}&=\tfrac12(\mathcal T_Hq_{H,i})_{jk},&
 * \mathrm{FieldP}_i&=q_{\phi,i}/\phi,
 * \f}
 * and, symmetrized over the two derivative indices as the kernel expects,
 * \f{align*}{
 * \partial_{(i}\mathrm{FieldA}_{j)}&=D_{(i}q_{\alpha,j)}/\alpha
 *   -q_{\alpha,i}q_{\alpha,j}/\alpha^2,\qquad
 * \partial_{(i}\mathrm{FieldB}_{j)}{}^k=D_{(i}B_{j)}{}^k,\\
 * \partial_{(i}\mathrm{FieldD}_{j)kl}&=\tfrac12\left(\mathcal T_H
 *   D_{(i}q_{H,j)}+\mathcal S_H[q_{H,i},q_{H,j}]\right)_{kl},\qquad
 * \partial_{(i}\mathrm{FieldP}_{j)}=D_{(i}q_{\phi,j)}/\phi
 *   -q_{\phi,i}q_{\phi,j}/\phi^2,\\
 * \partial_k\tilde A&=\tfrac12\left(\mathcal T_HD_ka
 *   +\mathcal S_H[q_{H,k},a]\right).
 * \f}
 * `field_b` does not own its data: it references the gradients \f$q\f$.
 */
struct KernelInputs {
  tnsr::i<DataVector, 3> field_a;
  tnsr::iJ<DataVector, 3> field_b;
  tnsr::ijj<DataVector, 3> field_d;
  tnsr::i<DataVector, 3> field_p;
  tnsr::ii<DataVector, 3> d_field_a;
  tnsr::iiJ<DataVector, 3> d_field_b;
  tnsr::iijj<DataVector, 3> d_field_d;
  tnsr::ii<DataVector, 3> d_field_p;
  tnsr::ijj<DataVector, 3> d_a_tilde;
};

/// Compute the `KernelInputs`, see its documentation.
KernelInputs kernel_inputs(const PotentialFields& u,
                           const Tags::TransformedATilde::type& a,
                           const Tags::PotentialGradients::type& q,
                           const DerivTransformedATilde::type& d_a,
                           const DerivPotentialGradients::type& d_q);

/// `kernel_inputs` with the `log_metric_charts` of `u` already computed.
KernelInputs kernel_inputs(const PotentialFields& u,
                           const std::vector<LogMetricChart>& charts,
                           const Tags::TransformedATilde::type& a,
                           const Tags::PotentialGradients::type& q,
                           const DerivTransformedATilde::type& d_a,
                           const DerivPotentialGradients::type& d_q);

/// The physical rates of the production kernel.
struct KernelRates {
  tnsr::ii<DataVector, 3> conformal_metric;
  Scalar<DataVector> conformal_factor;
  tnsr::ii<DataVector, 3> a_tilde;
  Scalar<DataVector> trace_extrinsic_curvature;
  Scalar<DataVector> theta;
  tnsr::I<DataVector, 3> gamma_hat;
  Scalar<DataVector> lapse;
  tnsr::I<DataVector, 3> shift;
  tnsr::I<DataVector, 3> b;
};

/*!
 * \brief Evaluate the production second-order CCZ4 kernel
 * `Ccz4::fd::detail::apply` on the physical fields (passed by reference),
 * `KernelInputs` and the derivatives of \f$K,\Theta,\hat\Gamma,b\f$, with
 * \f$c=1\f$, cleaning speed 1, no algebraic relaxation, the Gamma-driver
 * parameter \f$f\f$, a non-shifting Gamma driver and evolved lapse and shift.
 *
 * \details The scheme uses only the \f$\tilde A,K,\Theta,\hat\Gamma,b\f$ rates;
 * the potential rates of the kernel equal the original potential right-hand
 * side \f$R\f$ at \f$K_0=0\f$ and are returned for verification.
 */
KernelRates kernel_rates(const KernelInputs& inputs,
                         const tnsr::ii<DataVector, 3>& conformal_metric,
                         const tnsr::ii<DataVector, 3>& a_tilde,
                         const PotentialFields& u, const VelocityFields& w,
                         const VelocityDerivatives& d_w,
                         const Scalar<DataVector>& kappa_1,
                         const Scalar<DataVector>& kappa_2, double kappa_3,
                         const Scalar<DataVector>& eta,
                         const Scalar<DataVector>& k_0, double f);

/*!
 * \brief The volume targets \f$(w_t^{\rm vol},q_{i,t}^{\rm vol})\f$ and the
 * original potential right-hand side \f$R\f$ (`potential_rhs`), for the
 * Gamma-driver parameter \f$f\f$.
 *
 * \details The production kernel is evaluated by `kernel_rates` on the
 * physical fields. Its physical \f$\tilde A_t\f$ is converted to the chart rate
 * \f$a_t=2\mathcal T_H^{-1}\tilde A_t-\mathcal T_H^{-1}
 * \mathcal S_H[R_H,a]\f$; its \f$K,\Theta,\hat\Gamma,b\f$ rates are the chart
 * rates, to which the continuum-zero ordering term
 * \f$\Delta\hat\Gamma_t^k=\Delta b_t^k=\frac16g^{ki}(D_iB_j{}^j-D_jB_i{}^j)\f$
 * with raw (unsymmetrized) \f$D_iB_j{}^k=D_iq_{\beta,j}{}^k\f$ is added. The
 * gradient targets are \f$q_{i,t}^{\rm vol}=R_uq_i+R(u,D_iw,D_iq)\f$, i.e.
 * \f$R_uq_i+LD_iw+\sum_jE_jD_iq_j\f$, and `dt_u` is set to \f$R(u,w,q)\f$.
 *
 * With a mesh velocity \f$v^i\f$ the targets are grid-time rates: each
 * receives its transport once, in the chart variables,
 * \f$U\mathrel{+}=v^iq_i\f$, \f$W\mathrel{+}=v^iD_iw\f$ and
 * \f$Q_i\mathrel{+}=v^jD_jq_i\f$ (the derivative index of \f$D_jq_i\f$ is
 * the transport index, independent of the curl ordering above). The
 * physical shift in the sources is unchanged.
 */
void volume_targets(
    gsl::not_null<Tags::VelocityTarget::type*> dt_w,
    gsl::not_null<Tags::GradientTarget::type*> dt_q,
    gsl::not_null<Tags::PotentialRateTarget::type*> dt_u,
    const tnsr::ii<DataVector, 3>& conformal_metric,
    const tnsr::ii<DataVector, 3>& a_tilde, const PotentialFields& u,
    const VelocityFields& w, const Tags::PotentialGradients::type& q,
    const VelocityDerivatives& d_w, const DerivPotentialGradients::type& d_q,
    const Scalar<DataVector>& kappa_1, const Scalar<DataVector>& kappa_2,
    double kappa_3, const Scalar<DataVector>& eta,
    const Scalar<DataVector>& k_0, double f,
    const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity = std::nullopt);

/// `volume_targets` with the `log_metric_charts` of `u` already computed.
void volume_targets(
    gsl::not_null<Tags::VelocityTarget::type*> dt_w,
    gsl::not_null<Tags::GradientTarget::type*> dt_q,
    gsl::not_null<Tags::PotentialRateTarget::type*> dt_u,
    const tnsr::ii<DataVector, 3>& conformal_metric,
    const tnsr::ii<DataVector, 3>& a_tilde, const PotentialFields& u,
    const std::vector<LogMetricChart>& charts, const VelocityFields& w,
    const Tags::PotentialGradients::type& q, const VelocityDerivatives& d_w,
    const DerivPotentialGradients::type& d_q, const Scalar<DataVector>& kappa_1,
    const Scalar<DataVector>& kappa_2, double kappa_3,
    const Scalar<DataVector>& eta, const Scalar<DataVector>& k_0, double f,
    const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity = std::nullopt);

/*!
 * \brief The volume evaluation of a right-hand side, run before
 * `evolution::dg::Actions::ComputeTimeDerivative` (and also the
 * `compute_volume_time_derivative_terms` of
 * `Ccz4::GradientProjection::System`, which has no generic volume terms).
 *
 * \details First `Tags::StageGeometry` is updated from the domain quantities
 * at the stage time (see `StageGeometry::update`). Then, from the physical
 * fields:
 * 1. the local nodal \f$H\f$ and \f$a\f$ are constructed (`local_chart_fields`,
 *    an `ERROR` off the algebraic-constraint surface) into
 *    `Tags::StepChartFields`, and the charts of \f$H\f$ from the same
 *    eigendecompositions into `Tags::StepCharts`, which
 *    `FinalizeTimeDerivative` reuses;
 * 2. the stored gradients are overwritten by
 *    \f$q_i=(D_iH,D_i\phi,D_i\alpha,D_i\beta)\f$ with the ordinary
 *    element-local derivative \f$D_i\f$ of the current geometry;
 * 3. the state is filtered in place by `filter_state` at the gain
 *    `Tags::TopShellFilterGain` with the filters of
 *    `StageGeometry::filter_operators`: the velocities at fixed potentials and
 *    gradients on tensor-product elements (nothing at gain 1), and on
 *    spherical-harmonic shells also the angular projection of the potentials,
 *    which updates the chart fields, charts and gradients of 1 and 2; on a
 *    rotating shell the vector and rank-two groups are filtered in the grid
 *    axes of `StageGeometry::shell_rotation`;
 * 4. \f$D_ia\f$, \f$D_iK\f$, \f$D_i\Theta\f$, \f$D_i\hat\Gamma\f$, \f$D_ib\f$
 *    and \f$D_iq_j\f$ are computed, the physical fields being differentiated
 *    in place through non-owning views;
 * 5. `Tags::RhsTargets` is set to the volume targets of `volume_targets` (the
 *    potential slot to \f$R\f$, plus the transport by the mesh velocity of a
 *    moving mesh) for the Gamma-driver parameter `Ccz4::fd::System::f`;
 * 6. all time derivatives of the evolved variables are zeroed: the physical
 *    rates are computed only by `FinalizeTimeDerivative`, and the gradients are
 *    not evolved.
 *
 * The filter is the only modification of the physical fields: the state it
 * leaves is the one the right-hand side is evaluated at and the time stepper
 * records, so this is the end-of-step filter of the scheme applied before the
 * next right-hand side. It is an `ERROR` if \f$K_0\neq0\f$:
 * the potential right-hand side \f$R_\alpha\f$ (and so the lapse rate recovered
 * by `FinalizeTimeDerivative`) omits \f$K_0\f$, so the scheme supports only
 * \f$K_0=0\f$.
 */
struct ComputeVolumeTargets : tt::ConformsTo<db::protocols::Mutator> {
  static_assert(
      not ::Ccz4::fd::System::shifting_shift,
      "CCZ4 GradientProjection requires shifting_shift=false. Its fitted "
      "shift damping assumes dt(beta^i)=f*b^i; revisit the damping repair "
      "and characteristic operator before changing the gauge.");
  using variables_tag =
      ::Tags::Variables<::Ccz4::fd::System::physical_and_gradient_tags>;
  using dt_variables_tag = db::add_tag_prefix<::Tags::dt, variables_tag>;

  /// The generic DG action allocates no volume temporaries.
  using temporary_tags = tmpl::list<>;
  using return_tags =
      tmpl::list<variables_tag, dt_variables_tag, Tags::RhsTargets,
                 Tags::StepChartFields, Tags::StepCharts, Tags::StageGeometry>;
  using argument_tags = tmpl::list<
      domain::Tags::Mesh<3>,
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Inertial>,
      ::Ccz4::Tags::Kappa1, ::Ccz4::Tags::Kappa2, ::Ccz4::Tags::Kappa3,
      ::Ccz4::Tags::Eta<DataVector>, ::Ccz4::Tags::K0<DataVector>,
      Tags::LocalOperators, Tags::TopShellFilterGain,
      domain::CoordinateMaps::Tags::CoordinateMap<3, Frame::Grid,
                                                  Frame::Inertial>,
      domain::Tags::Coordinates<3, Frame::Grid>, ::Tags::Time,
      domain::Tags::FunctionsOfTime, domain::Tags::MeshVelocity<3>,
      domain::Tags::InverseJacobian<3, Frame::Grid, Frame::Inertial>,
      domain::Tags::DetInvJacobian<Frame::ElementLogical, Frame::Inertial>,
      domain::Tags::Element<3>, domain::Tags::ElementMap<3, Frame::Grid>>;
  using const_global_cache_tags = tmpl::list<Tags::TopShellFilterGain>;

  /// Update the stage geometry and evaluate the volume terms.
  static void apply(
      gsl::not_null<typename variables_tag::type*> evolved_variables,
      gsl::not_null<typename dt_variables_tag::type*> dt_evolved_variables,
      gsl::not_null<typename Tags::RhsTargets::type*> targets,
      gsl::not_null<typename Tags::StepChartFields::type*> chart_fields,
      gsl::not_null<std::vector<LogMetricChart>*> charts,
      gsl::not_null<StageGeometry*> stage_geometry, const Mesh<3>& mesh,
      const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                            Frame::Inertial>& inverse_jacobian,
      const Scalar<DataVector>& kappa_1, const Scalar<DataVector>& kappa_2,
      double kappa_3, const Scalar<DataVector>& eta,
      const Scalar<DataVector>& k_0, const LocalOperators& local_operators,
      double top_shell_filter_gain,
      const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>&
          grid_to_inertial_map,
      const tnsr::I<DataVector, 3, Frame::Grid>& grid_coordinates, double time,
      const domain::FunctionsOfTimeMap& functions_of_time,
      const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity,
      const InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>&
          grid_to_inertial_inverse_jacobian,
      const Scalar<DataVector>& det_inverse_jacobian, const Element<3>& element,
      const ElementMap<3, Frame::Grid>& element_map);

  /// Evaluate the volume terms with the given stage geometry (static by
  /// default).
  static void apply(
      gsl::not_null<typename variables_tag::type*> evolved_variables,
      gsl::not_null<typename dt_variables_tag::type*> dt_evolved_variables,
      gsl::not_null<typename Tags::RhsTargets::type*> targets,
      gsl::not_null<typename Tags::StepChartFields::type*> chart_fields,
      gsl::not_null<std::vector<LogMetricChart>*> charts, const Mesh<3>& mesh,
      const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                            Frame::Inertial>& inverse_jacobian,
      const Scalar<DataVector>& kappa_1, const Scalar<DataVector>& kappa_2,
      double kappa_3, const Scalar<DataVector>& eta,
      const Scalar<DataVector>& k_0, const LocalOperators& local_operators,
      double top_shell_filter_gain, const StageGeometry& stage_geometry = {});

  /// The static-mesh `apply` with the chart fields and charts in local
  /// buffers.
  static void apply(
      gsl::not_null<typename variables_tag::type*> evolved_variables,
      gsl::not_null<typename dt_variables_tag::type*> dt_evolved_variables,
      gsl::not_null<typename Tags::RhsTargets::type*> targets,
      const Mesh<3>& mesh,
      const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                            Frame::Inertial>& inverse_jacobian,
      const Scalar<DataVector>& kappa_1, const Scalar<DataVector>& kappa_2,
      double kappa_3, const Scalar<DataVector>& eta,
      const Scalar<DataVector>& k_0, const LocalOperators& local_operators,
      double top_shell_filter_gain);
};
}  // namespace Ccz4::GradientProjection
