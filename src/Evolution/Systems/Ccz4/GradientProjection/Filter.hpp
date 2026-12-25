// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "DataStructures/DataBox/Protocols/Mutator.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
template <size_t Dim>
class Mesh;
/// \endcond

namespace Ccz4::GradientProjection {
/*!
 * \brief Enforce the algebraic constraints (unit conformal-metric determinant
 * and \f$\tilde\gamma\f$-trace-free \f$\tilde A\f$) on the physical state.
 *
 * \details Used once at initialization, after any perturbation of the initial
 * data, and after every time step, so that each right-hand side starts on the
 * constraint surface.
 */
struct EnforceAlgebraicConstraints : tt::ConformsTo<db::protocols::Mutator> {
  using return_tags = tmpl::list<::Ccz4::Tags::ConformalMetric<DataVector, 3>,
                                 ::Ccz4::Tags::ATilde<DataVector, 3>>;
  using argument_tags = tmpl::list<>;

  static void apply(gsl::not_null<tnsr::ii<DataVector, 3>*> conformal_metric,
                    gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde);
};

/*!
 * \brief The top-shell filter of the chart velocities at fixed potentials and
 * gradients.
 *
 * \details With the potentials \f$u\f$, their stored gradients \f$q\f$ and
 * the charts of \f$H\f$ held fixed, the velocities
 * \f$w=(a,K,\Theta,\hat\Gamma,b)\f$ are replaced by the \f$w^+\f$ with
 *
 * \f{align*}{
 * R(u,w^+,q)&=F\,R(u,w,q),\\
 * \hat\Gamma^+-b^+&=F\,(\hat\Gamma-b),
 * \f}
 *
 * where \f$R\f$ is `potential_rhs` (the potential rates) and \f$F\f$ the
 * velocity filter at the gain \f$g\f$: on tensor-product elements
 * \f$F=\Pi+g(I-\Pi)\f$ (`LocalOperators::apply_filter`) applied to each of
 * these 13 fields over the element, on spherical-harmonic shells the grouped
 * tensor filter `LocalOperators::apply_shell_filter` (the separable or the
 * general evaluation, dispatched on the mass separability) of the 13
 * fields. Since \f$R\f$ is
 * linear in \f$w\f$ with no constant term at fixed \f$u\f$,
 * \f$w^+=P\left(F\,R(u,w,q)-R(u,0,q)\right)\f$ with \f$P\f$ the
 * `apply_rhs_inverse`, plus the filtered \f$\hat\Gamma-b\f$ on
 * \f$\hat\Gamma\f$. The local \f$a\f$ and the physical \f$\tilde A=\frac12
 * \mathcal T_Ha\f$ (which stays \f$\tilde\gamma\f$-trace-free),
 * \f$K\f$, \f$\Theta\f$, \f$\hat\Gamma\f$ and \f$b\f$ are overwritten in
 * place; nothing else changes. In the linearization about unit Minkowski,
 * \f$R=Lw+\sum_iE_iq_i\f$ with constant \f$L\f$ and \f$E_i\f$, this is
 * \f$w^+=Fw+P\sum_iE_i(F-I)q_i\f$, the filter of the linear model. At gain 1
 * nothing is done on tensor-product elements; on shells the filter still
 * removes the angular content outside the retained angular space; there the
 * vector and rank-two components are taken in the axes of the harmonic bases
 * (the grid axes), see `filter_state` for a rotating grid.
 */
void filter_velocities(
    gsl::not_null<Tags::TransformedATilde::type*> a,
    gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde,
    gsl::not_null<Scalar<DataVector>*> trace_extrinsic_curvature,
    gsl::not_null<Scalar<DataVector>*> theta,
    gsl::not_null<tnsr::I<DataVector, 3>*> gamma_hat,
    gsl::not_null<tnsr::I<DataVector, 3>*> b, const PotentialFields& u,
    const std::vector<LogMetricChart>& charts,
    const Tags::PotentialGradients::type& q, const Mesh<3>& mesh,
    const LocalOperators& local_operators, double gain, double f);

/*!
 * \brief The filter of the stage state applied before every right-hand side:
 * `filter_velocities` on tensor-product elements, and on spherical-harmonic
 * shells the velocity filter together with the angular projection of the
 * potentials.
 *
 * \details The inputs are the incoming physical fields, their local chart
 * fields \f$(H,a)\f$ and charts, and the gradients \f$q=Du\f$ of the
 * potentials \f$u=(H,\phi,\alpha,\beta)\f$.
 *
 * On tensor-product elements the potentials and gradients are kept and the
 * velocities are filtered by `filter_velocities`.
 *
 * On a spherical-harmonic shell, with the incoming \f$V=R(u,w,q)\f$ and
 * \f$z=\hat\Gamma-b\f$:
 * 1. \f$V'=F_vV\f$ and \f$z'=F_vz\f$ with the shell velocity filter
 *    \f$F_v=\Pi_0+g(\Pi_A-\Pi_0)\f$ (`LocalOperators::apply_shell_filter`);
 * 2. \f$u'=Pu\f$ with the angular projector \f$P=\Pi_A\f$ on each radial
 *    point, applied separately to the trace-free \f$H\f$ (rank two),
 *    \f$\phi\f$, \f$\alpha\f$ (scalars) and \f$\beta\f$ (vector)
 *    (`LocalOperators::apply_shell_angular_projection`): unit radial gain;
 * 3. \f$q'=Du'\f$ with the ordinary derivative of `inverse_jacobian`;
 * 4. \f$w'\f$ solves \f$R(u',w',q')=V'\f$ and \f$\hat\Gamma'-b'=z'\f$ with
 *    the chart of \f$H'\f$, i.e.
 *    \f$w'=P_{u'}(V'-R(u',0,q'))\f$ (`apply_rhs_inverse`) plus \f$z'\f$ on
 *    \f$\hat\Gamma\f$;
 * 5. the physical fields, \f$(H,a)\f$, the charts and the stored gradients
 *    are overwritten consistently: \f$\tilde\gamma=e^{2H'}\f$,
 *    \f$\tilde A=\frac12\mathcal T_{H'}a'\f$, \f$\phi'\f$, \f$\alpha'\f$,
 *    \f$\beta'\f$, \f$K'\f$, \f$\Theta'\f$, \f$\hat\Gamma'\f$, \f$b'\f$
 *    and \f$q'\f$.
 *
 * The vector and tensor harmonic bases of the shell filters are tabulated in
 * the grid axes, while all fields carry inertial components. On a rotating
 * grid, with the rotation \f$Q\f$ of the grid axes
 * (`StageGeometry::shell_rotation`, \f$Q^i{}_A\f$ at index \f$i+3A\f$),
 * both filters of a group of rank \f$s\f$ act as
 * \f$S_s(Q)\,F_{\rm grid}\,S_s(Q)^T\f$ on the inertial components, with
 * \f$S_0(Q)=1\f$, \f$S_1(Q)b=Qb\f$ and \f$S_2(Q)X=QXQ^T\f$ in the
 * orthonormal trace-free encoding: the vector and rank-two parts of
 * \f$V\f$, \f$z\f$ and \f$u\f$ are changed to grid axes for the filters
 * and back before the recovery. A disengaged `shell_rotation` means the
 * grid and inertial axes coincide.
 *
 * At unit gain the shell filter is \f$\Pi_A\f$ on \f$V,z\f$ and \f$P\f$ on
 * \f$u\f$, not the identity. The \f$H'\f$ and \f$a'\f$ remain trace free (so
 * the state stays on the algebraic-constraint surface); it is an `ERROR` if
 * the projected \f$\phi'\f$ or \f$\alpha'\f$ is not positive.
 */
void filter_state(
    gsl::not_null<Tags::StepChartFields::type*> chart_fields,
    gsl::not_null<std::vector<LogMetricChart>*> charts,
    gsl::not_null<tnsr::ii<DataVector, 3>*> conformal_metric,
    gsl::not_null<Scalar<DataVector>*> conformal_factor,
    gsl::not_null<tnsr::ii<DataVector, 3>*> a_tilde,
    gsl::not_null<Scalar<DataVector>*> trace_extrinsic_curvature,
    gsl::not_null<Scalar<DataVector>*> theta,
    gsl::not_null<tnsr::I<DataVector, 3>*> gamma_hat,
    gsl::not_null<Scalar<DataVector>*> lapse,
    gsl::not_null<tnsr::I<DataVector, 3>*> shift,
    gsl::not_null<tnsr::I<DataVector, 3>*> b,
    gsl::not_null<Tags::PotentialGradients::type*> q, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const LocalOperators& local_operators, double gain, double f,
    const std::optional<std::array<double, 9>>& shell_rotation = std::nullopt);
}  // namespace Ccz4::GradientProjection
