// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <limits>

#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
namespace Frame {
struct NoFrame;
}  // namespace Frame
/// \endcond

namespace Ccz4::GradientProjection {
/// The number of boundary readouts \f$z\f$ stored at each point of a face
/// with the `BoundaryConditions::ConstraintRadiationPreserving` condition.
constexpr size_t number_of_boundary_readouts = 10;

namespace Tags {
/// \brief The boundary readout of the normal constraint row
/// \f$-n^bC_b\f$, see `Ccz4::GradientProjection::boundary_readouts`.
struct NormalConstraintReadout : db::SimpleTag {
  using type = Scalar<DataVector>;
};

/// \brief The boundary readouts of the inertial Cartesian components
/// \f$C_i\f$ of the constraint rows, see
/// `Ccz4::GradientProjection::boundary_readouts`.
struct SpatialConstraintReadout : db::SimpleTag {
  using type = tnsr::i<DataVector, 3>;
};

/// \brief The boundary readouts of the radiation rows
/// \f$(-2R_+,-2R_\times)\f$ in the physical screen, see
/// `Ccz4::GradientProjection::boundary_readouts`.
struct RadiationReadout : db::SimpleTag {
  using type = tnsr::i<DataVector, 2, Frame::NoFrame>;
};

/// \brief The boundary readout \f$G_t\f$ of the gauge rows, see
/// `Ccz4::GradientProjection::boundary_readouts`.
struct TimeGaugeReadout : db::SimpleTag {
  using type = Scalar<DataVector>;
};

/// \brief The boundary readouts \f$G_i\f$ (inertial Cartesian components)
/// of the gauge rows, see `Ccz4::GradientProjection::boundary_readouts`.
struct SpatialGaugeReadout : db::SimpleTag {
  using type = tnsr::i<DataVector, 3>;
};

/*!
 * \brief The ten boundary readouts \f$z\f$ evolved on the face of an element
 * with the `BoundaryConditions::ConstraintRadiationPreserving` condition.
 *
 * \details The storage order of the components is that of
 * `Ccz4::GradientProjection::BoundaryReadoutVector`. On elements without such
 * a face the `Variables` have no points.
 */
using BoundaryReadouts = ::Tags::Variables<
    tmpl::list<NormalConstraintReadout, SpatialConstraintReadout,
               RadiationReadout, TimeGaugeReadout, SpatialGaugeReadout>>;
}  // namespace Tags

/*!
 * \brief The boundary readouts at a point:
 * \f$z=(-n^bC_b,\,C_x,C_y,C_z,\,-2R_+,-2R_\times,\,G_t,\,G_x,G_y,G_z)\f$,
 * see `boundary_readouts`.
 */
using BoundaryReadoutVector = std::array<double, number_of_boundary_readouts>;

/// The six physical rows \f$(-n^bC_b,C_x,C_y,C_z,-2R_+,-2R_\times)\f$.
using PhysicalBoundaryRows = std::array<double, 6>;

/// A spacetime vector or covector in inertial coordinates \f$(t,x,y,z)\f$.
using SpacetimeVector = std::array<double, 4>;

/// A spacetime rank-two tensor, `[a][b]`.
using SpacetimeMatrix = std::array<SpacetimeVector, 4>;

/// A spacetime rank-three tensor, `[a][b][c]`.
using SpacetimeRank3 = std::array<SpacetimeMatrix, 4>;

/// A spacetime rank-four tensor, `[a][b][c][d]`.
using SpacetimeRank4 = std::array<SpacetimeRank3, 4>;

/// The target vector \f$Y=(w,q_1,q_2,q_3)\f$ of the scheme at a point.
struct TargetPoint {
  VelocityVector w{};
  GradientVector q{};
};

/*!
 * \brief The static Euclidean geometry of a point of a round coordinate
 * sphere.
 *
 * \details `normal` is the Euclidean unit outward covector \f$N\f$,
 * `tangents` the usual orthonormal round-sphere tangents
 * \f$(\hat\theta,\hat\phi)\f$ and `radius` the Euclidean radius \f$r\f$ of the
 * sphere, whose Euclidean level-set Hessian is \f$(I-NN)/r\f$.
 */
struct BoundaryPointGeometry {
  std::array<double, 3> normal{};
  std::array<std::array<double, 3>, 2> tangents{};
  double radius = std::numeric_limits<double>::signaling_NaN();
};

/*!
 * \brief The spacetime frame of the boundary law at a point.
 *
 * \details With the physical spatial metric \f$\gamma=\tilde\gamma/\phi^2\f$
 * of the potentials:
 *
 * - `normal`: the future unit slice normal \f$n^a=(1,-\beta^i)/\alpha\f$, and
 *   `lowered_normal` \f$n_a=g_{ab}n^b\f$;
 * - `spatial_normal`: \f$s^a=(0,\gamma^{ij}N_j)/\sqrt{\gamma^{kl}N_kN_l}\f$;
 * - `screen`: the physical screen \f$e_A\f$, the round-sphere tangents
 *   \f$t_B\f$ multiplied by the positive symmetric inverse square root of
 *   their physical metric \f$h_{AB}=\gamma(t_A,t_B)\f$,
 *   \f$e_A=t_B(h^{-1/2})_{BA}\f$, which is \f$\gamma\f$-orthonormal and
 *   orthogonal to \f$s\f$;
 * - `null_vector`: \f$k^a=n^a+s^a\f$;
 * - `incoming_light_speed`: \f$\lambda_{\rm in}=\beta^iN_i
 *   +\alpha\sqrt{\gamma^{ij}N_iN_j}\f$, the incoming light speed of the
 *   normal principal matrix \f$A_N\f$ (Euclidean unit normal).
 *
 * Rotating the round tangents by an angle \f$\vartheta\f$ rotates the screen
 * by the same angle, so the radiation rows rotate by \f$2\vartheta\f$.
 */
struct BoundaryFrame {
  SpacetimeVector normal{};
  SpacetimeVector lowered_normal{};
  SpacetimeVector spatial_normal{};
  std::array<SpacetimeVector, 2> screen{};
  SpacetimeVector null_vector{};
  double incoming_light_speed = std::numeric_limits<double>::signaling_NaN();
};

/*!
 * \brief The spacetime metric \f$g_{ab}\f$, its inverse, its first and
 * second coordinate derivatives \f$\partial_cg_{ab}\f$ (`first[c][a][b]`) and
 * \f$\partial_c\partial_dg_{ab}\f$ (`second[c][d][a][b]`), and the Z4 covector
 * \f$Z_a\f$ and its derivatives \f$\partial_cZ_a\f$ (`d_z[c][a]`) at a point.
 *
 * \details See `spacetime_jet`. The second derivatives keep the order of the
 * supplied derivatives of the gradients: `second[1+i][1+j]` contains
 * \f$\partial_iq_j\f$, which need not be symmetric for discrete data.
 */
struct SpacetimeJet {
  SpacetimeMatrix metric{};
  SpacetimeMatrix inverse_metric{};
  SpacetimeRank3 first{};
  SpacetimeRank4 second{};
  SpacetimeVector z{};
  SpacetimeMatrix d_z{};
};

/*!
 * \brief Error unless the potentials are in the supported characteristic
 * regime of the boundary law at the normal \f$N\f$.
 *
 * \details With \f$m=\sqrt{\tilde\gamma^{ij}N_iN_j}\f$ and
 * \f$v=\beta^iN_i/m\f$, the normal principal matrix has exactly ten incoming
 * (positive-speed) characteristic fields iff \f$|v|<\alpha\phi\f$ and
 * \f$|v|<\phi\sqrt{2\alpha}\f$, see `NormalCharacteristics`. It is an `ERROR`
 * otherwise, or if \f$\alpha\f$, \f$\phi\f$ or \f$f\f$ is not positive.
 * `context` is included in the error message.
 */
void check_boundary_characteristic_regime(const LogMetricChart& chart,
                                          const PotentialVector& u,
                                          const std::array<double, 3>& normal,
                                          double f, const char* context);

/// The `BoundaryFrame` of the potentials \f$u\f$ at a point.
BoundaryFrame boundary_frame(const LogMetricChart& chart,
                             const PotentialVector& u,
                             const BoundaryPointGeometry& geometry);

/*!
 * \brief The derivative \f$Dg[\delta u]\f$ of the spacetime metric of the
 * potentials along the potential variation \f$\delta u\f$.
 *
 * \details With \f$\gamma=\tilde\gamma/\phi^2\f$ and
 * \f$\delta\gamma=\mathcal T_H\delta H/\phi^2-2\gamma\,\delta\phi/\phi\f$,
 * \f$\delta g_{ij}=\delta\gamma_{ij}\f$,
 * \f$\delta g_{0i}=\delta\gamma_{ij}\beta^j+\gamma_{ij}\delta\beta^j\f$ and
 * \f$\delta g_{00}=-2\alpha\delta\alpha+\delta\gamma_{ij}\beta^i\beta^j
 * +2\gamma_{ij}\beta^i\delta\beta^j\f$.
 */
SpacetimeMatrix metric_variation(const LogMetricChart& chart,
                                 const PotentialVector& u,
                                 const PotentialVector& delta_u);

/*!
 * \brief The spacetime jet of the potentials \f$u\f$, the target
 * \f$Y=(w,q)\f$, its time derivative \f$Y_t\f$ and its spatial derivatives
 * \f$\partial_iY\f$ (`spatial_derivatives[i]`), for the Gamma-driver
 * parameter \f$f\f$.
 *
 * \details The potential derivatives are \f$\partial_tu=R(u,w,q)\f$
 * (`potential_rhs`) and \f$\partial_iu=q_i\f$, and the second derivatives
 * \f$\partial_a\partial_tu=\partial_t\partial_au=R_u\partial_au
 * +R(u,\partial_aw,\partial_aq)\f$ and
 * \f$\partial_i\partial_ju=\partial_iq_j\f$, in this order. The metric jet
 * follows from \f$g\f$ of `metric_variation` by the chain rule, with
 * \f$\partial_c\partial_d\tilde\gamma=\mathcal
 * T_H\partial_c\partial_dH+\mathcal S_H[\partial_cH,\partial_dH]\f$. The Z4
 * covector is \f$Z_i=\frac12(\tilde\gamma_{ij}\hat\Gamma^j
 * -\tilde\gamma^{jk}\partial_j\tilde\gamma_{ik})\f$ (\f$\det\tilde\gamma=1\f$)
 * and \f$Z_t=\beta^iZ_i-\alpha\Theta\f$, so that \f$\Theta=-n^aZ_a\f$.
 */
SpacetimeJet spacetime_jet(
    const LogMetricChart& chart, const PotentialVector& u, const TargetPoint& y,
    const TargetPoint& y_t,
    const std::array<TargetPoint, 3>& spatial_derivatives, double f);

/*!
 * \brief The outward null expansion coefficient
 * \f$\chi=\frac12(D_is^i-K+K_{ij}s^is^j)\f$ of the round sphere.
 *
 * \details Evaluated as
 * \f$\chi=\frac12(\gamma^{ij}-s^is^j)\left(\frac{(\delta_{ij}-N_iN_j)/r
 * -N_k\Gamma^k_{ij}}{\sqrt{\gamma^{kl}N_kN_l}}-K_{ij}\right)\f$ with the
 * spatial Christoffel symbols and \f$K_{ij}=-\alpha\,{}^{(4)}\Gamma^t_{ij}\f$
 * of the metric jet. Only the metric and its first derivatives are used. It
 * is \f$1/r\f$ on a static Minkowski slice.
 */
double boundary_expansion(const LogMetricChart& chart, const PotentialVector& u,
                          const SpacetimeJet& jet, const BoundaryFrame& frame,
                          const BoundaryPointGeometry& geometry);

/*!
 * \brief The six physical rows \f$F_6=(-n^bC_b,C_i,-2R_+,-2R_\times)\f$ of a
 * spacetime jet.
 *
 * \details With \f$\Theta=-n^aZ_a\f$ and \f$Z_s=s^aZ_a\f$,
 * \f[
 *   C_b=k^a\nabla_aZ_b+\chi Z_b+\tfrac{\kappa_1}{2}[Z_b+n_b(\Theta-Z_s)],
 * \f]
 * where \f$\nabla_aZ_b=\partial_aZ_b-\Gamma^c_{ab}Z_c\f$ is evaluated in the
 * order of the jet. With \f$T_{AB}=R_{abcd}k^ae_A^bk^ce_B^d\f$ of the
 * physical screen, \f$R_+=(T_{11}-T_{22})/\sqrt2\f$ and
 * \f$R_\times=(T_{12}+T_{21})/\sqrt2\f$, the symmetric trace-free screen
 * projection, also for jets with non-commuting tangential derivatives.
 */
PhysicalBoundaryRows boundary_physical_residuals(const SpacetimeJet& jet,
                                                 const BoundaryFrame& frame,
                                                 double chi, double kappa_1);

/*!
 * \brief The physical readouts \f$L_6Y=B_6P_{\rm in}Y\f$, with
 * \f$P_{\rm in}\f$ the spectral projector of \f$A_N\f$ onto its ten incoming
 * characteristic fields.
 *
 * The normal flux lives in the space of velocities and normal gradients.
 * In that space the six principal rows \f$B_6\f$ select only incoming
 * light modes, all with speed \f$\lambda_{\rm in}\f$. Thus the readout of
 * any trace, including its independent tangential gradients, is
 * \f$L_6Y=B_6(A_NY)/\lambda_{\rm in}\f$.
 */
PhysicalBoundaryRows boundary_physical_readouts(
    const LogMetricChart& chart, const PotentialVector& u,
    const BoundaryFrame& frame, const BoundaryPointGeometry& geometry,
    const TargetPoint& y, double f);

/*!
 * \brief The gauge readouts \f$G_\mu=\Gamma_{\mu ab}k^ak^b\f$ (first index
 * lowered, inertial coordinate components) of \f$Y\f$.
 *
 * \details Linear in \f$Y\f$: the metric first derivatives are
 * \f$Dg[\partial_au]\f$ with \f$\partial_tu=R(u,w,q)\f$ and
 * \f$\partial_iu=q_i\f$.
 */
std::array<double, 4> boundary_gauge_readouts(const LogMetricChart& chart,
                                              const PotentialVector& u,
                                              const BoundaryFrame& frame,
                                              const TargetPoint& y, double f);

/*!
 * \brief The boundary readouts \f$z=WY=(L_6Y,G_\mu)\f$ of a trace \f$Y\f$,
 * see `boundary_physical_readouts` and `boundary_gauge_readouts`.
 */
BoundaryReadoutVector boundary_readouts(const LogMetricChart& chart,
                                        const PotentialVector& u,
                                        const BoundaryPointGeometry& geometry,
                                        const TargetPoint& y, double f);

/*!
 * \brief The exterior trace \f$Y^*\f$ with \f$WY^*=z\f$ that differs from
 * the interior trace \f$Y\f$ only by incoming characteristic fields.
 *
 * Express the readout mismatch in the physical normal and screen frame.
 * The six constraint and radiation amplitudes, then the lapse and shift
 * amplitudes, follow by substitution. The lapse and Theta modes are
 * combined with longitudinal shift of the same sign so their coefficients
 * involve only the opposite-sign shift speed. The combined incoming
 * correction changes only the velocities and normal potential gradients.
 */
TargetPoint boundary_exterior_trace(const LogMetricChart& chart,
                                    const PotentialVector& u,
                                    const BoundaryPointGeometry& geometry,
                                    const TargetPoint& y,
                                    const BoundaryReadoutVector& readouts,
                                    double f);

/*!
 * \brief The directional derivative \f$(D_uL_6[\delta u])Y\f$ of the
 * physical readouts along a potential variation at fixed \f$Y\f$, including
 * the variation of the frame, screen and projector.
 *
 * A sixth-order centered difference differentiates the smooth numerator
 * of the readout, with its direction scaled to a relative increment of
 * 0.001 in lapse or conformal factor, or an absolute increment of 0.001
 * in log metric or shift. The incoming light speed is differentiated
 * analytically and the quotient rule applied at the unperturbed state.
 */
PhysicalBoundaryRows boundary_physical_readout_derivative(
    const LogMetricChart& chart, const BoundaryFrame& frame,
    const PotentialVector& u, const BoundaryPointGeometry& geometry,
    const TargetPoint& y, const PotentialVector& delta_u, double f);

/*!
 * \brief The time derivatives of the boundary readouts after the fit of the
 * potential rates.
 *
 * \details The inputs are the exterior trace \f$Y^*\f$, its tangential
 * derivatives \f$\partial^T_iY^*\f$ (`tangential_derivatives[i]`, with
 * \f$N^i\partial^T_i=0\f$), the native provisional target \f$T\f$ at
 * \f$(u,Y^*)\f$ with these derivatives and zero normal derivative (the
 * unlifted volume target, see `volume_targets`), and the fitted potential
 * rate \f$\dot u\f$. The normal derivative \f$d_0\f$ has zero velocity and
 * pure normal gradient derivatives and the mixed derivatives
 * \f$\partial_Nq_j=\partial^T_j(N^kq_k)\f$ in the fixed local axes, so that
 * \f$\partial_iY=\partial^T_iY^*+N_id_0\f$ and \f$Y_t=T+A_Nd_0\f$ at fixed
 * \f$T\f$. With \f$F_6(d_0)\f$ the physical rows of this jet
 * (`boundary_physical_residuals` with the expansion `boundary_expansion` and
 * \f$\kappa_1\f$) and \f$L_6A_Nh=\lambda_{\rm in}B_6h\f$ for compatible
 * normal variations \f$h\f$,
 * \f{align*}{
 *   \dot z_{\rm phys}&=L_6(T+A_Nd_0)-\lambda_{\rm in}F_6(d_0)
 *     +(D_uL_6[\dot u])Y^*,\\
 *   \dot z_{{\rm gauge},\mu}&=-\chi\,(Dg[\dot u])_{\mu\nu}k^\nu,
 * \f}
 * with `boundary_physical_readout_derivative` and `metric_variation`.
 */
BoundaryReadoutVector boundary_readout_time_derivatives(
    const LogMetricChart& chart, const PotentialVector& u,
    const BoundaryPointGeometry& geometry, const TargetPoint& y,
    const std::array<TargetPoint, 3>& tangential_derivatives,
    const TargetPoint& provisional_target, const PotentialVector& fitted_rate,
    double kappa_1, double f);
}  // namespace Ccz4::GradientProjection
