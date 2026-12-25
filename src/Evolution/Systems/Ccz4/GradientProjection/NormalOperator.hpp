// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>

#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection {
/// A vector \f$(w,r)\f$ of the normal-only subspace: 13 velocity components
/// followed by 10 potential-rate components.
using NormalSubspaceVector = std::array<double, number_of_normal_components>;

/*!
 * \brief The factor \f$F\f$ of the normal principal matrix
 * \f$A_n=JF\f$ of the temporary target \f$Y=(w,q_1,q_2,q_3)\f$.
 *
 * \details With the sign convention \f$Y_t=A^i\partial_iY+\ldots\f$ and
 * \f$A_n=n_iA^i\f$ for a covector \f$n_i\f$ (any normalization; the map is
 * linear in \f$n\f$), let \f$v=\beta^in_i\f$, \f$\nu^i=g^{ij}n_j\f$,
 * \f$\mathrm{tf}_gX=X-g\,\mathrm{tr}(g^{-1}X)/3\f$,
 * \f$N_{ij}=n_{(i}g_{j)k}\hat\Gamma^k\f$,
 * \f$C_{ij}=n_{(i}q_{\phi,j)}/\phi\f$,
 * \f$L^\alpha_{ij}=n_{(i}q_{\alpha,j)}\f$ and
 * \f$U=\phi^2\mathrm{tf}_g[\alpha(N+C)-L^\alpha]\f$. Then
 * \f{align*}{
 * (A_nY)_a&=va-\alpha\phi^2\nu^iq_{H,i}+2\mathcal T_H^{-1}U,\\
 * (A_nY)_K&=vK+\alpha\phi^2(n_i\hat\Gamma^i+4\nu^iq_{\phi,i}/\phi)
 *   -\phi^2\nu^iq_{\alpha,i},\\
 * (A_nY)_\Theta&=v\Theta+\alpha\phi^2(n_i\hat\Gamma^i/2
 *   +2\nu^iq_{\phi,i}/\phi),\\
 * (A_nY)_{\hat\Gamma}^k&=(A_nY)_b^k=v\hat\Gamma^k
 *   +\alpha\nu^k(2\Theta-4K/3)+\nu^iB_i{}^k+\nu^kB_i{}^i/3,\\
 * (A_nY)_{q_i}&=n_iR(u,w,q),
 * \f}
 * where \f$R\f$ is `potential_rhs` with the Gamma-driver parameter \f$f\f$
 * (\f$R_\beta=fb\f$). This function returns \f$FY=((A_nY)_w,R(u,w,q))\f$; the
 * full action is \f$A_nY=J(FY)\f$ with \f$J(w,r)=(w,n\otimes r)\f$. The
 * \f$\hat\Gamma\f$ and \f$b\f$ rows include the curl ordering of the volume
 * equations. With \f$S\f$ multiplying the three gradients \f$q_{\phi,i}\f$ by
 * \f$\phi\f$, \f$A_n=SA_n^{\log\phi}S^{-1}\f$ in terms of the operator
 * \f$A_n^{\log\phi}\f$ of the potentials with \f$\log\phi\f$ in place of
 * \f$\phi\f$ at the same state. It is an `ERROR` if \f$\phi\f$ is not
 * positive.
 */
NormalSubspaceVector normal_flux(const LogMetricChart& chart,
                                 const PotentialVector& u,
                                 const std::array<double, 3>& normal,
                                 const VelocityVector& w,
                                 const GradientVector& q, double f);

/// \f$J(w,r)=(w,n\otimes r)\f$, see `normal_flux`.
void embed_normal_subspace_vector(gsl::not_null<VelocityVector*> result_w,
                                  gsl::not_null<GradientVector*> result_q,
                                  const std::array<double, 3>& normal,
                                  const NormalSubspaceVector& z);

/// \f$A_nY\f$, see `normal_flux`.
void apply_normal_matrix(gsl::not_null<VelocityVector*> result_w,
                         gsl::not_null<GradientVector*> result_q,
                         const LogMetricChart& chart, const PotentialVector& u,
                         const std::array<double, 3>& normal,
                         const VelocityVector& w, const GradientVector& q,
                         double f);

/*!
 * \brief Analytic characteristic decomposition of the normal-only symbol
 * \f$M=FJ\f$ (\f$23\times23\f$), whose nonzero spectrum is the nonzero
 * spectrum of \f$A_n\f$.
 *
 * \details Since the \f$q\f$ rows of \f$A_n\f$ are proportional to \f$n\f$ and
 * the \f$b\f$ rows equal the \f$\hat\Gamma\f$ rows, \f$A_n=JF\f$ with
 * \f$M=FJ\f$ and the spectral absolute value is
 * \f$|A_n|=J\,\mathrm{sign}(M)\,F\f$, where \f$\mathrm{sign}(M)\f$ is
 * \f$\pm1\f$ on the eigenvectors of the twenty nonzero characteristic speeds
 * and \f$0\f$ on the three-dimensional structural kernel of \f$M\f$
 * (\f$\hat\Gamma-b\f$). This is \f$\sum_\lambda|\lambda|P_\lambda\f$ of
 * \f$A_n\f$ without dividing by any characteristic speed.
 *
 * The decomposition is constructed analytically:
 *
 * 1. With \f$X=e^H\f$ (\f$g=X^2\f$), the constant coordinate change
 *    \f$x'=Xx\f$ maps \f$g\f$ to the identity. The chart variables transform
 *    as \f$a'=\tfrac12X^{-1}(\mathcal T_Ha)X^{-1}\f$ (and likewise the
 *    \f$H\f$ rate), vectors as \f$v'=Xv\f$, scalars unchanged, and the normal
 *    covector as \f$n'=X^{-1}n\f$ with \f$m=|n'|=\sqrt{g^{ij}n_in_j}\f$.
 *    Because \f$M\f$ is quadratic in the normal through
 *    \f$q=n\otimes r\f$, \f$M(n')=D(mM(\hat n))D^{-1}\f$ with
 *    \f$D=\mathrm{diag}(1_w,m^{-1}1_r)\f$ and \f$\hat n=n'/m\f$, and the
 *    advection speed becomes \f$\hat v=\beta^in_i/m\f$. The scalar potential
 *    rate is normalized to the rate \f$R_\phi/\phi\f$ of \f$\log\phi\f$
 *    (denoted \f$\ell\f$ below), so that the characteristic algebra is that
 *    of \f$A_n^{\log\phi}\f$ (see `normal_flux`).
 * 2. In this isotropic frame the symbol splits, relative to \f$\hat n\f$ and a
 *    fixed orthonormal tangent basis, into two transverse-traceless pairs,
 *    two five-component vector sectors and one nine-component scalar sector.
 * 3. Explicit triangular changes of variables decouple each sector into
 *    \f$2\times2\f$ blocks \f$\begin{pmatrix}\hat v&p\\q&\hat v\end{pmatrix}\f$
 *    and Gamma-driver shift blocks: in the vector sector
 *    \f$\tilde y=y-\hat\Gamma_t/2\f$; in the scalar sector
 *    \f$\tilde x=x-(K-2\Theta)\f$, \f$\tilde y=y-(\hat\Gamma_n+\ell)\f$,
 *    \f$P=K-2\Theta\f$, \f$\psi=\hat\Gamma_n+4\ell\f$, and the longitudinal
 *    shift block is decoupled from \f$(\Theta,\psi)\f$ and \f$(P,s)\f$ by
 *    explicit Sylvester solutions.
 *
 * With the Gamma-driver parameter \f$f>0\f$ (\f$\partial_t\beta^i=fb^i\f$),
 * each shift block acts on the transverse or longitudinal components of
 * \f$(\hat\Gamma,b,\beta)\f$ as \f$\hat\Gamma'=b'=\hat v\hat\Gamma+c_s\beta\f$,
 * \f$\beta'=fb\f$, with \f$c_s=1\f$ (transverse) or \f$c_s=4/3\f$
 * (longitudinal). Its kernel field is \f$\hat\Gamma-b\f$, and on
 * \f$(b,(\beta+\hat v(\hat\Gamma-b)/c_s)/f)\f$ it reduces to
 * \f$\begin{pmatrix}\hat v&c_sf\\1&0\end{pmatrix}\f$. The changes of variables
 * of the light-cone, \f$\Theta\f$ and 1+log blocks do not depend on \f$f\f$;
 * the Sylvester couplings do.
 *
 * The characteristic speeds are, with \f$v=\beta^in_i\f$,
 * \f$v\pm\alpha\phi m\f$ (light cone and \f$\Theta\f$, multiplicity 6 each),
 * \f$v\pm\phi m\sqrt{2\alpha}\f$ (1+log),
 * \f$v/2\pm\sqrt{v^2/4+fm^2}\f$ (transverse shift, multiplicity 2),
 * \f$v/2\pm\sqrt{v^2/4+4fm^2/3}\f$ (longitudinal shift) and three structural
 * zeros. For a physical-unit normal \f$n/s\f$ with
 * \f$s=\phi m\f$ all speeds and the absolute matrix scale by \f$1/s\f$.
 *
 * It is an `ERROR` if \f$f\f$, \f$\alpha\f$ or \f$\phi\f$ is not positive.
 * The face flux uses no speed-gap cutoff or rank diagnostic.
 * `characteristic_fields` and `normal_fields_from_characteristic_fields`
 * resolve the individual eigenvectors through the explicit Sylvester
 * solutions, which divide by the products of the differences between the
 * \f$\Theta\f$ or lapse speeds and the longitudinal shift speeds: they are
 * defined where the individual couplings exist. The face flux and
 * `apply_sign` act on whole eigenspaces. The face flux is defined wherever
 * \f$A_n\f$ is diagonalizable, including repeated and zero speeds.
 *
 * The order of the 23 characteristic fields is: transverse-traceless
 * \f$(+,-)\f$ for the two polarizations; for each of the two tangent
 * directions, light \f$(+,-)\f$, shift \f$(+,-)\f$ and the shift kernel;
 * scalar light \f$(+,-)\f$, \f$\Theta\f$ \f$(+,-)\f$, 1+log \f$(+,-)\f$,
 * longitudinal shift \f$(+,-)\f$ and the scalar shift kernel.
 */
class NormalCharacteristics {
 public:
  NormalCharacteristics(const LogMetricChart& chart, const PotentialVector& u,
                        const std::array<double, 3>& normal, double f);

  /// The eigenvalues of \f$M\f$, ordered as the characteristic fields.
  const NormalSubspaceVector& speeds() const { return speeds_; }

  /// Characteristic fields \f$c=L z\f$ of a normal-subspace vector.
  NormalSubspaceVector characteristic_fields(
      const NormalSubspaceVector& z) const;

  /// The inverse transform \f$z=R c\f$ of `characteristic_fields`.
  NormalSubspaceVector normal_fields_from_characteristic_fields(
      const NormalSubspaceVector& c) const;

  /// \f$\mathrm{sign}(M)z\f$, zero on the structural kernel. Resolves
  /// the positive and negative subspaces together within each sign, including
  /// coincident light or lapse and longitudinal-shift speeds.
  NormalSubspaceVector apply_sign(const NormalSubspaceVector& z) const;

  /*!
   * \brief The full first-order characteristic transform of a 43-component
   * jump \f$(\Delta w,\Delta q_i)\f$: the 23 amplitudes `fields` of the
   * embedded eigenvectors of \f$A_n=JF\f$ (ordered as the characteristic
   * fields) and the twenty tangential amplitudes, stored as the tangential
   * gradient part `tangential`.
   *
   * \details With the Euclidean split \f$\Delta q_i=n_ir+t_i\f$,
   * \f$\sum_in^it_i=0\f$, and \f$z=(\Delta w,r)\f$, the eigenvectors of
   * \f$A_n\f$ are the embedded eigenvectors \f$JR_k\f$ of \f$M\f$ (twenty
   * propagating, three structural \f$\hat\Gamma-b\f$ zeros) and twenty
   * stationary modes \f$J(-Kt)+(0,t)\f$, where \f$K\f$ solves
   * \f$M(Kt)=F(0,t)\f$ with no \f$\hat\Gamma-b\f$ characteristic content
   * and no component in any additional zero-speed normal eigenspace.
   * It is given by the group inverse \f$Kt=M^\sharp F(0,t)\f$. On a complete
   * characteristic basis, the forward transform is \f$c=T(z+Kt)\f$ together
   * with \f$t\f$, where \f$T\f$ is `characteristic_fields`. The symbol
   * maps these amplitudes to \f$(\lambda c,0)\f$. Use the same `normal`
   * as in the constructor.
   */
  void full_characteristic_fields(gsl::not_null<NormalSubspaceVector*> fields,
                                  gsl::not_null<GradientVector*> tangential,
                                  const std::array<double, 3>& normal,
                                  const VelocityVector& jump_w,
                                  const GradientVector& jump_q) const;

  /*!
   * \brief The inverse of `full_characteristic_fields`:
   * \f$(\Delta w,\Delta q)=J(T^{-1}(c)-Kt)+(0,t)\f$.
   *
   * \details `tangential` must be tangential to `normal` in the Euclidean
   * sense, as produced by the forward transform.
   */
  void full_fields_from_characteristic_fields(
      gsl::not_null<VelocityVector*> jump_w,
      gsl::not_null<GradientVector*> jump_q,
      const std::array<double, 3>& normal, const NormalSubspaceVector& fields,
      const GradientVector& tangential) const;

  /*!
   * \brief The dissipation
   * \f$(D|A_n+v_nI|+\sigma_pP_p+\sigma_tP_t+\sigma_gP_g)(\Delta w,\Delta q)\f$
   * of a full 43-component jump: characteristic upwinding of the grid-time
   * symbol scaled by \f$D\f$ plus scalar penalties on the three families of
   * first-order characteristic jumps.
   *
   * \details Split the jump as \f$Y=Jz+(0,t)\f$ with \f$z=(\Delta w,r)\f$,
   * \f$\Delta q_i=n_ir+t_i\f$ and \f$\sum_in^it_i=0\f$, so that
   * \f$A_nY=J\,FY\f$ with \f$FY=Mz+Bt\f$, \f$Bt=F(0,t)\f$. Let \f$M^\sharp\f$
   * be the inverse of \f$M\f$ on its eigenvectors of nonzero speed and zero on
   * its eigenvectors of zero speed (including the \f$\hat\Gamma-b\f$ kernel).
   * Where \f$A_n\f$ is diagonalizable its eigenvectors are the embedded
   * eigenvectors \f$JR_k\f$ of \f$M\f$ (twenty propagating modes, also those
   * of zero speed, and three \f$\hat\Gamma-b\f$ kernel modes) and the twenty
   * stationary modes \f$J(-M^\sharp Bt)+(0,t)\f$ carrying tangential-gradient
   * mismatch; \f$P_p\f$, \f$P_g\f$ and \f$P_t\f$ are the projectors onto these
   * three families, \f$P_p+P_t+P_g=I_{43}\f$. With the normal mesh velocity
   * \f$v_n=v^in_i\f$ the weights are \f$w(\lambda_k)=D|\lambda_k+v_n|+
   * \sigma_p\f$ on the propagating modes, \f$w_g=D|v_n|+\sigma_g\f$ on the
   * kernel modes and \f$w_t=D|v_n|+\sigma_t\f$ on the stationary modes. The
   * central part \f$A_n+v_nI\f$ is not applied here. The grouping of the
   * stationary modes assumes the non-advective shift driver
   * (`Ccz4::fd::System::shifting_shift == false`). `flux` must be
   * `normal_flux` of the same jump at the same state and the same `normal`
   * passed here.
   *
   * The absolute-value part is
   * \f$D(|v_n|Y+Jg(M)FY)\f$ with
   * \f$g(\lambda)=(|\lambda+v_n|-|v_n|)/\lambda\f$. At zero mesh velocity
   * `apply_sign` gives the normal contribution. The family penalties add
   * \f$\sigma_tY+(\sigma_p-\sigma_t)J(z+M^\sharp Bt)
   * +(\sigma_g-\sigma_p)P_gY\f$. The group inverse acts on the tangential
   * coupling only. A purely normal jump therefore keeps its family weight
   * even as a propagating speed approaches zero.
   *
   * Both normal matrix functions are evaluated in the partially decoupled
   * fields, using divided differences between the driven longitudinal-shift
   * modes and their drivers. Within a relative-sign branch the divided
   * difference of \f$g\f$ is either zero or \f$2|v_n|/(ab)\f$. Across the
   * crossing it uses a ratio of distances to \f$-v_n\f$. The group inverse
   * uses \f$r(0)=0\f$ and \f$r(a)=1/a\f$ otherwise. Its divided difference
   * is \f$-1/(ab)\f$ for two nonzero speeds and \f$1/a^2\f$ for a
   * longitudinal-shift speed \f$a\f$ driven by a zero-speed mode. This
   * retains the family labels at complete repeated and zero eigenspaces
   * without a numerical speed threshold.
   */
  void apply_upwind_and_penalties(gsl::not_null<VelocityVector*> result_w,
                                  gsl::not_null<GradientVector*> result_q,
                                  const std::array<double, 3>& normal,
                                  const VelocityVector& jump_w,
                                  const GradientVector& jump_q,
                                  const NormalSubspaceVector& flux,
                                  double upwind_factor, double sigma_p,
                                  double sigma_t, double sigma_g,
                                  double normal_mesh_velocity = 0.0) const;

  /// Whether the given characteristic field is in the structural kernel.
  static bool is_kernel_field(size_t index);

 private:
  NormalSubspaceVector to_isotropic(const NormalSubspaceVector& z) const;
  NormalSubspaceVector from_isotropic(const NormalSubspaceVector& z) const;
  NormalSubspaceVector fields_from_isotropic(
      const NormalSubspaceVector& iso,
      const std::array<double, 4>& theta_coupling,
      const std::array<double, 4>& lapse_coupling) const;
  NormalSubspaceVector isotropic_from_fields(
      const NormalSubspaceVector& c,
      const std::array<double, 4>& theta_coupling,
      const std::array<double, 4>& lapse_coupling) const;
  // The isotropic components of the stationary coupling Kt of a tangential
  // gradient jump, from the group inverse of the reduced normal symbol.
  NormalSubspaceVector isotropic_stationary_coupling(
      const std::array<double, 3>& normal,
      const GradientVector& tangential) const;
  // (sigma_g - sigma_p) P_g applied to the jump, added to the result: the
  // closed-form GammaHat-b kernel projector.
  void add_kernel_penalty(gsl::not_null<VelocityVector*> result_w,
                          gsl::not_null<GradientVector*> result_q,
                          const std::array<double, 3>& normal,
                          const VelocityVector& jump_w, double weight) const;

  // The normal part of the shifted absolute value, g(M) F Y.
  NormalSubspaceVector apply_relative_upwind(const NormalSubspaceVector& flux,
                                             double normal_mesh_velocity) const;

  template <typename Weight, typename DividedDifference>
  NormalSubspaceVector apply_isotropic_weights(
      const NormalSubspaceVector& input, const Weight& weight,
      const DividedDifference& divided_difference) const;

  // Coefficients for resolving individual eigenvectors. Only callers that
  // need individual fields require these potentially singular coefficients.
  std::array<std::array<double, 4>, 2> individual_shift_couplings() const;

  LogMetricChart chart_;
  Matrix3 sqrt_metric_{};
  Matrix3 inverse_sqrt_metric_{};
  PotentialVector potentials_{};
  std::array<double, 3> unit_normal_{};
  std::array<double, 3> tangent_1_{};
  std::array<double, 3> tangent_2_{};
  double normal_magnitude_ = 0.0;
  double advection_ = 0.0;
  double lapse_ = 0.0;
  double conformal_factor_ = 0.0;
  double f_ = 0.0;
  NormalSubspaceVector speeds_{};
};

/*!
 * \brief The spectral absolute value \f$|A_n|Y=J\,\mathrm{sign}(M)FY\f$, see
 * `NormalCharacteristics`.
 */
void apply_absolute_normal_matrix(gsl::not_null<VelocityVector*> result_w,
                                  gsl::not_null<GradientVector*> result_q,
                                  const LogMetricChart& chart,
                                  const PotentialVector& u,
                                  const std::array<double, 3>& normal,
                                  const VelocityVector& w,
                                  const GradientVector& q, double f);

/// The largest characteristic speed magnitude of \f$A_n\f$, evaluated from
/// the analytic speeds without constructing the characteristic transform.
/// It is an `ERROR` if \f$f\f$ or \f$\phi\f$ is not positive.
double largest_characteristic_speed(const LogMetricChart& chart,
                                    const PotentialVector& u,
                                    const std::array<double, 3>& normal,
                                    double f);
}  // namespace Ccz4::GradientProjection
