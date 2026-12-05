// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/Tag.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadouts.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
template <size_t Dim>
class ElementId;
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace Ccz4::GradientProjection {
/// The physical fields and gradients \f$q\f$ of the scheme at the points of a
/// face, with the layout of the evolved variables.
using BoundaryFaceState =
    Variables<::Ccz4::fd::System::physical_and_gradient_tags>;

/// The boundary readouts at the points of a face.
using BoundaryReadoutValues = Tags::BoundaryReadouts::type;

/// The time derivatives of the boundary readouts at the points of a face.
using BoundaryReadoutTimeDerivatives =
    db::add_tag_prefix<::Tags::dt, Tags::BoundaryReadouts>::type;

/*!
 * \brief The face of an element on which the boundary readouts evolve, with
 * its static geometry, see `make_boundary_readout_face`.
 *
 * \details At each face point (in the order of the face mesh, the Spherepack
 * order of the angular collocation points): `normal` is the Euclidean unit
 * outward covector \f$N\f$ from the inverse Jacobian, `tangents` the round
 * orthonormal tangents \f$(\hat\theta,\hat\phi)\f$ of the angular collocation
 * point, and `angular_inverse_jacobian[a]` the row \f$a+1\f$ of the inverse
 * Jacobian, which combines the logical angular derivatives of
 * `ylm::Spherepack::gradient` into the tangential inertial derivatives.
 * `radius` is the Euclidean radius of the round coordinate sphere.
 */
struct BoundaryReadoutFace {
  Direction<3> direction{};
  Mesh<2> mesh{};
  double radius = std::numeric_limits<double>::signaling_NaN();
  tnsr::i<DataVector, 3> normal{};
  std::array<tnsr::I<DataVector, 3>, 2> tangents{};
  std::array<tnsr::i<DataVector, 3>, 2> angular_inverse_jacobian{};

  size_t number_of_points() const { return mesh.number_of_grid_points(); }

  /// The `BoundaryPointGeometry` of a face point.
  BoundaryPointGeometry point_geometry(size_t point) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);
};

bool operator==(const BoundaryReadoutFace& lhs, const BoundaryReadoutFace& rhs);
bool operator!=(const BoundaryReadoutFace& lhs, const BoundaryReadoutFace& rhs);

namespace Tags {
/// \brief The face on which the element evolves the boundary readouts, or
/// `std::nullopt` on elements without such a face.
struct BoundaryReadoutFace : db::SimpleTag {
  using type = std::optional<::Ccz4::GradientProjection::BoundaryReadoutFace>;
};

/*!
 * \brief The exterior physical fields and gradients of the boundary-readout
 * face, prepared for the current right-hand side by
 * `Ccz4::GradientProjection::PrepareBoundaryReadouts`.
 *
 * \details Not part of the evolved state or the time-stepper history; it has
 * no points on elements without a boundary-readout face.
 */
struct BoundaryExteriorState : db::SimpleTag {
  using type = BoundaryFaceState;
};

/// \brief The `TimeStepId` of the right-hand side for which
/// `Tags::BoundaryExteriorState` was prepared.
struct BoundaryExteriorStateTimeStepId : db::SimpleTag {
  using type = std::optional<TimeStepId>;
};
}  // namespace Tags

/*!
 * \brief Construct and check the `BoundaryReadoutFace` of an element from its
 * volume mesh, inertial coordinates and inverse Jacobian.
 *
 * \details It is an `ERROR` unless `direction` is the upper face in the first
 * logical dimension; the volume mesh is Legendre-Gauss-Lobatto in the first
 * dimension and a spherical-harmonic basis with Gauss and equiangular
 * quadratures and \f$(L+1,2L+1)\f$ points, \f$L\ge4\f$, in the other two;
 * and the face is a round
 * coordinate sphere about the quadrature-weighted mean of its points whose
 * outward normal and angular collocation points are the radial direction and
 * the polar and azimuthal angles of the Spherepack collocation points, to a
 * relative tolerance of \f$10^{-10}\f$.
 */
BoundaryReadoutFace make_boundary_readout_face(
    const Direction<3>& direction, const Mesh<3>& mesh,
    const tnsr::I<DataVector, 3>& inertial_coordinates,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const ElementId<3>& element_id);

/// The physical state at a point of a `BoundaryFaceState`.
PhysicalPointState physical_state_at(const BoundaryFaceState& state,
                                     size_t point);

/// @{
/// The boundary readouts at a point, ordered as `BoundaryReadoutVector`.
BoundaryReadoutVector boundary_readouts_at(const BoundaryReadoutValues& values,
                                           size_t point);
void set_boundary_readouts_at(gsl::not_null<BoundaryReadoutValues*> values,
                              size_t point,
                              const BoundaryReadoutVector& readouts);
void set_boundary_readouts_at(
    gsl::not_null<BoundaryReadoutTimeDerivatives*> values, size_t point,
    const BoundaryReadoutVector& readouts);
/// @}

/*!
 * \brief The boundary readouts \f$z=WY\f$ (`boundary_readouts`) of the
 * interior face state at every face point.
 *
 * \details The chart potentials and velocities follow from the physical
 * fields by `checked_chart_from_physical`; the gradients are those of the
 * state. It is an `ERROR` if a point is outside the supported characteristic
 * regime (`check_boundary_characteristic_regime`).
 */
void initialize_boundary_readouts(gsl::not_null<BoundaryReadoutValues*> values,
                                  const BoundaryFaceState& interior,
                                  const BoundaryReadoutFace& face, double f);

/*!
 * \brief The exterior state of the face: at each point the exterior trace
 * \f$Y^*\f$ (`boundary_exterior_trace`) of the interior trace and the
 * readouts, as physical fields and gradients.
 *
 * \details The conformal metric, conformal factor, lapse and shift are
 * copied from the interior, so that the boundary correction recovers the same
 * potentials, and \f$\tilde A=\frac12\mathcal T_Ha^*\f$ with the chart of
 * `checked_chart_from_physical`.
 */
void boundary_exterior_state(gsl::not_null<BoundaryFaceState*> exterior,
                             const BoundaryFaceState& interior,
                             const BoundaryReadoutValues& values,
                             const BoundaryReadoutFace& face, double f);

/*!
 * \brief Project the boundary readouts in place onto total angular degree
 * \f$J\le L-4\f$.
 *
 * \details With the round-sphere quadrature of the face mesh this is the
 * orthogonal projection onto the scalar harmonics for \f$-n^bC_b\f$ and
 * \f$G_t\f$, onto the vector harmonics (radial, gradient and curl, all with
 * total degree \f$J\f$) for the Cartesian covectors \f$C_i\f$ and \f$G_i\f$,
 * and onto the spin-two harmonics for the radiation pair. The latter is
 * embedded as the transverse-traceless tensor
 * \f$R_+(\hat\theta\hat\theta-\hat\phi\hat\phi)/\sqrt2
 * +R_\times(\hat\theta\hat\phi+\hat\phi\hat\theta)/\sqrt2\f$ of the round
 * frame, which is invariant under rotations of the round tangents together
 * with the physical screen of `BoundaryFrame`. Each projection is the native
 * tensor spherical-harmonic filter of `ShellFilterAngularSpaces` on the
 * Cartesian components; on transverse-traceless (radial-free) tensors and
 * vectors its range restricts to the spin-two (vector) harmonics, which are
 * resolved at this cutoff.
 */
void filter_boundary_readouts(gsl::not_null<BoundaryReadoutValues*> values,
                              const BoundaryReadoutFace& face);

/*!
 * \brief The inertial tangential derivatives of a target \f$Y\f$ given at
 * every face point, `result[point][i]`.
 *
 * \details Each Cartesian component of \f$Y\f$ (the chart velocities and the
 * gradients) is differentiated with the logical angular derivatives of
 * `ylm::Spherepack::gradient` and
 * `BoundaryReadoutFace::angular_inverse_jacobian`, the derivatives of the
 * volume mesh restricted to the face. Their normal component vanishes on the
 * round sphere.
 */
std::vector<std::array<TargetPoint, 3>> boundary_tangential_derivatives(
    const std::vector<TargetPoint>& targets, const BoundaryReadoutFace& face);

/*!
 * \brief The time derivatives of the boundary readouts at every face point
 * (`boundary_readout_time_derivatives`).
 *
 * \details The exterior trace is that of `exterior` (as recovered by the
 * boundary correction), its tangential derivatives are those of
 * `boundary_tangential_derivatives`, and the provisional target is
 * `volume_targets` of the exterior trace with these derivatives, the local
 * damping parameters and \f$K_0\f$ (unlifted). The fitted potential rates
 * follow from the finalized rates of the physical potentials,
 * \f$\dot H=\mathcal T_H^{-1}\tilde\gamma_t\f$.
 */
void boundary_readout_time_derivatives(
    gsl::not_null<BoundaryReadoutTimeDerivatives*> dt_values,
    const BoundaryFaceState& exterior,
    const tnsr::ii<DataVector, 3>& dt_conformal_metric,
    const Scalar<DataVector>& dt_conformal_factor,
    const Scalar<DataVector>& dt_lapse, const tnsr::I<DataVector, 3>& dt_shift,
    const Scalar<DataVector>& kappa_1, const Scalar<DataVector>& kappa_2,
    double kappa_3, const Scalar<DataVector>& eta,
    const Scalar<DataVector>& k_0, const BoundaryReadoutFace& face, double f);
}  // namespace Ccz4::GradientProjection
