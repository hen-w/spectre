// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Gsl.hpp"

/// \cond
namespace PUP {
class er;
}  // namespace PUP
namespace domain {
template <typename SourceFrame, typename TargetFrame, size_t Dim>
class CoordinateMapBase;
}  // namespace domain
template <size_t VolumeDim>
class ElementId;
template <size_t Dim, typename TargetFrame>
class ElementMap;
/// \endcond

namespace Ccz4::GradientProjection {
/*!
 * \brief The geometry of one right-hand side of a DG element and the
 * element-local operators valid for it.
 *
 * \details Write \f$x=F(t,X)\f$ for the grid-to-inertial map, with the
 * Jacobian \f$J^i{}_A=F^i{}_{,A}\f$, its inverse \f$K^A{}_i\f$, the mesh
 * velocity \f$v^i=\partial_tF^i\f$ and the velocity gradient
 * \f$B^i{}_j=\dot J^i{}_AK^A{}_j\f$, where the dot is the time derivative at
 * fixed grid coordinates (the time-space Hessian of the map). The inertial
 * derivative \f$D_i=K^A{}_iG_A\f$ of the time-independent grid derivative
 * \f$G_A\f$ then changes at fixed nodes as \f$(\dot D_i)u=-B^j{}_iD_ju\f$,
 * which `geometric_gradient_rate` returns.
 *
 * The reference operators (`Tags::LocalOperators`) are built for the grid
 * geometry. `update` selects the operators of the stage (`kind`) from the
 * structure of the grid-to-inertial map, never by comparing sampled Jacobians
 * against a tolerance. A map of the form
 * \f$F=s(|X|,t)\,Q(t)X+h(|X|)\,T(t)\f$ is recognized as a
 * `domain::CoordinateMap` consisting of one
 * `domain::CoordinateMaps::TimeDependent::RotScaleTrans` map; its rotation
 * \f$Q\f$ is rigid in every region, \f$s=E_a\f$, \f$h=1\f$ in the inner
 * region, \f$s=E_b\f$, \f$h=0\f$ in the outer region, and
 * \f$s=A+C/|X|\f$, \f$h=(R_{out}-|X|)/(R_{out}-R_{in})\f$ in the
 * transition region, where \f$C=0\f$ if \f$E_a\f$ and \f$E_b\f$ are the
 * same function of time.
 *
 * - `Kind::Static`: on a static mesh (identity grid-to-inertial map) there is
 *   no mesh velocity and the reference operators are the operators of the
 *   stage.
 * - `Kind::Similarity`: a `RotScaleTrans` map whose scale is uniform and
 *   whose translation is rigid or absent: the inner and the outer region, and
 *   the transition region without translation and with no expansion or the
 *   same function of time for both scales. Then \f$J=J_0=sQ\f$ at all
 *   points, evaluated from the functions of time of the map, and the stage
 *   geometry is a similarity of the reference geometry:
 *   \f$D_i=Q_{iA}G_A/s\f$ and the mass is \f$s^3\f$ times the reference
 *   mass. The filters of the reference operators are unchanged (they are
 *   invariant under a common positive mass factor), and the fit with the
 *   inertial targets \f$q^*_i\f$ has the solution of the reference fit with
 *   the grid targets \f$J_0{}^i{}_Aq^*_i\f$, including the completion from
 *   the provisional rates. No operator is built. It is an `ERROR` if
 *   \f$s\le0\f$.
 * - `Kind::ConcentricShell`: a spherical-harmonic shell certified by
 *   `is_centered_grid_shell` as a complete round grid shell about the origin,
 *   in the transition region of a `RotScaleTrans` map with two differently
 *   named scale functions of time and without translation. The center of the
 *   grid shell is that of the map, so the stage geometry is a round shell
 *   about the origin with radius \f$A|X|+C\f$, and the operators are built
 *   by `LocalOperators::concentric_shell` from the inverse Jacobian and its
 *   determinant. This happens at every update, also at a repeated time and
 *   when the two scales agree: only the radial profiles, the radial factors
 *   of the fit and the radial data of the separable shell filters are built,
 *   while the angular eigensystem and the angular filter spaces are cached
 *   for each \f$L\f$.
 * - `Kind::General`: any other map or element, in particular the transition
 *   region of a `RotScaleTrans` map with a translation, whose taper
 *   \f$h(|X|)\f$ deforms the shell, and a shell that is not certified. The
 *   operators are built for the current inertial geometry from the inverse
 *   Jacobian and its determinant at every update. Both shell filters use
 *   the full quadrature mass.
 *
 * The velocity gradient is evaluated from the Hessian of the map at every
 * update of a moving mesh, also for a similarity. Only the operators of the
 * last update are kept and serialized with the stage geometry.
 *
 * On a spherical-harmonic shell of a moving mesh, `shell_rotation` is the
 * rotation \f$Q\f$ of the grid axes, which the shell filters need because
 * their vector and tensor harmonic bases are tabulated in grid axes. For a
 * `RotScaleTrans` map, \f$Q\f$ is evaluated from the rotation function of
 * time of the map (the identity without rotation); then \f$Jt=sQt\f$ for
 * every vector \f$t\perp X\f$, in all regions and with a translation. For
 * any other map (with the general operators) \f$Q\f$ is taken from the
 * tangential Jacobian: at each node, with \f$n=X/|X|\f$ and an orthonormal
 * pair \f$t_1,t_2\perp n\f$ with \f$t_1\times t_2=n\f$,
 * \f$Qt_k=Jt_k/s\f$ and \f$Qn=Qt_1\times Qt_2\f$, and it is an `ERROR` if
 * \f$Jt_1\f$ and \f$Jt_2\f$ are not orthogonal with equal norms, or the
 * rotations of the nodes differ, by more than `rotation_tolerance` (relative
 * to \f$s\f$). This check only validates the map; it does not select
 * operators.
 */
class StageGeometry {
 public:
  /// The operators of a stage, see the class documentation.
  enum class Kind { Static, Similarity, ConcentricShell, General };

  /// The largest deviation, relative to the scale, of the tangential
  /// Jacobian of a moving shell under a map other than `RotScaleTrans` from a
  /// scaled rotation common to all nodes, see the class documentation.
  static constexpr double rotation_tolerance = 1.0e-11;

  StageGeometry() = default;

  /*!
   * \brief Classify and store the geometry of the stage, see the class
   * documentation.
   *
   * \details The arguments are the domain quantities of the element at the
   * stage time: its id and logical-to-grid map (to certify a concentric
   * shell), the grid-to-inertial map (whose structure selects the kind, and
   * whose functions of time give \f$s\f$ and \f$Q\f$), the grid
   * coordinates and the grid-to-inertial inverse Jacobian (for the velocity
   * gradient from the time-space Hessian), the mesh velocity (disengaged on
   * a static mesh), and the logical-to-inertial inverse Jacobian and its
   * determinant (to build the current operators).
   */
  void update(
      const LocalOperators& reference_operators, const Mesh<3>& mesh,
      const ElementId<3>& element_id,
      const ElementMap<3, Frame::Grid>& element_map,
      const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>&
          grid_to_inertial_map,
      const tnsr::I<DataVector, 3, Frame::Grid>& grid_coordinates, double time,
      const domain::FunctionsOfTimeMap& functions_of_time,
      const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity,
      const InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>&
          grid_to_inertial_inverse_jacobian,
      const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                            Frame::Inertial>& inverse_jacobian,
      const Scalar<DataVector>& det_inverse_jacobian);

  /// The kind of geometry of the last `update`, see the class documentation.
  Kind kind() const;

  /// Whether the mesh moves (the grid-to-inertial map is not the identity).
  bool is_moving() const { return mesh_velocity_.has_value(); }

  /// The mesh velocity \f$v^i\f$, disengaged on a static mesh.
  const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity() const {
    return mesh_velocity_;
  }

  /// The velocity gradient \f$B^i{}_j\f$. It is an `ERROR` on a static
  /// mesh.
  const tnsr::Ij<DataVector, 3>& velocity_gradient() const;

  /// The constant Jacobian \f$J_0{}^i{}_A=sQ^i{}_A\f$ (at index \f$i+3A\f$)
  /// of a `Kind::Similarity`, disengaged otherwise.
  const std::optional<std::array<double, 9>>& similarity_jacobian() const {
    return similarity_jacobian_;
  }

  /// The rotation \f$Q^i{}_A\f$ (at index \f$i+3A\f$) of the grid axes
  /// of a spherical-harmonic shell on a moving mesh, see the class
  /// documentation; disengaged on a static mesh and on other elements.
  const std::optional<std::array<double, 9>>& shell_rotation() const {
    return shell_rotation_;
  }

  /// Whether the stage uses operators built for the current geometry
  /// (`Kind::ConcentricShell` and `Kind::General`), which the last `update`
  /// built.
  bool uses_current_operators() const;

  /// The operators whose filters act on the stage state: the reference
  /// operators unless `uses_current_operators()`.
  const LocalOperators& filter_operators(
      const LocalOperators& reference_operators) const;

  /// \f$g_i=(\dot D_i)u=-B^j{}_iq_j\f$ for the gradients \f$q_i=D_iu\f$ of
  /// the potentials; zero on a static mesh.
  void geometric_gradient_rate(
      gsl::not_null<::Ccz4::fd::Tags::PotentialGradients::type*> result,
      const ::Ccz4::fd::Tags::PotentialGradients::type& q) const;

  /*!
   * \brief `LocalOperators::fit_from_provisional` of the stage: with the
   * reference operators on a static mesh, with the reference operators and
   * the grid targets \f$J_0{}^i{}_Aq^*_i\f$ for a similarity, and with the
   * current operators otherwise.
   */
  template <size_t NumberOfFields>
  void fit_from_provisional(
      const LocalOperators& reference_operators,
      gsl::not_null<std::array<DataVector, NumberOfFields>*> fields,
      const std::array<std::array<const DataVector*, NumberOfFields>, 3>&
          gradient_targets,
      const std::array<const DataVector*, NumberOfFields>& provisional_rates)
      const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

 private:
  std::optional<tnsr::I<DataVector, 3>> mesh_velocity_{};
  tnsr::Ij<DataVector, 3> velocity_gradient_{};
  std::optional<std::array<double, 9>> similarity_jacobian_{};
  std::optional<std::array<double, 9>> shell_rotation_{};
  // The operators built for the geometry of the last update.
  std::optional<LocalOperators> current_operators_{};
};

/*!
 * \brief Whether the element is a complete round shell about the grid
 * origin: its logical-to-grid block map is exactly that of the
 * spherical-harmonic shells of the domain creators,
 * `domain::CoordinateMap<Frame::BlockLogical, Frame::Grid,
 * ProductOf2Maps<Interval, Identity<2>>, SphericalToCartesianPfaffian>`
 * (a radial interval and the angles mapped to Cartesian coordinates about the
 * origin), and the element is not refined in the angular directions (any
 * radial refinement).
 *
 * \details This is a structural certificate; any other block map, also one
 * that describes a centered shell, is not certified.
 */
bool is_centered_grid_shell(const ElementId<3>& element_id,
                            const ElementMap<3, Frame::Grid>& element_map);
}  // namespace Ccz4::GradientProjection
