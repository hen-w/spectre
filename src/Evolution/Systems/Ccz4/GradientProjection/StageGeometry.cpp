// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/StageGeometry.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <pup.h>
#include <string>
#include <tuple>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/Interval.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/SphericalToCartesianPfaffian.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotationMatrixHelpers.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/SegmentId.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace Ccz4::GradientProjection {
namespace {
using RotScaleTrans = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;
using RotScaleTransMap =
    domain::CoordinateMap<Frame::Grid, Frame::Inertial, RotScaleTrans>;
using GridShellMap = domain::CoordinateMap<
    Frame::BlockLogical, Frame::Grid,
    domain::CoordinateMaps::ProductOf2Maps<domain::CoordinateMaps::Interval,
                                           domain::CoordinateMaps::Identity<2>>,
    domain::CoordinateMaps::SphericalToCartesianPfaffian>;

// The rotation Q (at index i + 3 A) of a map whose Jacobian is J t = s Q t
// for every t perpendicular to X, with the same Q at all nodes, from the
// tangential Jacobian; an ERROR otherwise.
std::array<double, 9> extract_shell_rotation(
    const tnsr::I<DataVector, 3, Frame::Grid>& grid_coordinates,
    const Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial>& jacobian) {
  using Vector3 = std::array<double, 3>;
  const auto cross = [](const Vector3& x, const Vector3& y) {
    return Vector3{{x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2],
                    x[0] * y[1] - x[1] * y[0]}};
  };
  const auto dot = [](const Vector3& x, const Vector3& y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  const double tolerance = StageGeometry::rotation_tolerance;
  const size_t number_of_points = get<0>(grid_coordinates).size();
  std::array<double, 9> rotation_0{};
  for (size_t p = 0; p < number_of_points; ++p) {
    Vector3 n{{get<0>(grid_coordinates)[p], get<1>(grid_coordinates)[p],
               get<2>(grid_coordinates)[p]}};
    const double radius = std::sqrt(dot(n, n));
    if (not(radius > 0.0)) {
      ERROR("The rotation of a moving shell needs nonzero grid radii.");
    }
    for (double& component : n) {
      component /= radius;
    }
    // The coordinate axis least aligned with n, orthogonalized.
    size_t axis = 0;
    for (size_t a = 1; a < 3; ++a) {
      if (std::abs(gsl::at(n, a)) < std::abs(gsl::at(n, axis))) {
        axis = a;
      }
    }
    Vector3 t1{};
    gsl::at(t1, axis) = 1.0;
    const double projection = gsl::at(n, axis);
    for (size_t a = 0; a < 3; ++a) {
      gsl::at(t1, a) -= projection * gsl::at(n, a);
    }
    const double t1_norm = std::sqrt(dot(t1, t1));
    for (double& component : t1) {
      component /= t1_norm;
    }
    const Vector3 t2 = cross(n, t1);
    Vector3 image_1{};
    Vector3 image_2{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < 3; ++a) {
        gsl::at(image_1, i) += jacobian.get(i, a)[p] * gsl::at(t1, a);
        gsl::at(image_2, i) += jacobian.get(i, a)[p] * gsl::at(t2, a);
      }
    }
    const double norm_1 = dot(image_1, image_1);
    const double norm_2 = dot(image_2, image_2);
    const double scale_squared = 0.5 * (norm_1 + norm_2);
    if (not(scale_squared > 0.0) or
        std::abs(norm_1 - scale_squared) > tolerance * scale_squared or
        std::abs(dot(image_1, image_2)) > tolerance * scale_squared) {
      ERROR(
          "The grid-to-inertial Jacobian of a moving spherical-harmonic "
          "shell is not a scaled rotation on the tangent plane of the grid "
          "sphere at the grid point "
          << n[0] * radius << ", " << n[1] * radius << ", " << n[2] * radius
          << ": the squared norms of the images of two orthonormal tangent "
             "vectors are "
          << norm_1 << " and " << norm_2 << " and their inner product is "
          << dot(image_1, image_2)
          << ". The shell filters support only maps of the form "
             "s(|X|,t) Q(t) X + h(|X|) T(t).");
    }
    const double scale = std::sqrt(scale_squared);
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(image_1, i) /= scale;
      gsl::at(image_2, i) /= scale;
    }
    const Vector3 image_n = cross(image_1, image_2);
    std::array<double, 9> rotation{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < 3; ++a) {
        gsl::at(rotation, i + 3 * a) = gsl::at(image_1, i) * gsl::at(t1, a) +
                                       gsl::at(image_2, i) * gsl::at(t2, a) +
                                       gsl::at(image_n, i) * gsl::at(n, a);
      }
    }
    if (p == 0) {
      rotation_0 = rotation;
      continue;
    }
    for (size_t k = 0; k < 9; ++k) {
      if (std::abs(gsl::at(rotation, k) - gsl::at(rotation_0, k)) > tolerance) {
        ERROR(
            "The rotation of the grid axes of a moving spherical-harmonic "
            "shell differs between grid points: entry "
            << k << " is " << gsl::at(rotation_0, k) << " at the first point "
            << "and " << gsl::at(rotation, k) << " at the grid point "
            << n[0] * radius << ", " << n[1] * radius << ", " << n[2] * radius
            << ". The shell filters support only maps of the form "
               "s(|X|,t) Q(t) X + h(|X|) T(t).");
      }
    }
  }
  return rotation_0;
}
}  // namespace

bool is_centered_grid_shell(const ElementId<3>& element_id,
                            const ElementMap<3, Frame::Grid>& element_map) {
  return element_id.segment_id(1).refinement_level() == 0 and
         element_id.segment_id(2).refinement_level() == 0 and
         dynamic_cast<const GridShellMap*>(&element_map.block_map()) != nullptr;
}

void StageGeometry::update(
    const LocalOperators& reference_operators, const Mesh<3>& mesh,
    const ElementId<3>& element_id,
    const ElementMap<3, Frame::Grid>& element_map,
    const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>&
        grid_to_inertial_map,
    const tnsr::I<DataVector, 3, Frame::Grid>& grid_coordinates,
    const double time, const domain::FunctionsOfTimeMap& functions_of_time,
    const std::optional<tnsr::I<DataVector, 3>>& mesh_velocity,
    const InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>&
        grid_to_inertial_inverse_jacobian,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const Scalar<DataVector>& det_inverse_jacobian) {
  reference_operators.check_mesh(mesh);
  similarity_jacobian_.reset();
  shell_rotation_.reset();
  current_operators_.reset();
  if (not mesh_velocity.has_value()) {
    // The domain's convention for an identity grid-to-inertial map.
    mesh_velocity_.reset();
    return;
  }
  const size_t number_of_points = mesh.number_of_grid_points();
  mesh_velocity_ = *mesh_velocity;
  // B^i_j = dt(J^i_A) K^A_j from the time-space Hessian of the map.
  const auto dt_jacobian = grid_to_inertial_map.hessian_time_space(
      grid_coordinates, time, functions_of_time);
  velocity_gradient_ = tnsr::Ij<DataVector, 3>{number_of_points};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      DataVector& component = velocity_gradient_.get(i, j);
      component =
          dt_jacobian.get(i, 0) * grid_to_inertial_inverse_jacobian.get(0, j);
      for (size_t a = 1; a < 3; ++a) {
        component +=
            dt_jacobian.get(i, a) * grid_to_inertial_inverse_jacobian.get(a, j);
      }
    }
  }

  const bool spherical_shell = reference_operators.is_spherical_shell();
  const size_t shell_angular_modes_to_kill =
      reference_operators.shell_angular_modes_to_kill();
  const auto build_general_operators = [&]() {
    current_operators_.emplace(mesh, inverse_jacobian, det_inverse_jacobian,
                               shell_angular_modes_to_kill,
                               LocalOperators::ShellFilterPolicy::General);
  };
  const auto* const rot_scale_trans_map =
      dynamic_cast<const RotScaleTransMap*>(&grid_to_inertial_map);
  if (rot_scale_trans_map == nullptr) {
    // No analytic rotation: the rotation of the grid axes of a shell from its
    // tangential Jacobian, validated at every node.
    if (spherical_shell) {
      shell_rotation_ = extract_shell_rotation(
          grid_coordinates, grid_to_inertial_map.jacobian(
                                grid_coordinates, time, functions_of_time));
    }
    build_general_operators();
    return;
  }
  const RotScaleTrans& map = std::get<0>(rot_scale_trans_map->maps());

  // Q^i_A (at index i + 3 A), rigid in all regions.
  std::array<double, 9> rotation{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
  if (map.rot_f_of_t_name().has_value()) {
    const Matrix rotation_matrix_of_t = rotation_matrix<3>(
        time, *functions_of_time.at(map.rot_f_of_t_name().value()));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < 3; ++a) {
        gsl::at(rotation, i + 3 * a) = rotation_matrix_of_t(i, a);
      }
    }
  }
  if (spherical_shell) {
    shell_rotation_ = rotation;
  }

  const std::optional<std::string>& scale_a = map.scale_a_f_of_t_name();
  const std::optional<std::string>& scale_b = map.scale_b_f_of_t_name();
  const bool transition =
      map.region() == RotScaleTrans::BlockRegion::Transition;
  // The translation is rigid in the inner region and absent in the outer
  // region; the transition region tapers it.
  const bool tapered_translation =
      transition and map.trans_f_of_t_name().has_value();
  const bool two_scales =
      transition and scale_a.has_value() and scale_a.value() != scale_b.value();
  if (not(tapered_translation or two_scales)) {
    // s = E_b in the outer region and E_a otherwise (E_a = E_b in a
    // transition region with one scale function of time).
    double scale = 1.0;
    if (scale_a.has_value()) {
      scale = functions_of_time
                  .at(map.region() == RotScaleTrans::BlockRegion::Outer
                          ? scale_b.value()
                          : scale_a.value())
                  ->func(time)[0][0];
    }
    if (not(scale > 0.0)) {
      ERROR(
          "The scale of the grid-to-inertial RotScaleTrans map must be "
          "positive, but it is "
          << scale << " at time " << time);
    }
    similarity_jacobian_ = rotation;
    for (double& entry : *similarity_jacobian_) {
      entry *= scale;
    }
    return;
  }
  if (spherical_shell and not tapered_translation and
      is_centered_grid_shell(element_id, element_map)) {
    current_operators_ = LocalOperators::concentric_shell(
        mesh, inverse_jacobian, det_inverse_jacobian,
        shell_angular_modes_to_kill);
    return;
  }
  build_general_operators();
}

StageGeometry::Kind StageGeometry::kind() const {
  if (not is_moving()) {
    return Kind::Static;
  }
  if (similarity_jacobian_.has_value()) {
    return Kind::Similarity;
  }
  ASSERT(current_operators_.has_value(),
         "The current operators of a moving stage were not built.");
  return current_operators_->separable_shell_fit() ? Kind::ConcentricShell
                                                   : Kind::General;
}

const tnsr::Ij<DataVector, 3>& StageGeometry::velocity_gradient() const {
  if (not is_moving()) {
    ERROR("The velocity gradient is only defined on a moving mesh.");
  }
  return velocity_gradient_;
}

bool StageGeometry::uses_current_operators() const {
  return current_operators_.has_value();
}

const LocalOperators& StageGeometry::filter_operators(
    const LocalOperators& reference_operators) const {
  if (uses_current_operators()) {
    ASSERT(current_operators_.has_value(),
           "The current operators were not built.");
    return *current_operators_;
  }
  return reference_operators;
}

void StageGeometry::geometric_gradient_rate(
    const gsl::not_null<::Ccz4::fd::Tags::PotentialGradients::type*> result,
    const ::Ccz4::fd::Tags::PotentialGradients::type& q) const {
  const size_t number_of_points = q.get(0, 0).size();
  *result = ::Ccz4::fd::Tags::PotentialGradients::type{number_of_points, 0.0};
  if (not is_moving()) {
    return;
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < number_of_potentials; ++a) {
      DataVector& component = result->get(i, a);
      for (size_t j = 0; j < 3; ++j) {
        component -= velocity_gradient_.get(j, i) * q.get(j, a);
      }
    }
  }
}

template <size_t NumberOfFields>
void StageGeometry::fit_from_provisional(
    const LocalOperators& reference_operators,
    const gsl::not_null<std::array<DataVector, NumberOfFields>*> fields,
    const std::array<std::array<const DataVector*, NumberOfFields>, 3>&
        gradient_targets,
    const std::array<const DataVector*, NumberOfFields>& provisional_rates)
    const {
  if (uses_current_operators()) {
    ASSERT(current_operators_.has_value(),
           "The current operators were not built.");
    current_operators_->fit_from_provisional(fields, gradient_targets,
                                             provisional_rates);
    return;
  }
  if (not similarity_jacobian_.has_value()) {
    reference_operators.fit_from_provisional(fields, gradient_targets,
                                             provisional_rates);
    return;
  }
  // The grid targets J_0^i_A q*_i of the reference fit.
  std::array<std::array<DataVector, NumberOfFields>, 3> grid_targets{};
  std::array<std::array<const DataVector*, NumberOfFields>, 3>
      grid_target_pointers{};
  for (size_t a = 0; a < 3; ++a) {
    for (size_t field = 0; field < NumberOfFields; ++field) {
      DataVector& target = gsl::at(gsl::at(grid_targets, a), field);
      target = gsl::at(*similarity_jacobian_, 3 * a) *
               *gsl::at(gradient_targets[0], field);
      for (size_t i = 1; i < 3; ++i) {
        target += gsl::at(*similarity_jacobian_, i + 3 * a) *
                  *gsl::at(gsl::at(gradient_targets, i), field);
      }
      gsl::at(gsl::at(grid_target_pointers, a), field) = &target;
    }
  }
  reference_operators.fit_from_provisional(fields, grid_target_pointers,
                                           provisional_rates);
}

void StageGeometry::pup(PUP::er& p) {
  p | mesh_velocity_;
  p | velocity_gradient_;
  p | similarity_jacobian_;
  p | shell_rotation_;
  p | current_operators_;
}

template void StageGeometry::fit_from_provisional<1>(
    const LocalOperators&, gsl::not_null<std::array<DataVector, 1>*>,
    const std::array<std::array<const DataVector*, 1>, 3>&,
    const std::array<const DataVector*, 1>&) const;
template void StageGeometry::fit_from_provisional<number_of_potentials>(
    const LocalOperators&,
    gsl::not_null<std::array<DataVector, number_of_potentials>*>,
    const std::array<std::array<const DataVector*, number_of_potentials>, 3>&,
    const std::array<const DataVector*, number_of_potentials>&) const;
}  // namespace Ccz4::GradientProjection
