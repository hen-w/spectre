// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/CoordinateMaps/Identity.hpp"
#include "Domain/CoordinateMaps/Interval.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/SphericalToCartesianPfaffian.hpp"
#include "Domain/CoordinateMaps/TimeDependent/RotScaleTrans.hpp"
#include "Domain/CoordinateMaps/Wedge.hpp"
#include "Domain/ElementMap.hpp"
#include "Domain/FunctionsOfTime/FunctionOfTime.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Initialize.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/StageGeometry.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Utilities/Gsl.hpp"

/// Moving-mesh fixtures of the gradient-projection tests: RotScaleTrans maps
/// and functions of time, reference (grid) element geometries and the stage
/// quantities the domain tags provide for them.
namespace TestHelpers::Ccz4GradientProjection {
using FunctionsOfTimeMap = std::unordered_map<
    std::string, std::unique_ptr<domain::FunctionsOfTime::FunctionOfTime>>;
using RotScaleTrans = domain::CoordinateMaps::TimeDependent::RotScaleTrans<3>;

// Rotation, unequal time-dependent expansions and an accelerating
// translation.
inline FunctionsOfTimeMap moving_functions_of_time() {
  FunctionsOfTimeMap result{};
  using Polynomial = domain::FunctionsOfTime::PiecewisePolynomial<2>;
  result["ExpansionA"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{1.0}, {0.2}, {-0.1}}}, 10.0);
  result["ExpansionB"] = std::make_unique<Polynomial>(
      0.0, std::array<DataVector, 3>{{{1.0}, {-0.05}, {0.02}}}, 10.0);
  result["Rotation"] =
      std::make_unique<domain::FunctionsOfTime::QuaternionFunctionOfTime<2>>(
          0.0, std::array<DataVector, 1>{DataVector{{1.0, 0.0, 0.0, 0.0}}},
          std::array<DataVector, 3>{
              {{0.0, 0.0, 0.0}, {0.4, -0.3, 0.8}, {0.1, 0.2, -0.1}}},
          10.0);
  result["Translation"] = std::make_unique<Polynomial>(
      0.0,
      std::array<DataVector, 3>{
          {{0.0, 0.0, 0.0}, {0.3, -0.2, 0.1}, {0.1, 0.05, -0.2}}},
      10.0);
  return result;
}

// A grid-to-inertial map of one RotScaleTrans map with inner and outer radii
// 1 and 9.
inline std::unique_ptr<
    domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>>
rot_scale_trans_map(
    std::optional<std::pair<std::string, std::string>> scale_names,
    std::optional<std::string> rotation_name,
    std::optional<std::string> translation_name,
    const RotScaleTrans::BlockRegion region) {
  return domain::make_coordinate_map_base<Frame::Grid, Frame::Inertial>(
      RotScaleTrans{std::move(scale_names), std::move(rotation_name),
                    std::move(translation_name), 1.0, 9.0, region});
}

inline std::unique_ptr<
    domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>>
moving_map(const RotScaleTrans::BlockRegion region,
           const bool with_translation) {
  return rot_scale_trans_map(
      std::pair<std::string, std::string>{"ExpansionA", "ExpansionB"},
      "Rotation",
      with_translation ? std::optional<std::string>{"Translation"}
                       : std::nullopt,
      region);
}

// The reference (grid) geometry of an element and the stage quantities of a
// grid-to-inertial map at a time, as the domain tags provide them. The grid
// coordinates and the inverse Jacobian are those of the element map (shared,
// so that the fixture is copyable).
struct ReferenceGeometry {
  Mesh<3> mesh;
  ElementId<3> element_id;
  std::shared_ptr<const ElementMap<3, Frame::Grid>> element_map;
  tnsr::I<DataVector, 3, Frame::Grid> grid_coordinates;
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>
      inverse_jacobian;
};

inline ReferenceGeometry reference_geometry(
    const Mesh<3>& mesh, const ElementId<3>& element_id,
    std::unique_ptr<
        domain::CoordinateMapBase<Frame::BlockLogical, Frame::Grid, 3>>
        block_map) {
  ReferenceGeometry result{mesh,
                           element_id,
                           std::make_shared<const ElementMap<3, Frame::Grid>>(
                               element_id, std::move(block_map)),
                           {},
                           {}};
  const auto logical = logical_coordinates(mesh);
  result.grid_coordinates = (*result.element_map)(logical);
  result.inverse_jacobian = result.element_map->inv_jacobian(logical);
  return result;
}

struct StageQuantities {
  std::optional<tnsr::I<DataVector, 3>> mesh_velocity;
  Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial> jacobian;
  InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>
      grid_inverse_jacobian;
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>
      inverse_jacobian;
  Scalar<DataVector> det_inverse_jacobian;
};

inline StageQuantities stage_quantities(
    const ReferenceGeometry& reference,
    const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>& map,
    const double time, const FunctionsOfTimeMap& functions_of_time) {
  const size_t n = reference.mesh.number_of_grid_points();
  StageQuantities result{};
  if (map.is_identity()) {
    result.jacobian =
        Jacobian<DataVector, 3, Frame::Grid, Frame::Inertial>{n, 0.0};
    result.grid_inverse_jacobian =
        InverseJacobian<DataVector, 3, Frame::Grid, Frame::Inertial>{n, 0.0};
    for (size_t i = 0; i < 3; ++i) {
      result.jacobian.get(i, i) = 1.0;
      result.grid_inverse_jacobian.get(i, i) = 1.0;
    }
  } else {
    auto [coordinates, inverse_jacobian, jacobian, velocity] =
        map.coords_frame_velocity_jacobians(reference.grid_coordinates, time,
                                            functions_of_time);
    result.mesh_velocity = std::move(velocity);
    result.jacobian = std::move(jacobian);
    result.grid_inverse_jacobian = std::move(inverse_jacobian);
  }
  result.inverse_jacobian =
      InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>{
          n, 0.0};
  for (size_t a = 0; a < 3; ++a) {
    for (size_t i = 0; i < 3; ++i) {
      for (size_t b = 0; b < 3; ++b) {
        result.inverse_jacobian.get(a, i) +=
            reference.inverse_jacobian.get(a, b) *
            result.grid_inverse_jacobian.get(b, i);
      }
    }
  }
  result.det_inverse_jacobian = determinant(result.inverse_jacobian);
  return result;
}

inline void update(
    const gsl::not_null<gp::StageGeometry*> stage,
    const gp::LocalOperators& reference_operators,
    const ReferenceGeometry& reference,
    const domain::CoordinateMapBase<Frame::Grid, Frame::Inertial, 3>& map,
    const double time, const FunctionsOfTimeMap& functions_of_time) {
  const StageQuantities quantities =
      stage_quantities(reference, map, time, functions_of_time);
  stage->update(reference_operators, reference.mesh, reference.element_id,
                *reference.element_map, map, reference.grid_coordinates, time,
                functions_of_time, quantities.mesh_velocity,
                quantities.grid_inverse_jacobian, quantities.inverse_jacobian,
                quantities.det_inverse_jacobian);
}

// A curved tensor-product element: a wedge with flat faces between the
// distances 2 and 4 from the origin, whose coordinates are polynomials of
// degree two in the logical coordinates.
inline ReferenceGeometry curved_element() {
  return reference_geometry(
      Mesh<3>{{{4, 5, 4}},
              Spectral::Basis::Legendre,
              Spectral::Quadrature::GaussLobatto},
      ElementId<3>{0},
      domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
          domain::CoordinateMaps::Wedge<3>{
              2.0, 4.0, 0.0, 0.0, OrientationMap<3>::create_aligned(), false}));
}

// The mesh of a spherical-harmonic shell element.
inline Mesh<3> shell_mesh(const size_t radial_size, const size_t l_max) {
  return Mesh<3>{
      {{radial_size, l_max + 1, 2 * l_max + 1}},
      {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
        Spectral::Basis::SphericalHarmonic}},
      {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
        Spectral::Quadrature::Equiangular}}};
}

// The block map of the spherical-harmonic shells of the domain creators,
// radii 1.2 to 3.1.
inline std::unique_ptr<
    domain::CoordinateMapBase<Frame::BlockLogical, Frame::Grid, 3>>
grid_shell_block_map() {
  using Interval = domain::CoordinateMaps::Interval;
  using Identity2D = domain::CoordinateMaps::Identity<2>;
  return domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Grid>(
      domain::CoordinateMaps::ProductOf2Maps<Interval, Identity2D>{
          Interval{-1.0, 1.0, 1.2, 3.1,
                   domain::CoordinateMaps::Distribution::Linear, 0.0},
          Identity2D{}},
      domain::CoordinateMaps::SphericalToCartesianPfaffian{});
}

// A round shell element of the shell block of radii 1.2 to 3.1 (the whole
// block unless `element_id` refines it radially).
inline ReferenceGeometry shell_element(
    const size_t l_max = 6, const ElementId<3>& element_id = ElementId<3>{0}) {
  return reference_geometry(shell_mesh(4, l_max), element_id,
                            grid_shell_block_map());
}

inline gp::LocalOperators reference_operators(
    const ReferenceGeometry& reference) {
  gp::LocalOperators result{};
  gp::InitializeLocalOperators::apply(make_not_null(&result), reference.mesh,
                                      reference.inverse_jacobian, 2);
  return result;
}

}  // namespace TestHelpers::Ccz4GradientProjection
