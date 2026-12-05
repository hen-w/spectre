// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <pup.h>
#include <pup_stl.h>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/SimpleSparseMatrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadouts.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TimeDerivative.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Assert.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace Ccz4::GradientProjection {
namespace {
// The relative tolerance of the round-sphere checks of the face geometry.
constexpr double face_geometry_tolerance = 1.0e-10;
constexpr size_t angular_bands_to_remove = 4;

template <typename TagsList>
void set_readout_components(const gsl::not_null<Variables<TagsList>*> values,
                            const size_t point,
                            const BoundaryReadoutVector& readouts) {
  static_assert(Variables<TagsList>::number_of_independent_components ==
                number_of_boundary_readouts);
  // The readout tags and their dt prefixes have the same component-major
  // layout.
  const size_t stride = values->number_of_grid_points();
  ASSERT(point < stride, "Invalid boundary readout point " << point);
  const gsl::span<double> data{values->data(), values->size()};
  for (size_t k = 0; k < readouts.size(); ++k) {
    data[k * stride + point] = gsl::at(readouts, k);
  }
}

// The chart potentials, the target (chart velocities and gradients) and the
// chart of `checked_chart_from_physical` at a face point.
struct FacePoint {
  PotentialVector u{};
  TargetPoint y{};
  LogMetricChart physical_chart{};
};

FacePoint face_point(const BoundaryFaceState& state, const size_t point) {
  FacePoint result{};
  checked_chart_from_physical(
      make_not_null(&result.u), make_not_null(&result.y.w),
      make_not_null(&result.physical_chart), physical_state_at(state, point),
      "constraint-radiation-preserving face");
  result.y.q = gradients_at(get<Tags::PotentialGradients>(state), point);
  return result;
}

// Applies the native filter I + Delta to the nodal Cartesian components
// `fields` of one tensor on the face.
void apply_native_filter(const std::vector<DataVector*>& fields,
                         const SimpleSparseMatrix& native_filter,
                         const ylm::Spherepack& ylm) {
  const size_t spectral_size = ylm.spectral_size();
  std::vector<double> spectral(fields.size() * spectral_size);
  for (size_t c = 0; c < fields.size(); ++c) {
    ylm.phys_to_spec(
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        make_not_null(spectral.data() + c * spectral_size),
        make_not_null(static_cast<const double*>(fields[c]->data())));
  }
  std::vector<double> filtered = spectral;
  native_filter.increment_multiply_on_right(make_not_null(&filtered), 0, 1,
                                            spectral, 0, 1);
  for (size_t c = 0; c < fields.size(); ++c) {
    ylm.spec_to_phys(
        make_not_null(fields[c]->data()),
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        make_not_null(
            static_cast<const double*>(filtered.data() + c * spectral_size)));
  }
}
}  // namespace

BoundaryPointGeometry BoundaryReadoutFace::point_geometry(
    const size_t point) const {
  BoundaryPointGeometry result{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(result.normal, i) = normal.get(i)[point];
    gsl::at(result.tangents[0], i) = tangents[0].get(i)[point];
    gsl::at(result.tangents[1], i) = tangents[1].get(i)[point];
  }
  result.radius = radius;
  return result;
}

void BoundaryReadoutFace::pup(PUP::er& p) {
  p | direction;
  p | mesh;
  p | radius;
  p | normal;
  p | tangents;
  p | angular_inverse_jacobian;
}

bool operator==(const BoundaryReadoutFace& lhs,
                const BoundaryReadoutFace& rhs) {
  return lhs.direction == rhs.direction and lhs.mesh == rhs.mesh and
         lhs.radius == rhs.radius and lhs.normal == rhs.normal and
         lhs.tangents == rhs.tangents and
         lhs.angular_inverse_jacobian == rhs.angular_inverse_jacobian;
}

bool operator!=(const BoundaryReadoutFace& lhs,
                const BoundaryReadoutFace& rhs) {
  return not(lhs == rhs);
}

BoundaryReadoutFace make_boundary_readout_face(
    const Direction<3>& direction, const Mesh<3>& mesh,
    const tnsr::I<DataVector, 3>& inertial_coordinates,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical,
                          Frame::Inertial>& inverse_jacobian,
    const ElementId<3>& element_id) {
  if (direction != Direction<3>::upper_xi()) {
    ERROR(
        "The constraint-radiation-preserving boundary condition is "
        "supported only on the upper radial face of a spherical-harmonic "
        "shell, but is imposed in direction "
        << direction << " of element " << element_id);
  }
  if (mesh.basis(0) != Spectral::Basis::Legendre or
      mesh.quadrature(0) != Spectral::Quadrature::GaussLobatto or
      mesh.basis(1) != Spectral::Basis::SphericalHarmonic or
      mesh.basis(2) != Spectral::Basis::SphericalHarmonic or
      mesh.quadrature(1) != Spectral::Quadrature::Gauss or
      mesh.quadrature(2) != Spectral::Quadrature::Equiangular or
      mesh.extents(1) <= angular_bands_to_remove or
      mesh.extents(2) != 2 * mesh.extents(1) - 1) {
    ERROR(
        "The constraint-radiation-preserving boundary condition requires "
        "a radial Legendre-Gauss-Lobatto and angular spherical-harmonic "
        "mesh with (L + 1, 2 L + 1) Gauss and equiangular points, L >= 4, "
        "but element "
        << element_id << " has the mesh " << mesh);
  }
  const size_t l_max = mesh.extents(1) - 1;
  BoundaryReadoutFace face{};
  face.direction = direction;
  face.mesh = mesh.slice_away(0);
  const size_t number_of_points = face.mesh.number_of_grid_points();
  const size_t radial_size = mesh.extents(0);
  const auto volume_index = [radial_size](const size_t point) {
    return radial_size - 1 + radial_size * point;
  };
  const ylm::Spherepack& ylm = ylm::get_spherepack_cache(l_max);
  const std::array<DataVector, 2> angles = ylm.theta_phi_points();
  const std::vector<double>& weights = ylm.integration_weights();

  // The round sphere about the quadrature-weighted mean of the face points.
  std::array<double, 3> center{};
  double total_weight = 0.0;
  for (size_t point = 0; point < number_of_points; ++point) {
    total_weight += weights[point];
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(center, i) +=
          weights[point] * inertial_coordinates.get(i)[volume_index(point)];
    }
  }
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(center, i) /= total_weight;
  }
  double radius = 0.0;
  for (size_t point = 0; point < number_of_points; ++point) {
    double distance_squared = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      distance_squared +=
          square(inertial_coordinates.get(i)[volume_index(point)] -
                 gsl::at(center, i));
    }
    radius += weights[point] * std::sqrt(distance_squared);
  }
  radius /= total_weight;
  if (not(radius > 0.0 and std::isfinite(radius))) {
    ERROR("Invalid outer sphere radius on element " << element_id << ": "
                                                    << radius);
  }
  face.radius = radius;

  face.normal = tnsr::i<DataVector, 3>{number_of_points};
  for (size_t a = 0; a < 2; ++a) {
    gsl::at(face.tangents, a) = tnsr::I<DataVector, 3>{number_of_points};
    gsl::at(face.angular_inverse_jacobian, a) =
        tnsr::i<DataVector, 3>{number_of_points};
  }
  double deviation = 0.0;
  for (size_t point = 0; point < number_of_points; ++point) {
    const size_t index = volume_index(point);
    const double theta = angles[0][point];
    const double phi = angles[1][point];
    const std::array<double, 3> radial{{std::sin(theta) * std::cos(phi),
                                        std::sin(theta) * std::sin(phi),
                                        std::cos(theta)}};
    const std::array<double, 3> polar{{std::cos(theta) * std::cos(phi),
                                       std::cos(theta) * std::sin(phi),
                                       -std::sin(theta)}};
    const std::array<double, 3> azimuthal{{-std::sin(phi), std::cos(phi), 0.0}};
    double normal_magnitude = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      normal_magnitude += square(inverse_jacobian.get(0, i)[index]);
    }
    normal_magnitude = std::sqrt(normal_magnitude);
    if (not(normal_magnitude > 0.0 and std::isfinite(normal_magnitude))) {
      ERROR("Invalid outer normal at point " << point << " of element "
                                             << element_id);
    }
    for (size_t i = 0; i < 3; ++i) {
      const double normal =
          inverse_jacobian.get(0, i)[index] / normal_magnitude;
      face.normal.get(i)[point] = normal;
      deviation =
          std::max({deviation,
                    std::abs(inertial_coordinates.get(i)[index] -
                             gsl::at(center, i) - radius * gsl::at(radial, i)) /
                        radius,
                    std::abs(normal - gsl::at(radial, i))});
      face.tangents[0].get(i)[point] = gsl::at(polar, i);
      face.tangents[1].get(i)[point] = gsl::at(azimuthal, i);
      for (size_t a = 0; a < 2; ++a) {
        gsl::at(face.angular_inverse_jacobian, a).get(i)[point] =
            inverse_jacobian.get(a + 1, i)[index];
      }
    }
  }
  if (not(deviation <= face_geometry_tolerance)) {
    ERROR(
        "The constraint-radiation-preserving boundary condition requires "
        "the face to be a round coordinate sphere whose outward normal and "
        "angular collocation points are the radial directions of the "
        "Spherepack collocation angles, but on element "
        << element_id << " the largest relative deviation is " << deviation
        << " (center (" << center[0] << ", " << center[1] << ", " << center[2]
        << "), radius " << radius << ")");
  }
  return face;
}

PhysicalPointState physical_state_at(const BoundaryFaceState& state,
                                     const size_t point) {
  PhysicalPointState result{};
  const auto& conformal_metric =
      get<::Ccz4::Tags::ConformalMetric<DataVector, 3>>(state);
  const auto& a_tilde = get<::Ccz4::Tags::ATilde<DataVector, 3>>(state);
  const auto& gamma_hat = get<::Ccz4::Tags::GammaHat<DataVector, 3>>(state);
  const auto& shift = get<gr::Tags::Shift<DataVector, 3>>(state);
  const auto& b = get<::Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(state);
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      result.conformal_metric(i, j) = conformal_metric.get(i, j)[point];
      result.a_tilde(i, j) = a_tilde.get(i, j)[point];
    }
    gsl::at(result.gamma_hat, i) = gamma_hat.get(i)[point];
    gsl::at(result.shift, i) = shift.get(i)[point];
    gsl::at(result.b, i) = b.get(i)[point];
  }
  result.conformal_factor =
      get(get<::Ccz4::Tags::ConformalFactor<DataVector>>(state))[point];
  result.trace_extrinsic_curvature =
      get(get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(state))[point];
  result.theta = get(get<::Ccz4::Tags::Theta<DataVector>>(state))[point];
  result.lapse = get(get<gr::Tags::Lapse<DataVector>>(state))[point];
  return result;
}

BoundaryReadoutVector boundary_readouts_at(const BoundaryReadoutValues& values,
                                           const size_t point) {
  BoundaryReadoutVector result{};
  const size_t stride = values.number_of_grid_points();
  ASSERT(point < stride, "Invalid boundary readout point " << point);
  const gsl::span<const double> data{values.data(), values.size()};
  for (size_t k = 0; k < result.size(); ++k) {
    gsl::at(result, k) = data[k * stride + point];
  }
  return result;
}

void set_boundary_readouts_at(
    const gsl::not_null<BoundaryReadoutValues*> values, const size_t point,
    const BoundaryReadoutVector& readouts) {
  set_readout_components(values, point, readouts);
}

void set_boundary_readouts_at(
    const gsl::not_null<BoundaryReadoutTimeDerivatives*> values,
    const size_t point, const BoundaryReadoutVector& readouts) {
  set_readout_components(values, point, readouts);
}

void initialize_boundary_readouts(
    const gsl::not_null<BoundaryReadoutValues*> values,
    const BoundaryFaceState& interior, const BoundaryReadoutFace& face,
    const double f) {
  const size_t number_of_points = face.number_of_points();
  if (interior.number_of_grid_points() != number_of_points) {
    ERROR("The interior face state has " << interior.number_of_grid_points()
                                         << " points, but the face has "
                                         << number_of_points);
  }
  values->initialize(number_of_points);
  for (size_t point = 0; point < number_of_points; ++point) {
    const FacePoint face_values = face_point(interior, point);
    const auto& chart = face_values.physical_chart;
    const BoundaryPointGeometry geometry = face.point_geometry(point);
    check_boundary_characteristic_regime(chart, face_values.u, geometry.normal,
                                         f, "initial boundary readouts");
    set_boundary_readouts_at(
        values, point,
        boundary_readouts(chart, face_values.u, geometry, face_values.y, f));
  }
}

void boundary_exterior_state(const gsl::not_null<BoundaryFaceState*> exterior,
                             const BoundaryFaceState& interior,
                             const BoundaryReadoutValues& values,
                             const BoundaryReadoutFace& face, const double f) {
  const size_t number_of_points = face.number_of_points();
  if (interior.number_of_grid_points() != number_of_points or
      values.number_of_grid_points() != number_of_points) {
    ERROR("The interior face state and the boundary readouts have "
          << interior.number_of_grid_points() << " and "
          << values.number_of_grid_points() << " points, but the face has "
          << number_of_points);
  }
  // The potentials are copied, the velocities and gradients overwritten.
  *exterior = interior;
  auto& a_tilde = get<::Ccz4::Tags::ATilde<DataVector, 3>>(*exterior);
  auto& trace_extrinsic_curvature =
      get(get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(*exterior));
  auto& theta = get(get<::Ccz4::Tags::Theta<DataVector>>(*exterior));
  auto& gamma_hat = get<::Ccz4::Tags::GammaHat<DataVector, 3>>(*exterior);
  auto& b = get<::Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(*exterior);
  auto& q = get<Tags::PotentialGradients>(*exterior);
  for (size_t point = 0; point < number_of_points; ++point) {
    const FacePoint face_values = face_point(interior, point);
    const TargetPoint trace = boundary_exterior_trace(
        face_values.physical_chart, face_values.u, face.point_geometry(point),
        face_values.y, boundary_readouts_at(values, point), f);
    const Matrix3 exterior_a_tilde =
        0.5 * face_values.physical_chart.tangent(
                  stf_decode(&trace.w[VelocityIndex::a]));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = i; j < 3; ++j) {
        a_tilde.get(i, j)[point] = exterior_a_tilde(i, j);
      }
      gamma_hat.get(i)[point] = trace.w[VelocityIndex::gamma_hat + i];
      b.get(i)[point] = trace.w[VelocityIndex::b + i];
    }
    trace_extrinsic_curvature[point] =
        trace.w[VelocityIndex::trace_extrinsic_curvature];
    theta[point] = trace.w[VelocityIndex::theta];
    set_gradients_at(make_not_null(&q), point, trace.q);
  }
}

void filter_boundary_readouts(
    const gsl::not_null<BoundaryReadoutValues*> values,
    const BoundaryReadoutFace& face) {
  const size_t number_of_points = face.number_of_points();
  if (values->number_of_grid_points() != number_of_points) {
    ERROR("The boundary readouts have " << values->number_of_grid_points()
                                        << " points, but the face has "
                                        << number_of_points);
  }
  const size_t l_max = face.mesh.extents(0) - 1;
  const ylm::Spherepack& ylm = ylm::get_spherepack_cache(l_max);
  const ShellFilterAngularSpaces& spaces =
      shell_filter_angular_spaces(l_max, angular_bands_to_remove);

  apply_native_filter({&get(get<Tags::NormalConstraintReadout>(*values))},
                      spaces.native_filters[0], ylm);
  apply_native_filter({&get(get<Tags::TimeGaugeReadout>(*values))},
                      spaces.native_filters[0], ylm);
  for (auto* const covector : {&get<Tags::SpatialConstraintReadout>(*values),
                               &get<Tags::SpatialGaugeReadout>(*values)}) {
    apply_native_filter(
        {&covector->get(0), &covector->get(1), &covector->get(2)},
        spaces.native_filters[1], ylm);
  }

  // The radiation pair as the transverse-traceless tensor of the round frame.
  auto& radiation = get<Tags::RadiationReadout>(*values);
  const auto& polar = face.tangents[0];
  const auto& azimuthal = face.tangents[1];
  const double inverse_root_two = 1.0 / std::sqrt(2.0);
  const auto plus_basis = [&polar, &azimuthal, inverse_root_two](
                              const size_t i, const size_t j,
                              const size_t point) {
    return inverse_root_two *
           (polar.get(i)[point] * polar.get(j)[point] -
            azimuthal.get(i)[point] * azimuthal.get(j)[point]);
  };
  const auto cross_basis = [&polar, &azimuthal, inverse_root_two](
                               const size_t i, const size_t j,
                               const size_t point) {
    return inverse_root_two * (polar.get(i)[point] * azimuthal.get(j)[point] +
                               azimuthal.get(i)[point] * polar.get(j)[point]);
  };
  tnsr::ii<DataVector, 3> transverse_traceless{number_of_points};
  for (size_t point = 0; point < number_of_points; ++point) {
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = i; j < 3; ++j) {
        transverse_traceless.get(i, j)[point] =
            radiation.get(0)[point] * plus_basis(i, j, point) +
            radiation.get(1)[point] * cross_basis(i, j, point);
      }
    }
  }
  std::vector<DataVector*> storage{};
  for (auto& component : transverse_traceless) {
    storage.push_back(&component);
  }
  apply_native_filter(storage, spaces.native_filters[2], ylm);
  for (size_t point = 0; point < number_of_points; ++point) {
    double plus = 0.0;
    double cross = 0.0;
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        plus += transverse_traceless.get(i, j)[point] * plus_basis(i, j, point);
        cross +=
            transverse_traceless.get(i, j)[point] * cross_basis(i, j, point);
      }
    }
    radiation.get(0)[point] = plus;
    radiation.get(1)[point] = cross;
  }
}

std::vector<std::array<TargetPoint, 3>> boundary_tangential_derivatives(
    const std::vector<TargetPoint>& targets, const BoundaryReadoutFace& face) {
  const size_t number_of_points = face.number_of_points();
  if (targets.size() != number_of_points) {
    ERROR("Got targets at " << targets.size() << " points, but the face has "
                            << number_of_points);
  }
  const ylm::Spherepack& ylm =
      ylm::get_spherepack_cache(face.mesh.extents(0) - 1);
  std::vector<std::array<TargetPoint, 3>> result(number_of_points);
  DataVector values{number_of_points};
  DataVector polar_derivative{number_of_points};
  DataVector azimuthal_derivative{number_of_points};
  // The component `component` of a target: the chart velocities, then
  // q[i][A] at number_of_velocities + number_of_potentials * i + A.
  const auto component_of = [](auto& target, const size_t component) -> auto& {
    if (component < number_of_velocities) {
      return gsl::at(target.w, component);
    }
    const size_t gradient = component - number_of_velocities;
    return gsl::at(gsl::at(target.q, gradient / number_of_potentials),
                   gradient % number_of_potentials);
  };
  for (size_t component = 0; component < number_of_target_components;
       ++component) {
    for (size_t point = 0; point < number_of_points; ++point) {
      values[point] = component_of(targets[point], component);
    }
    ylm.gradient({{polar_derivative.data(), azimuthal_derivative.data()}},
                 make_not_null(static_cast<const double*>(values.data())));
    for (size_t point = 0; point < number_of_points; ++point) {
      for (size_t i = 0; i < 3; ++i) {
        component_of(gsl::at(result[point], i), component) =
            face.angular_inverse_jacobian[0].get(i)[point] *
                polar_derivative[point] +
            face.angular_inverse_jacobian[1].get(i)[point] *
                azimuthal_derivative[point];
      }
    }
  }
  return result;
}

void boundary_readout_time_derivatives(
    const gsl::not_null<BoundaryReadoutTimeDerivatives*> dt_values,
    const BoundaryFaceState& exterior,
    const tnsr::ii<DataVector, 3>& dt_conformal_metric,
    const Scalar<DataVector>& dt_conformal_factor,
    const Scalar<DataVector>& dt_lapse, const tnsr::I<DataVector, 3>& dt_shift,
    const Scalar<DataVector>& kappa_1, const Scalar<DataVector>& kappa_2,
    const double kappa_3, const Scalar<DataVector>& eta,
    const Scalar<DataVector>& k_0, const BoundaryReadoutFace& face,
    const double f) {
  const size_t number_of_points = face.number_of_points();
  if (exterior.number_of_grid_points() != number_of_points or
      get(dt_lapse).size() != number_of_points or
      get(kappa_1).size() != number_of_points) {
    ERROR(
        "The exterior state, the fitted rates and the damping parameters "
        "have "
        << exterior.number_of_grid_points() << ", " << get(dt_lapse).size()
        << " and " << get(kappa_1).size() << " points, but the face has "
        << number_of_points);
  }
  dt_values->initialize(number_of_points);

  // The exterior trace as the boundary correction recovers it.
  std::vector<PotentialVector> potentials(number_of_points);
  std::vector<TargetPoint> targets(number_of_points);
  std::vector<LogMetricChart> physical_charts(number_of_points);
  Tags::LogConformalMetric::type log_conformal_metric{number_of_points};
  Tags::TransformedATilde::type transformed_a_tilde{number_of_points};
  for (size_t point = 0; point < number_of_points; ++point) {
    const FacePoint face_values = face_point(exterior, point);
    potentials[point] = face_values.u;
    targets[point] = face_values.y;
    physical_charts[point] = face_values.physical_chart;
    for (size_t c = 0; c < 5; ++c) {
      log_conformal_metric.get(c)[point] =
          gsl::at(face_values.u, PotentialIndex::log_metric + c);
      transformed_a_tilde.get(c)[point] =
          gsl::at(face_values.y.w, VelocityIndex::a + c);
    }
  }
  const std::vector<std::array<TargetPoint, 3>> tangential =
      boundary_tangential_derivatives(targets, face);

  // The unlifted provisional target with the tangential derivatives.
  DerivTransformedATilde::type d_a{number_of_points};
  tnsr::i<DataVector, 3> d_trace_extrinsic_curvature{number_of_points};
  tnsr::i<DataVector, 3> d_theta{number_of_points};
  tnsr::iJ<DataVector, 3> d_gamma_hat{number_of_points};
  tnsr::iJ<DataVector, 3> d_b{number_of_points};
  DerivPotentialGradients::type d_q{number_of_points};
  for (size_t point = 0; point < number_of_points; ++point) {
    for (size_t i = 0; i < 3; ++i) {
      const TargetPoint& derivative = gsl::at(tangential[point], i);
      for (size_t c = 0; c < 5; ++c) {
        d_a.get(i, c)[point] = gsl::at(derivative.w, VelocityIndex::a + c);
      }
      d_trace_extrinsic_curvature.get(i)[point] =
          derivative.w[VelocityIndex::trace_extrinsic_curvature];
      d_theta.get(i)[point] = derivative.w[VelocityIndex::theta];
      for (size_t k = 0; k < 3; ++k) {
        d_gamma_hat.get(i, k)[point] =
            gsl::at(derivative.w, VelocityIndex::gamma_hat + k);
        d_b.get(i, k)[point] = gsl::at(derivative.w, VelocityIndex::b + k);
      }
      for (size_t j = 0; j < 3; ++j) {
        for (size_t a = 0; a < number_of_potentials; ++a) {
          d_q.get(i, j, a)[point] = gsl::at(gsl::at(derivative.q, j), a);
        }
      }
    }
  }
  const auto& conformal_factor =
      get<::Ccz4::Tags::ConformalFactor<DataVector>>(exterior);
  const auto& lapse = get<gr::Tags::Lapse<DataVector>>(exterior);
  const auto& shift = get<gr::Tags::Shift<DataVector, 3>>(exterior);
  const PotentialFields u_fields{log_conformal_metric, conformal_factor, lapse,
                                 shift};
  const VelocityFields w_fields{
      transformed_a_tilde,
      get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(exterior),
      get<::Ccz4::Tags::Theta<DataVector>>(exterior),
      get<::Ccz4::Tags::GammaHat<DataVector, 3>>(exterior),
      get<::Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(exterior)};
  const VelocityDerivatives d_w{d_a, d_trace_extrinsic_curvature, d_theta,
                                d_gamma_hat, d_b};
  Tags::VelocityTarget::type provisional_w{number_of_points};
  Tags::GradientTarget::type provisional_q{number_of_points};
  Tags::PotentialRateTarget::type provisional_u{number_of_points};
  volume_targets(make_not_null(&provisional_w), make_not_null(&provisional_q),
                 make_not_null(&provisional_u),
                 get<::Ccz4::Tags::ConformalMetric<DataVector, 3>>(exterior),
                 get<::Ccz4::Tags::ATilde<DataVector, 3>>(exterior), u_fields,
                 physical_charts, w_fields,
                 get<Tags::PotentialGradients>(exterior), d_w, d_q, kappa_1,
                 kappa_2, kappa_3, eta, k_0, f);

  for (size_t point = 0; point < number_of_points; ++point) {
    const PotentialVector& u = potentials[point];
    const auto& chart = physical_charts[point];
    // The fitted potential rate, H_t = T_H^{-1} tilde_gamma_t.
    Matrix3 conformal_metric_rate{};
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        conformal_metric_rate(i, j) = dt_conformal_metric.get(i, j)[point];
      }
    }
    PotentialVector fitted_rate{};
    const std::array<double, 5> log_metric_rate =
        stf_encode(chart.inverse_tangent(conformal_metric_rate));
    for (size_t c = 0; c < 5; ++c) {
      gsl::at(fitted_rate, PotentialIndex::log_metric + c) =
          gsl::at(log_metric_rate, c);
    }
    fitted_rate[PotentialIndex::conformal_factor] =
        get(dt_conformal_factor)[point];
    fitted_rate[PotentialIndex::lapse] = get(dt_lapse)[point];
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(fitted_rate, PotentialIndex::shift + i) = dt_shift.get(i)[point];
    }
    const TargetPoint provisional{velocities_at(provisional_w, point),
                                  gradients_at(provisional_q, point)};
    set_boundary_readouts_at(dt_values, point,
                             boundary_readout_time_derivatives(
                                 chart, u, face.point_geometry(point),
                                 targets[point], tangential[point], provisional,
                                 fitted_rate, get(kappa_1)[point], f));
  }
}
}  // namespace Ccz4::GradientProjection
