// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <blaze/math/DynamicVector.h>
#include <blaze/math/Submatrix.h>
#include <blaze/math/dense/QR.h>
#include <blaze/math/lapack/syev.h>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/SimpleSparseMatrix.hpp"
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
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/ModalToNodalMatrix.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/TensorYlm.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/TensorYlmFilter.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"

namespace TestHelpers::Ccz4GradientProjection {
struct ShellGeometry {
  Geometry geometry;
  tnsr::I<DataVector, 3, Frame::Inertial> inertial;
  bool linear;
};

// An element of a spherical shell 1.2 <= r <= 3.1 with the map of the
// NonconformingSphericalShells domain creator.
inline ShellGeometry make_shell_geometry(
    const size_t radial_size, const size_t l_max,
    const domain::CoordinateMaps::Distribution distribution) {
  using Interval = domain::CoordinateMaps::Interval;
  using Identity2D = domain::CoordinateMaps::Identity<2>;
  const double inner = 1.2;
  const double outer = 3.1;
  ShellGeometry result{};
  Geometry& geometry = result.geometry;
  geometry.mesh =
      Mesh<3>{{{radial_size, l_max + 1, 2 * l_max + 1}},
              {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
                Spectral::Basis::SphericalHarmonic}},
              {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
                Spectral::Quadrature::Equiangular}}};
  geometry.logical = logical_coordinates(geometry.mesh);
  const auto map =
      domain::make_coordinate_map<Frame::ElementLogical, Frame::Inertial>(
          domain::CoordinateMaps::ProductOf2Maps<Interval, Identity2D>{
              Interval{-1.0, 1.0, inner, outer, distribution, 0.0},
              Identity2D{}},
          domain::CoordinateMaps::SphericalToCartesianPfaffian{});
  result.inertial = map(geometry.logical);
  geometry.inverse_jacobian = map.inv_jacobian(geometry.logical);
  geometry.det_inverse_jacobian = determinant(geometry.inverse_jacobian);
  geometry.exact_volume = 4.0 * M_PI / 3.0 * (cube(outer) - cube(inner));
  result.linear = distribution == domain::CoordinateMaps::Distribution::Linear;
  return result;
}

// The independent weighted oracle of the shell velocity filter and of the
// shell angular projection: the native nodal filters of
// ylm::TensorYlm::fill_filter (independent of the production angular-space
// cache), their W-orthonormal retained bases, and the dense mass-weighted
// projectors onto P_{N_r - 1} x A of each group.

// The 6 x 5 decoding and 5 x 6 encoding matrices between the trace-free
// coordinates and the tnsr::ii storage, from stf_decode and stf_encode.
inline std::pair<Matrix, Matrix> stf_matrices() {
  using structure = tnsr::ii<DataVector, 3>::structure;
  const auto indices = structure::storage_to_tensor_index();
  Matrix decode(6, 5);
  Matrix encode(5, 6);
  for (size_t a = 0; a < 5; ++a) {
    std::array<double, 5> unit{};
    gsl::at(unit, a) = 1.0;
    const gp::Matrix3 decoded = gp::stf_decode(unit.data());
    for (size_t s = 0; s < 6; ++s) {
      decode(s, a) = decoded(indices[s][0], indices[s][1]);
    }
  }
  for (size_t s = 0; s < 6; ++s) {
    gp::Matrix3 unit_tensor(0.0);
    unit_tensor(indices[s][0], indices[s][1]) = 1.0;
    unit_tensor(indices[s][1], indices[s][0]) = 1.0;
    const auto encoded = gp::stf_encode(unit_tensor);
    for (size_t a = 0; a < 5; ++a) {
      encode(a, s) = gsl::at(encoded, a);
    }
  }
  return {decode, encode};
}

// The native nodal filter of the given rank on the Cartesian components
// (rank two: the trace-free coordinates), built independently of the
// production cache: Spherepack analysis, I + Delta from fill_filter and
// synthesis applied to every unit nodal vector. Row and column j + n_Omega c.
inline Matrix native_nodal_filter(const size_t rank, const size_t l_max,
                                  const size_t modes_to_kill) {
  const auto& ylm = ylm::get_spherepack_cache(l_max);
  const size_t angular_size = ylm.physical_size();
  const size_t spectral_size = ylm.spectral_size();
  const size_t storage_components = rank == 0 ? 1 : (rank == 1 ? 3 : 6);
  SimpleSparseMatrix delta{};
  const auto normalization =
      ylm::TensorYlm::CoefficientNormalization::Spherepack;
  if (rank == 0) {
    ylm::TensorYlm::fill_filter<Scalar<DataVector>::structure>(
        make_not_null(&delta), l_max, modes_to_kill, std::nullopt,
        normalization);
  } else if (rank == 1) {
    ylm::TensorYlm::fill_filter<tnsr::i<DataVector, 3>::structure>(
        make_not_null(&delta), l_max, modes_to_kill, std::nullopt,
        normalization);
  } else {
    ylm::TensorYlm::fill_filter<tnsr::ii<DataVector, 3>::structure>(
        make_not_null(&delta), l_max, modes_to_kill, std::nullopt,
        normalization);
  }
  const size_t size = storage_components * angular_size;
  Matrix storage_filter(size, size);
  std::vector<double> spectral(storage_components * spectral_size);
  for (size_t column = 0; column < size; ++column) {
    for (size_t s = 0; s < storage_components; ++s) {
      DataVector values{angular_size, 0.0};
      if (column / angular_size == s) {
        values[column % angular_size] = 1.0;
      }
      const DataVector coefficients = ylm.phys_to_spec(values);
      for (size_t k = 0; k < spectral_size; ++k) {
        spectral[k + spectral_size * s] = coefficients[k];
      }
    }
    std::vector<double> filtered_spectral = spectral;
    delta.increment_multiply_on_right(make_not_null(&filtered_spectral), 0, 1,
                                      spectral, 0, 1);
    for (size_t s = 0; s < storage_components; ++s) {
      DataVector coefficients{spectral_size};
      for (size_t k = 0; k < spectral_size; ++k) {
        coefficients[k] = filtered_spectral[k + spectral_size * s];
      }
      const DataVector values = ylm.spec_to_phys(coefficients);
      for (size_t j = 0; j < angular_size; ++j) {
        storage_filter(j + angular_size * s, column) = values[j];
      }
    }
  }
  if (rank < 2) {
    return storage_filter;
  }
  const auto [decode, encode] = stf_matrices();
  Matrix result(5 * angular_size, 5 * angular_size, 0.0);
  for (size_t a = 0; a < 5; ++a) {
    for (size_t b = 0; b < 5; ++b) {
      for (size_t s = 0; s < 6; ++s) {
        for (size_t s2 = 0; s2 < 6; ++s2) {
          const double factor = encode(a, s) * decode(s2, b);
          if (factor != 0.0) {
            blaze::submatrix(result, a * angular_size, b * angular_size,
                             angular_size, angular_size) +=
                factor * blaze::submatrix(storage_filter, s * angular_size,
                                          s2 * angular_size, angular_size,
                                          angular_size);
          }
        }
      }
    }
  }
  return result;
}

// A W-orthonormal basis of the range of a nodal filter with `components`
// components, from the eigenvectors of W^{1/2} N W^{-1/2}, which must be
// symmetric with eigenvalues 0 and 1.
inline Matrix reference_retained_basis(const Matrix& nodal_filter,
                                       const size_t l_max) {
  const std::vector<double>& weights =
      ylm::get_spherepack_cache(l_max).integration_weights();
  const size_t angular_size = weights.size();
  const size_t size = nodal_filter.rows();
  Matrix weighted(size, size);
  for (size_t column = 0; column < size; ++column) {
    for (size_t row = 0; row < size; ++row) {
      weighted(row, column) = std::sqrt(weights[row % angular_size]) *
                              nodal_filter(row, column) /
                              std::sqrt(weights[column % angular_size]);
    }
  }
  const Matrix antisymmetric = weighted - blaze::trans(weighted);
  CHECK(blaze::max(blaze::abs(antisymmetric)) < 1e-11);
  Matrix symmetric = 0.5 * (weighted + blaze::trans(weighted));
  blaze::DynamicVector<double> eigenvalues(size);
  blaze::syev(symmetric, eigenvalues, 'V', 'L');
  std::vector<size_t> retained{};
  for (size_t k = 0; k < size; ++k) {
    CHECK(std::min(std::abs(eigenvalues[k]), std::abs(eigenvalues[k] - 1.0)) <
          1e-11);
    if (eigenvalues[k] > 0.5) {
      retained.push_back(k);
    }
  }
  Matrix result(size, retained.size());
  for (size_t a = 0; a < retained.size(); ++a) {
    for (size_t row = 0; row < size; ++row) {
      result(row, a) =
          symmetric(row, retained[a]) / std::sqrt(weights[row % angular_size]);
    }
  }
  return result;
}

// The dense reference projectors of one group: the M-orthonormal factor Q of
// the weighted QR of the basis of S_A, ordered with the lower radial degrees
// first, and the replicated square root of the mass. Rows c N + p.
struct ReferenceProjector {
  Matrix q;
  size_t lower_size;
  DataVector sqrt_mass;
};

inline ReferenceProjector make_reference_projector(
    const Mesh<3>& mesh, const DataVector& mass, const Matrix& angular_basis) {
  const size_t n = mesh.number_of_grid_points();
  const size_t radial_size = mesh.extents(0);
  const size_t angular_size = n / radial_size;
  const size_t components = angular_basis.rows() / angular_size;
  const size_t dimension = angular_basis.columns();
  const Matrix& radial_vandermonde =
      Spectral::modal_to_nodal_matrix(mesh.slice_through(0));
  ReferenceProjector result{};
  result.sqrt_mass = DataVector{components * n};
  for (size_t c = 0; c < components; ++c) {
    for (size_t p = 0; p < n; ++p) {
      result.sqrt_mass[p + n * c] = std::sqrt(mass[p]);
    }
  }
  Matrix weighted_basis(components * n, radial_size * dimension);
  for (size_t k = 0; k < radial_size; ++k) {
    for (size_t a = 0; a < dimension; ++a) {
      for (size_t c = 0; c < components; ++c) {
        for (size_t j = 0; j < angular_size; ++j) {
          for (size_t i = 0; i < radial_size; ++i) {
            const size_t row = i + radial_size * j + n * c;
            weighted_basis(row, a + dimension * k) =
                result.sqrt_mass[row] * radial_vandermonde(i, k) *
                angular_basis(j + angular_size * c, a);
          }
        }
      }
    }
  }
  Matrix upper_triangular{};
  blaze::qr(weighted_basis, result.q, upper_triangular);
  result.lower_size = (radial_size - 1) * dimension;
  return result;
}

// Pi_0 x + gain (Pi_A - Pi_0) x for the group values x.
inline DataVector reference_filter(const ReferenceProjector& projector,
                                   const DataVector& x, const double gain) {
  const blaze::DynamicVector<double> weighted = projector.sqrt_mass * x;
  blaze::DynamicVector<double> coefficients =
      blaze::trans(projector.q) * weighted;
  for (size_t k = projector.lower_size; k < coefficients.size(); ++k) {
    coefficients[k] *= gain;
  }
  const blaze::DynamicVector<double> projected = projector.q * coefficients;
  DataVector result{x.size()};
  for (size_t row = 0; row < x.size(); ++row) {
    result[row] = projected[row] / projector.sqrt_mass[row];
  }
  return result;
}

// The groups of the shell velocity filter: (first field, number of
// components, rank).
inline const std::array<std::array<size_t, 3>, 5> shell_filter_groups{
    {{{0, 5, 2}}, {{5, 1, 0}}, {{6, 1, 0}}, {{7, 3, 1}}, {{10, 3, 1}}}};

// The groups of the shell angular projection of the potentials.
inline const std::array<std::array<size_t, 3>, 4> shell_potential_groups{
    {{{0, 5, 2}}, {{5, 1, 0}}, {{6, 1, 0}}, {{7, 3, 1}}}};

// The W-orthonormal retained angular bases of the three ranks, from the
// native nodal filters.
inline std::array<Matrix, 3> reference_angular_bases(
    const size_t l_max, const size_t modes_to_kill) {
  std::array<Matrix, 3> result{};
  for (size_t rank = 0; rank < 3; ++rank) {
    gsl::at(result, rank) = reference_retained_basis(
        native_nodal_filter(rank, l_max, modes_to_kill), l_max);
  }
  return result;
}

// The reference projectors of the three ranks for the mesh and mass.
inline std::array<ReferenceProjector, 3> reference_projectors(
    const Mesh<3>& mesh, const DataVector& mass,
    const std::array<Matrix, 3>& angular_bases) {
  std::array<ReferenceProjector, 3> result{};
  for (size_t rank = 0; rank < 3; ++rank) {
    gsl::at(result, rank) =
        make_reference_projector(mesh, mass, gsl::at(angular_bases, rank));
  }
  return result;
}

// reference_filter on each group (first field, components, rank) of x.
template <size_t NumberOfFields, size_t NumberOfGroups>
std::array<DataVector, NumberOfFields> reference_filter(
    const std::array<ReferenceProjector, 3>& ranks,
    const std::array<std::array<size_t, 3>, NumberOfGroups>& groups,
    const std::array<DataVector, NumberOfFields>& x, const double gain) {
  const size_t n = x[0].size();
  std::array<DataVector, NumberOfFields> result{};
  for (const auto& [first, components, rank] : groups) {
    DataVector group{components * n};
    for (size_t c = 0; c < components; ++c) {
      for (size_t p = 0; p < n; ++p) {
        group[p + n * c] = gsl::at(x, first + c)[p];
      }
    }
    const DataVector filtered_group =
        reference_filter(gsl::at(ranks, rank), group, gain);
    for (size_t c = 0; c < components; ++c) {
      gsl::at(result, first + c) = DataVector{n};
      for (size_t p = 0; p < n; ++p) {
        gsl::at(result, first + c)[p] = filtered_group[p + n * c];
      }
    }
  }
  return result;
}

}  // namespace TestHelpers::Ccz4GradientProjection
