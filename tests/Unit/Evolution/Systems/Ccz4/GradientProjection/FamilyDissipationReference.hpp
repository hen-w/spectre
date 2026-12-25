// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <array>
#include <blaze/math/DynamicMatrix.h>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Framework/Pypp.hpp"
#include "Utilities/Gsl.hpp"

/// Dense references for the characteristic dissipation of the
/// gradient-projection faces, independent of the analytic characteristic
/// decomposition: the normal matrix of the Python reference and its spectral
/// projectors as Lagrange polynomials of the matrix on its distinct,
/// analytically known speeds.
namespace TestHelpers::Ccz4GradientProjection::dense {
using Matrix = blaze::DynamicMatrix<double, blaze::rowMajor>;
constexpr size_t n43 = gp::number_of_target_components;
constexpr size_t n23 = gp::number_of_normal_components;

inline Matrix identity(const size_t size) {
  Matrix result(size, size, 0.0);
  for (size_t i = 0; i < size; ++i) {
    result(i, i) = 1.0;
  }
  return result;
}

inline double max_abs(const Matrix& a) {
  double result = 0.0;
  for (size_t i = 0; i < a.rows(); ++i) {
    for (size_t j = 0; j < a.columns(); ++j) {
      result = std::max(result, std::abs(a(i, j)));
    }
  }
  return result;
}

inline double trace(const Matrix& a) {
  double result = 0.0;
  for (size_t i = 0; i < a.rows(); ++i) {
    result += a(i, i);
  }
  return result;
}

/// The 43x43 normal matrix \f$A_n\f$ (rows and columns ordered as the
/// velocities followed by the gradients \f$q_{i,a}\f$ at \f$13+10i+a\f$) of
/// `GradientProjectionReference.normal_matrix`.
inline Matrix normal_matrix(const gp::PotentialVector& u,
                            const std::array<double, 3>& normal,
                            const double f) {
  DataVector u_data(gp::number_of_potentials);
  for (size_t a = 0; a < gp::number_of_potentials; ++a) {
    u_data[a] = gsl::at(u, a);
  }
  const auto flat = pypp::call<DataVector>(
      "GradientProjectionReference", "normal_matrix", u_data,
      DataVector{normal[0], normal[1], normal[2]}, f);
  Matrix result(n43, n43);
  for (size_t row = 0; row < n43; ++row) {
    for (size_t column = 0; column < n43; ++column) {
      result(row, column) = flat[row * n43 + column];
    }
  }
  return result;
}

/// \f$J(w,r)=(w,n\otimes r)\f$ from the normal subspace to the jumps.
inline Matrix embedding(const std::array<double, 3>& normal) {
  Matrix result(n43, n23, 0.0);
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    result(a, a) = 1.0;
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      result(gp::number_of_velocities + 10 * i + a,
             gp::number_of_velocities + a) = gsl::at(normal, i);
    }
  }
  return result;
}

/// The normal part \f$z=(\Delta w,n^i\Delta q_i/|n|^2)\f$ of a jump.
inline Matrix normal_part(const std::array<double, 3>& normal) {
  const double normal_squared =
      normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
  Matrix result(n23, n43, 0.0);
  for (size_t a = 0; a < gp::number_of_velocities; ++a) {
    result(a, a) = 1.0;
  }
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      result(gp::number_of_velocities + a,
             gp::number_of_velocities + 10 * i + a) =
          gsl::at(normal, i) / normal_squared;
    }
  }
  return result;
}

/// The tangential part \f$(0,t)=Y-Jz\f$ of a jump.
inline Matrix tangential_part(const std::array<double, 3>& normal) {
  return Matrix{identity(n43) - embedding(normal) * normal_part(normal)};
}

/// The Lagrange polynomials
/// \f$P_j=\prod_{i\neq j}(A-\mu_i)/(\mu_j-\mu_i)\f$ of a matrix on the
/// given distinct values, and the largest entry of
/// \f$\prod_j(A-\mu_j)\f$ relative to \f$\max(1,\max|A|)^m\f$. The product
/// vanishes exactly when \f$A\f$ is diagonalizable with its spectrum among
/// the values; then the \f$P_j\f$ are its spectral projectors (zero for a
/// value that is not an eigenvalue).
struct SpectralFamily {
  std::vector<double> values;
  std::vector<Matrix> projectors;
  double annihilation_residual;
};

inline SpectralFamily spectral_family(const Matrix& a,
                                      const std::vector<double>& values) {
  const size_t size = a.rows();
  const Matrix unit = identity(size);
  SpectralFamily result{values, {}, 0.0};
  Matrix product = unit;
  for (const double value : values) {
    product = product * (a - value * unit);
  }
  result.annihilation_residual =
      max_abs(product) /
      std::pow(std::max(1.0, max_abs(a)), static_cast<double>(values.size()));
  for (size_t j = 0; j < values.size(); ++j) {
    Matrix projector = unit;
    for (size_t i = 0; i < values.size(); ++i) {
      if (i != j) {
        projector =
            projector * (a - values[i] * unit) / (values[j] - values[i]);
      }
    }
    result.projectors.push_back(std::move(projector));
  }
  return result;
}

/// \f$\sum_jh(\mu_j)P_j\f$.
template <typename Function>
Matrix spectral_function(const SpectralFamily& family,
                         const Function& function) {
  Matrix result(family.projectors.front().rows(),
                family.projectors.front().columns(), 0.0);
  for (size_t j = 0; j < family.values.size(); ++j) {
    result += function(family.values[j]) * family.projectors[j];
  }
  return result;
}

/// The reduced normal symbol \f$M=\Pi A_nJ\f$ (with \f$\Pi\f$ the normal
/// part) and the tangential coupling \f$B=\Pi A_nT\f$ (with \f$T\f$ the
/// tangential part).
inline Matrix reduced_symbol(const Matrix& a,
                             const std::array<double, 3>& normal) {
  return Matrix{normal_part(normal) * a * embedding(normal)};
}

inline Matrix tangential_coupling(const Matrix& a,
                                  const std::array<double, 3>& normal) {
  return Matrix{normal_part(normal) * a * tangential_part(normal)};
}

/// \f$M^\sharp\f$: the inverse of \f$M\f$ on its eigenspaces of nonzero
/// speed and zero on its zero-speed eigenspace.
inline Matrix inverse_on_nonzero_speeds(const SpectralFamily& family) {
  return spectral_function(family, [](const double value) {
    return value == 0.0 ? 0.0 : 1.0 / value;
  });
}

/*!
 * \brief The family dissipation
 * \f$D|A_n+v_nI|+\sigma_pP_p+\sigma_tP_t+\sigma_gP_g\f$ of a diagonalizable
 * normal matrix.
 *
 * \details The absolute value is \f$\sum_j|\mu_j+v_n|P_j\f$ with the
 * Lagrange projectors of \f$A_n\f$ on its distinct speeds \f$\mu_j\f$
 * (`speeds`, which must include zero). A jump \f$Y=Jz+(0,t)\f$ splits into
 * the propagating and kernel part \f$J(z+M^\sharp Bt)\f$ and the stationary
 * part \f$S=J(-M^\sharp Bt)+(0,t)\f$, with \f$M^\sharp\f$ from the Lagrange
 * projectors of \f$M\f$, so the penalties are
 * \f$\sigma_pJz+\sigma_t(0,t)+(\sigma_p-\sigma_t)JM^\sharp Bt
 * +(\sigma_g-\sigma_p)P_g\f$. `kernel_projector` is the dense
 * \f$\hat\Gamma-b\f$ projector \f$P_g\f$, only used if
 * \f$\sigma_g\neq\sigma_p\f$.
 */
class FamilyReference {
 public:
  FamilyReference(const Matrix& a, const std::array<double, 3>& normal,
                  const std::vector<double>& speeds,
                  Matrix kernel_projector = {})
      : family_(spectral_family(a, speeds)),
        reduced_family_(spectral_family(reduced_symbol(a, normal), speeds)),
        embedded_normal_part_(embedding(normal) * normal_part(normal)),
        tangential_part_(tangential_part(normal)),
        kernel_projector_(std::move(kernel_projector)) {
    stationary_coupling_ = embedding(normal) *
                           inverse_on_nonzero_speeds(reduced_family_) *
                           tangential_coupling(a, normal);
  }

  const SpectralFamily& family() const { return family_; }
  const SpectralFamily& reduced_family() const { return reduced_family_; }

  /// The stationary mode \f$S=J(-M^\sharp Bt)+(0,t)\f$ of the tangential
  /// part of a jump, as a dense map on the jumps.
  Matrix stationary_modes() const {
    return Matrix{tangential_part_ - stationary_coupling_};
  }

  Matrix dissipation(const double upwind, const double sigma_p,
                     const double sigma_t, const double sigma_g,
                     const double normal_mesh_velocity) const {
    Matrix result{upwind * spectral_function(family_, [&](const double value) {
                    return std::abs(value + normal_mesh_velocity);
                  })};
    result += sigma_p * embedded_normal_part_ + sigma_t * tangential_part_ +
              (sigma_p - sigma_t) * stationary_coupling_;
    if (sigma_g != sigma_p) {
      result += (sigma_g - sigma_p) * kernel_projector_;
    }
    return result;
  }

 private:
  SpectralFamily family_;
  SpectralFamily reduced_family_;
  Matrix embedded_normal_part_;
  Matrix tangential_part_;
  Matrix stationary_coupling_;
  Matrix kernel_projector_;
};
}  // namespace TestHelpers::Ccz4GradientProjection::dense
