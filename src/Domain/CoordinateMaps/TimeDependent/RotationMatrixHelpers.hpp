// Distributed under the MIT License.
// See LICENSE.txt for details.

/// \file
/// Defines rotation matrices using quaternions.

#pragma once

#include <array>
#include <cstddef>

#include "DataStructures/Matrix.hpp"

/// \cond
namespace domain {
namespace FunctionsOfTime {
class FunctionOfTime;
}  // namespace FunctionsOfTime
}  // namespace domain
/// \endcond

template <size_t Dim>
Matrix rotation_matrix(double t,
                       const domain::FunctionsOfTime::FunctionOfTime& fot);

template <size_t Dim>
Matrix rotation_matrix_deriv(
    double t, const domain::FunctionsOfTime::FunctionOfTime& fot);

/*!
 * \brief The second time derivative of `rotation_matrix`.
 *
 * \details In 2D, with rotation angle \f$\theta(t)\f$ and the generator
 * \f$S = \begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix}\f$,
 * \f$\ddot{R} = (\ddot\theta S - \dot\theta^2 1) R\f$. In 3D the rotation
 * matrix is the bilinear form \f$R = L(p, p)\f$ of the unit quaternion
 * \f$p(t)\f$, so \f$\ddot{R} = L(\ddot{p}, p) + 2 L(\dot{p}, \dot{p}) +
 * L(p, \ddot{p})\f$.
 */
template <size_t Dim>
Matrix rotation_matrix_second_deriv(
    double t, const domain::FunctionsOfTime::FunctionOfTime& fot);
