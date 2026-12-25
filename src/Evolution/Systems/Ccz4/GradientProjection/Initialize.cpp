// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/GradientProjection/Initialize.hpp"

#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/LocalOperators.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "Utilities/Gsl.hpp"

namespace Ccz4::GradientProjection {
void InitializeLocalOperators::apply(
    const gsl::not_null<LocalOperators*> local_operators, const Mesh<3>& mesh,
    const InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid>&
        inverse_jacobian_logical_to_grid,
    const size_t shell_angular_modes_to_kill) {
  // The operators act on inertial components; the grid frame of the
  // reference geometry is relabeled accordingly.
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>
      inverse_jacobian{};
  for (size_t i = 0; i < inverse_jacobian.size(); ++i) {
    inverse_jacobian[i] = inverse_jacobian_logical_to_grid[i];
  }
  *local_operators = LocalOperators{
      mesh, inverse_jacobian, determinant(inverse_jacobian_logical_to_grid),
      shell_angular_modes_to_kill};
}
}  // namespace Ccz4::GradientProjection
