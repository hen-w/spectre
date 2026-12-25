# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY Ccz4GradientProjection)

add_spectre_library(${LIBRARY})

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  BoundaryConditions/BoundaryReadoutFace.cpp
  BoundaryConditions/BoundaryReadouts.cpp
  BoundaryConditions/ConstraintRadiationPreserving.cpp
  BoundaryConditions/DirichletAnalytic.cpp
  BoundaryCorrections/UpwindGradientProjection.cpp
  BoundaryReadoutActions.cpp
  Chart.cpp
  Filter.cpp
  FinalizeTimeDerivative.cpp
  FiniteDifferenceGradients.cpp
  Initialize.cpp
  Instantiations.cpp
  LocalOperators.cpp
  NeighborPackagedData.cpp
  NormalOperator.cpp
  NumericInitialData.cpp
  PrepareChartFields.cpp
  StageGeometry.cpp
  TimeDerivative.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  BoundaryConditions/BoundaryReadoutFace.hpp
  BoundaryConditions/BoundaryReadouts.hpp
  BoundaryConditions/ConstraintRadiationPreserving.hpp
  BoundaryConditions/DirichletAnalytic.hpp
  BoundaryCorrections/UpwindGradientProjection.hpp
  BoundaryReadoutActions.hpp
  Chart.hpp
  Filter.hpp
  FinalizeTimeDerivative.hpp
  FiniteDifferenceGradients.hpp
  Initialize.hpp
  LocalOperators.hpp
  NeighborPackagedData.hpp
  NormalOperator.hpp
  NumericInitialData.hpp
  PointwiseFields.hpp
  PrepareChartFields.hpp
  StageGeometry.hpp
  StepActions.hpp
  SubcellStepActions.hpp
  System.hpp
  Tags.hpp
  TimeDerivative.hpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  Blaze
  Ccz4
  DataStructures
  DgSubcell
  Domain
  DomainStructure
  ErrorHandling
  Evolution
  FiniteDifference
  GeneralRelativity
  GeneralRelativitySolutions
  Importers
  LinearOperators
  Observer
  Options
  Parallel
  Serialization
  SoCcz4
  Spectral
  SphericalHarmonics
  Time
  Utilities
  )
