// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <array>
#include <blaze/math/lapack/gesvd.h>
#include <cmath>
#include <complex>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Matrix.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadouts.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/DirichletAnalytic.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Chart.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PointwiseFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/PrepareChartFields.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/TestHelpers.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/CollocationPoints.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "NumericalAlgorithms/Spectral/QuadratureWeights.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Minkowski.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/TrumpetSchwarzschild.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
namespace helpers = TestHelpers::Ccz4GradientProjection;
using gp::TargetPoint;
using Vector3 = std::array<double, 3>;

// A round shell of the given radii about `center` with a linear radial map,
// whose inverse Jacobian combines the Spherepack logical angular derivatives
// (d/dtheta, csc(theta) d/dphi) into inertial derivatives.
struct Shell {
  Mesh<3> mesh;
  tnsr::I<DataVector, 3> coordinates;
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>
      inverse_jacobian;
};

Shell make_shell(const size_t radial_points, const size_t l_max,
                 const double inner_radius, const double outer_radius,
                 const Vector3& center) {
  Shell shell{};
  shell.mesh =
      Mesh<3>{{{radial_points, l_max + 1, 2 * l_max + 1}},
              {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
                Spectral::Basis::SphericalHarmonic}},
              {{Spectral::Quadrature::GaussLobatto, Spectral::Quadrature::Gauss,
                Spectral::Quadrature::Equiangular}}};
  const size_t n = shell.mesh.number_of_grid_points();
  shell.coordinates = tnsr::I<DataVector, 3>{n};
  shell.inverse_jacobian =
      InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Inertial>{n};
  const auto angles = ylm::get_spherepack_cache(l_max).theta_phi_points();
  const DataVector& xi =
      Spectral::collocation_points(shell.mesh.slice_through(0));
  for (size_t j = 0; j < angles[0].size(); ++j) {
    const double theta = angles[0][j];
    const double phi = angles[1][j];
    const Vector3 radial{{std::sin(theta) * std::cos(phi),
                          std::sin(theta) * std::sin(phi), std::cos(theta)}};
    const Vector3 polar{{std::cos(theta) * std::cos(phi),
                         std::cos(theta) * std::sin(phi), -std::sin(theta)}};
    const Vector3 azimuthal{{-std::sin(phi), std::cos(phi), 0.0}};
    for (size_t i = 0; i < radial_points; ++i) {
      const size_t index = i + radial_points * j;
      const double r =
          inner_radius + 0.5 * (outer_radius - inner_radius) * (xi[i] + 1.0);
      for (size_t k = 0; k < 3; ++k) {
        shell.coordinates.get(k)[index] =
            gsl::at(center, k) + r * gsl::at(radial, k);
        shell.inverse_jacobian.get(0, k)[index] =
            2.0 * gsl::at(radial, k) / (outer_radius - inner_radius);
        shell.inverse_jacobian.get(1, k)[index] = gsl::at(polar, k) / r;
        shell.inverse_jacobian.get(2, k)[index] = gsl::at(azimuthal, k) / r;
      }
    }
  }
  return shell;
}

gp::BoundaryReadoutFace shell_face(const Shell& shell) {
  return gp::make_boundary_readout_face(
      Direction<3>::upper_xi(), shell.mesh, shell.coordinates,
      shell.inverse_jacobian, ElementId<3>{0});
}

// A polynomial with its gradient and Hessian at a point.
struct Polynomial {
  double value = 0.0;
  Vector3 gradient{};
  std::array<Vector3, 3> hessian{};
};

Polynomial monomial(const std::array<size_t, 3>& powers, const Vector3& x) {
  Polynomial result{};
  const auto term = [&x](const std::array<size_t, 3>& p,
                         const std::array<double, 3>& factors) {
    double value = 1.0;
    for (size_t k = 0; k < 3; ++k) {
      value *= gsl::at(factors, k) *
               std::pow(gsl::at(x, k), static_cast<double>(gsl::at(p, k)));
    }
    return value;
  };
  result.value = term(powers, {{1.0, 1.0, 1.0}});
  for (size_t i = 0; i < 3; ++i) {
    if (gsl::at(powers, i) == 0) {
      continue;
    }
    std::array<size_t, 3> p = powers;
    std::array<double, 3> factors{{1.0, 1.0, 1.0}};
    gsl::at(factors, i) = static_cast<double>(gsl::at(p, i));
    --gsl::at(p, i);
    gsl::at(result.gradient, i) = term(p, factors);
    for (size_t j = 0; j < 3; ++j) {
      if (gsl::at(p, j) == 0) {
        continue;
      }
      std::array<size_t, 3> p2 = p;
      std::array<double, 3> factors2 = factors;
      gsl::at(factors2, j) *= static_cast<double>(gsl::at(p2, j));
      --gsl::at(p2, j);
      gsl::at(gsl::at(result.hessian, i), j) = term(p2, factors2);
    }
  }
  return result;
}

// Re (x + i y)^degree, a harmonic of the given degree.
Polynomial sectoral_harmonic(const size_t degree, const Vector3& x) {
  using std::complex;
  const complex<double> zeta{x[0], x[1]};
  const double l = static_cast<double>(degree);
  const complex<double> first =
      degree >= 1 ? l * std::pow(zeta, l - 1.0) : complex<double>{0.0, 0.0};
  const complex<double> second = degree >= 2
                                     ? l * (l - 1.0) * std::pow(zeta, l - 2.0)
                                     : complex<double>{0.0, 0.0};
  Polynomial result{};
  result.value = std::pow(zeta, l).real();
  result.gradient = {{first.real(), -first.imag(), 0.0}};
  result.hessian[0] = {{second.real(), -second.imag(), 0.0}};
  result.hessian[1] = {{-second.imag(), -second.real(), 0.0}};
  return result;
}

double dot(const Vector3& a, const Vector3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Vector (radial, gradient, curl) and transverse-traceless (spin-two pair)
// fields of a polynomial on the unit sphere at a face point.
struct HarmonicFields {
  double scalar = 0.0;
  std::array<Vector3, 3> vectors{};
  std::array<std::array<double, 2>, 2> spin_two{};
};

HarmonicFields harmonic_fields(const Polynomial& p, const Vector3& n,
                               const Vector3& polar, const Vector3& azimuthal) {
  HarmonicFields result{};
  result.scalar = p.value;
  const double normal_gradient = dot(n, p.gradient);
  Vector3 tangential{};
  for (size_t i = 0; i < 3; ++i) {
    gsl::at(tangential, i) =
        gsl::at(p.gradient, i) - normal_gradient * gsl::at(n, i);
    gsl::at(result.vectors[0], i) = p.value * gsl::at(n, i);
  }
  result.vectors[1] = tangential;
  result.vectors[2] = {{n[1] * tangential[2] - n[2] * tangential[1],
                        n[2] * tangential[0] - n[0] * tangential[2],
                        n[0] * tangential[1] - n[1] * tangential[0]}};
  // The covariant Hessian on the unit sphere, P (dd p) P - (n . dp) P, in the
  // round frame.
  const std::array<Vector3, 2> frame{{polar, azimuthal}};
  std::array<std::array<double, 2>, 2> hessian{};
  for (size_t a = 0; a < 2; ++a) {
    for (size_t b = 0; b < 2; ++b) {
      double value = 0.0;
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
          value += gsl::at(gsl::at(frame, a), i) *
                   gsl::at(gsl::at(p.hessian, i), j) *
                   gsl::at(gsl::at(frame, b), j);
        }
      }
      gsl::at(gsl::at(hessian, a), b) =
          value - (a == b ? normal_gradient : 0.0);
    }
  }
  const double plus = (hessian[0][0] - hessian[1][1]) / std::sqrt(2.0);
  const double cross = (hessian[0][1] + hessian[1][0]) / std::sqrt(2.0);
  result.spin_two[0] = {{plus, cross}};
  // The rotation by 45 degrees maps the gradient to the curl type.
  result.spin_two[1] = {{-cross, plus}};
  return result;
}

// The weighted orthogonal projector onto the span of `columns`, whose rows
// are the component-major nodal values (component c of point j at
// c * points + j).
Matrix weighted_projector(const Matrix& columns, const std::vector<double>& w,
                          const size_t points) {
  Matrix weighted = columns;
  for (size_t r = 0; r < weighted.rows(); ++r) {
    for (size_t c = 0; c < weighted.columns(); ++c) {
      weighted(r, c) *= std::sqrt(w[r % points]);
    }
  }
  Matrix left{};
  blaze::DynamicVector<double> singular_values{};
  blaze::gesvd(weighted, left, singular_values, 'S', 'N');
  size_t rank = 0;
  while (rank < singular_values.size() and
         singular_values[rank] > 1.0e-10 * singular_values[0]) {
    ++rank;
  }
  Matrix projector(columns.rows(), columns.rows(), 0.0);
  for (size_t r = 0; r < columns.rows(); ++r) {
    for (size_t s = 0; s < columns.rows(); ++s) {
      double value = 0.0;
      for (size_t k = 0; k < rank; ++k) {
        value += left(r, k) * left(s, k);
      }
      projector(r, s) =
          value * std::sqrt(w[s % points]) / std::sqrt(w[r % points]);
    }
  }
  return projector;
}

DataVector apply(const Matrix& matrix, const DataVector& values) {
  DataVector result{matrix.rows(), 0.0};
  for (size_t r = 0; r < matrix.rows(); ++r) {
    for (size_t c = 0; c < matrix.columns(); ++c) {
      result[r] += matrix(r, c) * values[c];
    }
  }
  return result;
}

// The component `component` of a `Variables` at every point, and the largest
// magnitude of all its values (the storage is component-major).
template <typename TagsList>
DataVector component_values(const Variables<TagsList>& vars,
                            const size_t component) {
  const size_t n = vars.number_of_grid_points();
  DataVector result{n};
  for (size_t j = 0; j < n; ++j) {
    result[j] = vars.data()[component * n + j];
  }
  return result;
}

template <typename TagsList>
double max_abs_value(const Variables<TagsList>& vars) {
  double result = 0.0;
  for (size_t k = 0; k < vars.size(); ++k) {
    result = std::max(result, std::abs(vars.data()[k]));
  }
  return result;
}

// Component-major nodal values of the readouts.
DataVector scalar_values(const gp::BoundaryReadoutValues& values) {
  return get(get<gp::Tags::NormalConstraintReadout>(values));
}

DataVector vector_values(const tnsr::i<DataVector, 3>& vector) {
  const size_t n = vector.get(0).size();
  DataVector result{3 * n};
  for (size_t c = 0; c < 3; ++c) {
    for (size_t j = 0; j < n; ++j) {
      result[c * n + j] = vector.get(c)[j];
    }
  }
  return result;
}

DataVector pair_values(const gp::BoundaryReadoutValues& values) {
  const auto& radiation = get<gp::Tags::RadiationReadout>(values);
  const size_t n = radiation.get(0).size();
  DataVector result{2 * n};
  for (size_t c = 0; c < 2; ++c) {
    for (size_t j = 0; j < n; ++j) {
      result[c * n + j] = radiation.get(c)[j];
    }
  }
  return result;
}

void test_face_geometry() {
  const Vector3 center{{0.3, -0.2, 0.5}};
  const Shell shell = make_shell(4, 6, 5.0, 9.0, center);
  const gp::BoundaryReadoutFace face = shell_face(shell);
  CHECK(face.direction == Direction<3>::upper_xi());
  CHECK(face.mesh == shell.mesh.slice_away(0));
  CHECK(face.radius == approx(9.0));
  CHECK(face.number_of_points() == 7 * 13);
  const auto angles = ylm::get_spherepack_cache(6).theta_phi_points();
  for (size_t j = 0; j < face.number_of_points(); ++j) {
    const gp::BoundaryPointGeometry point = face.point_geometry(j);
    const double theta = angles[0][j];
    const double phi = angles[1][j];
    CHECK(point.normal[0] == approx(std::sin(theta) * std::cos(phi)));
    CHECK(point.normal[2] == approx(std::cos(theta)));
    CHECK(point.tangents[0][2] == approx(-std::sin(theta)));
    CHECK(point.tangents[1][0] == approx(-std::sin(phi)));
    CHECK(dot(point.normal, point.tangents[0]) == approx(0.0));
  }
  CHECK(serialize_and_deserialize(face) == face);

  CHECK_THROWS_WITH(
      gp::make_boundary_readout_face(Direction<3>::lower_xi(), shell.mesh,
                                     shell.coordinates, shell.inverse_jacobian,
                                     ElementId<3>{0}),
      Catch::Matchers::ContainsSubstring("only on the upper radial face"));
  CHECK_THROWS_WITH(shell_face(make_shell(3, 3, 1., 2., center)),
                    Catch::Matchers::ContainsSubstring("L >= 4"));
  {
    // L=4 retains J=0. A scalar monopole survives and the entire spin-two
    // field vanishes, since its lowest total angular degree is two.
    const auto minimal = shell_face(make_shell(3, 4, 1.0, 2.0, center));
    gp::BoundaryReadoutValues values{minimal.number_of_points(), 1.0};
    gp::filter_boundary_readouts(make_not_null(&values), minimal);
    CHECK(max(abs(get(get<gp::Tags::NormalConstraintReadout>(values)) - 1.0)) <
          1.e-13);
    for (const auto& polarization : get<gp::Tags::RadiationReadout>(values)) {
      CHECK(max(abs(polarization)) < 1.e-13);
    }
  }
  {
    Shell gauss = shell;
    gauss.mesh =
        Mesh<3>{{{4, 7, 13}},
                {{Spectral::Basis::Legendre, Spectral::Basis::SphericalHarmonic,
                  Spectral::Basis::SphericalHarmonic}},
                {{Spectral::Quadrature::Gauss, Spectral::Quadrature::Gauss,
                  Spectral::Quadrature::Equiangular}}};
    CHECK_THROWS_WITH(shell_face(gauss), Catch::Matchers::ContainsSubstring(
                                             "radial Legendre-Gauss-Lobatto"));
  }
  {
    // A non-round (ellipsoidal) face.
    Shell ellipsoid = shell;
    ellipsoid.coordinates.get(2) =
        center[2] + 1.05 * (shell.coordinates.get(2) - center[2]);
    CHECK_THROWS_WITH(
        shell_face(ellipsoid),
        Catch::Matchers::ContainsSubstring("to be a round coordinate sphere"));
  }
}

// D: the projection onto J <= L - k in the scalar, vector and spin-two
// harmonic spaces.
void test_filter(const gsl::not_null<std::mt19937*> gen) {
  const size_t l_max = 8;
  const size_t modes_to_kill = 4;
  const size_t cut = l_max - modes_to_kill;
  // The face of radius 1, so the polynomials are evaluated on the unit sphere.
  const Shell unit_shell = make_shell(3, l_max, 0.5, 1.0, {{0.0, 0.0, 0.0}});
  const gp::BoundaryReadoutFace face = shell_face(unit_shell);
  const size_t n = face.number_of_points();

  // The round-sphere quadrature weights from the Gauss-Legendre weights in
  // cos(theta), independently of the Spherepack weights.
  const DataVector& gauss_weights = Spectral::quadrature_weights(Mesh<1>{
      l_max + 1, Spectral::Basis::Legendre, Spectral::Quadrature::Gauss});
  std::vector<double> weights(n);
  for (size_t j = 0; j < n; ++j) {
    weights[j] = gauss_weights[j % (l_max + 1)] * 2.0 * M_PI /
                 static_cast<double>(2 * l_max + 1);
  }

  // The independently weighted projectors onto the spans of the fields of
  // all monomials of degree cut - 1 and cut, which span the harmonics up to
  // degree cut on the sphere.
  std::vector<std::array<size_t, 3>> powers{};
  for (size_t degree = cut - 1; degree <= cut; ++degree) {
    for (size_t a = 0; a <= degree; ++a) {
      for (size_t b = 0; a + b <= degree; ++b) {
        powers.push_back({{a, b, degree - a - b}});
      }
    }
  }
  Matrix scalar_columns(n, powers.size(), 0.0);
  Matrix vector_columns(3 * n, 3 * powers.size(), 0.0);
  Matrix pair_columns(2 * n, 2 * powers.size(), 0.0);
  for (size_t m = 0; m < powers.size(); ++m) {
    for (size_t j = 0; j < n; ++j) {
      const gp::BoundaryPointGeometry point = face.point_geometry(j);
      const HarmonicFields fields =
          harmonic_fields(monomial(powers[m], point.normal), point.normal,
                          point.tangents[0], point.tangents[1]);
      scalar_columns(j, m) = fields.scalar;
      for (size_t type = 0; type < 3; ++type) {
        for (size_t c = 0; c < 3; ++c) {
          vector_columns(c * n + j, 3 * m + type) =
              gsl::at(gsl::at(fields.vectors, type), c);
        }
      }
      for (size_t type = 0; type < 2; ++type) {
        for (size_t c = 0; c < 2; ++c) {
          pair_columns(c * n + j, 2 * m + type) =
              gsl::at(gsl::at(fields.spin_two, type), c);
        }
      }
    }
  }
  const Matrix scalar_projector =
      weighted_projector(scalar_columns, weights, n);
  const Matrix vector_projector =
      weighted_projector(vector_columns, weights, n);
  const Matrix pair_projector = weighted_projector(pair_columns, weights, n);
  // The dimensions of the scalar, vector and spin-two spaces.
  const auto trace = [](const Matrix& matrix) {
    double result = 0.0;
    for (size_t r = 0; r < matrix.rows(); ++r) {
      result += matrix(r, r);
    }
    return result;
  };
  CHECK(trace(scalar_projector) == approx(square(cut + 1.0)));
  CHECK(trace(vector_projector) == approx(3.0 * square(cut + 1.0) - 2.0));
  CHECK(trace(pair_projector) == approx(2.0 * (square(cut + 1.0) - 4.0)));

  // Arbitrary nodal inputs.
  std::normal_distribution<double> value(0.0, 1.0);
  gp::BoundaryReadoutValues readouts{n};
  for (size_t k = 0; k < readouts.size(); ++k) {
    readouts.data()[k] = value(*gen);
  }
  const gp::BoundaryReadoutValues original = readouts;
  gp::filter_boundary_readouts(make_not_null(&readouts), face);
  const auto check_values = [](const DataVector& actual,
                               const DataVector& expected) {
    CHECK(max(abs(actual - expected)) <= 1.0e-11 * (1.0 + max(abs(expected))));
  };
  check_values(scalar_values(readouts),
               apply(scalar_projector, scalar_values(original)));
  check_values(
      get(get<gp::Tags::TimeGaugeReadout>(readouts)),
      apply(scalar_projector, get(get<gp::Tags::TimeGaugeReadout>(original))));
  check_values(
      vector_values(get<gp::Tags::SpatialConstraintReadout>(readouts)),
      apply(vector_projector,
            vector_values(get<gp::Tags::SpatialConstraintReadout>(original))));
  check_values(
      vector_values(get<gp::Tags::SpatialGaugeReadout>(readouts)),
      apply(vector_projector,
            vector_values(get<gp::Tags::SpatialGaugeReadout>(original))));
  check_values(pair_values(readouts),
               apply(pair_projector, pair_values(original)));

  // Idempotence.
  gp::BoundaryReadoutValues twice = readouts;
  gp::filter_boundary_readouts(make_not_null(&twice), face);
  for (size_t c = 0; c < gp::number_of_boundary_readouts; ++c) {
    check_values(component_values(twice, c), component_values(readouts, c));
  }

  // Harmonics below, at and above the cutoff.
  for (const size_t degree : {cut - 1, cut, cut + 1}) {
    CAPTURE(degree);
    gp::BoundaryReadoutValues harmonics{n};
    for (size_t j = 0; j < n; ++j) {
      const gp::BoundaryPointGeometry point = face.point_geometry(j);
      const HarmonicFields fields =
          harmonic_fields(sectoral_harmonic(degree, point.normal), point.normal,
                          point.tangents[0], point.tangents[1]);
      get(get<gp::Tags::NormalConstraintReadout>(harmonics))[j] = fields.scalar;
      get(get<gp::Tags::TimeGaugeReadout>(harmonics))[j] = fields.scalar;
      for (size_t c = 0; c < 3; ++c) {
        // Radial and gradient types in one covector, curl type in the other.
        get<gp::Tags::SpatialConstraintReadout>(harmonics).get(c)[j] =
            gsl::at(fields.vectors[0], c) + gsl::at(fields.vectors[1], c);
        get<gp::Tags::SpatialGaugeReadout>(harmonics).get(c)[j] =
            gsl::at(fields.vectors[2], c);
      }
      for (size_t c = 0; c < 2; ++c) {
        get<gp::Tags::RadiationReadout>(harmonics).get(c)[j] =
            gsl::at(fields.spin_two[0], c) +
            0.5 * gsl::at(fields.spin_two[1], c);
      }
    }
    gp::BoundaryReadoutValues filtered = harmonics;
    gp::filter_boundary_readouts(make_not_null(&filtered), face);
    for (size_t c = 0; c < gp::number_of_boundary_readouts; ++c) {
      const DataVector before = component_values(harmonics, c);
      const DataVector after = component_values(filtered, c);
      if (degree <= cut) {
        check_values(after, before);
      } else {
        CHECK(max(abs(after)) <= 1.0e-11 * (1.0 + max(abs(before))));
      }
    }
  }

  // The spin-two law: rotating the round tangents by a pointwise angle and the
  // input pairs by twice that angle rotates the projected pairs by twice the
  // angle.
  {
    gp::BoundaryReadoutFace rotated_face = face;
    gp::BoundaryReadoutValues rotated_input = original;
    DataVector angles{n};
    for (size_t j = 0; j < n; ++j) {
      angles[j] = value(*gen);
      const double c = std::cos(angles[j]);
      const double s = std::sin(angles[j]);
      for (size_t i = 0; i < 3; ++i) {
        rotated_face.tangents[0].get(i)[j] =
            c * face.tangents[0].get(i)[j] + s * face.tangents[1].get(i)[j];
        rotated_face.tangents[1].get(i)[j] =
            -s * face.tangents[0].get(i)[j] + c * face.tangents[1].get(i)[j];
      }
      const auto& pair = get<gp::Tags::RadiationReadout>(original);
      const double c2 = std::cos(2.0 * angles[j]);
      const double s2 = std::sin(2.0 * angles[j]);
      get<gp::Tags::RadiationReadout>(rotated_input).get(0)[j] =
          c2 * pair.get(0)[j] + s2 * pair.get(1)[j];
      get<gp::Tags::RadiationReadout>(rotated_input).get(1)[j] =
          -s2 * pair.get(0)[j] + c2 * pair.get(1)[j];
    }
    gp::filter_boundary_readouts(make_not_null(&rotated_input), rotated_face);
    const auto& expected_pair = get<gp::Tags::RadiationReadout>(readouts);
    const auto& actual_pair = get<gp::Tags::RadiationReadout>(rotated_input);
    for (size_t j = 0; j < n; ++j) {
      const double c2 = std::cos(2.0 * angles[j]);
      const double s2 = std::sin(2.0 * angles[j]);
      CHECK(actual_pair.get(0)[j] ==
            approx(c2 * expected_pair.get(0)[j] + s2 * expected_pair.get(1)[j])
                .epsilon(1.0e-11)
                .scale(1.0));
      CHECK(actual_pair.get(1)[j] ==
            approx(-s2 * expected_pair.get(0)[j] + c2 * expected_pair.get(1)[j])
                .epsilon(1.0e-11)
                .scale(1.0));
    }
  }

  // Stationary low modes (constant scalars, constant radial covectors and a
  // uniform Cartesian covector) are preserved.
  {
    gp::BoundaryReadoutValues low{n, 0.0};
    get(get<gp::Tags::NormalConstraintReadout>(low)) = 0.7;
    for (size_t j = 0; j < n; ++j) {
      const gp::BoundaryPointGeometry point = face.point_geometry(j);
      for (size_t c = 0; c < 3; ++c) {
        get<gp::Tags::SpatialConstraintReadout>(low).get(c)[j] =
            -0.3 * gsl::at(point.normal, c);
        get<gp::Tags::SpatialGaugeReadout>(low).get(c)[j] = 0.1 * (c + 1.0);
      }
    }
    gp::BoundaryReadoutValues filtered = low;
    gp::filter_boundary_readouts(make_not_null(&filtered), face);
    for (size_t c = 0; c < gp::number_of_boundary_readouts; ++c) {
      check_values(component_values(filtered, c), component_values(low, c));
    }
  }
}

// The face-level readouts, exterior state and tangential derivatives agree
// with the pointwise law.
void test_face_operations(const gsl::not_null<std::mt19937*> gen) {
  const double f = 1.0;
  const Shell shell = make_shell(3, 5, 6.0, 8.0, {{0.1, 0.0, -0.2}});
  const gp::BoundaryReadoutFace face = shell_face(shell);
  const size_t n = face.number_of_points();
  // A smooth interior face state on the algebraic-constraint surface.
  helpers::ChartData chart_data{n};
  gp::BoundaryFaceState interior{n};
  std::uniform_real_distribution<double> phase(0.0, 1.0);
  const double phase_x = phase(*gen);
  for (size_t j = 0; j < n; ++j) {
    const gp::BoundaryPointGeometry point = face.point_geometry(j);
    const Vector3& x = point.normal;
    gp::PotentialVector u{};
    gp::VelocityVector w{};
    for (size_t c = 0; c < 5; ++c) {
      gsl::at(u, c) = 0.04 * std::sin(1.3 * x[0] + phase_x + c) * (1.0 + x[2]);
      gsl::at(w, c) = 0.05 * std::cos(0.7 * x[1] + c);
    }
    u[gp::PotentialIndex::conformal_factor] = 0.95 + 0.03 * x[0] * x[1];
    u[gp::PotentialIndex::lapse] = 0.9 + 0.05 * x[2];
    for (size_t i = 0; i < 3; ++i) {
      gsl::at(u, gp::PotentialIndex::shift + i) = 0.03 * x[i] + 0.01 * x[0];
    }
    for (size_t a = 5; a < gp::number_of_velocities; ++a) {
      gsl::at(w, a) = 0.02 * std::sin(a * x[0] + x[1]);
    }
    chart_data.set(j, u, w);
  }
  get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(interior) =
      chart_data.conformal_metric;
  get<Ccz4::Tags::ATilde<DataVector, 3>>(interior) = chart_data.a_tilde;
  get<Ccz4::Tags::ConformalFactor<DataVector>>(interior) =
      chart_data.conformal_factor;
  get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(interior) =
      chart_data.trace_extrinsic_curvature;
  get<Ccz4::Tags::Theta<DataVector>>(interior) = chart_data.theta;
  get<Ccz4::Tags::GammaHat<DataVector, 3>>(interior) = chart_data.gamma_hat;
  get<gr::Tags::Lapse<DataVector>>(interior) = chart_data.lapse;
  get<gr::Tags::Shift<DataVector, 3>>(interior) = chart_data.shift;
  get<Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(interior) = chart_data.b;
  std::normal_distribution<double> gradient_sample(0.0, 0.05);
  for (auto& component : get<gp::Tags::PotentialGradients>(interior)) {
    for (size_t j = 0; j < n; ++j) {
      component[j] = gradient_sample(*gen);
    }
  }

  gp::BoundaryReadoutValues readouts{};
  gp::initialize_boundary_readouts(make_not_null(&readouts), interior, face, f);
  gp::BoundaryFaceState exterior{};
  // Readouts of the interior trace give the interior trace back.
  gp::boundary_exterior_state(make_not_null(&exterior), interior, readouts,
                              face, f);
  CHECK_VARIABLES_APPROX(exterior, interior);
  // Perturbed readouts change only the velocities and gradients.
  gp::BoundaryReadoutValues perturbed = readouts;
  for (size_t k = 0; k < perturbed.size(); ++k) {
    perturbed.data()[k] += 0.01 * gradient_sample(*gen);
  }
  gp::boundary_exterior_state(make_not_null(&exterior), interior, perturbed,
                              face, f);
  CHECK(get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(exterior) ==
        get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(interior));
  CHECK(get<Ccz4::Tags::ConformalFactor<DataVector>>(exterior) ==
        get<Ccz4::Tags::ConformalFactor<DataVector>>(interior));
  CHECK(get<gr::Tags::Lapse<DataVector>>(exterior) ==
        get<gr::Tags::Lapse<DataVector>>(interior));
  CHECK(get<gr::Tags::Shift<DataVector, 3>>(exterior) ==
        get<gr::Tags::Shift<DataVector, 3>>(interior));
  for (size_t j = 0; j < n; ++j) {
    gp::PotentialVector u{};
    gp::VelocityVector w{};
    gp::LogMetricChart physical_chart{};
    gp::checked_chart_from_physical(make_not_null(&u), make_not_null(&w),
                                    make_not_null(&physical_chart),
                                    gp::physical_state_at(interior, j), "test");
    const gp::LogMetricChart chart{
        gp::stf_decode(&u[gp::PotentialIndex::log_metric])};
    const TargetPoint y{
        w, gp::gradients_at(get<gp::Tags::PotentialGradients>(interior), j)};
    const auto pointwise_readouts =
        gp::boundary_readouts(chart, u, face.point_geometry(j), y, f);
    const auto stored = gp::boundary_readouts_at(readouts, j);
    for (size_t k = 0; k < gp::number_of_boundary_readouts; ++k) {
      CHECK(gsl::at(stored, k) ==
            approx(gsl::at(pointwise_readouts, k)).epsilon(2.e-13).scale(1.0));
    }
    const TargetPoint trace =
        gp::boundary_exterior_trace(chart, u, face.point_geometry(j), y,
                                    gp::boundary_readouts_at(perturbed, j), f);
    gp::PotentialVector exterior_u{};
    gp::VelocityVector exterior_w{};
    gp::LogMetricChart exterior_chart{};
    gp::checked_chart_from_physical(make_not_null(&exterior_u),
                                    make_not_null(&exterior_w),
                                    make_not_null(&exterior_chart),
                                    gp::physical_state_at(exterior, j), "test");
    for (size_t a = 0; a < gp::number_of_potentials; ++a) {
      CHECK(gsl::at(exterior_u, a) == gsl::at(u, a));
    }
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      CHECK(gsl::at(exterior_w, a) ==
            approx(gsl::at(trace.w, a)).epsilon(1.0e-12).scale(1.0));
    }
    CHECK_ITERABLE_CUSTOM_APPROX(
        gp::gradients_at(get<gp::Tags::PotentialGradients>(exterior), j),
        trace.q, Approx::custom().epsilon(2.e-13).scale(1.0));
  }

  // The tangential derivatives of quadratic Cartesian fields are exact.
  std::vector<TargetPoint> targets(n);
  for (size_t j = 0; j < n; ++j) {
    const Vector3& x = face.point_geometry(j).normal;
    const Vector3 position{
        {face.radius * x[0], face.radius * x[1], face.radius * x[2]}};
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      gsl::at(targets[j].w, a) =
          position[0] * position[1] + a * position[2] * position[2];
    }
    for (size_t i = 0; i < 3; ++i) {
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        gsl::at(gsl::at(targets[j].q, i), a) = a * position[i] - position[0];
      }
    }
  }
  const auto derivatives = gp::boundary_tangential_derivatives(targets, face);
  for (size_t j = 0; j < n; ++j) {
    const Vector3& normal = face.point_geometry(j).normal;
    const Vector3 position{{face.radius * normal[0], face.radius * normal[1],
                            face.radius * normal[2]}};
    for (size_t a = 0; a < gp::number_of_velocities; ++a) {
      const Vector3 gradient{{position[1], position[0], 2.0 * a * position[2]}};
      const double normal_part = dot(normal, gradient);
      for (size_t i = 0; i < 3; ++i) {
        CHECK(gsl::at(gsl::at(derivatives[j], i).w, a) ==
              approx(gsl::at(gradient, i) - normal_part * gsl::at(normal, i)));
      }
    }
    for (size_t k = 0; k < 3; ++k) {
      for (size_t a = 0; a < gp::number_of_potentials; ++a) {
        Vector3 gradient{};
        gsl::at(gradient, k) += a;
        gradient[0] -= 1.0;
        const double normal_part = dot(normal, gradient);
        for (size_t i = 0; i < 3; ++i) {
          CHECK(
              gsl::at(gsl::at(gsl::at(derivatives[j], i).q, k), a) ==
              approx(gsl::at(gradient, i) - normal_part * gsl::at(normal, i)));
        }
      }
    }
  }
}

// C: Minkowski equilibrium and pointwise stationarity of the analytic
// trumpet on a face: the readout rates vanish with zero fitted rates.
void test_stationary_face_rates() {
  const double f = 1.0;
  const Shell shell = make_shell(3, 8, 9.0, 10.0, {{0.0, 0.0, 0.0}});
  const gp::BoundaryReadoutFace face = shell_face(shell);
  const size_t n = face.number_of_points();
  tnsr::I<DataVector, 3> face_coordinates{n};
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < 3; ++i) {
      face_coordinates.get(i)[j] =
          face.radius * face.point_geometry(j).normal[i];
    }
  }
  const Scalar<DataVector> kappa_1{DataVector{n, 0.05}};
  const Scalar<DataVector> zero{DataVector{n, 0.0}};
  const tnsr::ii<DataVector, 3> zero_metric_rate{n, 0.0};
  const tnsr::I<DataVector, 3> zero_shift_rate{n, 0.0};

  const auto rates_of = [&](const auto& solution) {
    using analytic_tags = tmpl::list<
        Ccz4::Tags::ConformalMetric<DataVector, 3>,
        Ccz4::Tags::ConformalFactor<DataVector>,
        Ccz4::Tags::ATilde<DataVector, 3>,
        gr::Tags::TraceExtrinsicCurvature<DataVector>,
        Ccz4::Tags::Theta<DataVector>, Ccz4::Tags::GammaHat<DataVector, 3>,
        gr::Tags::Lapse<DataVector>, gr::Tags::Shift<DataVector, 3>,
        Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>,
        Ccz4::Tags::FieldA<DataVector, 3>, Ccz4::Tags::FieldB<DataVector, 3>,
        Ccz4::Tags::FieldD<DataVector, 3>, Ccz4::Tags::FieldP<DataVector, 3>>;
    const auto values =
        solution.variables(face_coordinates, 0.0, analytic_tags{});
    gp::BoundaryFaceState state{n};
    tmpl::for_each<Ccz4::fd::System::original_evolved_variables_tags>(
        [&state, &values]<typename Tag>(tmpl::type_<Tag> /*meta*/) {
          get<Tag>(state) = get<Tag>(values);
        });
    gp::BoundaryConditions::gradients_from_analytic(
        make_not_null(&get<gp::Tags::PotentialGradients>(state)),
        get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(values),
        get<Ccz4::Tags::ConformalFactor<DataVector>>(values),
        get<gr::Tags::Lapse<DataVector>>(values),
        get<Ccz4::Tags::FieldA<DataVector, 3>>(values),
        get<Ccz4::Tags::FieldB<DataVector, 3>>(values),
        get<Ccz4::Tags::FieldD<DataVector, 3>>(values),
        get<Ccz4::Tags::FieldP<DataVector, 3>>(values));
    gp::BoundaryReadoutValues readouts{};
    gp::initialize_boundary_readouts(make_not_null(&readouts), state, face, f);
    gp::BoundaryReadoutTimeDerivatives dt_readouts{};
    gp::boundary_readout_time_derivatives(
        make_not_null(&dt_readouts), state, zero_metric_rate, zero, zero,
        zero_shift_rate, kappa_1, zero, 0.5, zero, zero, face, f);
    return std::pair{max_abs_value(readouts), max_abs_value(dt_readouts)};
  };

  const auto [minkowski_scale, minkowski_rates] =
      rates_of(Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::Minkowski<3>>{});
  CHECK(minkowski_scale <= 1.0e-14);
  CHECK(minkowski_rates <= 1.0e-14);
  // The readouts of the trumpet are of order 1/r^2; its readout rates vanish
  // up to the accuracy of the numerically constructed analytic solution.
  const auto [trumpet_scale, trumpet_rates] = rates_of(
      Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::TrumpetSchwarzschild>{1.0,
                                                                          2.0});
  CHECK(trumpet_scale > 1.0e-4);
  CHECK(trumpet_rates <= 1.0e-6 * trumpet_scale);
}
}  // namespace

// [[TimeOut, 30]]
SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.BoundaryReadoutFace",
    "[Unit][Evolution]") {
  MAKE_GENERATOR(gen);
  test_face_geometry();
  test_filter(make_not_null(&gen));
  test_face_operations(make_not_null(&gen));
  test_stationary_face_rates();
}
