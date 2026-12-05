// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <string>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "DataStructures/Variables.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Structure/Element.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/Neighbors.hpp"
#include "Evolution/Systems/Ccz4/BoundaryConditions/BoundaryCondition.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/BoundaryReadoutFace.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/BoundaryConditions/ConstraintRadiationPreserving.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/Basis.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Quadrature.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Time/Slab.hpp"
#include "Time/Time.hpp"
#include "Time/TimeStepId.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
using Condition = gp::BoundaryConditions::ConstraintRadiationPreserving;

struct Metavariables {
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes =
        tmpl::map<tmpl::pair<Ccz4::BoundaryConditions::BoundaryCondition,
                             tmpl::list<Condition>>>;
  };
};

struct GhostOutput {
  explicit GhostOutput(const size_t n)
      : conformal_metric(n),
        conformal_factor(n),
        a_tilde(n),
        trace_extrinsic_curvature(n),
        theta(n),
        gamma_hat(n),
        lapse(n),
        shift(n),
        b(n),
        q(n) {}
  tnsr::ii<DataVector, 3> conformal_metric;
  Scalar<DataVector> conformal_factor;
  tnsr::ii<DataVector, 3> a_tilde;
  Scalar<DataVector> trace_extrinsic_curvature;
  Scalar<DataVector> theta;
  tnsr::I<DataVector, 3> gamma_hat;
  Scalar<DataVector> lapse;
  tnsr::I<DataVector, 3> shift;
  tnsr::I<DataVector, 3> b;
  gp::Tags::PotentialGradients::type q;
};

void test_dg_ghost(const Condition& condition) {
  MAKE_GENERATOR(gen);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  gp::BoundaryReadoutFace face{};
  face.direction = Direction<3>::upper_xi();
  face.mesh = Mesh<2>{
      {{4, 7}},
      {{Spectral::Basis::SphericalHarmonic,
        Spectral::Basis::SphericalHarmonic}},
      {{Spectral::Quadrature::Gauss, Spectral::Quadrature::Equiangular}}};
  const size_t n = face.number_of_points();
  face.normal = tnsr::i<DataVector, 3>{n};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < n; ++j) {
      face.normal.get(i)[j] = distribution(gen);
    }
  }
  gp::BoundaryFaceState exterior_state{n};
  for (size_t k = 0; k < exterior_state.size(); ++k) {
    exterior_state.data()[k] = distribution(gen);
  }
  const Slab slab{0.0, 1.0};
  const TimeStepId id{true, 0, slab.start()};
  const TimeStepId other_id{true, 0, slab.start() + slab.duration() / 4};
  const std::optional<gp::BoundaryReadoutFace> active_face{face};

  GhostOutput output{n};
  const auto apply =
      [&condition, &exterior_state, &output](
          const std::optional<TimeStepId>& prepared_id,
          const TimeStepId& current_id,
          const std::optional<gp::BoundaryReadoutFace>& readout_face,
          const tnsr::i<DataVector, 3>& normal_covector) {
        return condition.dg_ghost(
            make_not_null(&output.conformal_metric),
            make_not_null(&output.conformal_factor),
            make_not_null(&output.a_tilde),
            make_not_null(&output.trace_extrinsic_curvature),
            make_not_null(&output.theta), make_not_null(&output.gamma_hat),
            make_not_null(&output.lapse), make_not_null(&output.shift),
            make_not_null(&output.b), make_not_null(&output.q), std::nullopt,
            normal_covector, exterior_state, prepared_id, current_id,
            readout_face);
      };

  // The prepared exterior state is returned as it is.
  CHECK_FALSE(apply(id, id, active_face, face.normal).has_value());
  CHECK(output.conformal_metric ==
        get<Ccz4::Tags::ConformalMetric<DataVector, 3>>(exterior_state));
  CHECK(output.conformal_factor ==
        get<Ccz4::Tags::ConformalFactor<DataVector>>(exterior_state));
  CHECK(output.a_tilde ==
        get<Ccz4::Tags::ATilde<DataVector, 3>>(exterior_state));
  CHECK(output.trace_extrinsic_curvature ==
        get<gr::Tags::TraceExtrinsicCurvature<DataVector>>(exterior_state));
  CHECK(output.theta == get<Ccz4::Tags::Theta<DataVector>>(exterior_state));
  CHECK(output.gamma_hat ==
        get<Ccz4::Tags::GammaHat<DataVector, 3>>(exterior_state));
  CHECK(output.lapse == get<gr::Tags::Lapse<DataVector>>(exterior_state));
  CHECK(output.shift == get<gr::Tags::Shift<DataVector, 3>>(exterior_state));
  CHECK(output.b ==
        get<Ccz4::Tags::AuxiliaryShiftB<DataVector, 3>>(exterior_state));
  CHECK(output.q == get<gp::Tags::PotentialGradients>(exterior_state));

  // Misuse is reported.
  const auto message = [](const std::optional<std::string>& result) {
    REQUIRE(result.has_value());
    return *result;
  };
  CHECK(message(apply(id, other_id, active_face, face.normal))
            .find("was not prepared for the current right-hand side") !=
        std::string::npos);
  CHECK(message(apply(std::nullopt, id, active_face, face.normal))
            .find("was not prepared for the current right-hand side") !=
        std::string::npos);
  CHECK(message(apply(id, id, std::nullopt, face.normal))
            .find("without a boundary-readout face") != std::string::npos);
  tnsr::i<DataVector, 3> other_normal = face.normal;
  other_normal.get(1)[2] += 0.1;
  CHECK(message(apply(id, id, active_face, other_normal))
            .find("whose normal differs") != std::string::npos);
  const tnsr::i<DataVector, 3> fewer_points{n - 1};
  CHECK(message(apply(id, id, active_face, fewer_points))
            .find("got a face with") != std::string::npos);
}

void test_fd_ghost(const Condition& condition) {
  const size_t n = 3;
  tnsr::ii<DataVector, 3> conformal_metric{n};
  Scalar<DataVector> conformal_factor{n};
  tnsr::ii<DataVector, 3> a_tilde{n};
  Scalar<DataVector> trace_extrinsic_curvature{n};
  Scalar<DataVector> theta{n};
  tnsr::I<DataVector, 3> gamma_hat{n};
  Scalar<DataVector> lapse{n};
  tnsr::I<DataVector, 3> shift{n};
  tnsr::I<DataVector, 3> b{n};
  const Element<3> element{ElementId<3>{0}, DirectionMap<3, Neighbors<3>>{}};
  CHECK_THROWS_WITH(
      condition.fd_ghost(
          make_not_null(&conformal_metric), make_not_null(&conformal_factor),
          make_not_null(&a_tilde), make_not_null(&trace_extrinsic_curvature),
          make_not_null(&theta), make_not_null(&gamma_hat),
          make_not_null(&lapse), make_not_null(&shift), make_not_null(&b),
          Direction<3>::upper_xi(), element),
      Catch::Matchers::ContainsSubstring(
          "not supported on elements using finite differences"));
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection."
    "ConstraintRadiationPreserving",
    "[Unit][Evolution]") {
  register_factory_classes_with_charm<Metavariables>();
  const auto created = TestHelpers::test_creation<
      std::unique_ptr<Ccz4::BoundaryConditions::BoundaryCondition>,
      Metavariables>("ConstraintRadiationPreserving");
  REQUIRE(dynamic_cast<const Condition*>(created.get()) != nullptr);
  const auto& typed = dynamic_cast<const Condition&>(*created);
  static_assert(Condition::bc_type ==
                evolution::BoundaryConditions::Type::Ghost);
  const auto cloned = typed.get_clone();
  const auto& typed_clone = dynamic_cast<const Condition&>(*cloned);
  const Condition deserialized = serialize_and_deserialize(typed);
  test_dg_ghost(typed);
  test_dg_ghost(deserialized);
  test_fd_ghost(typed_clone);
}
